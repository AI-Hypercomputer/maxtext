# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unified Modern MaxText Models (M3) configuration and initialization."""

import copy
import datetime
import math
import os
import re
import sys
from typing import Any, Literal, Optional, Sequence, Union
import jax
import jax.numpy as jnp
from maxtext.common.common_types import validate_m3_sharding_preset_name
from maxtext.utils import max_logging
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml


def _lists_to_tuples(l: Any) -> Any:
  """Recursively converts lists to tuples for Flax/JAX SPMD rules."""
  if isinstance(l, (list, tuple)):
    return tuple(_lists_to_tuples(x) for x in l)
  return l


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
  """Recursively merges `override` into a copy of `base`, preserving sibling keys in nested dicts."""
  result = copy.deepcopy(base)
  for k, v in override.items():
    if k in result and isinstance(result[k], dict) and isinstance(v, dict):
      result[k] = _deep_merge(result[k], v)
    else:
      result[k] = copy.deepcopy(v)
  return result


def _find_nested_paths(d: dict[str, Any], target_leaf: str, prefix: str = "") -> list[str]:
  """Finds all dotted paths in nested dict `d` whose leaf key equals `target_leaf`."""
  matches: list[str] = []
  for k, v in d.items():
    path = f"{prefix}.{k}" if prefix else k
    if k == target_leaf:
      matches.append(path)
    if isinstance(v, dict):
      matches.extend(_find_nested_paths(v, target_leaf, path))
  return matches


def _set_nested(target: dict[str, Any], dotted_key: str, value: Any, *, require_existing: bool = False) -> None:
  """Sets `dotted_key` (e.g. `trainer.optimizer.adam_b1`) inside nested dicts (deep-merging dict values).

  When `require_existing=True`, raises `ValueError` if `dotted_key` does not already exist in `target`.
  """
  parts = dotted_key.split(".")
  curr = target
  for part in parts[:-1]:
    if part not in curr or not isinstance(curr[part], dict):
      if require_existing:
        raise ValueError(f"Unknown CLI override '{dotted_key}': not defined in YAML config.")
      curr[part] = {}
    curr = curr[part]
  leaf = parts[-1]
  if require_existing and leaf not in curr:
    suggestions = _find_nested_paths(target, leaf)
    hint = f" Did you mean {', '.join(repr(s) for s in suggestions)}?" if suggestions else ""
    raise ValueError(f"Unknown CLI override '{dotted_key}': not defined in YAML config.{hint}")
  if leaf in curr and isinstance(curr[leaf], dict) and isinstance(value, dict):
    curr[leaf] = _deep_merge(curr[leaf], value)
  else:
    curr[leaf] = value


def _to_jnp_dtype(val: Any) -> Any:
  """Converts a dtype string (e.g. 'bfloat16') to a `jnp.dtype`, leaving other values untouched."""
  if isinstance(val, str):
    try:
      return jnp.dtype(val)
    except Exception:  # pylint: disable=broad-exception-caught
      return val
  return val


def get_global_batch_size(per_device_batch_size: float) -> int:
  """Calculates global batch size across available JAX devices."""
  num_devices = len(jax.devices())
  if per_device_batch_size < 1:
    return num_devices
  return int(num_devices * per_device_batch_size)


def maybe_initialize_jax_distributed_system(raw_keys: dict[str, Any]) -> None:
  """Initializes the JAX distributed cluster if needed.

  Must run before anything initializes the XLA backends (e.g. `jax.devices()`): `jax.distributed.initialize()`
  cannot be called afterwards. `process_config` calls it before its first device query.
  """
  if raw_keys.get("skip_jax_distributed_system", False):
    max_logging.log("Skipping jax distributed system due to skip_jax_distributed_system=True flag.")
    return
  if jax.distributed.is_initialized():
    max_logging.log("Jax distributed system is already initialized.")
    return
  if raw_keys.get("enable_single_controller", False):
    max_logging.log("Skipping jax distributed system since its not needed for single controller.")
    return
  if raw_keys.get("inference_benchmark_test", False) or raw_keys.get("compile_topology", ""):
    max_logging.log("Skipping jax distributed system initialization.")
    return

  try:
    timeout = raw_keys.get("jax_distributed_initialization_timeout", 300)
    jax.distributed.initialize(initialization_timeout=timeout)
    max_logging.log("Jax distributed system initialized!")
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Single-host runs work without distributed init; log and continue.
    max_logging.log(f"Warning: jax.distributed.initialize() skipped or failed: {e}")


# ----------------------------------------------------------------------------
# Core Component Configs
# ----------------------------------------------------------------------------


class DeviceConfig(BaseModel):
  """Hardware, mesh topology, and SPMD partitioning configurations."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  hardware: str = "tpu"
  skip_jax_distributed_system: bool = False
  jax_cache_dir: str = ""
  mesh_axes: list[str] = Field(
      default_factory=lambda: [
          "data",
          "stage",
          "fsdp",
          "fsdp_transpose",
          "context",
          "tensor",
          "tensor_sequence",
          "expert",
      ]
  )
  shard_mode: str = "auto"
  sharding_preset: str = ""
  compound_fsdp_ep: bool = False

  @model_validator(mode="after")
  def _validate_sharding_preset(self) -> "DeviceConfig":
    """Validates `sharding_preset` names and `compound_fsdp_ep` compatibility."""
    validate_m3_sharding_preset_name(self.sharding_preset, compound_fsdp_ep=bool(self.compound_fsdp_ep))
    return self

  custom_mesh: str = ""
  optimize_mesh_for_tpu_v6e: bool = False
  logical_axis_rules: tuple = ()
  data_sharding: tuple = ()
  dcn_data_parallelism: int = -1
  dcn_pipeline_parallelism: int = 1
  dcn_fsdp_parallelism: int = 1
  dcn_fsdp_transpose_parallelism: int = 1
  dcn_context_parallelism: int = 1
  dcn_tensor_parallelism: int = 1
  dcn_tensor_sequence_parallelism: int = 1
  dcn_expert_parallelism: int = 1
  ici_data_parallelism: int = 1
  ici_pipeline_parallelism: int = 1
  ici_fsdp_parallelism: int = -1
  ici_fsdp_transpose_parallelism: int = 1
  ici_context_parallelism: int = 1
  ici_tensor_parallelism: int = 1
  ici_tensor_sequence_parallelism: int = 1
  ici_expert_parallelism: int = 1
  allow_split_physical_axes: bool = False
  compile_topology_num_slices: int = -1
  num_slices: int = 1
  quantization_local_shard_count: int = 1


class CheckpointConfig(BaseModel):
  """Checkpointing, directories, Orbax, and weights loading configurations."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  checkpoint_directory: str = ""
  output_dir: str = ""
  checkpoint_every: int = -1
  tensorboard_dir: str = ""
  metrics_dir: str = ""
  save_final_checkpoint: bool = False
  # Write the trained model for inference (e.g. `<output_dir>/export` for `sample.py`) at the end of training; perf
  # runs can skip the multi-GB write.
  export_after_training: bool = True
  save_config_to_gcs: bool = False
  enable_single_replica_ckpt_restoring: bool = False
  aot_cache_dir: str = ""
  unet_checkpoint: str = ""
  revision: str = ""
  lightning_from_pt: bool = True
  lightning_repo: str = ""
  lightning_ckpt: str = ""


class OptimizerConfig(BaseModel):
  """Optimization parameters and learning rate schedules."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  adam_b1: float = 0.9
  adam_b2: float = 0.999
  adam_eps: float = 1e-8
  adam_weight_decay: float = 0.0
  opt_enable_grad_clipping: bool = False
  max_grad_value: float = 1.0
  opt_enable_grad_global_norm_clipping: bool = False
  max_grad_norm: float = 1.0
  warmup_steps_fraction: float = 0.1
  learning_rate_schedule_steps: int = -1
  save_optimizer: bool = False


class TrainerConfig(BaseModel):
  """Training loop, batch sizing, profiling, evaluation, and logging configurations."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  learning_rate: float = 1e-5
  scale_lr: bool = False
  max_train_samples: int = -1
  max_train_steps: int = 1500
  num_train_epochs: int = 1
  seed: int = 0
  per_device_batch_size: float = 1.0
  global_batch_size: int = 0
  total_train_batch_size: int = 0
  global_batch_size_to_load: int = 0
  global_batch_size_to_train_on: int = 0
  gradient_accumulation_steps: int = 1
  disable_training_weights: bool = False
  train_text_encoder: bool = False
  text_encoder_learning_rate: float = 4.25e-6
  snr_gamma: float = -1.0
  remat_policy: str = "NONE"
  names_which_can_be_saved: list[str] = Field(default_factory=list)
  names_which_can_be_offloaded: list[str] = Field(default_factory=list)
  parameter_memory_host_offload: bool = False
  optimizer_memory_host_offload: bool = False
  selective_host_offload: bool = False
  host_offload_param_patterns: list[str] = Field(default_factory=list)
  selective_host_offload_optimizer_mode: Literal["host_compute", "streamed_chunks", "lazy_sparse"] = "host_compute"
  selective_host_offload_num_chunks: int = Field(default=16, ge=1)

  @model_validator(mode="after")
  def validate_selective_host_offload(self) -> "TrainerConfig":
    """Rejects invalid selective pinned-host offload flag combinations."""
    if self.selective_host_offload:
      if self.parameter_memory_host_offload:
        raise ValueError("selective_host_offload=True cannot be combined with parameter_memory_host_offload=True.")
      if not self.host_offload_param_patterns:
        raise ValueError("selective_host_offload=True requires non-empty host_offload_param_patterns.")
      opt_obj = getattr(self, "optimizer", None)  # jmp-waiver: SILENT_CONFIG_FALLBACK
      opt_type = getattr(self, "opt_type", None) or getattr(
          opt_obj, "opt_type", None
      )  # jmp-waiver: SILENT_CONFIG_FALLBACK
      if opt_type == "muon":
        raise ValueError("selective_host_offload=True is not supported with opt_type='muon'.")
    return self

  enable_tile_search: bool = False
  tile_search_mode: str = "smart"
  tile_search_iters: int = 10
  tile_search_out: str = ""
  optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
  eval_every: int = -1
  enable_generate_video_for_eval: bool = False
  eval_max_number_of_samples_in_bucket: int = 60
  enable_eval_timesteps: bool = False
  timesteps_list: list[int] = Field(default_factory=lambda: [125, 250, 375, 500, 625, 750, 875])
  num_eval_samples: int = 420
  metrics_file: str = ""
  write_metrics: bool = True
  timing_metrics_file: str = ""
  write_timing_metrics: bool = True
  gcs_metrics: bool = False
  log_period: int = 100
  enable_mllog: bool = False
  enable_ssim: bool = False
  enable_ml_diagnostics: bool = False
  enable_profiler: bool = False
  skip_first_n_steps_for_profiler: int = 0
  profiler_steps: int = 1


class DataConfig(BaseModel):
  """Dataset and preprocessing configurations."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  dataset_type: Literal["synthetic", "synthetic_repeat", "tfrecord"] = "synthetic"
  dataset_name: str = ""
  dataset_path: str = ""
  train_data_dir: str = ""
  eval_data_dir: str = ""


class TransformerConfig(BaseModel):
  """Shared transformer architecture configurations between LLMs and Diffusion Models."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  # Architecture dimensions
  dim: Optional[int] = None
  base_emb_dim: Optional[int] = None
  num_layers: Optional[int] = None
  base_num_decoder_layers: Optional[int] = None
  num_heads: Optional[int] = None
  base_num_query_heads: Optional[int] = None
  num_kv_heads: Optional[int] = None
  base_num_kv_heads: Optional[int] = None
  head_dim: Optional[int] = None
  mlp_dim: Optional[int] = None
  base_mlp_dim: Optional[int] = None

  # Precision and execution
  weights_dtype: Any = "bfloat16"
  activations_dtype: Any = "bfloat16"
  attention: str = "flash"
  precision: Any = "DEFAULT"
  scan_layers: bool = False
  dropout: float = 0.0
  split_head_dim: bool = True
  norm_num_groups: int = 32
  use_base2_exp: bool = True
  sa_gqa_head_stacking: bool = False
  moe_dropless_buffer_factor: float = -1.0
  qsa_pallas_bkv: int = 0
  qsa_pallas_bkv_dkv: int = 0
  qsa_indexer_approx_topk: bool = False
  sa_ignore_segment_ids: bool = False
  logical_global_batch_size_to_load: Optional[int] = None

  @model_validator(mode="after")
  def _validate_sa_ignore_segment_ids(self) -> "TransformerConfig":
    """Rejects `sa_ignore_segment_ids=True` on standalone `m3` configs lacking dataset packing fields."""
    if self.sa_ignore_segment_ids:
      raise ValueError(
          "sa_ignore_segment_ids=True requires MaxText pyconfig initialization so dataset single-segment "
          "preconditions are validated."
      )
    return self

  @classmethod
  def _check_moe_dropless_buffer_factor(cls, v: Any) -> float:
    """Rejects bool coercion, non-finite values, and negative values other than -1.0."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
      raise ValueError(f"moe_dropless_buffer_factor must be a float (-1.0, 0.0, or > 0.0); got {v!r}.")
    val = float(v)
    if not math.isfinite(val) or (val < 0.0 and val != -1.0):
      raise ValueError(f"moe_dropless_buffer_factor must be -1.0 (auto), 0.0, or > 0.0; got {v!r}.")
    return val

  _validate_moe_dropless_buffer_factor = field_validator("moe_dropless_buffer_factor", mode="before")(
      _check_moe_dropless_buffer_factor
  )

  @model_validator(mode="after")
  def _validate_moe_dropless_exclusivity(self) -> "TransformerConfig":
    """Rejects positive moe_dropless_buffer_factor combined with token-dropping buffer caps."""
    if self.moe_dropless_buffer_factor > 0.0:
      rbf = float(getattr(self, "ragged_buffer_factor", -1.0) or 0.0)
      cf = float(getattr(self, "capacity_factor", -1.0) or 0.0)
      if rbf > 0.0 or cf > 0.0:
        raise ValueError(
            "moe_dropless_buffer_factor > 0.0 cannot both be set with ragged_buffer_factor > 0.0 or "
            f"capacity_factor > 0.0 (got moe_dropless_buffer_factor={self.moe_dropless_buffer_factor}, "
            f"ragged_buffer_factor={rbf}, capacity_factor={cf})."
        )
    return self


# ----------------------------------------------------------------------------
# Top-Level Base Config
# ----------------------------------------------------------------------------


class BaseConfig(BaseModel):
  """Base top-level configuration class coordinating nested sub-configs and runtime setups."""

  model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

  device: DeviceConfig = Field(default_factory=DeviceConfig)
  checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
  trainer: TrainerConfig = Field(default_factory=TrainerConfig)
  data: DataConfig = Field(default_factory=DataConfig)
  transformer: TransformerConfig = Field(default_factory=TransformerConfig)
  run_name: str = ""
  hf_access_token: str = ""


# ----------------------------------------------------------------------------
# YAML Loading, Overrides, and Initialization
# ----------------------------------------------------------------------------


def _clean_default_entry(entry: Any) -> tuple[str, Optional[str]]:
  """Parses a modular defaults list entry into (group_or_file, item_name)."""
  if isinstance(entry, str):
    s = entry.strip()
    if s.startswith("/"):
      s = s[1:]
    if "@" in s:
      s = s.split("@")[0]
    return s, None
  elif isinstance(entry, dict):
    for k, v in entry.items():
      k = k.strip()
      if k.startswith("/"):
        k = k[1:]
      if "@" in k:
        k = k.split("@")[0]
      return k, str(v).strip()
  return "", None


def _find_yaml_file(rel_path: str, search_paths: Sequence[str]) -> Optional[str]:
  for sp in search_paths:
    for ext in ("", ".yml", ".yaml"):
      candidate = os.path.join(sp, rel_path + ext)
      if os.path.isfile(candidate):
        return candidate
  return None


def _resolve_interpolations(d: dict[str, Any], root: dict[str, Any] | None = None) -> dict[str, Any]:
  """Recursively resolves simple ${var} or ${group.var} interpolations within dictionary values."""
  if root is None:
    root = d
  pattern = re.compile(r"\$\{([a-zA-Z0-9_\.]+)\}")

  def _lookup_path(path: str) -> Any:
    parts = path.split(".")
    curr = root
    for p in parts:
      if isinstance(curr, dict) and p in curr:
        curr = curr[p]
      else:
        return None
    return curr

  for k, v in list(d.items()):
    if isinstance(v, str) and "${" in v:
      m = pattern.fullmatch(v.strip())
      if m:
        resolved = _lookup_path(m.group(1))
        if resolved is not None:
          d[k] = resolved
      else:
        d[k] = pattern.sub(lambda m: str(_lookup_path(m.group(1)) or m.group(0)), v)
    elif isinstance(v, dict):
      _resolve_interpolations(v, root)
  return d


def load_yaml_config(
    file_path: str,
    search_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
  """Loads a model configuration YAML and recursively deep-merges modular defaults."""
  file_path = os.path.abspath(os.path.expanduser(file_path))
  if not os.path.isfile(file_path):
    raise FileNotFoundError(f"Configuration file not found: {file_path}")

  base_dir = os.path.dirname(file_path)
  if search_paths is None:
    search_paths = [
        base_dir,
        os.path.abspath(os.path.join(base_dir, "..")),
        os.path.abspath(os.path.join(base_dir, "..", "..")),
        os.path.abspath(os.path.join(base_dir, "models")),
        os.path.abspath(os.path.join(base_dir, "..", "models")),
    ]

  with open(file_path, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f) or {}

  merged: dict[str, Any] = {}
  defaults = data.get("defaults", [])
  for d in defaults:
    if d == "_self_":
      continue
    prefix, name = _clean_default_entry(d)
    if not prefix:
      continue
    target = f"{prefix}/{name}" if name else prefix
    found = _find_yaml_file(target, search_paths)
    if not found and prefix:
      found = _find_yaml_file(prefix, search_paths)
    if found:
      sub = load_yaml_config(found, search_paths)
      merged = _deep_merge(merged, sub)
    else:
      max_logging.log(f"Warning: could not resolve default config entry: {target}")

  body = {k: v for k, v in data.items() if k != "defaults"}
  return _deep_merge(merged, body)


def _parse_val(v: str) -> Any:
  """Parses a string CLI token into a strongly typed Python value."""
  if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
    inner = v[1:-1]
    if inner.startswith("{") and inner.endswith("}"):
      try:
        inner_with_space = re.sub(r":(?=[^\s])", ": ", inner)
        return yaml.safe_load(inner_with_space)
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    return inner
  if v.startswith("{") and v.endswith("}"):
    try:
      v_with_space = re.sub(r":(?=[^\s])", ": ", v)
      return yaml.safe_load(v_with_space)
    except Exception:  # pylint: disable=broad-exception-caught
      pass
  try:
    parsed = yaml.safe_load(v)
  except Exception:  # pylint: disable=broad-exception-caught
    return v
  # PyYAML (YAML 1.1) treats scientific notation without a decimal point (e.g. `1e-4`) as str.
  if isinstance(parsed, str) and re.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d+", parsed):
    return float(parsed)
  return parsed


def parse_cli_args(
    argv: Sequence[str] | None = None,
) -> tuple[str, dict[str, Any]]:
  """Splits argv into (config YAML path, key=value overrides).

  Supports dotted paths (e.g. `trainer.optimizer.adam_b1=0.5`, `pipeline.num_frames=17`).
  `argv[0]` is the program, `argv[1]` the YAML path, and the rest are `key=value` overrides
  (`-`-prefixed flags are ignored).
  """
  if argv is None:
    argv = sys.argv
  if len(argv) < 2:
    raise ValueError("Usage: <program> <config.yml> [key=value ...]")

  config_path = argv[1].strip()
  overrides: dict[str, Any] = {}
  for token in argv[2:]:
    token = token.strip()
    if not token or token.startswith("-"):
      continue
    if "=" not in token:
      raise ValueError(f"Unexpected argument {token!r}: expected key=value after the config YAML path.")
    k, v = token.split("=", 1)
    overrides[k.strip()] = _parse_val(v.strip())

  return config_path, overrides


def parse_cli_overrides(argv: Sequence[str] | None = None) -> dict[str, Any]:
  if argv is None:
    argv = sys.argv
  _, overrides = parse_cli_args(argv)
  return overrides


def process_config(
    raw: Union[dict[str, Any], BaseConfig],
    cli_overrides: Optional[dict[str, Any]] = None,
    **kwargs,
) -> BaseConfig:
  """Post-processes a nested configuration dictionary into a typed `BaseConfig` or `DiffusionConfig`."""
  unittest_mode = bool(kwargs.pop("unittest", False))

  if isinstance(raw, BaseConfig):
    raw_dict = raw.model_dump()
  else:
    raw_dict = copy.deepcopy(dict(raw))

  if cli_overrides:
    for k, v in cli_overrides.items():
      _set_nested(raw_dict, k, v, require_existing=True)
  if kwargs:
    for k, v in kwargs.items():
      _set_nested(raw_dict, k, v)

  # 1. Resolve interpolations (e.g. `${pipeline.pretrained_model_name_or_path}`).
  _resolve_interpolations(raw_dict)

  # 2. Instantiate target Config model via native nested Pydantic validation (zero key duplication).
  if any(
      k in raw_dict for k in ("autoencoder", "scheduler", "text_encoder", "image_encoder", "audio_encoder", "pipeline")
  ):
    # Lazy import: diffusers_config imports this module (circular import).
    from maxtext.m3.configs.diffusers_config import DiffusionConfig  # pylint: disable=import-outside-toplevel

    cfg: BaseConfig = DiffusionConfig.model_validate(raw_dict)
  else:
    cfg = BaseConfig.model_validate(raw_dict)

  # 3. Convert JAX dtypes and precision on their canonical sub-configs.
  cfg.transformer.weights_dtype = _to_jnp_dtype(cfg.transformer.weights_dtype)
  cfg.transformer.activations_dtype = _to_jnp_dtype(cfg.transformer.activations_dtype)
  if isinstance(cfg.transformer.precision, str):
    cfg.transformer.precision = jax.lax.Precision[cfg.transformer.precision] if cfg.transformer.precision else None
  if hasattr(cfg, "autoencoder"):
    cfg.autoencoder.vae_weights_dtype = _to_jnp_dtype(cfg.autoencoder.vae_weights_dtype)
    cfg.autoencoder.vae_dtype = _to_jnp_dtype(cfg.autoencoder.vae_dtype)
  if hasattr(cfg, "scheduler"):
    cfg.scheduler.scheduler_dtype = _to_jnp_dtype(cfg.scheduler.scheduler_dtype)
  if hasattr(cfg, "text_encoder"):
    cfg.text_encoder.text_encoder_dtype = _to_jnp_dtype(cfg.text_encoder.text_encoder_dtype)
  if hasattr(cfg, "image_encoder") and cfg.image_encoder.image_encoder_dtype:
    cfg.image_encoder.image_encoder_dtype = _to_jnp_dtype(cfg.image_encoder.image_encoder_dtype)
  if hasattr(cfg, "audio_encoder") and cfg.audio_encoder.audio_encoder_dtype:
    cfg.audio_encoder.audio_encoder_dtype = _to_jnp_dtype(cfg.audio_encoder.audio_encoder_dtype)

  # 4. Post-process run_name and directory paths on `cfg.checkpoint`.
  if not cfg.run_name:
    cfg.run_name = os.environ.get("JOBSET_NAME", "") or datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
  ckpt = cfg.checkpoint
  if ckpt.output_dir:
    if not ckpt.tensorboard_dir:
      ckpt.tensorboard_dir = os.path.join(ckpt.output_dir, cfg.run_name, "tensorboard", "")
    if not ckpt.metrics_dir:
      ckpt.metrics_dir = os.path.join(ckpt.output_dir, cfg.run_name, "metrics", "")

  # 5. Post-process logical axis rules & data sharding to true tuples (required by Flax/JAX SPMD).
  cfg.device.logical_axis_rules = _lists_to_tuples(cfg.device.logical_axis_rules)
  cfg.device.data_sharding = _lists_to_tuples(cfg.device.data_sharding)
  if hasattr(cfg, "autoencoder"):
    cfg.autoencoder.vae_logical_axis_rules = _lists_to_tuples(cfg.autoencoder.vae_logical_axis_rules)
  if hasattr(cfg, "text_encoder"):
    cfg.text_encoder.text_encoder_logical_axis_rules = _lists_to_tuples(cfg.text_encoder.text_encoder_logical_axis_rules)

  # 6. Hardware & JAX distributed initialization BEFORE any `jax.devices()` query.
  if not unittest_mode:
    jax_init_keys = {
        "skip_jax_distributed_system": cfg.device.skip_jax_distributed_system,
        "enable_single_controller": getattr(cfg.device, "enable_single_controller", False),
        "inference_benchmark_test": getattr(cfg.device, "inference_benchmark_test", False),
        "compile_topology": getattr(cfg.device, "compile_topology", ""),
        "jax_distributed_initialization_timeout": getattr(cfg.device, "jax_distributed_initialization_timeout", 300),
    }
    maybe_initialize_jax_distributed_system(jax_init_keys)

  # 7. Post-process batch sizes on `cfg.trainer`.
  per_device_batch_size = cfg.trainer.per_device_batch_size
  num_devices = len(jax.devices())
  cfg.trainer.total_train_batch_size = get_global_batch_size(per_device_batch_size)
  cfg.trainer.global_batch_size_to_load = (
      num_devices if per_device_batch_size < 1 else int(num_devices * per_device_batch_size)
  )
  cfg.trainer.global_batch_size_to_train_on = int(num_devices * per_device_batch_size)

  # 8. JAX cache directory.
  if cfg.device.jax_cache_dir:
    jax.config.update("jax_compilation_cache_dir", cfg.device.jax_cache_dir)

  for section, values in sorted(cfg.model_dump().items()):
    if section == "hf_access_token" and values:
      values = "***"
    max_logging.log(f"Config section {section}: {values}")

  return cfg


def initialize(argv: Sequence[str] | None = None, **kwargs) -> BaseConfig:
  """Entrypoint: loads the YAML at `argv[1]` and applies the `key=value` overrides (then `kwargs`)."""
  if argv is None:
    argv = sys.argv

  config_path, cli_overrides = parse_cli_args(argv)
  raw_dict = load_yaml_config(config_path)  # raises FileNotFoundError for a missing file

  return process_config(raw_dict, cli_overrides=cli_overrides, **kwargs)
