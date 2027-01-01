# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Chunked causal world-model inference pipeline for LingBot-World (`m3`)."""

from __future__ import annotations

from functools import partial
import math
import os
from typing import Any, Sequence

from flax import nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
import PIL.Image
from transformers import AutoTokenizer

from maxtext.m3.configs.diffusers_config import DiffusionConfig
from maxtext.m3.diffuser_pipelines.pipeline_utils import DiffusionPipeline
from maxtext.m3.diffuser_pipelines.pipeline_utils import _restored_component
from maxtext.m3.diffuser_pipelines.pipeline_utils import _to_int_path
from maxtext.m3.diffuser_pipelines.wan_pipeline import WanPipeline
from maxtext.m3.diffuser_pipelines.wan_pipeline import prompt_clean
from maxtext.m3.diffuser_pipelines.wan_pipeline import put_params_into_state
from maxtext.m3.diffuser_pipelines.wan_pipeline import state_shardings
from maxtext.m3.models.diffuser_schedulers.scheduling_flow_match_lingbot import FlowMatchLingBotScheduler
from maxtext.m3.models.lingbot import camera_lingbot
from maxtext.m3.models.lingbot import transformer_lingbot
from maxtext.m3.models.wan.autoencoder_kl_wan import AutoencoderKLWan
from maxtext.m3.models.wan.autoencoder_kl_wan import AutoencoderKLWanCache
from maxtext.m3.models.wan.text_encoder_wan import UMT5EncoderModel
from maxtext.m3.models.wan.utils_wan import VAE_MESH_AXES
from maxtext.m3.models.wan.utils_wan import WAN_MESH_AXES
from maxtext.m3.models.wan.utils_wan import WanSharding
from maxtext.m3.models.wan.utils_wan import create_wan_mesh
from maxtext.m3.models.wan.utils_wan import device_put_replicated

_DEFAULT_LINGBOT_LOGICAL_AXIS_RULES = (
    ("batch", "data"),
    ("activation_batch", "data"),
    ("activation_self_attn_heads", ("context", "tensor")),
    ("activation_self_attn_q_length", None),
    ("activation_self_attn_kv_length", None),
    ("activation_cross_attn_heads", ("context", "tensor")),
    ("activation_cross_attn_q_length", None),
    ("activation_cross_attn_kv_length", None),
    ("activation_length", "context"),
    ("activation_kv_length", None),
    ("activation_heads", ("context", "tensor", "fsdp")),
    ("activation_kv", None),
    ("activation_embed", None),
    ("activation_mlp", "tensor"),
    ("embed", ("context", "fsdp")),
    ("mlp", "tensor"),
    ("heads", "tensor"),
    ("kv", "tensor"),
    ("norm", None),
    ("conv_batch", "data"),
    ("out_channels", "tensor"),
    ("conv_out", "context"),
    ("conv_in", None),
)

_DEFAULT_VAE_LOGICAL_AXIS_RULES = (
    ("activation_batch", "redundant"),
    ("activation_length", "vae_spatial"),
    ("activation_heads", None),
    ("activation_kv_length", None),
    ("embed", None),
    ("heads", None),
    ("norm", None),
    ("conv_batch", "redundant"),
    ("out_channels", "vae_spatial"),
    ("conv_out", "vae_spatial"),
    ("conv_in", "vae_spatial"),
)

_DEFAULT_TEXT_ENCODER_LOGICAL_AXIS_RULES = (
    ("vocab", ("data", "fsdp", "context", "tensor")),
    ("heads", ("data", "fsdp", "context", "tensor")),
    ("mlp", ("data", "fsdp", "context", "tensor")),
    ("activation_heads", ("data", "fsdp", "context", "tensor")),
    ("activation_mlp", ("data", "fsdp", "context", "tensor")),
    ("embed", None),
    ("norm", None),
    ("activation_batch", None),
    ("activation_length", None),
    ("activation_embed", None),
)


def _resolve_precision(precision: Any) -> jax.lax.Precision | None:
  """Converts a config precision string (e.g. 'DEFAULT', 'HIGHEST') or enum to `jax.lax.Precision`."""
  if precision is None or isinstance(precision, jax.lax.Precision):
    return precision
  if isinstance(precision, str):
    return jax.lax.Precision[precision.upper()] if precision else None
  return precision


def _cache_spec_tuple(arr: jax.Array) -> tuple[Any, ...]:
  """Extracts a 5-tuple `PartitionSpec` from a cache array's `NamedSharding`."""
  shd = getattr(arr, "sharding", None)
  if isinstance(shd, NamedSharding):
    spec = tuple(shd.spec)
    return spec + (None,) * (5 - len(spec))
  return (None,) * 5


@partial(
    jax.jit,
    donate_argnums=(8, 9),
    static_argnames=("max_attention_size", "kv_spec_tuple", "local_attn_size", "sink_size"),
)
def _dit_step_jit(
    graphdef,
    params,
    rest_state,
    cur_latent: jax.Array,
    t_arr: jax.Array,
    prompt_embeds: jax.Array,
    cur_cond: jax.Array,
    cur_cam: jax.Array | None,
    kv_cache: transformer_lingbot.LingBotKVCache,
    cross_cache: transformer_lingbot.LingBotCrossAttnCache,
    cur_start_i32: jax.Array,
    max_attention_size: int,
    kv_spec_tuple: tuple[Any, ...],
    local_attn_size: int,
    sink_size: int,
):
  """Runs one JIT-compiled causal DiT step and restores cache sharding constraints."""
  model = nnx.merge(graphdef, params, rest_state)
  flow_pred, next_kv, next_cross = model(
      cur_latent,
      t_arr,
      prompt_embeds,
      condition=cur_cond,
      c2ws_plucker_emb=cur_cam,
      kv_cache=kv_cache,
      crossattn_cache=cross_cache,
      current_start=cur_start_i32,
      max_attention_size=max_attention_size,
      local_attn_size=local_attn_size,
      sink_size=sink_size,
  )
  if not jax.sharding.get_abstract_mesh().empty:
    kv_spec = P(*kv_spec_tuple)
    next_kv = transformer_lingbot.LingBotKVCache(
        k=jax.lax.with_sharding_constraint(next_kv.k, kv_spec),
        v=jax.lax.with_sharding_constraint(next_kv.v, kv_spec),
        global_end_index=jax.lax.with_sharding_constraint(next_kv.global_end_index, P()),
        local_end_index=jax.lax.with_sharding_constraint(next_kv.local_end_index, P()),
    )
    next_cross = transformer_lingbot.LingBotCrossAttnCache(
        k=jax.lax.with_sharding_constraint(next_cross.k, kv_spec),
        v=jax.lax.with_sharding_constraint(next_cross.v, kv_spec),
        is_init=jax.lax.with_sharding_constraint(next_cross.is_init, P()),
    )
  return flow_pred, next_kv, next_cross


@jax.jit
def _t5_encode_jit(graphdef, state, input_ids: jax.Array, attention_mask: jax.Array) -> jax.Array:
  prompt_embeds = nnx.merge(graphdef, state)(input_ids, attention_mask)
  out = prompt_embeds * attention_mask[..., None].astype(prompt_embeds.dtype)
  if not jax.sharding.get_abstract_mesh().empty:
    out = jax.lax.with_sharding_constraint(out, P())
  return out


@jax.jit
def _vae_encode_jit(graphdef, state, rest_state, video_bthwc: jax.Array) -> jax.Array:
  wan_vae = nnx.merge(graphdef, state, rest_state)
  out = wan_vae.encode(video_bthwc, AutoencoderKLWanCache(wan_vae), return_dict=False)[0].mode()
  if not jax.sharding.get_abstract_mesh().empty:
    out = jax.lax.with_sharding_constraint(out, P())
  return out


@jax.jit
def _vae_decode_jit(graphdef, state, rest_state, z_bthwc: jax.Array) -> jax.Array:
  wan_vae = nnx.merge(graphdef, state, rest_state)
  out = wan_vae.decode(z_bthwc, AutoencoderKLWanCache(wan_vae), return_dict=False)[0]
  if not jax.sharding.get_abstract_mesh().empty:
    out = jax.lax.with_sharding_constraint(out, P())
  return out


@partial(jax.jit, static_argnames=("shape",))
def _sample_normal_replicated(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
  """Samples a float32 standard normal array replicated across the active mesh (multi-host safe)."""
  out = jax.random.normal(key, shape, dtype=jnp.float32)
  if not jax.sharding.get_abstract_mesh().empty:
    out = jax.lax.with_sharding_constraint(out, P())
  return out


def _load_pil_rgb(image: str | os.PathLike[str] | PIL.Image.Image | np.ndarray) -> PIL.Image.Image:
  """Loads an image path, PIL image, or NumPy array and converts it to RGB."""
  if isinstance(image, PIL.Image.Image):
    return image.convert("RGB")
  if isinstance(image, (str, os.PathLike)):
    return PIL.Image.open(os.fspath(image)).convert("RGB")
  arr = np.asarray(image)
  if arr.dtype != np.uint8:
    if arr.min() < 0.0:
      arr = np.clip((arr + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    else:
      arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
  return PIL.Image.fromarray(arr, mode="RGB")


def _load_npy_float32(val: np.ndarray | str | os.PathLike[str], label: str) -> np.ndarray:
  """Loads a numeric array directly or from a `.npy` file path."""
  if isinstance(val, (str, os.PathLike)):
    path = os.fspath(val)
    if not os.path.isfile(path):
      raise FileNotFoundError(f"Camera conditioning {label} file does not exist: {path!r}")
    return np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
  return np.asarray(val, dtype=np.float32)


class LingBotPipeline(DiffusionPipeline):
  """Chunked causal world-model video generation pipeline for single- and dual-expert LingBot checkpoints.

  In single-expert checkpoints (`transformer_2 is None`, e.g. `lingbot-world-fast`), `transformer`
  executes all denoising timesteps. In dual-expert checkpoints (`transformer_2 is not None`),
  `transformer` serves as the high-noise expert (`t >= boundary_timestep`) and `transformer_2`
  serves as the low-noise expert (`t < boundary_timestep`).
  """

  _transformer_keys = ["transformer", "transformer_2"]
  # TODO: Enable AOT warmup when cached_jit can preserve _dit_step_jit's donation of both KV caches (args 8, 9).
  supports_aot_warmup = False

  def __init__(
      self,
      *,
      config: DiffusionConfig,
      mesh: Mesh,
      vae_mesh: Mesh,
      transformer: transformer_lingbot.LingBotModel | None = None,
      transformer_2: transformer_lingbot.LingBotModel | None = None,
      vae: AutoencoderKLWan | None = None,
      vae_cache: AutoencoderKLWanCache | None = None,
      text_encoder: UMT5EncoderModel | None = None,
      tokenizer: Any = None,
      scheduler: FlowMatchLingBotScheduler | None = None,
  ):
    self.config = config
    self.mesh = mesh
    self.vae_mesh = vae_mesh
    self.transformer = transformer
    self.transformer_2 = transformer_2
    self.vae = vae
    self.vae_cache = vae_cache
    self.text_encoder = text_encoder
    self.tokenizer = tokenizer
    self.scheduler = scheduler
    if self.vae is not None:
      self.vae_scale_factor_temporal = int(self.vae.scale_factor_temporal)
      self.vae_scale_factor_spatial = int(self.vae.scale_factor_spatial)
    else:
      self.vae_scale_factor_temporal = 4
      self.vae_scale_factor_spatial = 8

  @staticmethod
  def _build_mesh(config: DiffusionConfig) -> Mesh:
    """Builds the 4D Wan device mesh from `config.device` (allowing host-local sub-meshes in single-process runs)."""
    dev_cfg = config.device
    axes = tuple(dev_cfg.mesh_axes)
    ici_vals = [int(getattr(dev_cfg, f"ici_{ax}_parallelism")) for ax in axes]
    dcn_vals = [int(getattr(dev_cfg, f"dcn_{ax}_parallelism")) for ax in axes]
    if all(v > 0 for v in ici_vals) and all(v in (-1, 1) for v in dcn_vals):
      ici_prod = math.prod(ici_vals)
      devices = jax.devices()
      # Host-local sub-mesh (e.g. a 1-device mesh on a 4-device CPU host) is only valid single-process; multi-host
      # jobs always go through `create_wan_mesh`, which validates device counts against the physical topology.
      if ici_prod < len(devices) and int(dev_cfg.num_slices) <= 1 and jax.process_count() == 1:
        return Mesh(np.array(devices[:ici_prod]).reshape(*ici_vals), axes)
    return create_wan_mesh(dev_cfg)

  @staticmethod
  def _build_vae_mesh(
      mesh: Mesh,
      config: DiffusionConfig,
      base_dim: int = 96,
      spatial_scale: int = 8,
  ) -> Mesh:
    """Builds the 2D `(redundant, vae_spatial)` mesh used by the Wan VAE."""
    num_devices = mesh.devices.size
    vae_cfg = config.autoencoder
    if bool(vae_cfg.replicate_vae) or num_devices == 1:
      return Mesh(mesh.devices.reshape(num_devices, 1), VAE_MESH_AXES)
    vae_spatial = int(vae_cfg.vae_spatial)
    if vae_spatial > 0 and num_devices % vae_spatial == 0:
      return Mesh(mesh.devices.reshape(num_devices // vae_spatial, vae_spatial), VAE_MESH_AXES)
    cfg_w = int(config.pipeline.width or 832)
    if base_dim % num_devices == 0 and (cfg_w // spatial_scale) % num_devices == 0:
      return Mesh(mesh.devices.reshape(1, num_devices), VAE_MESH_AXES)
    return Mesh(mesh.devices.reshape(num_devices, 1), VAE_MESH_AXES)

  @classmethod
  def _load_dit_expert(
      cls,
      mesh: Mesh,
      config: DiffusionConfig,
      restored_ckpt: dict[str, Any],
      subfolder: str,
  ) -> transformer_lingbot.LingBotModel:
    """Instantiates one sharded `LingBotModel` expert abstractly and loads its Orbax parameters."""
    ckpt_state, dit_cfg = _restored_component(restored_ckpt, subfolder, transformer_lingbot.LingBotModel)
    dit_cfg = dict(dit_cfg)
    tf_cfg = config.transformer
    ckpt_scan = dit_cfg.pop("scan_layers", None)
    scan_layers = bool(tf_cfg.scan_layers) if ckpt_scan is None else bool(ckpt_scan)
    dit_cfg["patch_size"] = tuple(dit_cfg.get("patch_size", (1, 2, 2)))
    cfg_local = getattr(tf_cfg, "local_attn_size", None)
    if cfg_local is not None:
      dit_cfg["local_attn_size"] = int(cfg_local)
    cfg_sink = getattr(tf_cfg, "sink_size", None)
    if cfg_sink is not None:
      dit_cfg["sink_size"] = int(cfg_sink)

    rules = tuple(config.device.logical_axis_rules or _DEFAULT_LINGBOT_LOGICAL_AXIS_RULES)
    sharding = WanSharding.from_rules(rules, WAN_MESH_AXES)
    weights_dtype = jnp.dtype(tf_cfg.weights_dtype)
    act_dtype = jnp.dtype(tf_cfg.activations_dtype)
    precision = _resolve_precision(tf_cfg.precision)
    attention = str(tf_cfg.attention or "dot_product")

    init_kwargs: dict[str, Any] = {
        **dit_cfg,
        "scan_layers": scan_layers,
        "dtype": act_dtype,
        "weights_dtype": weights_dtype,
        "precision": precision,
        "attention": attention,
        "sharding": sharding,
        "mesh": mesh,
    }
    with jax.set_mesh(mesh):
      abstract_dit = nnx.eval_shape(lambda: transformer_lingbot.LingBotModel(**init_kwargs, rngs=nnx.Rngs(0)))
      graphdef, param_state, rest_state = nnx.split(abstract_dit, nnx.Param, ...)
      if jax.tree.leaves(rest_state):

        @jax.jit
        def _init_rest():
          _, _, non_params = nnx.split(transformer_lingbot.LingBotModel(**init_kwargs, rngs=nnx.Rngs(0)), nnx.Param, ...)
          return non_params

        rest_state = _init_rest()

      logical_shardings = dict(nnx.to_flat_state(state_shardings(param_state, mesh)))
      flat_state = dict(nnx.to_flat_state(param_state))
      raw_params = ckpt_state["params"] if "params" in ckpt_state else ckpt_state
      cast_flat: dict[tuple[Any, ...], np.ndarray] = {}
      for path, val in flax.traverse_util.flatten_dict(raw_params).items():
        int_path = _to_int_path(path[:-1] if path[-1] == "value" else path)
        if int_path not in flat_state:
          raise ValueError(f"Checkpoint {subfolder} param {int_path} is not a LingBotModel param.")
        tgt_dtype = np.dtype(flat_state[int_path].value.dtype)
        arr = np.asarray(val)
        cast_flat[int_path] = arr.astype(tgt_dtype) if arr.dtype != tgt_dtype else arr
      if len(cast_flat) != len(flat_state):
        missing = sorted(set(flat_state) - set(cast_flat))
        raise ValueError(f"Checkpoint {subfolder}_state misses {len(missing)} params, e.g. {missing[:3]}.")

      flat_state = put_params_into_state(
          flat_state,
          flax.traverse_util.unflatten_dict(cast_flat),
          logical_shardings,
          mesh,
          restored_checkpoint=True,
          subfolder=subfolder,
      )
      return nnx.merge(graphdef, nnx.from_flat_state(flat_state), rest_state)

  @staticmethod
  def _load_tokenizer(config: DiffusionConfig, ckpt_dir: str) -> Any:
    """Loads the UMT5 tokenizer from an explicit path, local checkpoint subdir, or Hugging Face repo."""
    explicit_path = str(getattr(config.text_encoder, "tokenizer_path", "") or "")
    if explicit_path:
      if "://" in explicit_path:
        raise ValueError(
            f"Configured tokenizer_path {explicit_path!r} is a URI; "
            "AutoTokenizer requires a local directory or Hugging Face repo ID."
        )
      is_dir = os.path.isdir(explicit_path)
      return AutoTokenizer.from_pretrained(explicit_path, local_files_only=is_dir, trust_remote_code=False)

    # Local subdirectories under `ckpt_dir` are local-only so a relative checkpoint dir never triggers a Hub lookup.
    candidates = [
        (os.path.join(ckpt_dir, "google", "umt5-xxl") if ckpt_dir else "", False),
        (os.path.join(ckpt_dir, "tokenizer") if ckpt_dir else "", False),
        (str(config.pipeline.pretrained_model_name_or_path or ""), True),
    ]
    last_err: Exception | None = None
    for cand, may_resolve_remotely in candidates:
      if not cand or "://" in cand:
        continue
      is_dir = os.path.isdir(cand)
      if not is_dir and not may_resolve_remotely:
        continue
      try:
        return AutoTokenizer.from_pretrained(cand, local_files_only=is_dir, trust_remote_code=False)
      except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        last_err = exc
    raise ValueError(f"Failed to load UMT5 tokenizer from candidates {[c for c, _ in candidates]!r}: {last_err}")

  @classmethod
  def from_checkpoint(
      cls,
      config: DiffusionConfig,
      checkpoint_dir: str | os.PathLike[str] | None = None,
      restored_checkpoint: dict[str, Any] | None = None,
      vae_only: bool = False,
      load_vae: bool | None = None,
      load_text_encoder: bool | None = None,
      load_transformer: bool | None = None,
      load_scheduler: bool | None = None,
  ) -> "LingBotPipeline":
    """Loads `LingBotPipeline` from a converted Orbax checkpoint directory or pre-restored dictionary."""
    if checkpoint_dir is not None and not config.checkpoint.checkpoint_directory:
      config = config.model_copy(deep=True)
      config.checkpoint.checkpoint_directory = os.fspath(checkpoint_dir)
    return super().from_checkpoint(
        config,
        checkpoint_dir=os.fspath(checkpoint_dir) if checkpoint_dir is not None else None,
        restored_checkpoint=restored_checkpoint,
        vae_only=vae_only,
        load_vae=load_vae,
        load_text_encoder=load_text_encoder,
        load_transformer=load_transformer,
        load_scheduler=load_scheduler,
    )

  @classmethod
  def _load_and_init(
      cls,
      config: DiffusionConfig,
      restored_checkpoint: dict[str, Any] | None = None,
      load_vae: bool = True,
      load_text_encoder: bool = True,
      load_transformer: bool = True,
      load_scheduler: bool = True,
  ) -> tuple["LingBotPipeline", transformer_lingbot.LingBotModel | None, transformer_lingbot.LingBotModel | None]:
    """Loads requested DiT experts, VAE, UMT5 text encoder, tokenizer, and scheduler onto meshes."""
    if restored_checkpoint is None:
      raise ValueError("LingBotPipeline._load_and_init requires `restored_checkpoint`.")

    mesh = cls._build_mesh(config)
    vae_meta = restored_checkpoint.get("vae_config", {})
    vae_base_dim = int(vae_meta.get("base_dim", 96))
    default_spatial_scale = 2 ** len(vae_meta.get("temperal_downsample", [False, True, True]))
    vae_spatial_scale = int(vae_meta.get("scale_factor_spatial") or default_spatial_scale)
    vae_mesh = cls._build_vae_mesh(mesh, config, base_dim=vae_base_dim, spatial_scale=vae_spatial_scale)
    rngs = nnx.Rngs(jax.random.key(int(config.trainer.seed)))

    transformer: transformer_lingbot.LingBotModel | None = None
    transformer_2: transformer_lingbot.LingBotModel | None = None
    if load_transformer:
      transformer = cls._load_dit_expert(mesh, config, restored_checkpoint, subfolder="transformer")
      if "transformer_2_state" in restored_checkpoint:
        transformer_2 = cls._load_dit_expert(mesh, config, restored_checkpoint, subfolder="transformer_2")

    vae: AutoencoderKLWan | None = None
    vae_cache: AutoencoderKLWanCache | None = None
    if load_vae:
      vae_cfg = config.autoencoder
      if not vae_cfg.vae_logical_axis_rules:
        vae_cfg = vae_cfg.model_copy(update={"vae_logical_axis_rules": _DEFAULT_VAE_LOGICAL_AXIS_RULES})
      with jax.set_mesh(vae_mesh):
        vae, vae_cache = WanPipeline.load_vae(
            devices_array=vae_mesh.devices,
            mesh=vae_mesh,
            rngs=rngs,
            config=vae_cfg,
            weights_dtype=vae_cfg.vae_weights_dtype,
            restored_checkpoint=restored_checkpoint,
        )

    text_encoder: UMT5EncoderModel | None = None
    tokenizer: Any = None
    if load_text_encoder:
      te_cfg = config.text_encoder
      if not te_cfg.text_encoder_logical_axis_rules:
        te_cfg = te_cfg.model_copy(update={"text_encoder_logical_axis_rules": _DEFAULT_TEXT_ENCODER_LOGICAL_AXIS_RULES})
      with jax.set_mesh(mesh):
        text_encoder = WanPipeline.load_text_encoder(
            mesh=mesh,
            rngs=rngs,
            config=te_cfg,
            restored_checkpoint=restored_checkpoint,
        )
      ckpt_dir = str(config.checkpoint.checkpoint_directory or config.pipeline.pretrained_model_name_or_path or "")
      tokenizer = cls._load_tokenizer(config, ckpt_dir)

    scheduler: FlowMatchLingBotScheduler | None = None
    if load_scheduler:
      scheduler = FlowMatchLingBotScheduler(
          num_train_timesteps=int(getattr(config.scheduler, "num_train_timesteps", 1000)),
          shift=1.0,
      )

    pipeline = cls(
        config=config,
        mesh=mesh,
        vae_mesh=vae_mesh,
        vae=vae,
        vae_cache=vae_cache,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        scheduler=scheduler,
    )
    return pipeline, transformer, transformer_2

  def encode_prompt(
      self,
      prompt: str | Sequence[str],
      max_sequence_length: int | None = None,
  ) -> jax.Array:
    """Tokenizes and encodes `prompt` with `UMT5EncoderModel`, zeroing padded positions."""
    if self.text_encoder is None or self.tokenizer is None:
      raise RuntimeError("Text encoder and tokenizer are not loaded on this pipeline.")
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    clean_prompts = [prompt_clean(p) for p in prompts]
    max_seq = int(
        max_sequence_length if max_sequence_length is not None else self.config.text_encoder.max_sequence_length
    )
    if self.transformer is not None:
      max_seq = min(max_seq, int(self.transformer.text_len))
    tok_out = self.tokenizer(
        clean_prompts,
        padding="max_length",
        max_length=max_seq,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="np",
    )
    dit_replicated = NamedSharding(self.mesh, P())
    input_ids = device_put_replicated(np.asarray(tok_out.input_ids), dit_replicated)
    attention_mask = device_put_replicated(np.asarray(tok_out.attention_mask), dit_replicated)
    te_gdef, te_state = nnx.split(self.text_encoder)
    with jax.set_mesh(self.mesh):
      return _t5_encode_jit(te_gdef, te_state, input_ids, attention_mask)

  def _resolve_conditioning_inputs(
      self,
      *,
      poses: np.ndarray | str | os.PathLike[str] | None,
      intrinsics: np.ndarray | str | os.PathLike[str] | None,
      wasd_action: np.ndarray | str | os.PathLike[str] | None,
      action_path: str | os.PathLike[str] | None,
  ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
    """Resolves camera/action conditioning arrays from direct args or an `action_path` directory.

    Supported formats:
    1. Direct arrays or `.npy` file paths via `(poses, intrinsics)` and optional `wasd_action`
       (or `config.poses_path`, `config.intrinsics_path`, `config.wasd_action_path`).
    2. A directory `action_path` (or `config.action_path`) containing `poses.npy`, `intrinsics.npy`,
       and (for `control_type='act'`) `action.npy` (`(N, 4)` float32).
    """
    pipe_cfg = self.config.pipeline
    eff_poses = poses if poses is not None else (getattr(pipe_cfg, "poses_path", "") or None)
    eff_intr = intrinsics if intrinsics is not None else (getattr(pipe_cfg, "intrinsics_path", "") or None)
    eff_wasd = wasd_action if wasd_action is not None else (getattr(pipe_cfg, "wasd_action_path", "") or None)
    eff_action_dir = (
        os.fspath(action_path) if action_path is not None else str(getattr(pipe_cfg, "action_path", "") or "")
    )

    poses_arr = _load_npy_float32(eff_poses, "poses") if eff_poses is not None else None
    intr_arr = _load_npy_float32(eff_intr, "intrinsics") if eff_intr is not None else None
    wasd_arr = _load_npy_float32(eff_wasd, "wasd_action") if eff_wasd is not None else None

    from_action_dir = False
    if eff_action_dir:
      if not os.path.isdir(eff_action_dir):
        raise FileNotFoundError(
            f"action_path must be an existing directory containing poses.npy and intrinsics.npy, got {eff_action_dir!r}"
        )
      if poses_arr is None and intr_arr is None:
        poses_arr = _load_npy_float32(os.path.join(eff_action_dir, "poses.npy"), "poses")
        intr_arr = _load_npy_float32(os.path.join(eff_action_dir, "intrinsics.npy"), "intrinsics")
        from_action_dir = True
      act_file = os.path.join(eff_action_dir, "action.npy")
      if wasd_arr is None and os.path.isfile(act_file):
        wasd_arr = _load_npy_float32(act_file, "action")

    if (poses_arr is None) != (intr_arr is None):
      raise ValueError("Camera conditioning requires both poses and intrinsics together; received only one of them.")
    if wasd_arr is not None and poses_arr is None:
      raise ValueError(
          "wasd_action requires poses and intrinsics (or an action_path directory containing "
          "poses.npy, intrinsics.npy, and action.npy)."
      )

    ctrl_mode = getattr(self.transformer, "control_type", "cam")
    if ctrl_mode == "act" and poses_arr is not None and wasd_arr is None:
      raise ValueError(
          "control_type='act' checkpoints require a numeric (N, 4) wasd_action array alongside poses/intrinsics "
          "(pass `wasd_action` or include `action.npy` inside `action_path`)."
      )
    wasd_cond = wasd_arr if ctrl_mode == "act" else None
    return poses_arr, intr_arr, wasd_cond, from_action_dir

  def run_from_config(self, config, scheduler_config, prompt, negative_prompt, *, num_inference_steps: int):
    """Run the distilled schedule and convert signed RGB to [0, 1] only for video export."""
    del negative_prompt  # The distilled model does not use classifier-free guidance.
    if config.model_name == "lingbot-world-base-cam":
      raise ValueError(
          "model_name='lingbot-world-base-cam' requires bidirectional 40-step UniPC+CFG WanI2V "
          "inference, whereas LingBotPipeline implements causal distilled WanI2VFast ('lingbot-world-fast')."
      )
    timesteps = scheduler_config.timesteps_index
    if num_inference_steps > 0:
      timesteps = timesteps[:num_inference_steps]
    videos = self(
        prompt=prompt,
        image=config.image_path,
        height=config.height if config.height > 0 else None,
        width=config.width if config.width > 0 else None,
        num_frames=config.num_frames,
        shift=scheduler_config.flow_shift,
        timesteps_index=timesteps,
    )
    return np.clip((np.asarray(videos, dtype=np.float32) + 1.0) * 0.5, 0.0, 1.0)

  def __call__(
      self,
      prompt: str | Sequence[str],
      image: str | os.PathLike[str] | PIL.Image.Image | np.ndarray,
      poses: np.ndarray | str | os.PathLike[str] | None = None,
      intrinsics: np.ndarray | str | os.PathLike[str] | None = None,
      *,
      wasd_action: np.ndarray | str | os.PathLike[str] | None = None,
      action_path: str | os.PathLike[str] | None = None,
      local_attn_size: int | None = None,
      sink_size: int | None = None,
      num_frames: int | None = None,
      height: int | None = None,
      width: int | None = None,
      max_area: int | None = None,
      chunk_size: int | None = None,
      shift: float | None = None,
      timesteps_index: Sequence[int] | None = None,
      boundary_timestep: float | None = None,
      max_sequence_length: int | None = None,
      seed: int | None = None,
      noise: np.ndarray | jax.Array | None = None,
      step_noises: np.ndarray | jax.Array | None = None,
      height_org: int = 480,
      width_org: int = 832,
      output_type: str = "np",
  ) -> np.ndarray | jax.Array:
    """Generates an action/camera-conditioned video using chunked causal rollout and `t = 0` clean KV commits."""
    if self.transformer is None or self.vae is None or self.scheduler is None:
      raise RuntimeError("LingBotPipeline requires transformer, vae, and scheduler to run generation.")
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    batch_size = len(prompts)

    t_scale = self.vae_scale_factor_temporal
    s_scale = self.vae_scale_factor_spatial
    pipe_cfg = self.config.pipeline
    raw_f = int(num_frames if num_frames is not None else pipe_cfg.num_frames)
    c_size = int(chunk_size if chunk_size is not None else getattr(pipe_cfg, "chunk_size", 3))
    if raw_f < 1:
      raise ValueError(f"num_frames must be >= 1, got {raw_f}.")
    if c_size <= 0:
      raise ValueError(f"chunk_size must be > 0, got {c_size}.")
    eff_local_attn = int(local_attn_size) if local_attn_size is not None else int(self.transformer.local_attn_size)
    eff_sink = int(sink_size) if sink_size is not None else int(self.transformer.sink_size)
    transformer_lingbot._validate_local_attn_and_sink(eff_local_attn, eff_sink)  # pylint: disable=protected-access
    if eff_local_attn != -1 and eff_local_attn < eff_sink + c_size:
      # A rolling KV window must hold the sink frames plus one full chunk; smaller windows either cannot fit the
      # chunk write or overwrite sink frames on eviction.
      raise ValueError(
          f"local_attn_size ({eff_local_attn}) must be >= sink_size + chunk_size ({eff_sink} + {c_size}) "
          "when using a rolling KV window."
      )
    poses_arr, intr_arr, wasd_cond, from_action_dir = self._resolve_conditioning_inputs(
        poses=poses,
        intrinsics=intrinsics,
        wasd_action=wasd_action,
        action_path=action_path,
    )

    aligned_raw_f = ((raw_f - 1) // t_scale) * t_scale + 1
    if from_action_dir and poses_arr is not None and len(poses_arr) < aligned_raw_f:
      aligned_raw_f = ((len(poses_arr) - 1) // t_scale) * t_scale + 1
    lat_f = (aligned_raw_f - 1) // t_scale + 1
    lat_f = int(lat_f - (lat_f % c_size))
    if lat_f <= 0:
      raise ValueError(
          f"Aligned latent frame count must be positive, got lat_f={lat_f} "
          f"for num_frames={raw_f}, chunk_size={c_size}"
      )
    rope_frames = lat_f // int(self.transformer.patch_size[0])
    if rope_frames > int(self.transformer.rope_max_seq_len):
      # The RoPE frame offset is a `dynamic_slice`, which would silently clamp past the table instead of failing.
      raise ValueError(
          f"Rollout spans {rope_frames} latent frames, more than rope_max_seq_len="
          f"{self.transformer.rope_max_seq_len}; reduce num_frames or raise rope_max_seq_len."
      )
    real_f = (lat_f - 1) * t_scale + 1

    if (height is None) != (width is None):
      raise ValueError(f"Pass both height and width, or neither (got height={height}, width={width}).")
    pil_img = _load_pil_rgb(image)
    patch_h, patch_w = int(self.transformer.patch_size[1]), int(self.transformer.patch_size[2])
    if height is not None and width is not None:
      h, w = int(height), int(width)
    else:
      area = int(max_area if max_area is not None else getattr(pipe_cfg, "max_area", 399360))
      aspect = pil_img.height / pil_img.width
      lat_h_auto = round(math.sqrt(area * aspect) // s_scale // patch_h * patch_h)
      lat_w_auto = round(math.sqrt(area / aspect) // s_scale // patch_w * patch_w)
      h, w = lat_h_auto * s_scale, lat_w_auto * s_scale
    spatial_align_h, spatial_align_w = s_scale * patch_h, s_scale * patch_w
    if h <= 0 or w <= 0 or h % spatial_align_h or w % spatial_align_w:
      raise ValueError(
          f"height ({h}) and width ({w}) must be positive multiples of ({spatial_align_h}, {spatial_align_w})."
      )
    lat_h, lat_w = h // s_scale, w // s_scale
    vae_spatial = int(dict(self.vae_mesh.shape).get("vae_spatial", 1))
    if lat_w % vae_spatial:
      raise ValueError(
          f"Latent width {lat_w} (width={w}) is not divisible by the VAE spatial mesh axis ({vae_spatial}); "
          "pick a width whose latent width divides evenly, or set replicate_vae=True."
      )

    dit_dtype = jnp.dtype(self.config.transformer.activations_dtype)
    vae_dtype = jnp.dtype(self.config.autoencoder.vae_dtype)
    vae_replicated = NamedSharding(self.vae_mesh, P())
    dit_replicated = NamedSharding(self.mesh, P())

    prompt_embeds = self.encode_prompt(prompts, max_sequence_length=max_sequence_length).astype(dit_dtype)

    img_arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    img_chw = (np.transpose(img_arr, (2, 0, 1)) - 0.5) / 0.5
    img_resized = camera_lingbot.resize_bicubic_torch_compat(img_chw, (h, w))
    img_hwc = np.transpose(img_resized, (1, 2, 0))
    vid_cond = np.zeros((batch_size, real_f, h, w, 3), dtype=np.float32)
    vid_cond[:, 0] = img_hwc[None, ...]

    vid_cond_jax = device_put_replicated(vid_cond, vae_replicated).astype(vae_dtype)
    with jax.set_mesh(self.vae_mesh):
      vae_gdef, vae_state, vae_rest = nnx.split(self.vae, nnx.Param, ...)
      mu_bthwc = _vae_encode_jit(vae_gdef, vae_state, vae_rest, vid_cond_jax)

    z_dim = int(self.vae.z_dim)
    latents_mean_jnp = device_put_replicated(
        np.asarray(self.vae.latents_mean[:z_dim], dtype=np.float32).reshape(1, z_dim, 1, 1, 1),
        dit_replicated,
    )
    latents_std_jnp = device_put_replicated(
        np.asarray(self.vae.latents_std[:z_dim], dtype=np.float32).reshape(1, z_dim, 1, 1, 1),
        dit_replicated,
    )
    mu_bcfhw = jnp.transpose(jax.device_put(mu_bthwc, dit_replicated).astype(jnp.float32), (0, 4, 1, 2, 3))
    del vid_cond_jax, mu_bthwc
    mu_norm = (mu_bcfhw - latents_mean_jnp) / latents_std_jnp
    msk_np = np.zeros((batch_size, t_scale, lat_f, lat_h, lat_w), dtype=np.float32)
    msk_np[:, :, 0] = 1.0
    msk = device_put_replicated(msk_np, dit_replicated)
    y_full = jax.device_put(jnp.concatenate([msk, mu_norm], axis=1).astype(dit_dtype), dit_replicated)
    del mu_bcfhw, mu_norm, msk, msk_np

    if poses_arr is not None and intr_arr is not None:
      n_poses = int(poses_arr.shape[0])
      n_poses_aligned = ((n_poses - 1) // t_scale) * t_scale + 1 if n_poses >= t_scale + 1 else n_poses
      # Match the generated video horizon (`real_f`) so poses stay aligned with `wasd_action` when truncated.
      cam_frame_num = min(real_f, n_poses_aligned)
      cam_traj = camera_lingbot.prepare_camera_conditioning(
          poses=poses_arr,
          intrinsics=intr_arr,
          frame_num=cam_frame_num,
          lat_f=lat_f,
          lat_h=lat_h,
          lat_w=lat_w,
          height_org=height_org,
          width_org=width_org,
          batch_size=batch_size,
          wasd_action=wasd_cond,
          dtype=dit_dtype,
      )
      c2ws_full: jax.Array | None = device_put_replicated(np.asarray(cam_traj.plucker_packed), dit_replicated).astype(
          dit_dtype
      )
    else:
      c2ws_full = None

    shift_val = float(shift if shift is not None else self.config.scheduler.flow_shift)
    ts_idx = tuple(
        timesteps_index
        if timesteps_index is not None
        else getattr(self.config.scheduler, "timesteps_index", (0, 179, 358, 679))
    )
    boundary = float(
        boundary_timestep if boundary_timestep is not None else getattr(pipe_cfg, "boundary_timestep", 947.0)
    )
    if 0.0 < boundary <= 1.0:
      boundary = boundary * float(self.scheduler.num_train_timesteps)
    self.scheduler.set_timesteps(
        num_train_timesteps=self.scheduler.num_train_timesteps,
        shift=shift_val,
        timesteps_index=ts_idx,
    )
    step_ts = self.scheduler.timesteps

    num_chunks = lat_f // c_size
    ps = self.transformer.patch_size
    frame_seqlen = (lat_h // ps[1]) * (lat_w // ps[2])
    kv_size = frame_seqlen * (eff_local_attn if eff_local_attn > -1 else lat_f)
    num_layers = int(self.transformer.num_layers)
    num_heads = int(self.transformer.num_heads)
    head_dim = int(self.transformer.dim) // num_heads
    text_len = int(self.transformer.text_len)
    dit_sharding = getattr(self.transformer, "sharding", None)

    with jax.set_mesh(self.mesh):
      kv_primary = transformer_lingbot.LingBotKVCache.init(
          num_layers,
          batch_size,
          kv_size,
          num_heads,
          head_dim,
          dtype=dit_dtype,
          sharding=dit_sharding,
          mesh=self.mesh,
      )
      cross_primary = transformer_lingbot.LingBotCrossAttnCache.init(
          num_layers,
          batch_size,
          text_len,
          num_heads,
          head_dim,
          dtype=dit_dtype,
          sharding=dit_sharding,
          mesh=self.mesh,
      )
      kv_spec_primary = _cache_spec_tuple(kv_primary.k)
      gdef_primary, params_primary, rest_primary = nnx.split(self.transformer, nnx.Param, ...)

      if self.transformer_2 is not None:
        dit2_sharding = getattr(self.transformer_2, "sharding", None)
        kv_secondary = transformer_lingbot.LingBotKVCache.init(
            int(self.transformer_2.num_layers),
            batch_size,
            kv_size,
            int(self.transformer_2.num_heads),
            int(self.transformer_2.dim) // int(self.transformer_2.num_heads),
            dtype=dit_dtype,
            sharding=dit2_sharding,
            mesh=self.mesh,
        )
        cross_secondary = transformer_lingbot.LingBotCrossAttnCache.init(
            int(self.transformer_2.num_layers),
            batch_size,
            int(self.transformer_2.text_len),
            int(self.transformer_2.num_heads),
            int(self.transformer_2.dim) // int(self.transformer_2.num_heads),
            dtype=dit_dtype,
            sharding=dit2_sharding,
            mesh=self.mesh,
        )
        kv_spec_secondary: tuple[Any, ...] | None = _cache_spec_tuple(kv_secondary.k)
        gdef_secondary, params_secondary, rest_secondary = nnx.split(self.transformer_2, nnx.Param, ...)
      else:
        kv_secondary = cross_secondary = kv_spec_secondary = None
        gdef_secondary = params_secondary = rest_secondary = None

      rng_key = jax.random.PRNGKey(int(seed if seed is not None else self.config.trainer.seed))
      if noise is not None:
        if isinstance(noise, jax.Array):
          noise_all = jax.device_put(noise.astype(jnp.float32), dit_replicated)
        else:
          noise_all = device_put_replicated(np.asarray(noise, dtype=np.float32), dit_replicated)
      else:
        rng_key, k_init = jax.random.split(rng_key)
        noise_all = _sample_normal_replicated(k_init, (batch_size, z_dim, lat_f, lat_h, lat_w))

      pred_chunks: list[jax.Array] = []
      t_zero = device_put_replicated(np.zeros((batch_size,), dtype=np.float32), dit_replicated)

      for chunk_id in range(num_chunks):
        f0, f1 = chunk_id * c_size, (chunk_id + 1) * c_size
        cur_latent = noise_all[:, :, f0:f1]
        cur_cond = y_full[:, :, f0:f1]
        cur_cam = c2ws_full[:, :, f0:f1] if c2ws_full is not None else None
        cur_start_i32 = device_put_replicated(
            np.asarray(chunk_id * c_size * frame_seqlen, dtype=np.int32), dit_replicated
        )

        x0 = cur_latent
        for step_i, t_cur in enumerate(step_ts):
          t_float = float(t_cur)
          t_arr = device_put_replicated(np.full((batch_size,), t_float, dtype=np.float32), dit_replicated)
          # Dual-expert: `self.transformer` handles `t >= boundary` (high-noise), `self.transformer_2` handles
          # `t < boundary` (low-noise). Single-expert (`self.transformer_2 is None`): `use_secondary` is False.
          use_secondary = (self.transformer_2 is not None) and (t_float < boundary)
          cur_latent_dit = cur_latent.astype(dit_dtype)
          if use_secondary:
            flow_pred, kv_secondary, cross_secondary = _dit_step_jit(
                gdef_secondary,
                params_secondary,
                rest_secondary,
                cur_latent_dit,
                t_arr,
                prompt_embeds,
                cur_cond,
                cur_cam,
                kv_secondary,
                cross_secondary,
                cur_start_i32,
                max_attention_size=kv_size,
                kv_spec_tuple=kv_spec_secondary,
                local_attn_size=eff_local_attn,
                sink_size=eff_sink,
            )
          else:
            flow_pred, kv_primary, cross_primary = _dit_step_jit(
                gdef_primary,
                params_primary,
                rest_primary,
                cur_latent_dit,
                t_arr,
                prompt_embeds,
                cur_cond,
                cur_cam,
                kv_primary,
                cross_primary,
                cur_start_i32,
                max_attention_size=kv_size,
                kv_spec_tuple=kv_spec_primary,
                local_attn_size=eff_local_attn,
                sink_size=eff_sink,
            )
          x0 = self.scheduler.convert_flow_pred_to_x0(flow_pred, cur_latent, t_cur)  # pyrefly: ignore[bad-argument-type]
          if step_i < len(step_ts) - 1:
            if step_noises is not None:
              step_n = step_noises[chunk_id, step_i]
              if isinstance(step_n, jax.Array):
                eps = jax.device_put(step_n.astype(jnp.float32), x0.sharding)
              else:
                eps = device_put_replicated(np.asarray(step_n, dtype=np.float32), x0.sharding)
            else:
              rng_key, k_step = jax.random.split(rng_key)
              eps = jax.device_put(_sample_normal_replicated(k_step, x0.shape), x0.sharding)
            # pyrefly: ignore[bad-argument-type]
            cur_latent = self.scheduler.add_noise(x0, eps, step_ts[step_i + 1]).astype(jnp.float32)

        pred_chunks.append(x0.astype(jnp.float32))

        if chunk_id < num_chunks - 1:
          x0_dit = x0.astype(dit_dtype)
          _, kv_primary, cross_primary = _dit_step_jit(
              gdef_primary,
              params_primary,
              rest_primary,
              x0_dit,
              t_zero,
              prompt_embeds,
              cur_cond,
              cur_cam,
              kv_primary,
              cross_primary,
              cur_start_i32,
              max_attention_size=kv_size,
              kv_spec_tuple=kv_spec_primary,
              local_attn_size=eff_local_attn,
              sink_size=eff_sink,
          )
          if self.transformer_2 is not None:
            _, kv_secondary, cross_secondary = _dit_step_jit(
                gdef_secondary,
                params_secondary,
                rest_secondary,
                x0_dit,
                t_zero,
                prompt_embeds,
                cur_cond,
                cur_cam,
                kv_secondary,
                cross_secondary,
                cur_start_i32,
                max_attention_size=kv_size,
                kv_spec_tuple=kv_spec_secondary,
                local_attn_size=eff_local_attn,
                sink_size=eff_sink,
            )

    pred_all = jnp.concatenate(pred_chunks, axis=2)
    if output_type == "latent":
      del kv_primary, cross_primary, kv_secondary, cross_secondary
      del pred_chunks, noise_all, y_full, c2ws_full, prompt_embeds
      return pred_all

    pred_rep = jax.device_put(pred_all, dit_replicated)
    del pred_all, pred_chunks, kv_primary, cross_primary, kv_secondary, cross_secondary
    del noise_all, y_full, c2ws_full, prompt_embeds
    z_denorm = pred_rep.astype(jnp.float32) * latents_std_jnp + latents_mean_jnp
    del pred_rep
    z_bthwc = jax.device_put(jnp.transpose(z_denorm, (0, 2, 3, 4, 1)).astype(vae_dtype), vae_replicated)
    del z_denorm
    with jax.set_mesh(self.vae_mesh):
      vae_gdef, vae_state, vae_rest = nnx.split(self.vae, nnx.Param, ...)
      decoded = _vae_decode_jit(vae_gdef, vae_state, vae_rest, z_bthwc)
    video_clipped = jnp.clip(decoded.astype(jnp.float32), -1.0, 1.0)
    if output_type == "jax":
      return video_clipped
    if hasattr(video_clipped, "addressable_shards") and video_clipped.addressable_shards:
      host_video = np.asarray(video_clipped.addressable_shards[0].data, dtype=np.float32)
    else:
      host_video = np.asarray(video_clipped, dtype=np.float32)
    return np.clip(host_video, -1.0, 1.0)
