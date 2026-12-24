# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""m3 model garden: one self-contained directory per model family.

Each family owns its architecture end to end:

    models/
        qwen3/
            modeling_qwen3.py  # attention, MLP, decoder layer, model

This module holds the single dispatch point (create_model) and the model
registry. There is no shared Decoder, no shared attention class, and no
model-name branching.

Models that support vLLM paged-cache serving opt into
`MODEL_VLLM_SERVING_SUPPORT`; `create_model` builds the same model class on the
serving mesh with `ServingSharding` and `PagedAttentionKernel`.
"""

from collections.abc import Callable
import importlib
import sys

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core import moe as _m3_moe
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.model_config import ModelConfig
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next  # pylint: disable=no-name-in-module
from maxtext.m3.models.registry import MODEL_GARDEN_REGISTRY, get_model_config
from maxtext.training_engine import engine_types


def create_glm5_3_flash_model(config, mesh=None, *, rngs, **kwargs):
  """Lazy factory for GLM-5.3-Flash to avoid eager tokamax import on CI."""
  # pylint: disable=import-outside-toplevel
  if rngs is None:
    raise ValueError("rngs must be provided as a non-None nnx.Rngs instance.")
  from maxtext.m3.models.glm5_3_flash import modeling_glm5_3_flash  # pylint: disable=g-import-not-at-top

  return modeling_glm5_3_flash.create_glm5_3_flash_model(config, mesh=mesh, rngs=rngs, **kwargs)


def create_granitemoe_model(config, mesh=None, *, rngs, **kwargs):
  """Lazy factory for GraniteMoe (`granite-3.0-1b-a400m` / `granitemoe`)."""
  # pylint: disable=import-outside-toplevel
  if rngs is None:
    raise ValueError("rngs must be provided as a non-None nnx.Rngs instance.")
  from maxtext.m3.models.granitemoe import modeling_granitemoe  # pylint: disable=g-import-not-at-top

  return modeling_granitemoe.create_granitemoe_model(config, mesh=mesh, rngs=rngs, **kwargs)


def _resolve_package_callable(spec: str, *, owner: str) -> Callable:
  """Imports `spec` (`"<module>:<function>"`, relative to this package; empty module names this package)."""
  module_name, sep, attr = spec.partition(":")
  if not sep or not attr:
    raise ValueError(f"{owner} must be '<module>:<function>' relative to {__name__}; got {spec!r}.")
  module = importlib.import_module(f"{__name__}.{module_name}") if module_name else sys.modules[__name__]
  return getattr(module, attr)


def _resolve_constructor(model_cls: type[ModelConfig]) -> Callable:
  """Imports `model_cls.MODEL_CONSTRUCTOR` (`"<module>:<function>"`, relative to this package)."""
  return _resolve_package_callable(model_cls.MODEL_CONSTRUCTOR, owner=f"{model_cls.__name__}.MODEL_CONSTRUCTOR")


_PRESETS: dict[str, ModelConfig] = {name: get_model_config(name) for name in MODEL_GARDEN_REGISTRY}

# Model constructors by name, one per `MODEL_GARDEN_REGISTRY` preset (its family's `MODEL_CONSTRUCTOR`).
MODEL_REGISTRY: dict[str, Callable] = {name: _resolve_constructor(type(cfg)) for name, cfg in _PRESETS.items()}

# Per-model capabilities derived from each preset's `ModelConfig` (the single source of truth).
MODEL_SUPPORTED_MESH_AXES: dict[str, tuple[str, ...]] = {
    name: m3_sharding.ordered_mesh_axes(cfg.supported_mesh_axes()) for name, cfg in _PRESETS.items()
}
MODEL_EXPLICIT_SHARDING_SUPPORT: frozenset[str] = frozenset(
    name for name, cfg in _PRESETS.items() if cfg.supports_explicit_sharding()
)
MODEL_MOE_EXECUTOR_SUPPORT: frozenset[str] = frozenset(name for name, cfg in _PRESETS.items() if cfg.uses_moe_executor())
# Models whose own shard_map kernel supports sharded ragged_dot across EP/TP/compound FSDP.
MODEL_SHARDED_RAGGED_DOT_SUPPORT: frozenset[str] = frozenset(
    name for name, cfg in _PRESETS.items() if cfg.supports_sharded_ragged_dot()
)
# Models whose `__call__` supports external paged `kv_caches` and `attention_metadata` for vLLM serving.
MODEL_VLLM_SERVING_SUPPORT: frozenset[str] = frozenset(
    name for name, cfg in _PRESETS.items() if cfg.supports_vllm_serving()
)
# Models whose constructors resolve `sharding_from_config(config)` rather than hardcoding a strategy class.
MODEL_SHARDING_PRESET_SUPPORT: frozenset[str] = frozenset(
    name for name, cfg in _PRESETS.items() if cfg.supports_sharding_presets()
)
# Admitted models that declare weights matched by `FSDPasDPForAttn` (MoE router `"router"` today).
MODEL_FSDP_AS_DP_FOR_ATTN_SUPPORT: frozenset[str] = frozenset(
    name for name, cfg in _PRESETS.items() if cfg.supports_fsdp_as_dp_for_attn()
)


def _unsupported_preset_fields(config, *, model_name: str) -> dict[str, object]:
  """Flags sharding_preset and compound_fsdp_ep settings not wired for `model_name`."""
  if m3_sharding.is_serving_config(config):
    return {}
  raw_preset, preset_key, compound_fsdp_ep = m3_sharding.sharding_preset_settings(config)
  bad: dict[str, object] = {}
  if model_name not in MODEL_SHARDING_PRESET_SUPPORT:
    if preset_key not in m3_sharding.M3_SHARDING_PRESET_DEFAULT_ALIASES:
      bad["sharding_preset"] = raw_preset
    if compound_fsdp_ep:
      bad["compound_fsdp_ep"] = True
  elif (
      m3_sharding.M3_SHARDING_PRESET_ALIASES.get(preset_key) in ("fsdp_as_dp_for_attn", "fsdp_as_dp_for_attn_no_rf")
      and model_name not in MODEL_FSDP_AS_DP_FOR_ATTN_SUPPORT
  ):
    bad["sharding_preset"] = raw_preset
  return bad


def _validate_model_sharding_preset(config, *, model_name: str | None = None) -> None:
  resolved_name = config.model_name if model_name is None else model_name
  if _unsupported_preset_fields(config, model_name=resolved_name):
    raw_preset, _, compound_fsdp_ep = m3_sharding.sharding_preset_settings(config)
    if resolved_name in MODEL_SHARDING_PRESET_SUPPORT:
      raise ValueError(
          f"Model {resolved_name!r} has no MLA or router weights matched by sharding_preset={raw_preset!r} "
          f"(currently active only for {sorted(MODEL_FSDP_AS_DP_FOR_ATTN_SUPPORT)})."
      )
    raise ValueError(
        f"Model {resolved_name!r} uses a custom or default-only sharding strategy and does not yet "
        f"support sharding_preset={raw_preset!r} (compound_fsdp_ep={compound_fsdp_ep!r})."
    )


def _unsupported_model_mesh_settings(config) -> dict[str, object]:
  """Flags sharding modes or parallelism axes that `config.model_name` does not implement."""
  model_name = getattr(config, "model_name", None)
  if model_name not in MODEL_SUPPORTED_MESH_AXES:
    return {}
  unsupported: dict[str, object] = {}
  allowed = set(MODEL_SUPPORTED_MESH_AXES[model_name])
  for network in ("ici", "dcn"):
    for axis in m3_sharding.MESH_AXIS_NAMES:
      if axis in allowed:
        continue
      field = m3_sharding.parallelism_field(network, axis)
      val = getattr(config, field, 1)
      if val != 1:
        unsupported[field] = val
  shard_mode = m3_sharding.get_enum(config, "shard_mode", m3_sharding.ShardMode.AUTO)
  if shard_mode != m3_sharding.ShardMode.AUTO and model_name not in MODEL_EXPLICIT_SHARDING_SUPPORT:
    unsupported["shard_mode"] = shard_mode.value
  unsupported.update(_unsupported_preset_fields(config, model_name=model_name))
  return unsupported


m3_sharding.register_model_mesh_validator(_unsupported_model_mesh_settings)
ambient_mesh_is_explicit = m3_sharding.ambient_mesh_is_explicit
end_eager_placement = m3_sharding.end_eager_placement
enter_mesh_scope = m3_sharding.enter_mesh_scope
validate_attention_config = m3_kernels.validate_attention_config
validate_moe_config = _m3_moe.validate_moe_config


def validate_model_moe_config(config, *, mesh=None) -> None:
  """Validates MoE config for driver entrypoints, enforcing backend checks on `MoEExecutor` models."""
  model_name = getattr(config, "model_name", None)
  if model_name in MODEL_REGISTRY:
    _validate_model_sharding_preset(config, model_name=model_name)
  _m3_moe.validate_moe_config(
      config,
      check_executor_backend=model_name in MODEL_MOE_EXECUTOR_SUPPORT,
      mesh=mesh,
      allow_sharded_ragged_dot=model_name in MODEL_SHARDED_RAGGED_DOT_SUPPORT,
  )


_end_eager_placement = end_eager_placement


def create_model(config, mesh, *, moe: MoEConfig | None = None, **kwargs):
  """Dispatches to a registered m3 constructor using driver configuration.

  `moe` (`TrainingConfig.moe`) passes the MoE executor settings explicitly: MoE families build their executor from
  it (resolving a `None` kernel to their family default) instead of reading legacy MoE settings on `config`. Dense
  families take no MoE settings, so only the defaults are accepted for them.

  Parameters are placed from their sharding metadata as they are created,
  which needs a mesh in scope (README rule 3). If none is in scope, the mesh
  passed is entered for construction. If one is, it must be the one passed: a
  strategy resolved against another mesh is silently replaced by full
  replication downstream, so that case is an error here. Placement ends with
  construction (`_end_eager_placement`), so what is built from the model
  afterwards does not need the mesh.
  """
  if config.model_name not in MODEL_REGISTRY:
    raise ValueError(
        f"Model {config.model_name!r} does not support the m3 backend (use_m3_model=True). "
        f"Registered models: {', '.join(sorted(MODEL_REGISTRY))}."
    )
  serving = m3_sharding.is_serving_config(config)
  if serving and config.model_name not in MODEL_VLLM_SERVING_SUPPORT:
    raise ValueError(
        f"Model {config.model_name!r} does not support m3 vLLM serving (attention={config.attention!r} with "
        f"use_m3_model=True). Supported models: {', '.join(sorted(MODEL_VLLM_SERVING_SUPPORT))}."
    )
  shard_mode = m3_sharding.get_enum(config, "shard_mode", m3_sharding.ShardMode.AUTO)
  if serving and shard_mode != m3_sharding.ShardMode.AUTO:
    raise ValueError(f"m3 vLLM serving requires shard_mode='auto'; got {shard_mode.value!r}.")
  if kwargs.get("sharding") is None:
    _validate_model_sharding_preset(config)
  if mesh is not None:
    if kwargs.get("sharding") is None:
      if serving:
        m3_sharding.check_mesh(mesh, m3_sharding.SERVING_MESH_AXIS_NAMES, required=m3_sharding.SERVING_REQUIRED_MESH_AXES)
      else:
        m3_sharding.check_mesh(mesh, MODEL_SUPPORTED_MESH_AXES[config.model_name])
    axis_types = tuple(getattr(mesh, "axis_types", ()))
    is_explicit_mesh = (
        axis_types
        and any(t == jax.sharding.AxisType.Explicit for t in axis_types)
        and not (isinstance(mesh, jax.sharding.AbstractMesh) and shard_mode == m3_sharding.ShardMode.AUTO)
    )
    if is_explicit_mesh and config.model_name not in MODEL_EXPLICIT_SHARDING_SUPPORT:
      raise ValueError(
          f"Model {config.model_name!r} does not implement shard_mode='explicit' yet "
          f"(supported models: {sorted(MODEL_EXPLICIT_SHARDING_SUPPORT)}). Use shard_mode='auto'."
      )
    if dict(mesh.shape).get("context", 1) > 1:
      cp_strategy = getattr(config, "context_parallel_strategy", "all_gather") or "all_gather"
      if str(cp_strategy).lower() != "all_gather":
        raise ValueError(
            f"m3 context parallelism only implements context_parallel_strategy='all_gather', got {cp_strategy!r}."
        )
      if bool(getattr(config, "context_parallel_load_balance", False)):
        raise ValueError(
            "m3 context parallelism requires context_parallel_load_balance=False (natural contiguous token order)."
        )
  if moe is not None:
    if config.model_name in MODEL_MOE_EXECUTOR_SUPPORT:
      kwargs["moe"] = moe
    elif moe != MoEConfig():
      raise ValueError(f"Model {config.model_name!r} has no routed experts; it takes no MoE settings, got {moe!r}.")
  constructor = MODEL_REGISTRY[config.model_name]
  with enter_mesh_scope(mesh, shard_mode=shard_mode):
    return end_eager_placement(constructor(config, mesh, **kwargs))


def calculate_glm5_3_flash_tflops_per_device(config, log: bool = True):
  """Lazy wrapper for GLM-5.3-Flash TFLOPs calculation."""
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  from maxtext.m3.models.glm5_3_flash import glm5_flops

  return glm5_flops.calculate_glm5_3_flash_tflops_per_device(config, log=log)


def calculate_granitemoe_tflops_per_device(config, log: bool = True):
  """Lazy wrapper for GraniteMoe TFLOPs calculation."""
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  from maxtext.m3.models.granitemoe import utils_granitemoe

  return utils_granitemoe.calculate_granitemoe_tflops_per_device(config, log=log)


# Per-model TFLOPs calculators resolved from each preset family's `FLOPS_CALCULATOR`.
MODEL_FLOPS_REGISTRY: dict[str, Callable] = {
    name: _resolve_package_callable(cfg.FLOPS_CALCULATOR, owner=f"{type(cfg).__name__}.FLOPS_CALCULATOR")
    for name, cfg in _PRESETS.items()
    if cfg.FLOPS_CALCULATOR
}


def calculate_tflops_per_device(config, log: bool = True):
  """Calculates per-device training TFLOPs for registered m3 models."""
  if config.model_name not in MODEL_FLOPS_REGISTRY:
    raise ValueError(
        "TFLOPs calculation not implemented for m3 model"
        f" {config.model_name!r}. Registered models:"
        f" {', '.join(sorted(MODEL_FLOPS_REGISTRY))}."
    )
  return MODEL_FLOPS_REGISTRY[config.model_name](config, log=log)


def configure_glm5_3_flash_engine(engine):
  """Lazy wrapper for GLM-5.3-Flash training engine configuration."""
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  from maxtext.m3.models.glm5_3_flash import glm5_train

  return glm5_train.configure_glm5_engine(engine)


def configure_granitemoe_engine(engine):
  """Lazy wrapper for GraniteMoe training engine configuration."""
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  from maxtext.m3.models.granitemoe import utils_granitemoe

  return utils_granitemoe.configure_granitemoe_engine(engine)


def qwen3_8_engine_loss_fn(
    model,
    config,
    data,
    dropout_rng=None,
    params=None,
    *,
    is_train: bool,
):
  """`MaxTextTrainingEngine` loss adapter computing CE, router load-balancing, and train-only MTP losses."""
  del dropout_rng, params
  inputs = data["inputs"]
  targets = data["targets"]
  targets_seg = data.get("targets_segmentation")
  targets_loss_mask = data.get("targets_loss_mask")
  inputs_seg = data.get("inputs_segmentation")
  inputs_pos = data.get("inputs_position")

  target_mask = (targets_seg != 0).astype(jnp.float32) if targets_seg is not None else None
  if targets_loss_mask is not None:
    loss_mask = (targets_loss_mask != 0).astype(jnp.float32)
    target_mask = loss_mask if target_mask is None else (target_mask * loss_mask)

  # SFT target masks apply to CE/MTP loss only; MoE router load-balancing covers all non-padding input tokens.
  router_mask = (
      (inputs_seg != 0).astype(jnp.float32) if inputs_seg is not None else jnp.ones_like(inputs, dtype=jnp.float32)
  )

  eff_mask = target_mask
  if inputs_seg is not None:
    seg_valid = (inputs_seg != 0).astype(jnp.float32)
    eff_mask = seg_valid if eff_mask is None else (eff_mask * seg_valid)
  total_weights = jnp.sum(eff_mask) if eff_mask is not None else jnp.array(targets.size, dtype=jnp.float32)

  cfg = modeling_qwen3_8_flash_next.Qwen3_8FlashNextConfig.from_config(config) if config is not None else None
  router_aux_coeff = float(cfg.router_aux_loss_coef) if cfg is not None else None
  mtp_loss_coeff = float(cfg.mtp_loss_scaling_factor) if cfg is not None else None
  total_loss, metrics = modeling_qwen3_8_flash_next.compute_total_loss(
      model=model,
      input_tokens=inputs,
      target_tokens=targets,
      target_mask=target_mask,
      router_mask=router_mask,
      positions=inputs_pos,
      segment_ids=inputs_seg,
      router_aux_coeff=router_aux_coeff,
      mtp_loss_coeff=mtp_loss_coeff,
      use_mtp=is_train,
  )
  aux = {
      "total_loss": total_loss,
      "total_weights": total_weights,
      "primary_loss": metrics["primary_loss"],
      "moe_lb_loss": metrics["router_loss"],
      "router_loss": metrics["router_loss"],
  }
  if "mtp_loss" in metrics:
    aux["mtp_loss"] = metrics["mtp_loss"]
  return (
      engine_types.WeightedMetric(
          unreduced_sum=(total_loss * total_weights).astype(jnp.float32),
          denominator=total_weights,
      ),
      aux,
  )


def _qwen3_8_param_label(path: tuple[object, ...], unused_var: object) -> str:
  """Labels Qwen3.8's stop-gradient QSA indexer parameters `'frozen'` so AdamW weight decay skips them."""
  del unused_var
  path_str = jax.tree_util.keystr(path, simple=True, separator=".")
  return "frozen" if ".self_attn.indexer." in f".{path_str}" else "train"


def configure_qwen3_8_flash_next_engine(engine):
  """Wires Qwen3.8's loss adapter and masks AdamW weight decay on stop-gradient QSA indexer parameters."""
  # pylint: disable=g-import-not-at-top,import-outside-toplevel,protected-access
  import optax

  engine.with_loss_fn(qwen3_8_engine_loss_fn, has_aux=True)
  engine.with_gen_model_input_fn(None)
  if getattr(engine._config, "skip_step_on_spikes", False) and hasattr(engine, "_learning_rate_schedule"):
    # Keep `skip_step_on_spikes` outermost so `opt_state["is_skipped"]` remains a top-level dict entry.
    from maxtext.optimizers import optimizers  # pylint: disable=no-name-in-module

    indexer_paths = {
        "/".join(str(k) for k in path)
        for path, _ in nnx.to_flat_state(nnx.state(engine._model, nnx.Param))
        if ".self_attn.indexer." in f".{'.'.join(str(k) for k in path)}"
    }
    frozen_paths = optimizers.untrainable_paths(engine._model) | indexer_paths
    masked_tx = optimizers.get_optimizer(
        engine._config,
        engine._learning_rate_schedule,
        engine._model,
        mesh=getattr(engine, "_mesh", None),
        frozen_paths=frozen_paths,
    )
  else:
    base_tx = engine._optimizer.tx
    masked_tx = optax.multi_transform(
        {"train": base_tx, "frozen": optax.set_to_zero()},
        param_labels=lambda params: jax.tree_util.tree_map_with_path(
            _qwen3_8_param_label,
            params,
            is_leaf=lambda x: isinstance(x, (nnx.Variable, jax.Array)),
        ),
    )
  engine._optimizer = engine._build_optimizer(masked_tx)
  engine._tx = masked_tx
  return engine


MODEL_ENGINE_CONFIG_REGISTRY: dict[str, Callable] = {
    "glm5.3-flash": configure_glm5_3_flash_engine,
    "granite-3.0-1b-a400m": configure_granitemoe_engine,
    "granitemoe": configure_granitemoe_engine,
    "qwen3.8-flash-next": configure_qwen3_8_flash_next_engine,
    "qwen3.8-flash-next-mini": configure_qwen3_8_flash_next_engine,
    "qwen4-35b-a3b": configure_qwen3_8_flash_next_engine,
}


def configure_engine(engine):
  """Applies model-specific MaxTextTrainingEngine configuration for registered m3 models."""
  model_name = engine._config.model_name  # pylint: disable=protected-access
  if model_name in MODEL_ENGINE_CONFIG_REGISTRY:
    return MODEL_ENGINE_CONFIG_REGISTRY[model_name](engine)
  return engine
