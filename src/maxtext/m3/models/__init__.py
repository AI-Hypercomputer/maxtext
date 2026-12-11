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
import dataclasses

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core import moe as _m3_moe
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.deepseek_v3 import modeling_deepseek_v3  # pylint: disable=no-name-in-module
from maxtext.m3.models.llama3 import modeling_llama3  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3.modeling_qwen3 import create_qwen3_model  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3_8_flash_next import qwen3_8_flops  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3_8_flash_next.modeling_qwen3_8_flash_next import create_qwen3_8_flash_next_model  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3_moe import modeling_qwen3_moe  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3_vl import qwen3_vl_flops  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3_vl.modeling_qwen3_vl import create_qwen3_vl_model  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3 import qwen3_flops  # pylint: disable=no-name-in-module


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


MODEL_REGISTRY: dict[str, Callable] = {
    "deepseek3-671b": modeling_deepseek_v3.create_deepseek_v3_model,
    "deepseek3-tiny": modeling_deepseek_v3.create_deepseek_v3_model,
    "glm5.3-flash": create_glm5_3_flash_model,
    "granite-3.0-1b-a400m": create_granitemoe_model,
    "granitemoe": create_granitemoe_model,
    "llama3.1-8b": modeling_llama3.create_llama3_model,
    "llama3.1-70b": modeling_llama3.create_llama3_model,
    "llama3.1-405b": modeling_llama3.create_llama3_model,
    "llama3.3-70b": modeling_llama3.create_llama3_model,
    "qwen3-0.6b": create_qwen3_model,
    "qwen3-30b-a3b": modeling_qwen3_moe.create_qwen3_moe_model,
    "qwen3-30b-a3b-base": modeling_qwen3_moe.create_qwen3_moe_model,
    "qwen3-235b-a22b": modeling_qwen3_moe.create_qwen3_moe_model,
    "qwen3-480b-a35b": modeling_qwen3_moe.create_qwen3_moe_model,
    "qwen3-vl-2b": create_qwen3_vl_model,
    "qwen3.8-flash-next": create_qwen3_8_flash_next_model,
    # Debug-only mini variant of qwen3.8-flash-next: same architecture and constructor, shrunk to
    # 4 layers / 1 cycle (configs/models/qwen3.8-flash-next-mini.yml). Used only by CPU/CI unit tests.
    "qwen3.8-flash-next-mini": create_qwen3_8_flash_next_model,
}

_FOUR_AXIS_MESH = ("data", "fsdp", "tensor", "expert")
MODEL_SUPPORTED_MESH_AXES: dict[str, tuple[str, ...]] = {
    "deepseek3-671b": modeling_deepseek_v3.DEEPSEEK_V3_MESH_AXES,
    "deepseek3-tiny": modeling_deepseek_v3.DEEPSEEK_V3_MESH_AXES,
    "glm5.3-flash": _FOUR_AXIS_MESH,
    "granite-3.0-1b-a400m": _FOUR_AXIS_MESH,
    "granitemoe": _FOUR_AXIS_MESH,
    "llama3.1-8b": m3_sharding.DEFAULT_SHARDING_AXES,
    "llama3.1-70b": m3_sharding.DEFAULT_SHARDING_AXES,
    "llama3.1-405b": m3_sharding.DEFAULT_SHARDING_AXES,
    "llama3.3-70b": m3_sharding.DEFAULT_SHARDING_AXES,
    "qwen3-0.6b": m3_sharding.MESH_AXIS_NAMES,
    "qwen3-30b-a3b": modeling_qwen3_moe.QWEN3_MOE_MESH_AXES,
    "qwen3-30b-a3b-base": modeling_qwen3_moe.QWEN3_MOE_MESH_AXES,
    "qwen3-235b-a22b": modeling_qwen3_moe.QWEN3_MOE_MESH_AXES,
    "qwen3-480b-a35b": modeling_qwen3_moe.QWEN3_MOE_MESH_AXES,
    "qwen3-vl-2b": _FOUR_AXIS_MESH,
    "qwen3.8-flash-next": m3_sharding.DEFAULT_SHARDING_AXES,
    "qwen3.8-flash-next-mini": m3_sharding.DEFAULT_SHARDING_AXES,
}
MODEL_EXPLICIT_SHARDING_SUPPORT: frozenset[str] = frozenset(
    {"llama3.1-8b", "llama3.1-70b", "llama3.1-405b", "llama3.3-70b", "qwen3-0.6b"}
)
MODEL_MOE_EXECUTOR_SUPPORT: frozenset[str] = frozenset(
    {
        "deepseek3-671b",
        "deepseek3-tiny",
        "glm5.3-flash",
        "granite-3.0-1b-a400m",
        "granitemoe",
        "qwen3-30b-a3b",
        "qwen3-30b-a3b-base",
        "qwen3-235b-a22b",
        "qwen3-480b-a35b",
        "qwen3.8-flash-next",
        "qwen3.8-flash-next-mini",
    }
)
# Models whose own shard_map kernel supports sharded ragged_dot across EP/TP/compound FSDP.
MODEL_SHARDED_RAGGED_DOT_SUPPORT: frozenset[str] = frozenset({"granite-3.0-1b-a400m", "granitemoe"})
# Models whose `__call__` supports external paged `kv_caches` and `attention_metadata` for vLLM serving.
MODEL_VLLM_SERVING_SUPPORT: frozenset[str] = frozenset({"qwen3-0.6b"})
MODEL_SHARDING_PRESET_SUPPORT: frozenset[str] = frozenset(
    {
        "llama3.1-8b",
        "llama3.1-70b",
        "llama3.1-405b",
        "llama3.3-70b",
        "qwen3-0.6b",
        "qwen3-vl-2b",
        "qwen3.8-flash-next",
        "qwen3.8-flash-next-mini",
    }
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
  _m3_moe.validate_moe_config(
      config,
      check_executor_backend=model_name in MODEL_MOE_EXECUTOR_SUPPORT,
      mesh=mesh,
      allow_sharded_ragged_dot=model_name in MODEL_SHARDED_RAGGED_DOT_SUPPORT,
  )


_end_eager_placement = end_eager_placement


def create_model(config, mesh, **kwargs):
  """Dispatches to a registered m3 constructor using driver configuration.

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
  raw_preset = config.sharding_preset if hasattr(config, "sharding_preset") else ""
  preset_key = m3_sharding.normalize_m3_sharding_preset(raw_preset)
  compound_fsdp_ep = bool(config.compound_fsdp_ep) if hasattr(config, "compound_fsdp_ep") else False
  has_preset_override = preset_key not in m3_sharding.M3_SHARDING_PRESET_DEFAULT_ALIASES or compound_fsdp_ep
  if not serving and has_preset_override and config.model_name not in MODEL_SHARDING_PRESET_SUPPORT:
    raise ValueError(
        f"Model {config.model_name!r} uses a custom or default-only sharding strategy and does not yet "
        f"support sharding_preset={raw_preset!r} or compound_fsdp_ep=True."
    )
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


MODEL_FLOPS_REGISTRY: dict[str, Callable] = {
    "glm5.3-flash": calculate_glm5_3_flash_tflops_per_device,
    "granite-3.0-1b-a400m": calculate_granitemoe_tflops_per_device,
    "granitemoe": calculate_granitemoe_tflops_per_device,
    "qwen3-0.6b": qwen3_flops.calculate_qwen3_tflops_per_device,
    "qwen3-vl-2b": qwen3_vl_flops.calculate_qwen3_vl_tflops_per_device,
    "qwen3.8-flash-next": qwen3_8_flops.calculate_qwen3_8_flash_next_tflops_per_device,
    "qwen3.8-flash-next-mini": qwen3_8_flops.calculate_qwen3_8_flash_next_tflops_per_device,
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


# A pytree, like the Tunix `WeightedMetric` it stands in for, so loss functions can return it from `jax.jit`.
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _FallbackWeightedMetric:
  """Fallback WeightedMetric container used when the post-training engine bundle is absent."""

  unreduced_sum: jax.Array
  denominator: jax.Array


def _resolve_weighted_metric_cls():
  """Resolves canonical MaxTextTrainingEngine `WeightedMetric`, falling back cleanly in base-only installs."""
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  try:
    from maxtext.training_engine import abstract_engine

    return abstract_engine.WeightedMetric
  except ImportError:
    return _FallbackWeightedMetric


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
  metric_cls = _resolve_weighted_metric_cls()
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

  router_aux_coeff = (
      float(config.load_balance_loss_weight)
      if config is not None and getattr(config, "load_balance_loss_weight", None) is not None
      else None
  )
  mtp_loss_coeff = (
      float(config.mtp_loss_scaling_factor)
      if config is not None and getattr(config, "mtp_loss_scaling_factor", None) is not None
      else None
  )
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
      metric_cls(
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
}


def configure_engine(engine):
  """Applies model-specific MaxTextTrainingEngine configuration for registered m3 models."""
  model_name = engine._config.model_name  # pylint: disable=protected-access
  if model_name in MODEL_ENGINE_CONFIG_REGISTRY:
    return MODEL_ENGINE_CONFIG_REGISTRY[model_name](engine)
  return engine
