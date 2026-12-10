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

"""Virtual-topology abstract sharding verifier and AOT setup utilities for m3."""

from collections.abc import Mapping
import contextlib
import dataclasses
import enum
import math
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
import optax

from maxtext.m3 import models as m3_models
from maxtext.m3.core import kernels as m3_kernels, sharding as m3_sharding
from maxtext.m3.infra import builder as m3_builder, offload as m3_offload
from maxtext.optimizers import optimizers

__all__ = ["AbstractShardingReport", "CapabilityStatus", "detect_model_capabilities", "trace_abstract_sharding"]
_HOST_MEMORY_KINDS = frozenset({"pinned_host", "unpinned_host"})


class CapabilityStatus(enum.Enum):
  """Whether a static model capability is supported or a configured feature is active."""

  SUPPORTED = "SUPPORTED"
  NOT_APPLICABLE = "NOT_APPLICABLE"


def _cap(enabled: bool) -> CapabilityStatus:
  return CapabilityStatus.SUPPORTED if enabled else CapabilityStatus.NOT_APPLICABLE


@dataclasses.dataclass(frozen=True)
class AbstractShardingReport:
  """Abstract parameter sharding and byte footprint traced via `nnx.eval_shape`."""

  mesh_shape: dict[str, int]
  param_shardings: dict[str, NamedSharding]
  param_specs: dict[str, P]
  param_shapes: dict[str, tuple[int, ...]]
  param_dtypes: dict[str, jnp.dtype]
  device_arg_bytes: int
  host_arg_bytes: int
  capabilities: dict[str, CapabilityStatus]
  model_capabilities: dict[str, CapabilityStatus] = dataclasses.field(default_factory=dict)
  active_features: dict[str, CapabilityStatus] = dataclasses.field(default_factory=dict)


def _normalize_aot_mesh(mesh: Mesh | jax.sharding.AbstractMesh, config: Any) -> Mesh | jax.sharding.AbstractMesh:
  """Normalizes AbstractMesh axis types to Auto when shard_mode is auto."""
  shard_mode = getattr(config, "shard_mode", "auto")
  mode_str = shard_mode.value.lower() if hasattr(shard_mode, "value") else str(shard_mode).lower()
  if isinstance(mesh, jax.sharding.AbstractMesh) and mode_str == "auto":
    return mesh.update(axis_types=(jax.sharding.AxisType.Auto,) * len(mesh.axis_names))
  return mesh


@contextlib.contextmanager
def _aot_context(config: Any, mesh: Mesh | jax.sharding.AbstractMesh, *, abstract: bool):
  """Enters configured matmul precision and abstract or concrete mesh scope."""
  prec = config.matmul_precision.value if hasattr(config.matmul_precision, "value") else str(config.matmul_precision)
  mesh_ctx = jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), ())) if abstract else jax.set_mesh(mesh)
  with jax.default_matmul_precision(prec), mesh_ctx:
    yield


def _bind_abstract_shardings(node: Any, mesh: Mesh | jax.sharding.AbstractMesh) -> None:
  """Attaches physical/abstract `NamedSharding`s to `ShapeDtypeStruct` variables, preserving `memory_kind`."""
  if node is None:
    return
  for _, variable in nnx.to_flat_state(nnx.state(node)):
    val = variable.get_raw_value()
    if not (hasattr(val, "shape") and hasattr(val, "dtype")):
      continue
    sh, meta = getattr(val, "sharding", None), variable.get_metadata()
    if isinstance(sh, NamedSharding):
      if sh.mesh == mesh:
        continue
      spec, mem_kind = sh.spec, getattr(sh, "memory_kind", None)
    else:
      ms = meta.get("out_sharding")
      spec, mem_kind = (ms if isinstance(ms, P) and len(ms) <= len(val.shape) else P()), meta.get("memory_kind")
    named = NamedSharding(mesh, spec, memory_kind=mem_kind) if mem_kind else NamedSharding(mesh, spec)
    variable.set_raw_value(jax.ShapeDtypeStruct(shape=val.shape, dtype=val.dtype, sharding=named))


def _trace_abstract_model_and_optimizer(
    config: Any, mesh: Mesh | jax.sharding.AbstractMesh, sharding: m3_sharding.Sharding | None, *, include_optimizer: bool
) -> tuple[nnx.Module, nnx.Optimizer | None]:
  """Traces abstract model and optimizer in two `eval_shape` stages (optimizer `tx` built outside JIT)."""
  sharding_obj = sharding or m3_sharding.sharding_from_config(config)
  in_sharding = NamedSharding(mesh, m3_sharding.project_spec_to_mesh(m3_builder.batch_spec(sharding_obj), mesh))
  in_shape = (max(1, int(round(float(config.per_device_batch_size) * int(mesh.size)))), int(config.max_target_length))
  tag_inputs = tuple(jax.ShapeDtypeStruct(in_shape, jnp.int32, sharding=in_sharding) for _ in range(2))
  shard_mode = getattr(config, "shard_mode", "auto")

  def _build_model() -> nnx.Module:
    with m3_sharding.enter_mesh_scope(mesh, shard_mode=shard_mode), nnx.use_eager_sharding(True):
      return m3_builder.setup_model_only(config, mesh, sharding=sharding, quant_inputs=tag_inputs)

  with _aot_context(config, mesh, abstract=True):
    model = nnx.eval_shape(_build_model)
  _bind_abstract_shardings(model, mesh)
  if not include_optimizer:
    return model, None
  tx = optimizers.get_optimizer(config, config.learning_rate, model, mesh=mesh)
  if config.gradient_clipping_threshold > 0:
    tx = optax.chain(optax.clip_by_global_norm(config.gradient_clipping_threshold), tx)

  def _build_opt(m: nnx.Module) -> nnx.Optimizer:
    with m3_sharding.enter_mesh_scope(mesh, shard_mode=shard_mode), nnx.use_eager_sharding(True):
      return m3_offload.make_optimizer(m, tx, config)

  with _aot_context(config, mesh, abstract=True):
    optimizer = nnx.eval_shape(_build_opt, model)
  _bind_abstract_shardings(optimizer, mesh)
  return model, optimizer


def _tree_bytes(structure: Any) -> tuple[int, int]:
  """Returns `(device_bytes, host_bytes)` held per device across leaves of `structure`."""
  device, host = 0, 0
  for leaf in jax.tree.leaves(structure):
    if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
      sharding = getattr(leaf, "sharding", None)
      nbytes = math.prod(sharding.shard_shape(leaf.shape) if sharding is not None else leaf.shape) * leaf.dtype.itemsize
      if getattr(sharding, "memory_kind", None) in _HOST_MEMORY_KINDS:
        host += nbytes
      else:
        device += nbytes
  return device, host


def _extract_param_maps(model: nnx.Module, mesh: Mesh | jax.sharding.AbstractMesh):
  """Extracts dot-separated parameter sharding, spec, shape, and dtype dictionaries."""
  param_shardings, param_specs, param_shapes, param_dtypes = {}, {}, {}, {}
  for path, variable in nnx.to_flat_state(nnx.state(model, nnx.Param)):
    key, val = ".".join(str(p) for p in path), variable.get_value()
    sh, ms = getattr(val, "sharding", None), variable.get_metadata().get("out_sharding")
    named = sh if isinstance(sh, NamedSharding) else NamedSharding(mesh, ms if isinstance(ms, P) else P())
    param_shardings[key], param_specs[key] = named, named.spec
    param_shapes[key], param_dtypes[key] = tuple(int(d) for d in val.shape), jnp.dtype(val.dtype)
  return param_shardings, param_specs, param_shapes, param_dtypes


def _spec_has(spec: P, target: str) -> bool:
  return any(e == target or (isinstance(e, tuple) and target in e) for e in spec)


def detect_model_capabilities(param_specs: Mapping[str, P]) -> dict[str, CapabilityStatus]:
  """Detects static architecture capabilities solely from parameter `PartitionSpec`s."""
  has_ep = any(_spec_has(s, "expert") and "experts" in k for k, s in param_specs.items())
  has_sp = any(_spec_has(s, "tensor_sequence") or _spec_has(s, "context") for s in param_specs.values())
  return {"expert_parallelism": _cap(has_ep), "sequence_parallel_capable": _cap(has_sp)}


def _detect_capabilities(config: Any, param_specs: Mapping[str, P], param_shardings: Mapping[str, NamedSharding]):
  """Returns `(combined_capabilities, model_capabilities, active_features)`."""
  model_caps = detect_model_capabilities(param_specs)
  has_host = any(getattr(s, "memory_kind", None) in _HOST_MEMORY_KINDS for s in param_shardings.values())
  tsp = int(config.ici_tensor_sequence_parallelism) > 1 or int(config.dcn_tensor_sequence_parallelism) > 1
  cp = int(config.ici_context_parallelism) > 1 or int(config.dcn_context_parallelism) > 1
  remat_on = (str(config.remat_policy).lower() if config.remat_policy else "none") != "none"
  active = {
      "tensor_sequence_parallelism": _cap(tsp),
      "context_parallelism": _cap(cp),
      "sequence_parallel": _cap(tsp or cp),
      "scan_layers": _cap(bool(config.scan_layers)),
      "remat": _cap(remat_on),
      "parameter_offload": _cap(bool(config.parameter_memory_host_offload) or has_host),
      "optimizer_offload": _cap(bool(config.optimizer_memory_host_offload)),
  }
  return {**model_caps, **active}, model_caps, active


def trace_abstract_sharding(
    config: Any,
    *,
    mesh: Mesh | jax.sharding.AbstractMesh | None = None,
    sharding: m3_sharding.Sharding | None = None,
    include_optimizer: bool = True,
) -> AbstractShardingReport:
  """Traces abstract model and optimizer state via `nnx.eval_shape` without weight allocation."""
  resolved_mesh = _normalize_aot_mesh(mesh if mesh is not None else m3_sharding.mesh_from_config(config), config)
  m3_models.validate_model_moe_config(config, mesh=resolved_mesh)
  m3_kernels.validate_attention_config(config, mesh=resolved_mesh)
  model, optimizer = _trace_abstract_model_and_optimizer(
      config, resolved_mesh, sharding, include_optimizer=include_optimizer
  )
  param_shardings, param_specs, param_shapes, param_dtypes = _extract_param_maps(model, resolved_mesh)
  state_tree = (nnx.state(model), nnx.state(optimizer)) if optimizer is not None else nnx.state(model)
  device_arg_bytes, host_arg_bytes = _tree_bytes(state_tree)
  caps, model_caps, active = _detect_capabilities(config, param_specs, param_shardings)
  return AbstractShardingReport(
      mesh_shape={str(k): int(v) for k, v in resolved_mesh.shape.items()},
      param_shardings=param_shardings,
      param_specs=param_specs,
      param_shapes=param_shapes,
      param_dtypes=param_dtypes,
      device_arg_bytes=int(device_arg_bytes),
      host_arg_bytes=int(host_arg_bytes),
      capabilities=caps,
      model_capabilities=model_caps,
      active_features=active,
  )
