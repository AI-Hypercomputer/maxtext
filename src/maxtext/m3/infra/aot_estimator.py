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

"""Virtual-topology abstract sharding verifier and AOT HBM setup utilities for m3."""

from collections.abc import Mapping, Sequence
import contextlib
import dataclasses
import enum
import importlib.util
import math
import os
import re
from typing import Any

from absl import logging
from flax import nnx
import jax
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
import optax

try:
  from tokamax import config as tokamax_config
except ImportError:
  tokamax_config = None

from maxtext.m3 import models as m3_models
from maxtext.m3.core import kernels as m3_kernels, sharding as m3_sharding
from maxtext.m3.infra import builder as m3_builder, offload as m3_offload
from maxtext.optimizers import optimizers
from maxtext.utils import accelerator_to_spec_map

__all__ = [
    "AOTHbmEstimate",
    "AbstractShardingReport",
    "COLLECTIVE_KINDS",
    "CapabilityStatus",
    "TOPOLOGY_HBM_BYTES_MAP",
    "compile_aot_hbm_estimate",
    "count_hlo_collectives",
    "detect_model_capabilities",
    "get_topology_hbm_capacity_bytes",
    "get_virtual_topology_devices",
    "get_virtual_topology_mesh",
    "has_libtpu_topology_support",
    "trace_abstract_sharding",
]

_GIB_BYTES = 1024**3
_HOST_MEMORY_KINDS = frozenset({"pinned_host", "unpinned_host"})
TOPOLOGY_HBM_BYTES_MAP: Mapping[str, int] = {
    "tpu7x": 101_724_450_816,
    "v5p": 95 * _GIB_BYTES,
    "v6e": 32 * _GIB_BYTES,
    "v5e": 16 * _GIB_BYTES,
    "v5litepod": 16 * _GIB_BYTES,
    "v4": 32 * _GIB_BYTES,
    "cpu": 95 * _GIB_BYTES,
}
_DEVICE_KIND_PREFIXES = (
    ("7x", "tpu7x"),
    ("v6", "v6e"),
    ("v5 lite", "v5e"),
    ("v5e", "v5e"),
    ("v5lite", "v5e"),
    ("v5", "v5p"),
    ("v4", "v4"),
    ("cpu", "cpu"),
)
COLLECTIVE_KINDS: tuple[str, ...] = (
    "all-gather",
    "reduce-scatter",
    "all-reduce",
    "all-to-all",
    "ragged-all-to-all",
    "collective-permute",
)
# Match sync/async starts without double-counting `-all-to-all` inside `ragged-all-to-all`.
_COLLECTIVE_RE = re.compile(rf"(?<![a-zA-Z0-9-])({'|'.join(COLLECTIVE_KINDS)})(?:-start)?\(")
_RAGGED_TARGET_RE = re.compile(r"""custom_call_target\s*=\s*["']tpu_ragged_all_to_all["']""")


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


@dataclasses.dataclass(frozen=True)
class AOTHbmEstimate:
  """Structured AOT compilation HBM estimate, sharding map, and collective counts."""

  topology: str
  num_slices: int
  mesh_shape: dict[str, int]
  resident_peak_bytes: int
  raw_xla_peak_bytes: int
  temp_bytes: int
  argument_bytes: int
  output_bytes: int
  alias_bytes: int
  device_arg_bytes: int
  host_arg_bytes: int
  hbm_capacity_bytes: int
  fits_in_hbm: bool
  param_shardings: dict[str, NamedSharding]
  param_specs: dict[str, P]
  param_shapes: dict[str, tuple[int, ...]]
  collective_counts: dict[str, int]
  capabilities: dict[str, CapabilityStatus]
  model_capabilities: dict[str, CapabilityStatus] = dataclasses.field(default_factory=dict)
  active_features: dict[str, CapabilityStatus] = dataclasses.field(default_factory=dict)


def has_libtpu_topology_support() -> bool:
  """Returns True if the host supports virtual TPU topologies without live PJRT init."""
  active = {p.strip() for p in os.environ.get("JAX_PLATFORMS", "").strip().lower().split(",") if p.strip()}
  if "proxy" in active:
    return False
  if importlib.util.find_spec("libtpu") is not None:
    return True
  try:
    desc = topologies.get_topology_desc(
        platform="tpu", topology_name="tpu7x:2x2x1", chips_per_host_bounds=(2, 2, 1), num_slices=1
    )
    return bool(getattr(desc, "devices", None))
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.info("Virtual TPU topology probe failed: %r", e)
    return False


def _validate_topo_name(topology: str | None, err_ctx: str) -> str:
  """Validates and normalizes a MaxText topology label such as `tpu7x-8`."""
  norm = "" if topology is None else str(topology).strip().lower()
  if not norm or ":" in norm:
    raise ValueError(f"Unsupported topology {topology!r}{err_ctx}; expected a MaxText topology name such as 'tpu7x-8'.")
  return norm


def get_virtual_topology_devices(topology: str, num_slices: int = 1) -> Sequence[Any]:
  """Builds virtual PJRT TPU topology devices on a CPU host."""
  if int(num_slices) < 1:
    raise ValueError(f"num_slices must be >= 1, got {num_slices}.")
  sc = accelerator_to_spec_map.get_system_characteristics(_validate_topo_name(topology, ""))
  kw = {
      "platform": sc.platform,
      "topology_name": sc.topology_name,
      "chips_per_host_bounds": sc.chips_per_host_bounds,
      "num_slices": int(num_slices),
  }
  try:
    return topologies.get_topology_desc(**kw, chip_config_name=sc.chip_config_name, wrap=sc.wrap).devices
  except TypeError:
    return topologies.get_topology_desc(**kw).devices


def _resolve_topo_and_slices(config: Any, topology: str | None, num_slices: int | None) -> tuple[str, int]:
  topo_str = topology or (str(config.compile_topology) if config.compile_topology else "")
  cfg_slices = config.compile_topology_num_slices
  slices = int(num_slices if num_slices is not None else (cfg_slices if cfg_slices and cfg_slices > 0 else 1))
  return topo_str, slices


def get_virtual_topology_mesh(config: Any, *, topology: str | None = None, num_slices: int | None = None) -> Mesh:
  """Constructs the 8-axis m3 `Mesh` over virtual TPU topology devices."""
  topo_str, slices = _resolve_topo_and_slices(config, topology, num_slices)
  if not topo_str:
    raise ValueError("topology or config.compile_topology must be non-empty.")
  return m3_sharding.mesh_from_config(config, devices=get_virtual_topology_devices(topo_str, num_slices=slices))


def _mesh_platform(mesh: Mesh | jax.sharding.AbstractMesh) -> str:
  """Returns target platform for concrete or `AbstractMesh` without reading `.devices` on abstract meshes."""
  if isinstance(mesh, jax.sharding.AbstractMesh):
    return str(getattr(getattr(mesh, "abstract_device", None), "platform", "cpu"))
  return str(getattr(mesh.devices.flat[0], "platform", "cpu")) if mesh.devices.size > 0 else "cpu"


def _resolve_mesh_and_topology(
    config: Any, *, mesh: Mesh | jax.sharding.AbstractMesh | None, topology: str | None, num_slices: int | None
):
  """Resolves target `Mesh`/`AbstractMesh`, topology label, and slice count."""
  topo_str, slices = _resolve_topo_and_slices(config, topology, num_slices)
  if mesh is not None:
    return mesh, topo_str or _mesh_platform(mesh), slices
  if topo_str:
    return get_virtual_topology_mesh(config, topology=topo_str, num_slices=slices), topo_str, slices
  resolved = m3_sharding.mesh_from_config(config)
  return resolved, _mesh_platform(resolved), slices


def _resolve_hbm_capacity_bytes(
    resolved_mesh: Mesh, resolved_topo: str, hbm_capacity_bytes: int | None
) -> tuple[int, str]:
  """Resolves per-device HBM ceiling (live `bytes_limit` or `device_kind` fallback on TPU)."""
  if hbm_capacity_bytes is not None:
    return int(hbm_capacity_bytes), resolved_topo
  if resolved_topo == "tpu" and resolved_mesh.devices.size > 0:
    dev0 = resolved_mesh.devices.flat[0]
    kind = str(getattr(dev0, "device_kind", "") or "")
    prefix = next((p for s, p in _DEVICE_KIND_PREFIXES if s in kind.lower()), None)
    try:
      stats = dev0.memory_stats()
    except (jax.errors.JaxRuntimeError, NotImplementedError, AttributeError):
      stats = None
    if isinstance(stats, Mapping) and stats.get("bytes_limit"):
      return int(stats["bytes_limit"]), (prefix or resolved_topo)
    if prefix is not None:
      return get_topology_hbm_capacity_bytes(prefix), prefix
    raise ValueError(f"Cannot infer HBM capacity for TPU device_kind={kind!r}; pass `topology` or `hbm_capacity_bytes`.")
  return get_topology_hbm_capacity_bytes(resolved_topo), resolved_topo


def _normalize_aot_mesh(mesh: Mesh | jax.sharding.AbstractMesh, config: Any) -> Mesh | jax.sharding.AbstractMesh:
  """Normalizes AbstractMesh axis types to Auto when shard_mode is auto."""
  shard_mode = getattr(config, "shard_mode", "auto")
  mode_str = shard_mode.value.lower() if hasattr(shard_mode, "value") else str(shard_mode).lower()
  if isinstance(mesh, jax.sharding.AbstractMesh) and mode_str == "auto":
    return mesh.update(axis_types=(jax.sharding.AxisType.Auto,) * len(mesh.axis_names))
  return mesh


@contextlib.contextmanager
def _aot_context(config: Any, mesh: Mesh | jax.sharding.AbstractMesh, *, abstract: bool):
  """Enters configured matmul precision, abstract or concrete mesh scope, and TPU cross-compile."""
  is_tpu_cross = (
      (not isinstance(mesh, jax.sharding.AbstractMesh))
      and _mesh_platform(mesh) == "tpu"
      and jax.default_backend() != "tpu"
  )
  prec = config.matmul_precision.value if hasattr(config.matmul_precision, "value") else str(config.matmul_precision)
  mesh_ctx = jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), ())) if abstract else jax.set_mesh(mesh)
  toka_ctx = (
      tokamax_config.cross_compile(True) if (is_tpu_cross and tokamax_config is not None) else contextlib.nullcontext()
  )
  with jax.default_matmul_precision(prec), mesh_ctx, toka_ctx:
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
    topology: str | None = None,
    num_slices: int | None = None,
    include_optimizer: bool = True,
) -> AbstractShardingReport:
  """Traces abstract model and optimizer state via `nnx.eval_shape` without weight allocation."""
  resolved_mesh, _, _ = _resolve_mesh_and_topology(config, mesh=mesh, topology=topology, num_slices=num_slices)
  resolved_mesh = _normalize_aot_mesh(resolved_mesh, config)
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


def get_topology_hbm_capacity_bytes(topology: str | None) -> int:
  """Returns per-device HBM capacity in bytes for a target topology string."""
  prefix = ("cpu" if topology is None else _validate_topo_name(topology, " for HBM capacity lookup")).split("-", 1)[0]
  if prefix not in TOPOLOGY_HBM_BYTES_MAP:
    raise ValueError(
        f"Unsupported topology {topology!r} for HBM capacity lookup; expected prefix in {sorted(TOPOLOGY_HBM_BYTES_MAP)}."
    )
  return int(TOPOLOGY_HBM_BYTES_MAP[prefix])


def count_hlo_collectives(hlo_text: str) -> dict[str, int]:
  """Counts HLO collective instructions without double-counting async wrappers."""
  counts = {kind: 0 for kind in COLLECTIVE_KINDS}
  for match in _COLLECTIVE_RE.finditer(hlo_text):
    counts[match.group(1)] += 1
  for line in hlo_text.splitlines():
    if "custom-call(" in line and _RAGGED_TARGET_RE.search(line):
      counts["ragged-all-to-all"] += 1
  return counts


@nnx.jit
def _aot_forward_step(model: nnx.Module, batch: dict[str, jax.Array]) -> jax.Array:
  """Single forward loss step without optimizer state."""
  return m3_builder.loss_fn(model, batch)


def compile_aot_hbm_estimate(
    config: Any,
    *,
    mesh: Mesh | None = None,
    sharding: m3_sharding.Sharding | None = None,
    topology: str | None = None,
    num_slices: int | None = None,
    hbm_capacity_bytes: int | None = None,
    include_optimizer: bool = True,
    compiler_options: Mapping[str, Any] | None = None,
) -> AOTHbmEstimate:
  """Compiles the m3 step AOT on a virtual or provided mesh and returns HBM & sharding metrics."""
  resolved_mesh, resolved_topo, resolved_slices = _resolve_mesh_and_topology(
      config, mesh=mesh, topology=topology, num_slices=num_slices
  )
  if isinstance(resolved_mesh, jax.sharding.AbstractMesh):
    raise ValueError("compile_aot_hbm_estimate requires a concrete or virtual-topology Mesh, not AbstractMesh.")
  m3_models.validate_model_moe_config(config, mesh=resolved_mesh)
  m3_kernels.validate_attention_config(config, mesh=resolved_mesh)
  capacity_bytes, resolved_topo = _resolve_hbm_capacity_bytes(resolved_mesh, resolved_topo, hbm_capacity_bytes)
  model, optimizer = _trace_abstract_model_and_optimizer(
      config, resolved_mesh, sharding, include_optimizer=include_optimizer
  )
  param_shardings, param_specs, param_shapes, _ = _extract_param_maps(model, resolved_mesh)
  caps, model_caps, active = _detect_capabilities(config, param_specs, param_shardings)
  b_spec = m3_builder.batch_spec(sharding or m3_sharding.sharding_from_config(config))
  batch_sharding = NamedSharding(resolved_mesh, m3_sharding.project_spec_to_mesh(b_spec, resolved_mesh))
  shape = (
      max(1, int(round(float(config.per_device_batch_size) * int(resolved_mesh.size)))),
      int(config.max_target_length),
  )
  batch = {k: jax.ShapeDtypeStruct(shape, jnp.int32, sharding=batch_sharding) for k in ("inputs", "targets", "positions")}
  state_tree = (nnx.state(model), nnx.state(optimizer), batch) if optimizer is not None else (nnx.state(model), batch)
  tree_dev_bytes, tree_host_bytes = _tree_bytes(state_tree)

  with _aot_context(config, resolved_mesh, abstract=False):
    lowered = (
        m3_builder.train_step.lower(model, optimizer, batch)
        if optimizer is not None
        else _aot_forward_step.lower(model, batch)
    )
    compiled = lowered.compile(compiler_options=dict(compiler_options)) if compiler_options else lowered.compile()
  stats = compiled.memory_analysis()
  if stats is None:
    raise ValueError(f"Compiled executable returned no memory_analysis() for topology {resolved_topo!r}.")
  arg_b, out_b = int(getattr(stats, "argument_size_in_bytes", 0) or 0), int(
      getattr(stats, "output_size_in_bytes", 0) or 0
  )
  alias_b, temp_b = int(getattr(stats, "alias_size_in_bytes", 0) or 0), int(getattr(stats, "temp_size_in_bytes", 0) or 0)
  xla_h_arg, h_out = int(getattr(stats, "host_argument_size_in_bytes", 0) or 0), int(
      getattr(stats, "host_output_size_in_bytes", 0) or 0
  )
  h_temp, raw_peak = int(getattr(stats, "host_temp_size_in_bytes", 0) or 0), int(
      getattr(stats, "peak_memory_in_bytes", 0) or 0
  )
  res_peak = arg_b + out_b - alias_b + temp_b
  if xla_h_arg > 0:
    dev_arg_b, host_arg_b = arg_b, xla_h_arg
  elif tree_host_bytes > 0:
    host_arg_b, dev_arg_b = int(tree_host_bytes), int(tree_dev_bytes)
    res_peak = max(0, res_peak - min(arg_b, host_arg_b))
  else:
    host_arg_b, dev_arg_b = 0, (arg_b if arg_b > 0 else int(tree_dev_bytes))
  has_host = any(x > 0 for x in (xla_h_arg, tree_host_bytes, h_out, h_temp))
  check_raw = _mesh_platform(resolved_mesh) == "tpu" or not has_host
  fits = (res_peak <= capacity_bytes) and ((not check_raw) or raw_peak <= capacity_bytes)
  return AOTHbmEstimate(
      topology=resolved_topo,
      num_slices=resolved_slices,
      mesh_shape={str(k): int(v) for k, v in resolved_mesh.shape.items()},
      resident_peak_bytes=res_peak,
      raw_xla_peak_bytes=raw_peak,
      temp_bytes=temp_b,
      argument_bytes=arg_b,
      output_bytes=out_b,
      alias_bytes=alias_b,
      device_arg_bytes=dev_arg_b,
      host_arg_bytes=host_arg_b,
      hbm_capacity_bytes=capacity_bytes,
      fits_in_hbm=fits,
      param_shardings=param_shardings,
      param_specs=param_specs,
      param_shapes=param_shapes,
      collective_counts=count_hlo_collectives(compiled.as_text() or ""),
      capabilities=caps,
      model_capabilities=model_caps,
      active_features=active,
  )
