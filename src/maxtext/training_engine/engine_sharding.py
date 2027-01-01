# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sharding, Zero-1, deferred all-reduce, and host-offload helpers for training engines.

Provides stateless utilities for mesh and input-data sharding, Zero-1 optimizer state
partitioning, explicit data-parallel deferred gradient all-reduce tagging, and
single-pass train-state placement across device HBM and pinned host memory.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

from absl import logging
from flax import nnx
import jax
from jax.experimental.layout import Format
import jax.numpy as jnp
from maxtext.common import common_types
from maxtext.common import train_state_nnx
from maxtext.m3.infra import offload as m3_offload
from maxtext.utils import sharding

# Key under which `nnx.split(TrainStateNNX(...))` stores the model's own state.
MODEL_STATE_KEY = "model"

# Key under which `nnx.split(TrainStateNNX(...))` stores the `nnx.Optimizer`, including optax
# state sharded by Zero-1.
OPTIMIZER_STATE_KEY = "optimizer"

# Memory kinds for `optimizer_memory_host_offload`: the optimizer state stays in pinned host
# memory between updates and is moved to the device only inside `_update_kernel`. Under
# `optimizer_device_resident_gib > 0`, the largest non-scalar optimizer leaves up to that per-device
# budget remain in `device` memory between updates and are updated in place via buffer donation,
# while the remaining optimizer leaves stay in `pinned_host` memory.
HOST_MEMORY_KIND = "pinned_host"
DEVICE_MEMORY_KIND = "device"

# The mesh axis a data-parallel gradient all-reduce runs over. Only this one is ever tagged
# `reduced`/`unreduced`; see `deferred_all_reduce_shardings`.
DATA_AXIS = "data"

REPLICATED_BATCH_DIM_WARNING = (
    "%s with batch dim %d does not divide mesh axis %r (size %d), so that "
    "dimension is replicated instead of sharded: every device along the axis holds and "
    "computes the whole micro-batch, %dx the work a sharded one would do there. Results "
    "stay correct. If it was not deliberate -- a sequence-packed micro-batch is always "
    "size 1 and has no alternative -- make the micro-batch a multiple of the axis size."
)

ZERO1_DECLINED_WARNING = (
    "`shard_optimizer_over_data` (Zero-1) is set, but this engine cannot honour it (%s), so the "
    "optimizer state stays replicated over the data axis. Logged once per engine instance."
)


def normalize_axis_rules(rules: Any) -> Any:
  """Returns a logical axis rule set as nested tuples, so two spellings of one set compare equal.

  `HyperParameters` turns `logical_axis_rules` into tuples but leaves
  `logical_axis_rules_for_eval` as the lists the YAML held.
  """
  if isinstance(rules, (list, tuple)):
    return tuple(normalize_axis_rules(entry) for entry in rules)
  return rules


def to_aval(value: Any, target_sharding: jax.sharding.Sharding | None = None) -> Any:
  """Returns `value` as a `jax.ShapeDtypeStruct` on `target_sharding` or its own, or unchanged if it has no shape."""
  if not hasattr(value, "shape") or not hasattr(value, "dtype"):
    return value
  return jax.ShapeDtypeStruct(
      value.shape,
      value.dtype,
      sharding=target_sharding if target_sharding is not None else getattr(value, "sharding", None),
  )


def with_model_state(state_pure: Any, model_pure: Any) -> Any:
  """Returns `state_pure` with its model subtree replaced by `model_pure`.

  Through `raw_mapping` rather than `{**state_pure}`: `nnx.State` wraps children in a
  `State` on `__getitem__`, and rebuilding from those views gives an equal-valued but
  deeper pytree that `jax.jit` rejects as an `in_shardings` prefix mismatch.
  """
  return nnx.State({**state_pure.raw_mapping, MODEL_STATE_KEY: model_pure.raw_mapping})


def with_optimizer_state(state_pure: Any, optimizer_pure: Any) -> Any:
  """Returns `state_pure` with its optimizer subtree replaced by `optimizer_pure`.

  Through `raw_mapping`, for the same reason as `with_model_state`.
  """
  return nnx.State({**state_pure.raw_mapping, OPTIMIZER_STATE_KEY: optimizer_pure.raw_mapping})


def _tag_sharding(named_sharding: jax.sharding.NamedSharding, field: str) -> jax.sharding.NamedSharding:
  """Marks a sharding `reduced` or `unreduced` over the data axis.

  A tensor already sharded over that axis is returned untouched: it holds no cross-replica
  partial to defer, and JAX rejects a spec that both shards and reduces over one axis
  (`ValueError: partitions cannot overlap with reduced axes passed to PartitionSpec`).

  The axes come from `get_mesh_axes_used_by_tensor_spec`, which flattens: one dimension can be
  sharded over several axes at once, and a per-dimension check would read that nested
  `('data', 'fsdp')` as a single unrecognised entry and tag a parameter that is in fact already
  sharded over `data`. Applied to `.partitions` rather than to the spec, because iterating a
  spec that already carries a tag raises.
  """
  if getattr(named_sharding, "memory_kind", None) == HOST_MEMORY_KIND:
    return named_sharding
  if DATA_AXIS in sharding.get_mesh_axes_used_by_tensor_spec(named_sharding.spec.partitions):
    return named_sharding
  return named_sharding.update(spec=named_sharding.spec.update(**{field: {DATA_AXIS}}))


def deferred_all_reduce_shardings(config: Any, mesh: jax.sharding.Mesh, params_shardings: Any) -> tuple[Any, Any]:
  """Returns `(reduced params, unreduced gradients)` sharding trees, or `(None, None)`.

  Tagging the parameters that are differentiated `reduced` over the data axis makes their
  cotangents come out `unreduced`: each replica then holds a partial sum that accumulates
  locally across micro-batches, and the cross-replica all-reduce runs once per optimizer
  step across the engine's separate `jax.jit` dispatches.

  `(None, None)` -- the untagged status quo -- whenever the tag would be unsound:

  - not explicit sharding, where reduced/unreduced specs do not exist;
  - a mesh with any non-Explicit axis, which those specs are also rejected on. A caller can
    hand the engine an all-Auto mesh regardless of `config.shard_mode`;
  - any mesh axis other than "data" has size > 1. JAX requires the unreduced set to be
    exactly the axes the gradient contracts over, and "data" is the only one the tag ever
    names, so a second axis over any contracted dimension makes the backward pass illegal.
    `fsdp` gets there through the batch ("unreduced axes should be equal to the contracting
    specs. Got unreduced axes=frozenset({'data'}) and contracting spec=(('data', 'fsdp'),
    None)") and `tensor` through the feature dimension ("... and contracting spec=('data',
    None, 'tensor')"). Widening the tag is not the fix in either case: a parameter sharded
    over `fsdp` or `tensor` cannot also be unreduced over it. So the rule is the blunt one
    -- pure data parallelism or no deferral -- rather than a list of the axes known to
    break, which is how `tensor` was missed. Read the mesh that resolved rather than
    `config.ici_*_parallelism`, which may still be -1 (auto-fill).
  - the batch dimension is not sharded over "data" after all, leaving no cross-replica
    partial to defer and nothing for the tag to describe.
  """
  if config.shard_mode != common_types.ShardMode.EXPLICIT or bool(getattr(config, "use_m3_model", False)):
    # Stock `flax.nnx.RMSNorm` in m3 rejects `reduced={'data'}` scale operands on pure-DP explicit meshes.
    return None, None
  if mesh.shape.get(DATA_AXIS, 1) <= 1:
    return None, None
  if any(axis_type != jax.sharding.AxisType.Explicit for axis_type in mesh.axis_types):
    return None, None
  if any(size > 1 for axis, size in mesh.shape.items() if axis != DATA_AXIS):
    return None, None
  try:
    batch_axes = sharding.batch_mesh_axes(mesh, rules=config.logical_axis_rules)
  except (KeyError, ValueError, IndexError):
    # No usable "activation_batch" rule for this mesh: leave the gradients untagged.
    return None, None
  if batch_axes != frozenset({DATA_AXIS}):
    return None, None
  return (
      jax.tree.map(lambda s: _tag_sharding(s, "reduced"), params_shardings),
      jax.tree.map(lambda s: _tag_sharding(s, "unreduced"), params_shardings),
  )


def all_reduced_grad_mask(config: Any, mesh: jax.sharding.Mesh, grad_shardings: Any, params: Any) -> Any:
  """Returns, per parameter, whether `fwd_bwd` returns its gradient uncast, or None to cast every leaf there.

  Under `cast_grads_after_all_reduce`, a gradient that `fwd_bwd` sums across devices by an all-reduce
  alone leaves it in the parameter's dtype and is cast to `grad_dtype` as it joins the running sum, in a
  later program, where XLA cannot move the cast ahead of the all-reduce. Those are taken to be the
  gradients of parameters sharded over none of the mesh axes that shard the input data's batch and
  sequence dimensions, such as norm scales. Every other gradient is still cast inside `fwd_bwd`, which
  keeps most of its output in `grad_dtype`: under fsdp, one whose parameter is sharded over such an axis
  is reduce-scattered; one that leaves `fwd_bwd` unreduced (`deferred_all_reduce_shardings`) is not
  reduced there at all; and one already in `grad_dtype` has no cast to move.

  None when the key is off or when no gradient qualifies.

  Args:
    config: The engine's config.
    mesh: The engine's mesh.
    grad_shardings: The gradients' shardings as they leave `fwd_bwd`.
    params: The parameters, or their avals; a gradient has its parameter's dtype.
  """
  if not config.cast_grads_after_all_reduce:
    return None
  token_axes = set()
  for entry in sharding.get_input_data_sharding(config, mesh).spec:
    for axis in sharding.mesh_axes_for_dim(entry):
      if mesh.shape.get(axis, 1) > 1:
        token_axes.add(axis)
  if not token_axes:
    return None

  grad_dtype = jnp.dtype(config.grad_dtype)

  def reduced_by_all_reduce_alone(grad_sharding, param):
    if not jnp.issubdtype(param.dtype, jnp.floating) or param.dtype == grad_dtype:
      return False
    spec = grad_sharding.spec
    sharded_axes = sharding.get_mesh_axes_used_by_tensor_spec(spec.partitions)
    return not spec.unreduced and not token_axes.intersection(sharded_axes)

  mask = jax.tree.map(reduced_by_all_reduce_alone, grad_shardings, params)
  return mask if any(jax.tree.leaves(mask)) else None


def zero1_active(config: Any, mesh: jax.sharding.Mesh) -> str | None:
  """Returns why Zero-1 cannot run here, or None when it can.

  Zero-1 shards the optimizer's parameter-shaped state over the data axis, so each replica
  keeps and updates 1/N of the moments. The engine implements it by resharding the
  gradients and the parameters onto that same layout inside `_update_kernel` and gathering
  the new parameters back on the way out, which needs the reshards to be real ops on a
  mesh whose axes are `Explicit` -- under `auto` the layout is GSPMD's to choose and these
  would be hints it may ignore, giving a silently replicated optimizer again.

  The flag being off is a reason like any other, so a single call answers "should this run"
  rather than leaving the caller to test the flag as well.
  """
  if not config.shard_optimizer_over_data:
    return "it is not enabled"
  if config.shard_mode != common_types.ShardMode.EXPLICIT:
    return "it needs shard_mode=explicit"
  if mesh.shape.get(DATA_AXIS, 1) <= 1:
    return f"the mesh has no {DATA_AXIS!r} axis to shard the optimizer over"
  if any(axis_type != jax.sharding.AxisType.Explicit for axis_type in mesh.axis_types):
    return "the mesh has non-Explicit axes"
  return None


def zero1_sharding(mesh: Any, aval: Any, base: jax.sharding.NamedSharding | None) -> jax.sharding.NamedSharding | None:
  """Returns `base` with the data axis added, or None to leave the value where it is.

  Thin wrapper over the pre-train path's `add_data_to_sharding` so the parameters, the
  gradients and the optimizer moments are placed by one function of `(shape, base
  sharding)`. That is what makes them agree without matching up two pytrees: a moment
  mirrors its parameter's shape and starts from its layout, so it lands on the same spec.
  A value with no dimension the data axis divides -- a scalar `count`, an odd-sized bias --
  comes back unchanged and stays replicated, on all three trees alike.
  """
  if base is None or not hasattr(aval, "shape"):
    return None
  try:
    target = sharding.add_data_to_sharding(mesh, (), aval, base)
  except AssertionError:
    # add_data_to_sharding rejects a shape it cannot shard; leave the value replicated.
    return None
  # `add_data_to_sharding` may return a new NamedSharding without the base's memory kind. Keep the
  # kind, so a pinned-host leaf (`optimizer_memory_host_offload`) stays on the host.
  base_kind = base.memory_kind
  if base_kind is not None and target.memory_kind != base_kind:
    target = target.with_memory_kind(base_kind)
  return None if target == base else target


def zero1_shardings_for(
    config: Any,
    mesh: jax.sharding.Mesh,
    params_pure: Any,
    params_shardings: Any,
) -> tuple[Any, str | None]:
  """Returns `(zero1_shardings, declined_reason)` for `params_pure`.

  When Zero-1 is active, returns `(shardings_tree, None)`. Otherwise returns
  `(None, declined_reason)` so the caller can warn once per engine instance.
  """
  declined = zero1_active(config, mesh)
  if declined is not None:
    return None, declined

  def target(leaf, base):
    if getattr(base, "memory_kind", None) == HOST_MEMORY_KIND:
      return base
    sharded = zero1_sharding(mesh, leaf, base)
    return base if sharded is None else sharded

  return jax.tree.map(target, params_pure, params_shardings), None


def mesh_sharding(mesh: jax.sharding.Mesh, leaf: Any) -> jax.sharding.Sharding | None:
  """Returns `leaf`'s own sharding when it lives on `mesh`, else a replicated one.

  Reading `.sharding` unconditionally mixes device sets inside one `jax.jit`: model
  parameters come from `from_pretrained` as NamedShardings spanning the whole mesh,
  while scalars the optimizer allocates eagerly (adamw's `count`) carry a
  SingleDeviceSharding on device 0. jit rejects that combination with "Received
  incompatible devices for jitted computation", naming two unrelated arrays and no
  cause. Normalizing the strays to a replicated NamedSharding puts every argument on the
  same device set, while leaving genuinely sharded parameters untouched.
  """
  if leaf is None:
    return None
  leaf_sharding = getattr(leaf, "sharding", None)
  if isinstance(leaf_sharding, jax.sharding.NamedSharding) and leaf_sharding.mesh == mesh:
    return leaf_sharding
  return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())


def mesh_avals(mesh: jax.sharding.Mesh, tree: Any) -> Any:
  """Turns array leaves into `ShapeDtypeStruct`s on their mesh shardings."""
  return jax.tree.map(lambda leaf: to_aval(leaf, mesh_sharding(mesh, leaf)), tree)


def batch_axis_size(mesh: jax.sharding.Mesh, axis_names: Any) -> int:
  """Product of mesh dims backing one PartitionSpec entry (None -> 1)."""
  if axis_names is None:
    return 1
  names = axis_names if isinstance(axis_names, tuple) else (axis_names,)
  return math.prod(mesh.shape[name] for name in names)


def input_data_spec(config: Any, mesh: jax.sharding.Mesh) -> tuple[Any, ...]:
  """Returns the PartitionSpec entries MaxText shards a `[batch, sequence]` input by.

  One call to `get_input_data_sharding`, which resolves
  `config.input_data_sharding_logical_axes` against the live mesh and rules. Read once
  per batch rather than per leaf: it is the same answer for all of them.
  """
  return tuple(sharding.get_input_data_sharding(config, mesh).spec)


def leaf_data_sharding(
    mesh: jax.sharding.Mesh,
    leaf: Any,
    data_spec: tuple[Any, ...],
    *,
    axis_size_fn: Callable[[Any], int] | None = None,
    on_indivisible_batch: Callable[[int, Any, int], None] | None = None,
) -> jax.sharding.NamedSharding | None:
  """Returns where one input leaf goes, given the `[batch, sequence]` spec.

  `data_spec` describes a rank-2 input, so it cannot be used as a pytree prefix for a
  `gen_model_input_fn` batch or `fwd_only` payload, whose leaves have mixed rank -- a rank-2
  spec applied to a rank-1 array is an error. Each leaf instead takes the leading entries its
  own rank can absorb, so the batch dimension stays sharded and everything below it is
  replicated.

  A leaf whose batch dim doesn't evenly divide the batch axis's mesh size replicates
  that dim instead of sharding it -- every device holds and computes on the same data
  with no cross-device split, which is correct (there's nothing to reduce back together
  afterwards) but wastes compute across the axis for that micro-batch. When that occurs,
  `on_indivisible_batch(batch_dim, axis_name, axis_size)` is invoked so the caller can log
  once per path per engine instance.
  """
  if leaf is None:
    return None
  rank = jnp.ndim(leaf)
  spec = list(data_spec[:rank])
  if spec and spec[0] is not None:
    axis_size = axis_size_fn(spec[0]) if axis_size_fn is not None else batch_axis_size(mesh, spec[0])
    if leaf.shape[0] % axis_size:
      if on_indivisible_batch is not None:
        on_indivisible_batch(leaf.shape[0], spec[0], axis_size)
      spec[0] = None
  return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec))


def align_batch_inputs(
    inputs: Any,
    leaf_sharding_fn: Callable[[Any], jax.sharding.NamedSharding | None],
) -> Any:
  """Commits addressable `jax.Array` batch leaves whose sharding differs from the kernel's data sharding."""

  def align(leaf: Any) -> Any:
    if not isinstance(leaf, jax.Array) or not leaf.is_fully_addressable:
      return leaf
    target = leaf_sharding_fn(leaf)
    if target is None or leaf.sharding == target:
      return leaf
    return jax.device_put(leaf, target)

  return jax.tree.map(align, inputs)


def fwd_only_data_shardings(
    mesh: jax.sharding.Mesh,
    payload: Any,
    leaf_sharding_fn: Callable[[Any], jax.sharding.NamedSharding | None],
) -> Any:
  """Builds per-leaf input shardings for `fwd_only`, keeping rank-0 and empty arrays replicated."""
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

  def leaf_sharding(leaf: Any) -> jax.sharding.NamedSharding | None:
    if jnp.ndim(leaf) == 0 or 0 in leaf.shape:
      return replicated
    return leaf_sharding_fn(leaf)

  return jax.tree.map(leaf_sharding, payload)


def place_leaf(leaf: Any, target: jax.sharding.Sharding) -> Any:
  """Returns one train-state leaf committed to `target`.

  `Format(None, target)` selects the target memory kind's default layout so arrays that already
  carry a concrete device layout (such as tiled HBM buffers moving to linear pinned host memory)
  are re-laid out cleanly instead of retaining an incompatible source layout. When both memory
  kind and PartitionSpec change (e.g. Zero-1 promotion or demotion on `compile`), reshard in the
  source memory kind first (avoiding transient replicated HBM spikes on promotion and avoiding
  combined host-DMA dynamic-slices that require 128-lane chunk alignment on TPU), then switch
  memory kind with the final spec.
  """
  src = getattr(leaf, "sharding", None)
  if (
      isinstance(src, jax.sharding.NamedSharding)
      and isinstance(target, jax.sharding.NamedSharding)
      and src.mesh == target.mesh
      and src.memory_kind is not None
      and src.memory_kind != target.memory_kind
      and src.spec != target.spec
  ):
    leaf = jax.device_put(leaf, Format(None, target.with_memory_kind(src.memory_kind)))
  return jax.device_put(leaf, Format(None, target))


def _log_optimizer_resident_selection(
    gib: float,
    chosen: Any,
    resident_bytes: int,
    offloaded_bytes: int,
) -> None:
  """Logs the device-resident optimizer leaf selection once per distinct leaf set."""
  gib_bytes = 1 << 30
  if not chosen:
    if offloaded_bytes > 0:
      logging.warning(
          "optimizer_device_resident_gib=%.6f GiB is smaller than every optimizer leaf; every leaf stays in"
          " pinned host memory (%.3f GiB per device offloaded).",
          gib,
          offloaded_bytes / gib_bytes,
      )
    else:
      logging.info("OPT-RESIDENT: optimizer state has no non-scalar leaves; scalar state stays in pinned host memory.")
    return
  logging.info(
      "OPT-RESIDENT on: %d optimizer leaves (%.3f GiB per device, budget %.3f GiB; %.3f GiB offloaded) "
      "stay in device memory between updates: %s",
      len(chosen),
      resident_bytes / gib_bytes,
      gib,
      offloaded_bytes / gib_bytes,
      ", ".join(f"{path} {size / gib_bytes:.4f}" for path, size in chosen),
  )


def optimizer_resident_mask(
    config: Any,
    optimizer_pure: Any,
    optimizer_shardings: Any,
    *,
    last_logged: Any = None,
) -> tuple[Any, Any]:
  """Returns `(mask_or_None, updated_last_logged)` for optimizer leaves kept in device memory.

  Uses `train_state_nnx.device_resident_optimizer_mask` to select the largest non-scalar optimizer
  leaves (by per-device shard size under `optimizer_shardings`) up to `optimizer_device_resident_gib`.
  """
  gib = float(config.optimizer_device_resident_gib)
  if gib == 0.0:
    return None, last_logged
  mask, chosen, resident_bytes, offloaded_bytes = train_state_nnx.device_resident_optimizer_mask(
      optimizer_pure,
      optimizer_shardings,
      device_resident_gib=gib,
  )
  names = tuple(path for path, _ in chosen)
  if names != last_logged:
    last_logged = names
    _log_optimizer_resident_selection(gib, chosen, resident_bytes, offloaded_bytes)
  return (mask if chosen else None), last_logged


def build_settled_state(
    config: Any,
    mesh: jax.sharding.Mesh,
    model: Any,
    state_pure: Any,
    *,
    place_leaf_fn: Callable[[Any, jax.sharding.Sharding], Any] = place_leaf,
    last_opt_resident_logged: Any = None,
) -> tuple[Any | None, Any]:
  """Places every train-state leaf onto its target mesh, Zero-1, and host-offload sharding in one pass.

  `nnx.Optimizer` builds optax's `count` and its own `step` with `jnp.zeros` under no mesh, and
  allocates parameter-shaped moments replicated across the data axis in device memory. Settling
  the state up front commits scalar bookkeeping leaves to the mesh, shards moments over `data`
  when Zero-1 is active, and partitions optimizer leaves across `device` (up to
  `optimizer_device_resident_gib` per device) and `pinned_host` memory when
  `optimizer_memory_host_offload` is enabled. Idempotent: leaves already on their target
  sharding are left alone.

  Returns:
    `(placed_state, updated_last_opt_resident_logged)` where `placed_state` is `None` when
    every leaf already carried its target sharding.
  """
  zero1 = zero1_active(config, mesh) is None
  offload = bool(config.optimizer_memory_host_offload)
  selective_offload = m3_offload.is_selective_host_offload_enabled(config)
  if selective_offload and float(config.optimizer_device_resident_gib) > 0.0:
    raise ValueError("optimizer_device_resident_gib > 0 is not supported with selective_host_offload=True.")
  selected_paths = m3_offload.selected_host_param_paths(model) if selective_offload else frozenset()
  all_param_paths = m3_offload.collect_param_paths(model) if selected_paths else frozenset()
  moved = False

  def target_base_sharding(path: tuple[Any, ...], leaf: Any, *, is_optimizer: bool) -> Any:
    if not hasattr(leaf, "shape") or not hasattr(leaf, "dtype"):
      return None
    base = mesh_sharding(mesh, leaf)
    if is_optimizer and zero1:
      skip_zero1_host = bool(selected_paths) and m3_offload.is_selective_host_opt_path(
          path, selected_paths, all_param_paths
      )
      if not skip_zero1_host:
        return zero1_sharding(mesh, leaf, base) or base
    return base

  def place(path: tuple[Any, ...], leaf: Any, *, is_optimizer: bool, keep_on_device: bool = False) -> Any:
    nonlocal moved
    # `device_put` would turn a Python scalar in the state into a device array.
    target = target_base_sharding(path, leaf, is_optimizer=is_optimizer)
    if target is None:
      return leaf
    if is_optimizer and offload and not selective_offload:
      desired_kind = DEVICE_MEMORY_KIND if keep_on_device else HOST_MEMORY_KIND
      if target.memory_kind != desired_kind:
        target = target.with_memory_kind(desired_kind)
    if getattr(leaf, "sharding", None) == target:
      return leaf
    moved = True
    return place_leaf_fn(leaf, target)

  resident = None
  if (
      offload
      and not selective_offload
      and float(config.optimizer_device_resident_gib) > 0.0
      and OPTIMIZER_STATE_KEY in state_pure
  ):
    opt_subtree = state_pure.raw_mapping[OPTIMIZER_STATE_KEY]
    # Preserve leaf parity with `opt_subtree` for non-array Python scalars (where `None` would
    # become a 0-leaf PyTree node and break `jax.tree.map` inside `device_resident_optimizer_mask`).
    opt_base_shardings = jax.tree_util.tree_map_with_path(
        lambda path, leaf: target_base_sharding(path, leaf, is_optimizer=True) or False,
        opt_subtree,
    )
    resident, last_opt_resident_logged = optimizer_resident_mask(
        config,
        opt_subtree,
        opt_base_shardings,
        last_logged=last_opt_resident_logged,
    )

  placed_entries: dict[Any, Any] = {}
  for key, subtree in state_pure.raw_mapping.items():
    if key == OPTIMIZER_STATE_KEY and resident is not None:
      placed_entries[key] = jax.tree_util.tree_map_with_path(
          lambda path, leaf, keep: place(path, leaf, is_optimizer=True, keep_on_device=keep),
          subtree,
          resident,
      )
    else:
      is_opt = key == OPTIMIZER_STATE_KEY
      placed_entries[key] = jax.tree_util.tree_map_with_path(
          lambda path, leaf, opt=is_opt: place(path, leaf, is_optimizer=opt),
          subtree,
      )
  placed = nnx.State(placed_entries)

  return (placed if moved else None), last_opt_resident_logged


def reshard_model_params(state_pure: Any, params_shardings: Any) -> Any:
  """Returns `state_pure` with its `nnx.Param` leaves moved onto `params_shardings`.

  Used twice inside `_update_kernel`, in opposite directions: down to the Zero-1 layout
  the optimizer state lives on, then back up to the replicated one the forward pass and
  the kernel's `out_shardings` expect. Only parameters move -- the optimizer state is
  already where it belongs, and the rngs and batch statistics alongside it have no
  Zero-1 layout to speak of.
  """
  params_pure, rest_pure = nnx.split_state(state_pure[MODEL_STATE_KEY], nnx.Param, ...)
  params_pure = jax.tree.map(jax.sharding.reshard, params_pure, params_shardings)
  return with_model_state(state_pure, nnx.merge_state(params_pure, rest_pure))


def to_grad_dtype(config: Any, x: Any, leaf_sharding: Any = None) -> Any:
  """Returns one gradient leaf, or its `jax.ShapeDtypeStruct`, in `grad_dtype`."""
  if not hasattr(x, "dtype") or not jnp.issubdtype(x.dtype, jnp.floating):
    return x
  target = jnp.dtype(config.grad_dtype)
  if x.dtype == target:
    return x
  if isinstance(x, jax.ShapeDtypeStruct):
    return x.update(dtype=target)
  if m3_offload.is_selective_host_offload_enabled(config):
    return m3_offload.cast_grad_leaf(x, target, sharding=leaf_sharding)
  return x.astype(target)
