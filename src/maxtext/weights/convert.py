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

"""Eager, lazy, and Protocol manifest weight conversion executors."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import functools
import json
import logging
import math
import time
from typing import Any, Protocol, TypeAlias

import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np

from maxtext.weights import layout
from maxtext.weights import ops
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import LeafSpec, Names, ShardingAxisSpec
from maxtext.weights.plan import Plan, PlanGroup, PlanStage, check_cast_allowed, dropped_rule_mask

__all__ = [
    "DictSink",
    "LazySink",
    "Sink",
    "Source",
    "Thunk",
    "convert",
    "convert_lazy",
    "execute_manifest",
    "from_hf",
    "from_hf_impl",
    "source_from_tree",
    "to_hf",
    "to_hf_impl",
]

Source: TypeAlias = Mapping[str, ops.Array] | Callable[[str], ops.Array]
Thunk: TypeAlias = Callable[[], np.ndarray]

_TMP = ops.TMP_KEY_PREFIX
_JIT_CACHE: dict[Any, Any] = {}


class Sink(Protocol):
  """Eager target receiver for `convert()`."""

  def open(self, plan: Plan) -> None:
    ...

  def write(self, group: PlanGroup, tensors: Mapping[str, ops.Array]) -> None:
    ...

  def set_convert_time(self, seconds: float) -> None:
    ...

  def close(self) -> Any:
    ...

  def abort(self) -> None:
    ...


class LazySink(Protocol):
  """Host-NumPy lazy target receiver for `convert_lazy()` (e.g., `LazyOrbaxSink`)."""

  def open(self, plan: Plan) -> None:
    ...

  def write_lazy(self, group: PlanGroup, thunks: Mapping[str, tuple[Thunk, LeafSpec]]) -> None:
    ...

  def close(self) -> Any:
    ...

  def abort(self) -> None:
    ...


class DictSink:
  """In-memory eager `Sink`; when `copy=True`, clones `np.ndarray` outputs on `write()`."""

  def __init__(self, *, copy: bool = False) -> None:
    self._copy = bool(copy)
    self._out: dict[str, ops.Array] = {}
    self.convert_s: float = 0.0

  def open(self, plan: Plan) -> None:
    del plan
    self._out = {}
    self.convert_s = 0.0

  def write(self, group: PlanGroup, tensors: Mapping[str, ops.Array]) -> None:
    del group
    for key, val in tensors.items():
      self._out[key] = val.copy() if (self._copy and isinstance(val, np.ndarray)) else val

  def set_convert_time(self, seconds: float) -> None:
    self.convert_s = float(seconds)

  def close(self) -> dict[str, ops.Array]:
    return self._out

  def abort(self) -> None:
    self._out.clear()


def source_from_tree(tree: Any, *, names: Names = Names.MAXTEXT, fold_indices: bool = True) -> dict[str, ops.Array]:
  """Flattens a trainer or rollout PyTree into a `Source` mapping without copying buffers."""
  return layout.flatten_leaves(tree, names=names, fold_indices=fold_indices)


def _fetch(source: Source, key: str, cache: dict[str, ops.Array] | None = None) -> ops.Array:
  """Reads `key` from a mapping or callable `Source`, optionally caching until `last_reader`."""
  if cache is not None and key in cache:
    return cache[key]
  val = source[key] if isinstance(source, Mapping) else source(key)
  if cache is not None:
    cache[key] = val
  return val


def _run_stages(stages: Sequence[PlanStage], init_env: Mapping[str, Any], xp: Any) -> dict[str, Any]:
  """Executes `PlanStage`s sequentially on `xp` (`np` or `jnp`), dropping consumed `__tmp__:*` keys."""
  env = dict(init_env)
  for st in stages:
    xs = tuple(env.pop(k) if k.startswith(_TMP) else env[k] for k in st.source_keys)
    if xp is jnp and len(xs) > 1:
      xs = _align_typed_shardings(xs)
    outs = ops.execute(st.ops, xp, xs) if st.ops else xs
    for k, arr in zip(st.target_keys, outs, strict=True):
      env[k] = arr
  return env


def _attach_tie_aliases(out: dict[str, ops.Array], group: PlanGroup) -> dict[str, ops.Array]:
  for src_t, dst_t in group.tie_aliases:
    out[dst_t] = out[src_t]
  return out


def _slice_host_array(arr: np.ndarray, axes: tuple[int, ...], flat_row: int) -> np.ndarray:
  """Extracts one 1-axis or 2-axis (`local_layers`) host slice at flat row index `flat_row`."""
  if len(axes) == 1:
    return np.take(arr, flat_row, axis=axes[0])
  a1, a2 = axes
  a2_orig = a2 + (1 if a1 <= a2 else 0)
  num_blocks = arr.shape[a2_orig]
  slot, blk = divmod(flat_row, num_blocks)
  return np.take(np.take(arr, slot, axis=a1), blk, axis=a2)


def _exec_scanned_source_host(group: PlanGroup, src_vals: Sequence[np.ndarray]) -> dict[str, ops.Array]:
  """Runs a 1- or 2-axis `scanned_source_host` group slice-by-slice in host NumPy."""
  n_rows = len(next(iter(group.target_order.values())))
  start = group.layer_slice[0] if group.layer_slice is not None else 0
  out: dict[str, ops.Array] = {}
  for row_idx in range(n_rows):
    flat_row = start + row_idx
    init_env = {
        f"in_{i}": _slice_host_array(arr, axes, flat_row)
        for i, (arr, axes) in enumerate(zip(src_vals, group.stacked_axes, strict=True))
    }
    env = _run_stages(group.stages, init_env, np)
    for slot_k, concrete_tgts in group.target_order.items():
      out[concrete_tgts[row_idx]] = env[slot_k]
  return _attach_tie_aliases(out, group)


def _write_slice_inplace(buf: np.ndarray, val: np.ndarray, axes: tuple[int, ...], coord: tuple[int, ...]) -> None:
  idx: list[Any] = [slice(None)] * buf.ndim
  for ax, pos in zip(axes, coord, strict=True):
    idx[ax] = pos
  buf[tuple(idx)] = val


def _exec_scanned_target_host(group: PlanGroup, source: Source) -> dict[str, ops.Array]:
  """Pre-allocates one host buffer per target and fills `scanned_target_host` slices in place."""
  aliased = {dst_t for _, dst_t in group.tie_aliases}
  bufs: dict[str, np.ndarray] = {
      t: np.empty(spec.shape, dtype=spec.dtype) for t, spec in group.targets.items() if t not in aliased
  }
  for k, src_keys in enumerate(group.source_slices):
    init_env = {f"in_{i}": np.asarray(_fetch(source, sk)) for i, sk in enumerate(src_keys)}
    env = _run_stages(group.stages, init_env, np)
    for tgt, slot_k in group.target_slice_key.items():
      _write_slice_inplace(
          bufs[tgt], np.asarray(env[slot_k]), group.target_write_axes[tgt], group.target_write_indices[tgt][k]
      )
  return _attach_tie_aliases(dict(bufs), group)


def _exec_host_group(group: PlanGroup, source: Source, cache: dict[str, ops.Array] | None) -> dict[str, ops.Array]:
  """Executes one host-NumPy or `Synthesize` `PlanGroup`."""
  if group.synthesize_fill is not None:
    out = {t: np.full(spec.shape, group.synthesize_fill, dtype=spec.dtype) for t, spec in group.targets.items()}
    return _attach_tie_aliases(out, group)
  if group.mode == "scanned_target_host":
    return _exec_scanned_target_host(group, source)
  src_vals = [np.asarray(_fetch(source, s, cache)) for s in group.sources]
  if group.mode == "scanned_source_host":
    return _exec_scanned_source_host(group, src_vals)
  if not group.stages:
    only_t = next(t for t in group.targets if t not in {d for _, d in group.tie_aliases})
    return _attach_tie_aliases({only_t: src_vals[0]}, group)
  env = _run_stages(group.stages, dict(zip(group.sources, src_vals, strict=True)), np)
  aliased = {d for _, d in group.tie_aliases}
  out = {t: env[t] for t in group.targets if t not in aliased}
  return _attach_tie_aliases(out, group)


def _eval_lazy_scanned_target(group: PlanGroup, target: str, source: Source) -> np.ndarray:
  """Materializes a single target of a `scanned_target_host` group by slicing per layer without stacking siblings."""
  alias_src = {dst_t: src_t for src_t, dst_t in group.tie_aliases}
  real_tgt = alias_src.get(target, target)
  spec = group.targets[real_tgt]
  buf = np.empty(spec.shape, dtype=spec.dtype)
  slot_k = group.target_slice_key[real_tgt]
  axes = group.target_write_axes[real_tgt]
  coords = group.target_write_indices[real_tgt]
  for k, src_keys in enumerate(group.source_slices):
    init_env = {f"in_{i}": np.asarray(_fetch(source, sk)) for i, sk in enumerate(src_keys)}
    env = _run_stages(group.stages, init_env, np)
    _write_slice_inplace(buf, np.asarray(env[slot_k]), axes, coords[k])
  return buf


def _eval_lazy_group_target(group: PlanGroup, target: str, source: Source) -> np.ndarray:
  return np.asarray(_exec_host_group(group, source, cache=None)[target])


def _safe_abort(sink: Sink | LazySink) -> None:
  try:
    sink.abort()
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception("Sink.abort() failed during error cleanup; re-raising original exception")


def _has_explicit_mesh(sharding: jax.sharding.NamedSharding) -> bool:
  return any(t == jax.sharding.AxisType.Explicit for t in getattr(sharding.mesh, "axis_types", ()))


def _axis_type_part(sharding: jax.sharding.NamedSharding, *, explicit: bool) -> jax.sharding.NamedSharding:
  """Returns `sharding` restricted to its Explicit (or its Auto) mesh axes; other axes become unsharded."""
  types = dict(zip(sharding.mesh.axis_names, sharding.mesh.axis_types, strict=True))
  dims: list[Any] = []
  for entry in sharding.spec:
    names = () if entry is None else ((entry,) if isinstance(entry, str) else tuple(entry))
    kept = tuple(n for n in names if (types[n] == jax.sharding.AxisType.Explicit) == explicit)
    dims.append(kept[0] if len(kept) == 1 else (kept or None))
  return jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec(*dims), memory_kind=sharding.memory_kind)


def _constrain_or_reshard(arr: jax.Array, sharding: jax.sharding.NamedSharding) -> jax.Array:
  """Applies `sharding` on any mesh: `reshard` takes only Explicit axes, `with_sharding_constraint` only Auto axes."""
  types = set(sharding.mesh.axis_types)
  if jax.sharding.AxisType.Explicit in types:
    arr = jax.sharding.reshard(arr, _axis_type_part(sharding, explicit=True))
  if jax.sharding.AxisType.Auto in types:
    arr = jax.lax.with_sharding_constraint(arr, _axis_type_part(sharding, explicit=False))
  return arr


def _typed_spec(x: jax.Array) -> tuple[Any, list[Any]]:
  """Returns the abstract mesh and the per-dimension Explicit-axis spec that JAX tracks in the type of `x`."""
  typed = jax.typeof(x).sharding
  return typed.mesh, [*typed.spec, *([None] * (x.ndim - len(typed.spec)))]


def _unshard_axes(x: jax.Array, axes: Sequence[int]) -> jax.Array:
  """Replicates `x` along `axes`: on Explicit meshes JAX rejects indexing or unstacking a sharded axis."""
  mesh, spec = _typed_spec(x)
  if all(spec[a] is None for a in axes):
    return x
  for a in axes:
    spec[a] = None
  return jax.sharding.reshard(x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec)))


def _align_typed_shardings(xs: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
  """Reshards same-rank inputs of one stage to a common Explicit-axis spec so `concat` and `stack` type-check."""
  if len({x.ndim for x in xs}) != 1:
    return xs
  typed = [_typed_spec(x) for x in xs]
  specs = [tuple(spec) for _, spec in typed]
  if len(set(specs)) == 1:
    return xs
  # A dimension keeps its mesh axis only when every input agrees on it.
  joined = jax.sharding.PartitionSpec(*(dim[0] if len(set(dim)) == 1 else None for dim in zip(*specs, strict=True)))
  return tuple(jax.sharding.reshard(x, jax.sharding.NamedSharding(mesh, joined)) for x, (mesh, _) in zip(xs, typed))


def _scanned_sharding_from_per_layer(per_layer: jax.sharding.NamedSharding, scan_axis: int) -> jax.sharding.NamedSharding:
  spec = list(per_layer.spec)
  if scan_axis > len(spec):
    spec.extend([None] * (scan_axis - len(spec)))
  spec.insert(scan_axis, None)
  return jax.sharding.NamedSharding(per_layer.mesh, jax.sharding.PartitionSpec(*spec), memory_kind=per_layer.memory_kind)


def _natural_unstacked_sharding(
    src_sharding: Any, src_ndim: int, axes: tuple[int, ...]
) -> jax.sharding.NamedSharding | None:
  if not isinstance(src_sharding, jax.sharding.NamedSharding):
    return None
  spec: list[Any] = list(src_sharding.spec) + [None] * max(0, src_ndim - len(src_sharding.spec))
  for ax in axes:
    del spec[ax % len(spec)]
  return jax.sharding.NamedSharding(
      src_sharding.mesh, jax.sharding.PartitionSpec(*spec), memory_kind=src_sharding.memory_kind
  )


def _pspec_from_raw(raw: tuple[ShardingAxisSpec, ...]) -> jax.sharding.PartitionSpec:
  return jax.sharding.PartitionSpec(*(tuple(a) if isinstance(a, Sequence) and not isinstance(a, str) else a for a in raw))


def _resolve_target_sharding(
    group: PlanGroup,
    target: str,
    mesh: jax.sharding.Mesh | None,
    natural: jax.sharding.NamedSharding | None,
) -> jax.sharding.NamedSharding | None:
  """Resolves target sharding with concrete LeafSpec > symbolic mesh > rank-preserving natural precedence."""
  concrete = group.targets[target].sharding
  if isinstance(concrete, jax.sharding.NamedSharding):
    return concrete
  if mesh is not None and (raw := group.target_shardings.get(target)) is not None:
    return jax.sharding.NamedSharding(mesh, _pspec_from_raw(raw))
  return natural if group.rank_preserving else None


def _stages_cache_key(stages: Sequence[PlanStage]) -> tuple[Any, ...]:
  return tuple((st.source_keys, st.target_keys, tuple(json.dumps(op, sort_keys=True) for op in st.ops)) for st in stages)


def _jit_compile(key: Any, fn: Callable[..., Any], out_shardings: Any) -> Any:
  if (compiled := _JIT_CACHE.get(key)) is not None:
    return compiled
  if out_shardings is None:
    compiled = jax.jit(fn)
  else:
    compiled = jax.jit(fn, out_shardings=out_shardings)
  _JIT_CACHE[key] = compiled
  return compiled


def _unscanned_jit_body(
    sources: tuple[str, ...],
    stages: tuple[PlanStage, ...],
    real_targets: tuple[str, ...],
    out_sh: tuple[jax.sharding.NamedSharding | None, ...],
    *xs: jax.Array,
) -> tuple[jax.Array, ...]:
  env = _run_stages(stages, dict(zip(sources, xs, strict=True)), jnp) if stages else {real_targets[0]: xs[0]}
  return tuple(
      _constrain_or_reshard(env[t], sh) if sh is not None else env[t] for t, sh in zip(real_targets, out_sh, strict=True)
  )


def _vmap_slice_fn(stages: tuple[PlanStage, ...], slot_keys: tuple[str, ...], *s_xs: jax.Array) -> tuple[jax.Array, ...]:
  env = _run_stages(stages, {f"in_{i}": a for i, a in enumerate(s_xs)}, jnp)
  return tuple(env[k] for k in slot_keys)


def _vmap_jit_body(
    group: PlanGroup,
    block_axes: tuple[int, ...],
    slot_keys: tuple[str, ...],
    bulk_sh: jax.sharding.NamedSharding | None,
    out_sh: tuple[jax.sharding.NamedSharding | None, ...],
    *xs: jax.Array,
) -> tuple[jax.Array, ...]:
  """JIT body slicing cycle_slot/layer_slice, applying optional bulk alignment, and unstacking via 1D vmap."""
  sliced = []
  for x, axes in zip(xs, group.stacked_axes, strict=True):
    # stacked_axes[-1] indexes the block axis after the slot axis is removed; map it back to an axis of x.
    block_ax = axes[-1] + (1 if len(axes) == 2 and axes[0] <= axes[-1] else 0)
    x = _unshard_axes(x, sorted({axes[0], block_ax}))
    cur = jnp.take(x, group.cycle_slot, axis=axes[0]) if group.cycle_slot is not None else x
    if group.layer_slice is not None:
      cur = jax.lax.slice_in_dim(cur, group.layer_slice[0], group.layer_slice[1], axis=axes[-1])
    sliced.append(cur)
  if bulk_sh is not None:
    sliced[0] = _constrain_or_reshard(sliced[0], bulk_sh)
  if group.stages:
    v_outs = jax.vmap(functools.partial(_vmap_slice_fn, group.stages, slot_keys), in_axes=block_axes)(*sliced)
    flat = tuple(a for arr in v_outs for a in jnp.unstack(arr, axis=0))
  else:
    flat = tuple(jnp.unstack(sliced[0], axis=block_axes[0]))
  return tuple(_constrain_or_reshard(a, sh) if sh is not None else a for a, sh in zip(flat, out_sh, strict=True))


def _exec_device_unscanned(
    group: PlanGroup, src_vals: Sequence[jax.Array], mesh: jax.sharding.Mesh | None
) -> dict[str, ops.Array]:
  """Executes an unscanned device `jax.Array` group with zero-op identity bypass and cached JIT."""
  aliased = {d for _, d in group.tie_aliases}
  real_targets = tuple(t for t in group.targets if t not in aliased)
  src_sh = (
      src_vals[0].sharding
      if len(src_vals) == 1 and isinstance(src_vals[0].sharding, jax.sharding.NamedSharding)
      else None
  )
  out_sh = tuple(_resolve_target_sharding(group, t, mesh, src_sh) for t in real_targets)

  # Hard D14 zero-op identity bypass: preserve exact jax.Array identity for Pathways _RESHARD_ORIGINS.
  if len(src_vals) == 1 and len(real_targets) == 1 and all(not st.ops for st in group.stages):
    if out_sh[0] is None or out_sh[0] == src_vals[0].sharding:
      return _attach_tie_aliases({real_targets[0]: src_vals[0]}, group)

  any_explicit = any(sh is not None and _has_explicit_mesh(sh) for sh in out_sh)
  jit_out_sh = out_sh if (not any_explicit and all(sh is not None for sh in out_sh)) else None
  cache_key = ("unscanned", group.sources, _stages_cache_key(group.stages), real_targets, out_sh)
  body = functools.partial(_unscanned_jit_body, group.sources, group.stages, real_targets, out_sh)
  outs = _jit_compile(cache_key, body, jit_out_sh)(*src_vals)
  return _attach_tie_aliases(dict(zip(real_targets, outs, strict=True)), group)


def _exec_device_vmap(
    group: PlanGroup, src_vals: Sequence[jax.Array], mesh: jax.sharding.Mesh | None
) -> dict[str, ops.Array]:
  """Executes a 1-axis or per-cycle-slot 2-axis `scanned_source_vmap` group with bulk ICI alignment."""
  slot_keys = tuple(group.target_order)
  flat_targets = tuple(t for slot_k in slot_keys for t in group.target_order[slot_k])
  nat_sh = (
      _natural_unstacked_sharding(src_vals[0].sharding, src_vals[0].ndim, group.stacked_axes[0])
      if len(src_vals) == 1
      else None
  )
  out_sh = tuple(_resolve_target_sharding(group, t, mesh, nat_sh) for t in flat_targets)
  unique_concrete = {group.targets[t].sharding for t in flat_targets}
  first_concrete = next(iter(unique_concrete)) if len(unique_concrete) == 1 else None
  bulk_aligned = (
      first_concrete if (group.rank_preserving and isinstance(first_concrete, jax.sharding.NamedSharding)) else None
  )
  block_axes = tuple(ax[-1] for ax in group.stacked_axes)
  bulk_sh = (
      _scanned_sharding_from_per_layer(bulk_aligned, block_axes[0])
      if (bulk_aligned is not None and bulk_aligned != nat_sh)
      else None
  )
  any_explicit = any(sh is not None and _has_explicit_mesh(sh) for sh in out_sh) or (
      bulk_sh is not None and _has_explicit_mesh(bulk_sh)
  )
  jit_out_sh = out_sh if (not any_explicit and all(sh is not None for sh in out_sh)) else None
  cache_key = (
      "vmap",
      _stages_cache_key(group.stages),
      group.stacked_axes,
      group.cycle_slot,
      group.layer_slice,
      slot_keys,
      bulk_sh,
      out_sh,
  )
  body = functools.partial(_vmap_jit_body, group, block_axes, slot_keys, bulk_sh, out_sh)
  outs = _jit_compile(cache_key, body, jit_out_sh)(*src_vals)
  return _attach_tie_aliases(dict(zip(flat_targets, outs, strict=True)), group)


def _exec_device_scanned_host(group: PlanGroup, src_vals: Sequence[jax.Array]) -> dict[str, ops.Array]:
  """UC 2 sharded `jax.Array` 2D-expert export: slices on device and `process_allgather`s to host NumPy."""
  n_rows = len(next(iter(group.target_order.values())))
  start = group.layer_slice[0] if group.layer_slice is not None else 0
  out: dict[str, ops.Array] = {}
  for row_idx in range(n_rows):
    flat_row = start + row_idx
    init_env: dict[str, np.ndarray] = {}
    for i, (arr, axes) in enumerate(zip(src_vals, group.stacked_axes, strict=True)):
      if len(axes) == 1:
        sl = jnp.take(arr, flat_row, axis=axes[0])
      else:
        a1, a2 = axes
        num_blocks = arr.shape[a2 + (1 if a1 <= a2 else 0)]
        slot, blk = divmod(flat_row, num_blocks)
        sl = jnp.take(jnp.take(arr, slot, axis=a1), blk, axis=a2)
      init_env[f"in_{i}"] = np.asarray(multihost_utils.process_allgather(sl, tiled=True))
    env = _run_stages(group.stages, init_env, np)
    for slot_k, concrete_tgts in group.target_order.items():
      out[concrete_tgts[row_idx]] = env[slot_k]
  return _attach_tie_aliases(out, group)


def _buffer_ptrs(arr: jax.Array) -> frozenset[int] | None:
  try:
    return frozenset(int(s.data.unsafe_buffer_pointer()) for s in arr.addressable_shards)
  except (AttributeError, NotImplementedError, RuntimeError):
    return None


def _release_exhausted_sources(
    exhausted: Sequence[ops.Array],
    group_outputs: Mapping[str, ops.Array],
    emitted_ptrs: set[int],
    emitted_ids: set[int],
    emitted_sigs: set[tuple[Any, ...]],
) -> None:
  """Awaits outputs and deletes exhausted device source buffers not aliased by cumulative outputs."""
  device_outs = [v for v in group_outputs.values() if isinstance(v, jax.Array)]
  if device_outs:
    jax.block_until_ready(device_outs)
  for out_arr in device_outs:
    emitted_ids.add(id(out_arr))
    if (ptrs := _buffer_ptrs(out_arr)) is not None:
      emitted_ptrs.update(ptrs)
    else:
      emitted_sigs.add((out_arr.shape, out_arr.dtype, out_arr.sharding))
  for src_arr in exhausted:
    if not isinstance(src_arr, jax.Array) or src_arr.is_deleted() or id(src_arr) in emitted_ids:
      continue
    ptrs = _buffer_ptrs(src_arr)
    if ptrs is not None:
      if ptrs & emitted_ptrs:
        continue
    elif (src_arr.shape, src_arr.dtype, src_arr.sharding) in emitted_sigs:
      continue
    src_arr.delete()


def _validate_mesh_shardings(plan: Plan, mesh: jax.sharding.Mesh | None) -> None:
  """Validates symbolic `PlanGroup.target_shardings` divisibility against `mesh.shape` before `open()`."""
  if mesh is None:
    return
  errs: list[str] = []
  for grp in plan.groups:
    for tgt, raw in grp.target_shardings.items():
      if raw is None:
        continue
      shape = grp.targets[tgt].shape
      for dim, ax_spec in enumerate(raw):
        if ax_spec is None:
          continue
        axes = (ax_spec,) if isinstance(ax_spec, str) else tuple(ax_spec)
        if any(a not in mesh.shape for a in axes):
          errs.append(f"{tgt!r}: mesh missing axis in {axes!r}")
          continue
        div = math.prod(mesh.shape[a] for a in axes)
        if dim >= len(shape) or shape[dim] % div != 0:
          errs.append(f"{tgt!r}: shape {shape} dim {dim} not divisible by {axes} ({div})")
  if errs:
    raise PlanError("sharding_indivisible", errs)


def _validate_eager_preconditions(plan: Plan, source: Source, sink: Sink, mesh: jax.sharding.Mesh | None) -> None:
  """Checks eager `convert()` preconditions before `sink.open(plan)`."""
  if not callable(getattr(sink, "write", None)):
    raise TypeError(f"convert() requires a Sink with write(), got {type(sink).__name__}")
  _validate_mesh_shardings(plan, mesh)
  for grp in plan.groups:
    has_target_sharding = any(spec.sharding is not None for spec in grp.targets.values())
    if not has_target_sharding:
      continue
    if grp.mode in ("scanned_source_host", "scanned_target_host"):
      raise ValueError(f"Host-NumPy group {grp.mode!r} cannot carry non-None LeafSpec.sharding")
    if isinstance(source, Mapping) and grp.sources and all(isinstance(source.get(s), np.ndarray) for s in grp.sources):
      raise ValueError(f"Host-NumPy unscanned group {grp.sources!r} cannot carry non-None LeafSpec.sharding")


def _exec_eager_group(
    group: PlanGroup, source: Source, cache: dict[str, ops.Array], mesh: jax.sharding.Mesh | None
) -> dict[str, ops.Array]:
  """Dispatches one `PlanGroup` to host NumPy or device JAX execution."""
  if group.synthesize_fill is not None or group.mode == "scanned_target_host":
    return _exec_host_group(group, source, cache)
  raw_vals = [_fetch(source, s, cache) for s in group.sources]
  is_device = any(isinstance(v, jax.Array) for v in raw_vals)
  if not is_device:
    return _exec_host_group(group, source, cache)
  dev_vals = [jnp.asarray(v) for v in raw_vals]
  if group.mode == "scanned_source_vmap":
    return _exec_device_vmap(group, dev_vals, mesh)
  if group.mode == "scanned_source_host":
    return _exec_device_scanned_host(group, dev_vals)
  return _exec_device_unscanned(group, dev_vals, mesh)


def convert(
    plan: Plan,
    source: Source,
    sink: Sink,
    *,
    mesh: jax.sharding.Mesh | None = None,
    release_source_buffers: bool = False,
) -> Any:
  """Executes `plan` eagerly from `source` into `sink` on host NumPy or device JAX arrays."""
  _validate_eager_preconditions(plan, source, sink, mesh)
  cache: dict[str, ops.Array] = {}
  emitted_ptrs: set[int] = set()
  emitted_ids: set[int] = set()
  emitted_sigs: set[tuple[Any, ...]] = set()
  try:
    sink.open(plan)
    t0 = time.monotonic()
    for idx, grp in enumerate(plan.groups):
      tensors = _exec_eager_group(grp, source, cache, mesh)
      sink.write(grp, tensors)
      exhausted = [cache.pop(s) for s in grp.sources if plan.last_reader.get(s) == idx and s in cache]
      if release_source_buffers:
        _release_exhausted_sources(exhausted, tensors, emitted_ptrs, emitted_ids, emitted_sigs)
    sink.set_convert_time(time.monotonic() - t0)
    return sink.close()
  except Exception:
    _safe_abort(sink)
    raise


def convert_lazy(plan: Plan, source: Source, sink: LazySink) -> Any:
  """Executes a host-NumPy `plan` lazily into `sink` without materializing tensors until thunks run."""
  if not callable(getattr(sink, "write_lazy", None)):
    raise TypeError(f"convert_lazy() requires a LazySink with write_lazy(), got {type(sink).__name__}")
  for grp in plan.groups:
    if grp.mode == "scanned_source_vmap":
      raise ValueError("convert_lazy() does not support device mode 'scanned_source_vmap'")
    if any(spec.sharding is not None for spec in grp.targets.values()):
      raise ValueError("convert_lazy() does not support non-None LeafSpec.sharding")

  try:
    sink.open(plan)
    for grp in plan.groups:
      fn = _eval_lazy_scanned_target if grp.mode == "scanned_target_host" else _eval_lazy_group_target
      thunks = {t: (functools.partial(fn, grp, t, source), spec) for t, spec in grp.targets.items()}
      sink.write_lazy(grp, thunks)
    return sink.close()
  except Exception:
    _safe_abort(sink)
    raise


def _cast_default_float(val: Any, default_dt: str, xp: Any) -> Any:
  """Casts floating `val` to `default_dt` under the planner's cast guard, so FP8 and float64 raise `dtype_mismatch`."""
  cur_dt, want_dt = np.dtype(val.dtype), ops.np_dtype(default_dt)
  if not jnp.issubdtype(cur_dt, jnp.floating) or cur_dt == want_dt:
    return val
  check_cast_allowed(cur_dt, want_dt)
  return ops.execute(({"cast": {"src_dtype": cur_dt.name, "dst_dtype": default_dt}},), xp, (val,))[0]


def _apply_manifest_rule(
    rule: Mapping[str, Any],
    src_weights: Mapping[str, ops.Array],
    tmp: dict[str, Any],
    tmp_has_cast: dict[str, bool],
    out: dict[str, ops.Array],
    dropped: set[str],
    default_dt: str | None,
    xp: Any,
    mesh: jax.sharding.Mesh | None,
) -> None:
  """Executes one active manifest rule and stores outputs into `tmp` or `out`."""
  asarray = np.asarray if xp is np else jnp.asarray
  xs = tuple(tmp.pop(k) if k.startswith(_TMP) else asarray(src_weights[k]) for k in rule["source_keys"])
  anc_cast = any(tmp_has_cast.pop(k, False) for k in rule["source_keys"] if k.startswith(_TMP))
  has_cast = anc_cast or any(("cast" in op or "quantize_fp8" in op) for op in rule["ops"])
  ys = ops.execute(rule["ops"], xp, xs) if rule["ops"] else xs
  if all(t.startswith(_TMP) for t in rule["target_keys"]):
    for t, y in zip(rule["target_keys"], ys, strict=True):
      tmp[t] = y
      tmp_has_cast[t] = has_cast
    return
  raw_sh = rule.get("sharding")
  sharding = (
      jax.sharding.NamedSharding(mesh, _pspec_from_raw(tuple(raw_sh)))
      if (xp is jnp and mesh is not None and raw_sh is not None)
      else None
  )
  for t, y in zip(rule["target_keys"], ys, strict=True):
    if t in dropped:
      continue
    val = _cast_default_float(y, default_dt, xp) if (default_dt is not None and not has_cast) else y
    out[t] = _constrain_or_reshard(val, sharding) if sharding is not None else val


def execute_manifest(
    manifest: str | Mapping[str, Any],
    src_weights: Mapping[str, ops.Array],
    mesh: jax.sharding.Mesh | None = None,
) -> dict[str, ops.Array]:
  """Executes a Protocol `weight_mapping` manifest left-to-right (pure and outer-`jax.jit`-able)."""
  spec = ops.validate_manifest(manifest)
  bad_tmp = [k for k in src_weights if k.startswith(_TMP)]
  if bad_tmp:
    raise PlanError("invalid_rule", [f"src_weights must not contain {_TMP!r} keys: {bad_tmp!r}"])

  rules, dropped = spec["rules"], set(spec["dropped_keys"])
  tied_dst = {dst for _, dst in spec["tied_keys"]}
  default_dt: str | None = spec.get("default_float_dtype")
  xp = np if (mesh is None and src_weights and all(isinstance(v, np.ndarray) for v in src_weights.values())) else jnp
  asarray = np.asarray if xp is np else jnp.asarray

  consumed = {k for r in rules for k in r["source_keys"] if not k.startswith(_TMP)} | dropped | tied_dst
  out: dict[str, ops.Array] = {
      k: (_cast_default_float(asarray(v), default_dt, xp) if default_dt is not None else asarray(v))
      for k, v in src_weights.items()
      if k not in consumed
  }
  tmp: dict[str, Any] = {}
  tmp_has_cast: dict[str, bool] = {}
  for rule, is_skipped in zip(
      rules, dropped_rule_mask([(r["source_keys"], r["target_keys"]) for r in rules], dropped), strict=True
  ):
    if is_skipped:
      for k in rule["source_keys"]:
        tmp.pop(k, None)
        tmp_has_cast.pop(k, None)
      continue
    _apply_manifest_rule(rule, src_weights, tmp, tmp_has_cast, out, dropped, default_dt, xp, mesh)

  for src_t, dst_t in spec["tied_keys"]:
    if dst_t in dropped:
      continue
    if src_t not in out:
      raise PlanError("unfired_rule", [f"Tied target source {src_t!r} was not produced"])
    out[dst_t] = out[src_t]
  return out


def to_hf_impl(src_rule: str | Mapping[str, Any], src_weights: Mapping[str, ops.Array]) -> dict[str, ops.Array]:
  """Pure outer-jittable kernel executing a source -> canonical HF manifest (`mesh=None`)."""
  spec = ops.validate_manifest(src_rule)
  tied_dst = [dst for _, dst in spec["tied_keys"]]
  manifest = {**spec, "tied_keys": [], "dropped_keys": [*spec["dropped_keys"], *tied_dst]}
  return execute_manifest(manifest, src_weights, mesh=None)


def from_hf_impl(
    dst_rule: str | Mapping[str, Any],
    hf_weights: Mapping[str, ops.Array],
    mesh: jax.sharding.Mesh | None = None,
) -> dict[str, ops.Array]:
  """Pure outer-jittable kernel executing a canonical HF -> target manifest."""
  return execute_manifest(dst_rule, hf_weights, mesh=mesh)


def to_hf(src_rule: str, src_weights: Mapping[str, ops.Array]) -> dict[str, ops.Array]:
  """Protocol §2.1 / One-Pager §1 strict-`str` boundary wrapper for `to_hf_impl`."""
  if not isinstance(src_rule, str):
    raise TypeError(f"to_hf() requires a JSON str manifest, got {type(src_rule).__name__}")
  return to_hf_impl(src_rule, src_weights)


def from_hf(
    dst_rule: str,
    hf_weights: Mapping[str, ops.Array],
    mesh: jax.sharding.Mesh | None = None,
) -> dict[str, ops.Array]:
  """Protocol §2.1 / One-Pager §1 strict-`str` boundary wrapper for `from_hf_impl`."""
  if not isinstance(dst_rule, str):
    raise TypeError(f"from_hf() requires a JSON str manifest, got {type(dst_rule).__name__}")
  return from_hf_impl(dst_rule, hf_weights, mesh=mesh)
