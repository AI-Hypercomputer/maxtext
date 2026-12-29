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

"""Eager weight conversion executor and Sink protocol."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
import functools
import logging
import time
from typing import Any, Protocol, TypeAlias

import jax
import numpy as np

from maxtext.weights import layout
from maxtext.weights import ops
from maxtext.weights.layout import LeafSpec, Names
from maxtext.weights.plan import Plan, PlanGroup, PlanStage

__all__ = [
    "DictSink",
    "LazySink",
    "Sink",
    "Source",
    "Thunk",
    "convert",
    "convert_lazy",
    "source_from_tree",
]

Source: TypeAlias = Mapping[str, ops.Array] | Callable[[str], ops.Array]
Thunk: TypeAlias = Callable[[], np.ndarray]

_TMP = ops.TMP_KEY_PREFIX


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


def _fetch(
    source: Source,
    key: str,
    cache: dict[str, ops.Array] | None = None,
    *,
    store: bool = True,
) -> ops.Array:
  """Reads `key` from a mapping or callable `Source`, optionally caching until `last_reader`."""
  if cache is not None and key in cache:
    return cache[key]
  val = source[key] if isinstance(source, Mapping) else source(key)
  if cache is not None and store:
    cache[key] = val
  return val


def _run_stages(stages: Sequence[PlanStage], init_env: Mapping[str, Any], xp: Any) -> dict[str, Any]:
  """Executes `PlanStage`s sequentially on `xp` (`np` or `jnp`), dropping consumed `__tmp__:*` keys."""
  env = dict(init_env)
  for st in stages:
    xs = tuple(env.pop(k) if k.startswith(_TMP) else env[k] for k in st.source_keys)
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
  a1 = axes[0] % arr.ndim
  a2 = axes[1] % (arr.ndim - 1)
  a2_orig = a2 + (1 if a1 <= a2 else 0)
  slot, blk = divmod(flat_row, arr.shape[a2_orig])
  idx: list[Any] = [slice(None)] * arr.ndim
  idx[a1] = slot
  idx[a2_orig] = blk
  return np.array(arr[tuple(idx)], copy=True)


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


def _exec_scanned_target_host(
    group: PlanGroup,
    source: Source,
    cache: dict[str, ops.Array] | None = None,
    keep_keys: AbstractSet[str] = frozenset(),
) -> dict[str, ops.Array]:
  """Pre-allocates one host buffer per target and fills `scanned_target_host` slices in place."""
  aliased = {dst_t for _, dst_t in group.tie_aliases}
  bufs: dict[str, np.ndarray] = {
      t: np.empty(spec.shape, dtype=spec.dtype) for t, spec in group.targets.items() if t not in aliased
  }
  for k, src_keys in enumerate(group.source_slices):
    init_env = {f"in_{i}": np.asarray(_fetch(source, sk, cache, store=sk in keep_keys)) for i, sk in enumerate(src_keys)}
    env = _run_stages(group.stages, init_env, np)
    for tgt, slot_k in group.target_slice_key.items():
      _write_slice_inplace(
          bufs[tgt], np.asarray(env[slot_k]), group.target_write_axes[tgt], group.target_write_indices[tgt][k]
      )
  return _attach_tie_aliases(dict(bufs), group)


def _exec_host_group(
    group: PlanGroup,
    source: Source,
    cache: dict[str, ops.Array] | None,
    keep_keys: AbstractSet[str] = frozenset(),
) -> dict[str, ops.Array]:
  """Executes one host-NumPy or `Synthesize` `PlanGroup`."""
  aliased = {d for _, d in group.tie_aliases}
  if group.synthesize_fill is not None:
    out = {
        t: np.full(spec.shape, group.synthesize_fill, dtype=spec.dtype)
        for t, spec in group.targets.items()
        if t not in aliased
    }
    return _attach_tie_aliases(out, group)
  if group.mode == "scanned_target_host":
    return _exec_scanned_target_host(group, source, cache, keep_keys)
  src_vals = [np.asarray(_fetch(source, s, cache, store=s in keep_keys)) for s in group.sources]
  if group.mode == "scanned_source_host":
    return _exec_scanned_source_host(group, src_vals)
  if not group.stages:
    only_t = next(t for t in group.targets if t not in aliased)
    return _attach_tie_aliases({only_t: src_vals[0]}, group)
  env = _run_stages(group.stages, dict(zip(group.sources, src_vals, strict=True)), np)
  out = {t: env[t] for t in group.targets if t not in aliased}
  return _attach_tie_aliases(out, group)


def _eval_lazy_scanned_target(group: PlanGroup, target: str, source: Source) -> np.ndarray:
  """Materializes a single target of a `scanned_target_host` group by slicing per layer without stacking siblings."""
  alias_src = {dst_t: src_t for src_t, dst_t in group.tie_aliases}
  real_tgt = target
  while real_tgt in alias_src:  # Ties may chain (`a -> b`, `b -> c`); follow them to the produced target.
    real_tgt = alias_src[real_tgt]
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


def _validate_eager_preconditions(
    plan: Plan,
    sink: Sink,
    *,
    mesh: jax.sharding.Mesh | None,
    release_source_buffers: bool,
) -> None:
  """Checks eager `convert()` preconditions before `sink.open(plan)`."""
  if mesh is not None:
    raise NotImplementedError("Device mesh execution is not yet supported")
  if release_source_buffers:
    raise NotImplementedError("release_source_buffers is not yet supported")
  if not callable(getattr(sink, "write", None)):
    raise TypeError(f"convert() requires a Sink with write(), got {type(sink).__name__}")
  for grp in plan.groups:
    if grp.mode == "scanned_source_vmap":
      raise NotImplementedError("Device scanned_source_vmap execution is not yet supported")
    if any(spec.sharding is not None for spec in grp.targets.values()):
      raise ValueError(f"Host-NumPy group {grp.mode!r} cannot carry non-None LeafSpec.sharding")


def convert(
    plan: Plan,
    source: Source,
    sink: Sink,
    *,
    mesh: jax.sharding.Mesh | None = None,
    release_source_buffers: bool = False,
) -> Any:
  """Executes a host-NumPy `plan` eagerly from `source` into `sink`."""
  _validate_eager_preconditions(plan, sink, mesh=mesh, release_source_buffers=release_source_buffers)
  cache: dict[str, ops.Array] = {}
  try:
    sink.open(plan)
    t0 = time.monotonic()
    for idx, grp in enumerate(plan.groups):
      keep_keys = frozenset(s for s in grp.sources if plan.last_reader.get(s, -1) > idx)
      tensors = _exec_host_group(grp, source, cache, keep_keys)
      sink.write(grp, tensors)
      for s_key in grp.sources:
        if plan.last_reader.get(s_key) == idx:
          cache.pop(s_key, None)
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
