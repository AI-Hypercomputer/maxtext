# Copyright 2023–2026 Google LLC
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

"""Context-scoped cotangent-tape primitives for zero-bubble B/W gradient splitting.

When no scope is active (`active() is None`), `dot_general` and `gmm` forward directly
to their underlying primitives with zero trace or HLO overhead.

Under V-shaped zero-bubble schedules (`zb_v`, `dualpipe_v`), backward execution splits
into:
  1. `record_scope()`: abstract shape pass (`jax.eval_shape`) recording per-op activation
     and cotangent shapes (`TapeRecord` / `ShardMapRecord`), deduplicating shared `lhs`
     inputs within each scope.
  2. `b_scope(slots)`: input-gradient pass (`B`) executing forward + activation `dX` only
     (with weights stop-gradiented so zero weight-grad FLOPs or reductions run in `B`) and
     emitting `(lhs, dy[, group_sizes_f32])` cotangent tapes through JAX autodiff.
  3. `w_scope(tapes)` + `w_contrib()`: deferred weight-gradient pass (`W`) consuming
     recorded tapes to emit pure weight-grad matmuls/`tgmm`s with zero activation FLOPs
     and zero token-routing / all-to-all collectives.
"""

# pylint: disable=missing-function-docstring,protected-access,unnecessary-lambda,too-many-nested-blocks,comparison-with-itself

from collections.abc import Iterator, Sequence
import contextlib
import contextvars
import dataclasses
import functools
import math
from typing import Any, Literal

import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec

Mode = Literal["record", "b", "w", "w_capture"]
GmmBackend = Literal["megablox", "jax_ragged_dot", "tokamax_ragged_dot"]


@dataclasses.dataclass(frozen=True)
class DotConfig:
  """Static hashable configuration for a `lax.dot_general` call."""

  dimension_numbers: tuple[tuple[tuple[int, ...], tuple[int, ...]], tuple[tuple[int, ...], tuple[int, ...]]]
  precision: Any
  preferred_element_type: jnp.dtype | None
  out_sharding: NamedSharding | PartitionSpec | None


@dataclasses.dataclass(frozen=True)
class GmmConfig:
  """Static hashable configuration for an unquantized grouped matmul call."""

  backend_kind: GmmBackend
  preferred_element_type: jnp.dtype
  rhs_dtype: jnp.dtype
  tiling: tuple[int, ...]
  has_group_offset_zero: bool
  interpret: bool | None
  use_tokamax_backend: bool
  weight_gather_axes: tuple[tuple[str, int], ...]
  lhs_vma_axes: tuple[str, ...]
  rhs_vma_axes: tuple[str, ...]
  use_gmm_v2: bool
  use_gmm_v2_heuristic_tiling: bool
  use_dlhs_transpose_rhs: bool
  fuse_dlhs_scale: bool
  tokamax_use_group_sizes_wrapper: bool


@dataclasses.dataclass(frozen=True)
class TapeRecord:
  """Trace-time shape and sharding descriptor for a deferred op or custom block."""

  kind: Literal["dot_general", "gmm", "custom"]
  slot_avals: Any
  spec: Any = None
  lhs_ref: int | None = None
  gs_ref: int | None = None
  gmm_cfg: GmmConfig | None = None

  @property
  def specs(self) -> Any:
    """Alias for `spec`."""
    return self.spec


@dataclasses.dataclass(frozen=True)
class ShardMapRecord:
  """Trace-time descriptor for a `jax.shard_map` block (e.g. routed MoE)."""

  entries: tuple[TapeRecord, ...]
  vma_axes: tuple[str, ...]
  kind: Literal["shard_map"] = "shard_map"


RecordItem = TapeRecord | ShardMapRecord


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TapeEntry:
  """Per-op slot / cotangent-tape PyTree node."""

  lhs: jax.Array | None
  dy: jax.Array
  group_sizes_f32: jax.Array | None = None
  kind: str = dataclasses.field(default="dot_general", metadata={"static": True})
  lhs_ref: int | None = dataclasses.field(default=None, metadata={"static": True})
  gs_ref: int | None = dataclasses.field(default=None, metadata={"static": True})
  gmm_cfg: GmmConfig | None = dataclasses.field(default=None, metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ShardMapTape:
  """Grouped slot / cotangent-tape PyTree node threaded into `jax.shard_map`."""

  entries: tuple[TapeEntry, ...]
  vma_axes: tuple[str, ...] = dataclasses.field(default=(), metadata={"static": True})
  leaf_specs: tuple[tuple[PartitionSpec | None, ...], ...] = dataclasses.field(default=(), metadata={"static": True})

  @property
  def in_specs(self) -> "ShardMapTape":
    """Returns a `ShardMapTape` tree of `PartitionSpec`s for `jax.shard_map`."""
    spec_entries = tuple(
        TapeEntry(
            lhs=specs[0],
            dy=specs[1],
            group_sizes_f32=specs[2] if len(specs) > 2 else None,
            kind=entry.kind,
            lhs_ref=entry.lhs_ref,
            gs_ref=entry.gs_ref,
            gmm_cfg=entry.gmm_cfg,
        )
        for entry, specs in zip(self.entries, self.leaf_specs, strict=True)
    )
    return ShardMapTape(entries=spec_entries, vma_axes=self.vma_axes, leaf_specs=self.leaf_specs)


SlotItem = Any


def _is_aval_leaf(x: Any) -> bool:
  return isinstance(x, jax.ShapeDtypeStruct) or (
      hasattr(x, "shape") and hasattr(x, "dtype") and not isinstance(x, (tuple, list, dict))
  )


class _RecordState:
  """Mutable state active during `record_scope` or `shard_map_record_scope`."""

  def __init__(self, *, dedup_lhs: bool = True, mesh: Mesh | None = None):
    self.mode: Mode = "record"
    self.dedup_lhs = dedup_lhs
    self.mesh = mesh
    self.records: list[RecordItem] = []
    self._live_refs: list[Any] = []
    self._seen_lhs: dict[tuple[Any, ...], int] = {}
    self._seen_gs: dict[tuple[Any, ...], int] = {}

  def register_lhs(self, lhs: jax.Array, lhs_key: Any = None) -> int | None:
    if not self.dedup_lhs:
      return None
    anchor = lhs if lhs_key is None else lhs_key
    self._live_refs.append(anchor)
    if isinstance(anchor, tuple):
      key = (
          tuple(id(x) if hasattr(x, "aval") or isinstance(x, jax.Array) else x for x in anchor),
          lhs.shape,
          lhs.dtype,
      )
    else:
      key = (id(anchor), lhs.shape, lhs.dtype)
    idx = len(self.records)
    if key in self._seen_lhs:
      return self._seen_lhs[key]
    self._seen_lhs[key] = idx
    return None

  def register_gs(self, gs: jax.Array) -> int | None:
    if not self.dedup_lhs:
      return None
    self._live_refs.append(gs)
    key = (id(gs), gs.shape)
    idx = len(self.records)
    if key in self._seen_gs:
      return self._seen_gs[key]
    self._seen_gs[key] = idx
    return None


class _BState:
  """Mutable cursor state active during `b_scope` or `b_subscope`."""

  def __init__(self, slots: Sequence[SlotItem]):
    self.mode: Mode = "b"
    self.slots = tuple(slots)
    self.cursor = 0

  def pop(self) -> SlotItem:
    if self.cursor >= len(self.slots):
      raise IndexError(
          f"zbv_ops b_scope exhausted: attempted to pop item {self.cursor} from {len(self.slots)} recorded slots."
      )
    item = self.slots[self.cursor]
    self.cursor += 1
    return item


class _WState:
  """Mutable cursor and scalar-contribution accumulator active during `w_scope`."""

  def __init__(self, tapes: Sequence[SlotItem], contribs: list[jax.Array] | None = None):
    self.mode: Mode = "w"
    self.tapes = tuple(tapes)
    self.cursor = 0
    self.contribs: list[jax.Array] = [] if contribs is None else contribs
    self.resolved_lhs: dict[int, jax.Array] = {}
    self.resolved_gs: dict[int, jax.Array] = {}

  def pop_with_index(self) -> tuple[int, SlotItem]:
    if self.cursor >= len(self.tapes):
      raise IndexError(
          f"zbv_ops w_scope exhausted: attempted to pop item {self.cursor} from {len(self.tapes)} recorded tapes."
      )
    idx = self.cursor
    item = self.tapes[idx]
    self.cursor += 1
    return idx, item

  def resolve_lhs(self, idx: int, entry: TapeEntry) -> jax.Array:
    if entry.lhs_ref is None:
      assert entry.lhs is not None
      self.resolved_lhs[idx] = entry.lhs
      return entry.lhs
    return self.resolved_lhs[entry.lhs_ref]

  def resolve_gs(self, idx: int, entry: TapeEntry) -> jax.Array:
    if entry.gs_ref is None:
      assert entry.group_sizes_f32 is not None
      self.resolved_gs[idx] = entry.group_sizes_f32
      return entry.group_sizes_f32
    return self.resolved_gs[entry.gs_ref]


class _WCaptureState:
  """Trace-time state collecting deferred W ops and their RHS tensors for shard-local W."""

  def __init__(self):
    self.mode: Mode = "w_capture"
    self.ops: list[dict[str, Any]] = []
    self.captured_rhs: list[jax.Array] = []


_STATE: contextvars.ContextVar[_RecordState | _BState | _WState | _WCaptureState | None] = contextvars.ContextVar(
    "zbv_ops_state", default=None
)
_SHARD_LOCAL: contextvars.ContextVar[bool] = contextvars.ContextVar("zbv_ops_shard_local", default=False)
_DENSE_RECORD_CTX: contextvars.ContextVar[tuple[Mesh | None, tuple[Any, ...], Any] | None] = contextvars.ContextVar(
    "zbv_ops_dense_record_ctx", default=None
)


@contextlib.contextmanager
def dense_record_context(
    mesh: Mesh | None,
    kernel_axes: tuple[Any, ...],
    slice_bounds: Any = None,
) -> Iterator[None]:
  """Provides `DenseGeneral` logical kernel axes during `record_scope` for TP cotangent tape sharding."""
  tok = _DENSE_RECORD_CTX.set((mesh, kernel_axes, slice_bounds))
  try:
    yield
  finally:
    _DENSE_RECORD_CTX.reset(tok)


def active() -> Mode | None:
  """Returns the currently active `zbv_ops` mode (`'record'`, `'b'`, `'w'`, `'w_capture'`), or `None`."""
  st = _STATE.get()
  return None if st is None else st.mode


def is_shard_local() -> bool:
  """Returns True when executing inside a `shard_local_scope()` (`jax.shard_map` body)."""
  return bool(_SHARD_LOCAL.get())


@contextlib.contextmanager
def shard_local_scope() -> Iterator[None]:
  """Marks execution as inside a single-device `jax.shard_map` body (skipping global sharding constraints)."""
  tok = _SHARD_LOCAL.set(True)
  try:
    yield
  finally:
    _SHARD_LOCAL.reset(tok)


@contextlib.contextmanager
def w_capture_scope() -> Iterator[_WCaptureState]:
  """Captures deferred `dot_general` and MoE W-op descriptors and their parameter-derived RHS tensors."""
  st = _WCaptureState()
  tok = _STATE.set(st)
  try:
    yield st
  finally:
    _STATE.reset(tok)


def register_moe_w_capture(rhs_tensors: Sequence[jax.Array], local_wgrad_fn: Any) -> None:
  """Registers a routed-MoE block during `w_capture_scope()` for shard-local W execution."""
  st = _STATE.get()
  if not isinstance(st, _WCaptureState):
    raise RuntimeError("register_moe_w_capture() requires an active w_capture_scope().")
  start = len(st.captured_rhs)
  st.captured_rhs.extend(rhs_tensors)
  st.ops.append(
      {
          "kind": "moe",
          "rhs_indices": tuple(range(start, len(st.captured_rhs))),
          "local_wgrad_fn": local_wgrad_fn,
      }
  )


def local_dot_wgrad(
    cfg: DotConfig,
    lhs_local: jax.Array,
    dy_local: jax.Array,
    rhs_shape: tuple[int, ...],
    rhs_dtype: jnp.dtype,
    *,
    accum_f32: bool = False,
) -> jax.Array:
  """Computes a pure shard-local `dot_general` weight gradient with zero cross-device collectives.

  When `accum_f32=True` and `rhs_dtype` is floating-point, emits the `dot_general` output directly in
  `float32` (preserving MXU fp32 accumulation before shard-local fp32 accumulation and post-schedule
  reduction instead of truncating each shard's partial gradient to `bf16`).
  """
  if accum_f32 and jnp.issubdtype(jnp.dtype(rhs_dtype), jnp.floating):
    (lhs_c, rhs_c), (lhs_b, rhs_b) = cfg.dimension_numbers
    lhs_nc = tuple(d for d in range(lhs_local.ndim) if d not in lhs_c and d not in lhs_b)
    rhs_nc = tuple(d for d in range(len(rhs_shape)) if d not in rhs_c and d not in rhs_b)
    n_b = len(lhs_b)
    dy_b = tuple(range(n_b))
    dy_lhs_nc = tuple(range(n_b, n_b + len(lhs_nc)))
    raw = lax.dot_general(
        lhs_local,
        dy_local,
        dimension_numbers=((lhs_nc, dy_lhs_nc), (lhs_b, dy_b)),
        precision=cfg.precision,
        preferred_element_type=jnp.float32,
    )
    out_order = rhs_b + rhs_c + rhs_nc
    perm = tuple(out_order.index(d) for d in range(len(rhs_shape)))
    return lax.transpose(raw, perm) if perm != tuple(range(len(rhs_shape))) else raw

  local_cfg = DotConfig(
      dimension_numbers=cfg.dimension_numbers,
      precision=cfg.precision,
      preferred_element_type=cfg.preferred_element_type,
      out_sharding=None,
  )
  rhs_aval = jax.ShapeDtypeStruct(rhs_shape, rhs_dtype)
  (drhs,) = jax.linear_transpose(lambda r: _raw_dot_general(local_cfg, lhs_local, r), rhs_aval)(dy_local)
  return drhs


@contextlib.contextmanager
def record_scope(*, dedup_lhs: bool = True, mesh: Mesh | None = None) -> Iterator[list[RecordItem]]:
  """Records `TapeRecord` / `ShardMapRecord` descriptors during `jax.eval_shape`.

  Note: pass a fresh lambda to `jax.eval_shape(lambda *a: fn(*a), ...)` (or call
  `zbv_ops.record(fn, *args)`) so JAX's `eval_shape` cache does not reuse a trace
  recorded outside `record_scope`.
  """
  st = _RecordState(dedup_lhs=dedup_lhs, mesh=mesh)
  tok = _STATE.set(st)
  try:
    yield st.records
  finally:
    st._live_refs.clear()
    _STATE.reset(tok)


def record(fn: Any, *args: Any, dedup_lhs: bool = True, **kwargs: Any) -> list[RecordItem]:
  """Runs `jax.eval_shape` on a fresh wrapper around `fn` inside `record_scope`."""
  with record_scope(dedup_lhs=dedup_lhs) as records:
    jax.eval_shape(lambda *a, **kw: fn(*a, **kw), *args, **kwargs)
  return records


def record_slot(slot_avals: Any, spec: Any = None) -> None:
  """Appends a custom PyTree slot descriptor (e.g. a deduplicated MoE shard_map tuple).

  Args:
    slot_avals: PyTree of `jax.ShapeDtypeStruct` (or array/aval objects with
      `.shape` and `.dtype`) at per-stage global shape.
    spec: Optional matching PyTree of `PartitionSpec | None`.
  """
  st = _STATE.get()
  if not isinstance(st, _RecordState):
    raise RuntimeError("record_slot() requires an active record_scope().")
  norm_avals = jax.tree_util.tree_map(
      lambda a: None if a is None else jax.ShapeDtypeStruct(tuple(a.shape), jnp.dtype(a.dtype)),
      slot_avals,
      is_leaf=lambda x: x is None or _is_aval_leaf(x),
  )
  st.records.append(TapeRecord(kind="custom", slot_avals=norm_avals, spec=spec))


def pop_slot() -> Any:
  """Pops and returns the next slot entry in `b_scope`."""
  st = _STATE.get()
  if not isinstance(st, _BState):
    raise RuntimeError("pop_slot() requires an active b_scope().")
  return st.pop()


def pop_tape() -> Any:
  """Pops and returns the next recorded tape entry in `w_scope`."""
  st = _STATE.get()
  if not isinstance(st, _WState):
    raise RuntimeError("pop_tape() requires an active w_scope().")
  _, item = st.pop_with_index()
  return item


@contextlib.contextmanager
def shard_map_record_scope(mesh: Mesh, vma_axes: Sequence[str], *, dedup_lhs: bool | None = None) -> Iterator[None]:
  """Records local GMM ops inside a `jax.shard_map` and lifts them to global stage shapes."""
  parent = _STATE.get()
  if not isinstance(parent, _RecordState):
    raise RuntimeError("shard_map_record_scope requires an enclosing record_scope().")
  use_dedup = parent.dedup_lhs if dedup_lhs is None else dedup_lhs
  inner = _RecordState(dedup_lhs=use_dedup)
  tok = _STATE.set(inner)
  exc_occurred = False
  try:
    yield
  except BaseException:
    exc_occurred = True
    raise
  finally:
    inner._live_refs.clear()
    _STATE.reset(tok)
    if not exc_occurred:
      vma_tuple = tuple(vma_axes)
      vma_factor = math.prod(mesh.shape[a] for a in vma_tuple) if vma_tuple else 1
      lifted_entries: list[TapeRecord] = []
      for rec in inner.records:
        if not isinstance(rec, TapeRecord) or rec.kind == "custom":
          raise TypeError(f"Unsupported inner record in shard_map_record_scope: {rec!r}.")
        global_avals: list[jax.ShapeDtypeStruct | None] = []
        global_specs: list[PartitionSpec | None] = []
        for aval in rec.slot_avals:
          if aval is None:
            global_avals.append(None)
            global_specs.append(None)
          else:
            if aval.ndim == 0:
              raise ValueError("ShardMap tape leaves must have rank >= 1.")
            g_shape = (aval.shape[0] * vma_factor, *aval.shape[1:])
            g_spec = (
                PartitionSpec(vma_tuple if len(vma_tuple) > 1 else vma_tuple[0], *([None] * (aval.ndim - 1)))
                if vma_tuple
                else PartitionSpec(*([None] * aval.ndim))
            )
            global_avals.append(jax.ShapeDtypeStruct(g_shape, aval.dtype))
            global_specs.append(g_spec)
        lifted_entries.append(
            TapeRecord(
                kind=rec.kind,
                slot_avals=tuple(global_avals),
                spec=tuple(global_specs),
                lhs_ref=rec.lhs_ref,
                gs_ref=rec.gs_ref,
                gmm_cfg=rec.gmm_cfg,
            )
        )
      parent.records.append(ShardMapRecord(entries=tuple(lifted_entries), vma_axes=vma_tuple))


def _make_entry_zeros(rec: TapeRecord, prefix: tuple[int, ...]) -> Any:
  if rec.kind == "custom":
    return jax.tree_util.tree_map(
        lambda a: None if a is None else jnp.zeros(prefix + tuple(a.shape), dtype=a.dtype),
        rec.slot_avals,
        is_leaf=lambda x: x is None or _is_aval_leaf(x),
    )

  def _z(aval: jax.ShapeDtypeStruct | None) -> jax.Array | None:
    if aval is None:
      return None
    return jnp.zeros(prefix + tuple(aval.shape), dtype=aval.dtype)

  lhs = _z(rec.slot_avals[0])
  dy = _z(rec.slot_avals[1])
  assert dy is not None
  gs = _z(rec.slot_avals[2]) if len(rec.slot_avals) > 2 else None
  return TapeEntry(
      lhs=lhs,
      dy=dy,
      group_sizes_f32=gs,
      kind=rec.kind,
      lhs_ref=rec.lhs_ref,
      gs_ref=rec.gs_ref,
      gmm_cfg=rec.gmm_cfg,
  )


def make_slots(records: Sequence[RecordItem], num_stages: int | None = None) -> tuple[SlotItem, ...]:
  """Allocates a zero-initialized slot PyTree from `record_scope()` descriptors."""
  prefix = () if num_stages is None else (int(num_stages),)
  out: list[SlotItem] = []
  for item in records:
    if isinstance(item, TapeRecord):
      out.append(_make_entry_zeros(item, prefix))
    elif isinstance(item, ShardMapRecord):
      entries = tuple(_make_entry_zeros(r, prefix) for r in item.entries)
      leaf_specs = tuple(r.spec for r in item.entries)
      out.append(ShardMapTape(entries=entries, vma_axes=item.vma_axes, leaf_specs=leaf_specs))
    else:
      raise TypeError(f"Unknown record item: {type(item)}")
  return tuple(out)


def _prepend_stage_spec(spec: PartitionSpec | None, stage_axis: str | None, ndim: int) -> PartitionSpec:
  base = tuple(spec) if spec is not None else (None,) * ndim
  if len(base) < ndim:
    base = base + (None,) * (ndim - len(base))
  if stage_axis is None:
    return PartitionSpec(*base)
  return PartitionSpec(stage_axis, *base)


def slot_specs(records: Sequence[RecordItem], stage_axis: str | None = None) -> tuple[SlotItem, ...]:
  """Returns a PyTree of `PartitionSpec`s matching `make_slots(records, ...)`."""

  def _entry_specs(rec: TapeRecord) -> Any:
    if rec.kind == "custom":
      if rec.spec is None:
        return jax.tree_util.tree_map(
            lambda a: None if a is None else _prepend_stage_spec(None, stage_axis, len(a.shape)),
            rec.slot_avals,
            is_leaf=lambda x: x is None or _is_aval_leaf(x),
        )
      return jax.tree_util.tree_map(
          lambda a, sp: None if a is None else _prepend_stage_spec(sp, stage_axis, len(a.shape)),
          rec.slot_avals,
          rec.spec,
          is_leaf=lambda x: x is None or _is_aval_leaf(x) or isinstance(x, PartitionSpec),
      )

    s_list: list[Any] = []
    rec_specs = rec.spec if rec.spec is not None else (None,) * len(rec.slot_avals)
    for aval, spec in zip(rec.slot_avals, rec_specs, strict=True):
      if aval is None:
        s_list.append(None)
      else:
        s_list.append(_prepend_stage_spec(spec, stage_axis, aval.ndim))
    return TapeEntry(
        lhs=s_list[0],
        dy=s_list[1],
        group_sizes_f32=s_list[2] if len(s_list) > 2 else None,
        kind=rec.kind,
        lhs_ref=rec.lhs_ref,
        gs_ref=rec.gs_ref,
        gmm_cfg=rec.gmm_cfg,
    )

  out: list[SlotItem] = []
  for item in records:
    if isinstance(item, TapeRecord):
      out.append(_entry_specs(item))
    elif isinstance(item, ShardMapRecord):
      entries = tuple(_entry_specs(r) for r in item.entries)
      out.append(ShardMapTape(entries=entries, vma_axes=item.vma_axes, leaf_specs=tuple(r.spec for r in item.entries)))
    else:
      raise TypeError(f"Unknown record item: {type(item)}")
  return tuple(out)


def tape_bytes(records: Sequence[RecordItem]) -> int:
  """Returns per-stage byte count of one cotangent tape described by `records`."""
  total = 0
  for item in records:
    sub = item.entries if isinstance(item, ShardMapRecord) else (item,)
    for rec in sub:
      leaves = jax.tree_util.tree_leaves(rec.slot_avals, is_leaf=_is_aval_leaf)
      for aval in leaves:
        if aval is not None and _is_aval_leaf(aval):
          total += int(math.prod(aval.shape)) * jnp.dtype(aval.dtype).itemsize
  return total


@contextlib.contextmanager
def b_scope(slots: Sequence[SlotItem]) -> Iterator[None]:
  """Activates split-`B` mode, consuming `slots` to emit cotangent tapes."""
  st = _BState(slots)
  tok = _STATE.set(st)
  exc_occurred = False
  try:
    yield
  except BaseException:
    exc_occurred = True
    raise
  finally:
    _STATE.reset(tok)
    if not exc_occurred and st.cursor != len(st.slots):
      raise AssertionError(
          f"zbv_ops b_scope consumed {st.cursor} of {len(st.slots)} slots; forward op count mismatched record_scope."
      )


def next_shard_map_slot() -> ShardMapTape:
  """Pops the next `ShardMapTape` in `b_scope` before entering `jax.shard_map`."""
  item = pop_slot()
  if not isinstance(item, ShardMapTape):
    raise TypeError(f"Expected ShardMapTape in b_scope, got {type(item)}.")
  return item


@contextlib.contextmanager
def b_subscope(sm_slot: ShardMapTape) -> Iterator[None]:
  """Enters a local `b` scope inside `jax.shard_map` over `sm_slot.entries`."""
  inner = _BState(sm_slot.entries)
  tok = _STATE.set(inner)
  exc_occurred = False
  try:
    yield
  except BaseException:
    exc_occurred = True
    raise
  finally:
    _STATE.reset(tok)
    if not exc_occurred and inner.cursor != len(inner.slots):
      raise AssertionError(f"zbv_ops b_subscope consumed {inner.cursor} of {len(inner.slots)} MoE GMM slots.")


@contextlib.contextmanager
def w_scope(tapes: Sequence[SlotItem]) -> Iterator[None]:
  """Activates deferred-`W` mode, consuming `tapes` and collecting `wgrad` contribs."""
  st = _WState(tapes)
  tok = _STATE.set(st)
  exc_occurred = False
  try:
    yield
  except BaseException:
    exc_occurred = True
    raise
  finally:
    _STATE.reset(tok)
    if not exc_occurred and st.cursor != len(st.tapes):
      raise AssertionError(
          f"zbv_ops w_scope consumed {st.cursor} of {len(st.tapes)} tapes; W op count mismatched record_scope."
      )


def next_shard_map_tape() -> ShardMapTape:
  """Pops the next `ShardMapTape` in `w_scope` for MoE W-mode short-circuiting."""
  item = pop_tape()
  if not isinstance(item, ShardMapTape):
    raise TypeError(f"Expected ShardMapTape in w_scope, got {type(item)}.")
  return item


@contextlib.contextmanager
def w_subscope(sm_tape: ShardMapTape) -> Iterator[list[jax.Array]]:
  """Enters a local `w` scope inside `jax.shard_map` and yields local scalar contribs."""
  local_contribs: list[jax.Array] = []
  inner = _WState(sm_tape.entries, contribs=local_contribs)
  tok = _STATE.set(inner)
  exc_occurred = False
  try:
    yield local_contribs
  except BaseException:
    exc_occurred = True
    raise
  finally:
    _STATE.reset(tok)
    if not exc_occurred and inner.cursor != len(inner.tapes):
      raise AssertionError(f"zbv_ops w_subscope consumed {inner.cursor} of {len(inner.tapes)} MoE GMM tapes.")


def add_w_contrib(contrib: jax.Array) -> None:
  """Registers a scalar weight-gradient contribution in the active `w_scope`."""
  st = _STATE.get()
  if not isinstance(st, _WState):
    raise RuntimeError("add_w_contrib() requires an active w_scope.")
  st.contribs.append(contrib.reshape(()))


def w_contrib() -> jax.Array:
  """Returns the scalar `float32` sum of all registered W contributions in `w_scope`."""
  st = _STATE.get()
  if not isinstance(st, _WState):
    raise RuntimeError("w_contrib() requires an active w_scope.")
  if not st.contribs:
    return jnp.zeros((), dtype=jnp.float32)
  return jnp.sum(jnp.stack([c.astype(jnp.float32).reshape(()) for c in st.contribs]))


# ==============================================================================
# Dense `dot_general` primitives
# ==============================================================================


def _canonicalize_dim_nums(
    dimension_numbers: Any,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], tuple[tuple[int, ...], tuple[int, ...]]]:
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
  return (
      (tuple(int(x) for x in lhs_c), tuple(int(x) for x in rhs_c)),
      (tuple(int(x) for x in lhs_b), tuple(int(x) for x in rhs_b)),
  )


def _raw_dot_general(cfg: DotConfig, lhs: jax.Array, rhs: jax.Array) -> jax.Array:
  return lax.dot_general(
      lhs,
      rhs,
      cfg.dimension_numbers,
      precision=cfg.precision,
      preferred_element_type=cfg.preferred_element_type,
      out_sharding=cfg.out_sharding,
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _b_dot_full(
    cfg: DotConfig, lhs: jax.Array, rhs_stopped: jax.Array, slot_lhs: jax.Array, slot_dy: jax.Array
) -> jax.Array:
  del slot_lhs, slot_dy
  return _raw_dot_general(cfg, lhs, rhs_stopped)


def _b_dot_full_fwd(cfg: DotConfig, lhs: jax.Array, rhs_stopped: jax.Array, slot_lhs: jax.Array, slot_dy: jax.Array):
  del slot_lhs, slot_dy
  return _raw_dot_general(cfg, lhs, rhs_stopped), (lhs, rhs_stopped)


def _b_dot_full_bwd(cfg: DotConfig, res, dy: jax.Array):
  lhs, rhs_stopped = res
  (dlhs,) = jax.linear_transpose(lambda l: _raw_dot_general(cfg, l, rhs_stopped), lhs)(dy)
  return dlhs, None, lhs, dy


_b_dot_full.defvjp(_b_dot_full_fwd, _b_dot_full_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _b_dot_dedup(cfg: DotConfig, lhs: jax.Array, rhs_stopped: jax.Array, slot_dy: jax.Array) -> jax.Array:
  del slot_dy
  return _raw_dot_general(cfg, lhs, rhs_stopped)


def _b_dot_dedup_fwd(cfg: DotConfig, lhs: jax.Array, rhs_stopped: jax.Array, slot_dy: jax.Array):
  del slot_dy
  return _raw_dot_general(cfg, lhs, rhs_stopped), (lhs, rhs_stopped)


def _b_dot_dedup_bwd(cfg: DotConfig, res, dy: jax.Array):
  lhs, rhs_stopped = res
  (dlhs,) = jax.linear_transpose(lambda l: _raw_dot_general(cfg, l, rhs_stopped), lhs)(dy)
  return dlhs, None, dy


_b_dot_dedup.defvjp(_b_dot_dedup_fwd, _b_dot_dedup_bwd)


def _zero_like_batch(anchor: jax.Array) -> jax.Array:
  """Returns a scalar `float32` zero carrying `anchor`'s `vmap` batch axes (even if `anchor` has NaN/Inf)."""
  elem = lax.stop_gradient(anchor[(0,) * anchor.ndim])
  z = jnp.zeros((), dtype=jnp.float32)
  return jnp.where(elem == elem, z, z)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _w_dot_contrib(
    cfg: DotConfig,
    rhs: jax.Array,
    lhs_tape: jax.Array,
    dy_tape: jax.Array,
) -> jax.Array:
  del cfg, rhs, dy_tape
  return _zero_like_batch(lhs_tape)


def _w_dot_contrib_fwd(
    cfg: DotConfig,
    rhs: jax.Array,
    lhs_tape: jax.Array,
    dy_tape: jax.Array,
):
  del cfg
  return _zero_like_batch(lhs_tape), (rhs, lhs_tape, dy_tape)


def _w_dot_contrib_bwd(cfg: DotConfig, res, g: jax.Array):
  rhs, lhs_tape, dy_tape = res
  # `linear_transpose` emits only the single wgrad `dot_general` (zero primal FLOPs, never
  # reading `rhs` values so XLA DCEs upstream weight gathers) while keeping `vmap` axes.
  (drhs,) = jax.linear_transpose(lambda r: _raw_dot_general(cfg, lhs_tape, r), rhs)(dy_tape)
  drhs = drhs * g.reshape(()).astype(drhs.dtype)
  return drhs, None, None


_w_dot_contrib.defvjp(_w_dot_contrib_fwd, _w_dot_contrib_bwd)


def _axes_set(entry: Any) -> set[str]:
  if entry is None:
    return set()
  if isinstance(entry, (tuple, list)):
    return {str(a) for a in entry if a is not None}
  return {str(entry)}


def _infer_auto_dot_specs(
    lhs: jax.Array,
    rhs: jax.Array,
    out: jax.Array,
    dimension_numbers: Any,
    mesh: Mesh,
    kernel_axes: tuple[Any, ...],
    slice_bounds: Any,
) -> tuple[PartitionSpec | None, PartitionSpec | None]:
  """Infers intra-stage `(lhs, dy)` PartitionSpecs from `DenseGeneral` logical kernel axes under `ShardMode.AUTO`."""
  # pylint: disable=import-outside-toplevel
  from maxtext.utils import pipeline_utils
  from maxtext.utils import sharding

  if len(kernel_axes) != rhs.ndim:
    return None, None
  k_phys = sharding.logical_to_mesh_axes(PartitionSpec(*kernel_axes), mesh)
  k_post_ag = pipeline_utils.remove_gathered_mesh_axes(
      k_phys,
      False,
      axes_to_remove=["stage", "fsdp", "fsdp_transpose", "context", "data"],
  )
  if slice_bounds is not None and len(k_post_ag) > 0:
    k_post_ag = PartitionSpec(*k_post_ag[:-1], None)
  k_post_ag = sharding.adjust_pspec_for_indivisible_shapes(k_post_ag, rhs.shape, mesh)

  bs_spec = sharding.logical_to_mesh_axes(
      PartitionSpec("stage", "activation_batch", "activation_norm_length"), mesh
  )
  b_ax = bs_spec[1] if len(bs_spec) > 1 else None
  s_ax = bs_spec[2] if len(bs_spec) > 2 else None

  (lhs_c, rhs_c), (lhs_b, rhs_b) = _canonicalize_dim_nums(dimension_numbers)
  if lhs_b or rhs_b:
    return None, None
  lhs_nc = [d for d in range(lhs.ndim) if d not in lhs_c]
  rhs_nc = [d for d in range(rhs.ndim) if d not in rhs_c]

  lhs_axes: list[Any] = [None] * lhs.ndim
  out_axes: list[Any] = [None] * out.ndim
  if len(lhs_nc) >= 1:
    lhs_axes[lhs_nc[0]] = b_ax
    out_axes[0] = b_ax
  if len(lhs_nc) >= 2:
    lhs_axes[lhs_nc[1]] = s_ax
    out_axes[1] = s_ax

  lhs_used = set().union(*(_axes_set(a) for a in lhs_axes))
  out_used = set().union(*(_axes_set(a) for a in out_axes))

  for lc, rc in zip(lhs_c, rhs_c):
    if rc < len(k_post_ag) and k_post_ag[rc] is not None:
      cand = k_post_ag[rc]
      if not (_axes_set(cand) & lhs_used):
        lhs_axes[lc] = cand
        lhs_used |= _axes_set(cand)

  for pos, rnc in enumerate(rhs_nc, start=len(lhs_nc)):
    if rnc < len(k_post_ag) and k_post_ag[rnc] is not None and pos < len(out_axes):
      cand = k_post_ag[rnc]
      if not (_axes_set(cand) & out_used):
        out_axes[pos] = cand
        out_used |= _axes_set(cand)

  lhs_spec = sharding.adjust_pspec_for_indivisible_shapes(PartitionSpec(*lhs_axes), lhs.shape, mesh)
  out_spec = sharding.adjust_pspec_for_indivisible_shapes(PartitionSpec(*out_axes), out.shape, mesh)
  return lhs_spec, out_spec


def dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: Any,
    precision: Any = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
    *,
    out_sharding: NamedSharding | PartitionSpec | None = None,
) -> jax.Array:
  """Context-aware `lax.dot_general` supporting zero-bubble B/W splitting."""
  st = _STATE.get()
  if st is None:
    return lax.dot_general(
        lhs,
        rhs,
        dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        out_sharding=out_sharding,
    )

  cfg = DotConfig(
      dimension_numbers=_canonicalize_dim_nums(dimension_numbers),
      precision=precision,
      preferred_element_type=None if preferred_element_type is None else jnp.dtype(preferred_element_type),
      out_sharding=out_sharding,
  )

  if isinstance(st, _RecordState):
    out = _raw_dot_general(cfg, lhs, rhs)
    lhs_ref = st.register_lhs(lhs)
    lhs_spec = getattr(getattr(jax.typeof(lhs), "sharding", None), "spec", None)
    if isinstance(out_sharding, NamedSharding):
      out_spec = out_sharding.spec
    elif isinstance(out_sharding, PartitionSpec):
      out_spec = out_sharding
    else:
      out_spec = getattr(getattr(jax.typeof(out), "sharding", None), "spec", None)
    dense_ctx = _DENSE_RECORD_CTX.get()
    if dense_ctx is not None:
      has_intra = lambda sp: sp is not None and any(d is not None for d in sp)
      if not has_intra(lhs_spec) and not has_intra(out_spec):
        ctx_mesh, kernel_axes, slice_bounds = dense_ctx
        eff_mesh = ctx_mesh if ctx_mesh is not None else st.mesh
        if eff_mesh is not None:
          inf_lhs, inf_out = _infer_auto_dot_specs(
              lhs, rhs, out, cfg.dimension_numbers, eff_mesh, kernel_axes, slice_bounds
          )
          if inf_lhs is not None or inf_out is not None:
            lhs_spec, out_spec = inf_lhs, inf_out
            if lhs_ref is not None:
              ref_rec = st.records[lhs_ref]
              ref_lhs_spec = ref_rec.spec[0] if ref_rec.spec is not None else None
              if ref_lhs_spec != lhs_spec:
                lhs_ref = None
    if lhs_ref is None:
      slot_avals = (jax.ShapeDtypeStruct(lhs.shape, lhs.dtype), jax.ShapeDtypeStruct(out.shape, out.dtype))
      specs = (lhs_spec, out_spec)
    else:
      slot_avals = (None, jax.ShapeDtypeStruct(out.shape, out.dtype))
      specs = (None, out_spec)
    st.records.append(TapeRecord(kind="dot_general", slot_avals=slot_avals, spec=specs, lhs_ref=lhs_ref))
    return out

  if isinstance(st, _BState):
    item = st.pop()
    if not isinstance(item, TapeEntry) or item.kind != "dot_general":
      raise TypeError(f"Expected dot_general TapeEntry in b_scope, got {item!r}.")
    rhs_stopped = lax.stop_gradient(rhs)
    if item.lhs_ref is None:
      assert item.lhs is not None
      return _b_dot_full(cfg, lhs, rhs_stopped, item.lhs, item.dy)
    return _b_dot_dedup(cfg, lhs, rhs_stopped, item.dy)

  if isinstance(st, _WState):
    idx, item = st.pop_with_index()
    if not isinstance(item, TapeEntry) or item.kind != "dot_general":
      raise TypeError(f"Expected dot_general TapeEntry in w_scope, got {item!r}.")
    lhs_tape = st.resolve_lhs(idx, item)
    contrib = _w_dot_contrib(cfg, rhs, lhs_tape, item.dy)
    st.contribs.append(contrib)
    out_aval = jax.eval_shape(lambda l, r: _raw_dot_general(cfg, l, r), lhs, rhs)
    return lax.stop_gradient(jnp.zeros(out_aval.shape, dtype=out_aval.dtype))

  if isinstance(st, _WCaptureState):
    rhs_idx = len(st.captured_rhs)
    st.captured_rhs.append(rhs)
    st.ops.append({"kind": "dot_general", "cfg": cfg, "rhs_indices": (rhs_idx,)})
    out_aval = jax.eval_shape(lambda l, r: _raw_dot_general(cfg, l, r), lhs, rhs)
    return lax.stop_gradient(jnp.zeros(out_aval.shape, dtype=out_aval.dtype))

  raise RuntimeError(f"Unexpected zbv_ops state: {st!r}")


# ==============================================================================
# Grouped matmul (`gmm`) primitives (Megablox, JAX ragged_dot, Tokamax v1)
# ==============================================================================


def can_defer_gmm(
    lhs: Any,
    rhs: Any,
    *,
    quant: Any = None,
    use_qwix_quantization: bool = False,
    lhs_quantize_dtype: Any = None,
    rhs_quantize_dtype: Any = None,
    return_lhs: bool = False,
    return_rhs: bool = False,
    partial_sum: Any = None,
    tc_unsort_cfg: Any = None,
    flat_fsdp_shard: Any = None,
    out_is_3d: bool = False,
    group_offset: Any = None,
    use_te_grouped_gemm: bool = False,
) -> bool:
  """Returns True if a grouped matmul call is supported by deferred B/W splitting."""
  if (
      quant is not None
      or use_qwix_quantization
      or lhs_quantize_dtype is not None
      or rhs_quantize_dtype is not None
      or return_lhs
      or return_rhs
      or partial_sum is not None
      or tc_unsort_cfg is not None
      or flat_fsdp_shard is not None
      or out_is_3d
      or use_te_grouped_gemm
  ):
    return False
  if hasattr(lhs, "qvalue") or hasattr(rhs, "qvalue"):
    return False
  if getattr(lhs, "ndim", 0) != 2 or getattr(rhs, "ndim", 0) != 3:
    return False
  if not (group_offset is None or (isinstance(group_offset, int) and group_offset == 0)):
    return False
  return True


def _raw_gmm_fwd(
    cfg: GmmConfig,
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    existing_out: jax.Array | None = None,
) -> jax.Array:
  group_offset = 0 if cfg.has_group_offset_zero else None
  if cfg.backend_kind == "megablox":
    # pylint: disable-next=import-outside-toplevel
    from maxtext.kernels.megablox import ops as mblx

    return mblx.gmm(
        lhs=lhs,
        rhs=rhs,
        group_sizes=group_sizes,
        preferred_element_type=cfg.preferred_element_type,
        tiling=cfg.tiling,
        group_offset=group_offset,
        existing_out=existing_out,
        interpret=cfg.interpret,
        use_tokamax_backend=cfg.use_tokamax_backend,
        weight_gather_axes=list(cfg.weight_gather_axes) if cfg.weight_gather_axes else None,
        lhs_vma_axes=cfg.lhs_vma_axes,
        rhs_vma_axes=cfg.rhs_vma_axes,
        use_gmm_v2=cfg.use_gmm_v2,
        use_gmm_v2_heuristic_tiling=cfg.use_gmm_v2_heuristic_tiling,
        use_dlhs_transpose_rhs=cfg.use_dlhs_transpose_rhs,
        fuse_dlhs_scale=cfg.fuse_dlhs_scale,
    )
  if cfg.backend_kind == "jax_ragged_dot":
    return lax.ragged_dot(
        lhs=lhs,
        rhs=rhs,
        group_sizes=group_sizes,
        preferred_element_type=cfg.preferred_element_type,
    )
  if cfg.backend_kind == "tokamax_ragged_dot":
    # pylint: disable-next=import-outside-toplevel
    import tokamax

    t_gs = tokamax.RaggedDotGroupSizes(group_sizes, lhs.shape[0]) if cfg.tokamax_use_group_sizes_wrapper else group_sizes
    return tokamax.ragged_dot(
        lhs=lhs,
        rhs=rhs,
        group_sizes=t_gs,
        precision=lax.Precision.DEFAULT,
        preferred_element_type=cfg.preferred_element_type,
        implementation="mosaic",
        group_offset=None,
    )
  raise ValueError(f"Unsupported GmmConfig.backend_kind: {cfg.backend_kind!r}")


def _raw_gmm_dlhs(
    cfg: GmmConfig, lhs: jax.Array, rhs_stopped: jax.Array, group_sizes: jax.Array, dy: jax.Array
) -> jax.Array:
  group_offset = 0 if cfg.has_group_offset_zero else None
  if cfg.backend_kind == "megablox":
    # pylint: disable-next=import-outside-toplevel
    from maxtext.kernels.megablox import ops as mblx

    return mblx.gmm_dlhs(
        dy,
        rhs_stopped,
        group_sizes,
        lhs_dtype=lhs.dtype,
        tiling=cfg.tiling,
        group_offset=group_offset,
        interpret=cfg.interpret,
        use_tokamax_backend=cfg.use_tokamax_backend,
        lhs_vma_axes=cfg.lhs_vma_axes,
        use_gmm_v2=cfg.use_gmm_v2,
        use_gmm_v2_heuristic_tiling=cfg.use_gmm_v2_heuristic_tiling,
        fuse_dlhs_scale=cfg.fuse_dlhs_scale,
        use_dlhs_transpose_rhs=cfg.use_dlhs_transpose_rhs,
    )
  if cfg.backend_kind == "jax_ragged_dot":
    # pylint: disable-next=import-outside-toplevel
    from maxtext.kernels.megablox import ops as mblx

    return lax.ragged_dot_general(
        lhs=dy,
        rhs=rhs_stopped,
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=mblx.DLHS_RAGGED_DOT_DIM_NUMS,
        preferred_element_type=lhs.dtype,
    )
  if cfg.backend_kind == "tokamax_ragged_dot":
    # pylint: disable-next=import-outside-toplevel
    from maxtext.kernels.megablox import ops as mblx

    # pylint: disable-next=import-outside-toplevel
    import tokamax

    t_gs = tokamax.RaggedDotGroupSizes(group_sizes, lhs.shape[0]) if cfg.tokamax_use_group_sizes_wrapper else group_sizes
    return tokamax.ragged_dot_general(
        lhs=dy,
        rhs=rhs_stopped,
        group_sizes=t_gs,
        ragged_dot_dimension_numbers=mblx.DLHS_RAGGED_DOT_DIM_NUMS,
        precision=lax.Precision.DEFAULT,
        preferred_element_type=lhs.dtype,
        group_offset=None,
        implementation="mosaic",
    )
  raise ValueError(f"Unsupported GmmConfig.backend_kind: {cfg.backend_kind!r}")


def _raw_gmm_drhs(
    cfg: GmmConfig,
    rhs_shape: tuple[int, ...],
    rhs_dtype: jnp.dtype,
    lhs_tape: jax.Array,
    dy_tape: jax.Array,
    gs_int32: jax.Array,
) -> jax.Array:
  group_offset = 0 if cfg.has_group_offset_zero else None
  if cfg.backend_kind == "megablox":
    # pylint: disable-next=import-outside-toplevel
    from maxtext.kernels.megablox import ops as mblx

    return mblx.gmm_drhs(
        lhs_tape,
        dy_tape,
        gs_int32,
        rhs_shape[0],
        rhs_dtype=rhs_dtype,
        tiling=cfg.tiling,
        group_offset=group_offset,
        interpret=cfg.interpret,
        use_tokamax_backend=cfg.use_tokamax_backend,
        weight_gather_axes=list(cfg.weight_gather_axes) if cfg.weight_gather_axes else None,
        rhs_vma_axes=cfg.rhs_vma_axes,
        use_gmm_v2=cfg.use_gmm_v2,
        use_gmm_v2_heuristic_tiling=cfg.use_gmm_v2_heuristic_tiling,
    )
  if cfg.backend_kind == "jax_ragged_dot":
    # pylint: disable-next=import-outside-toplevel
    from maxtext.kernels.megablox import ops as mblx

    return lax.ragged_dot_general(
        lhs=lhs_tape,
        rhs=dy_tape,
        group_sizes=gs_int32,
        ragged_dot_dimension_numbers=mblx.DRHS_RAGGED_DOT_DIM_NUMS,
        preferred_element_type=rhs_dtype,
    )
  if cfg.backend_kind == "tokamax_ragged_dot":
    # pylint: disable-next=import-outside-toplevel
    from maxtext.kernels.megablox import ops as mblx

    # pylint: disable-next=import-outside-toplevel
    import tokamax

    t_gs = tokamax.RaggedDotGroupSizes(gs_int32, lhs_tape.shape[0]) if cfg.tokamax_use_group_sizes_wrapper else gs_int32
    return tokamax.ragged_dot_general(
        lhs=lhs_tape,
        rhs=dy_tape,
        group_sizes=t_gs,
        ragged_dot_dimension_numbers=mblx.DRHS_RAGGED_DOT_DIM_NUMS,
        precision=lax.Precision.DEFAULT,
        preferred_element_type=rhs_dtype,
        group_offset=None,
        implementation="mosaic",
    )
  raise ValueError(f"Unsupported GmmConfig.backend_kind: {cfg.backend_kind!r}")


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2))
def _b_gmm(
    cfg: GmmConfig,
    has_lhs_slot: bool,
    has_gs_slot: bool,
    lhs: jax.Array,
    rhs_stopped: jax.Array,
    group_sizes: jax.Array,
    slot_tuple: tuple[jax.Array, ...],
) -> jax.Array:
  del has_lhs_slot, has_gs_slot, slot_tuple
  return _raw_gmm_fwd(cfg, lhs, rhs_stopped, group_sizes)


def _b_gmm_fwd(
    cfg: GmmConfig,
    has_lhs_slot: bool,
    has_gs_slot: bool,
    lhs: jax.Array,
    rhs_stopped: jax.Array,
    group_sizes: jax.Array,
    slot_tuple: tuple[jax.Array, ...],
):
  del has_lhs_slot, has_gs_slot, slot_tuple
  return _raw_gmm_fwd(cfg, lhs, rhs_stopped, group_sizes), (lhs, rhs_stopped, group_sizes)


def _b_gmm_bwd(cfg: GmmConfig, has_lhs_slot: bool, has_gs_slot: bool, res, dy: jax.Array):
  lhs, rhs_stopped, group_sizes = res
  dlhs = _raw_gmm_dlhs(cfg, lhs, rhs_stopped, group_sizes, dy)
  # Value cast (not bitcast) so hardware flush-to-zero never flushes small integer group counts.
  d_slots: list[jax.Array] = []
  if has_lhs_slot:
    d_slots.append(lhs)
  d_slots.append(dy)
  if has_gs_slot:
    d_slots.append(group_sizes.astype(jnp.float32))
  return dlhs, None, None, tuple(d_slots)


_b_gmm.defvjp(_b_gmm_fwd, _b_gmm_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2))
def _w_gmm_contrib(
    cfg: GmmConfig,
    rhs_shape: tuple[int, ...],
    rhs_dtype: jnp.dtype,
    rhs: jax.Array,
    lhs_tape: jax.Array,
    dy_tape: jax.Array,
    gs_f32: jax.Array,
) -> jax.Array:
  del cfg, rhs_shape, rhs_dtype, rhs, dy_tape, gs_f32
  return _zero_like_batch(lhs_tape)


def _w_gmm_contrib_fwd(
    cfg: GmmConfig,
    rhs_shape: tuple[int, ...],
    rhs_dtype: jnp.dtype,
    rhs: jax.Array,
    lhs_tape: jax.Array,
    dy_tape: jax.Array,
    gs_f32: jax.Array,
):
  del cfg, rhs_shape, rhs_dtype, rhs
  return _zero_like_batch(lhs_tape), (lhs_tape, dy_tape, gs_f32)


def _w_gmm_contrib_bwd(cfg: GmmConfig, rhs_shape: tuple[int, ...], rhs_dtype: jnp.dtype, res, g: jax.Array):
  lhs_tape, dy_tape, gs_f32 = res
  gs_int32 = gs_f32.astype(jnp.int32)
  drhs = _raw_gmm_drhs(cfg, rhs_shape, rhs_dtype, lhs_tape, dy_tape, gs_int32)
  drhs = drhs * g.reshape(()).astype(drhs.dtype)
  return drhs, None, None, None


_w_gmm_contrib.defvjp(_w_gmm_contrib_fwd, _w_gmm_contrib_bwd)


def gmm_w_contrib(
    rhs: jax.Array,
    lhs_tape: jax.Array,
    dy_tape: jax.Array,
    group_sizes_f32: jax.Array,
    *,
    backend_kind: GmmBackend = "megablox",
    preferred_element_type: jax.typing.DTypeLike = jnp.float32,
    tiling: Sequence[int] = (128,) * 9,
    group_offset: int | None = None,
    interpret: bool | None = None,
    use_tokamax_backend: bool = False,
    weight_gather_axes: Sequence[tuple[str, int]] | None = None,
    rhs_vma_axes: Sequence[str] = (),
    use_gmm_v2: bool = False,
    use_gmm_v2_heuristic_tiling: bool = False,
    tokamax_use_group_sizes_wrapper: bool = True,
) -> jax.Array:
  """Computes a scalar W-mode custom_vjp contribution for one GMM directly from tape arrays."""
  if not (group_offset is None or (isinstance(group_offset, int) and group_offset == 0)):
    raise NotImplementedError(f"gmm_w_contrib supports group_offset in (None, 0), got {group_offset!r}.")
  w_cast = rhs.astype(preferred_element_type)
  cfg = GmmConfig(
      backend_kind=backend_kind,
      preferred_element_type=jnp.dtype(preferred_element_type),
      rhs_dtype=jnp.dtype(w_cast.dtype),
      tiling=tuple(int(t) for t in tiling),
      has_group_offset_zero=(group_offset is not None),
      interpret=interpret,
      use_tokamax_backend=bool(use_tokamax_backend),
      weight_gather_axes=tuple((str(a), int(i)) for a, i in (weight_gather_axes or ())),
      lhs_vma_axes=(),
      rhs_vma_axes=tuple(rhs_vma_axes),
      use_gmm_v2=bool(use_gmm_v2),
      use_gmm_v2_heuristic_tiling=bool(use_gmm_v2_heuristic_tiling),
      use_dlhs_transpose_rhs=False,
      fuse_dlhs_scale=False,
      tokamax_use_group_sizes_wrapper=bool(tokamax_use_group_sizes_wrapper),
  )
  return _w_gmm_contrib(cfg, tuple(w_cast.shape), jnp.dtype(w_cast.dtype), w_cast, lhs_tape, dy_tape, group_sizes_f32)


def gmm(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    backend_kind: GmmBackend = "megablox",
    preferred_element_type: jax.typing.DTypeLike = jnp.float32,
    tiling: Sequence[int] = (128,) * 9,
    group_offset: jax.Array | int | None = None,
    existing_out: jax.Array | None = None,
    interpret: bool | None = None,
    use_tokamax_backend: bool = False,
    weight_gather_axes: Sequence[tuple[str, int]] | None = None,
    lhs_vma_axes: Sequence[str] = (),
    rhs_vma_axes: Sequence[str] = (),
    use_gmm_v2: bool = False,
    use_gmm_v2_heuristic_tiling: bool = False,
    use_dlhs_transpose_rhs: bool = False,
    fuse_dlhs_scale: bool = False,
    tokamax_use_group_sizes_wrapper: bool = True,
    lhs_key: Any = None,
) -> jax.Array:
  """Context-aware unquantized grouped matmul supporting zero-bubble B/W splitting."""
  if not (group_offset is None or (isinstance(group_offset, int) and group_offset == 0)):
    raise NotImplementedError(f"zbv_ops.gmm supports group_offset in (None, 0), got {group_offset!r}.")

  cfg = GmmConfig(
      backend_kind=backend_kind,
      preferred_element_type=jnp.dtype(preferred_element_type),
      rhs_dtype=jnp.dtype(rhs.dtype),
      tiling=tuple(int(t) for t in tiling),
      has_group_offset_zero=(group_offset is not None),
      interpret=interpret,
      use_tokamax_backend=bool(use_tokamax_backend),
      weight_gather_axes=tuple((str(a), int(i)) for a, i in (weight_gather_axes or ())),
      lhs_vma_axes=tuple(lhs_vma_axes),
      rhs_vma_axes=tuple(rhs_vma_axes),
      use_gmm_v2=bool(use_gmm_v2),
      use_gmm_v2_heuristic_tiling=bool(use_gmm_v2_heuristic_tiling),
      use_dlhs_transpose_rhs=bool(use_dlhs_transpose_rhs),
      fuse_dlhs_scale=bool(fuse_dlhs_scale),
      tokamax_use_group_sizes_wrapper=bool(tokamax_use_group_sizes_wrapper),
  )

  st = _STATE.get()
  if st is None:
    return _raw_gmm_fwd(cfg, lhs, rhs, group_sizes, existing_out=existing_out)

  if isinstance(st, _RecordState):
    out = _raw_gmm_fwd(cfg, lhs, rhs, group_sizes, existing_out=existing_out)
    lhs_ref = st.register_lhs(lhs, lhs_key=lhs_key)
    gs_ref = st.register_gs(group_sizes)
    lhs_aval = None if lhs_ref is not None else jax.ShapeDtypeStruct(lhs.shape, lhs.dtype)
    dy_aval = jax.ShapeDtypeStruct(out.shape, out.dtype)
    gs_aval = None if gs_ref is not None else jax.ShapeDtypeStruct(group_sizes.shape, jnp.float32)
    lhs_spec = None if lhs_aval is None else getattr(getattr(jax.typeof(lhs), "sharding", None), "spec", None)
    dy_spec = getattr(getattr(jax.typeof(out), "sharding", None), "spec", None)
    gs_spec = None if gs_aval is None else getattr(getattr(jax.typeof(group_sizes), "sharding", None), "spec", None)
    st.records.append(
        TapeRecord(
            kind="gmm",
            slot_avals=(lhs_aval, dy_aval, gs_aval),
            spec=(lhs_spec, dy_spec, gs_spec),
            lhs_ref=lhs_ref,
            gs_ref=gs_ref,
            gmm_cfg=cfg,
        )
    )
    return out

  if isinstance(st, _BState):
    item = st.pop()
    if not isinstance(item, TapeEntry) or item.kind != "gmm":
      raise TypeError(f"Expected gmm TapeEntry in b_scope, got {item!r}.")
    rhs_stopped = lax.stop_gradient(rhs)
    has_lhs = item.lhs_ref is None
    has_gs = item.gs_ref is None
    slot_list: list[jax.Array] = []
    if has_lhs:
      assert item.lhs is not None
      slot_list.append(item.lhs)
    slot_list.append(item.dy)
    if has_gs:
      assert item.group_sizes_f32 is not None
      slot_list.append(item.group_sizes_f32)
    return _b_gmm(cfg, has_lhs, has_gs, lhs, rhs_stopped, group_sizes, tuple(slot_list))

  if isinstance(st, _WState):
    idx, item = st.pop_with_index()
    if not isinstance(item, TapeEntry) or item.kind != "gmm":
      raise TypeError(f"Expected gmm TapeEntry in w_scope, got {item!r}.")
    lhs_tape = st.resolve_lhs(idx, item)
    gs_f32 = st.resolve_gs(idx, item)
    use_cfg = item.gmm_cfg if item.gmm_cfg is not None else cfg
    w_cast = rhs.astype(use_cfg.rhs_dtype)
    contrib = _w_gmm_contrib(use_cfg, tuple(w_cast.shape), jnp.dtype(w_cast.dtype), w_cast, lhs_tape, item.dy, gs_f32)
    st.contribs.append(contrib)
    return lax.stop_gradient(jnp.zeros((lhs.shape[0], rhs.shape[2]), dtype=cfg.preferred_element_type))

  raise RuntimeError(f"Unexpected zbv_ops state: {st!r}")


def moe_w_short_circuit(
    mesh: Mesh,
    weights: Sequence[jax.Array],
    weight_pspecs: Sequence[PartitionSpec | None],
    *,
    check_vma: bool = False,
) -> None:
  """Executes W-only local `tgmm` / `ragged_dot` contributions inside `jax.shard_map`.

  Short-circuits token routing, sorting, and `ragged_all_to_all` collectives completely
  during `w_scope`. Per-shard scalar contributions exit `shard_map` with
  `out_specs=PartitionSpec(vma_axes)` (never `psum`'d inside `check_vma=False`, whose
  transpose would scale gradients by shard count) and are summed outside.
  """
  sm_tape = next_shard_map_tape()
  weights_tuple = tuple(weights)
  pspecs_tuple = tuple(weight_pspecs)
  if len(weights_tuple) != len(pspecs_tuple):
    raise ValueError(f"weights ({len(weights_tuple)}) and weight_pspecs ({len(pspecs_tuple)}) must match in length.")

  out_spec = (
      PartitionSpec(sm_tape.vma_axes if len(sm_tape.vma_axes) > 1 else sm_tape.vma_axes[0])
      if sm_tape.vma_axes
      else PartitionSpec(None)
  )

  @functools.partial(
      jax.shard_map,
      mesh=mesh,
      in_specs=(pspecs_tuple, sm_tape.in_specs),
      out_specs=out_spec,
      check_vma=check_vma,
  )
  def _local_moe_w(w_local: tuple[jax.Array, ...], tape_local: ShardMapTape) -> jax.Array:
    if len(tape_local.entries) == 2 and len(w_local) == 3:
      # Handle prefuse_moe_weights=True where (w0, w1) were concatenated on axis=-1.
      effective_weights = (jnp.concatenate([w_local[0], w_local[1]], axis=-1), w_local[2])
    else:
      effective_weights = w_local
    if len(effective_weights) != len(tape_local.entries):
      raise ValueError(f"MoE W short-circuit expected {len(tape_local.entries)} weights, got {len(effective_weights)}.")
    with w_subscope(tape_local) as local_contribs:
      for idx, (w_i, entry) in enumerate(zip(effective_weights, tape_local.entries, strict=True)):
        inner_st = _STATE.get()
        assert isinstance(inner_st, _WState)
        inner_st.pop_with_index()
        assert entry.gmm_cfg is not None
        lhs_tape = inner_st.resolve_lhs(idx, entry)
        gs_f32 = inner_st.resolve_gs(idx, entry)
        w_cast = w_i.astype(entry.gmm_cfg.rhs_dtype)
        c = _w_gmm_contrib(
            entry.gmm_cfg,
            tuple(w_cast.shape),
            jnp.dtype(w_cast.dtype),
            w_cast,
            lhs_tape,
            entry.dy,
            gs_f32,
        )
        local_contribs.append(c)
    total_local = jnp.sum(jnp.stack(local_contribs)) if local_contribs else jnp.zeros((), dtype=jnp.float32)
    return total_local.reshape((1,))

  per_shard_contribs = _local_moe_w(weights_tuple, sm_tape)
  add_w_contrib(jnp.sum(per_shard_contribs))
