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

"""Ring-of-experts ragged sort / unsort on TensorCore.

Drop-in alternative to `ring_ragged_sort` / `ring_ragged_unsort` (truncated-buffer
case) that replaces the SparseCore ragged_gather / ragged_gather_reduce kernels
with the TensorCore DMA kernels in `ragged_gather_tc.py`.

Layout: token rows are reshaped (N, D) -> (N, D // 128, 128) around the kernels
so each token is one contiguous row DMA.

Routing (shared by sort and unsort of one MoE chunk):
  token_ids_sorted[j]: source token of the j-th slot in global expert order.
  slot_order[j]:       flat (token * topk + k) slot of the j-th sorted slot.
  start, count:        this shard's window [start, start + count) of sorted slots,
                       count clamped to the buffer size.
  reduce_meta:         routing of the TC gather-reduce, derived once.

Forward sort:    buf[i] = x[token_ids_sorted[start + i]], i < count (else 0).
Forward unsort:  y[t] = sum_{i < count, token_ids_sorted[start+i] == t} w_i * buf[i].
Each op's transpose is the other op, implemented with the other TC kernel.

keep_3d (moe_tc_ragged_3d_gmm): the sorted buffer stays in the kernels' 3D layout
(cap, D // 128, 128) on both sides (sort output / unsort input and their
cotangents), for GMM kernels that consume / produce that layout directly. As in
the 2D path, mask_padding zeros the buffer rows past `count` (the sort output and
the unsort-input cotangent). Without it they are left uninitialized: the 3D
gmm_v2 / tgmm_v2 consumers only use rows < sum(group_sizes) == count, but
whole-tensor statistics (e.g. absmax quantization of the gmm lhs or of the
backward gradient) would see the uninitialized rows.
"""

import dataclasses
import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp

from maxtext.kernels.ragged import ragged_gather_tc as tc


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TcRouting:
  token_ids_sorted: jax.Array
  slot_order: jax.Array
  start: jax.Array
  count: jax.Array
  reduce_meta: tc.RaggedGatherReduceMetadata
  num_out_tokens: int = jax.tree.static()
  # slot_order / token_ids_sorted hold only this shard's [cap] window (start == 0), see `window_routing`.
  windowed: bool = jax.tree.static()


def _to3d(x):
  n, d = x.shape
  if d % 128:
    raise ValueError(f"TC ragged sort needs hidden % 128 == 0, got {d}.")
  return x.reshape(n, d // 128, 128)


def _to2d(x):
  return x.reshape(x.shape[0], x.shape[1] * x.shape[2])


# --- Pallas relayout (N, D) <-> (N, D // 128, 128), after lineage ragged_flatten ---
#
# XLA lowers these reshapes to full-size layout copies. The kernels reshape in
# VMEM and only visit blocks overlapping the first `num_rows` rows; rows past
# that are left uninitialized unless `zero_fill`.


def _manual_axis_type(x):
  return getattr(jax.typeof(x), "manual_axis_type", None)


def _flatten_kernel(n_ref, x_ref, o_ref, *, block, zero_fill):
  """Relayouts one (block, D0, D1) block to (block, D0 * D1); with zero_fill, rows >= n are zeroed."""
  if not zero_fill:
    o_ref[...] = x_ref[...].reshape(o_ref.shape)
    return
  start = pl.program_id(0) * block
  n = n_ref[0]

  @pl.when(start + block <= n)
  def _():
    o_ref[...] = x_ref[...].reshape(o_ref.shape)

  @pl.when(start >= n)
  def _():
    o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)

  @pl.when(jnp.logical_and(start < n, start + block > n))
  def _():
    y = x_ref[...].reshape(o_ref.shape)
    rows = start + jax.lax.broadcasted_iota(jnp.int32, o_ref.shape, 0)
    o_ref[...] = jnp.where(rows < n, y, jnp.zeros((), y.dtype))


def _tc_flatten(x, num_rows, block, zero_fill=False):
  """(R, D0, D1) -> (R, D0 * D1) over the first num_rows rows."""
  rows, d0, d1 = x.shape
  d = d0 * d1
  block = min(block, rows)
  n = jnp.reshape(jnp.asarray(num_rows, jnp.int32), (1,))
  if zero_fill:
    # Every block is written (zeros past num_rows); inputs past num_rows are
    # clamped to the last valid block so they are not re-fetched.
    grid = (pl.cdiv(rows, block),)

    def in_map(i, n_ref):
      return (jnp.minimum(i, jnp.maximum(pl.cdiv(n_ref[0], block) - 1, 0)), 0, 0)

  else:
    grid = (pl.cdiv(n[0], block),)

    def in_map(i, n_ref):
      del n_ref
      return (i, 0, 0)

  return pl.pallas_call(
      functools.partial(_flatten_kernel, block=block, zero_fill=zero_fill),
      out_shape=jax.ShapeDtypeStruct((rows, d), x.dtype, manual_axis_type=_manual_axis_type(x)),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=grid,
          in_specs=[pl.BlockSpec((block, d0, d1), in_map)],
          out_specs=pl.BlockSpec((block, d), lambda i, n_ref: (i, 0)),
      ),
      name="ragged_flatten_tc",
  )(n, x)


def _unflatten_kernel(n_ref, x_ref, o_ref):
  del n_ref
  o_ref[...] = x_ref[...].reshape(o_ref.shape)


def _tc_unflatten(x, num_rows, block):
  """(R, D) -> (R, D // 128, 128) over the first num_rows rows."""
  rows, d = x.shape
  if d % 128:
    raise ValueError(f"TC ragged sort needs hidden % 128 == 0, got {d}.")
  d0, d1 = d // 128, 128
  block = min(block, rows)
  n = jnp.reshape(jnp.asarray(num_rows, jnp.int32), (1,))
  return pl.pallas_call(
      _unflatten_kernel,
      out_shape=jax.ShapeDtypeStruct((rows, d0, d1), x.dtype, manual_axis_type=_manual_axis_type(x)),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(pl.cdiv(n[0], block),),
          in_specs=[pl.BlockSpec((block, d), lambda i, n_ref: (i, 0))],
          out_specs=pl.BlockSpec((block, d0, d1), lambda i, n_ref: (i, 0, 0)),
      ),
      name="ragged_unflatten_tc",
  )(n, x)


def _keep_3d(blocks):
  return len(blocks) > 2 and bool(blocks[2])


def _tokens_3d(blocks):
  """Token-side tensors (sort input / unsort output) are already in the (N, D // 128, 128) layout."""
  return len(blocks) > 3 and bool(blocks[3])


def _gather(x2d, routing, cap, blocks, mask_padding):
  """TC ragged gather of the shard's sorted slots into a [cap, D] buffer ([cap, D // 128, 128] with keep_3d)."""
  block_size, flat_block = blocks[:2]
  if x2d.ndim == 3:
    x3d = x2d
  elif flat_block:
    x3d = _tc_unflatten(x2d, x2d.shape[0], flat_block)
  else:
    x3d = _to3d(x2d)
  out = tc.ragged_gather_tc(
      x3d,
      routing.token_ids_sorted,
      start=routing.start,
      num_tokens=routing.count,
      max_out_tokens=cap,
      block_size=block_size,
  )
  if _keep_3d(blocks):
    if mask_padding:
      valid = jnp.arange(cap, dtype=jnp.int32) < routing.count
      out = jnp.where(valid[:, None, None], out, jnp.zeros((), out.dtype))
    return out
  if flat_block:
    return _tc_flatten(out, routing.count, flat_block, zero_fill=mask_padding)
  out = _to2d(out)
  if mask_padding:
    valid = jnp.arange(cap, dtype=jnp.int32) < routing.count
    out = jnp.where(valid[:, None], out, jnp.zeros((), out.dtype))
  return out


def _gather_reduce(buf2d, routing, num_out_tokens, topk, blocks):
  """TC ragged gather-reduce: sums each token's valid buffer rows into a [num_out_tokens, D] output."""
  flat_block = blocks[1]
  if buf2d.ndim == 3:
    buf3d = buf2d
  elif flat_block:
    buf3d = _tc_unflatten(buf2d, routing.count, flat_block)
  else:
    buf3d = _to3d(buf2d)
  out = tc.ragged_gather_reduce_tc(
      buf3d,
      routing.reduce_meta,
      num_out_tokens=num_out_tokens,
      top_k=topk,
  )
  if _tokens_3d(blocks):
    return out
  if flat_block:
    return _tc_flatten(out, num_out_tokens, flat_block)
  return _to2d(out)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5))
def tc_sort_gather(x2d, routing, cap, topk, blocks, mask_padding):
  """buf[i] = x[token_ids_sorted[start + i]] for i < count, zero-padded to cap."""
  return _gather(x2d, routing, cap, blocks, mask_padding)


def _tc_sort_gather_fwd(x2d, routing, cap, topk, blocks, mask_padding):
  return _gather(x2d, routing, cap, blocks, mask_padding), (routing, x2d.shape[0])


def _tc_sort_gather_bwd(cap, topk, blocks, mask_padding, res, g):
  del cap, mask_padding
  routing, n_tokens = res
  return _gather_reduce(g, routing, n_tokens, topk, blocks), None


tc_sort_gather.defvjp(_tc_sort_gather_fwd, _tc_sort_gather_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5))
def tc_unsort_reduce(buf2d, routing, num_out_tokens, topk, blocks, mask_padding):
  """y[t] = sum of valid buffer rows whose source token is t."""
  return _gather_reduce(buf2d, routing, num_out_tokens, topk, blocks)


def _tc_unsort_reduce_fwd(buf2d, routing, num_out_tokens, topk, blocks, mask_padding):
  return _gather_reduce(buf2d, routing, num_out_tokens, topk, blocks), (routing, buf2d.shape[0])


def _tc_unsort_reduce_bwd(num_out_tokens, topk, blocks, mask_padding, res, g):
  del num_out_tokens, topk
  routing, cap = res
  return _gather(g, routing, cap, blocks, mask_padding), None


tc_unsort_reduce.defvjp(_tc_unsort_reduce_fwd, _tc_unsort_reduce_bwd)


def ring_ragged_sort_tc(
    hidden_states_local,
    topk_indices_local,
    num_experts,
    topk,
    ep_name,
    ep_size,
    buffer_size,
    gather_block_size=1024,
    reduce_block_size=896,
    mask_padding=True,
    flatten_block_size=0,
    tag_routing_fn=None,
    keep_3d=False,
    window_routing=False,
):
  """TC version of `ring_ragged_sort` for the truncated-buffer case.

  `tag_routing_fn` (as in `ring_ragged_sort`, e.g. a checkpoint_name tagger for moe_routing_maps) is applied to
  each integer routing array (the TcRouting leaves, group sizes and the inverse permutation), so they can be
  saved across the remat boundary instead of recomputed in the backward pass.

  With `window_routing` (moe_tc_window_routing), the expert sort is a packed uint32 sort, the routing keeps only
  this shard's [start, start + cap) window of the sorted slots (so the reduce metadata sorts cap instead of
  N * topk slots), and the inverse permutation is not computed: the third output is then the forward
  permutation, which TC callers only use for its shape.

  Returns:
    (sorted buffer [buffer_size, hidden], group_sizes [num_experts],
     topk_argsort_revert_indices [N * topk], TcRouting).
  """
  num_tokens_local = hidden_states_local.shape[0]
  topk_indices_flat = topk_indices_local.flatten().astype(jnp.int32)
  n = topk_indices_flat.shape[0]
  if window_routing:
    _, topk_argsort_indices = tc.packed_stable_sort(topk_indices_flat, num_experts - 1)
  else:
    topk_argsort_indices = jnp.argsort(topk_indices_flat, stable=True).astype(jnp.int32)
  group_sizes_local = jax.nn.one_hot(topk_indices_flat, num_experts, dtype=jnp.int32).sum(axis=0)

  shard_idx = jax.lax.axis_index(ep_name) if ep_size > 1 else 0
  local_num_experts = num_experts // ep_size
  group_offsets = jnp.cumulative_sum(group_sizes_local, include_initial=True)
  start = group_offsets[shard_idx * local_num_experts].astype(jnp.int32)
  end = group_offsets[(shard_idx + 1) * local_num_experts].astype(jnp.int32)
  cap = n if buffer_size is None else min(buffer_size, n)
  count = jnp.minimum(end - start, cap).astype(jnp.int32)

  if window_routing:
    topk_argsort_revert_indices = topk_argsort_indices
    slot_order = jax.lax.dynamic_slice_in_dim(jnp.pad(topk_argsort_indices, (0, cap)), start, cap, axis=0)
    token_ids_sorted = jax.lax.stop_gradient(slot_order // topk)
    reduce_meta = tc.ragged_gather_reduce_tc_metadata(
        token_ids_sorted,
        0,
        count,
        top_k=topk,
        block_size=reduce_block_size,
        num_out_tokens=num_tokens_local,
        packed_sort=True,
    )
    start = jnp.int32(0)
  else:
    topk_argsort_revert_indices = jnp.argsort(topk_argsort_indices).astype(jnp.int32)
    slot_order = topk_argsort_indices
    token_ids_sorted = jax.lax.stop_gradient(topk_argsort_indices // topk)
    reduce_meta = tc.ragged_gather_reduce_tc_metadata(
        token_ids_sorted, start, count, top_k=topk, block_size=reduce_block_size
    )
  routing = TcRouting(
      token_ids_sorted=token_ids_sorted,
      slot_order=slot_order,
      start=start,
      count=count,
      reduce_meta=reduce_meta,
      num_out_tokens=num_tokens_local,
      windowed=window_routing,
  )
  if tag_routing_fn is not None:
    routing = jax.tree.map(tag_routing_fn, routing)
    group_sizes_local = tag_routing_fn(group_sizes_local)
    topk_argsort_revert_indices = tag_routing_fn(topk_argsort_revert_indices)
  # A 3D (N, D // 128, 128) input (moe_tc_ragged_3d_dispatch) is gathered without a relayout, and its
  # cotangent is produced in the same layout.
  tokens_3d = hidden_states_local.ndim == 3
  x = tc_sort_gather(
      hidden_states_local,
      routing,
      cap,
      topk,
      (gather_block_size, flatten_block_size, keep_3d, tokens_3d),
      mask_padding,
  )
  return x, group_sizes_local, topk_argsort_revert_indices, routing


def _sc_gather_row_weights_impl(w_flat, rows_padded, count, *, block_size, num_subcores, num_lanes):
  """SparseCore 1D indirect HBM gather: out[i] = w_flat[rows_padded[i]] if rows_padded[i] >= 0 else 0."""
  sc_mesh = plsc.VectorSubcoreMesh(
      num_cores=1, num_subcores=num_subcores, core_axis_name="core", subcore_axis_name="subcore"
  )
  count_arr = jnp.broadcast_to(jnp.asarray(count, jnp.int32), (num_lanes,))
  mat = _manual_axis_type(rows_padded)

  def _kernel(w_hbm, rows_hbm, count_hbm, out_hbm, r_vmem, o_vmem, c_vmem, sem):
    sub_id = jax.lax.axis_index("subcore")
    pltpu.async_copy(count_hbm, c_vmem, sem).wait()
    cnt = c_vmem[...][0]
    n_valid_blocks = pl.cdiv(cnt, block_size)
    n_blocks = rows_hbm.shape[0] // block_size

    @pl.loop(sub_id, n_blocks, step=num_subcores)
    def _(bi):
      sl = pl.ds(bi * block_size, block_size)

      @pl.when(bi < n_valid_blocks)
      def _valid():
        pltpu.async_copy(rows_hbm.at[sl], r_vmem, sem).wait()
        idx = r_vmem[...]
        valid = idx >= 0
        r_vmem[...] = jnp.where(valid, idx, 0)
        pltpu.async_copy(w_hbm.at[plsc.Indices(r_vmem)], o_vmem, sem).wait()
        o_vmem[...] = jnp.where(valid, o_vmem[...], 0.0)
        pltpu.async_copy(o_vmem, out_hbm.at[sl], None).wait()

      @pl.when(bi >= n_valid_blocks)
      def _zero():
        o_vmem[...] = jnp.zeros((block_size,), jnp.float32)
        pltpu.async_copy(o_vmem, out_hbm.at[sl], None).wait()

  return pl.kernel(
      _kernel,
      out_type=jax.ShapeDtypeStruct(rows_padded.shape, jnp.float32, manual_axis_type=mat),
      mesh=sc_mesh,
      scratch_types=[
          pltpu.VMEM((block_size,), jnp.int32),
          pltpu.VMEM((block_size,), jnp.float32),
          pltpu.VMEM((num_lanes,), jnp.int32),
          pltpu.SemaphoreType.DMA,
      ],
      compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=True, disable_bounds_checks=True),
      name="sc_gather_row_weights",
  )(w_flat, rows_padded, count_arr)


def _sc_scatter_row_weights_impl(rows_padded, g_padded, count, n_slots, *, block_size, num_subcores, num_lanes):
  """SparseCore 1D indirect HBM scatter (unique valid indices): dw[rows_padded[i]] = g_padded[i]."""
  sc_mesh = plsc.VectorSubcoreMesh(
      num_cores=1, num_subcores=num_subcores, core_axis_name="core", subcore_axis_name="subcore"
  )
  pad_slots = pl.cdiv(n_slots, block_size) * block_size
  count_arr = jnp.broadcast_to(jnp.asarray(count, jnp.int32), (num_lanes,))
  mat = _manual_axis_type(g_padded)

  def _kernel(rows_hbm, g_hbm, count_hbm, dw_hbm, r_vmem, g_vmem, c_vmem, sem):
    sub_id = jax.lax.axis_index("subcore")
    pltpu.async_copy(count_hbm, c_vmem, sem).wait()
    cnt = c_vmem[...][0]
    g_vmem[...] = jnp.zeros((block_size,), jnp.float32)
    n_zero_blocks = pad_slots // block_size

    @pl.loop(sub_id, n_zero_blocks, step=num_subcores)
    def _(zi):
      pltpu.async_copy(g_vmem, dw_hbm.at[pl.ds(zi * block_size, block_size)], None).wait()

    plsc.subcore_barrier()
    n_valid_blocks = pl.cdiv(cnt, block_size)

    @pl.loop(sub_id, n_valid_blocks, step=num_subcores)
    def _(bi):
      sl = pl.ds(bi * block_size, block_size)
      c1 = pltpu.async_copy(rows_hbm.at[sl], r_vmem, sem)
      c2 = pltpu.async_copy(g_hbm.at[sl], g_vmem, sem)
      c1.wait()
      c2.wait()
      pltpu.async_copy(g_vmem, dw_hbm.at[plsc.Indices(r_vmem, ignored_value=-1)], sem).wait()

  out = pl.kernel(
      _kernel,
      out_type=jax.ShapeDtypeStruct((pad_slots,), jnp.float32, manual_axis_type=mat),
      mesh=sc_mesh,
      scratch_types=[
          pltpu.VMEM((block_size,), jnp.int32),
          pltpu.VMEM((block_size,), jnp.float32),
          pltpu.VMEM((num_lanes,), jnp.int32),
          pltpu.SemaphoreType.DMA,
      ],
      compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=True, disable_bounds_checks=True),
      name="sc_scatter_row_weights",
  )(rows_padded, g_padded, count_arr)
  return out[:n_slots] if pad_slots > n_slots else out


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def _sc_buffer_row_weights(w_flat, rows_padded, count, cap, block_size, num_subcores, num_lanes):
  y = _sc_gather_row_weights_impl(
      w_flat, rows_padded, count, block_size=block_size, num_subcores=num_subcores, num_lanes=num_lanes
  )
  return y[:cap] if y.shape[0] > cap else y


def _sc_buffer_row_weights_fwd(w_flat, rows_padded, count, cap, block_size, num_subcores, num_lanes):
  y = _sc_buffer_row_weights(w_flat, rows_padded, count, cap, block_size, num_subcores, num_lanes)
  return y, (rows_padded, count, w_flat.shape[0])


def _sc_buffer_row_weights_bwd(cap, block_size, num_subcores, num_lanes, res, g):
  """Custom VJP backward: SparseCore scatter of row-weight cotangents into `dw_flat`."""
  rows_padded, count, n_slots = res
  pad_cap = rows_padded.shape[0]
  g_f32 = g.astype(jnp.float32)
  g_padded = jnp.pad(g_f32, (0, pad_cap - cap), constant_values=0.0) if pad_cap > cap else g_f32
  dw = _sc_scatter_row_weights_impl(
      rows_padded,
      g_padded,
      count,
      n_slots,
      block_size=block_size,
      num_subcores=num_subcores,
      num_lanes=num_lanes,
  )
  return dw.astype(g.dtype), None, None


_sc_buffer_row_weights.defvjp(_sc_buffer_row_weights_fwd, _sc_buffer_row_weights_bwd)


def _has_sparsecore():
  try:
    return pltpu.is_tpu_device() and pltpu.get_tpu_info().sparse_core is not None
  except ValueError:
    return False


def tc_buffer_row_weights(routing, topk_weights, cap):
  """Routing weight of each buffer row: w[slot_order[start + i]] for i < count, else 0.

  Args:
    routing: TcRouting from `ring_ragged_sort_tc`.
    topk_weights: flat [N * topk] routing weights (differentiated).
    cap: buffer rows.

  Returns:
    [cap] float32 weights.
  """
  w_flat = topk_weights.astype(jnp.float32)
  iota = jnp.arange(cap, dtype=jnp.int32)
  valid = iota < routing.count
  if routing.windowed:
    slot_window = routing.slot_order
  else:
    padded_order = jnp.pad(routing.slot_order, (0, cap))
    slot_window = jax.lax.dynamic_slice_in_dim(padded_order, routing.start, cap, axis=0)

  if _has_sparsecore():
    sc_info = pltpu.get_tpu_info().sparse_core
    num_lanes = sc_info.num_lanes
    block_size = min(512, pl.cdiv(cap, num_lanes) * num_lanes)
    pad_cap = pl.cdiv(cap, block_size) * block_size
    rows = jnp.where(valid, slot_window, -1)
    rows_padded = jnp.pad(rows, (0, pad_cap - cap), constant_values=-1) if pad_cap > cap else rows
    return _sc_buffer_row_weights(w_flat, rows_padded, routing.count, cap, block_size, sc_info.num_subcores, num_lanes)

  if routing.windowed:
    # Valid rows are distinct slots and padding rows get distinct out-of-range indices (filled with 0), so the
    # gather is unique_indices and its transpose needs no scatter-sort.
    rows = jnp.where(valid, slot_window, w_flat.shape[0] + iota)
    return w_flat.at[rows].get(mode="fill", fill_value=0.0, unique_indices=True)
  return jnp.where(valid, jnp.take(w_flat, jnp.where(valid, slot_window, 0), axis=0), 0.0)


def ring_ragged_unsort_tc(
    sorted_tokens_local,
    routing,
    topk,
    topk_weights,
    gather_block_size=1024,
    mask_padding=True,
    flatten_block_size=0,
    prescaled=False,
    out_3d=False,
):
  """TC version of `ring_ragged_unsort`: weighted top-k combine of this shard's slots.

  Args:
    sorted_tokens_local: [buffer_size, hidden] expert outputs, or [buffer_size, hidden // 128, 128]
      (moe_tc_ragged_3d_gmm), which is fed to the TC gather-reduce without a relayout.
    routing: TcRouting from `ring_ragged_sort_tc`.
    topk: routing top-k.
    topk_weights: flat [N * topk] routing weights (differentiated). Unused if prescaled.
    prescaled: rows are already multiplied by their routing weight (e.g. on the expert
      activation, see `tc_buffer_row_weights`), so only the unweighted combine is done.
    out_3d: return the combine in the TC kernels' (N, hidden // 128, 128) layout (no relayout);
      the cotangent is then expected in that layout too.

  Returns:
    [N, hidden] (or [N, hidden // 128, 128] if out_3d) partial combine for this shard's experts.
  """
  cap = sorted_tokens_local.shape[0]
  num_out_tokens = routing.num_out_tokens
  if prescaled:
    scaled = sorted_tokens_local
  else:
    w_rows = tc_buffer_row_weights(routing, topk_weights, cap)
    w_rows = w_rows.reshape(-1, *([1] * (sorted_tokens_local.ndim - 1)))
    scaled = (sorted_tokens_local.astype(jnp.float32) * w_rows).astype(sorted_tokens_local.dtype)
  keep_3d = sorted_tokens_local.ndim == 3
  return tc_unsort_reduce(
      scaled,
      routing,
      num_out_tokens,
      topk,
      (gather_block_size, flatten_block_size, keep_3d, out_3d),
      mask_padding,
  )
