# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused Pallas Mosaic TPU Radix-Select bitmap indexer for Qwen3.8 QSA.

Computes QSA block scores, 31-step bit-serial radix-select with lowest-index
tie-breaking (via chunked O(M) VMEM prefix sum), and compact block-level
`(B, S/b_q, 8, M)` bitmaps (`uint8`/`uint16`/`uint32`, strictly `S^2 / 32`
bytes), bypassing HBM materialization of intermediate score tensors and top-k
index arrays.
"""

import functools
import math
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from maxtext.kernels.attention import qsa_bitmap_utils as qbu

LANES = qbu.LANES
SUBLANES = qbu.SUBLANES


def max_indexer_blocks_for_vmem(
    *,
    b_q: int = 64,
    h_idx: int = 4,
    d_idx: int = 128,
    act_bytes: int = 2,
) -> int:
  """Returns the maximum padded block count `m_pad` whose linear O(M) working set fits in VMEM."""
  vmem_limit, _ = qbu.get_vmem_budget_bytes()
  # Linear O(M) footprint per K-block: block_keys + metadata + raw/score/radix scratch + bitmap.
  # Chunked tie-break matrices use a fixed 64 KiB regardless of M.
  per_block_bytes = d_idx * act_bytes + (h_idx + 8) * b_q * 4 + 128
  return int((vmem_limit * 0.50) // per_block_bytes)


def can_use_pallas_indexer(
    seq_len: int,
    compress_ratio: int,
    d_idx: int,
    k_top: int,
    b_q: int,
    b_kv: int,
    *,
    h_idx: int = 4,
    act_bytes: int = 2,
    interpret: bool,
) -> bool:
  """Returns True when the fused Pallas Radix-Select indexer is supported and fits within VMEM."""
  num_blocks = max(1, seq_len // compress_ratio)
  if seq_len % b_q != 0 or seq_len % b_kv != 0:
    return False
  if d_idx % LANES != 0 or k_top >= num_blocks:
    return False
  m_align = LANES if not interpret else 32
  m_pad = qbu.round_up(num_blocks, m_align)
  return m_pad <= max_indexer_blocks_for_vmem(b_q=b_q, h_idx=h_idx, d_idx=d_idx, act_bytes=act_bytes)


def _qsa_indexer_radix_kernel(
    tile_needs_topk_ref,  # SMEM (B, num_q_tiles) i32
    q_rot_ref,            # (h_idx, b_q, d_idx)
    bk_ref,               # (m_pad, d_idx)
    blk_end_ref,          # (SUBLANES, m_pad) i32
    blk_seg_ref,          # (SUBLANES, m_pad) i32
    blk_val_ref,          # (SUBLANES, m_pad) i32
    seg_q_ref,            # (b_q, lane_width) i32
    bm_out_ref,           # (SUBLANES, m_pad) u32
    *,
    b_q: int,
    h_idx: int,
    m_pad: int,
    d_idx: int,
    k_top: int,
    unpacked: bool,
    prec: Any,
):
  """Fused QSA Lightning Indexer + bit-serial Radix-Select + direct (8, M) bitmap pack."""
  b_i = pl.program_id(0)
  q_i = pl.program_id(1)

  q_pos = q_i * b_q + jax.lax.broadcasted_iota(jnp.int32, (b_q, m_pad), 0)
  sub_reps = b_q // SUBLANES
  blk_end = jnp.tile(blk_end_ref[...], (sub_reps, 1))
  blk_val = jnp.tile(blk_val_ref[...], (sub_reps, 1)) != 0
  if unpacked:
    valid_q_block = blk_val & (blk_end <= q_pos)
  else:
    seg_q = qbu.tile_row_lanes(seg_q_ref[...], m_pad)
    blk_seg = jnp.tile(blk_seg_ref[...], (sub_reps, 1))
    valid_q_block = blk_val & (blk_seg == seg_q) & (blk_end <= q_pos) & (seg_q != 0)

  def _pack_bits(in_topk_bool: jax.Array) -> jax.Array:
    bm = jnp.zeros((SUBLANES, m_pad), dtype=jnp.uint32)
    for p in range(b_q // SUBLANES):
      bm = bm | (in_topk_bool[p * SUBLANES : (p + 1) * SUBLANES, :].astype(jnp.uint32) << jnp.uint32(p))
    return bm

  @pl.when(tile_needs_topk_ref[b_i, q_i] == 0)
  def _short_circuit():
    bm_out_ref[...] = _pack_bits(valid_q_block)

  @pl.when(tile_needs_topk_ref[b_i, q_i] != 0)
  def _score_and_select():
    # Single MXU matmul: (h_idx * b_q, d_idx) @ (m_pad, d_idx)^T -> (h_idx * b_q, m_pad) f32.
    q_flat = q_rot_ref[...].reshape(h_idx * b_q, d_idx)
    raw = jax.lax.dot_general(
        q_flat,
        bk_ref[...],
        (((1,), (1,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    scores = jnp.sum(jnp.maximum(raw.reshape(h_idx, b_q, m_pad), 0.0), axis=0)
    # Normalize -0.0 to +0.0 before IEEE-754 int32 bitcast so signed zero is never negative.
    scores = jnp.where(scores == 0.0, 0.0, scores)
    # Non-negative f32 bitcasts to strictly order-preserving non-negative i32; invalid -> -1.
    s_scores = jax.lax.bitcast_convert_type(scores, jnp.int32)
    s_key = jnp.where(valid_q_block, s_scores, jnp.int32(-1))

    # 31-step bit-serial radix-select for exact k_top-th largest value tau (compact (b_q, lw) carry).
    lw = seg_q_ref.shape[-1]

    def _radix_step(_, state):
      prefix, bit = state
      cand = prefix | bit
      cand_full = qbu.tile_row_lanes(cand, m_pad)
      cnt = jnp.sum((s_key >= cand_full).astype(jnp.int32), axis=-1, keepdims=True)
      next_prefix = jnp.where(jnp.broadcast_to(cnt, (b_q, lw)) >= k_top, cand, prefix)
      return next_prefix, (bit >> jnp.int32(1))

    tau_lw, _ = jax.lax.fori_loop(
        0,
        31,
        _radix_step,
        (jnp.zeros((b_q, lw), dtype=jnp.int32), jnp.int32(1 << 30)),
    )
    tau = qbu.tile_row_lanes(tau_lw, m_pad)
    gt = valid_q_block & (s_key > tau)
    eq = valid_q_block & (s_key == tau)
    rem_col = k_top - jnp.sum(gt.astype(jnp.int32), axis=-1, keepdims=True)
    rem = qbu.tile_row_lanes(jnp.broadcast_to(rem_col, (b_q, lw)), m_pad)

    # Lowest block index wins ties (matching lax.top_k) via 2-level chunked prefix sum.
    # Uses two constant-size BF16 matrices (<= 32 KiB each on TPU) with FP32 accumulation:
    # per-chunk counts are in [0, 128] (exact in BF16) and FP32 accumulates exact integers up to 2^24.
    tri_chunk = LANES if m_pad % LANES == 0 else 32
    num_chunks = m_pad // tri_chunk
    tri_u_small = (
        jax.lax.broadcasted_iota(jnp.int32, (tri_chunk, tri_chunk), 0)
        <= jax.lax.broadcasted_iota(jnp.int32, (tri_chunk, tri_chunk), 1)
    ).astype(jnp.bfloat16)
    eq_chunks = eq.astype(jnp.bfloat16).reshape(b_q * num_chunks, tri_chunk)
    local_rank = (
        jax.lax.dot_general(
            eq_chunks,
            tri_u_small,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        .astype(jnp.int32)
        .reshape(b_q, num_chunks, tri_chunk)
    )
    if num_chunks > 1:
      chunk_sums = jnp.sum(eq.reshape(b_q, num_chunks, tri_chunk).astype(jnp.int32), axis=-1)
      nc_pad = qbu.round_up(num_chunks, lw)
      if nc_pad > num_chunks:
        chunk_sums_p = jnp.pad(chunk_sums, ((0, 0), (0, nc_pad - num_chunks)))
      else:
        chunk_sums_p = chunk_sums
      tri_strict_u = (
          jax.lax.broadcasted_iota(jnp.int32, (nc_pad, nc_pad), 0)
          < jax.lax.broadcasted_iota(jnp.int32, (nc_pad, nc_pad), 1)
      ).astype(jnp.bfloat16)
      chunk_prefix = (
          jax.lax.dot_general(
              chunk_sums_p.astype(jnp.bfloat16),
              tri_strict_u,
              (((1,), (0,)), ((), ())),
              preferred_element_type=jnp.float32,
          )
          .astype(jnp.int32)[:, :num_chunks]
      )
      eq_rank = (local_rank + chunk_prefix[:, :, None]).reshape(b_q, m_pad)
    else:
      eq_rank = local_rank.reshape(b_q, m_pad)

    in_topk = gt | (eq & (eq_rank <= rem))
    bm_out_ref[...] = _pack_bits(in_topk)


def qsa_indexer_bitmap_pallas(
    q_rot: jax.Array,
    block_keys: jax.Array,
    group_starts: jax.Array,
    block_valid: jax.Array,
    block_seg_ids: jax.Array,
    segment_ids: jax.Array,
    doc_start: jax.Array,
    is_block_start: jax.Array | None,
    *,
    k_top: int,
    compress_ratio: int,
    b_q: int | None = None,
    b_kv: int | None = None,
    unpacked: bool = False,
    mesh_sharding: qbu.QsaMeshSharding | None = None,
    interpret: bool | None = None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array] | None]:
  """Computes compact `(bm_blk_compact, packed_block_meta)` directly in Pallas.

  `bm_blk_compact` has shape `(B, S // b_q, 8, m_blocks)` and dtype `uint8` (`b_q <= 64`),
  `uint16` (`b_q <= 128`), or `uint32` (`b_q <= 256`), occupying strictly `S^2 / 32` bytes
  with `m_blocks` as the contiguous minor axis. Matches the float32 CPU reference selection
  including lowest-index tie-breaking and packed document boundaries; on TPU BF16, exact
  score ties may differ due to omitted `1/sqrt(d)` pre-scaling and head reduction order.
  """
  interpret = qbu.resolve_pallas_interpret(interpret)
  b, s, h_idx, d_idx = q_rot.shape
  m_blocks = block_keys.shape[1]
  c = compress_ratio
  if b_q is None or b_kv is None:
    def_bq, def_bkv = qbu.default_qsa_block_sizes(s, max(d_idx, 256), interpret=interpret)
    b_q = def_bq if b_q is None else b_q
    b_kv = def_bkv if b_kv is None else b_kv
  if s % b_q != 0 or s % b_kv != 0:
    raise ValueError(f"s={s} must be divisible by b_q={b_q} and b_kv={b_kv}.")
  compact_dtype = qbu.compact_qsa_bitmap_dtype(b_q)
  lane_width = LANES if not interpret else min(LANES, b_kv)
  m_align = LANES if not interpret else 32
  m_pad = qbu.round_up(m_blocks, m_align)
  act_bytes = jnp.dtype(block_keys.dtype).itemsize
  max_m = max_indexer_blocks_for_vmem(b_q=b_q, h_idx=h_idx, d_idx=d_idx, act_bytes=act_bytes)
  if m_pad > max_m:
    raise ValueError(
        f"qsa_indexer_bitmap_pallas requires m_pad ({m_pad}) <= {max_m} to fit working buffers in VMEM."
    )
  pad_m = m_pad - m_blocks
  vmem_limit_bytes, _ = qbu.get_vmem_budget_bytes()

  use_sharding = mesh_sharding is not None and mesh_sharding.active
  mesh = mesh_sharding.mesh if use_sharding and mesh_sharding is not None else jax.sharding.get_abstract_mesh()
  b_spec = mesh_sharding.batch_axes if use_sharding and mesh_sharding is not None else None
  length_axes = tuple(mesh_sharding.length_axes) if use_sharding and mesh_sharding is not None else ()
  q_seq_shards = math.prod(mesh.shape[ax] for ax in length_axes) if length_axes else 1
  use_q_seq_shard_map = bool(length_axes) and (s % (q_seq_shards * b_q) == 0)
  length_spec: tuple[str, ...] | None = length_axes if use_q_seq_shard_map else None
  shmap_mesh = mesh_sharding.shmap_mesh if use_sharding and mesh_sharding is not None else mesh

  def _run_local(qr_a, bk_a, gs_a, bv_a, bs_a, seg_a, ds_a):
    b_loc, s_loc = seg_a.shape
    nq_loc = s_loc // b_q
    prec = jax.lax.Precision.HIGHEST if qr_a.dtype == jnp.float32 else None
    q_tile_off = jnp.int32(0)
    if use_q_seq_shard_map:
      q_shard_idx = jnp.int32(0)
      for ax in length_axes:
        q_shard_idx = q_shard_idx * int(mesh.shape[ax]) + jax.lax.axis_index(ax)
      q_tile_off = q_shard_idx * jnp.int32(nq_loc)

    # Short-circuit tiles where every query has <= k_top complete preceding blocks.
    q_global_pos = (q_tile_off * b_q + jnp.arange(s_loc, dtype=jnp.int32))[None, :]
    local_pos = q_global_pos - ds_a
    tile_max_lpos = jnp.max(local_pos.reshape(b_loc, nq_loc, b_q), axis=-1)
    tile_needs_topk = (tile_max_lpos >= (k_top + 1) * c - 1).astype(jnp.int32)

    if pad_m > 0:
      bk_p = jnp.pad(bk_a, ((0, 0), (0, pad_m), (0, 0)))
      gs_p = jnp.pad(gs_a, ((0, 0), (0, pad_m)), constant_values=s + c)
      bv_p = jnp.pad(bv_a.astype(jnp.int32), ((0, 0), (0, pad_m)), constant_values=0)
      bs_p = jnp.pad(bs_a, ((0, 0), (0, pad_m)), constant_values=0)
    else:
      bk_p = bk_a
      gs_p = gs_a
      bv_p = bv_a.astype(jnp.int32)
      bs_p = bs_a

    # Shift block_end by -q_tile_off*b_q so kernel uses local q_i*b_q directly.
    blk_end_b = qbu.broadcast_k_meta(gs_p + (c - 1) - q_tile_off * b_q)
    blk_seg_b = qbu.broadcast_k_meta(bs_p)
    blk_val_b = qbu.broadcast_k_meta(bv_p)
    seg_q_b = qbu.broadcast_q_meta(seg_a, lane_width)

    qr_t = qr_a.reshape(b_loc, nq_loc, b_q, h_idx, d_idx).transpose(0, 1, 3, 2, 4)

    bm_blk = pl.pallas_call(
        functools.partial(
            _qsa_indexer_radix_kernel,
            b_q=b_q,
            h_idx=h_idx,
            m_pad=m_pad,
            d_idx=d_idx,
            k_top=k_top,
            unpacked=unpacked,
            prec=prec,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(b_loc, nq_loc),
            in_specs=[
                pl.BlockSpec((None, None, h_idx, b_q, d_idx), lambda bi, qi, *_: (bi, qi, 0, 0, 0)),
                qbu.single_buffered_spec((None, m_pad, d_idx), lambda bi, qi, *_: (bi, 0, 0), interpret=interpret),
                qbu.single_buffered_spec((None, SUBLANES, m_pad), lambda bi, qi, *_: (bi, 0, 0), interpret=interpret),
                qbu.single_buffered_spec((None, SUBLANES, m_pad), lambda bi, qi, *_: (bi, 0, 0), interpret=interpret),
                qbu.single_buffered_spec((None, SUBLANES, m_pad), lambda bi, qi, *_: (bi, 0, 0), interpret=interpret),
                pl.BlockSpec((None, b_q, lane_width), lambda bi, qi, *_: (bi, qi, 0)),
            ],
            out_specs=pl.BlockSpec((None, None, SUBLANES, m_pad), lambda bi, qi, *_: (bi, qi, 0, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((b_loc, nq_loc, SUBLANES, m_pad), jnp.uint32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
        name="qsa_indexer_radix_bitmap",
    )(tile_needs_topk, qr_t, bk_p, blk_end_b, blk_seg_b, blk_val_b, seg_q_b)

    return bm_blk[:, :, :, :m_blocks].astype(compact_dtype)

  if use_sharding and (b_spec is not None or length_spec is not None):
    pspec = jax.sharding.PartitionSpec
    in_specs = (
        pspec(b_spec, length_spec, None, None),
        pspec(b_spec, None, None),
        pspec(b_spec, None),
        pspec(b_spec, None),
        pspec(b_spec, None),
        pspec(b_spec, length_spec),
        pspec(b_spec, length_spec),
    )
    out_specs = pspec(b_spec, length_spec, None, None)
    bm_blk_compact = jax.shard_map(
        _run_local,
        mesh=shmap_mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )(q_rot, block_keys, group_starts, block_valid, block_seg_ids, segment_ids, doc_start)
  else:
    bm_blk_compact = _run_local(q_rot, block_keys, group_starts, block_valid, block_seg_ids, segment_ids, doc_start)

  if unpacked:
    packed_block_meta = None
  else:
    if is_block_start is None:
      raise ValueError("is_block_start is required when unpacked=False.")
    packed_block_meta = (group_starts, block_valid, is_block_start)
  return bm_blk_compact, packed_block_meta
