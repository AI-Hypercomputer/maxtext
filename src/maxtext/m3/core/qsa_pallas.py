# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VMEM-fused GQA-grouped Pallas Mosaic TPU FlashAttention kernel for Qwen Sparse Attention (QSA).

Eliminates multi-TiB HBM score spills on long contexts (`>= 64K`) while fusing all
`g = h_q // h_kv` GQA query heads per KV head (`g = 12` in Qwen3.8-Flash-Next) inside
each VMEM tile (`gbq = g * bq`) and fusing `(b_loc * h_kv)` into the parallel outer grid:
  * Cuts `K`/`V` HBM DMA traffic and 32-bit block-bitmap VPU unpacking by `g` (`12x`).
  * Expands MXU matmul M/K dimensions from `bq` (`128`/`256`) to `g * bq` (`1,536`)
    and widens KV tiles to `bkv = 512` (with `512`-row VMEM compute sub-blocking for
    `bkv_dkv in {1024, 2048}`), eliminating 50% systolic waste on `256x256` MXUs.
  * Uses base-2 hardware EUP `exp2` (`scale * log2(e)`, single `where` mask) and
    stationary-outer 3D grids `(b_loc * h_kv, num_q_tiles, max_act_q)` /
    `(b_loc * h_kv, num_kv_tiles, max_act_kv)` with clamped-tail SMEM index tables.
"""

from collections.abc import Callable
import dataclasses
import functools
import math
from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core.sharding import Sharding

NUM_SUBLANES = 8
NUM_LANES = 128
_BKV = 512
_BKV_DKV_DEFAULT = 512
_BKV_DKV_SUB = 512
_BKV_CANDIDATES = (2048, 1024, 512, 128)
_VMEM_LIMIT_BYTES = 32 * 1024 * 1024
_NT_DIMS = (((1,), (1,)), ((), ()))
_NN_DIMS = (((1,), (0,)), ((), ()))
_TN_DIMS = (((0,), (0,)), ((), ()))
_MASK_NEG_INF = -1e30
_M_INIT_LOG2 = -1e28
_LOG2_E = 1.4426950408889634
_LN_2 = 0.6931471805599453


def _align_up(val: int, align: int) -> int:
  return ((val + align - 1) // align) * align


def choose_bkv(s_kv: int, preferred: int = _BKV) -> int:
  """Selects the largest supported KV tile `<= preferred` (`2048/1024/512/128`) dividing `s_kv`."""
  target = _BKV if preferred <= 0 else preferred
  for cand in _BKV_CANDIDATES:
    if cand <= target and s_kv >= cand and s_kv % cand == 0:
      return cand
  return 128


def _choose_bq(s_q_loc: int, g: int) -> int:
  return 128 if (g >= 2 or s_q_loc % 256 != 0) else 256


def _dot_tile(lhs: jax.Array, rhs: jax.Array, dims: Any) -> jax.Array:
  """Computes MXU `dot_general` accumulating into `float32`."""
  return lax.dot_general(lhs, rhs, dims, preferred_element_type=jnp.float32)


def _group_q_heads_batched(x: jax.Array, *, h_kv: int, bq: int) -> jax.Array:
  """Packs `(b_loc, s_q, h_q, d)` into `(b_loc, h_kv, num_q_tiles, g * bq, d)`."""
  b_loc, s_q, h_q, d = x.shape
  num_q_tiles = s_q // bq
  g = h_q // h_kv
  return (
      x.reshape(b_loc, num_q_tiles, bq, h_kv, g, d)
      .transpose(0, 3, 1, 4, 2, 5)
      .reshape(b_loc, h_kv, num_q_tiles, g * bq, d)
  )


def _ungroup_q_heads_batched(x_grp: jax.Array, *, g: int, bq: int) -> jax.Array:
  """Unpacks `(b_loc, h_kv, num_q_tiles, g * bq, d)` back into `(b_loc, s_q, h_q, d)`."""
  b_loc, h_kv, num_q_tiles, _, d = x_grp.shape
  return (
      x_grp.reshape(b_loc, h_kv, num_q_tiles, g, bq, d)
      .transpose(0, 2, 4, 1, 3, 5)
      .reshape(b_loc, num_q_tiles * bq, h_kv * g, d)
  )


def _active_tile_matrix(
    pmask_b: jax.Array,
    q_token_offset: jax.Array,
    *,
    bq: int,
    bkv: int,
    num_kv_tiles: int,
) -> jax.Array:
  """Computes `(num_q_tiles, num_kv_tiles)` boolean active-tile map for tile width `bkv`."""
  s_q_loc = pmask_b.shape[0]
  num_q_tiles = s_q_loc // bq
  w_per_tile = bkv // 128
  num_words = num_kv_tiles * w_per_tile
  pmask_4d = pmask_b[:, :num_words].reshape(num_q_tiles, bq, num_kv_tiles, w_per_tile)
  tile_or = jnp.bitwise_or.reduce(pmask_4d, axis=(1, 3))

  q_off_arr = jnp.asarray(q_token_offset, dtype=jnp.int32)
  if q_off_arr.ndim == 0:
    q_tok_lo = (q_off_arr + jnp.arange(num_q_tiles, dtype=jnp.int32) * bq)[:, None]
  else:
    q_tok_lo = q_off_arr.reshape(num_q_tiles, 1)
  q_tok_hi = q_tok_lo + (bq - 1)
  q_kv_lo = lax.div(q_tok_lo, jnp.int32(bkv))
  q_kv_hi = lax.div(q_tok_hi, jnp.int32(bkv))
  kv_id = jnp.arange(num_kv_tiles, dtype=jnp.int32)[None, :]
  return (kv_id <= q_kv_hi) & ((kv_id >= q_kv_lo) | (tile_or != jnp.uint32(0)))


def _build_q_schedule(
    pmask_b: jax.Array,
    q_token_offset: jax.Array,
    *,
    bq: int,
    bkv: int,
    num_kv_tiles: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Builds compacted Q-major SMEM schedule `(kv_idx_q, counts_q, max_act_q)`."""
  active = _active_tile_matrix(pmask_b, q_token_offset, bq=bq, bkv=bkv, num_kv_tiles=num_kv_tiles)
  counts_q = jnp.sum(active.astype(jnp.int32), axis=1)
  max_act_q = jnp.maximum(jnp.max(counts_q), jnp.int32(1)).reshape(1)
  kv_ord = jnp.argsort(~active, axis=1, stable=True).astype(jnp.int32)
  j_q = jnp.arange(num_kv_tiles, dtype=jnp.int32)[None, :]
  kv_idx_q = jnp.take_along_axis(kv_ord, jnp.minimum(j_q, jnp.maximum(counts_q[:, None] - 1, 0)), axis=1)
  return kv_idx_q, counts_q, max_act_q


def _build_kv_schedule(
    pmask_b: jax.Array,
    q_token_offset: jax.Array,
    *,
    bq: int,
    bkv: int,
    num_kv_tiles: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Builds compacted KV-major SMEM schedule `(q_idx_kv, counts_kv, max_act_kv)`."""
  active_t = _active_tile_matrix(pmask_b, q_token_offset, bq=bq, bkv=bkv, num_kv_tiles=num_kv_tiles).T
  num_q_tiles = active_t.shape[1]
  counts_kv = jnp.sum(active_t.astype(jnp.int32), axis=1)
  max_act_kv = jnp.maximum(jnp.max(counts_kv), jnp.int32(1)).reshape(1)
  q_ord = jnp.argsort(~active_t, axis=1, stable=True).astype(jnp.int32)
  j_kv = jnp.arange(num_q_tiles, dtype=jnp.int32)[None, :]
  q_idx_kv = jnp.take_along_axis(q_ord, jnp.minimum(j_kv, jnp.maximum(counts_kv[:, None] - 1, 0)), axis=1)
  return q_idx_kv, counts_kv, max_act_kv


def _prepare_q_mask(
    pmask_b: jax.Array,
    *,
    bq: int,
    num_words: int,
    bkv: int,
) -> jax.Array:
  """Formats `(s_q_loc, num_words)` bitmap into `int32` `(num_q_tiles, nw_rows, rows, bq)`."""
  s_q_loc = pmask_b.shape[0]
  num_q_tiles = s_q_loc // bq
  rows = max(NUM_SUBLANES, bkv // 128)
  nw_pad = _align_up(num_words, rows)
  trimmed = lax.bitcast_convert_type(pmask_b[:, :num_words], jnp.int32)
  pad_w = nw_pad - trimmed.shape[1]
  pmask_pad = jnp.pad(trimmed, ((0, 0), (0, pad_w))) if pad_w > 0 else trimmed
  return pmask_pad.reshape(num_q_tiles, bq, nw_pad // rows, rows).transpose(0, 2, 3, 1)


def _prepare_kv_mask(
    pmask_b: jax.Array,
    *,
    bq: int,
    num_words: int,
    bkv_dkv: int,
) -> jax.Array:
  """Formats `(s_q_loc, num_words)` bitmap into `int32` `(nw_rows, num_q_tiles, rows, bq)`."""
  s_q_loc = pmask_b.shape[0]
  num_q_tiles = s_q_loc // bq
  rows = max(NUM_SUBLANES, bkv_dkv // 128)
  nw_pad = _align_up(num_words, rows)
  trimmed = lax.bitcast_convert_type(pmask_b[:, :num_words], jnp.int32)
  pad_w = nw_pad - trimmed.shape[1]
  pmask_pad = jnp.pad(trimmed, ((0, 0), (0, pad_w))) if pad_w > 0 else trimmed
  return pmask_pad.T.reshape(nw_pad // rows, rows, num_q_tiles, bq).transpose(0, 2, 1, 3)


def _unpack_kv_major_subtile_mask(
    mask_kv_ref: Any,
    q_tok_start: jax.Array,
    kv_i: jax.Array,
    *,
    bq: int,
    bkv_dkv: int,
    sub_idx: int = 0,
    bkv_sub: int = 512,
) -> jax.Array:
  """Unpacks `(bkv_sub, bq)` transposed `bool` QSA valid mask once per GQA group inside VMEM."""
  if bkv_dkv == 128:
    row_idx = jnp.broadcast_to(kv_i & jnp.int32(7), (NUM_SUBLANES, bq))
    word_kv_8 = jnp.take_along_axis(mask_kv_ref[...], row_idx, axis=0, mode="promise_in_bounds")
    word_kv = jnp.tile(word_kv_8, (128 // NUM_SUBLANES, 1))
  else:
    m_rows = mask_kv_ref[...]
    if bkv_dkv == 512:
      w4 = jnp.where((kv_i & jnp.int32(1)) == 0, m_rows[:4, :], m_rows[4:, :])
    else:
      w4 = m_rows[sub_idx * 4 : (sub_idx + 1) * 4, :]
    word_kv = jnp.concatenate(
        [lax.broadcast_in_dim(w4[w : w + 1, :], (128, bq), (0, 1)) for w in range(4)],
        axis=0,
    )
  k_local = lax.broadcasted_iota(jnp.int32, (bkv_sub, bq), 0)
  bit_shifts_k = lax.shift_right_logical(k_local, jnp.int32(2)) & jnp.int32(31)
  is_sel_t = (lax.shift_right_logical(word_kv, bit_shifts_k) & jnp.int32(1)) != jnp.int32(0)
  q_idx = q_tok_start + lax.broadcasted_iota(jnp.int32, (bkv_sub, bq), 1)
  k_idx = kv_i * jnp.int32(bkv_dkv) + jnp.int32(sub_idx * bkv_sub) + k_local
  in_tail_t = k_idx >= ((q_idx + jnp.int32(1)) & jnp.int32(-4))
  return (k_idx <= q_idx) & (is_sel_t | in_tail_t)


def _expand_q_tile_offs(q_tok_off: jax.Array, *, b_loc: int, num_q_tiles: int, bq: int) -> jax.Array:
  """Normalizes scalar or 1D query offsets into `(b_loc, num_q_tiles)` `int32` tile token offsets."""
  q_off_arr = jnp.asarray(q_tok_off, dtype=jnp.int32)
  if q_off_arr.size == 1:
    offs_1d = q_off_arr.reshape(()) + jnp.arange(num_q_tiles, dtype=jnp.int32) * jnp.int32(bq)
  else:
    offs_1d = q_off_arr.reshape(num_q_tiles)
  return jnp.broadcast_to(offs_1d[None, :], (b_loc, num_q_tiles))


def _batched_q_schedule_and_mask(
    pmask: jax.Array,
    q_offs_b: jax.Array,
    *,
    bq: int,
    bkv: int,
    s_kv: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Builds batched Q-major SMEM schedules and VMEM bitmap layouts across `b_loc`."""
  num_kv_tiles = s_kv // bkv
  num_words = s_kv // 128
  kv_idx_b, counts_q_b, max_q_b = jax.vmap(
      lambda pm, qo: _build_q_schedule(pm, qo, bq=bq, bkv=bkv, num_kv_tiles=num_kv_tiles)
  )(pmask, q_offs_b)
  max_act_q = jnp.max(max_q_b).reshape(1)
  pmask_q_b = jax.vmap(functools.partial(_prepare_q_mask, bq=bq, num_words=num_words, bkv=bkv))(pmask)
  return kv_idx_b, counts_q_b, max_act_q, pmask_q_b


def _batched_kv_schedule_and_mask(
    pmask: jax.Array,
    q_offs_b: jax.Array,
    *,
    bq: int,
    bkv_dkv: int,
    s_kv: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Builds batched KV-major SMEM schedules and VMEM bitmap layouts across `b_loc`."""
  num_kv_tiles = s_kv // bkv_dkv
  num_words = s_kv // 128
  q_idx_b, counts_kv_b, max_kv_b = jax.vmap(
      lambda pm, qo: _build_kv_schedule(pm, qo, bq=bq, bkv=bkv_dkv, num_kv_tiles=num_kv_tiles)
  )(pmask, q_offs_b)
  max_act_kv = jnp.max(max_kv_b).reshape(1)
  pmask_kv_b = jax.vmap(functools.partial(_prepare_kv_mask, bq=bq, num_words=num_words, bkv_dkv=bkv_dkv))(pmask)
  return q_idx_b, counts_kv_b, max_act_kv, pmask_kv_b


def _qsa_fwd_batched(
    q_bgrp: jax.Array,
    k_bhkd: jax.Array,
    v_bhkd: jax.Array,
    pmask_q_b: jax.Array,
    kv_idx_b: jax.Array,
    counts_q_b: jax.Array,
    max_act_q: jax.Array,
    q_offs_b: jax.Array,
    *,
    bq: int,
    bkv: int,
    g: int,
    scale: float,
    interpret: Any,
    disable_bounds_checks: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Runs VMEM-fused GQA-grouped QSA forward across `(b_loc * h_kv)` with `axis=0` VPU online softmax."""
  b_loc, h_kv, num_q_tiles, gbq, d = q_bgrp.shape
  bh = b_loc * h_kv
  s_kv = k_bhkd.shape[2]
  bkv_sub = min(bkv, _BKV_DKV_SUB)
  num_subs = bkv // bkv_sub
  w_per_tile = bkv // 128
  mask_rows = max(NUM_SUBLANES, w_per_tile)
  scale_log2 = scale * _LOG2_E

  q_f = q_bgrp.reshape(bh, num_q_tiles, gbq, d)
  k_f = k_bhkd.reshape(bh, s_kv, d)
  v_f = v_bhkd.reshape(bh, s_kv, d)

  def _fwd_kernel(
      kv_idx_ref,
      counts_q_ref,
      max_act_q_ref,
      q_offs_ref,
      q_ref,
      k_ref,
      v_ref,
      mask_q_ref,
      o_ref,
      lse_ref,
      m_scratch_ref,
      l_scratch_ref,
      acc_scratch_ref,
  ):
    bhi = pl.program_id(0)
    q_i = pl.program_id(1)
    j = pl.program_id(2)
    b_i = lax.div(bhi, jnp.int32(h_kv))

    @pl.when(j == 0)
    def _init():
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, _M_INIT_LOG2)
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
      acc_scratch_ref[...] = jnp.zeros_like(acc_scratch_ref)

    @pl.when(j < counts_q_ref[b_i, q_i])
    def _step():
      kv_i = kv_idx_ref[b_i, q_i, j]
      q_tok_start = q_offs_ref[b_i, q_i]
      q_val = q_ref[...]
      m_cur = m_scratch_ref[...]
      l_cur = l_scratch_ref[...]
      acc_cur = acc_scratch_ref[...]
      for s_idx in range(num_subs):
        r0 = s_idx * bkv_sub
        r1 = (s_idx + 1) * bkv_sub
        k_sub = k_ref[...] if num_subs == 1 else k_ref[r0:r1, :]
        v_sub = v_ref[...] if num_subs == 1 else v_ref[r0:r1, :]
        valid_1 = _unpack_kv_major_subtile_mask(
            mask_q_ref,
            q_tok_start,
            kv_i,
            bq=bq,
            bkv_dkv=bkv,
            sub_idx=s_idx,
            bkv_sub=bkv_sub,
        )
        valid_t = valid_1 if g == 1 else jnp.tile(valid_1, (1, g))
        scores_t = _dot_tile(k_sub, q_val, _NT_DIMS) * scale_log2
        scores_t = jnp.where(valid_t, scores_t, _MASK_NEG_INF)

        m_sub_row = jnp.max(scores_t, axis=0, keepdims=True)
        m_next_row = jnp.maximum(m_cur[:1, :], m_sub_row)
        m_next = lax.broadcast_in_dim(m_next_row, (NUM_SUBLANES, gbq), (0, 1))
        alpha = jnp.exp2(m_cur - m_next)
        p_t = jnp.exp2(scores_t - m_next_row)
        l_sub = lax.broadcast_in_dim(jnp.sum(p_t, axis=0, keepdims=True), (NUM_SUBLANES, gbq), (0, 1))
        l_cur = alpha * l_cur + l_sub
        m_cur = m_next

        pv_t = _dot_tile(v_sub, p_t.astype(v_sub.dtype), _TN_DIMS)
        acc_cur = alpha[:1, :] * acc_cur + pv_t
      m_scratch_ref[...] = m_cur
      l_scratch_ref[...] = l_cur
      acc_scratch_ref[...] = acc_cur

    @pl.when(j == max_act_q_ref[0] - 1)
    def _write():
      m_fin = m_scratch_ref[...]
      l_fin = l_scratch_ref[...]
      safe_l = jnp.where(l_fin > 0.0, l_fin, 1.0)
      inv_l_row = jnp.where(l_fin[:1, :] > 0.0, 1.0 / safe_l[:1, :], 0.0)
      o_t = (acc_scratch_ref[...] * inv_l_row).astype(o_ref.dtype)
      o_ref[...] = o_t.T
      lse_ref[...] = jnp.where(l_fin > 0.0, m_fin * _LN_2 + jnp.log(safe_l), 0.0)

  def _q_map(bhi, qi, _j, *_):
    return (bhi, qi, 0, 0)

  def _kv_map(bhi, qi, j, kv_r, *_):
    return (bhi, kv_r[lax.div(bhi, jnp.int32(h_kv)), qi, j], 0)

  def _mq_map(bhi, qi, j, kv_r, *_):
    bi = lax.div(bhi, jnp.int32(h_kv))
    return (bi, qi, lax.div(kv_r[bi, qi, j] * jnp.int32(w_per_tile), mask_rows), 0, 0)

  o_out_spec = pl.BlockSpec((None, None, gbq, d), _q_map, pipeline_mode=pl.Buffered(buffer_count=1))
  lse_out_spec = pl.BlockSpec((None, None, NUM_SUBLANES, gbq), _q_map, pipeline_mode=pl.Buffered(buffer_count=1))
  out_shapes = (
      jax.ShapeDtypeStruct((bh, num_q_tiles, gbq, d), q_f.dtype),
      jax.ShapeDtypeStruct((bh, num_q_tiles, NUM_SUBLANES, gbq), jnp.float32),
  )
  o_f, lse_wide = pl.pallas_call(
      _fwd_kernel,
      out_shape=out_shapes,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=4,
          grid=(bh, num_q_tiles, max_act_q[0]),
          in_specs=[
              pl.BlockSpec((None, None, gbq, d), _q_map),
              pl.BlockSpec((None, bkv, d), _kv_map),
              pl.BlockSpec((None, bkv, d), _kv_map),
              pl.BlockSpec((None, None, None, mask_rows, bq), _mq_map),
          ],
          out_specs=(
              o_out_spec,
              lse_out_spec,
          ),
          scratch_shapes=[
              pltpu.VMEM((NUM_SUBLANES, gbq), jnp.float32),
              pltpu.VMEM((NUM_SUBLANES, gbq), jnp.float32),
              pltpu.VMEM((d, gbq), jnp.float32),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          disable_bounds_checks=disable_bounds_checks,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
      ),
      interpret=interpret,
      name=f"qsa_pallas_fwd_gbq{gbq}_bkv{bkv}",
  )(kv_idx_b, counts_q_b, max_act_q, q_offs_b, q_f, k_f, v_f, pmask_q_b)
  o_bgrp = o_f.reshape(b_loc, h_kv, num_q_tiles, gbq, d)
  lse = (
      lse_wide[:, :, 0, :]
      .reshape(b_loc, h_kv, num_q_tiles, g, bq)
      .transpose(0, 1, 3, 2, 4)
      .reshape(b_loc, h_kv * g, num_q_tiles * bq)
  )
  return o_bgrp, lse


def _qsa_bwd_dkv_batched(
    q_bgrp: jax.Array,
    k_bhkd: jax.Array,
    v_bhkd: jax.Array,
    do_bgrp: jax.Array,
    lse_bgrp: jax.Array,
    delta_bgrp: jax.Array,
    pmask_kv_b: jax.Array,
    q_idx_b: jax.Array,
    counts_kv_b: jax.Array,
    max_act_kv: jax.Array,
    q_offs_b: jax.Array,
    *,
    bq: int,
    bkv_dkv: int,
    g: int,
    scale: float,
    interpret: Any,
    disable_bounds_checks: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs fused 5-matmul Splash-style QSA backward `(dQ, dK, dV)`.

  Uses a 3-slot `dq_alias` ring and `512`-row VMEM sub-blocking.
  """
  b_loc, h_kv, num_q_tiles, gbq, d = q_bgrp.shape
  bh = b_loc * h_kv
  s_kv = k_bhkd.shape[2]
  num_kv_tiles = s_kv // bkv_dkv
  bkv_sub = min(bkv_dkv, _BKV_DKV_SUB)
  num_subs = bkv_dkv // bkv_sub
  w_per_tile = bkv_dkv // 128
  mask_rows = max(NUM_SUBLANES, w_per_tile)
  scale_log2 = scale * _LOG2_E
  dq_slots = 3

  q_f = q_bgrp.reshape(bh, num_q_tiles, gbq, d)
  do_f = do_bgrp.reshape(bh, num_q_tiles, gbq, d)
  k_f = k_bhkd.reshape(bh, s_kv, d)
  v_f = v_bhkd.reshape(bh, s_kv, d)
  lse_log2_f = (lse_bgrp * _LOG2_E).reshape(bh, num_q_tiles, gbq)
  delta_f = delta_bgrp.reshape(bh, num_q_tiles, gbq)
  lse_dkv = jnp.broadcast_to(lse_log2_f[:, :, None, :], (bh, num_q_tiles, NUM_SUBLANES, gbq))
  delta_dkv = jnp.broadcast_to(delta_f[:, :, None, :], (bh, num_q_tiles, NUM_SUBLANES, gbq))
  dq_init = jnp.zeros((dq_slots, bh, num_q_tiles, gbq, d), dtype=jnp.float32)

  def _bwd_dkv_kernel(
      q_idx_ref,
      counts_kv_ref,
      max_act_kv_ref,
      q_offs_ref,
      q_ref,
      k_ref,
      v_ref,
      do_ref,
      lse_ref,
      delta_ref,
      mask_kv_ref,
      dq_alias_ref,
      dq_ref,
      dk_ref,
      dv_ref,
      dk_scratch_ref,
      dv_scratch_ref,
  ):
    bhi = pl.program_id(0)
    kv_i = pl.program_id(1)
    j = pl.program_id(2)
    b_i = lax.div(bhi, jnp.int32(h_kv))
    cnt_kv = counts_kv_ref[b_i, kv_i]

    @pl.when(j == 0)
    def _init():
      dk_scratch_ref[...] = jnp.zeros_like(dk_scratch_ref)
      dv_scratch_ref[...] = jnp.zeros_like(dv_scratch_ref)

    @pl.when(j < cnt_kv)
    def _step():
      q_i = q_idx_ref[b_i, kv_i, j]
      q_tok_start = q_offs_ref[b_i, q_i]
      q_val = q_ref[...]
      do_val = do_ref[...]
      lse_row = lse_ref[:1, :]
      delta_row = delta_ref[:1, :]
      dq_acc = dq_alias_ref[...]
      for s_idx in range(num_subs):
        r0 = s_idx * bkv_sub
        r1 = (s_idx + 1) * bkv_sub
        k_sub = k_ref[...] if num_subs == 1 else k_ref[r0:r1, :]
        v_sub = v_ref[...] if num_subs == 1 else v_ref[r0:r1, :]
        valid_1 = _unpack_kv_major_subtile_mask(
            mask_kv_ref,
            q_tok_start,
            kv_i,
            bq=bq,
            bkv_dkv=bkv_dkv,
            sub_idx=s_idx,
            bkv_sub=bkv_sub,
        )
        valid_t = valid_1 if g == 1 else jnp.tile(valid_1, (1, g))
        scores_t_log2 = _dot_tile(k_sub, q_val, _NT_DIMS) * scale_log2
        p_t = jnp.exp2(jnp.where(valid_t, scores_t_log2 - lse_row, _MASK_NEG_INF))

        dv_step = _dot_tile(p_t.astype(do_ref.dtype), do_val, _NN_DIMS)
        dp_t = _dot_tile(v_sub, do_val, _NT_DIMS)
        ds_t_f32 = p_t * (dp_t - delta_row) * scale
        dk_step = _dot_tile(ds_t_f32.astype(q_ref.dtype), q_val, _NN_DIMS)
        dq_step = _dot_tile(ds_t_f32.astype(k_sub.dtype), k_sub, _TN_DIMS)
        dq_acc = dq_acc + dq_step
        if num_subs == 1:
          dv_scratch_ref[...] = dv_scratch_ref[...] + dv_step
          dk_scratch_ref[...] = dk_scratch_ref[...] + dk_step
        else:
          dv_scratch_ref[r0:r1, :] = dv_scratch_ref[r0:r1, :] + dv_step
          dk_scratch_ref[r0:r1, :] = dk_scratch_ref[r0:r1, :] + dk_step
      dq_ref[...] = dq_acc

    @pl.when((cnt_kv == 0) & (j == 0))
    def _noop_empty_kv():
      dq_ref[...] = dq_alias_ref[...]

    @pl.when(j == max_act_kv_ref[0] - 1)
    def _write():
      dk_ref[...] = dk_scratch_ref[...].astype(dk_ref.dtype)
      dv_ref[...] = dv_scratch_ref[...].astype(dv_ref.dtype)

  def _kv_map(bhi, kvi, _j, *_):
    return (bhi, kvi, 0)

  def _q_map(bhi, kvi, j, q_r, *_):
    return (bhi, q_r[lax.div(bhi, jnp.int32(h_kv)), kvi, j], 0, 0)

  def _dq_map(bhi, kvi, j, q_r, *_):
    return (lax.rem(kvi, jnp.int32(dq_slots)), bhi, q_r[lax.div(bhi, jnp.int32(h_kv)), kvi, j], 0, 0)

  def _stat_map(bhi, kvi, j, q_r, *_):
    return (bhi, q_r[lax.div(bhi, jnp.int32(h_kv)), kvi, j], 0, 0)

  def _mkv_map(bhi, kvi, j, q_r, *_):
    bi = lax.div(bhi, jnp.int32(h_kv))
    return (bi, lax.div(kvi * jnp.int32(w_per_tile), mask_rows), q_r[bi, kvi, j], 0, 0)

  dq_spec = pl.BlockSpec((None, None, None, gbq, d), _dq_map)
  dk_out_spec = pl.BlockSpec((None, bkv_dkv, d), _kv_map, pipeline_mode=pl.Buffered(buffer_count=1))
  dv_out_spec = pl.BlockSpec((None, bkv_dkv, d), _kv_map, pipeline_mode=pl.Buffered(buffer_count=1))

  dq_unred, dk_f, dv_f = pl.pallas_call(
      _bwd_dkv_kernel,
      out_shape=(
          jax.ShapeDtypeStruct((dq_slots, bh, num_q_tiles, gbq, d), jnp.float32),
          jax.ShapeDtypeStruct((bh, s_kv, d), k_f.dtype),
          jax.ShapeDtypeStruct((bh, s_kv, d), v_f.dtype),
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=4,
          grid=(bh, num_kv_tiles, max_act_kv[0]),
          in_specs=[
              pl.BlockSpec((None, None, gbq, d), _q_map),
              pl.BlockSpec((None, bkv_dkv, d), _kv_map),
              pl.BlockSpec((None, bkv_dkv, d), _kv_map),
              pl.BlockSpec((None, None, gbq, d), _q_map),
              pl.BlockSpec((None, None, NUM_SUBLANES, gbq), _stat_map),
              pl.BlockSpec((None, None, NUM_SUBLANES, gbq), _stat_map),
              pl.BlockSpec((None, None, None, mask_rows, bq), _mkv_map),
              dq_spec,
          ],
          out_specs=(
              dq_spec,
              dk_out_spec,
              dv_out_spec,
          ),
          scratch_shapes=[
              pltpu.VMEM((bkv_dkv, d), jnp.float32),
              pltpu.VMEM((bkv_dkv, d), jnp.float32),
          ],
      ),
      input_output_aliases={11: 0},
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary", "arbitrary"),
          disable_bounds_checks=disable_bounds_checks,
          vmem_limit_bytes=_VMEM_LIMIT_BYTES,
      ),
      interpret=interpret,
      name=f"qsa_pallas_bwd_dkv_dq_gbq{gbq}_bkv{bkv_dkv}",
  )(q_idx_b, counts_kv_b, max_act_kv, q_offs_b, q_f, k_f, v_f, do_f, lse_dkv, delta_dkv, pmask_kv_b, dq_init)
  dq_f = jnp.sum(dq_unred, axis=0).astype(q_f.dtype)
  return (
      dq_f.reshape(b_loc, h_kv, num_q_tiles, gbq, d),
      dk_f.reshape(b_loc, h_kv, s_kv, d),
      dv_f.reshape(b_loc, h_kv, s_kv, d),
  )


def qsa_pallas_fwd(
    q_in: jax.Array,
    k_full: jax.Array,
    v_full: jax.Array,
    pmask: jax.Array,
    q_token_offset: jax.Array,
    *,
    scale: float,
    interpret: Any = False,
    cp_axis: str | None = None,
    cp_size: int = 1,
    kv_is_bhkd: bool = False,
    bkv: int = _BKV,
    disable_bounds_checks: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """VMEM-fused QSA forward returning `(out [b_loc, s_q_loc, h_q, d], lse [b_loc, h_q, s_q_loc])`."""
  b_loc, s_q_loc, h_q, _ = q_in.shape
  k_bhkd = k_full if kv_is_bhkd else jnp.transpose(k_full, (0, 2, 1, 3))
  v_bhkd = v_full if kv_is_bhkd else jnp.transpose(v_full, (0, 2, 1, 3))
  _, h_kv, s_kv, _ = k_bhkd.shape
  g = h_q // h_kv
  bq_half = _choose_bq(max(1, s_q_loc // 2), g)
  if cp_axis is not None and cp_size >= 2 and s_q_loc % (2 * bq_half) == 0:
    return qsa_pallas_fwd_balanced_cp(
        q_in,
        k_bhkd,
        v_bhkd,
        pmask,
        cp_axis=cp_axis,
        cp_size=cp_size,
        scale=scale,
        interpret=interpret,
        bkv=bkv,
        disable_bounds_checks=disable_bounds_checks,
    )
  bkv_eff = choose_bkv(s_kv, bkv)
  bq = _choose_bq(s_q_loc, g)
  num_q_tiles = s_q_loc // bq
  q_offs_b = _expand_q_tile_offs(q_token_offset, b_loc=b_loc, num_q_tiles=num_q_tiles, bq=bq)
  q_bgrp = _group_q_heads_batched(q_in, h_kv=h_kv, bq=bq)
  kv_idx_b, counts_q_b, max_act_q, pmask_q_b = _batched_q_schedule_and_mask(
      pmask, q_offs_b, bq=bq, bkv=bkv_eff, s_kv=s_kv
  )
  o_bgrp, lse = _qsa_fwd_batched(
      q_bgrp,
      k_bhkd,
      v_bhkd,
      pmask_q_b,
      kv_idx_b,
      counts_q_b,
      max_act_q,
      q_offs_b,
      bq=bq,
      bkv=bkv_eff,
      g=g,
      scale=scale,
      interpret=interpret,
      disable_bounds_checks=disable_bounds_checks,
  )
  return _ungroup_q_heads_batched(o_bgrp, g=g, bq=bq), lse


def qsa_pallas_bwd(
    q_in: jax.Array,
    k_full: jax.Array,
    v_full: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    pmask: jax.Array,
    q_token_offset: jax.Array,
    *,
    scale: float,
    interpret: Any = False,
    cp_axis: str | None = None,
    cp_size: int = 1,
    kv_is_bhkd: bool = False,
    bkv: int = _BKV,
    bkv_dkv: int = _BKV_DKV_DEFAULT,
    disable_bounds_checks: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """VMEM-fused QSA backward returning `(dq, dk_full, dv_full)` (`dk/dv` match `kv_is_bhkd` layout)."""
  b_loc, s_q_loc, h_q, _ = q_in.shape
  k_bhkd = k_full if kv_is_bhkd else jnp.transpose(k_full, (0, 2, 1, 3))
  v_bhkd = v_full if kv_is_bhkd else jnp.transpose(v_full, (0, 2, 1, 3))
  _, h_kv, s_kv, _ = k_bhkd.shape
  g = h_q // h_kv
  bq_half = _choose_bq(max(1, s_q_loc // 2), g)
  if cp_axis is not None and cp_size >= 2 and s_q_loc % (2 * bq_half) == 0:
    dq, dk_bhkd, dv_bhkd = qsa_pallas_bwd_balanced_cp(
        q_in,
        k_bhkd,
        v_bhkd,
        out,
        lse,
        do,
        pmask,
        cp_axis=cp_axis,
        cp_size=cp_size,
        scale=scale,
        interpret=interpret,
        bkv=bkv,
        bkv_dkv=bkv_dkv,
        disable_bounds_checks=disable_bounds_checks,
    )
    if kv_is_bhkd:
      return dq, dk_bhkd, dv_bhkd
    return dq, jnp.transpose(dk_bhkd, (0, 2, 1, 3)), jnp.transpose(dv_bhkd, (0, 2, 1, 3))

  del bkv
  bkv_dkv_eff = choose_bkv(s_kv, bkv_dkv)
  bq = _choose_bq(s_q_loc, g)
  num_q_tiles = s_q_loc // bq
  gbq = g * bq
  q_offs_b = _expand_q_tile_offs(q_token_offset, b_loc=b_loc, num_q_tiles=num_q_tiles, bq=bq)

  q_bgrp = _group_q_heads_batched(q_in, h_kv=h_kv, bq=bq)
  do_bgrp = _group_q_heads_batched(do, h_kv=h_kv, bq=bq)
  out_bgrp = _group_q_heads_batched(out, h_kv=h_kv, bq=bq)
  lse_bgrp = lse.reshape(b_loc, h_kv, g, num_q_tiles, bq).transpose(0, 1, 3, 2, 4).reshape(b_loc, h_kv, num_q_tiles, gbq)
  delta_bgrp = jnp.sum(out_bgrp.astype(jnp.float32) * do_bgrp.astype(jnp.float32), axis=-1)

  q_idx_b, counts_kv_b, max_act_kv, pmask_kv_b = _batched_kv_schedule_and_mask(
      pmask, q_offs_b, bq=bq, bkv_dkv=bkv_dkv_eff, s_kv=s_kv
  )
  dq_bgrp, dk_bhkd, dv_bhkd = _qsa_bwd_dkv_batched(
      q_bgrp,
      k_bhkd,
      v_bhkd,
      do_bgrp,
      lse_bgrp,
      delta_bgrp,
      pmask_kv_b,
      q_idx_b,
      counts_kv_b,
      max_act_kv,
      q_offs_b,
      bq=bq,
      bkv_dkv=bkv_dkv_eff,
      g=g,
      scale=scale,
      interpret=interpret,
      disable_bounds_checks=disable_bounds_checks,
  )
  dq = _ungroup_q_heads_batched(dq_bgrp, g=g, bq=bq)
  if kv_is_bhkd:
    return dq, dk_bhkd, dv_bhkd
  return dq, jnp.transpose(dk_bhkd, (0, 2, 1, 3)), jnp.transpose(dv_bhkd, (0, 2, 1, 3))


def qsa_pallas_fwd_balanced_cp(
    q_in: jax.Array,
    k_bhkd: jax.Array,
    v_bhkd: jax.Array,
    pmask: jax.Array,
    *,
    cp_axis: str,
    cp_size: int,
    scale: float,
    interpret: Any = False,
    bkv: int = _BKV,
    disable_bounds_checks: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Symmetric-pair (`r`, `cp_size - 1 - r`) load-balanced CP QSA forward."""
  b_loc, s_q_loc, h_q, _ = q_in.shape
  _, h_kv, s_kv, _ = k_bhkd.shape
  g = h_q // h_kv
  half_s = s_q_loc // 2
  bq = _choose_bq(half_s, g)
  nq_half = half_s // bq
  bkv_eff = choose_bkv(s_kv, bkv)

  perm = [(i, cp_size - 1 - i) for i in range(cp_size)]
  r = lax.axis_index(cp_axis)
  offs_0_b = _expand_q_tile_offs(r * jnp.int32(s_q_loc), b_loc=b_loc, num_q_tiles=nq_half, bq=bq)
  offs_1_b = _expand_q_tile_offs(
      (jnp.int32(cp_size - 1) - r) * jnp.int32(s_q_loc) + jnp.int32(half_s),
      b_loc=b_loc,
      num_q_tiles=nq_half,
      bq=bq,
  )

  q_0, q_1_loc = q_in[:, :half_s], q_in[:, half_s:]
  m_0, m_1_loc = pmask[:, :half_s], pmask[:, half_s:]
  q_1 = lax.ppermute(q_1_loc, cp_axis, perm)
  m_1 = lax.ppermute(m_1_loc, cp_axis, perm)
  # Complete the sub-millisecond 1-to-1 `ppermute` before launching `q_0` so XLA's
  # live-range minimizer cannot sink `collective-permute-start` (a peer rendezvous)
  # between `q_0` and `q_1`, which would serialize asymmetric `(c_lo, c_hi)` chunks.
  q_0, m_0, q_1, m_1 = lax.optimization_barrier((q_0, m_0, q_1, m_1))

  q0_bgrp = _group_q_heads_batched(q_0, h_kv=h_kv, bq=bq)
  kv_idx_0, cnt_0, max_0, pmq_0 = _batched_q_schedule_and_mask(m_0, offs_0_b, bq=bq, bkv=bkv_eff, s_kv=s_kv)
  o0_bgrp, lse_0 = _qsa_fwd_batched(
      q0_bgrp,
      k_bhkd,
      v_bhkd,
      pmq_0,
      kv_idx_0,
      cnt_0,
      max_0,
      offs_0_b,
      bq=bq,
      bkv=bkv_eff,
      g=g,
      scale=scale,
      interpret=interpret,
      disable_bounds_checks=disable_bounds_checks,
  )

  q1_bgrp = _group_q_heads_batched(q_1, h_kv=h_kv, bq=bq)
  kv_idx_1, cnt_1, max_1, pmq_1 = _batched_q_schedule_and_mask(m_1, offs_1_b, bq=bq, bkv=bkv_eff, s_kv=s_kv)
  o1_bgrp, lse_1_p = _qsa_fwd_batched(
      q1_bgrp,
      k_bhkd,
      v_bhkd,
      pmq_1,
      kv_idx_1,
      cnt_1,
      max_1,
      offs_1_b,
      bq=bq,
      bkv=bkv_eff,
      g=g,
      scale=scale,
      interpret=interpret,
      disable_bounds_checks=disable_bounds_checks,
  )

  out_0 = _ungroup_q_heads_batched(o0_bgrp, g=g, bq=bq)
  out_1_p = _ungroup_q_heads_batched(o1_bgrp, g=g, bq=bq)
  out_0, lse_0, out_1_p, lse_1_p = lax.optimization_barrier((out_0, lse_0, out_1_p, lse_1_p))
  out_1_loc = lax.ppermute(out_1_p, cp_axis, perm)
  lse_1_loc = lax.ppermute(lse_1_p, cp_axis, perm)
  return jnp.concatenate([out_0, out_1_loc], axis=1), jnp.concatenate([lse_0, lse_1_loc], axis=2)


def qsa_pallas_bwd_balanced_cp(
    q_in: jax.Array,
    k_bhkd: jax.Array,
    v_bhkd: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    pmask: jax.Array,
    *,
    cp_axis: str,
    cp_size: int,
    scale: float,
    interpret: Any = False,
    bkv: int = _BKV,
    bkv_dkv: int = _BKV_DKV_DEFAULT,
    disable_bounds_checks: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Symmetric-pair load-balanced CP QSA backward."""
  del bkv
  b_loc, s_q_loc, h_q, _ = q_in.shape
  _, h_kv, s_kv, _ = k_bhkd.shape
  g = h_q // h_kv
  half_s = s_q_loc // 2
  bq = _choose_bq(half_s, g)
  nq_half = half_s // bq
  nq_total = s_q_loc // bq
  gbq = g * bq
  bkv_dkv_eff = choose_bkv(s_kv, bkv_dkv)

  perm = [(i, cp_size - 1 - i) for i in range(cp_size)]
  r = lax.axis_index(cp_axis)
  offs_0_b = _expand_q_tile_offs(r * jnp.int32(s_q_loc), b_loc=b_loc, num_q_tiles=nq_half, bq=bq)
  offs_1_b = _expand_q_tile_offs(
      (jnp.int32(cp_size - 1) - r) * jnp.int32(s_q_loc) + jnp.int32(half_s),
      b_loc=b_loc,
      num_q_tiles=nq_half,
      bq=bq,
  )
  offs_pair_b = jnp.concatenate([offs_0_b, offs_1_b], axis=1)

  q_0, q_1_loc = q_in[:, :half_s], q_in[:, half_s:]
  out_0, out_1_loc = out[:, :half_s], out[:, half_s:]
  do_0, do_1_loc = do[:, :half_s], do[:, half_s:]
  lse_0, lse_1_loc = lse[:, :, :half_s], lse[:, :, half_s:]
  m_0, m_1_loc = pmask[:, :half_s], pmask[:, half_s:]

  packed_1 = lax.ppermute(jnp.stack([q_1_loc, out_1_loc, do_1_loc], axis=0), cp_axis, perm)
  lse_1 = lax.ppermute(lse_1_loc, cp_axis, perm)
  m_1 = lax.ppermute(m_1_loc, cp_axis, perm)
  q_0, out_0, do_0, lse_0, m_0, packed_1, lse_1, m_1 = lax.optimization_barrier(
      (q_0, out_0, do_0, lse_0, m_0, packed_1, lse_1, m_1)
  )
  q_1, out_1, do_1 = packed_1[0], packed_1[1], packed_1[2]

  q0_bgrp = _group_q_heads_batched(q_0, h_kv=h_kv, bq=bq)
  do0_bgrp = _group_q_heads_batched(do_0, h_kv=h_kv, bq=bq)
  out0_bgrp = _group_q_heads_batched(out_0, h_kv=h_kv, bq=bq)
  lse0_bgrp = lse_0.reshape(b_loc, h_kv, g, nq_half, bq).transpose(0, 1, 3, 2, 4).reshape(b_loc, h_kv, nq_half, gbq)
  del0_bgrp = jnp.sum(out0_bgrp.astype(jnp.float32) * do0_bgrp.astype(jnp.float32), axis=-1)

  q1_bgrp = _group_q_heads_batched(q_1, h_kv=h_kv, bq=bq)
  do1_bgrp = _group_q_heads_batched(do_1, h_kv=h_kv, bq=bq)
  out1_bgrp = _group_q_heads_batched(out_1, h_kv=h_kv, bq=bq)
  lse1_bgrp = lse_1.reshape(b_loc, h_kv, g, nq_half, bq).transpose(0, 1, 3, 2, 4).reshape(b_loc, h_kv, nq_half, gbq)
  del1_bgrp = jnp.sum(out1_bgrp.astype(jnp.float32) * do1_bgrp.astype(jnp.float32), axis=-1)

  m_pair = jnp.concatenate([m_0, m_1], axis=1)
  q_idx_b, cnt_kv_b, max_kv, pmkv_pair_b = _batched_kv_schedule_and_mask(
      m_pair, offs_pair_b, bq=bq, bkv_dkv=bkv_dkv_eff, s_kv=s_kv
  )
  q_pair_bgrp = jnp.concatenate([q0_bgrp, q1_bgrp], axis=2)
  do_pair_bgrp = jnp.concatenate([do0_bgrp, do1_bgrp], axis=2)
  lse_pair_bgrp = jnp.concatenate([lse0_bgrp, lse1_bgrp], axis=2)
  del_pair_bgrp = jnp.concatenate([del0_bgrp, del1_bgrp], axis=2)
  assert q_pair_bgrp.shape[2] == nq_total
  dq_pair_bgrp, dk_bhkd, dv_bhkd = _qsa_bwd_dkv_batched(
      q_pair_bgrp,
      k_bhkd,
      v_bhkd,
      do_pair_bgrp,
      lse_pair_bgrp,
      del_pair_bgrp,
      pmkv_pair_b,
      q_idx_b,
      cnt_kv_b,
      max_kv,
      offs_pair_b,
      bq=bq,
      bkv_dkv=bkv_dkv_eff,
      g=g,
      scale=scale,
      interpret=interpret,
      disable_bounds_checks=disable_bounds_checks,
  )
  dq_0 = _ungroup_q_heads_batched(dq_pair_bgrp[:, :, :nq_half], g=g, bq=bq)
  dq_1_p = _ungroup_q_heads_batched(dq_pair_bgrp[:, :, nq_half:], g=g, bq=bq)
  dq_0, dq_1_p = lax.optimization_barrier((dq_0, dq_1_p))
  dq_1_loc = lax.ppermute(dq_1_p, cp_axis, perm)
  return jnp.concatenate([dq_0, dq_1_loc], axis=1), dk_bhkd, dv_bhkd


def pack_qsa_block_mask_32bit_vpu(selected_block_indices: jax.Array, num_words: int) -> jax.Array:
  """Packs `(..., topk)` block indices into `(..., num_words)` `uint32` bitmaps on TensorCore VPU (zero scatter)."""
  orig_shape = selected_block_indices.shape
  if selected_block_indices.size == 0 or num_words <= 0:
    return jnp.zeros((*orig_shape[:-1], max(0, num_words)), dtype=jnp.uint32)
  max_block = num_words * 32
  n_total = math.prod(orig_shape[:-1])
  topk_dim = orig_shape[-1]

  rows_2d = jnp.reshape(jax.lax.stop_gradient(selected_block_indices), (n_total, topk_dim))
  row_chunk = min(512, n_total)
  pad_rows = (row_chunk - (n_total % row_chunk)) % row_chunk
  if pad_rows > 0:
    rows_2d = jnp.pad(rows_2d, ((0, pad_rows), (0, 0)), constant_values=-1)
  n_padded = rows_2d.shape[0]
  num_row_chunks = n_padded // row_chunk
  rows_3d = jnp.reshape(rows_2d, (num_row_chunks, row_chunk, topk_dim))

  def _pack_row_chunk(_: None, chunk_idx: jax.Array) -> tuple[None, jax.Array]:
    # Transpose (row_chunk, topk_dim) -> (topk_dim, row_chunk) so `row_chunk` sits on the
    # 128-lane VPU minor axis and `bitwise_or.reduce` contracts the major axis (`axis=0`)
    # vertically instead of emitting a cross-lane reduction (`select_reduce_fusion`).
    idx_t = jnp.transpose(chunk_idx, (1, 0))
    valid = (idx_t >= 0) & (idx_t < max_block)
    safe_idx = jnp.where(valid, idx_t.astype(jnp.int32), -1)
    word_off = jnp.where(valid, safe_idx >> 5, -1)
    bit_u32 = jnp.where(valid, jnp.uint32(1) << (safe_idx & 31).astype(jnp.uint32), jnp.uint32(0))
    word_parts = []
    for w_start in range(0, num_words, 256):
      w_len = min(256, num_words - w_start)
      w_ids = jnp.arange(w_start, w_start + w_len, dtype=jnp.int32)[None, :, None]
      part_wr = jnp.bitwise_or.reduce(
          jnp.where(word_off[:, None, :] == w_ids, bit_u32[:, None, :], jnp.uint32(0)),
          axis=0,
      )
      word_parts.append(jnp.transpose(part_wr, (1, 0)))
    return None, (word_parts[0] if len(word_parts) == 1 else jnp.concatenate(word_parts, axis=-1))

  if num_row_chunks == 1:
    _, out_2d = _pack_row_chunk(None, rows_3d[0])
  else:
    _, out_3d = jax.lax.scan(_pack_row_chunk, None, rows_3d)
    out_2d = jnp.reshape(out_3d, (n_padded, num_words))
  return jnp.reshape(out_2d[:n_total], (*orig_shape[:-1], num_words))


def pack_qsa_block_mask_32bit_sharded(
    selected_block_indices: jax.Array,
    num_words: int,
    *,
    pad_len: int,
    use_q_seq_shard_map: bool,
    constrain_fn: Callable[..., jax.Array],
    shmap_mesh: Any,
    b_spec: tuple[str, ...] | None,
    length_spec: tuple[str, ...] | None,
    pack_fn: Callable[..., jax.Array],
) -> jax.Array:
  """Packs 32-bit block bitmaps shard-locally along `(batch, length)` when sequence `shard_map` is active."""
  pspec = jax.sharding.PartitionSpec
  if use_q_seq_shard_map and pad_len == 0:
    sbi_sh = constrain_fn(selected_block_indices, b_spec, length_spec, None)
    return jax.shard_map(
        lambda idx_sh: pack_fn(idx_sh, num_words, assume_unique=True),
        mesh=shmap_mesh,
        in_specs=pspec(b_spec, length_spec, None),
        out_specs=pspec(b_spec, length_spec, None),
        check_vma=False,
    )(sbi_sh)
  packed_mask = pack_fn(selected_block_indices, num_words, assume_unique=True)
  if pad_len > 0:
    packed_mask = jnp.pad(packed_mask, ((0, 0), (0, pad_len), (0, 0)))
  return packed_mask


@dataclasses.dataclass(frozen=True)
class QsaPallasPlan:
  """Resolved QSA Pallas eligibility, `shard_map` flags, tile sizes, and CP axis metadata."""

  use_q_seq_shard_map: bool
  length_spec: tuple[str, ...] | None
  use_pallas: bool
  run_in_shard_map: bool
  bkv: int
  bkv_dkv: int
  cp_axis: str | None
  cp_size: int


def plan_qsa_pallas_dispatch(
    *,
    attention_kernel: str,
    shmap_mesh: Any,
    use_sharding: bool,
    unpacked: bool,
    pad_len: int,
    compress_ratio: int,
    batch_size: int,
    s_pad: int,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    tp_spec: tuple[str, ...] | None,
    block_q: int | None,
    b_q: int,
    b_spec: tuple[str, ...] | None,
    mesh: Any,
    length_axes: tuple[str, ...],
    pallas_bkv: int,
    pallas_bkv_dkv: int,
) -> QsaPallasPlan:
  """Determines whether QSA FlashAttention runs the Pallas kernel and inside `shard_map`."""
  pallas_eligible = (
      attention_kernel == "pallas"
      and m3_kernels.is_tpu_mesh(shmap_mesh)
      and unpacked
      and pad_len == 0
      and compress_ratio == 4
      and s_pad >= 128
      and s_pad % 128 == 0
      and head_dim % 128 == 0
      and (num_q_heads % num_kv_heads == 0)
      and tp_spec is None
  )
  q_seq_shards = math.prod(mesh.shape[ax] for ax in length_axes) if length_axes else 1
  min_q_shard_tile = 128 if (pallas_eligible and block_q is None) else b_q
  use_q_seq_shard_map = bool(length_axes) and s_pad % (q_seq_shards * min_q_shard_tile) == 0
  length_spec: tuple[str, ...] | None = length_axes if use_q_seq_shard_map else None

  s_q_loc = s_pad // (q_seq_shards if use_q_seq_shard_map else 1)
  batch_shards = math.prod(mesh.shape[ax] for ax in b_spec) if b_spec is not None else 1
  b_loc = batch_size // batch_shards
  bkv_q = choose_bkv(s_pad, int(pallas_bkv or 0))
  bkv_dkv = choose_bkv(s_pad, int(pallas_bkv_dkv or 0))
  use_pallas = (
      pallas_eligible
      and s_q_loc >= 128
      and s_q_loc % 128 == 0
      and b_loc * (s_q_loc // 128) * (s_pad // min(bkv_q, bkv_dkv)) <= 131072
  )
  cp_shards = q_seq_shards if use_q_seq_shard_map else 1
  if use_pallas:
    m3_kernels.log_kernel_dispatch(
        f"qsa_pallas_sq{s_q_loc}_skv{s_pad}_bkv{bkv_q}_{bkv_dkv}_cp{cp_shards}",
        f"QSA Pallas FlashAttention(s_q_loc={s_q_loc}, s_kv={s_pad}, "
        f"bkv={bkv_q}, bkv_dkv={bkv_dkv}, cp_shards={cp_shards})",
    )
  cp_axis = length_axes[0] if (use_q_seq_shard_map and len(length_axes) == 1 and q_seq_shards >= 2) else None
  return QsaPallasPlan(
      use_q_seq_shard_map=use_q_seq_shard_map,
      length_spec=length_spec,
      use_pallas=use_pallas,
      run_in_shard_map=use_q_seq_shard_map or (use_pallas and use_sharding),
      bkv=bkv_q,
      bkv_dkv=bkv_dkv,
      cp_axis=cp_axis,
      cp_size=q_seq_shards if cp_axis is not None else 1,
  )


def gather_pallas_kv_bhkd(
    k_sh: jax.Array,
    v_sh: jax.Array,
    *,
    use_sharded_kv: bool,
    length_axes: tuple[str, ...],
    q_seq_shards: int,
) -> tuple[jax.Array, jax.Array]:
  """Gathers (when CP-sharded) and transposes `(B, S, H, D)` K/V shards into `(B, H, S_kv, D)`."""
  if not use_sharded_kv:
    return jnp.transpose(k_sh, (0, 2, 1, 3)), jnp.transpose(v_sh, (0, 2, 1, 3))
  b_l, s_l, h_l, d_l = k_sh.shape
  kv_b2hsd = jnp.transpose(jnp.stack([k_sh, v_sh], axis=1), (0, 1, 3, 2, 4))
  kv_ag = jax.lax.all_gather(jnp.reshape(kv_b2hsd, (b_l * 2 * h_l * s_l, d_l)), length_axes, axis=0, tiled=False)
  kv_6d = jnp.reshape(kv_ag, (q_seq_shards, b_l, 2, h_l, s_l, d_l))
  kv_bhksd = jnp.reshape(jnp.transpose(kv_6d, (1, 2, 3, 0, 4, 5)), (b_l, 2, h_l, q_seq_shards * s_l, d_l))
  return kv_bhksd[:, 0], kv_bhksd[:, 1]


def scatter_pallas_dkv_bhkd(
    dk_bhkd: jax.Array,
    dv_bhkd: jax.Array,
    s_l: int,
    *,
    use_sharded_kv: bool,
    length_axes: tuple[str, ...],
    q_seq_shards: int,
) -> tuple[jax.Array, jax.Array]:
  """Transposes and (when CP-sharded) reduce-scatters `(B, H, S_kv, D)` dK/dV into `(B, S_l, H, D)`."""
  if not use_sharded_kv:
    return jnp.transpose(dk_bhkd, (0, 2, 1, 3)), jnp.transpose(dv_bhkd, (0, 2, 1, 3))
  b_l, h_l, _, d_l = dk_bhkd.shape
  dkv_6d = jnp.reshape(jnp.stack([dk_bhkd, dv_bhkd], axis=1), (b_l, 2, h_l, q_seq_shards, s_l, d_l))
  dkv_3d = jnp.reshape(jnp.transpose(dkv_6d, (3, 0, 1, 2, 4, 5)), (q_seq_shards, b_l * 2 * h_l * s_l, d_l))
  dkv_sh = jax.lax.psum_scatter(dkv_3d, length_axes, scatter_dimension=0, tiled=False)
  dkv_b2shd = jnp.transpose(jnp.reshape(dkv_sh, (b_l, 2, h_l, s_l, d_l)), (0, 1, 3, 2, 4))
  return dkv_b2shd[:, 0], dkv_b2shd[:, 1]


def run_qsa_pallas_fwd(
    q_in: jax.Array,
    k_in: jax.Array,
    v_in: jax.Array,
    pmask: jax.Array,
    q_offset: jax.Array,
    *,
    scale: float,
    plan: QsaPallasPlan,
    use_sharded_kv: bool,
    length_axes: tuple[str, ...],
    q_seq_shards: int,
) -> tuple[jax.Array, jax.Array]:
  """Gathers K/V if CP-sharded and invokes `qsa_pallas_fwd` for the resolved `plan`."""
  k_bhkd, v_bhkd = gather_pallas_kv_bhkd(
      k_in, v_in, use_sharded_kv=use_sharded_kv, length_axes=length_axes, q_seq_shards=q_seq_shards
  )
  return qsa_pallas_fwd(
      q_in,
      k_bhkd,
      v_bhkd,
      pmask,
      q_offset,
      scale=scale,
      interpret=False,
      cp_axis=plan.cp_axis,
      cp_size=plan.cp_size,
      kv_is_bhkd=True,
      bkv=plan.bkv,
  )


def run_qsa_pallas_bwd(
    q_in: jax.Array,
    k_in: jax.Array,
    v_in: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    pmask: jax.Array,
    q_offset: jax.Array,
    *,
    scale: float,
    plan: QsaPallasPlan,
    use_sharded_kv: bool,
    length_axes: tuple[str, ...],
    q_seq_shards: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Gathers K/V, invokes `qsa_pallas_bwd`, and scatters dK/dV back to local `(B, S_l, H, D)` shards."""
  k_bhkd, v_bhkd = gather_pallas_kv_bhkd(
      k_in, v_in, use_sharded_kv=use_sharded_kv, length_axes=length_axes, q_seq_shards=q_seq_shards
  )
  dq, dk_bhkd, dv_bhkd = qsa_pallas_bwd(
      q_in,
      k_bhkd,
      v_bhkd,
      out,
      lse,
      do,
      pmask,
      q_offset,
      scale=scale,
      interpret=False,
      cp_axis=plan.cp_axis,
      cp_size=plan.cp_size,
      kv_is_bhkd=True,
      bkv=plan.bkv,
      bkv_dkv=plan.bkv_dkv,
  )
  dk, dv = scatter_pallas_dkv_bhkd(
      dk_bhkd.astype(k_in.dtype),
      dv_bhkd.astype(v_in.dtype),
      q_in.shape[1],
      use_sharded_kv=use_sharded_kv,
      length_axes=length_axes,
      q_seq_shards=q_seq_shards,
  )
  return dq, dk, dv


def qsa_indexer_raw_scores(q_4d: jax.Array, bk_3d: jax.Array) -> jax.Array:
  """Computes `(b, s_q, h, m)` QSA indexer logits with `(s_q * h)` folded on `bfloat16` MXUs."""
  b, s_q, h, d = q_4d.shape
  m = bk_3d.shape[1]
  if q_4d.dtype == jnp.bfloat16 and bk_3d.dtype == jnp.bfloat16:
    q_3d = jnp.reshape(q_4d, (b, s_q * h, d))
    dots = jax.lax.dot_general(
        q_3d,
        bk_3d,
        (((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    return jnp.reshape(dots, (b, s_q, h, m))
  return jnp.einsum("bthd,bmd->bthm", q_4d.astype(jnp.float32), bk_3d.astype(jnp.float32))


def qsa_indexer_relu_sum_scores(q_4d: jax.Array, bk_3d: jax.Array) -> jax.Array:
  """Computes `sum_h relu(q_h @ bk^T)` in `float32` (`(b, s_q, m)`) via one BF16 MXU `dot_general` + epilogue reduce."""
  if q_4d.dtype == jnp.bfloat16 and bk_3d.dtype == jnp.bfloat16:
    dots = jax.lax.dot_general(
        q_4d,
        bk_3d,
        (((3,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
  else:
    dots = jnp.einsum("bthd,bmd->bthm", q_4d.astype(jnp.float32), bk_3d.astype(jnp.float32))
  return jnp.sum(jax.nn.relu(dots), axis=2)


def tiled_qsa_top_k(
    q_rot: jax.Array,
    block_keys: jax.Array,
    block_valid: jax.Array,
    block_seg_ids: jax.Array,
    group_starts: jax.Array,
    segment_ids: jax.Array,
    *,
    compress_ratio: int,
    index_head_dim: int,
    k_top: int,
    block_chunk_size: int,
    q_pos_offset: int | jax.Array = 0,
    approx_topk: bool = False,
    approx_topk_recall: float = 0.87,
) -> tuple[jax.Array, jax.Array]:
  """Computes exact top-k QSA block scores and global block indices by scanning key-block chunks."""
  b, s, h, _ = q_rot.shape
  num_blocks = block_keys.shape[1]
  mc = block_chunk_size
  num_chunks = (num_blocks + mc - 1) // mc
  m_pad = num_chunks * mc
  pad_m = m_pad - num_blocks

  bk_pad, bv_pad, bseg_pad, gstart_pad = block_keys, block_valid, block_seg_ids, group_starts
  if pad_m > 0:
    bk_pad = jnp.pad(bk_pad, ((0, 0), (0, pad_m), (0, 0)))
    bv_pad = jnp.pad(bv_pad, ((0, 0), (0, pad_m)), constant_values=False)
    bseg_pad = jnp.pad(bseg_pad, ((0, 0), (0, pad_m)), constant_values=0)
    gstart_pad = jnp.pad(gstart_pad, ((0, 0), (0, pad_m)), constant_values=0)

  bk_chunks = bk_pad.reshape(b, num_chunks, mc, index_head_dim).transpose(1, 0, 2, 3)
  bv_chunks = bv_pad.reshape(b, num_chunks, mc).transpose(1, 0, 2)
  bseg_chunks = bseg_pad.reshape(b, num_chunks, mc).transpose(1, 0, 2)
  gend_chunks = (gstart_pad + (compress_ratio - 1)).reshape(b, num_chunks, mc).transpose(1, 0, 2)
  qoff_arr = jnp.asarray(q_pos_offset, dtype=jnp.int32)

  q_dtype = q_rot.dtype
  bk_dtype = bk_chunks.dtype
  q_sharding = getattr(jax.typeof(q_rot), "sharding", None)
  bk_sharding = getattr(jax.typeof(bk_chunks), "sharding", None)
  mesh = jax.sharding.get_abstract_mesh()
  is_explicit = not mesh.empty and any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types)

  def _impl(
      q_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      seg_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    # Shard-local zero barriers keep scan-invariant masks tied to dynamic (q_in, bk_in) so
    # outer jax.checkpoint partial_eval cannot hoist [num_chunks, B, S, mc] tensors out of scan.
    unk_zero_bs = jax.lax.optimization_barrier(jnp.sum(q_in[:, :, :1, :1].astype(jnp.int32) * 0, axis=(2, 3)))
    unk_zero_b = jax.lax.optimization_barrier(jnp.sum(bk_in[:1, :, :1, :1].astype(jnp.int32) * 0, axis=(0, 2, 3)))

    sqrt_d = jnp.sqrt(float(index_head_dim))
    q_pos = (qoff_in + jnp.arange(s, dtype=jnp.int32)[None, :] + unk_zero_bs)[:, :, None]
    seg_q = (seg_in + unk_zero_bs)[:, :, None]
    q_nonpad = seg_q != 0
    bv_dyn = bv_in & (unk_zero_b[None, :, None] == 0)
    bseg_dyn = bseg_in + unk_zero_b[None, :, None]
    gend_dyn = gend_in + unk_zero_b[None, :, None]
    in_bounds_chunks = (jnp.arange(m_pad, dtype=jnp.int32) < num_blocks).reshape(num_chunks, mc)
    in_b_dyn = in_bounds_chunks[:, None, :] & (unk_zero_b[None, :, None] == 0)
    chunk_starts = (jnp.arange(num_chunks, dtype=jnp.int32) * mc)[:, None] + unk_zero_b[None, :]

    zero_bs1 = unk_zero_bs[:, :, None]
    init_vals = jnp.broadcast_to(zero_bs1.astype(jnp.float32) + jnp.float32(-jnp.inf), (b, s, k_top))
    init_idx = jnp.broadcast_to(zero_bs1, (b, s, k_top))

    def _scan_body(
        carry: tuple[jax.Array, jax.Array],
        xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
      run_vals, run_idx = carry
      bk_c, bv_c, bseg_c, gend_c, in_b_c, chunk_start = xs

      scores = qsa_indexer_relu_sum_scores(q_in, bk_c) / sqrt_d
      chunk_valid = bv_c[:, None, :] & (bseg_c[:, None, :] == seg_q) & (gend_c[:, None, :] <= q_pos) & q_nonpad
      masked_fill = jnp.where(in_b_c[:, None, :], jnp.float32(-1e9), jnp.float32(-jnp.inf))
      chunk_scores = jnp.where(chunk_valid, scores, masked_fill)

      cand_vals = jnp.concatenate([run_vals, chunk_scores], axis=-1)
      if approx_topk and k_top < cand_vals.shape[-1]:
        next_vals, pick = jax.lax.approx_max_k(cand_vals, k_top, recall_target=approx_topk_recall)
      else:
        next_vals, pick = jax.lax.top_k(cand_vals, k_top)
      from_run = pick < k_top
      picked_run_idx = jnp.take_along_axis(run_idx, jnp.where(from_run, pick, 0), axis=-1)
      next_idx = jnp.where(from_run, picked_run_idx, chunk_start[:, None, None] + (pick - k_top))
      return (next_vals, next_idx), None

    (top_vals, top_indices), _ = jax.lax.scan(
        _scan_body,
        (init_vals, init_idx),
        (bk_in, bv_dyn, bseg_dyn, gend_dyn, in_b_dyn, chunk_starts),
    )
    return top_vals, top_indices

  @jax.custom_vjp
  def _kernel(
      q_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      seg_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    return _impl(q_in, bk_in, bv_in, bseg_in, gend_in, seg_in, qoff_in)

  def _fwd(
      q_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      seg_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[tuple[jax.Array, jax.Array], tuple[()]]:
    return _impl(q_in, bk_in, bv_in, bseg_in, gend_in, seg_in, qoff_in), ()

  def _bwd(
      _res: tuple[()],
      _g: tuple[jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, None, None, None, None, None]:
    dq = (
        jnp.zeros((b, s, h, index_head_dim), dtype=q_dtype, out_sharding=q_sharding)
        if is_explicit and q_sharding is not None
        else jnp.zeros((b, s, h, index_head_dim), dtype=q_dtype)
    )
    dbk = (
        jnp.zeros((num_chunks, b, mc, index_head_dim), dtype=bk_dtype, out_sharding=bk_sharding)
        if is_explicit and bk_sharding is not None
        else jnp.zeros((num_chunks, b, mc, index_head_dim), dtype=bk_dtype)
    )
    return dq, dbk, None, None, None, None, None

  _kernel.defvjp(_fwd, _bwd)
  return _kernel(q_rot, bk_chunks, bv_chunks, bseg_chunks, gend_chunks, segment_ids, qoff_arr)


def query_chunk_qsa_top_k(
    q_rot: jax.Array,
    block_keys: jax.Array,
    block_valid: jax.Array,
    block_seg_ids: jax.Array,
    group_starts: jax.Array,
    segment_ids: jax.Array,
    *,
    compress_ratio: int,
    index_head_dim: int,
    k_top: int,
    q_chunk_size: int,
    q_pos_offset: int | jax.Array = 0,
    approx_topk: bool = False,
    approx_topk_recall: float = 0.87,
) -> tuple[jax.Array, jax.Array]:
  """Scans QSA top-k over query chunks against all `num_blocks` key blocks in one shot (zero `take_along_axis`)."""
  b, s_q, h, _ = q_rot.shape
  num_blocks = block_keys.shape[1]
  qc = max(1, min(s_q, int(q_chunk_size)))
  num_q_chunks = (s_q + qc - 1) // qc
  s_pad = num_q_chunks * qc
  pad_q = s_pad - s_q
  qoff_arr = jnp.asarray(q_pos_offset, dtype=jnp.int32)
  gend = group_starts + (compress_ratio - 1)

  q_pad = jnp.pad(q_rot, ((0, 0), (0, pad_q), (0, 0), (0, 0))) if pad_q > 0 else q_rot
  seg_pad = jnp.pad(segment_ids, ((0, 0), (0, pad_q)), constant_values=0) if pad_q > 0 else segment_ids
  q_chunks = q_pad.reshape(b, num_q_chunks, qc, h, index_head_dim).transpose(1, 0, 2, 3, 4)
  seg_chunks = seg_pad.reshape(b, num_q_chunks, qc).transpose(1, 0, 2)

  q_dtype = q_chunks.dtype
  bk_dtype = block_keys.dtype
  q_sharding = getattr(jax.typeof(q_chunks), "sharding", None)
  bk_sharding = getattr(jax.typeof(block_keys), "sharding", None)
  mesh = jax.sharding.get_abstract_mesh()
  is_explicit = not mesh.empty and any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types)

  def _impl(
      qc_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      segc_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    unk_zero_b = jax.lax.optimization_barrier(jnp.sum(bk_in[:, :1, :1].astype(jnp.int32) * 0, axis=(1, 2)))
    sqrt_d = jnp.sqrt(float(index_head_dim))
    q_chunk_offs = qoff_in + jnp.arange(num_q_chunks, dtype=jnp.int32) * jnp.int32(qc)
    bv_dyn = bv_in & (unk_zero_b[:, None] == 0)
    bseg_dyn = bseg_in + unk_zero_b[:, None]
    gend_dyn = gend_in + unk_zero_b[:, None]

    def _scan_q(
        _: None,
        xs: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, tuple[jax.Array, jax.Array]]:
      q_c, seg_c, c_off = xs
      scores = qsa_indexer_relu_sum_scores(q_c, bk_in) / sqrt_d
      q_pos_c = (c_off + jnp.arange(qc, dtype=jnp.int32))[None, :, None]
      valid_q_block = (
          bv_dyn[:, None, :]
          & (bseg_dyn[:, None, :] == seg_c[:, :, None])
          & (gend_dyn[:, None, :] <= q_pos_c)
          & (seg_c[:, :, None] != 0)
      )
      masked_scores = jnp.where(valid_q_block, scores, jnp.float32(-1e9))
      if approx_topk and k_top < num_blocks:
        c_vals, c_idx = jax.lax.approx_max_k(masked_scores, k_top, recall_target=approx_topk_recall)
      else:
        c_vals, c_idx = jax.lax.top_k(masked_scores, k_top)
      return None, (c_vals, c_idx.astype(jnp.int32))

    _, (vals_c, idx_c) = jax.lax.scan(_scan_q, None, (qc_in, segc_in, q_chunk_offs))
    vals_out = vals_c.transpose(1, 0, 2, 3).reshape(b, s_pad, k_top)
    idx_out = idx_c.transpose(1, 0, 2, 3).reshape(b, s_pad, k_top)
    if pad_q > 0:
      return vals_out[:, :s_q], idx_out[:, :s_q]
    return vals_out, idx_out

  @jax.custom_vjp
  def _kernel(
      qc_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      segc_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    return _impl(qc_in, bk_in, bv_in, bseg_in, gend_in, segc_in, qoff_in)

  def _fwd(
      qc_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      segc_in: jax.Array,
      qoff_in: jax.Array,
  ) -> tuple[tuple[jax.Array, jax.Array], tuple[()]]:
    return _impl(qc_in, bk_in, bv_in, bseg_in, gend_in, segc_in, qoff_in), ()

  def _bwd(
      _res: tuple[()],
      _g: tuple[jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, None, None, None, None, None]:
    dqc = (
        jnp.zeros((num_q_chunks, b, qc, h, index_head_dim), dtype=q_dtype, out_sharding=q_sharding)
        if is_explicit and q_sharding is not None
        else jnp.zeros((num_q_chunks, b, qc, h, index_head_dim), dtype=q_dtype)
    )
    dbk = (
        jnp.zeros((b, num_blocks, index_head_dim), dtype=bk_dtype, out_sharding=bk_sharding)
        if is_explicit and bk_sharding is not None
        else jnp.zeros((b, num_blocks, index_head_dim), dtype=bk_dtype)
    )
    return dqc, dbk, None, None, None, None, None

  _kernel.defvjp(_fwd, _bwd)
  return _kernel(q_chunks, block_keys, block_valid, block_seg_ids, gend, seg_chunks, qoff_arr)


def select_qsa_topk_blocks_local(
    q_in: jax.Array,
    rk_full: jax.Array,
    fc_full: jax.Array,
    fs_full: jax.Array,
    seg_full: jax.Array,
    k_scale: jax.Array,
    q_off: int | jax.Array,
    *,
    k_eps: float,
    compress_ratio: int,
    index_head_dim: int,
    block_topk: int,
    unpacked: bool,
    return_token_mask: bool,
    explicit_chunk: int | None,
    approx_topk: bool,
    approx_topk_recall: float,
    rope_fn: Callable[..., Any],
    doc_start_fn: Callable[[jax.Array], jax.Array],
    precomp_doc_start: jax.Array | None = None,
    zero_centered_k_scale: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
  """Pools micro-block keys and selects top-k document-local block indices for one query shard."""
  b_loc, s_q_loc = q_in.shape[:2]
  s = rk_full.shape[1]
  c = compress_ratio
  num_blocks = max(1, s // c)
  k_top = min(block_topk, num_blocks)

  if unpacked and s >= c:
    doc_start_full: jax.Array | None = None
    group_starts = jnp.broadcast_to((jnp.arange(num_blocks, dtype=jnp.int32) * c)[None, :], (b_loc, num_blocks))
    block_valid = jnp.ones((b_loc, num_blocks), dtype=bool)
    block_seg_ids = jnp.ones((b_loc, num_blocks), dtype=jnp.int32)
    block_keys_raw = rk_full[:, : num_blocks * c, :].reshape(b_loc, num_blocks, c, index_head_dim)
    cos_blk = fc_full[:, : num_blocks * c : c, :]
    sin_blk = fs_full[:, : num_blocks * c : c, :]
  else:
    if precomp_doc_start is not None:
      doc_start_full = precomp_doc_start
    else:
      doc_start_full = jnp.zeros((b_loc, s), dtype=jnp.int32) if unpacked else doc_start_fn(seg_full)
    lpos_full = jnp.arange(s, dtype=jnp.int32)[None, :] - doc_start_full
    end_t = jnp.clip(jnp.arange(s, dtype=jnp.int32) + c - 1, 0, s - 1)
    is_block_start = (
        (seg_full != 0)
        & ((lpos_full % c) == 0)
        & ((jnp.arange(s, dtype=jnp.int32) + c - 1 < s)[None, :])
        & (seg_full[:, end_t] == seg_full)
    )
    group_starts = jax.vmap(lambda m: jnp.nonzero(m, size=num_blocks, fill_value=0)[0])(is_block_start)
    block_valid = jnp.arange(num_blocks, dtype=jnp.int32)[None, :] < jnp.sum(
        is_block_start.astype(jnp.int32), axis=-1, keepdims=True
    )
    block_seg_ids = jnp.take_along_axis(seg_full, group_starts, axis=1)
    block_token_idx = jnp.clip(group_starts[:, :, None] + jnp.arange(c, dtype=jnp.int32)[None, None, :], 0, s - 1)
    block_keys_raw = jax.vmap(lambda k, idx: k[idx])(rk_full, block_token_idx)
    cos_blk = jax.vmap(lambda cb, idx: cb[idx])(fc_full, group_starts)
    sin_blk = jax.vmap(lambda sb, idx: sb[idx])(fs_full, group_starts)

  mean_k = jnp.mean(block_keys_raw.astype(jnp.float32), axis=2).astype(rk_full.dtype).astype(jnp.float32)
  var_k = jnp.mean(jnp.square(mean_k), axis=-1, keepdims=True)
  scale_f32 = 1.0 + k_scale.astype(jnp.float32) if zero_centered_k_scale else k_scale.astype(jnp.float32)
  pooled_keys = (mean_k * jax.lax.rsqrt(var_k + k_eps) * scale_f32).astype(rk_full.dtype)
  res = rope_fn(pooled_keys[:, :, None, :], cos=cos_blk, sin=sin_blk, unsqueeze_dim=2)
  assert isinstance(res, jax.Array)
  block_keys = res.squeeze(2)

  seg_q_loc = (
      jnp.ones((b_loc, s_q_loc), dtype=jnp.int32)
      if unpacked
      else jax.lax.dynamic_slice_in_dim(seg_full, q_off, s_q_loc, axis=1)
  )
  eff_chunk: int | None = None
  q_chunk_sz: int | None = None
  if not return_token_mask:
    if explicit_chunk is not None:
      eff_chunk = explicit_chunk
    elif num_blocks <= 32768:
      if b_loc * s_q_loc * q_in.shape[2] * num_blocks <= 16 * 1024 * 1024:
        eff_chunk = num_blocks
      else:
        # `qc = 128` at 64K (`2 * 128 * 4 * 16384` = 64 MiB) keeps `dot_general + relu + sum(axis=2)` in VMEM.
        q_chunk_sz = max(128, (16 * 1024 * 1024) // max(1, b_loc * q_in.shape[2] * num_blocks))
    else:
      target_elems = 64 * 1024 * 1024  # <= 256 MiB float32 score tile per shard
      eff_chunk = max(block_topk, min(4096, target_elems // max(1, b_loc * s_q_loc)))

  if q_chunk_sz is not None and s_q_loc > q_chunk_sz:
    top_vals, top_indices = query_chunk_qsa_top_k(
        q_in,
        block_keys,
        block_valid,
        block_seg_ids,
        group_starts,
        seg_q_loc,
        compress_ratio=c,
        index_head_dim=index_head_dim,
        k_top=k_top,
        q_chunk_size=q_chunk_sz,
        q_pos_offset=q_off,
        approx_topk=approx_topk,
        approx_topk_recall=approx_topk_recall,
    )
  elif eff_chunk is not None and num_blocks > eff_chunk:
    top_vals, top_indices = tiled_qsa_top_k(
        q_in,
        block_keys,
        block_valid,
        block_seg_ids,
        group_starts,
        seg_q_loc,
        compress_ratio=c,
        index_head_dim=index_head_dim,
        k_top=k_top,
        block_chunk_size=eff_chunk,
        q_pos_offset=q_off,
        approx_topk=approx_topk,
        approx_topk_recall=approx_topk_recall,
    )
  else:
    scores = qsa_indexer_relu_sum_scores(q_in, block_keys) / jnp.sqrt(float(index_head_dim))
    q_pos_vec = (jnp.asarray(q_off, dtype=jnp.int32) + jnp.arange(s_q_loc, dtype=jnp.int32))[None, :, None]
    valid_q_block = (
        block_valid[:, None, :]
        & (block_seg_ids[:, None, :] == seg_q_loc[:, :, None])
        & ((group_starts + c - 1)[:, None, :] <= q_pos_vec)
        & (seg_q_loc[:, :, None] != 0)
    )
    masked_scores = jnp.where(valid_q_block, scores, -1e9)
    if approx_topk and (not return_token_mask) and k_top < num_blocks:
      top_vals, top_indices = jax.lax.approx_max_k(masked_scores, k_top, recall_target=approx_topk_recall)
    else:
      top_vals, top_indices = jax.lax.top_k(masked_scores, k_top)

  if unpacked and s >= c:
    doc_local_idx = top_indices
  else:
    assert doc_start_full is not None
    doc_start_q = jax.lax.dynamic_slice_in_dim(doc_start_full, q_off, s_q_loc, axis=1)
    gathered_starts = jax.vmap(lambda gs, idx: gs[idx])(group_starts, top_indices)
    doc_local_idx = (gathered_starts - doc_start_q[:, :, None]) // c

  sbi = jnp.where(top_vals > -1e8, doc_local_idx, -1).astype(jnp.int32)
  if block_topk > k_top:
    sbi = jnp.pad(sbi, ((0, 0), (0, 0), (0, block_topk - k_top)), constant_values=-1)
  return sbi, doc_start_full


def select_qsa_topk_blocks_sharded(
    q_rot: jax.Array,
    raw_keys: jax.Array,
    full_cos: jax.Array,
    full_sin: jax.Array,
    segment_ids: jax.Array,
    k_scale: jax.Array,
    *,
    k_eps: float,
    compress_ratio: int,
    index_head_dim: int,
    block_topk: int,
    unpacked: bool,
    return_token_mask: bool,
    doc_start: jax.Array | None,
    block_chunk_size: int | None,
    approx_topk: bool,
    approx_topk_recall: float,
    sharding: Sharding | None,
    rope_fn: Callable[..., Any],
    doc_start_fn: Callable[[jax.Array], jax.Array],
    zero_centered_k_scale: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
  """Selects top-k QSA block indices, using CP `shard_map` + key `all_gather` when sequence-sharded."""
  b, s = q_rot.shape[:2]
  local_kw: dict[str, Any] = {
      "k_eps": k_eps,
      "compress_ratio": compress_ratio,
      "index_head_dim": index_head_dim,
      "block_topk": block_topk,
      "unpacked": unpacked,
      "return_token_mask": return_token_mask,
      "explicit_chunk": block_chunk_size,
      "approx_topk": bool(approx_topk),
      "approx_topk_recall": float(approx_topk_recall),
      "rope_fn": rope_fn,
      "doc_start_fn": doc_start_fn,
      "zero_centered_k_scale": zero_centered_k_scale,
  }
  mesh, concrete_mesh, use_sharding = m3_kernels.resolve_auto_mesh(probe=q_rot)
  length_axes = (
      m3_kernels.active_activation_mesh_axes(sharding, "length") if (use_sharding and not return_token_mask) else ()
  )
  q_seq_shards = math.prod(mesh.shape[ax] for ax in length_axes) if length_axes else 1
  if not return_token_mask and q_seq_shards > 1 and (s % q_seq_shards == 0):
    batch_axes = m3_kernels.active_activation_mesh_axes(sharding, "batch")
    batch_shards = math.prod(mesh.shape[ax] for ax in batch_axes) if batch_axes else 1
    b_spec = batch_axes if (batch_axes and b % batch_shards == 0) else None
    shmap_mesh = concrete_mesh if concrete_mesh is not None else mesh
    pspec = jax.sharding.PartitionSpec
    cos_sh_ok = full_cos.shape[1] == s and full_sin.shape[1] == s
    cos_len_spec = length_axes if cos_sh_ok else None

    def _cp_select(
        q_sh: jax.Array,
        rk_sh: jax.Array,
        fc_sh: jax.Array,
        fs_sh: jax.Array,
        seg_sh: jax.Array,
        ks_rep: jax.Array,
    ) -> jax.Array:
      q_shard_idx = jnp.int32(0)
      for ax in length_axes:
        q_shard_idx = q_shard_idx * int(mesh.shape[ax]) + jax.lax.axis_index(ax)
      q_off = q_shard_idx * jnp.int32(s // q_seq_shards)
      rk_full = jax.lax.all_gather(rk_sh, length_axes, axis=1, tiled=True)
      fc_full = jax.lax.all_gather(fc_sh, length_axes, axis=1, tiled=True) if cos_sh_ok else fc_sh
      fs_full = jax.lax.all_gather(fs_sh, length_axes, axis=1, tiled=True) if cos_sh_ok else fs_sh
      seg_full = (
          jnp.ones((q_sh.shape[0], s), dtype=jnp.int32)
          if unpacked
          else jax.lax.all_gather(seg_sh, length_axes, axis=1, tiled=True)
      )
      sbi_loc, _ = select_qsa_topk_blocks_local(q_sh, rk_full, fc_full, fs_full, seg_full, ks_rep, q_off, **local_kw)
      return sbi_loc

    selected_block_indices = jax.shard_map(
        _cp_select,
        mesh=shmap_mesh,
        in_specs=(
            pspec(b_spec, length_axes, None, None),
            pspec(b_spec, length_axes, None),
            pspec(b_spec, cos_len_spec, None),
            pspec(b_spec, cos_len_spec, None),
            pspec(b_spec, length_axes),
            pspec(None),
        ),
        out_specs=pspec(b_spec, length_axes, None),
        check_vma=False,
    )(q_rot, raw_keys, full_cos, full_sin, segment_ids, k_scale)
    return jax.lax.stop_gradient(selected_block_indices), None

  pre_ds = jax.lax.stop_gradient(doc_start.astype(jnp.int32)) if doc_start is not None else None
  selected_block_indices, doc_start_opt = select_qsa_topk_blocks_local(
      q_rot, raw_keys, full_cos, full_sin, segment_ids, k_scale, 0, precomp_doc_start=pre_ds, **local_kw
  )
  return jax.lax.stop_gradient(selected_block_indices), doc_start_opt
