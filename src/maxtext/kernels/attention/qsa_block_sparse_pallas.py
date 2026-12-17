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

"""Pallas Mosaic TPU kernels for Qwen3.8 QSA block-sparse FlashAttention.

Implements tiled block-sparse attention for Qwen3.8 QSA using a packed 32-bit
token bitmap with SMEM empty-tile skipping:
  - Query heads within each KV group are stacked (`g_chunk * b_q` rows) so
    Q@K^T and P@V matmuls saturate the TPU MXU.
  - When full K/V/dK/dV per KV head fit within the TPU VMEM budget, K and V
    stay resident across the query-tile grid and a single-pass fused backward
    computes dQ, dK, and dV together.
  - Longer sequences automatically fall back to split dQ and dKV streaming
    Pallas kernels.
  - Optional output_gate fusion folds `attn_out * sigmoid(gate)` into the
    forward epilogue and backward prologue inside VMEM.
"""

import functools
import math
from typing import Any

import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from maxtext.kernels.attention import qsa_bitmap_utils as qbu

LANES = qbu.LANES
SUBLANES = qbu.SUBLANES
_NEG_INF = -1e30
_LOG2E = 1.4426950408889634


def _dot(a: jax.Array, b: jax.Array, ca: int, cb: int, precision: Any) -> jax.Array:
  return jax.lax.dot_general(
      a,
      b,
      (((ca,), (cb,)), ((), ())),
      precision=precision,
      preferred_element_type=jnp.float32,
  )


def _qsa_fwd_resident_kernel(
    active_kv_idx_ref,
    active_kv_cnt_ref,
    q_tile_off_ref,
    q_ref,        # (num_g_chunks, g_chunk * b_q, d)
    k_full_ref,   # (num_kv_tiles, b_kv, d)
    v_full_ref,   # (num_kv_tiles, b_kv, d)
    bm_row_ref,   # (num_kv_tiles, 8, b_kv)
    gate_ref,     # (num_g_chunks, g_chunk * b_q, d) or None
    seg_q_ref,    # (b_q, lane_width) or None
    tail_q_ref,   # (b_q, lane_width) or None
    seg_k_ref,    # (num_kv_tiles, 8, b_kv) or None
    lpos_k_ref,   # (num_kv_tiles, 8, b_kv) or None
    out_ref,      # (num_g_chunks, g_chunk * b_q, d)  (gated if fused, else attn_out)
    lse_ref,      # (num_g_chunks, g_chunk * b_q, lane_width)
    o_scr,        # (num_g_chunks, g_chunk * b_q, d) f32
    m_scr,        # (num_g_chunks, g_chunk * b_q, lane_width) f32
    l_scr,        # (num_g_chunks, g_chunk * b_q, lane_width) f32
    *,
    num_kv_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale_log2: float,
    unpacked: bool,
    fuse_gate: bool,
    prec: Any,
):
  """Forward block-sparse FlashAttention kernel with VMEM-resident K and V."""
  del num_kv_tiles
  b_i = pl.program_id(0)
  q_i = pl.program_id(2)
  q_tile_global = q_i + q_tile_off_ref[0]
  m_rows = g_chunk * b_q
  d = q_ref.shape[-1]

  o_scr[...] = jnp.zeros_like(o_scr)
  m_scr[...] = jnp.full(m_scr.shape, _NEG_INF, dtype=jnp.float32)
  l_scr[...] = jnp.zeros_like(l_scr)

  seg_q_val = None if unpacked else seg_q_ref[...]
  tail_q_val = None if unpacked else tail_q_ref[...]

  def _kv_body(pos, _):
    kv_i = active_kv_idx_ref[b_i, q_i, pos]
    valid_mask = qbu.compute_tile_mask(
        bm_row_ref[kv_i],
        seg_q_val,
        tail_q_val,
        None if unpacked else seg_k_ref[kv_i],
        None if unpacked else lpos_k_ref[kv_i],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_full_ref[kv_i]
    v_tile = v_full_ref[kv_i]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      scores = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      scores = jnp.where(mask_c, scores, _NEG_INF)
      m_prev = m_scr[c_i]
      l_prev = l_scr[c_i]
      m_ij = jnp.broadcast_to(jnp.max(scores, axis=-1, keepdims=True), (m_rows, lane_width))
      m_new = jnp.maximum(m_prev, m_ij)
      alpha = jnp.exp2(m_prev - m_new)
      m_new_kv = qbu.tile_row_lanes(m_new, b_kv)
      p = jnp.exp2(jnp.where(mask_c, scores - m_new_kv, _NEG_INF))
      p_sum = jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (m_rows, lane_width))
      l_new = l_prev * alpha + p_sum
      pv = _dot(p.astype(v_tile.dtype), v_tile, 1, 0, prec)
      o_scr[c_i] = o_scr[c_i] * qbu.tile_row_lanes(alpha, d) + pv
      m_scr[c_i] = m_new
      l_scr[c_i] = l_new
    return None

  jax.lax.fori_loop(0, active_kv_cnt_ref[b_i, q_i], _kv_body, None)

  for c_i in range(num_g_chunks):
    l_fin = jnp.maximum(l_scr[c_i], 1e-12)
    attn_c = (o_scr[c_i] / qbu.tile_row_lanes(l_fin, d)).astype(out_ref.dtype)
    lse_ref[c_i] = m_scr[c_i] + jnp.log2(l_fin)
    if fuse_gate:
      g_val = gate_ref[c_i].astype(jnp.float32)
      out_ref[c_i] = (attn_c.astype(jnp.float32) * jax.nn.sigmoid(g_val)).astype(out_ref.dtype)
    else:
      out_ref[c_i] = attn_c


# =================================================================================================
# TPU7x Single-Pass Fused Backward Kernel (K, V, dK, dV resident in VMEM; 5 MXU matmuls instead of 7)
# =================================================================================================


def _qsa_bwd_fused_resident_kernel(
    active_kv_idx_ref,
    active_kv_cnt_ref,
    q_tile_off_ref,
    q_ref,         # (num_g_chunks, m_rows, d)
    out_ref,       # (num_g_chunks, m_rows, d) gated out if fuse_gate else raw attn_out
    do_ref,        # (num_g_chunks, m_rows, d) d_gated if fuse_gate else d_attn
    gate_ref,      # (num_g_chunks, m_rows, d) or None
    k_full_ref,    # (num_kv_tiles, b_kv, d)
    v_full_ref,    # (num_kv_tiles, b_kv, d)
    lse_ref,       # (num_g_chunks, m_rows, lane_width)
    bm_row_ref,    # (num_kv_tiles, 8, b_kv)
    seg_q_ref,     # (b_q, lane_width) or None
    tail_q_ref,    # (b_q, lane_width) or None
    seg_k_ref,     # (num_kv_tiles, 8, b_kv) or None
    lpos_k_ref,    # (num_kv_tiles, 8, b_kv) or None
    dq_ref,        # (num_g_chunks, m_rows, d)
    dk_ref,        # (num_kv_tiles, b_kv, d) f32 (Buffered(1) in-place accumulator; no duplicate dk_scr)
    dv_ref,        # (num_kv_tiles, b_kv, d) f32 (Buffered(1) in-place accumulator; no duplicate dv_scr)
    dgate_ref,     # (num_g_chunks, m_rows, d) or None
    dq_scr,        # (num_g_chunks, m_rows, d) f32
    do_scr,        # (num_g_chunks, m_rows, d) act_dtype
    delta_scr,     # (num_g_chunks, m_rows, lane_width) f32
    *,
    num_q_tiles: int,
    num_kv_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale: float,
    scale_log2: float,
    unpacked: bool,
    fuse_gate: bool,
    prec: Any,
):
  """Single-pass fused backward kernel computing dQ, dK, dV (and optional dGate) with resident K/V."""
  b_i = pl.program_id(0)
  q_i = pl.program_id(2)
  q_tile_global = q_i + q_tile_off_ref[0]
  m_rows = g_chunk * b_q
  d_dim = k_full_ref.shape[-1]

  @pl.when(q_i == 0)
  def _init_dkv():
    z_kv = jnp.zeros((b_kv, d_dim), dtype=dk_ref.dtype)
    for kv_j in range(num_kv_tiles):
      dk_ref[kv_j] = z_kv
      dv_ref[kv_j] = z_kv

  z_q = jnp.zeros((m_rows, d_dim), dtype=dq_scr.dtype)
  for c_i in range(num_g_chunks):
    dq_scr[c_i] = z_q

  # Fused prologue: out_c = attn * s_g when fuse_gate, so:
  #   delta = sum(attn * (dgated * s_g)) == sum(out_c * dgated)
  #   dgate = dgated * attn * s_g * (1 - s_g) == dgated * out_c * (1 - s_g)
  for c_i in range(num_g_chunks):
    out_c = out_ref[c_i].astype(jnp.float32)
    if fuse_gate:
      dgated_c = do_ref[c_i].astype(jnp.float32)
      s_g = jax.nn.sigmoid(gate_ref[c_i].astype(jnp.float32))
      do_c_f32 = dgated_c * s_g
      dgate_ref[c_i] = (dgated_c * out_c * (1.0 - s_g)).astype(dgate_ref.dtype)
      do_scr[c_i] = do_c_f32.astype(do_scr.dtype)
      delta_c = jnp.sum(out_c * dgated_c, axis=-1, keepdims=True)
    else:
      do_c_f32 = do_ref[c_i].astype(jnp.float32)
      do_scr[c_i] = do_ref[c_i]
      delta_c = jnp.sum(out_c * do_c_f32, axis=-1, keepdims=True)
    delta_scr[c_i] = jnp.broadcast_to(delta_c, (m_rows, lane_width))

  seg_q_val = None if unpacked else seg_q_ref[...]
  tail_q_val = None if unpacked else tail_q_ref[...]

  def _kv_body(pos, _):
    kv_i = active_kv_idx_ref[b_i, q_i, pos]
    valid_mask = qbu.compute_tile_mask(
        bm_row_ref[kv_i],
        seg_q_val,
        tail_q_val,
        None if unpacked else seg_k_ref[kv_i],
        None if unpacked else lpos_k_ref[kv_i],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_full_ref[kv_i]
    v_tile = v_full_ref[kv_i]
    dk_tile = dk_ref[kv_i]
    dv_tile = dv_ref[kv_i]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      do_c = do_scr[c_i]
      scores_log2 = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      lse_kv = qbu.tile_row_lanes(lse_ref[c_i], b_kv)
      delta_kv = qbu.tile_row_lanes(delta_scr[c_i], b_kv)
      p = jnp.exp2(jnp.where(mask_c, scores_log2 - lse_kv, _NEG_INF))
      dv_tile = dv_tile + _dot(p.astype(do_c.dtype), do_c, 0, 0, prec)
      dp = _dot(do_c, v_tile, 1, 1, prec)
      ds_cast = (p * (dp - delta_kv)).astype(q_c.dtype)
      dq_scr[c_i] = dq_scr[c_i] + _dot(ds_cast, k_tile, 1, 0, prec)
      dk_tile = dk_tile + _dot(ds_cast, q_c, 0, 0, prec)
    dk_ref[kv_i] = dk_tile
    dv_ref[kv_i] = dv_tile
    return None

  jax.lax.fori_loop(0, active_kv_cnt_ref[b_i, q_i], _kv_body, None)

  # Hoisted scale (exact power of 2 when head_dim is a power of 4, e.g. D=256 -> 2^-4).
  for c_i in range(num_g_chunks):
    dq_ref[c_i] = (dq_scr[c_i] * scale).astype(dq_ref.dtype)

  @pl.when(q_i == num_q_tiles - 1)
  def _finalize_dk():
    for kv_j in range(num_kv_tiles):
      dk_ref[kv_j] = dk_ref[kv_j] * scale


# =================================================================================================
# Streaming Fallback Kernels (for ultra-long sequences where K/V/dK/dV exceed VMEM budget)
# =================================================================================================


def _qsa_fwd_streaming_kernel(
    nonempty_ref,
    next_kv_ref,
    q_tile_off_ref,
    q_ref,
    k_ref,
    v_ref,
    bm_ref,
    gate_ref,
    seg_q_ref,
    tail_q_ref,
    seg_k_ref,
    lpos_k_ref,
    out_ref,
    lse_ref,
    o_scr,
    m_scr,
    l_scr,
    *,
    num_kv_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale_log2: float,
    unpacked: bool,
    fuse_gate: bool,
    prec: Any,
):
  """Streaming forward block-sparse FlashAttention kernel for long sequences."""
  del next_kv_ref
  b_i = pl.program_id(0)
  q_i = pl.program_id(2)
  kv_i = pl.program_id(3)
  m_rows = g_chunk * b_q
  d = q_ref.shape[-1]

  @pl.when(kv_i == 0)
  def _init():
    o_scr[...] = jnp.zeros_like(o_scr)
    m_scr[...] = jnp.full(m_scr.shape, _NEG_INF, dtype=jnp.float32)
    l_scr[...] = jnp.zeros_like(l_scr)

  @pl.when(nonempty_ref[b_i, q_i, kv_i] != 0)
  def _body():
    q_tile_global = q_i + q_tile_off_ref[0]
    valid_mask = qbu.compute_tile_mask(
        bm_ref[...],
        None if unpacked else seg_q_ref[...],
        None if unpacked else tail_q_ref[...],
        None if unpacked else seg_k_ref[...],
        None if unpacked else lpos_k_ref[...],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_ref[...]
    v_tile = v_ref[...]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      scores = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      scores = jnp.where(mask_c, scores, _NEG_INF)
      m_prev = m_scr[c_i]
      l_prev = l_scr[c_i]
      m_ij = jnp.broadcast_to(jnp.max(scores, axis=-1, keepdims=True), (m_rows, lane_width))
      m_new = jnp.maximum(m_prev, m_ij)
      alpha = jnp.exp2(m_prev - m_new)
      m_new_kv = qbu.tile_row_lanes(m_new, b_kv)
      p = jnp.where(mask_c, jnp.exp2(jnp.where(mask_c, scores - m_new_kv, _NEG_INF)), 0.0)
      p_sum = jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (m_rows, lane_width))
      l_new = l_prev * alpha + p_sum
      pv = _dot(p.astype(v_tile.dtype), v_tile, 1, 0, prec)
      o_scr[c_i] = o_scr[c_i] * qbu.tile_row_lanes(alpha, d) + pv
      m_scr[c_i] = m_new
      l_scr[c_i] = l_new

  @pl.when(kv_i == num_kv_tiles - 1)
  def _finalize():
    for c_i in range(num_g_chunks):
      l_fin = jnp.maximum(l_scr[c_i], 1e-12)
      attn_c = (o_scr[c_i] / qbu.tile_row_lanes(l_fin, d)).astype(out_ref.dtype)
      lse_ref[c_i] = m_scr[c_i] + jnp.log2(l_fin)
      if fuse_gate:
        g_val = gate_ref[c_i].astype(jnp.float32)
        out_ref[c_i] = (attn_c.astype(jnp.float32) * jax.nn.sigmoid(g_val)).astype(out_ref.dtype)
      else:
        out_ref[c_i] = attn_c


def _qsa_bwd_dq_streaming_kernel(
    nonempty_ref,
    next_kv_ref,
    q_tile_off_ref,
    q_ref,
    do_ref,
    k_ref,
    v_ref,
    lse_ref,
    delta_ref,
    bm_ref,
    seg_q_ref,
    tail_q_ref,
    seg_k_ref,
    lpos_k_ref,
    dq_ref,
    dq_scr,
    *,
    num_kv_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    compress_ratio: int,
    scale: float,
    scale_log2: float,
    unpacked: bool,
    prec: Any,
):
  """Streaming backward kernel computing dQ over KV tiles."""
  del next_kv_ref
  b_i = pl.program_id(0)
  q_i = pl.program_id(2)
  kv_i = pl.program_id(3)

  @pl.when(kv_i == 0)
  def _init():
    dq_scr[...] = jnp.zeros_like(dq_scr)

  @pl.when(nonempty_ref[b_i, q_i, kv_i] != 0)
  def _body():
    q_tile_global = q_i + q_tile_off_ref[0]
    valid_mask = qbu.compute_tile_mask(
        bm_ref[...],
        None if unpacked else seg_q_ref[...],
        None if unpacked else tail_q_ref[...],
        None if unpacked else seg_k_ref[...],
        None if unpacked else lpos_k_ref[...],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_ref[...]
    v_tile = v_ref[...]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      do_c = do_ref[c_i]
      scores_log2 = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      scores_log2 = jnp.where(mask_c, scores_log2, _NEG_INF)
      lse_kv = qbu.tile_row_lanes(lse_ref[c_i], b_kv)
      delta_kv = qbu.tile_row_lanes(delta_ref[c_i], b_kv)
      p = jnp.where(mask_c, jnp.exp2(jnp.where(mask_c, scores_log2 - lse_kv, _NEG_INF)), 0.0)
      dp = _dot(do_c, v_tile, 1, 1, prec)
      ds = p * (dp - delta_kv) * scale
      dq_scr[c_i] = dq_scr[c_i] + _dot(ds.astype(k_tile.dtype), k_tile, 1, 0, prec)

  @pl.when(kv_i == num_kv_tiles - 1)
  def _finalize():
    dq_ref[...] = dq_scr[...].astype(dq_ref.dtype)


def _qsa_bwd_dkv_streaming_kernel(
    nonempty_t_ref,
    next_q_ref,
    q_tile_off_ref,
    q_ref,
    do_ref,
    k_ref,
    v_ref,
    lse_ref,
    delta_ref,
    bm_ref,
    seg_q_ref,
    tail_q_ref,
    seg_k_ref,
    lpos_k_ref,
    dk_ref,
    dv_ref,
    dk_scr,
    dv_scr,
    *,
    num_q_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    compress_ratio: int,
    scale: float,
    scale_log2: float,
    unpacked: bool,
    prec: Any,
):
  """Streaming backward kernel accumulating dK and dV over query tiles."""
  del next_q_ref
  b_i = pl.program_id(0)
  kv_i = pl.program_id(2)
  q_i = pl.program_id(3)

  @pl.when(q_i == 0)
  def _init():
    dk_scr[...] = jnp.zeros_like(dk_scr)
    dv_scr[...] = jnp.zeros_like(dv_scr)

  @pl.when(nonempty_t_ref[b_i, kv_i, q_i] != 0)
  def _body():
    q_tile_global = q_i + q_tile_off_ref[0]
    valid_mask = qbu.compute_tile_mask(
        bm_ref[...],
        None if unpacked else seg_q_ref[...],
        None if unpacked else tail_q_ref[...],
        None if unpacked else seg_k_ref[...],
        None if unpacked else lpos_k_ref[...],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_ref[...]
    v_tile = v_ref[...]
    dk_acc = dk_scr[...]
    dv_acc = dv_scr[...]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      do_c = do_ref[c_i]
      scores_log2 = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      scores_log2 = jnp.where(mask_c, scores_log2, _NEG_INF)
      lse_kv = qbu.tile_row_lanes(lse_ref[c_i], b_kv)
      delta_kv = qbu.tile_row_lanes(delta_ref[c_i], b_kv)
      p = jnp.where(mask_c, jnp.exp2(jnp.where(mask_c, scores_log2 - lse_kv, _NEG_INF)), 0.0)
      dv_acc = dv_acc + _dot(p.astype(do_c.dtype), do_c, 0, 0, prec)
      dp = _dot(do_c, v_tile, 1, 1, prec)
      ds = p * (dp - delta_kv) * scale
      dk_acc = dk_acc + _dot(ds.astype(q_c.dtype), q_c, 0, 0, prec)
    dk_scr[...] = dk_acc
    dv_scr[...] = dv_acc

  @pl.when(q_i == num_q_tiles - 1)
  def _finalize():
    dk_ref[...] = dk_scr[...]
    dv_ref[...] = dv_scr[...]


# =================================================================================================
# Local Launch Wrappers
# =================================================================================================


def _to_q_chunks(
    arr_bshd: jax.Array, *, num_q_tiles: int, b_q: int, h_kv: int, num_g_chunks: int, g_chunk: int
) -> jax.Array:
  """Reshapes `(B, S_q, H_q, D)` -> `(B, H_kv, num_q_tiles, num_g_chunks, g_chunk * b_q, D)`."""
  b_loc, _, _, d = arr_bshd.shape
  return (
      arr_bshd.reshape(b_loc, num_q_tiles, b_q, h_kv, num_g_chunks, g_chunk, d)
      .transpose(0, 3, 1, 4, 5, 2, 6)
      .reshape(b_loc, h_kv, num_q_tiles, num_g_chunks, g_chunk * b_q, d)
  )


def _from_q_chunks(arr_chunks: jax.Array, *, b_loc: int, s_q: int, h_q: int, b_q: int, g_chunk: int) -> jax.Array:
  """Reshapes `(B, H_kv, num_q_tiles, num_g_chunks, g_chunk * b_q, D)` -> `(B, S_q, H_q, D)`."""
  _, h_kv, num_q_tiles, num_g_chunks, _, d = arr_chunks.shape
  return (
      arr_chunks.reshape(b_loc, h_kv, num_q_tiles, num_g_chunks, g_chunk, b_q, d)
      .transpose(0, 2, 5, 1, 3, 4, 6)
      .reshape(b_loc, s_q, h_q, d)
  )


def _use_resident_kv_path(
    s_kv: int,
    d: int,
    dtype: Any,
    *,
    b_q: int = 64,
    b_kv: int = 256,
    g_chunk: int = 1,
    has_gate: bool = False,
    unpacked: bool = True,
    resident_kv: bool | None = None,
) -> bool:
  """Returns True when resident K/V/dK/dV plus non-KV working VMEM buffers fit within budget."""
  if resident_kv is not None:
    return resident_kv
  act_bytes = jnp.dtype(dtype).itemsize
  # Single-buffered K (act) + V (act) + dK (f32) + dV (f32) for one (b, h_kv).
  kv_bytes = s_kv * d * (2 * act_bytes + 8)
  # Double-buffered Q-tile operands in fused resident backward (q, out, do, dq [, gate, dgate]).
  m_rows = g_chunk * b_q
  q_operand_count = 6 if has_gate else 4
  q_operand_bytes = 2 * q_operand_count * m_rows * d * act_bytes
  # f32 dQ accumulator + working score/prob/dP/dS scratch tiles.
  scratch_bytes = m_rows * d * 4 + 4 * m_rows * b_kv * 4
  # Double-buffered LSE + packed token bitmap buffers.
  aux_bytes = 2 * m_rows * 4 + 2 * SUBLANES * s_kv * 4
  if not unpacked:
    aux_bytes += 2 * (2 * b_q * LANES * 4 + 2 * SUBLANES * s_kv * 4)
  vmem_limit, _ = qbu.get_vmem_budget_bytes()
  return (kv_bytes + q_operand_bytes + scratch_bytes + aux_bytes) <= int(vmem_limit * 0.85)


def _pallas_fwd_local(
    q_c: jax.Array,
    k_t: jax.Array,
    v_t: jax.Array,
    q_bm_t: jax.Array,
    tile_nonempty: jax.Array,
    gate_c: jax.Array | None,
    seg_q_b: jax.Array | None,
    tail_q_b: jax.Array | None,
    seg_k_t: jax.Array | None,
    lpos_k_t: jax.Array | None,
    q_tile_offset: jax.Array,
    *,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale: float,
    unpacked: bool,
    resident_kv: bool,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs forward Pallas kernel. Returns `(out_c, raw_attn_c, lse_compact)`."""
  b_loc, h_kv, num_q_tiles, num_g_chunks, m_rows, d = q_c.shape
  num_kv_tiles = k_t.shape[2]
  q_tile_off_arr = jnp.asarray([q_tile_offset], dtype=jnp.int32).reshape(1)
  prec = jax.lax.Precision.HIGHEST if q_c.dtype == jnp.float32 else None
  fuse_gate = gate_c is not None

  if resident_kv:
    in_specs: list[Any] = [
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        qbu.single_buffered_spec(
            (None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret
        ),
        qbu.single_buffered_spec(
            (None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret
        ),
        pl.BlockSpec((None, None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, qi, 0, 0, 0)),
        (
            pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0))
            if fuse_gate
            else None
        ),
    ]
    if unpacked:
      in_specs.extend([None, None, None, None])
    else:
      in_specs.extend([
          pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, *_: (b, qi, 0)),
          pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, *_: (b, qi, 0)),
          qbu.single_buffered_spec(
              (None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, 0, 0, 0), interpret=interpret
          ),
          qbu.single_buffered_spec(
              (None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, 0, 0, 0), interpret=interpret
          ),
      ])

    active_kv_idx, active_kv_cnt = qbu.build_active_kv_list(tile_nonempty)
    out_specs: list[Any] = [
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
    ]
    out_shape: list[Any] = [
        jax.ShapeDtypeStruct(q_c.shape, q_c.dtype),
        jax.ShapeDtypeStruct((b_loc, h_kv, num_q_tiles, num_g_chunks, m_rows, lane_width), jnp.float32),
    ]
    scratch_shapes = [
        pltpu.VMEM((num_g_chunks, m_rows, d), jnp.float32),
        pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
        pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
    ]
    out_c, lse_lanes = pl.pallas_call(
        functools.partial(
            _qsa_fwd_resident_kernel,
            num_kv_tiles=num_kv_tiles,
            num_g_chunks=num_g_chunks,
            g_chunk=g_chunk,
            b_q=b_q,
            b_kv=b_kv,
            lane_width=lane_width,
            compress_ratio=compress_ratio,
            scale_log2=scale * _LOG2E,
            unpacked=unpacked,
            fuse_gate=fuse_gate,
            prec=prec,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(b_loc, h_kv, num_q_tiles),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            vmem_limit_bytes=qbu.get_vmem_budget_bytes()[0],
        ),
        interpret=interpret,
        name="qsa_block_sparse_fwd_resident",
    )(active_kv_idx, active_kv_cnt, q_tile_off_arr, q_c, k_t, v_t, q_bm_t, gate_c, seg_q_b, tail_q_b, seg_k_t, lpos_k_t)
    return out_c, lse_lanes[..., 0]

  # Streaming fallback (S_kv > VMEM budget)
  next_kv = qbu.build_next_active_index(tile_nonempty)
  in_specs = [
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, h, nkv[b, qi, kvi], 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, h, nkv[b, qi, kvi], 0, 0)),
      pl.BlockSpec(
          (None, None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, qi, nkv[b, qi, kvi], 0, 0)
      ),
      (
          pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0))
          if fuse_gate
          else None
      ),
  ]
  if unpacked:
    in_specs.extend([None, None, None, None])
  else:
    in_specs.extend([
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, kvi, *_: (b, qi, 0)),
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, kvi, *_: (b, qi, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, nkv[b, qi, kvi], 0, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, nkv[b, qi, kvi], 0, 0)),
    ])
  out_specs = [
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
  ]
  out_shape = [
      jax.ShapeDtypeStruct(q_c.shape, q_c.dtype),
      jax.ShapeDtypeStruct((b_loc, h_kv, num_q_tiles, num_g_chunks, m_rows, lane_width), jnp.float32),
  ]
  scratch_shapes = [
      pltpu.VMEM((num_g_chunks, m_rows, d), jnp.float32),
      pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
      pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
  ]
  out_c, lse_lanes = pl.pallas_call(
      functools.partial(
          _qsa_fwd_streaming_kernel,
          num_kv_tiles=num_kv_tiles,
          num_g_chunks=num_g_chunks,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          lane_width=lane_width,
          compress_ratio=compress_ratio,
          scale_log2=scale * _LOG2E,
          unpacked=unpacked,
          fuse_gate=fuse_gate,
          prec=prec,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          grid=(b_loc, h_kv, num_q_tiles, num_kv_tiles),
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=scratch_shapes,
      ),
      out_shape=out_shape,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=qbu.get_vmem_budget_bytes()[0],
      ),
      interpret=interpret,
      name="qsa_block_sparse_fwd_streaming",
  )(tile_nonempty, next_kv, q_tile_off_arr, q_c, k_t, v_t, q_bm_t, gate_c, seg_q_b, tail_q_b, seg_k_t, lpos_k_t)
  return out_c, lse_lanes[..., 0]


def _pallas_bwd_local(
    q_c: jax.Array,
    k_t: jax.Array,
    v_t: jax.Array,
    attn_c: jax.Array,
    lse_compact: jax.Array,
    do_c: jax.Array,
    gate_c: jax.Array | None,
    q_bm_t: jax.Array,
    tile_nonempty: jax.Array,
    seg_q_b: jax.Array | None,
    tail_q_b: jax.Array | None,
    seg_k_t: jax.Array | None,
    lpos_k_t: jax.Array | None,
    q_tile_offset: jax.Array,
    *,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale: float,
    unpacked: bool,
    resident_kv: bool,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  """Runs backward Pallas kernel (single-pass fused when resident_kv else split dQ+dKV)."""
  b_loc, h_kv, num_q_tiles, num_g_chunks, m_rows, d = q_c.shape
  num_kv_tiles = k_t.shape[2]
  prec = jax.lax.Precision.HIGHEST if q_c.dtype == jnp.float32 else None
  q_tile_off_arr = jnp.asarray([q_tile_offset], dtype=jnp.int32).reshape(1)
  lse = jnp.broadcast_to(lse_compact[..., None], (*lse_compact.shape, lane_width))
  fuse_gate = gate_c is not None

  if resident_kv:
    in_specs: list[Any] = [
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        (
            pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0))
            if fuse_gate
            else None
        ),
        qbu.single_buffered_spec(
            (None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret
        ),
        qbu.single_buffered_spec(
            (None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret
        ),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, qi, 0, 0, 0)),
    ]
    if unpacked:
      in_specs.extend([None, None, None, None])
    else:
      in_specs.extend([
          pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, *_: (b, qi, 0)),
          pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, *_: (b, qi, 0)),
          qbu.single_buffered_spec(
              (None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, 0, 0, 0), interpret=interpret
          ),
          qbu.single_buffered_spec(
              (None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, 0, 0, 0), interpret=interpret
          ),
      ])

    out_specs: list[Any] = [
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        qbu.single_buffered_spec(
            (None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret
        ),
        qbu.single_buffered_spec(
            (None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret
        ),
        (
            pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0))
            if fuse_gate
            else None
        ),
    ]
    out_shape: list[Any] = [
        jax.ShapeDtypeStruct(q_c.shape, q_c.dtype),
        jax.ShapeDtypeStruct(k_t.shape, jnp.float32),
        jax.ShapeDtypeStruct(v_t.shape, jnp.float32),
        jax.ShapeDtypeStruct(gate_c.shape, gate_c.dtype) if fuse_gate else None,
    ]
    active_kv_idx, active_kv_cnt = qbu.build_active_kv_list(tile_nonempty)
    scratch_shapes = [
        pltpu.VMEM((num_g_chunks, m_rows, d), jnp.float32),
        pltpu.VMEM((num_g_chunks, m_rows, d), do_c.dtype),
        pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
    ]
    dq_c, dk_t, dv_t, dgate_c = pl.pallas_call(
        functools.partial(
            _qsa_bwd_fused_resident_kernel,
            num_q_tiles=num_q_tiles,
            num_kv_tiles=num_kv_tiles,
            num_g_chunks=num_g_chunks,
            g_chunk=g_chunk,
            b_q=b_q,
            b_kv=b_kv,
            lane_width=lane_width,
            compress_ratio=compress_ratio,
            scale=scale,
            scale_log2=scale * _LOG2E,
            unpacked=unpacked,
            fuse_gate=fuse_gate,
            prec=prec,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(b_loc, h_kv, num_q_tiles),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=qbu.get_vmem_budget_bytes()[0],
        ),
        interpret=interpret,
        name="qsa_block_sparse_bwd_fused",
    )(
        active_kv_idx, active_kv_cnt, q_tile_off_arr, q_c, attn_c, do_c, gate_c,
        k_t, v_t, lse, q_bm_t, seg_q_b, tail_q_b, seg_k_t, lpos_k_t,
    )
    return dq_c, dk_t, dv_t, dgate_c

  # Streaming fallback: optional gate backward + delta outside, then split dQ and dKV kernels.
  if fuse_gate:
    assert gate_c is not None
    s_g = jax.nn.sigmoid(gate_c.astype(jnp.float32))
    dgated_f = do_c.astype(jnp.float32)
    out_f = attn_c.astype(jnp.float32)
    d_attn_c = (dgated_f * s_g).astype(do_c.dtype)
    dgate_c = (dgated_f * out_f * (1.0 - s_g)).astype(gate_c.dtype)
    delta_c = jnp.sum(out_f * dgated_f, axis=-1)
  else:
    d_attn_c = do_c
    dgate_c = None
    delta_c = jnp.sum(attn_c.astype(jnp.float32) * d_attn_c.astype(jnp.float32), axis=-1)
  delta = jnp.broadcast_to(delta_c[..., None], (*delta_c.shape, lane_width))

  next_kv = qbu.build_next_active_index(tile_nonempty)
  dq_in_specs: list[Any] = [
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, h, nkv[b, qi, kvi], 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, h, nkv[b, qi, kvi], 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec(
          (None, None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, qi, nkv[b, qi, kvi], 0, 0)
      ),
  ]
  if unpacked:
    dq_in_specs.extend([None, None, None, None])
  else:
    dq_in_specs.extend([
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, kvi, *_: (b, qi, 0)),
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, kvi, *_: (b, qi, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, nkv[b, qi, kvi], 0, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, nkv[b, qi, kvi], 0, 0)),
    ])

  dq_c = pl.pallas_call(
      functools.partial(
          _qsa_bwd_dq_streaming_kernel,
          num_kv_tiles=num_kv_tiles,
          num_g_chunks=num_g_chunks,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          compress_ratio=compress_ratio,
          scale=scale,
          scale_log2=scale * _LOG2E,
          unpacked=unpacked,
          prec=prec,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          grid=(b_loc, h_kv, num_q_tiles, num_kv_tiles),
          in_specs=dq_in_specs,
          out_specs=pl.BlockSpec(
              (None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)
          ),
          scratch_shapes=[pltpu.VMEM((num_g_chunks, m_rows, d), jnp.float32)],
      ),
      out_shape=jax.ShapeDtypeStruct(q_c.shape, q_c.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=qbu.get_vmem_budget_bytes()[0],
      ),
      interpret=interpret,
      name="qsa_block_sparse_bwd_dq_streaming",
  )(
      tile_nonempty, next_kv, q_tile_off_arr, q_c, d_attn_c, k_t, v_t, lse,
      delta, q_bm_t, seg_q_b, tail_q_b, seg_k_t, lpos_k_t,
  )

  nonempty_t = tile_nonempty.swapaxes(1, 2)
  next_q = qbu.build_next_active_index(nonempty_t)
  dkv_in_specs: list[Any] = [
      pl.BlockSpec(
          (None, None, None, num_g_chunks, m_rows, d),
          lambda b, h, kvi, qi, _ne, nq, _qo: (b, h, nq[b, kvi, qi], 0, 0, 0),
      ),
      pl.BlockSpec(
          (None, None, None, num_g_chunks, m_rows, d),
          lambda b, h, kvi, qi, _ne, nq, _qo: (b, h, nq[b, kvi, qi], 0, 0, 0),
      ),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, kvi, qi, *_: (b, h, kvi, 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, kvi, qi, *_: (b, h, kvi, 0, 0)),
      pl.BlockSpec(
          (None, None, None, num_g_chunks, m_rows, lane_width),
          lambda b, h, kvi, qi, _ne, nq, _qo: (b, h, nq[b, kvi, qi], 0, 0, 0),
      ),
      pl.BlockSpec(
          (None, None, None, num_g_chunks, m_rows, lane_width),
          lambda b, h, kvi, qi, _ne, nq, _qo: (b, h, nq[b, kvi, qi], 0, 0, 0),
      ),
      pl.BlockSpec(
          (None, None, None, SUBLANES, b_kv), lambda b, h, kvi, qi, _ne, nq, _qo: (b, nq[b, kvi, qi], kvi, 0, 0)
      ),
  ]
  if unpacked:
    dkv_in_specs.extend([None, None, None, None])
  else:
    dkv_in_specs.extend([
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, kvi, qi, _ne, nq, _qo: (b, nq[b, kvi, qi], 0)),
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, kvi, qi, _ne, nq, _qo: (b, nq[b, kvi, qi], 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, kvi, qi, *_: (b, kvi, 0, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, kvi, qi, *_: (b, kvi, 0, 0)),
    ])

  dk_t, dv_t = pl.pallas_call(
      functools.partial(
          _qsa_bwd_dkv_streaming_kernel,
          num_q_tiles=num_q_tiles,
          num_g_chunks=num_g_chunks,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          compress_ratio=compress_ratio,
          scale=scale,
          scale_log2=scale * _LOG2E,
          unpacked=unpacked,
          prec=prec,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          grid=(b_loc, h_kv, num_kv_tiles, num_q_tiles),
          in_specs=dkv_in_specs,
          out_specs=[
              pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, kvi, qi, *_: (b, h, kvi, 0, 0)),
              pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, kvi, qi, *_: (b, h, kvi, 0, 0)),
          ],
          scratch_shapes=[
              pltpu.VMEM((b_kv, d), jnp.float32),
              pltpu.VMEM((b_kv, d), jnp.float32),
          ],
      ),
      out_shape=[
          jax.ShapeDtypeStruct(k_t.shape, jnp.float32),
          jax.ShapeDtypeStruct(v_t.shape, jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=qbu.get_vmem_budget_bytes()[0],
      ),
      interpret=interpret,
      name="qsa_block_sparse_bwd_dkv_streaming",
  )(nonempty_t, next_q, q_tile_off_arr, q_c, d_attn_c, k_t, v_t, lse, delta, q_bm_t, seg_q_b, tail_q_b, seg_k_t, lpos_k_t)
  return dq_c, dk_t, dv_t, dgate_c


def flash_block_sparse_attention_pallas(
    query_states: jax.Array,
    key_states: jax.Array,
    value_states: jax.Array,
    selected_block_indices: jax.Array,
    *,
    compress_ratio: int,
    attention_mask: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    doc_start: jax.Array | None = None,
    output_gate: jax.Array | None = None,
    precomputed_bitmap: tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array] | None] | None = None,
    block_q: int | None = None,
    block_kv: int | None = None,
    mesh_sharding: qbu.QsaMeshSharding | None = None,
    kv_sharded_on_length: bool = False,
    resident_kv: bool | None = None,
    interpret: bool | None = None,
) -> jax.Array:
  """Runs QSA block-sparse FlashAttention via TPU7x-optimized Pallas kernels.

  When `output_gate` (`(B, S, H_q * D)` or `(B, S, H_q, D)`) is provided, fuses
  `attn_output * sigmoid(output_gate)` into the forward epilogue and backward
  prologue inside VMEM, eliminating an extra HBM roundtrip and kernel launch.
  """
  b, s, h_q, d = query_states.shape
  c = compress_ratio
  scale = 1.0 / math.sqrt(float(d))

  interpret = qbu.resolve_pallas_interpret(interpret)

  if not interpret and d % LANES != 0:
    raise ValueError(f"QSA Pallas kernel requires head_dim % {LANES} == 0 on TPU, got head_dim={d}.")

  def_bq, def_bkv = qbu.default_qsa_block_sizes(s, d, interpret=interpret)
  b_q = def_bq if block_q is None else int(block_q)
  b_kv = def_bkv if block_kv is None else int(block_kv)
  if b_q < SUBLANES or b_q > 32 * SUBLANES or b_q % SUBLANES != 0:
    raise ValueError(f"QSA Pallas kernel requires 8 <= block_q <= 256 and block_q % 8 == 0, got block_q={b_q}.")
  if not interpret and b_kv % LANES != 0:
    raise ValueError(f"QSA Pallas kernel requires block_kv % {LANES} == 0 on TPU, got block_kv={b_kv}.")
  if interpret and b_kv % 8 != 0:
    raise ValueError(f"QSA Pallas kernel requires block_kv % 8 == 0, got block_kv={b_kv}.")

  tile_lcm = math.lcm(b_q, b_kv, 32)
  pad_len = (tile_lcm - s % tile_lcm) % tile_lcm
  s_pad = s + pad_len
  num_blocks = max(1, s // c)

  unpacked = (segment_ids is None and attention_mask is None) and (pad_len == 0)
  if segment_ids is None and attention_mask is None:
    seg = jnp.ones((b, s), dtype=jnp.int32)
    doc_start_arr = jnp.zeros((b, s), dtype=jnp.int32)
    local_pos = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
  else:
    seg = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
    if attention_mask is not None:
      seg = jnp.where(attention_mask != 0, seg, 0)
    if doc_start is None:
      doc_start_arr = qbu.compute_qsa_doc_start(seg)
    else:
      doc_start_arr = doc_start.astype(jnp.int32)
    local_pos = jnp.arange(s, dtype=jnp.int32)[None, :] - doc_start_arr

  use_precomputed = precomputed_bitmap is not None
  if use_precomputed:
    if pad_len != 0:
      raise ValueError(
          f"precomputed_bitmap requires sequence length s={s} divisible by lcm(b_q={b_q}, b_kv={b_kv}, 32)="
          f"{tile_lcm} (got pad_len={pad_len})."
      )
    pre_bm_blk, pre_packed_meta = precomputed_bitmap
    expected_bm_shape = (b, s // b_q, SUBLANES, num_blocks)
    expected_dtype = qbu.compact_qsa_bitmap_dtype(b_q)
    if pre_bm_blk.shape != expected_bm_shape or pre_bm_blk.dtype != expected_dtype:
      raise ValueError(
          f"precomputed_bitmap mismatch: got shape={pre_bm_blk.shape}, dtype={pre_bm_blk.dtype}; "
          f"expected shape={expected_bm_shape}, dtype={expected_dtype}."
      )
    if not unpacked and pre_packed_meta is None:
      raise ValueError("precomputed_bitmap requires packed_block_meta when segment_ids or attention_mask is set.")
    packed_block_mask = None
  else:
    pre_bm_blk = None
    pre_packed_meta = None
    num_block_words = max(1, (num_blocks + 31) // 32)
    packed_block_mask = qbu.pack_qsa_block_mask_32bit(selected_block_indices, num_block_words)

  q, k, v = query_states, key_states, value_states
  gate_4d = output_gate.reshape(b, s, h_q, d) if output_gate is not None else None
  if pad_len > 0:
    q = jnp.pad(q, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    k = jnp.pad(k, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    v = jnp.pad(v, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    if gate_4d is not None:
      gate_4d = jnp.pad(gate_4d, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    assert packed_block_mask is not None
    packed_block_mask = jnp.pad(packed_block_mask, ((0, 0), (0, pad_len), (0, 0)))
    seg = jnp.pad(seg, ((0, 0), (0, pad_len)), constant_values=0)
    doc_start_arr = jnp.pad(doc_start_arr, ((0, 0), (0, pad_len)), constant_values=0)
    local_pos = jnp.pad(local_pos, ((0, 0), (0, pad_len)), constant_values=0)

  use_sharding = mesh_sharding is not None and mesh_sharding.active
  mesh = mesh_sharding.mesh if use_sharding and mesh_sharding is not None else jax.sharding.get_abstract_mesh()
  b_spec = mesh_sharding.batch_axes if use_sharding and mesh_sharding is not None else None

  head_axes = mesh_sharding.head_axes if use_sharding and mesh_sharding is not None else ()
  head_shards = math.prod(mesh.shape[ax] for ax in head_axes) if head_axes else 1
  h_kv_total = k.shape[2]
  tp_spec: tuple[str, ...] | None = None
  if head_axes and h_q % head_shards == 0:
    if h_kv_total % head_shards == 0:
      tp_spec = head_axes
    elif head_shards % h_kv_total == 0:
      rep = head_shards // h_kv_total
      k = jnp.repeat(k, rep, axis=2)
      v = jnp.repeat(v, rep, axis=2)
      tp_spec = head_axes

  length_axes = mesh_sharding.length_axes if use_sharding and mesh_sharding is not None else ()
  q_seq_shards = math.prod(mesh.shape[ax] for ax in length_axes) if length_axes else 1
  use_q_seq_shard_map = bool(length_axes) and s_pad % (q_seq_shards * b_q) == 0
  length_spec: tuple[str, ...] | None = length_axes if use_q_seq_shard_map else None
  shmap_mesh = mesh_sharding.shmap_mesh if use_sharding and mesh_sharding is not None else mesh

  use_sharded_kv = kv_sharded_on_length and use_q_seq_shard_map and pad_len == 0
  kv_seq_spec: tuple[str, ...] | None = length_spec if use_sharded_kv else None
  seq_axis_name: Any = length_axes[0] if len(length_axes) == 1 else length_axes

  def _constrain_outer(x: jax.Array, *axes: tuple[str, ...] | None) -> jax.Array:
    if not use_sharding or mesh_sharding is None or (b_spec is None and tp_spec is None and length_spec is None):
      return x
    return mesh_sharding.constrain(x, jax.sharding.PartitionSpec(*axes))

  q = _constrain_outer(q, b_spec, length_spec, tp_spec, None)
  k = _constrain_outer(k, b_spec, kv_seq_spec, tp_spec, None)
  v = _constrain_outer(v, b_spec, kv_seq_spec, tp_spec, None)
  if gate_4d is not None:
    gate_4d = _constrain_outer(gate_4d, b_spec, length_spec, tp_spec, None)
  if use_precomputed:
    assert pre_bm_blk is not None
    pre_bm_blk = checkpoint_name(_constrain_outer(pre_bm_blk, b_spec, length_spec, None, None), "qsa_packed_mask")
    if pre_packed_meta is not None:
      pre_packed_meta = tuple(_constrain_outer(arr, b_spec, None) for arr in pre_packed_meta)
  else:
    assert packed_block_mask is not None
    packed_block_mask = checkpoint_name(_constrain_outer(packed_block_mask, b_spec, length_spec, None), "qsa_packed_mask")
  seg_q = _constrain_outer(seg, b_spec, length_spec)
  doc_start_q = _constrain_outer(doc_start_arr, b_spec, length_spec)
  local_pos_q = _constrain_outer(local_pos, b_spec, length_spec)
  seg_k = _constrain_outer(seg, b_spec, None)
  local_pos_k = _constrain_outer(local_pos, b_spec, None)
  if not unpacked:
    local_pos_q = checkpoint_name(local_pos_q, "qsa_local_pos")
    local_pos_k = checkpoint_name(local_pos_k, "qsa_local_pos")

  lane_width = LANES if not interpret else min(LANES, b_kv)
  has_gate = gate_4d is not None

  def _q_tile_offset(num_q_tiles: int) -> jax.Array:
    if not use_q_seq_shard_map:
      return jnp.int32(0)
    q_shard_idx = jnp.int32(0)
    for ax in length_axes:
      q_shard_idx = q_shard_idx * int(mesh.shape[ax]) + jax.lax.axis_index(ax)
    return q_shard_idx * jnp.int32(num_q_tiles)

  def _run_local(
      q_in: jax.Array,
      k_in: jax.Array,
      v_in: jax.Array,
      gate_in: jax.Array | None,
      pbm_in: jax.Array | None,
      pre_bm_in: jax.Array | None,
      pre_meta_in: tuple[jax.Array, jax.Array, jax.Array] | None,
      seg_q_in: jax.Array,
      ds_q_in: jax.Array,
      lpos_q_in: jax.Array,
      seg_k_in: jax.Array,
      lpos_k_in: jax.Array,
  ) -> jax.Array:
    @jax.custom_vjp
    def _op(q_a, k_a, v_a, g_a, pbm_a, pre_bm_a, pre_meta_a, sq_a, dsq_a, lpq_a, sk_a, lpk_a):
      out, _ = _op_fwd(q_a, k_a, v_a, g_a, pbm_a, pre_bm_a, pre_meta_a, sq_a, dsq_a, lpq_a, sk_a, lpk_a)
      return out

    def _op_fwd(q_a, k_a, v_a, g_a, pbm_a, pre_bm_a, pre_meta_a, sq_a, dsq_a, lpq_a, sk_a, lpk_a):
      k_full = jax.lax.all_gather(k_a, axis_name=seq_axis_name, axis=1, tiled=True) if use_sharded_kv else k_a
      v_full = jax.lax.all_gather(v_a, axis_name=seq_axis_name, axis=1, tiled=True) if use_sharded_kv else v_a
      b_loc, s_q_loc, h_q_loc, _ = q_a.shape
      _, s_kv_loc, h_kv_loc, _ = k_full.shape
      g_loc = h_q_loc // h_kv_loc
      num_q_tiles = s_q_loc // b_q
      num_kv_tiles = s_kv_loc // b_kv
      g_chunk = qbu.pick_g_chunk(g_loc, b_q)
      num_g_chunks = g_loc // g_chunk
      q_tile_off = _q_tile_offset(num_q_tiles)
      use_res = _use_resident_kv_path(
          s_kv_loc,
          d,
          q_a.dtype,
          b_q=b_q,
          b_kv=b_kv,
          g_chunk=g_chunk,
          has_gate=has_gate,
          unpacked=unpacked,
          resident_kv=resident_kv,
      )

      q_c = _to_q_chunks(q_a, num_q_tiles=num_q_tiles, b_q=b_q, h_kv=h_kv_loc, num_g_chunks=num_g_chunks, g_chunk=g_chunk)
      gate_c = (
          _to_q_chunks(g_a, num_q_tiles=num_q_tiles, b_q=b_q, h_kv=h_kv_loc, num_g_chunks=num_g_chunks, g_chunk=g_chunk)
          if has_gate
          else None
      )
      k_t = k_full.transpose(0, 2, 1, 3).reshape(b_loc, h_kv_loc, num_kv_tiles, b_kv, d)
      v_t = v_full.transpose(0, 2, 1, 3).reshape(b_loc, h_kv_loc, num_kv_tiles, b_kv, d)
      if use_precomputed:
        assert pre_bm_a is not None
        q_bm_t, tile_ne = qbu.expand_compact_block_bitmap_to_token_tiles(
            pre_bm_a,
            pre_meta_a,
            s=s_kv_loc,
            compress_ratio=c,
            b_q=b_q,
            b_kv=b_kv,
            q_tile_offset=q_tile_off,
            unpacked=unpacked,
        )
      else:
        assert pbm_a is not None
        q_bm, tile_ne = qbu.build_qsa_token_bitmap(
            pbm_a,
            None if unpacked else dsq_a,
            compress_ratio=c,
            s_kv_pad=s_kv_loc,
            b_q=b_q,
            b_kv=b_kv,
            q_tile_offset=q_tile_off,
            unpacked=unpacked,
        )
        # (B, num_q_tiles, num_kv_tiles, 8, b_kv) -> kv_i is a non-minor leading axis.
        q_bm_t = q_bm.reshape(b_loc, num_q_tiles, SUBLANES, num_kv_tiles, b_kv).transpose(0, 1, 3, 2, 4)
      if unpacked:
        seg_q_b = tail_q_b = seg_k_t = lpos_k_t = None
      else:
        tail_start_q = ((lpq_a + 1) // c) * c
        seg_q_b = qbu.broadcast_q_meta(sq_a, lane_width)
        tail_q_b = qbu.broadcast_q_meta(tail_start_q, lane_width)
        seg_k_t = qbu.broadcast_k_meta(sk_a).reshape(b_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 2, 1, 3)
        lpos_k_t = qbu.broadcast_k_meta(lpk_a).reshape(b_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 2, 1, 3)

      out_c, lse_compact = _pallas_fwd_local(
          q_c,
          k_t,
          v_t,
          q_bm_t,
          tile_ne,
          gate_c,
          seg_q_b,
          tail_q_b,
          seg_k_t,
          lpos_k_t,
          q_tile_off,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          lane_width=lane_width,
          compress_ratio=c,
          scale=scale,
          unpacked=unpacked,
          resident_kv=use_res,
          interpret=interpret,
      )
      out = _from_q_chunks(out_c, b_loc=b_loc, s_q=s_q_loc, h_q=h_q_loc, b_q=b_q, g_chunk=g_chunk)
      # Save compact block-level bitmap (S^2/32 bytes) instead of expanded q_bm_t (S^2/2 bytes) in VJP residuals.
      k_saved = k_a if use_sharded_kv else k_t
      v_saved = v_a if use_sharded_kv else v_t
      return out, (
          q_c,
          k_saved,
          v_saved,
          gate_c,
          pbm_a,
          pre_bm_a,
          pre_meta_a,
          dsq_a,
          sq_a,
          lpq_a,
          sk_a,
          lpk_a,
          out_c,
          lse_compact,
      )

    def _op_bwd(res, do):
      (
          q_c,
          k_saved,
          v_saved,
          gate_c,
          pbm_a,
          pre_bm_a,
          pre_meta_a,
          dsq_a,
          sq_a,
          lpq_a,
          sk_a,
          lpk_a,
          out_c,
          lse_compact,
      ) = res
      b_loc, s_q_loc, h_q_loc, _ = do.shape
      if use_sharded_kv:
        k_full = jax.lax.all_gather(k_saved, axis_name=seq_axis_name, axis=1, tiled=True)
        v_full = jax.lax.all_gather(v_saved, axis_name=seq_axis_name, axis=1, tiled=True)
        _, s_kv_loc, h_kv_loc, _ = k_full.shape
        num_kv_tiles = s_kv_loc // b_kv
        k_t = k_full.transpose(0, 2, 1, 3).reshape(b_loc, h_kv_loc, num_kv_tiles, b_kv, d)
        v_t = v_full.transpose(0, 2, 1, 3).reshape(b_loc, h_kv_loc, num_kv_tiles, b_kv, d)
      else:
        k_t, v_t = k_saved, v_saved
        _, h_kv_loc, num_kv_tiles, _, _ = k_t.shape
        s_kv_loc = num_kv_tiles * b_kv
      g_loc = h_q_loc // h_kv_loc
      num_q_tiles = s_q_loc // b_q
      g_chunk = qbu.pick_g_chunk(g_loc, b_q)
      num_g_chunks = g_loc // g_chunk
      q_tile_off = _q_tile_offset(num_q_tiles)
      use_res = _use_resident_kv_path(
          s_kv_loc,
          d,
          q_c.dtype,
          b_q=b_q,
          b_kv=b_kv,
          g_chunk=g_chunk,
          has_gate=has_gate,
          unpacked=unpacked,
          resident_kv=resident_kv,
      )

      if use_precomputed:
        assert pre_bm_a is not None
        q_bm_t, tile_ne = qbu.expand_compact_block_bitmap_to_token_tiles(
            pre_bm_a,
            pre_meta_a,
            s=s_kv_loc,
            compress_ratio=c,
            b_q=b_q,
            b_kv=b_kv,
            q_tile_offset=q_tile_off,
            unpacked=unpacked,
        )
      else:
        assert pbm_a is not None
        q_bm, tile_ne = qbu.build_qsa_token_bitmap(
            pbm_a,
            None if unpacked else dsq_a,
            compress_ratio=c,
            s_kv_pad=s_kv_loc,
            b_q=b_q,
            b_kv=b_kv,
            q_tile_offset=q_tile_off,
            unpacked=unpacked,
        )
        q_bm_t = q_bm.reshape(b_loc, num_q_tiles, SUBLANES, num_kv_tiles, b_kv).transpose(0, 1, 3, 2, 4)

      do_c = _to_q_chunks(do, num_q_tiles=num_q_tiles, b_q=b_q, h_kv=h_kv_loc, num_g_chunks=num_g_chunks, g_chunk=g_chunk)
      if unpacked:
        seg_q_b = tail_q_b = seg_k_t = lpos_k_t = None
      else:
        tail_start_q = ((lpq_a + 1) // c) * c
        seg_q_b = qbu.broadcast_q_meta(sq_a, lane_width)
        tail_q_b = qbu.broadcast_q_meta(tail_start_q, lane_width)
        seg_k_t = qbu.broadcast_k_meta(sk_a).reshape(b_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 2, 1, 3)
        lpos_k_t = qbu.broadcast_k_meta(lpk_a).reshape(b_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 2, 1, 3)

      dq_c, dk_t, dv_t, dgate_c = _pallas_bwd_local(
          q_c,
          k_t,
          v_t,
          out_c,
          lse_compact,
          do_c,
          gate_c,
          q_bm_t,
          tile_ne,
          seg_q_b,
          tail_q_b,
          seg_k_t,
          lpos_k_t,
          q_tile_off,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          lane_width=lane_width,
          compress_ratio=c,
          scale=scale,
          unpacked=unpacked,
          resident_kv=use_res,
          interpret=interpret,
      )
      dq = _from_q_chunks(dq_c, b_loc=b_loc, s_q=s_q_loc, h_q=h_q_loc, b_q=b_q, g_chunk=g_chunk)
      dgate = (
          _from_q_chunks(dgate_c, b_loc=b_loc, s_q=s_q_loc, h_q=h_q_loc, b_q=b_q, g_chunk=g_chunk)
          if has_gate and dgate_c is not None
          else None
      )
      dk_full = dk_t.reshape(b_loc, h_kv_loc, s_kv_loc, d).transpose(0, 2, 1, 3)
      dv_full = dv_t.reshape(b_loc, h_kv_loc, s_kv_loc, d).transpose(0, 2, 1, 3)
      if use_sharded_kv:
        dk = jax.lax.psum_scatter(dk_full, axis_name=seq_axis_name, scatter_dimension=1, tiled=True).astype(k_saved.dtype)
        dv = jax.lax.psum_scatter(dv_full, axis_name=seq_axis_name, scatter_dimension=1, tiled=True).astype(v_saved.dtype)
      else:
        dk = dk_full.astype(k_saved.dtype)
        dv = dv_full.astype(v_saved.dtype)
      return dq, dk, dv, dgate, None, None, None, None, None, None, None, None

    _op.defvjp(_op_fwd, _op_bwd)
    return _op(
        q_in,
        k_in,
        v_in,
        gate_in,
        pbm_in,
        pre_bm_in,
        pre_meta_in,
        seg_q_in,
        ds_q_in,
        lpos_q_in,
        seg_k_in,
        lpos_k_in,
    )

  if use_sharding and (b_spec is not None or tp_spec is not None or length_spec is not None):
    pspec = jax.sharding.PartitionSpec
    q_spec = pspec(b_spec, length_spec, tp_spec, None)
    meta_spec = (pspec(b_spec, None), pspec(b_spec, None), pspec(b_spec, None)) if pre_packed_meta is not None else None
    out_pad = jax.shard_map(
        _run_local,
        mesh=shmap_mesh,
        in_specs=(
            q_spec,
            pspec(b_spec, kv_seq_spec, tp_spec, None),
            pspec(b_spec, kv_seq_spec, tp_spec, None),
            q_spec if has_gate else None,
            pspec(b_spec, length_spec, None) if not use_precomputed else None,
            pspec(b_spec, length_spec, None, None) if use_precomputed else None,
            meta_spec,
            pspec(b_spec, length_spec),
            pspec(b_spec, length_spec),
            pspec(b_spec, length_spec),
            pspec(b_spec, None),
            pspec(b_spec, None),
        ),
        out_specs=q_spec,
        check_vma=False,
    )(
        q,
        k,
        v,
        gate_4d,
        packed_block_mask,
        pre_bm_blk,
        pre_packed_meta,
        seg_q,
        doc_start_q,
        local_pos_q,
        seg_k,
        local_pos_k,
    )
  else:
    out_pad = _run_local(
        q,
        k,
        v,
        gate_4d,
        packed_block_mask,
        pre_bm_blk,
        pre_packed_meta,
        seg_q,
        doc_start_q,
        local_pos_q,
        seg_k,
        local_pos_k,
    )

  if pad_len > 0:
    out_pad = out_pad[:, :s, :, :]
  return out_pad.reshape(b, s, h_q * d)
