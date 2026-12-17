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

"""Shared TPU hardware sizing, bit-packing, and active-tile utilities for QSA Pallas kernels."""

import dataclasses
import logging
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

logger = logging.getLogger(__name__)

LANES = 128
SUBLANES = 8
_DEFAULT_VMEM_CAPACITY_BYTES = 64 * 1024 * 1024
_DEFAULT_MXU_COLUMN_SIZE = 256


@dataclasses.dataclass(frozen=True)
class QsaMeshSharding:
  """Pure-JAX mesh sharding context passed from model layers into QSA Pallas kernels."""

  mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh
  shmap_mesh: Any
  batch_axes: tuple[str, ...] | None = None
  head_axes: tuple[str, ...] = ()
  length_axes: tuple[str, ...] = ()
  concrete_mesh: jax.sharding.Mesh | None = None
  active: bool = True

  def constrain(self, x: jax.Array, spec: jax.sharding.PartitionSpec) -> jax.Array:
    """Applies `spec` via `device_put` (eager single-device arrays) or `with_sharding_constraint`."""
    if not self.active:
      return x
    if isinstance(getattr(x, "sharding", None), jax.sharding.SingleDeviceSharding):
      if self.concrete_mesh is not None:
        return jax.device_put(x, jax.sharding.NamedSharding(self.concrete_mesh, spec))
      return x
    return jax.lax.with_sharding_constraint(x, spec)


def _is_tpu_mesh(mesh: Any) -> bool:
  """Returns True when `mesh` is backed by TPU devices (concrete mesh or TPU default backend)."""
  if isinstance(mesh, jax.sharding.Mesh):
    return bool(mesh.devices.size) and str(mesh.devices.flat[0].platform) == "tpu"
  return jax.default_backend() == "tpu"


def get_vmem_budget_bytes() -> tuple[int, int]:
  """Returns `(vmem_limit_bytes, max_resident_kv_bytes)` derived from TPU hardware info.

  On a live TPU backend, fails closed if `pltpu.get_tpu_info()` raises rather than
  silently assuming a 64 MiB VMEM capacity.
  """
  if jax.default_backend() != "tpu":
    cap = _DEFAULT_VMEM_CAPACITY_BYTES
  else:
    cap = int(pltpu.get_tpu_info().vmem_capacity_bytes)
  vmem_limit = int(cap * 0.875)
  max_resident_kv = vmem_limit // 2
  return vmem_limit, max_resident_kv


def get_mxu_column_size() -> int:
  """Returns TPU MXU column width, falling back to 256 on non-TPU backends (e.g. CPU interpret)."""
  if jax.default_backend() != "tpu":
    return _DEFAULT_MXU_COLUMN_SIZE
  return int(pltpu.get_tpu_info().mxu_column_size)


def compute_qsa_doc_start(segment_ids: jax.Array) -> jax.Array:
  """Computes first token index of each token's document segment in O(B * S log S) without O(S^2) masks."""
  s = segment_ids.shape[-1]

  def _row_doc_start(seg_row: jax.Array) -> jax.Array:
    pos = jnp.arange(s, dtype=jnp.int32)
    sorted_seg, sorted_pos = jax.lax.sort([seg_row.astype(jnp.int32), pos], dimension=-1, is_stable=True)
    is_first = jnp.concatenate([jnp.ones((1,), dtype=bool), sorted_seg[1:] != sorted_seg[:-1]], axis=-1)
    first_sorted_idx = jax.lax.associative_scan(jnp.maximum, jnp.where(is_first, pos, 0), axis=-1)
    sorted_doc_start = jnp.where(sorted_seg != 0, jnp.take_along_axis(sorted_pos, first_sorted_idx, axis=-1), 0)
    return jnp.zeros((s,), dtype=jnp.int32).at[sorted_pos].set(sorted_doc_start)

  return jax.vmap(_row_doc_start)(segment_ids)


def pack_qsa_block_mask_32bit(selected_block_indices: jax.Array, num_words: int) -> jax.Array:
  """Packs document-local selected_block_indices (B, S, topk) into a carry-free 32-bit uint32 bitmap (B, S, num_words)."""
  if num_words <= 0:
    raise ValueError(f"Expected num_words > 0, got {num_words}.")
  idx = jax.lax.stop_gradient(selected_block_indices).astype(jnp.int32)
  max_block = num_words * 32
  valid = (idx >= 0) & (idx < max_block)
  word_idx = jnp.where(valid, idx >> 5, -1)
  bit_mask = jnp.where(valid, jnp.uint32(1) << (idx & 31).astype(jnp.uint32), jnp.uint32(0))

  word_chunk = 16
  if num_words <= word_chunk:
    w_iota = jnp.arange(num_words, dtype=jnp.int32)[None, None, None, :]
    return jnp.bitwise_or.reduce(
        jnp.where(word_idx[..., None] == w_iota, bit_mask[..., None], jnp.uint32(0)),
        axis=2,
    )

  num_chunks = (num_words + word_chunk - 1) // word_chunk
  w_chunks = jnp.arange(num_chunks * word_chunk, dtype=jnp.int32).reshape(num_chunks, word_chunk)

  def _pack_word_chunk(carry: None, w_c: jax.Array) -> tuple[None, jax.Array]:
    chunk_words = jnp.bitwise_or.reduce(
        jnp.where(word_idx[..., None] == w_c[None, None, None, :], bit_mask[..., None], jnp.uint32(0)),
        axis=2,
    )
    return carry, chunk_words

  _, packed_chunks = jax.lax.scan(_pack_word_chunk, None, w_chunks)
  b, s, _ = idx.shape
  packed = packed_chunks.transpose(1, 2, 0, 3).reshape(b, s, num_chunks * word_chunk)
  return packed[:, :, :num_words] if num_chunks * word_chunk > num_words else packed


def round_up(a: int, b: int) -> int:
  """Rounds integer `a` up to the nearest multiple of `b`."""
  return (a + b - 1) // b * b


def pick_g_chunk(g_heads: int, b_q: int, *, target_m: int | None = None) -> int:
  """Picks the largest divisor `g_chunk` of `g_heads` with `g_chunk * b_q <= target_m`."""
  if target_m is None:
    mxu = get_mxu_column_size()
    target_m = (3 * mxu) if (mxu >= 256 and b_q <= 64) else (2 * mxu)
  best = 1
  for cand in range(1, g_heads + 1):
    if g_heads % cand == 0 and cand * b_q <= target_m:
      best = cand
  return best


def default_qsa_block_sizes(s: int, d: int, *, interpret: bool) -> tuple[int, int]:
  """Selects default `(block_q, block_kv)` tile sizes for TPU or CPU interpret mode."""
  del d
  if not interpret:
    mxu = get_mxu_column_size()
    pref_bq = 64 if mxu >= 256 else 128
    b_q = pref_bq if s >= pref_bq else round_up(max(8, s), 8)
    b_kv = 256 if s >= 256 else 128
    return min(b_q, 256), b_kv
  b_q = 128 if s >= 512 else (64 if s >= 128 else (32 if s >= 64 else 16))
  b_kv = 128 if s >= 512 else (64 if s >= 128 else 32)
  return b_q, b_kv


def resolve_pallas_interpret(interpret: bool | None) -> bool:
  """Resolves Pallas interpret mode and rejects silent GPU fallback when `interpret=None`."""
  if interpret is not None:
    return bool(interpret)
  mesh_check = jax.sharding.get_abstract_mesh()
  if not mesh_check.empty and _is_tpu_mesh(mesh_check):
    return False
  backend = jax.default_backend()
  if backend == "tpu":
    return False
  if backend == "gpu":
    raise ValueError(
        "QSA Pallas kernel requires a TPU backend; pass interpret=True explicitly to emulate on GPU."
    )
  logger.warning("QSA Pallas kernel running in slow interpret mode on backend=%r.", backend)
  return True


def expand_bits_x4(words: jax.Array) -> jax.Array:
  """Expands each bit of uint32 `words` (..., W) into 4 consecutive bits -> (..., 4 * W)."""
  b0 = words & jnp.uint32(0xFF)
  b1 = (words >> jnp.uint32(8)) & jnp.uint32(0xFF)
  b2 = (words >> jnp.uint32(16)) & jnp.uint32(0xFF)
  b3 = (words >> jnp.uint32(24)) & jnp.uint32(0xFF)
  stacked = jnp.stack([b0, b1, b2, b3], axis=-1)
  x = (stacked | (stacked << jnp.uint32(12))) & jnp.uint32(0x000F000F)
  x = (x | (x << jnp.uint32(6))) & jnp.uint32(0x03030303)
  x = (x | (x << jnp.uint32(3))) & jnp.uint32(0x11111111)
  x = x | (x << jnp.uint32(1)) | (x << jnp.uint32(2)) | (x << jnp.uint32(3))
  return x.reshape(*words.shape[:-1], words.shape[-1] * 4)


def expand_bits_general(words: jax.Array, compress_ratio: int, num_tok_words: int) -> jax.Array:
  """General bit repetition by `compress_ratio` from block words (..., W_blk) -> token words (..., num_tok_words)."""
  if compress_ratio == 4:
    expanded = expand_bits_x4(words)
    if expanded.shape[-1] >= num_tok_words:
      return expanded[..., :num_tok_words]
    return jnp.pad(expanded, [(0, 0)] * (expanded.ndim - 1) + [(0, num_tok_words - expanded.shape[-1])])
  if compress_ratio == 1:
    if words.shape[-1] >= num_tok_words:
      return words[..., :num_tok_words]
    return jnp.pad(words, [(0, 0)] * (words.ndim - 1) + [(0, num_tok_words - words.shape[-1])])

  tok_pos = jnp.arange(num_tok_words * 32, dtype=jnp.int32).reshape(num_tok_words, 32)
  blk_idx = tok_pos // compress_ratio
  blk_word = jnp.clip(blk_idx >> 5, 0, words.shape[-1] - 1)
  blk_bit = (blk_idx & 31).astype(jnp.uint32)
  in_range = (blk_idx >> 5) < words.shape[-1]
  gathered = jnp.take(words, blk_word, axis=-1)
  bits = jnp.where(in_range, (gathered >> blk_bit) & jnp.uint32(1), jnp.uint32(0))
  shifts = jnp.arange(32, dtype=jnp.uint32)
  return jnp.bitwise_or.reduce(bits << shifts, axis=-1)


def shift_bitvector_left(bits: jax.Array, shift: jax.Array) -> jax.Array:
  """Shifts a multi-word bitvector `bits` (B, S_q, W) toward higher bit indices by `shift` (B, S_q) >= 0."""
  w = bits.shape[-1]
  word_shift = shift >> 5
  bit_shift = (shift & 31).astype(jnp.uint32)

  w_iota = jnp.arange(w, dtype=jnp.int32)[None, None, :]
  src_lo = w_iota - word_shift[:, :, None]
  valid_lo = (src_lo >= 0) & (src_lo < w)
  val_lo = jnp.take_along_axis(bits, jnp.clip(src_lo, 0, w - 1), axis=-1)
  lo_part = jnp.where(valid_lo, val_lo << bit_shift[:, :, None], jnp.uint32(0))

  src_hi = src_lo - 1
  has_hi = bit_shift[:, :, None] > jnp.uint32(0)
  valid_hi = has_hi & (src_hi >= 0) & (src_hi < w)
  val_hi = jnp.take_along_axis(bits, jnp.clip(src_hi, 0, w - 1), axis=-1)
  hi_shift = jnp.where(has_hi, jnp.uint32(32) - bit_shift[:, :, None], jnp.uint32(0))
  hi_part = jnp.where(valid_hi, val_hi >> hi_shift, jnp.uint32(0))
  return lo_part | hi_part


def transpose_32x32_bits(x: jax.Array) -> jax.Array:
  """Transposes 32x32 bit matrices: bit k of x[..., p, w] -> bit p of out[..., k, w]."""
  lead = x.shape[:-2]
  w = x.shape[-1]
  for step, mask in (
      (16, jnp.uint32(0x0000FFFF)),
      (8, jnp.uint32(0x00FF00FF)),
      (4, jnp.uint32(0x0F0F0F0F)),
      (2, jnp.uint32(0x33333333)),
      (1, jnp.uint32(0x55555555)),
  ):
    y = x.reshape(*lead, 32 // (2 * step), 2, step, w)
    lo = y[..., 0, :, :]
    hi = y[..., 1, :, :]
    t = ((lo >> jnp.uint32(step)) ^ hi) & mask
    hi_new = hi ^ t
    lo_new = lo ^ (t << jnp.uint32(step))
    x = jnp.stack([lo_new, hi_new], axis=-3).reshape(*lead, 32, w)
  return x


def build_qsa_token_bitmap(
    packed_block_mask: jax.Array,
    doc_start_q: jax.Array | None,
    *,
    compress_ratio: int,
    s_kv_pad: int,
    b_q: int,
    b_kv: int,
    q_tile_offset: jax.Array | int = 0,
    unpacked: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Builds Q-packed token bitmap `(B, num_q_tiles, 8, s_kv_pad)` and `tile_nonempty (B, num_q_tiles, num_kv_tiles)`."""
  if b_q < SUBLANES or b_q > 32 * SUBLANES or b_q % SUBLANES != 0:
    raise ValueError(f"Expected 8 <= b_q <= 256 and b_q % 8 == 0, got b_q={b_q}.")
  if s_kv_pad % 32 != 0 or s_kv_pad % b_kv != 0:
    raise ValueError(f"Expected s_kv_pad ({s_kv_pad}) divisible by 32 and b_kv ({b_kv}).")

  b_loc, s_q_pad, _ = packed_block_mask.shape
  num_q_tiles = s_q_pad // b_q
  num_kv_tiles = s_kv_pad // b_kv
  num_tok_words = s_kv_pad // 32
  q_bits = b_q // SUBLANES

  local_tok_bits = expand_bits_general(packed_block_mask, compress_ratio, num_tok_words)
  kv_bits = local_tok_bits if (unpacked or doc_start_q is None) else shift_bitvector_left(local_tok_bits, doc_start_q)

  x = kv_bits.reshape(b_loc, num_q_tiles, q_bits, SUBLANES, num_tok_words).transpose(0, 1, 3, 2, 4)
  if q_bits < 32:
    x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, 32 - q_bits), (0, 0)))
  xt = transpose_32x32_bits(x)
  q_bitmap = xt.swapaxes(-1, -2).reshape(b_loc, num_q_tiles, SUBLANES, s_kv_pad)

  tile_has_bits = (
      jnp.bitwise_or.reduce(
          q_bitmap.reshape(b_loc, num_q_tiles, SUBLANES, num_kv_tiles, b_kv),
          axis=(2, 4),
      )
      != jnp.uint32(0)
  )
  q_t = (jnp.arange(num_q_tiles, dtype=jnp.int32) + jnp.asarray(q_tile_offset, dtype=jnp.int32))[:, None]
  kv_t = jnp.arange(num_kv_tiles, dtype=jnp.int32)[None, :]
  q_start = q_t * b_q
  q_end = q_start + (b_q - 1)
  k_start = kv_t * b_kv
  k_end = k_start + (b_kv - 1)
  causal_tile = k_start <= q_end
  tail_overlap = k_end >= (q_start - (compress_ratio - 1))
  tile_nonempty = (causal_tile[None, :, :] & (tile_has_bits | tail_overlap[None, :, :])).astype(jnp.int32)
  return q_bitmap, tile_nonempty


def build_next_active_index(active: jax.Array) -> jax.Array:
  """Points each inactive slot to the next active slot so Pallas skips DMA on inactive runs."""
  n = active.shape[-1]
  idx = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32), active.shape)
  sentinel = jnp.int32(n)
  masked = jnp.where(active != 0, idx, sentinel)
  rev_min = jax.lax.associative_scan(jnp.minimum, masked[..., ::-1], axis=-1)[..., ::-1]
  last_active = jnp.max(jnp.where(active != 0, idx, jnp.int32(0)), axis=-1, keepdims=True)
  return jnp.where(rev_min < sentinel, rev_min, last_active).astype(jnp.int32)


def build_active_kv_list(tile_nonempty: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Builds compact SMEM active-KV tile indices and counts per `(b, q_tile)`."""
  num_kv_tiles = tile_nonempty.shape[-1]
  mask = tile_nonempty != 0
  active_cnt = jnp.sum(mask, axis=-1).astype(jnp.int32)
  kv_idx = jnp.broadcast_to(jnp.arange(num_kv_tiles, dtype=jnp.int32)[None, None, :], tile_nonempty.shape)
  sorted_keys = jnp.sort(jnp.where(mask, kv_idx, num_kv_tiles + kv_idx), axis=-1)
  active_idx = jnp.where(sorted_keys < num_kv_tiles, sorted_keys, 0).astype(jnp.int32)
  return active_idx, active_cnt


def unpack_q_bitmap(bm_u32: jax.Array, *, b_q: int) -> jax.Array:
  """Unpacks `(8, b_kv)` uint32 bitmap into `(b_q, b_kv)` bool with zero cross-lane shuffles."""
  q_bits = b_q // SUBLANES
  slices = [((bm_u32 >> jnp.uint32(p)) & jnp.uint32(1)) != jnp.uint32(0) for p in range(q_bits)]
  return jnp.concatenate(slices, axis=0)


def tile_row_lanes(row_vec: jax.Array, width: int) -> jax.Array:
  """Expands a `(rows, lane_width)` replicated-lane array to `(rows, width)` without sub-lane slicing."""
  lw = row_vec.shape[1]
  if width == lw:
    return row_vec
  if width % lw == 0:
    return jnp.tile(row_vec, (1, width // lw))
  if lw > width:
    return row_vec[:, :width]
  return jnp.broadcast_to(row_vec[:, :1], (row_vec.shape[0], width))


def compute_tile_mask(
    bm_u32: jax.Array,
    seg_q_tile: jax.Array | None,
    tail_q_tile: jax.Array | None,
    seg_k_tile: jax.Array | None,
    lpos_k_tile: jax.Array | None,
    q_tile_global: jax.Array,
    kv_tile_idx: jax.Array,
    *,
    b_q: int,
    b_kv: int,
    compress_ratio: int,
    unpacked: bool,
) -> jax.Array:
  """Reconstructs `(b_q, b_kv)` boolean validity mask in VMEM with strict (8, 128) alignment."""
  is_selected = unpack_q_bitmap(bm_u32, b_q=b_q)
  q_idx = q_tile_global * b_q + jax.lax.broadcasted_iota(jnp.int32, (b_q, b_kv), 0)
  k_idx = kv_tile_idx * b_kv + jax.lax.broadcasted_iota(jnp.int32, (b_q, b_kv), 1)
  causal = k_idx <= q_idx
  if unpacked:
    tail_start = ((q_idx + 1) // compress_ratio) * compress_ratio
    in_tail = k_idx >= tail_start
    return causal & (is_selected | in_tail)

  assert seg_q_tile is not None and tail_q_tile is not None and seg_k_tile is not None and lpos_k_tile is not None
  seg_q = tile_row_lanes(seg_q_tile, b_kv)
  tail_q = tile_row_lanes(tail_q_tile, b_kv)
  seg_k = jnp.broadcast_to(seg_k_tile[:1, :], (b_q, b_kv))
  lpos_k = jnp.broadcast_to(lpos_k_tile[:1, :], (b_q, b_kv))
  same_doc = (seg_q == seg_k) & (seg_q != 0)
  in_tail = lpos_k >= tail_q
  return same_doc & causal & (is_selected | in_tail)


def single_buffered_spec(block_shape: Any, index_map: Any, *, interpret: bool) -> pl.BlockSpec:
  """Returns a Pallas BlockSpec with single buffering on TPU."""
  if interpret:
    return pl.BlockSpec(block_shape, index_map)
  return pl.BlockSpec(block_shape, index_map, pipeline_mode=pl.Buffered(1))


def broadcast_q_meta(arr: jax.Array, lane_width: int) -> jax.Array:
  """Broadcasts `(B, S_q)` query metadata to `(B, S_q, lane_width)` for VMEM alignment."""
  return jnp.broadcast_to(arr[:, :, None], (*arr.shape, lane_width))


def broadcast_k_meta(arr: jax.Array) -> jax.Array:
  """Broadcasts `(B, S_kv)` key metadata to `(B, SUBLANES, S_kv)` for VMEM alignment."""
  return jnp.broadcast_to(arr[:, None, :], (arr.shape[0], SUBLANES, arr.shape[1]))


def compact_qsa_bitmap_dtype(b_q: int) -> jnp.dtype:
  """Returns the narrowest lossless unsigned integer dtype holding `b_q // SUBLANES` bits."""
  if b_q < SUBLANES or b_q > 32 * SUBLANES or b_q % SUBLANES != 0:
    raise ValueError(f"Expected 8 <= b_q <= 256 and b_q % 8 == 0, got b_q={b_q}.")
  if b_q <= 64:
    return jnp.uint8
  if b_q <= 128:
    return jnp.uint16
  return jnp.uint32


def expand_compact_block_bitmap_to_token_tiles(
    bm_blk_compact: jax.Array,
    packed_block_meta: tuple[jax.Array, jax.Array, jax.Array] | None,
    *,
    s: int,
    compress_ratio: int,
    b_q: int,
    b_kv: int,
    q_tile_offset: jax.Array,
    unpacked: bool,
) -> tuple[jax.Array, jax.Array]:
  """Expands compact block-level `(B, nq, 8, M)` bitmap into `(q_bm_t, tile_ne)` for attention.

  The minor axis of `bm_blk_compact` is `M` (contiguous along K-blocks) so expansion reads
  sequentially along HBM blocks and stores `S^2 / 32` bytes in checkpoint/VJP residuals.
  """
  b_loc, nq_loc, _, m_blocks = bm_blk_compact.shape
  num_kv_tiles = s // b_kv
  bm_valid = bm_blk_compact.astype(jnp.uint32)
  if unpacked:
    bm_tok = jnp.repeat(bm_valid, compress_ratio, axis=-1)
    if bm_tok.shape[-1] < s:
      bm_tok = jnp.pad(bm_tok, ((0, 0), (0, 0), (0, 0), (0, s - bm_tok.shape[-1])))
    else:
      bm_tok = bm_tok[..., :s]
  else:
    if packed_block_meta is None:
      raise ValueError("packed_block_meta is required when expanding a packed compact block bitmap.")
    group_starts, block_valid, is_block_start = packed_block_meta
    tok_pos = jnp.arange(s, dtype=jnp.int32)[None, :]
    tok_blk_raw = jnp.cumsum(is_block_start.astype(jnp.int32), axis=1) - 1
    tok_blk_idx = jnp.clip(tok_blk_raw, 0, m_blocks - 1)
    own_start = jnp.take_along_axis(group_starts, tok_blk_idx, axis=1)
    own_val = jnp.take_along_axis(block_valid, tok_blk_idx, axis=1)
    in_complete_blk = (tok_blk_raw >= 0) & own_val & (tok_pos >= own_start) & (tok_pos < own_start + compress_ratio)
    bm_gathered = jnp.take_along_axis(bm_valid, tok_blk_idx[:, None, None, :], axis=-1)
    bm_tok = jnp.where(in_complete_blk[:, None, None, :], bm_gathered, jnp.uint32(0))

  q_bm_t = bm_tok.reshape(b_loc, nq_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 1, 3, 2, 4)
  has_sel = jnp.bitwise_or.reduce(q_bm_t, axis=(-2, -1)) != jnp.uint32(0)

  q_starts = (q_tile_offset + jnp.arange(nq_loc, dtype=jnp.int32)) * b_q
  q_ends = q_starts + (b_q - 1)
  k_starts = jnp.arange(num_kv_tiles, dtype=jnp.int32) * b_kv
  k_ends = k_starts + (b_kv - 1)
  causal_overlap = k_starts[None, :] <= q_ends[:, None]
  tail_lb = q_starts[:, None] - (compress_ratio - 1)
  tail_overlap = k_ends[None, :] >= tail_lb
  tile_ne = ((has_sel | tail_overlap[None, :, :]) & causal_overlap[None, :, :]).astype(jnp.int32)
  return q_bm_t, tile_ne
