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

"""Tiled block-sparse FlashAttention with 32-bit packed bitmap mask for Qwen3.8 QSA."""

import dataclasses
import math
from typing import Any

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core import qsa_pallas as m3_qsa_pallas
from maxtext.m3.core.sharding import DefaultSharding, Sharding, TensorType


def get_batch_mesh_axes(sharding: Sharding | None = None) -> tuple[str, ...]:
  """Returns the active mesh axes `sharding` maps the `batch` axis onto when a multi-device mesh is set."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1:
    return ()
  spec = (sharding or DefaultSharding())("batch", ("batch",), TensorType.ACTIVATION)
  return tuple(ax for ax in m3_kernels.mesh_axis_names(spec[0]) if mesh.shape.get(ax, 1) > 1)


def get_length_mesh_axes(sharding: Sharding | None = None) -> tuple[str, ...]:
  """Returns the active mesh axes `sharding` maps the `length` axis onto when a multi-device mesh is set."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1:
    return ()
  spec = (sharding or DefaultSharding())("length", ("length",), TensorType.ACTIVATION)
  return tuple(ax for ax in m3_kernels.mesh_axis_names(spec[0]) if mesh.shape.get(ax, 1) > 1)


def get_heads_mesh_axes(sharding: Sharding | None = None) -> tuple[str, ...]:
  """Returns the active mesh axes `sharding` maps the `heads` axis onto when a multi-device mesh is set."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1:
    return ()
  spec = (sharding or DefaultSharding())("q", ("heads",), TensorType.ACTIVATION)
  return tuple(ax for ax in m3_kernels.mesh_axis_names(spec[0]) if mesh.shape.get(ax, 1) > 1)


@dataclasses.dataclass(frozen=True)
class AutoMeshContext:
  """Resolved AUTO-mode multi-device mesh context for QSA sharding and `shard_map`."""

  mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh
  concrete_mesh: jax.sharding.Mesh | None
  sharding: Sharding
  active: bool

  @property
  def shmap_mesh(self) -> Any:
    return self.concrete_mesh if self.concrete_mesh is not None else self.mesh

  def batch_spec(self, batch_size: int) -> tuple[str, ...] | None:
    if not self.active:
      return None
    axes = get_batch_mesh_axes(self.sharding)
    shards = math.prod(self.mesh.shape[ax] for ax in axes) if axes else 1
    return axes if (axes and batch_size % shards == 0) else None

  def constrain(self, x: jax.Array, spec: jax.sharding.PartitionSpec) -> jax.Array:
    """Applies `spec` via `device_put` (eager `SingleDeviceSharding`) or `with_sharding_constraint`."""
    if not self.active:
      return x
    if isinstance(getattr(x, "sharding", None), jax.sharding.SingleDeviceSharding):
      if self.concrete_mesh is not None:
        return jax.device_put(x, jax.sharding.NamedSharding(self.concrete_mesh, spec))
      return x
    return jax.lax.with_sharding_constraint(x, spec)


def resolve_auto_mesh_context(
    sharding: Sharding | None = None,
    probe: Any = None,
    *,
    require_length_axes: bool = False,
) -> AutoMeshContext:
  """Resolves active AUTO mesh and concrete mesh fallback for eager `SingleDeviceSharding` inputs."""
  mesh = jax.sharding.get_abstract_mesh()
  sharding_obj = sharding or DefaultSharding()
  active = not mesh.empty and mesh.size > 1 and not any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types)
  if active and require_length_axes:
    active = bool(get_length_mesh_axes(sharding_obj))
  concrete_mesh: jax.sharding.Mesh | None = None
  if active:
    try:
      cand_mesh = jax.sharding.get_mesh()
      if isinstance(cand_mesh, jax.sharding.Mesh) and not cand_mesh.empty:
        concrete_mesh = cand_mesh
    except ValueError:
      concrete_mesh = None
    if concrete_mesh is None and probe is not None:
      raw_probe = getattr(probe, "primal", probe)
      if isinstance(getattr(raw_probe, "sharding", None), jax.sharding.SingleDeviceSharding):
        active = False
  return AutoMeshContext(mesh=mesh, concrete_mesh=concrete_mesh, sharding=sharding_obj, active=active)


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


def pack_qsa_block_mask_32bit(
    selected_block_indices: jax.Array,
    num_words: int,
    *,
    assume_unique: bool = False,
) -> jax.Array:
  """Packs document-local selected_block_indices (B, S, topk) into a carry-free 32-bit uint32 bitmap (B, S, num_words)."""
  del assume_unique
  if num_words <= 0:
    raise ValueError(f"Expected num_words > 0, got {num_words}.")
  if selected_block_indices.size == 0:
    return jnp.zeros((*selected_block_indices.shape[:-1], num_words), dtype=jnp.uint32)
  if num_words <= 2048 and m3_kernels.is_tpu_mesh():
    return pack_qsa_block_mask_32bit_vpu(selected_block_indices, num_words)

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


def flash_block_sparse_attention(
    query_states: jax.Array,
    key_states: jax.Array,
    value_states: jax.Array,
    selected_block_indices: jax.Array,
    *,
    compress_ratio: int,
    attention_mask: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    doc_start: jax.Array | None = None,
    block_q: int | None = None,
    block_kv: int | None = None,
    sharding: Sharding | None = None,
    kv_sharded_on_length: bool = False,
    attention_kernel: str = "jax",
    pallas_bkv: int = 0,
    pallas_bkv_dkv: int = 0,
) -> jax.Array:
  """Runs tiled online-softmax FlashAttention with a packed 32-bit block bitmap and LSE custom_vjp."""
  b, s, h_q, d = query_states.shape
  c = compress_ratio
  num_blocks = max(1, s // c)
  scale = 1.0 / math.sqrt(float(d))

  if block_q is None:
    b_q = 512 if s >= 1024 else max(c, ((max(8, s // 4) + c - 1) // c) * c)
  else:
    b_q = block_q
  if block_kv is None:
    b_kv = (1024 if s >= 2048 else 512) if s >= 1024 else b_q
  else:
    b_kv = block_kv

  tile_lcm = math.lcm(b_q, b_kv)
  pad_len = (tile_lcm - s % tile_lcm) % tile_lcm
  s_pad = s + pad_len

  unpacked = segment_ids is None and attention_mask is None
  if unpacked:
    seg = jnp.ones((b, s), dtype=jnp.int32)
    local_pos = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
  else:
    seg = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
    if attention_mask is not None:
      seg = jnp.where(attention_mask != 0, seg, 0)
    if doc_start is None:
      doc_start = compute_qsa_doc_start(seg)
    local_pos = jnp.arange(s, dtype=jnp.int32)[None, :] - doc_start

  fast_unpacked = unpacked and (pad_len == 0) and (s % c == 0) and (b_kv % (32 * c) == 0)
  num_words = max(1, (s_pad // c) // 32) if fast_unpacked else max(1, (num_blocks + 31) // 32)

  q, k, v = query_states, key_states, value_states
  if pad_len > 0:
    q = jnp.pad(q, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    k = jnp.pad(k, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    v = jnp.pad(v, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    seg = jnp.pad(seg, ((0, 0), (0, pad_len)), constant_values=0)
    local_pos = jnp.pad(local_pos, ((0, 0), (0, pad_len)), constant_values=0)

  ctx = resolve_auto_mesh_context(sharding, probe=q)
  mesh = ctx.mesh
  sharding_obj = ctx.sharding
  use_sharding = ctx.active
  b_spec = ctx.batch_spec(b)

  head_axes = get_heads_mesh_axes(sharding_obj) if use_sharding else ()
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

  shmap_mesh = ctx.shmap_mesh
  is_tpu_qsa = m3_kernels.is_tpu_mesh(shmap_mesh)
  pallas_eligible = (
      attention_kernel == "pallas"
      and is_tpu_qsa
      and unpacked
      and pad_len == 0
      and c == 4
      and s_pad >= 128
      and s_pad % 128 == 0
      and d % 128 == 0
      and (h_q % k.shape[2] == 0)
      and tp_spec is None
  )
  length_axes = get_length_mesh_axes(sharding_obj) if use_sharding else ()
  q_seq_shards = math.prod(mesh.shape[ax] for ax in length_axes) if length_axes else 1
  min_q_shard_tile = 128 if (pallas_eligible and block_q is None) else b_q
  use_q_seq_shard_map = bool(length_axes) and s_pad % (q_seq_shards * min_q_shard_tile) == 0
  length_spec: tuple[str, ...] | None = length_axes if use_q_seq_shard_map else None

  s_q_loc_expected = s_pad // (q_seq_shards if use_q_seq_shard_map else 1)
  batch_shards = math.prod(mesh.shape[ax] for ax in b_spec) if b_spec is not None else 1
  b_loc_expected = b // batch_shards
  pallas_bkv_q = m3_qsa_pallas.choose_bkv(s_pad, int(pallas_bkv or 0))
  pallas_bkv_dkv = m3_qsa_pallas.choose_bkv(s_pad, int(pallas_bkv_dkv or 0))
  min_pallas_bkv = min(pallas_bkv_q, pallas_bkv_dkv)
  use_pallas_qsa = (
      pallas_eligible
      and s_q_loc_expected >= 128
      and s_q_loc_expected % 128 == 0
      and b_loc_expected * (s_q_loc_expected // 128) * (s_pad // min_pallas_bkv) <= 131072
  )
  run_in_shard_map = use_q_seq_shard_map or (use_pallas_qsa and use_sharding)

  def _constrain_outer(x: jax.Array, *axes: tuple[str, ...] | None) -> jax.Array:
    if not use_sharding or (b_spec is None and tp_spec is None and length_spec is None):
      return x
    return ctx.constrain(x, jax.sharding.PartitionSpec(*axes))

  def _constrain(x: jax.Array, *axes: tuple[str, ...] | None) -> jax.Array:
    if run_in_shard_map or not use_sharding or (b_spec is None and tp_spec is None):
      return x
    return ctx.constrain(x, jax.sharding.PartitionSpec(*axes))

  pspec = jax.sharding.PartitionSpec
  if use_q_seq_shard_map and pad_len == 0:
    sbi_sh = _constrain_outer(selected_block_indices, b_spec, length_spec, None)
    packed_mask = jax.shard_map(
        lambda idx_sh: pack_qsa_block_mask_32bit(idx_sh, num_words, assume_unique=True),
        mesh=shmap_mesh,
        in_specs=pspec(b_spec, length_spec, None),
        out_specs=pspec(b_spec, length_spec, None),
        check_vma=False,
    )(sbi_sh)
  else:
    packed_mask = pack_qsa_block_mask_32bit(selected_block_indices, num_words, assume_unique=True)
    if pad_len > 0:
      packed_mask = jnp.pad(packed_mask, ((0, 0), (0, pad_len), (0, 0)))

  use_sharded_kv = kv_sharded_on_length and use_q_seq_shard_map and pad_len == 0
  kv_seq_spec: tuple[str, ...] | None = length_spec if use_sharded_kv else None
  seq_axis_name: Any = length_axes[0] if len(length_axes) == 1 else length_axes

  q = _constrain_outer(q, b_spec, length_spec, tp_spec, None)
  k = _constrain_outer(k, b_spec, kv_seq_spec, tp_spec, None)
  v = _constrain_outer(v, b_spec, kv_seq_spec, tp_spec, None)
  packed_mask = checkpoint_name(
      jax.lax.stop_gradient(_constrain_outer(packed_mask, b_spec, length_spec, None)),
      "qsa_packed_mask",
  )
  seg_q = _constrain_outer(seg, b_spec, length_spec)
  local_pos_q = _constrain_outer(local_pos, b_spec, length_spec)
  seg_k = _constrain_outer(seg, b_spec, None)
  local_pos_k = _constrain_outer(local_pos, b_spec, None)
  if not unpacked:
    local_pos_q = checkpoint_name(local_pos_q, "qsa_local_pos")
    local_pos_k = checkpoint_name(local_pos_k, "qsa_local_pos")

  words_per_kv_tile = max(1, (b_kv // c) // 32)
  if use_pallas_qsa:
    m3_kernels.log_kernel_dispatch(
        f"qsa_pallas_sq{s_q_loc_expected}_skv{s_pad}_bkv{pallas_bkv_q}_{pallas_bkv_dkv}"
        f"_cp{q_seq_shards if use_q_seq_shard_map else 1}",
        f"QSA Pallas FlashAttention(s_q_loc={s_q_loc_expected}, s_kv={s_pad}, "
        f"bkv={pallas_bkv_q}, bkv_dkv={pallas_bkv_dkv}, "
        f"cp_shards={q_seq_shards if use_q_seq_shard_map else 1})",
    )

  def _q_tile_offset(num_q_tiles: int) -> jax.Array:
    if not use_q_seq_shard_map:
      return jnp.int32(0)
    q_shard_idx = jnp.int32(0)
    for ax in length_axes:
      q_shard_idx = q_shard_idx * int(mesh.shape[ax]) + jax.lax.axis_index(ax)
    return q_shard_idx * jnp.int32(num_q_tiles)

  def _tile_valid_mask(
      mask_t: jax.Array,
      seg_q_t: jax.Array,
      local_q_t: jax.Array,
      seg_k_t: jax.Array,
      local_k_t: jax.Array,
      q_tile_idx: jax.Array,
      kv_tile_idx: jax.Array,
  ) -> jax.Array:
    q_idx = q_tile_idx * b_q + jnp.arange(b_q, dtype=jnp.int32)
    k_idx = kv_tile_idx * b_kv + jnp.arange(b_kv, dtype=jnp.int32)
    causal = k_idx[None, None, :] <= q_idx[None, :, None]
    if fast_unpacked:
      w_start = kv_tile_idx * words_per_kv_tile
      words = jax.lax.dynamic_slice_in_dim(mask_t, w_start, words_per_kv_tile, axis=-1)
      bit_shifts_32 = jnp.arange(32, dtype=jnp.uint32)
      bits = ((words[:, :, :, None] >> bit_shifts_32) & jnp.uint32(1)) != 0
      blk_bool = bits.reshape(mask_t.shape[0], b_q, b_kv // c)
      is_selected = jnp.repeat(blk_bool, c, axis=-1)
      in_tail = k_idx[None, None, :] >= (((q_idx + 1) // c) * c)[None, :, None]
      return (is_selected | in_tail) & causal

    lblk_k = jnp.clip(local_k_t // c, 0, num_blocks - 1)
    word_idx = lblk_k >> 5
    bit_shift = (lblk_k & 31).astype(jnp.uint32)
    gathered_words = jnp.take_along_axis(mask_t, word_idx[:, None, :], axis=-1)
    is_selected = ((gathered_words >> bit_shift[:, None, :]) & jnp.uint32(1)) != 0
    in_tail = local_k_t[:, None, :] >= (((local_q_t + 1) // c) * c)[:, :, None]
    same_doc = (seg_q_t[:, :, None] == seg_k_t[:, None, :]) & (seg_q_t[:, :, None] != 0)
    return same_doc & causal & (is_selected | in_tail)

  def _tile_q_tensor(arr: jax.Array, b_loc: int, num_q_tiles: int, h_kv: int, g: int) -> jax.Array:
    return _constrain(
        arr.reshape(b_loc, num_q_tiles, b_q, h_kv, g, d).transpose(1, 0, 2, 3, 4, 5),
        None,
        b_spec,
        None,
        tp_spec,
        None,
        None,
    )

  def _prepare_qsa_tiles(
      q_in: jax.Array,
      k_in: jax.Array,
      v_in: jax.Array,
      pmask: jax.Array,
      seg_q_in: jax.Array,
      lpos_q_in: jax.Array,
      seg_k_in: jax.Array,
      lpos_k_in: jax.Array,
      extra_anchor: jax.Array | None = None,
  ) -> tuple[Any, ...]:
    k_full = jax.lax.all_gather(k_in, axis_name=seq_axis_name, axis=1, tiled=True) if use_sharded_kv else k_in
    v_full = jax.lax.all_gather(v_in, axis_name=seq_axis_name, axis=1, tiled=True) if use_sharded_kv else v_in
    b_loc, s_q_loc, h_q_loc, _ = q_in.shape
    _, s_kv, h_kv, _ = k_full.shape
    g = h_q_loc // h_kv
    num_q_tiles = s_q_loc // b_q
    num_kv_tiles = s_kv // b_kv

    # Tie loop-invariant index and segment inputs to dynamic activations so outer scan/remat
    # partial evaluation (_scan_known_hoisting / _cond_partial_eval) never treats tile indices
    # as statically known and never stacks 6D/7D [num_q_tiles, num_kv_tiles, ...] branch residuals.
    anchor_sum = (
        jnp.sum(q_in[:1, :1, :1, :1].astype(jnp.int32) * 0)
        + jnp.sum(k_in[:1, :1, :1, :1].astype(jnp.int32) * 0)
        + jnp.sum(v_in[:1, :1, :1, :1].astype(jnp.int32) * 0)
    )
    if extra_anchor is not None:
      anchor_sum = anchor_sum + jnp.sum(extra_anchor[:1, :1, :1, :1].astype(jnp.int32) * 0)
    _unk_zero = jax.lax.optimization_barrier(anchor_sum)
    pmask = pmask + _unk_zero.astype(jnp.uint32)
    seg_q_in = seg_q_in + _unk_zero
    lpos_q_in = lpos_q_in + _unk_zero
    seg_k_in = seg_k_in + _unk_zero
    lpos_k_in = lpos_k_in + _unk_zero
    q_tile_indices = _q_tile_offset(num_q_tiles) + jnp.arange(num_q_tiles, dtype=jnp.int32) + _unk_zero
    kv_tile_indices = jnp.arange(num_kv_tiles, dtype=jnp.int32) + _unk_zero

    q_tiled = _tile_q_tensor(q_in, b_loc, num_q_tiles, h_kv, g)
    k_tiled = _constrain(
        k_full.reshape(b_loc, num_kv_tiles, b_kv, h_kv, d).transpose(1, 0, 2, 3, 4),
        None,
        b_spec,
        None,
        tp_spec,
        None,
    )
    v_tiled = _constrain(
        v_full.reshape(b_loc, num_kv_tiles, b_kv, h_kv, d).transpose(1, 0, 2, 3, 4),
        None,
        b_spec,
        None,
        tp_spec,
        None,
    )
    mask_tiled = _constrain(
        pmask.reshape(b_loc, num_q_tiles, b_q, num_words).transpose(1, 0, 2, 3),
        None,
        b_spec,
        None,
        None,
    )
    seg_q_tiled = _constrain(seg_q_in.reshape(b_loc, num_q_tiles, b_q).transpose(1, 0, 2), None, b_spec, None)
    local_q_tiled = _constrain(lpos_q_in.reshape(b_loc, num_q_tiles, b_q).transpose(1, 0, 2), None, b_spec, None)
    seg_k_tiled = _constrain(seg_k_in.reshape(b_loc, num_kv_tiles, b_kv).transpose(1, 0, 2), None, b_spec, None)
    local_k_tiled = _constrain(lpos_k_in.reshape(b_loc, num_kv_tiles, b_kv).transpose(1, 0, 2), None, b_spec, None)
    return (
        b_loc,
        s_q_loc,
        h_q_loc,
        s_kv,
        h_kv,
        g,
        num_q_tiles,
        q_tiled,
        k_tiled,
        v_tiled,
        mask_tiled,
        seg_q_tiled,
        local_q_tiled,
        seg_k_tiled,
        local_k_tiled,
        q_tile_indices,
        kv_tile_indices,
    )

  def _fwd_impl(
      q_in: jax.Array,
      k_in: jax.Array,
      v_in: jax.Array,
      pmask: jax.Array,
      seg_q_in: jax.Array,
      lpos_q_in: jax.Array,
      seg_k_in: jax.Array,
      lpos_k_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    (
        b_loc,
        s_q_loc,
        h_q_loc,
        _,
        h_kv,
        g,
        _,
        q_tiled,
        k_tiled,
        v_tiled,
        mask_tiled,
        seg_q_tiled,
        local_q_tiled,
        seg_k_tiled,
        local_k_tiled,
        q_tile_indices,
        kv_tile_indices,
    ) = _prepare_qsa_tiles(q_in, k_in, v_in, pmask, seg_q_in, lpos_q_in, seg_k_in, lpos_k_in)

    def process_q_tile(carry: None, q_inputs: tuple[jax.Array, ...]) -> tuple[None, tuple[jax.Array, jax.Array]]:
      del carry
      q_t, mask_t, seg_q_t, local_q_t, q_tile_idx = q_inputs
      m_init = _constrain(jnp.full((b_loc, b_q, h_kv, g), -1e30, dtype=jnp.float32), b_spec, None, tp_spec, None)
      l_init = _constrain(jnp.zeros((b_loc, b_q, h_kv, g), dtype=jnp.float32), b_spec, None, tp_spec, None)
      o_init = _constrain(jnp.zeros((b_loc, b_q, h_kv, g, d), dtype=jnp.float32), b_spec, None, tp_spec, None, None)

      def kv_step(
          state: tuple[jax.Array, jax.Array, jax.Array],
          kv_inputs: tuple[jax.Array, ...],
      ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
        m_i, l_i, acc_i = state
        k_t, v_t, seg_k_t, local_k_t, kv_tile_idx = kv_inputs
        q_end = (q_tile_idx + 1) * b_q - 1
        k_start = kv_tile_idx * b_kv

        def compute_tile(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
          valid_mask = _tile_valid_mask(mask_t, seg_q_t, local_q_t, seg_k_t, local_k_t, q_tile_idx, kv_tile_idx)
          scores = (
              jnp.einsum(
                  "bqhgd,bkhd->bqhgk",
                  q_t,
                  k_t,
                  preferred_element_type=jnp.float32,
              )
              * scale
          )
          scores = jnp.where(valid_mask[:, :, None, None, :], scores, -1e30)
          m_ij = jnp.max(scores, axis=-1)
          m_new = jnp.maximum(m_i, m_ij)
          alpha = jnp.exp(m_i - m_new)
          p = jnp.where(
              valid_mask[:, :, None, None, :],
              jnp.exp(jnp.where(valid_mask[:, :, None, None, :], scores - m_new[..., None], -1e30)),
              0.0,
          )
          l_new = l_i * alpha + jnp.sum(p, axis=-1)
          pv = jnp.einsum(
              "bqhgk,bkhd->bqhgd",
              p.astype(v_t.dtype),
              v_t,
              preferred_element_type=jnp.float32,
          )
          acc_new = acc_i * alpha[..., None] + pv
          return m_new, l_new, acc_new

        next_state = jax.lax.cond(
            k_start <= q_end,
            compute_tile,
            lambda _: (m_i, l_i, acc_i),
            operand=None,
        )
        return next_state, None

      (m_fin, l_fin, acc_fin), _ = jax.lax.scan(
          kv_step,
          (m_init, l_init, o_init),
          (k_tiled, v_tiled, seg_k_tiled, local_k_tiled, kv_tile_indices),
      )
      out_tile = (acc_fin / jnp.maximum(l_fin[..., None], 1e-12)).astype(q_in.dtype)
      lse_tile = m_fin + jnp.log(jnp.maximum(l_fin, 1e-12))
      return None, (out_tile, lse_tile)

    _, (out_tiled, lse_tiled) = jax.lax.scan(
        process_q_tile,
        None,
        (q_tiled, mask_tiled, seg_q_tiled, local_q_tiled, q_tile_indices),
    )
    out = _constrain(
        out_tiled.transpose(1, 0, 2, 3, 4, 5).reshape(b_loc, s_q_loc, h_q_loc, d),
        b_spec,
        None,
        tp_spec,
        None,
    )
    lse = _constrain(lse_tiled.transpose(1, 0, 2, 3, 4), b_spec, None, None, tp_spec, None)
    return out, lse

  def _gather_pallas_kv_bhkd(k_sh: jax.Array, v_sh: jax.Array) -> tuple[jax.Array, jax.Array]:
    if not use_sharded_kv:
      return jnp.transpose(k_sh, (0, 2, 1, 3)), jnp.transpose(v_sh, (0, 2, 1, 3))
    b_l, s_l, h_l, d_l = k_sh.shape
    kv_b2hsd = jnp.transpose(jnp.stack([k_sh, v_sh], axis=1), (0, 1, 3, 2, 4))
    kv_ag = jax.lax.all_gather(jnp.reshape(kv_b2hsd, (b_l * 2 * h_l * s_l, d_l)), length_axes, axis=0, tiled=False)
    kv_6d = jnp.reshape(kv_ag, (q_seq_shards, b_l, 2, h_l, s_l, d_l))
    kv_bhksd = jnp.reshape(jnp.transpose(kv_6d, (1, 2, 3, 0, 4, 5)), (b_l, 2, h_l, q_seq_shards * s_l, d_l))
    return kv_bhksd[:, 0], kv_bhksd[:, 1]

  def _scatter_pallas_dkv_bhkd(
      dk_bhkd: jax.Array,
      dv_bhkd: jax.Array,
      s_l: int,
  ) -> tuple[jax.Array, jax.Array]:
    if not use_sharded_kv:
      return jnp.transpose(dk_bhkd, (0, 2, 1, 3)), jnp.transpose(dv_bhkd, (0, 2, 1, 3))
    b_l, h_l, _, d_l = dk_bhkd.shape
    dkv_6d = jnp.reshape(jnp.stack([dk_bhkd, dv_bhkd], axis=1), (b_l, 2, h_l, q_seq_shards, s_l, d_l))
    dkv_3d = jnp.reshape(jnp.transpose(dkv_6d, (3, 0, 1, 2, 4, 5)), (q_seq_shards, b_l * 2 * h_l * s_l, d_l))
    dkv_sh = jax.lax.psum_scatter(dkv_3d, length_axes, scatter_dimension=0, tiled=False)
    dkv_b2shd = jnp.transpose(jnp.reshape(dkv_sh, (b_l, 2, h_l, s_l, d_l)), (0, 1, 3, 2, 4))
    return dkv_b2shd[:, 0], dkv_b2shd[:, 1]

  pallas_cp_axis = length_axes[0] if (use_q_seq_shard_map and len(length_axes) == 1 and q_seq_shards >= 2) else None
  pallas_cp_size = q_seq_shards if pallas_cp_axis is not None else 1

  @jax.custom_vjp
  def _kernel(
      q_in: jax.Array,
      k_in: jax.Array,
      v_in: jax.Array,
      pmask: jax.Array,
      seg_q_in: jax.Array,
      lpos_q_in: jax.Array,
      seg_k_in: jax.Array,
      lpos_k_in: jax.Array,
  ) -> jax.Array:
    if use_pallas_qsa:
      k_bhkd, v_bhkd = _gather_pallas_kv_bhkd(k_in, v_in)
      out, _ = m3_qsa_pallas.qsa_pallas_fwd(
          q_in,
          k_bhkd,
          v_bhkd,
          pmask,
          _q_tile_offset(q_in.shape[1]),
          scale=scale,
          interpret=False,
          cp_axis=pallas_cp_axis,
          cp_size=pallas_cp_size,
          kv_is_bhkd=True,
          bkv=pallas_bkv_q,
      )
      return _constrain(out, b_spec, None, tp_spec, None)
    out, _ = _fwd_impl(q_in, k_in, v_in, pmask, seg_q_in, lpos_q_in, seg_k_in, lpos_k_in)
    return out

  def _fwd(
      q_in: jax.Array,
      k_in: jax.Array,
      v_in: jax.Array,
      pmask: jax.Array,
      seg_q_in: jax.Array,
      lpos_q_in: jax.Array,
      seg_k_in: jax.Array,
      lpos_k_in: jax.Array,
  ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    if use_pallas_qsa:
      k_bhkd, v_bhkd = _gather_pallas_kv_bhkd(k_in, v_in)
      out, lse = m3_qsa_pallas.qsa_pallas_fwd(
          q_in,
          k_bhkd,
          v_bhkd,
          pmask,
          _q_tile_offset(q_in.shape[1]),
          scale=scale,
          interpret=False,
          cp_axis=pallas_cp_axis,
          cp_size=pallas_cp_size,
          kv_is_bhkd=True,
          bkv=pallas_bkv_q,
      )
      out = _constrain(out, b_spec, None, tp_spec, None)
      lse = _constrain(lse, b_spec, tp_spec, None)
    else:
      out, lse = _fwd_impl(q_in, k_in, v_in, pmask, seg_q_in, lpos_q_in, seg_k_in, lpos_k_in)
    out = checkpoint_name(out, "context")
    lse = checkpoint_name(lse, "context")
    return out, (q_in, k_in, v_in, pmask, seg_q_in, lpos_q_in, seg_k_in, lpos_k_in, out, lse)

  def _bwd(
      res: tuple[jax.Array, ...],
      do: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array, None, None, None, None, None]:
    q_in, k_in, v_in, pmask, seg_q_in, lpos_q_in, seg_k_in, lpos_k_in, out, lse = res
    if use_pallas_qsa:
      k_bhkd, v_bhkd = _gather_pallas_kv_bhkd(k_in, v_in)
      dq, dk_bhkd, dv_bhkd = m3_qsa_pallas.qsa_pallas_bwd(
          q_in,
          k_bhkd,
          v_bhkd,
          out,
          lse,
          do,
          pmask,
          _q_tile_offset(q_in.shape[1]),
          scale=scale,
          interpret=False,
          cp_axis=pallas_cp_axis,
          cp_size=pallas_cp_size,
          kv_is_bhkd=True,
          bkv=pallas_bkv_q,
          bkv_dkv=pallas_bkv_dkv,
      )
      dq = _constrain(dq, b_spec, None, tp_spec, None)
      dk, dv = _scatter_pallas_dkv_bhkd(
          dk_bhkd.astype(k_in.dtype),
          dv_bhkd.astype(v_in.dtype),
          q_in.shape[1],
      )
      return dq, dk, dv, None, None, None, None, None
    (
        b_loc,
        s_q_loc,
        h_q_loc,
        s_kv,
        h_kv,
        g,
        num_q_tiles,
        q_tiled,
        k_tiled,
        v_tiled,
        mask_tiled,
        seg_q_tiled,
        local_q_tiled,
        seg_k_tiled,
        local_k_tiled,
        q_tile_indices,
        kv_tile_indices,
    ) = _prepare_qsa_tiles(
        q_in,
        k_in,
        v_in,
        pmask,
        seg_q_in,
        lpos_q_in,
        seg_k_in,
        lpos_k_in,
        extra_anchor=do,
    )
    do_tiled = _tile_q_tensor(do, b_loc, num_q_tiles, h_kv, g)
    out_tiled = _tile_q_tensor(out, b_loc, num_q_tiles, h_kv, g)
    lse_tiled = _constrain(lse.transpose(1, 0, 2, 3, 4), None, b_spec, None, tp_spec, None)

    delta_tiled = _constrain(
        jnp.sum(out_tiled.astype(jnp.float32) * do_tiled.astype(jnp.float32), axis=-1),
        None,
        b_spec,
        None,
        tp_spec,
        None,
    )
    dk_init = _constrain(jnp.zeros_like(k_tiled, dtype=jnp.float32), None, b_spec, None, tp_spec, None)
    dv_init = _constrain(jnp.zeros_like(v_tiled, dtype=jnp.float32), None, b_spec, None, tp_spec, None)

    def bwd_q_tile(
        dk_dv_carry: tuple[jax.Array, jax.Array],
        q_inputs: tuple[jax.Array, ...],
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
      dk_acc, dv_acc = dk_dv_carry
      q_t, do_t, lse_t, delta_t, mask_t, seg_q_t, local_q_t, q_tile_idx = q_inputs
      dq_init = _constrain(jnp.zeros((b_loc, b_q, h_kv, g, d), dtype=jnp.float32), b_spec, None, tp_spec, None, None)

      def bwd_kv_tile(
          dq_carry: jax.Array,
          kv_inputs: tuple[jax.Array, ...],
      ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        k_t, v_t, dk_t, dv_t, seg_k_t, local_k_t, kv_tile_idx = kv_inputs
        q_end = (q_tile_idx + 1) * b_q - 1
        k_start = kv_tile_idx * b_kv

        def compute_bwd(_: None) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
          valid_mask = _tile_valid_mask(mask_t, seg_q_t, local_q_t, seg_k_t, local_k_t, q_tile_idx, kv_tile_idx)
          scores = (
              jnp.einsum(
                  "bqhgd,bkhd->bqhgk",
                  q_t,
                  k_t,
                  preferred_element_type=jnp.float32,
              )
              * scale
          )
          scores = jnp.where(valid_mask[:, :, None, None, :], scores, -1e30)
          exp_scores = jnp.exp(jnp.where(valid_mask[:, :, None, None, :], scores - lse_t[..., None], -1e30))
          p = jnp.where(valid_mask[:, :, None, None, :], exp_scores, 0.0)
          dv_new = dv_t + jnp.einsum(
              "bqhgk,bqhgd->bkhd",
              p.astype(do_t.dtype),
              do_t,
              preferred_element_type=jnp.float32,
          )
          dp = jnp.einsum(
              "bqhgd,bkhd->bqhgk",
              do_t,
              v_t,
              preferred_element_type=jnp.float32,
          )
          ds = p * (dp - delta_t[..., None]) * scale
          ds_cast = ds.astype(q_t.dtype)
          dq_new = dq_carry + jnp.einsum(
              "bqhgk,bkhd->bqhgd",
              ds_cast,
              k_t,
              preferred_element_type=jnp.float32,
          )
          dk_new = dk_t + jnp.einsum(
              "bqhgk,bqhgd->bkhd",
              ds_cast,
              q_t,
              preferred_element_type=jnp.float32,
          )
          return dq_new, (dk_new, dv_new)

        return jax.lax.cond(
            k_start <= q_end,
            compute_bwd,
            lambda _: (dq_carry, (dk_t, dv_t)),
            operand=None,
        )

      dq_t, (dk_next, dv_next) = jax.lax.scan(
          bwd_kv_tile,
          dq_init,
          (
              k_tiled,
              v_tiled,
              dk_acc,
              dv_acc,
              seg_k_tiled,
              local_k_tiled,
              kv_tile_indices,
          ),
      )
      return (dk_next, dv_next), dq_t.astype(q_in.dtype)

    (dk_fin, dv_fin), dq_tiled = jax.lax.scan(
        bwd_q_tile,
        (dk_init, dv_init),
        (
            q_tiled,
            do_tiled,
            lse_tiled,
            delta_tiled,
            mask_tiled,
            seg_q_tiled,
            local_q_tiled,
            q_tile_indices,
        ),
    )
    dq = _constrain(
        dq_tiled.transpose(1, 0, 2, 3, 4, 5).reshape(b_loc, s_q_loc, h_q_loc, d),
        b_spec,
        None,
        tp_spec,
        None,
    )
    dk_full = dk_fin.transpose(1, 0, 2, 3, 4).reshape(b_loc, s_kv, h_kv, d)
    dv_full = dv_fin.transpose(1, 0, 2, 3, 4).reshape(b_loc, s_kv, h_kv, d)
    if use_sharded_kv:
      dk = jax.lax.psum_scatter(dk_full, axis_name=seq_axis_name, scatter_dimension=1, tiled=True).astype(k_in.dtype)
      dv = jax.lax.psum_scatter(dv_full, axis_name=seq_axis_name, scatter_dimension=1, tiled=True).astype(v_in.dtype)
    else:
      dk = _constrain(dk_full.astype(k_in.dtype), b_spec, None, tp_spec, None)
      dv = _constrain(dv_full.astype(v_in.dtype), b_spec, None, tp_spec, None)
    return dq, dk, dv, None, None, None, None, None

  _kernel.defvjp(_fwd, _bwd)
  if run_in_shard_map:
    shmap_len = length_spec if use_q_seq_shard_map else None
    out_pad = jax.shard_map(
        _kernel,
        mesh=shmap_mesh,
        in_specs=(
            pspec(b_spec, shmap_len, tp_spec, None),
            pspec(b_spec, kv_seq_spec, tp_spec, None),
            pspec(b_spec, kv_seq_spec, tp_spec, None),
            pspec(b_spec, shmap_len, None),
            pspec(b_spec, shmap_len),
            pspec(b_spec, shmap_len),
            pspec(b_spec, None),
            pspec(b_spec, None),
        ),
        out_specs=pspec(b_spec, shmap_len, tp_spec, None),
        check_vma=False,
    )(q, k, v, packed_mask, seg_q, local_pos_q, seg_k, local_pos_k)
  else:
    out_pad = _kernel(q, k, v, packed_mask, seg_q, local_pos_q, seg_k, local_pos_k)
  if pad_len > 0:
    out_pad = out_pad[:, :s, :, :]
  return out_pad.reshape(b, s, h_q * d)
