# Copyright 2023–2026 Google LLC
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

"""LingBot-VA causal video-action transformer in pure Flax NNX (MaxText-M3).

Ports `Robbyant/lingbot-va`'s `WanTransformer3DModel` (`wan_va/modules/model.py`):
- 30 shared Wan 2.2 DiT blocks (`attn1` self-attention with rolling KV cache, `attn2` UMT5 cross-attention,
  `ffn` GELU MLP, per-token AdaLN modulation).
- Video stream (`patch_embedding_mlp` -> blocks -> `proj_out`, `condition_embedder`).
- Action stream (`action_embedder` -> blocks -> `action_proj_out`, `condition_embedder_action`).
- Explicit `grid_id` 3D RoPE supporting video `(f, h, w)` and action `(f + frac, -1, -1)` coordinates.
- Purely functional `LingBotVAKVCache` pytree so multi-chunk rollouts run statically inside `jax.jit`.
"""

import dataclasses
import math
from typing import Any, Callable, Optional, Sequence, Tuple

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from maxtext.m3.core.sharding import Sharding
from maxtext.m3.kernels.diffusers import short_kv_cross_attention
from maxtext.m3.models.wan.transformer_wan import (
    AttentionOp,
    FP32LayerNorm,
    PixArtAlphaTextProjection,
    TimestepEmbedding,
    Timesteps,
    WanFeedForward,
    _bf16_cotangent_barrier,
    _pad_axis,
    _splash_block_sizes,
    tokamax_splash,
    tokamax_splash_mask,
)
from maxtext.m3.models.wan.utils_wan import BlockSizes, constrain, param_metadata
import numpy as np

# =============================================================================
# 1. Grid IDs, Patching, and Functional KV Cache Helpers
# =============================================================================


def get_mesh_id(
    f: int,
    h: int,
    w: int,
    t: int,
    f_w: int = 1,
    f_shift: int = 0,
    action: bool = False,
) -> np.ndarray:
  """Builds 4 x (f*h*w) RoPE grid coordinates matching `wan_va.utils.utils.get_mesh_id`."""
  f_idx = np.arange(f_shift, f + f_shift, dtype=np.float32) * f_w
  h_idx = np.arange(h, dtype=np.float32)
  w_idx = np.arange(w, dtype=np.float32)
  ff, hh, ww = np.meshgrid(f_idx, h_idx, w_idx, indexing="ij")
  if action:
    ff_offset = (np.cumsum(np.ones((h,), dtype=np.float32)) / (h + 1)).reshape(1, -1, 1)
    ff = ff + ff_offset
    hh = np.full_like(hh, -1.0)
    ww = np.full_like(ww, -1.0)
  grid = np.stack([ff, hh, ww], axis=0).reshape(3, -1)
  modality = np.full((1, grid.shape[1]), float(t), dtype=np.float32)
  return np.concatenate([grid, modality], axis=0)


def data_seq_to_patch(
    patch_size: Sequence[int],
    data_seq: jax.Array,
    latent_num_frames: int,
    latent_height: int,
    latent_width: int,
    batch_size: int = 1,
) -> jax.Array:
  """Unpatches `(B, L * p_t * p_h * p_w, C)` -> `(B, C, F, H, W)` matching `wan_va.utils.utils.data_seq_to_patch`."""
  p_t, p_h, p_w = patch_size
  f_out = latent_num_frames // p_t
  h_out = latent_height // p_h
  w_out = latent_width // p_w
  x = data_seq.reshape(batch_size, f_out, h_out, w_out, p_t, p_h, p_w, -1)
  x = jnp.transpose(x, (0, 7, 1, 4, 2, 5, 3, 6))
  return x.reshape(batch_size, -1, latent_num_frames, latent_height, latent_width)


def _build_teacher_forcing_mask_np(
    latent_shape: Sequence[int],
    action_shape: Sequence[int],
    chunk_size: int,
    window_size: int,
    patch_size: Sequence[int],
) -> np.ndarray:
  """Builds the static `(L, L)` NumPy boolean Teacher-Forcing causal self-attention mask."""
  _, _, l_f, l_h, l_w = latent_shape
  _, _, a_f, a_h, a_w = action_shape
  v_spatial = (l_h // patch_size[1]) * (l_w // patch_size[2])
  a_spatial = a_h * a_w

  vid_fid = np.repeat((np.arange(l_f // patch_size[0], dtype=np.int32) // chunk_size) * 2, v_spatial)
  act_fid = np.repeat((np.arange(a_f, dtype=np.int32) // chunk_size) * 2 + 1, a_spatial)
  frame_ids = np.concatenate([vid_fid, vid_fid, act_fid, act_fid], axis=0)

  l_v = vid_fid.shape[0]
  l_a = act_fid.shape[0]
  noise_ids = np.concatenate(
      [
          np.zeros((l_v,), dtype=np.int32),
          np.ones((l_v,), dtype=np.int32),
          np.zeros((l_a,), dtype=np.int32),
          np.ones((l_a,), dtype=np.int32),
      ],
      axis=0,
  )

  q_f, kv_f = frame_ids[:, None], frame_ids[None, :]
  q_n, kv_n = noise_ids[:, None], noise_ids[None, :]
  clean2clean = (q_n == 1) & (kv_n == 1) & (kv_f <= q_f)
  noise2clean = (q_n == 0) & (kv_n == 1) & (kv_f < q_f)
  noise2noise = (q_n == 0) & (kv_n == 0) & (kv_f == q_f)
  in_window = np.abs(q_f - kv_f) <= window_size
  return (clean2clean | noise2clean | noise2noise) & in_window


def build_teacher_forcing_mask(
    latent_shape: Sequence[int],
    action_shape: Sequence[int],
    chunk_size: int,
    window_size: int,
    patch_size: Sequence[int],
) -> jax.Array:
  """Builds the `(1, 1, L, L)` boolean Teacher-Forcing causal self-attention mask for `[V_noisy, V_clean, A_noisy, A_clean]`.

  Matches `FlexAttnFunc.init_mask` in `Robbyant/lingbot-va`:
  - Clean tokens attend causally to clean tokens (`kv_chunk <= q_chunk`).
  - Noisy tokens attend to strictly earlier clean tokens (`kv_chunk < q_chunk`) and noisy tokens in the same chunk.
  - All attention is bounded by `|q_chunk - kv_chunk| <= window_size`.
  """
  mask = _build_teacher_forcing_mask_np(latent_shape, action_shape, chunk_size, window_size, patch_size)
  return jnp.asarray(mask)[None, None, :, :]


def _splash_masked_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    mask_np: np.ndarray,
    *,
    scale: float,
    dtype: jnp.dtype,
    flash_block_sizes: Optional[BlockSizes],
    q_spec: P,
    residual_checkpoint_name: Optional[str] = "self_attn",
    segment_ids_1d: Optional[jax.Array] = None,
    key_prescaled: bool = False,
) -> jax.Array:
  """TPU SplashAttention with a static 2D NumPy boolean mask `(L, L)`, skipping masked-out tiles."""
  mesh = jax.sharding.get_abstract_mesh()
  # [B, S, H, D] -> [B, H, S, D] with K pre-scaled for SplashAttention.
  q = jnp.transpose(query, (0, 2, 1, 3))
  k = jnp.transpose(key, (0, 2, 1, 3))
  if not key_prescaled:
    k = k * jnp.asarray(scale, dtype=key.dtype)
  v = jnp.transpose(value, (0, 2, 1, 3))
  q_len, kv_len = q.shape[2], k.shape[2]
  block_sizes = dataclasses.replace(
      _splash_block_sizes(flash_block_sizes, q_len, kv_len, dtype),
      residual_checkpoint_name=residual_checkpoint_name,
  )
  q_block = max(block_sizes.block_q, block_sizes.block_q_dkv or 0)
  kv_block = max(block_sizes.block_kv, block_sizes.block_kv_dkv or 0)
  spec = P(q_spec[0], q_spec[1], None, None)

  def local_attention(lq, lk, lv, lseg=None):
    local_q, local_kv, head_dim = lq.shape[2], lk.shape[2], lq.shape[3]
    lq = _pad_axis(_pad_axis(lq, 2, q_block), 3, 128)
    lk = _pad_axis(_pad_axis(lk, 2, kv_block), 3, 128)
    lv = _pad_axis(_pad_axis(lv, 2, kv_block), 3, 128)
    mask_pad = np.zeros((lq.shape[2], lk.shape[2]), dtype=np.bool_)
    mask_pad[:local_q, :local_kv] = mask_np
    if lq.shape[2] > local_q:
      # Give padded query rows one valid key so softmax/bwd stays finite before slicing.
      mask_pad[local_q:, 0] = True
    kernel = tokamax_splash.make_splash_mha(
        mask=tokamax_splash_mask.NumpyMask(mask_pad),
        config=block_sizes,
        q_seq_shards=1,
        save_residuals=False,
    )
    if lseg is None:
      out = jax.vmap(kernel, in_axes=(0, 0, 0))(lq, lk, lv)
    else:
      q_pad = lq.shape[2] - local_q
      kv_pad = lk.shape[2] - local_kv
      q_seg = (
          jnp.concatenate([lseg, jnp.broadcast_to(lseg[:, :1], (lseg.shape[0], q_pad))], axis=1) if q_pad > 0 else lseg
      )
      kv_seg = (
          jnp.concatenate([lseg, jnp.full((lseg.shape[0], kv_pad), -1, dtype=lseg.dtype)], axis=1) if kv_pad > 0 else lseg
      )
      seg_ids = tokamax_splash.SegmentIds(q=q_seg, kv=kv_seg)
      out = jax.vmap(kernel, in_axes=(0, 0, 0, 0))(lq, lk, lv, seg_ids)
    return out[:, :, :local_q, :head_dim].astype(lq.dtype)

  if segment_ids_1d is None:
    out = jax.shard_map(local_attention, mesh=mesh, in_specs=(spec, spec, spec), out_specs=spec, check_vma=False)(q, k, v)
  else:
    seg_spec = P(q_spec[0], None)
    out = jax.shard_map(
        local_attention, mesh=mesh, in_specs=(spec, spec, spec, seg_spec), out_specs=spec, check_vma=False
    )(q, k, v, segment_ids_1d.astype(jnp.int32))
  out = jnp.transpose(out, (0, 2, 1, 3))
  return out.reshape(out.shape[0], out.shape[1], -1)


def _dense_dynamic_mask_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    fwd_mask_dict: dict[str, jax.Array],
    *,
    scale: float,
    block_size: int,
) -> jax.Array:
  """Dense fallback for dynamic sparse `MaskInfo` dicts (CPU unit tests and `attention='dot_product'`)."""
  batch, q_len, _, _ = query.shape
  kv_len = key.shape[1]
  q_blocks = q_len // block_size
  kv_blocks = kv_len // block_size

  def _reconstruct_one(m_dict):
    ar = m_dict["active_rows"]
    ac = m_dict["active_cols"]
    bm = m_dict["block_mask"]
    mn = m_dict["mask_next"]
    pb = m_dict["partial_mask_blocks"]
    n_act = m_dict["num_active_blocks"][0]
    idx = jnp.arange(ar.shape[0], dtype=jnp.int32)
    valid = idx < n_act
    full_blk = jnp.ones((block_size, block_size), dtype=jnp.bool_)
    zero_blk = jnp.zeros((block_size, block_size), dtype=jnp.bool_)

    def _step(grid, i):
      is_v = valid[i]
      r = jnp.clip(ar[i], 0, q_blocks - 1)
      c = jnp.clip(ac[i], 0, kv_blocks - 1)
      b_val = bm[i]
      p_idx = jnp.clip(mn[i].astype(jnp.int32), 0, pb.shape[0] - 1)
      tile = jnp.where(
          is_v & (b_val == 2),
          full_blk,
          jnp.where(is_v & (b_val == 1), pb[p_idx].astype(jnp.bool_), zero_blk),
      )
      grid = jnp.where(is_v & (b_val > 0), grid.at[r, c].set(tile), grid)
      return grid, None

    init_grid = jnp.zeros((q_blocks, kv_blocks, block_size, block_size), dtype=jnp.bool_)
    grid, _ = jax.lax.scan(_step, init_grid, idx)
    return jnp.transpose(grid, (0, 2, 1, 3)).reshape(q_len, kv_len)

  dense_mask = jax.vmap(_reconstruct_one)(fwd_mask_dict)  # (B, Q, KV)
  has_any = jnp.any(dense_mask, axis=-1)  # (B, Q)
  safe_mask = jnp.where(has_any[:, :, None], dense_mask, jnp.zeros_like(dense_mask).at[:, :, 0].set(True))
  out = jax.nn.dot_product_attention(
      query,
      key,
      value,
      mask=safe_mask[:, None, :, :],
      scale=scale,
  )
  out = jnp.where(has_any[:, :, None, None], out, jnp.zeros_like(out))
  return out.reshape(batch, q_len, -1).astype(query.dtype)


def _splash_dynamic_mask_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    fwd_mask_dict: dict[str, jax.Array],
    dkv_mask_dict: dict[str, jax.Array],
    *,
    scale: float,
    dtype: jnp.dtype,
    block_size: int,
    q_spec: P,
    residual_checkpoint_name: Optional[str] = "self_attn",
    key_prescaled: bool = False,
) -> jax.Array:
  """TPU SplashAttention with dynamic per-step compact sparse `MaskInfo` pytrees (zero recompilation)."""
  mesh = jax.sharding.get_abstract_mesh()
  q = jnp.transpose(query, (0, 2, 1, 3))
  k = jnp.transpose(key, (0, 2, 1, 3))
  if not key_prescaled:
    k = k * jnp.asarray(scale, dtype=key.dtype)
  v = jnp.transpose(value, (0, 2, 1, 3))
  block_sizes = BlockSizes(
      block_q=block_size,
      block_kv=block_size,
      block_kv_compute=block_size,
      block_q_dkv=block_size,
      block_kv_dkv=block_size,
      block_kv_dkv_compute=block_size,
      use_fused_bwd_kernel=True,
      use_base2_exp=(dtype == jnp.bfloat16),
      dq_reduction_steps=None,
      residual_checkpoint_name=residual_checkpoint_name,
  )
  spec = P(q_spec[0], q_spec[1], None, None)
  mask_spec = jax.tree.map(lambda _: P(q_spec[0]), fwd_mask_dict)
  default_mask_val = getattr(getattr(tokamax_splash, "base", None), "DEFAULT_MASK_VALUE", -2.381976426469702e38)

  def _dict_to_mask_info(d):
    return tokamax_splash.MaskInfo(
        mask_next=d["mask_next"],
        active_rows=d["active_rows"],
        active_cols=d["active_cols"],
        block_mask=d["block_mask"],
        num_active_blocks=d["num_active_blocks"],
        partial_mask_blocks=d["partial_mask_blocks"],
        q_sequence=None,
    )

  def local_attention(lq, lk, lv, lfwd, ldkv):
    head_dim = lq.shape[3]
    lq = _pad_axis(lq, 3, 128)
    lk = _pad_axis(lk, 3, 128)
    lv = _pad_axis(lv, 3, 128)

    def _run_one(q1, k1, v1, fwd1, dkv1):
      kernel = tokamax_splash.SplashAttentionKernel(
          _dict_to_mask_info(fwd1),
          _dict_to_mask_info(dkv1),
          config=block_sizes,
          is_mqa=False,
          save_residuals=False,
          mask_value=default_mask_val,
          mask_function=None,
          fwd_mask_sparsity=1.0,
          dkv_mask_sparsity=1.0,
      )
      return kernel(q1, k1, v1)

    out = jax.vmap(_run_one, in_axes=(0, 0, 0, 0, 0))(lq, lk, lv, lfwd, ldkv)
    return out[:, :, :, :head_dim].astype(lq.dtype)

  out = jax.shard_map(
      local_attention,
      mesh=mesh,
      in_specs=(spec, spec, spec, mask_spec, mask_spec),
      out_specs=spec,
      check_vma=False,
  )(q, k, v, fwd_mask_dict, dkv_mask_dict)
  out = jnp.transpose(out, (0, 2, 1, 3))
  return out.reshape(out.shape[0], out.shape[1], -1)


def _short_kv_cross_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    heads: int,
    scale: float,
    q_spec: P,
    kv_spec: P,
    residual_checkpoint_name: Optional[str] = None,
) -> jax.Array:
  """Unmasked cross-attention to short key sequences (<= 2048) via Pallas `short_kv_cross_attention`."""
  mesh = jax.sharding.get_abstract_mesh()
  q_spec3 = P(q_spec[0], q_spec[2], None)
  kv_spec3 = P(kv_spec[0], kv_spec[2], None)

  def local_attention(lq, lk, lv):
    return short_kv_cross_attention.short_kv_cross_attention(
        lq, lk, lv, scale=scale, heads=heads, residual_checkpoint_name=residual_checkpoint_name
    ).astype(lq.dtype)

  return jax.shard_map(
      local_attention, mesh=mesh, in_specs=(q_spec3, kv_spec3, kv_spec3), out_specs=q_spec3, check_vma=False
  )(query, key, value)


# =============================================================================
# 2. RoPE & Conditioning Embedder
# =============================================================================


class LingBotVARotaryPosEmbed(nnx.Module):
  """3D rotary positional embedding from explicit `(B, 4, L)` grid coordinates."""

  def __init__(self, attention_head_dim: int, theta: float = 10000.0):
    self.attention_head_dim = attention_head_dim
    self.theta = theta
    f_dim = attention_head_dim - 2 * (attention_head_dim // 3)
    h_dim = attention_head_dim // 3
    w_dim = attention_head_dim // 3
    # Compute base inverse frequencies in float64 (matching torch `.double()`), stored as static tuples
    # so `nnx.eval_shape` does not turn them into abstract `ShapeDtypeStruct`s in `rest_of_state`.
    self.f_freqs_base = tuple(
        float(x) for x in 1.0 / (theta ** (np.arange(0, f_dim, 2, dtype=np.float64)[: (f_dim // 2)] / f_dim))
    )
    self.h_freqs_base = tuple(
        float(x) for x in 1.0 / (theta ** (np.arange(0, h_dim, 2, dtype=np.float64)[: (h_dim // 2)] / h_dim))
    )
    self.w_freqs_base = tuple(
        float(x) for x in 1.0 / (theta ** (np.arange(0, w_dim, 2, dtype=np.float64)[: (w_dim // 2)] / w_dim))
    )

  def __call__(self, grid_ids: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Returns `(cos, sin)` each of shape `(B, L, 1, head_dim // 2)` in float32."""
    grid_f32 = grid_ids.astype(jnp.float32)
    f_freqs = grid_f32[:, 0, :, None] * jnp.asarray(self.f_freqs_base, dtype=jnp.float32)
    h_freqs = grid_f32[:, 1, :, None] * jnp.asarray(self.h_freqs_base, dtype=jnp.float32)
    w_freqs = grid_f32[:, 2, :, None] * jnp.asarray(self.w_freqs_base, dtype=jnp.float32)
    freqs = jnp.concatenate([f_freqs, h_freqs, w_freqs], axis=-1)  # (B, L, D//2)
    return jnp.cos(freqs)[:, :, None, :], jnp.sin(freqs)[:, :, None, :]


def _pair_swap_matrix(head_dim: int, dtype: jnp.dtype) -> jax.Array:
  """Exact `(head_dim, head_dim)` skew-symmetric pair-swap matrix `J` for interleaved RoPE.

  `(x @ J)[..., 2k] = -x[..., 2k+1]` and `(x @ J)[..., 2k+1] = +x[..., 2k]`.
  All entries are in `{-1, 0, +1}` (exact in both bfloat16 and float32), keeping the minor
  dimension at `head_dim` (128 on TPU) and avoiding `reshape(..., 64, 2)` `T(2,128)` relayouts.
  """
  j_np = np.zeros((head_dim, head_dim), dtype=np.float32)
  idx = np.arange(0, head_dim, 2)
  j_np[idx + 1, idx] = -1.0
  j_np[idx, idx + 1] = 1.0
  return jnp.asarray(j_np, dtype=dtype)


@jax.custom_vjp
def _apply_interleaved_rope_mxu(x: jax.Array, cos_dup: jax.Array, sin_dup: jax.Array) -> jax.Array:
  """Interleaved RoPE in `(..., head_dim)` lane-aligned layout with exact MXU pair-swap."""
  j_mat = _pair_swap_matrix(x.shape[-1], x.dtype)
  x_rot = jnp.einsum("...d,de->...e", x, j_mat, preferred_element_type=jnp.float32)
  return (x.astype(jnp.float32) * cos_dup + x_rot * sin_dup).astype(x.dtype)


def _apply_interleaved_rope_mxu_fwd(x: jax.Array, cos_dup: jax.Array, sin_dup: jax.Array):
  return _apply_interleaved_rope_mxu(x, cos_dup, sin_dup), (cos_dup, sin_dup)


def _apply_interleaved_rope_mxu_bwd(res, g: jax.Array):
  cos_dup, sin_dup = res
  g_bar = jax.lax.optimization_barrier(g)
  j_mat = _pair_swap_matrix(g_bar.shape[-1], g_bar.dtype)
  # Inverse rotation: R(theta)^T = R(-theta) -> g * cos - (g @ J) * sin.
  g_rot = jnp.einsum("...d,de->...e", g_bar, j_mat, preferred_element_type=jnp.float32)
  dx = (g_bar.astype(jnp.float32) * cos_dup - g_rot * sin_dup).astype(g.dtype)
  return dx, None, None


_apply_interleaved_rope_mxu.defvjp(_apply_interleaved_rope_mxu_fwd, _apply_interleaved_rope_mxu_bwd)


def _apply_interleaved_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
  """Applies interleaved complex rotary embedding matching `torch.view_as_complex(x) * polar(1, freqs)`."""
  head_dim = x.shape[-1]
  cos_dup = cos if cos.shape[-1] == head_dim else jnp.repeat(cos, 2, axis=-1)
  sin_dup = sin if sin.shape[-1] == head_dim else jnp.repeat(sin, 2, axis=-1)
  return _apply_interleaved_rope_mxu(x, cos_dup, sin_dup)


class LingBotVAConditionEmbedder(nnx.Module):
  """Per-token timestep and text conditioning embedder matching `WanTimeTextImageEmbedding`."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      time_freq_dim: int,
      time_proj_dim: int,
      text_embed_dim: int,
      include_text_embedder: bool = True,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Optional[Sharding] = None,
  ):
    self.timesteps_proj = Timesteps(dim=time_freq_dim, flip_sin_to_cos=True, freq_shift=0.0)
    self.time_embedder = TimestepEmbedding(
        rngs=rngs,
        in_channels=time_freq_dim,
        time_embed_dim=dim,
        dtype=jnp.float32,
        weights_dtype=jnp.float32,
        precision=precision,
        sharding=sharding,
    )
    self.time_proj = nnx.Linear(
        rngs=rngs,
        in_features=dim,
        out_features=time_proj_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.xavier_uniform(),
        kernel_metadata=param_metadata(sharding, "time_proj_kernel", ("embed", None)),
        bias_init=nnx.initializers.zeros,
        bias_metadata=param_metadata(sharding, "time_proj_bias", (None,)),
    )
    self.text_embedder = (
        PixArtAlphaTextProjection(
            rngs=rngs,
            in_features=text_embed_dim,
            hidden_size=dim,
            act_fn="gelu_tanh",
            dtype=dtype,
            weights_dtype=weights_dtype,
            precision=precision,
            sharding=sharding,
        )
        if include_text_embedder
        else None
    )

  def __call__(self, timestep: jax.Array, dtype: jnp.dtype) -> Tuple[jax.Array, jax.Array]:
    """Embeds `(B, L)` timesteps -> `(temb: (B, L, dim), timestep_proj: (B, L, time_proj_dim))`."""
    batch, seq_len = timestep.shape
    t_flat = timestep.reshape(-1)
    t_sin = self.timesteps_proj(t_flat).astype(jnp.float32)
    temb = self.time_embedder(t_sin).astype(dtype)
    timestep_proj = self.time_proj(nnx.silu(temb))
    return temb.reshape(batch, seq_len, -1), timestep_proj.reshape(batch, seq_len, -1)


# =============================================================================
# 3. Attention & Transformer Block
# =============================================================================


class LingBotVAAttention(nnx.Module):
  """Multi-head attention with QK RMSNorm, 3D RoPE, configurable `AttentionOp`, and optional KV cache."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      heads: int = 24,
      dim_head: int = 128,
      eps: float = 1e-6,
      attention: str = "dot_product",
      flash_min_seq_length: int = 4096,
      flash_block_sizes: Optional[BlockSizes] = None,
      mask_padding_tokens: bool = True,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Optional[Sharding] = None,
      ffn_seq_chunks: int = 1,
  ):
    self.heads = heads
    self.dim_head = dim_head
    self.inner_dim = heads * dim_head
    self.scale = dim_head**-0.5
    self.dtype = dtype
    self.attention = attention
    self.flash_min_seq_length = flash_min_seq_length
    self.flash_block_sizes = flash_block_sizes
    self.sharding = sharding
    self.attention_op = AttentionOp(
        sharding=sharding,
        attention_kernel="flash" if attention == "wan_flash" else attention,
        scale=self.scale,
        heads=heads,
        dim_head=dim_head,
        flash_min_seq_length=flash_min_seq_length,
        flash_block_sizes=flash_block_sizes,
        dtype=dtype,
        mask_padding_tokens=mask_padding_tokens,
    )

    self.query = nnx.Linear(
        rngs=rngs,
        in_features=dim,
        out_features=self.inner_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.xavier_uniform(),
        kernel_metadata=param_metadata(sharding, "attn_q_kernel", ("embed", "heads")),
        bias_init=nnx.initializers.zeros,
        bias_metadata=param_metadata(sharding, "attn_q_bias", ("heads",)),
    )
    self.key = nnx.Linear(
        rngs=rngs,
        in_features=dim,
        out_features=self.inner_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.xavier_uniform(),
        kernel_metadata=param_metadata(sharding, "attn_k_kernel", ("embed", "heads")),
        bias_init=nnx.initializers.zeros,
        bias_metadata=param_metadata(sharding, "attn_k_bias", ("heads",)),
    )
    self.value = nnx.Linear(
        rngs=rngs,
        in_features=dim,
        out_features=self.inner_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.xavier_uniform(),
        kernel_metadata=param_metadata(sharding, "attn_v_kernel", ("embed", "heads")),
        bias_init=nnx.initializers.zeros,
        bias_metadata=param_metadata(sharding, "attn_v_bias", ("heads",)),
    )
    self.norm_q = nnx.RMSNorm(
        num_features=self.inner_dim,
        epsilon=eps,
        use_scale=True,
        param_dtype=jnp.float32,
        dtype=jnp.float32,
        scale_init=nnx.initializers.ones,
        rngs=rngs,
    )
    self.norm_k = nnx.RMSNorm(
        num_features=self.inner_dim,
        epsilon=eps,
        use_scale=True,
        param_dtype=jnp.float32,
        dtype=jnp.float32,
        scale_init=nnx.initializers.ones,
        rngs=rngs,
    )
    self.proj_attn = nnx.Linear(
        rngs=rngs,
        in_features=self.inner_dim,
        out_features=dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.xavier_uniform(),
        kernel_metadata=param_metadata(sharding, "attn_out_kernel", ("heads", "embed")),
        bias_init=nnx.initializers.zeros,
        bias_metadata=param_metadata(sharding, "attn_out_bias", ("embed",)),
    )

  def __call__(
      self,
      q_in: jax.Array,
      k_in: jax.Array,
      v_in: jax.Array,
      rotary_emb: Optional[Tuple[jax.Array, jax.Array]] = None,
      layer_k_cache: Optional[jax.Array] = None,
      layer_v_cache: Optional[jax.Array] = None,
      cache_mask: Optional[jax.Array] = None,
      cache_slots: Optional[jax.Array] = None,
      attention_mask: Optional[jax.Array] = None,
      splash_mask_np: Optional[np.ndarray] = None,
      splash_segment_ids: Optional[jax.Array] = None,
      dynamic_mask_pair: Optional[Tuple[dict[str, jax.Array], dict[str, jax.Array], int]] = None,
  ) -> Tuple[jax.Array, Optional[jax.Array], Optional[jax.Array]]:
    batch, q_len, _ = q_in.shape
    kv_len = k_in.shape[1]

    use_splash_prescale = (
        layer_k_cache is None
        and self.attention in ("flash", "wan_flash")
        and q_len >= self.flash_min_seq_length
        and (dynamic_mask_pair is not None or splash_mask_np is not None)
    )
    is_self_attn = rotary_emb is not None
    q_tag = "query_proj" if is_self_attn else "ca_query_proj"
    k_tag = "key_proj" if is_self_attn else "ca_key_proj"
    v_tag = "value_proj" if is_self_attn else "ca_value_proj"
    query = checkpoint_name(
        _bf16_cotangent_barrier(self.norm_q(self.query(q_in).astype(jnp.float32)).astype(q_in.dtype)), q_tag
    )
    key_norm = self.norm_k(self.key(k_in).astype(jnp.float32))
    if use_splash_prescale:
      # Fold the Splash softmax scale into norm_k's fusion before RoPE (RoPE is linear) to avoid a separate
      # elementwise pass over transposed [B, H, S, D] keys.
      key_norm = key_norm * jnp.asarray(self.scale, jnp.float32)
    key = checkpoint_name(_bf16_cotangent_barrier(key_norm.astype(k_in.dtype)), k_tag)
    value = checkpoint_name(self.value(v_in), v_tag)

    # Under `wan_flash`, unmasked cross-attention to short text sequences (<= 2048) dispatches directly to
    # Pallas `short_kv_cross_attention` in 3D `[B, S, H*D]` layout (avoiding [B, H, S, D] transposes).
    kv_spec = self.attention_op.kv_spec
    if (
        rotary_emb is None
        and layer_k_cache is None
        and attention_mask is None
        and splash_mask_np is None
        and dynamic_mask_pair is None
        and self.attention == "wan_flash"
        and kv_len <= 2048
        and q_len != kv_len
        and self.dim_head == 128
        and kv_spec[2] is None
    ):
      out = _short_kv_cross_attention(
          query,
          key,
          value,
          heads=self.heads,
          scale=self.scale,
          q_spec=self.attention_op.q_spec,
          kv_spec=kv_spec,
      ).astype(query.dtype)
      out = checkpoint_name(self.proj_attn(out), "cross_attn_output")
      return out, None, None

    query = query.reshape(batch, q_len, self.heads, self.dim_head)
    key = key.reshape(batch, kv_len, self.heads, self.dim_head)
    value = value.reshape(batch, kv_len, self.heads, self.dim_head)

    if rotary_emb is not None:
      cos, sin = rotary_emb
      query = _apply_interleaved_rope(query, cos, sin)
      key = _apply_interleaved_rope(key, cos, sin)

    new_k_cache, new_v_cache = None, None
    attn_mask = attention_mask
    if layer_k_cache is not None and layer_v_cache is not None and cache_slots is not None:
      new_k_cache = layer_k_cache.at[:, cache_slots].set(key.astype(layer_k_cache.dtype))
      new_v_cache = layer_v_cache.at[:, cache_slots].set(value.astype(layer_v_cache.dtype))
      key_for_attn = new_k_cache.astype(query.dtype)
      val_for_attn = new_v_cache.astype(query.dtype)
      valid_mask = cache_mask.at[cache_slots].set(True)
      # Shape (B, total_tokens) boolean keep mask expected by `AttentionOp`.
      attn_mask = jnp.broadcast_to(valid_mask[None, :], (batch, valid_mask.shape[0]))
    else:
      key_for_attn = key
      val_for_attn = value

    if dynamic_mask_pair is not None:
      fwd_m, dkv_m, dyn_blk = dynamic_mask_pair
      if self.attention in ("flash", "wan_flash") and q_len >= self.flash_min_seq_length:
        out = _splash_dynamic_mask_attention(
            query,
            key_for_attn,
            val_for_attn,
            fwd_m,
            dkv_m,
            scale=self.scale,
            dtype=self.dtype,
            block_size=dyn_blk,
            q_spec=self.attention_op.q_spec,
            residual_checkpoint_name="self_attn" if rotary_emb is not None else "cross_attn",
            key_prescaled=use_splash_prescale,
        ).astype(query.dtype)
      else:
        out = _dense_dynamic_mask_attention(
            query,
            key_for_attn,
            val_for_attn,
            fwd_m,
            scale=self.scale,
            block_size=dyn_blk,
        ).astype(query.dtype)
    elif splash_mask_np is not None and self.attention in ("flash", "wan_flash") and q_len >= self.flash_min_seq_length:
      out = _splash_masked_attention(
          query,
          key_for_attn,
          val_for_attn,
          splash_mask_np,
          scale=self.scale,
          dtype=self.dtype,
          flash_block_sizes=self.flash_block_sizes,
          q_spec=self.attention_op.q_spec,
          residual_checkpoint_name="self_attn",
          segment_ids_1d=splash_segment_ids,
          key_prescaled=use_splash_prescale,
      ).astype(query.dtype)
    elif attn_mask is not None and attn_mask.ndim == 4:
      # 4D Teacher-Forcing causal mask `(1 or B, 1, Q, KV)` used during training.
      out = jax.nn.dot_product_attention(
          query,
          key_for_attn,
          val_for_attn,
          mask=attn_mask,
          scale=self.scale,
      )
      out = out.reshape(batch, q_len, self.inner_dim).astype(query.dtype)
    else:
      # `AttentionOp` expects [B, H, S, D] and returns [B, S, H * D].
      out = self.attention_op.apply_attention(
          jnp.transpose(query, (0, 2, 1, 3)),
          jnp.transpose(key_for_attn, (0, 2, 1, 3)),
          jnp.transpose(val_for_attn, (0, 2, 1, 3)),
          attention_mask=attn_mask,
      ).astype(query.dtype)
    out_tag = "attn_output" if rotary_emb is not None else "cross_attn_output"
    out = checkpoint_name(self.proj_attn(out), out_tag)
    return out, new_k_cache, new_v_cache


class LingBotVATransformerBlock(nnx.Module):
  """Single Wan-style DiT block with per-token AdaLN modulation and KV-cached self-attention."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      ffn_dim: int,
      num_heads: int,
      cross_attn_norm: bool = True,
      eps: float = 1e-6,
      attention: str = "dot_product",
      flash_min_seq_length: int = 4096,
      flash_block_sizes: Optional[BlockSizes] = None,
      mask_padding_tokens: bool = True,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Optional[Sharding] = None,
      ffn_seq_chunks: int = 1,
  ):
    self.sharding = sharding
    self.norm1 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False)
    self.attn1 = LingBotVAAttention(
        rngs=rngs,
        dim=dim,
        heads=num_heads,
        dim_head=dim // num_heads,
        eps=eps,
        attention=attention,
        flash_min_seq_length=flash_min_seq_length,
        flash_block_sizes=flash_block_sizes,
        mask_padding_tokens=mask_padding_tokens,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        sharding=sharding,
    )
    self.attn2 = LingBotVAAttention(
        rngs=rngs,
        dim=dim,
        heads=num_heads,
        dim_head=dim // num_heads,
        eps=eps,
        attention=attention,
        flash_min_seq_length=flash_min_seq_length,
        flash_block_sizes=flash_block_sizes,
        mask_padding_tokens=mask_padding_tokens,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        sharding=sharding,
    )
    self.norm2 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=cross_attn_norm)
    self.ffn = WanFeedForward(
        rngs=rngs,
        dim=dim,
        inner_dim=ffn_dim,
        activation_fn="gelu-approximate",
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        sharding=sharding,
        seq_chunks=ffn_seq_chunks,
    )
    self.norm3 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False)
    self.adaln_scale_shift_table = nnx.Param(
        jax.random.normal(rngs.params(), (1, 6, dim), dtype=jnp.float32) / (dim**0.5)
    )

  def __call__(
      self,
      hidden_states: jax.Array,
      encoder_hidden_states: jax.Array,
      temb: jax.Array,
      rotary_emb: Tuple[jax.Array, jax.Array],
      layer_k_cache: Optional[jax.Array] = None,
      layer_v_cache: Optional[jax.Array] = None,
      cache_mask: Optional[jax.Array] = None,
      cache_slots: Optional[jax.Array] = None,
      self_attn_mask: Optional[jax.Array] = None,
      cross_attn_mask: Optional[jax.Array] = None,
      splash_mask_np: Optional[np.ndarray] = None,
      splash_segment_ids: Optional[jax.Array] = None,
      dynamic_sa_mask_pair: Optional[Tuple[dict[str, jax.Array], dict[str, jax.Array], int]] = None,
      dynamic_ca_mask_pair: Optional[Tuple[dict[str, jax.Array], dict[str, jax.Array], int]] = None,
      frame_token_idx: Optional[jax.Array] = None,
      packed_layout: Optional[Tuple[int, int, int, int]] = None,
      unpacked_layout: Optional[Tuple[int, int, int, int]] = None,
  ) -> Tuple[jax.Array, Optional[jax.Array], Optional[jax.Array]]:
    hidden_states = constrain(
        self.sharding, hidden_states, "hidden_states", ("activation_batch", "activation_length", "activation_embed")
    )
    hidden_states = checkpoint_name(hidden_states, "hidden_states")
    # temb: (B, L_or_F, 6, C); adaln_scale_shift_table: (1, 6, C) -> (B, L_or_F, 6, C).
    # Computing the fp32 AdaLN table per frame (F << L) avoids materializing a giant (B, L, 6, C) fp32 tensor
    # in every layer. When `packed_layout` or `unpacked_layout` is supplied, apply per-frame modulation directly
    # on `(B, F, spatial, C)` slices via pure `(B, F, 1, C)` broadcast so XLA neither lowers
    # `lax.gather`/`scatter_add` nor hoists materialized `(B, S, C)` fp32 modulation buffers across layers.
    table = self.adaln_scale_shift_table[...][None, :, :, :] + temb.astype(jnp.float32)

    def _mod(i: int) -> jax.Array:
      t = table[:, :, i, :]
      return t[:, frame_token_idx, :] if frame_token_idx is not None else t

    def _apply_shift_scale(x: jax.Array, shift_i: int, scale_i: int) -> jax.Array:
      if unpacked_layout is not None:
        f_v, v_sp, f_a, a_sp = unpacked_layout
        b, _, c = x.shape
        v2 = 2 * f_v * v_sp
        xv = x[:, :v2, :].reshape(b, 2 * f_v, v_sp, c)
        xa = x[:, v2:, :].reshape(b, 2 * f_a, a_sp, c)
        sh_v, sh_a = table[:, : 2 * f_v, shift_i, :], table[:, 2 * f_v :, shift_i, :]
        sc_v, sc_a = table[:, : 2 * f_v, scale_i, :], table[:, 2 * f_v :, scale_i, :]
        ov = (xv * (1.0 + sc_v[:, :, None, :]) + sh_v[:, :, None, :]).reshape(b, v2, c)
        oa = (xa * (1.0 + sc_a[:, :, None, :]) + sh_a[:, :, None, :]).reshape(b, 2 * f_a * a_sp, c)
        return jnp.concatenate([ov, oa], axis=1)
      if packed_layout is None:
        return x * (1.0 + _mod(scale_i)) + _mod(shift_i)
      l_f, v_sp, a_sp, tail_pad = packed_layout
      b, _, c = x.shape
      hpf = v_sp + a_sp
      half = l_f * hpf
      sh_cv, sh_ca, sh_nv, sh_na = jnp.split(table[:, : 4 * l_f, shift_i, :], 4, axis=1)
      sc_cv, sc_ca, sc_nv, sc_na = jnp.split(table[:, : 4 * l_f, scale_i, :], 4, axis=1)
      sh_v = jnp.concatenate([sh_cv, sh_nv], axis=1)[:, :, None, :]
      sh_a = jnp.concatenate([sh_ca, sh_na], axis=1)[:, :, None, :]
      sc_v = jnp.concatenate([sc_cv, sc_nv], axis=1)[:, :, None, :]
      sc_a = jnp.concatenate([sc_ca, sc_na], axis=1)[:, :, None, :]
      xm = x[:, : 2 * half, :].reshape(b, 2 * l_f, hpf, c)
      ov = (xm[:, :, :v_sp, :].astype(jnp.float32) * (1.0 + sc_v) + sh_v).astype(x.dtype)
      oa = (xm[:, :, v_sp:, :].astype(jnp.float32) * (1.0 + sc_a) + sh_a).astype(x.dtype)
      out = jnp.concatenate([ov, oa], axis=2).reshape(b, 2 * half, c)
      if tail_pad > 0:
        out = jnp.concatenate([out, x[:, 2 * half :, :]], axis=1)
      return out

    def _apply_gate_residual(residual: jax.Array, x: jax.Array, gate_i: int) -> jax.Array:
      if unpacked_layout is not None:
        f_v, v_sp, f_a, a_sp = unpacked_layout
        b, _, c = x.shape
        v2 = 2 * f_v * v_sp
        rv = residual[:, :v2, :].reshape(b, 2 * f_v, v_sp, c)
        ra = residual[:, v2:, :].reshape(b, 2 * f_a, a_sp, c)
        xv = x[:, :v2, :].reshape(b, 2 * f_v, v_sp, c)
        xa = x[:, v2:, :].reshape(b, 2 * f_a, a_sp, c)
        g_v, g_a = table[:, : 2 * f_v, gate_i, :], table[:, 2 * f_v :, gate_i, :]
        ov = (rv + xv * g_v[:, :, None, :]).reshape(b, v2, c)
        oa = (ra + xa * g_a[:, :, None, :]).reshape(b, 2 * f_a * a_sp, c)
        return jnp.concatenate([ov, oa], axis=1)
      if packed_layout is None:
        return residual + x * _mod(gate_i)
      l_f, v_sp, a_sp, tail_pad = packed_layout
      b, _, c = x.shape
      hpf = v_sp + a_sp
      half = l_f * hpf
      g_cv, g_ca, g_nv, g_na = jnp.split(table[:, : 4 * l_f, gate_i, :], 4, axis=1)
      g_v = jnp.concatenate([g_cv, g_nv], axis=1)[:, :, None, :]
      g_a = jnp.concatenate([g_ca, g_na], axis=1)[:, :, None, :]
      rm = residual[:, : 2 * half, :].reshape(b, 2 * l_f, hpf, c)
      xm = x[:, : 2 * half, :].reshape(b, 2 * l_f, hpf, c)
      ov = (rm[:, :, :v_sp, :].astype(jnp.float32) + xm[:, :, :v_sp, :].astype(jnp.float32) * g_v).astype(residual.dtype)
      oa = (rm[:, :, v_sp:, :].astype(jnp.float32) + xm[:, :, v_sp:, :].astype(jnp.float32) * g_a).astype(residual.dtype)
      out = jnp.concatenate([ov, oa], axis=2).reshape(b, 2 * half, c)
      if tail_pad > 0:
        out = jnp.concatenate([out, residual[:, 2 * half :, :]], axis=1)
      return out

    # 1. Self-attention
    if packed_layout is not None:
      norm_h = _apply_shift_scale(self.norm1(hidden_states), 0, 1)
    else:
      norm_h = _apply_shift_scale(self.norm1(hidden_states.astype(jnp.float32)), 0, 1).astype(hidden_states.dtype)
    attn_out, new_k_cache, new_v_cache = self.attn1(
        norm_h,
        norm_h,
        norm_h,
        rotary_emb=rotary_emb,
        layer_k_cache=layer_k_cache,
        layer_v_cache=layer_v_cache,
        cache_mask=cache_mask,
        cache_slots=cache_slots,
        attention_mask=self_attn_mask,
        splash_mask_np=splash_mask_np,
        splash_segment_ids=splash_segment_ids,
        dynamic_mask_pair=dynamic_sa_mask_pair,
    )
    if packed_layout is not None:
      hidden_states = _apply_gate_residual(hidden_states, _bf16_cotangent_barrier(attn_out), 2)
    else:
      hidden_states = _apply_gate_residual(hidden_states.astype(jnp.float32), attn_out.astype(jnp.float32), 2).astype(
          hidden_states.dtype
      )

    # 2. Cross-attention
    norm_h = (
        self.norm2(hidden_states)
        if packed_layout is not None
        else self.norm2(hidden_states.astype(jnp.float32)).astype(hidden_states.dtype)
    )
    cross_out, _, _ = self.attn2(
        norm_h,
        encoder_hidden_states,
        encoder_hidden_states,
        rotary_emb=None,
        attention_mask=cross_attn_mask,
        dynamic_mask_pair=dynamic_ca_mask_pair,
    )
    hidden_states = hidden_states + cross_out

    # 3. Feed-forward
    if packed_layout is not None:
      norm_h = _apply_shift_scale(self.norm3(hidden_states), 3, 4)
      ff_out = checkpoint_name(_bf16_cotangent_barrier(self.ffn(norm_h, deterministic=True)), "ffn_output")
      hidden_states = _apply_gate_residual(hidden_states, ff_out, 5)
    else:
      norm_h = _apply_shift_scale(self.norm3(hidden_states.astype(jnp.float32)), 3, 4).astype(hidden_states.dtype)
      ff_out = checkpoint_name(self.ffn(norm_h, deterministic=True), "ffn_output")
      hidden_states = _apply_gate_residual(hidden_states.astype(jnp.float32), ff_out.astype(jnp.float32), 5).astype(
          hidden_states.dtype
      )
    return hidden_states, new_k_cache, new_v_cache


# =============================================================================
# 4. Top-Level LingBotVATransformer
# =============================================================================


class LingBotVATransformer(nnx.Module):
  """Causal video-action DiT (pure NNX port of `robbyant/lingbot-va-base` `WanTransformer3DModel`)."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      patch_size: Sequence[int] = (1, 2, 2),
      num_attention_heads: int = 24,
      attention_head_dim: int = 128,
      in_channels: int = 48,
      out_channels: int = 48,
      action_dim: int = 30,
      text_dim: int = 4096,
      freq_dim: int = 256,
      ffn_dim: int = 14336,
      num_layers: int = 30,
      cross_attn_norm: bool = True,
      eps: float = 1e-6,
      rope_max_seq_len: int = 1024,
      pos_embed_seq_len: Optional[int] = None,
      attention: str = "dot_product",
      flash_min_seq_length: int = 4096,
      flash_block_sizes: Optional[BlockSizes] = None,
      mask_padding_tokens: bool = True,
      remat_policy: Optional[Callable] = None,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Optional[Sharding] = None,
      mesh: Optional[jax.sharding.Mesh] = None,
      scan_layers: bool = False,
      ffn_seq_chunks: int = 1,
  ):
    del pos_embed_seq_len, rope_max_seq_len, mesh
    if scan_layers:
      raise NotImplementedError("LingBotVATransformer does not support scan_layers=True.")
    self.patch_size = tuple(patch_size)
    self.num_attention_heads = num_attention_heads
    self.attention_head_dim = attention_head_dim
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.action_dim = action_dim
    self.num_layers = num_layers
    self.dtype = dtype
    self.sharding = sharding
    self.remat_policy = remat_policy
    inner_dim = num_attention_heads * attention_head_dim

    self.rope = LingBotVARotaryPosEmbed(attention_head_dim=attention_head_dim)
    self.patch_embedding_mlp = nnx.Linear(
        rngs=rngs,
        in_features=in_channels * math.prod(self.patch_size),
        out_features=inner_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.xavier_uniform(),
        kernel_metadata=param_metadata(sharding, "patch_emb_kernel", (None, "embed")),
        bias_init=nnx.initializers.zeros,
        bias_metadata=param_metadata(sharding, "patch_emb_bias", ("embed",)),
    )
    self.action_embedder = nnx.Linear(
        rngs=rngs,
        in_features=action_dim,
        out_features=inner_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.xavier_uniform(),
        kernel_metadata=param_metadata(sharding, "action_emb_kernel", (None, "embed")),
        bias_init=nnx.initializers.zeros,
        bias_metadata=param_metadata(sharding, "action_emb_bias", ("embed",)),
    )
    self.condition_embedder = LingBotVAConditionEmbedder(
        rngs=rngs,
        dim=inner_dim,
        time_freq_dim=freq_dim,
        time_proj_dim=inner_dim * 6,
        text_embed_dim=text_dim,
        dtype=dtype,
        weights_dtype=jnp.float32,
        precision=precision,
        sharding=sharding,
    )
    self.condition_embedder_action = LingBotVAConditionEmbedder(
        rngs=rngs,
        dim=inner_dim,
        time_freq_dim=freq_dim,
        time_proj_dim=inner_dim * 6,
        text_embed_dim=text_dim,
        include_text_embedder=False,
        dtype=dtype,
        weights_dtype=jnp.float32,
        precision=precision,
        sharding=sharding,
    )
    self.blocks = nnx.List(
        [
            LingBotVATransformerBlock(
                rngs=rngs,
                dim=inner_dim,
                ffn_dim=ffn_dim,
                num_heads=num_attention_heads,
                cross_attn_norm=cross_attn_norm,
                eps=eps,
                attention=attention,
                flash_min_seq_length=flash_min_seq_length,
                flash_block_sizes=flash_block_sizes,
                mask_padding_tokens=mask_padding_tokens,
                dtype=dtype,
                weights_dtype=weights_dtype,
                precision=precision,
                sharding=sharding,
                ffn_seq_chunks=ffn_seq_chunks,
            )
            for _ in range(num_layers)
        ]
    )
    self.norm_out = FP32LayerNorm(rngs=rngs, dim=inner_dim, eps=eps, elementwise_affine=False)
    self.proj_out = nnx.Linear(
        rngs=rngs,
        in_features=inner_dim,
        out_features=out_channels * math.prod(self.patch_size),
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.xavier_uniform(),
        kernel_metadata=param_metadata(sharding, "proj_out_kernel", ("embed", None)),
        bias_init=nnx.initializers.zeros,
        bias_metadata=param_metadata(sharding, "proj_out_bias", (None,)),
    )
    self.action_proj_out = nnx.Linear(
        rngs=rngs,
        in_features=inner_dim,
        out_features=action_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_init=nnx.initializers.xavier_uniform(),
        kernel_metadata=param_metadata(sharding, "action_proj_out_kernel", ("embed", None)),
        bias_init=nnx.initializers.zeros,
        bias_metadata=param_metadata(sharding, "action_proj_out_bias", (None,)),
    )
    self.scale_shift_table = nnx.Param(
        jax.random.normal(rngs.params(), (1, 2, inner_dim), dtype=jnp.float32) / (inner_dim**0.5)
    )

  @staticmethod
  def text_embedding_shape(config: dict, batch: int, max_sequence_length: int) -> Tuple[int, int, int]:
    """Shape of `encoder_hidden_states` expected by this transformer (`loop_diffusers` hook)."""
    return (batch, max_sequence_length, int(config["text_dim"]))

  def _maybe_remat(self, layer_forward: Callable) -> Callable:
    """Wraps a block forward pass with `nnx.remat` when `remat_policy` is configured."""
    if self.remat_policy is None:
      return layer_forward
    return nnx.remat(layer_forward, prevent_cse=True, policy=self.remat_policy)

  def _embed_video(self, latents: jax.Array) -> jax.Array:
    """Patches `(B, C, F, H, W)` -> `(B, F'*H'*W', C*p1*p2*p3)` and applies `patch_embedding_mlp`."""
    p1, p2, p3 = self.patch_size
    b, c, f, h, w = latents.shape
    x = latents.reshape(b, c, f // p1, p1, h // p2, p2, w // p3, p3)
    x = jnp.transpose(x, (0, 2, 4, 6, 1, 3, 5, 7))
    x = x.reshape(b, (f // p1) * (h // p2) * (w // p3), c * p1 * p2 * p3)
    return self.patch_embedding_mlp(x)

  def _embed_action(self, actions: jax.Array) -> jax.Array:
    """Flattens `(B, C, F, H, W)` -> `(B, F*H*W, C)` and applies `action_embedder`."""
    b, c, f, h, w = actions.shape
    x = jnp.transpose(actions, (0, 2, 3, 4, 1)).reshape(b, f * h * w, c)
    return self.action_embedder(x)

  def _prepare_inputs(
      self,
      noisy_latents: jax.Array,
      timesteps: jax.Array,
      *,
      action_mode: bool,
      per_frame: bool = False,
  ) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Embeds modality tokens and per-frame (or per-token) timestep conditioning for video or action mode."""
    if action_mode:
      hidden_states = self._embed_action(noisy_latents)
      repeat_spatial = noisy_latents.shape[-2] * noisy_latents.shape[-1]
      cond_embedder = self.condition_embedder_action
    else:
      hidden_states = self._embed_video(noisy_latents)
      repeat_spatial = (noisy_latents.shape[-2] // self.patch_size[1]) * (noisy_latents.shape[-1] // self.patch_size[2])
      cond_embedder = self.condition_embedder
    if per_frame:
      temb, timestep_proj = cond_embedder(timesteps, dtype=hidden_states.dtype)
    else:
      token_timesteps = jnp.repeat(timesteps, repeat_spatial, axis=1)
      temb, timestep_proj = cond_embedder(token_timesteps, dtype=hidden_states.dtype)
    timestep_proj = timestep_proj.reshape(timestep_proj.shape[0], timestep_proj.shape[1], 6, -1)
    return hidden_states, temb, timestep_proj

  def _project_outputs(self, hidden_states: jax.Array, *, action_mode: bool) -> jax.Array:
    """Projects final hidden states to action predictions or unpatched video tokens."""
    if action_mode:
      return self.action_proj_out(hidden_states)
    output = self.proj_out(hidden_states)
    n_patch = math.prod(self.patch_size)
    return output.reshape(output.shape[0], output.shape[1] * n_patch, self.out_channels)

  def __call__(
      self,
      noisy_latents: jax.Array,
      timesteps: jax.Array,
      text_emb: jax.Array,
      grid_id: jax.Array,
      *,
      action_mode: bool = False,
      kv_cache: Optional[Any] = None,
      update_cache: int = 0,
  ) -> Tuple[jax.Array, Optional[Any]]:
    """Forward pass for one video (`action_mode=False`) or action (`action_mode=True`) chunk.

    Args:
      noisy_latents: `(B, C, F, H, W)` video latents (`C=48`) or actions (`C=action_dim`).
      timesteps: `(B, F)` per-frame timesteps.
      text_emb: `(B, L_text, text_dim)` UMT5 text embeddings.
      grid_id: `(B, 4, L)` 3D RoPE grid coordinates from `get_mesh_id`.
      action_mode: If True, run action stream; otherwise video stream.
      kv_cache: Optional `RollingKVCache` (from `pipeline_utils`) from previous chunks.
      update_cache: `KVCacheUpdateMode` int (`0`=read-only, `1`=commit predicted, `2`=commit observed).

    Returns:
      `(output, next_kv_cache)` where `output` has shape `(B, L * prod(patch_size), out_channels)` for video
      or `(B, L, action_dim)` for action, and `next_kv_cache` is updated when `update_cache > 0`.
    """
    cache_mode = int(update_cache)
    hidden_states, temb, timestep_proj = self._prepare_inputs(noisy_latents, timesteps, action_mode=action_mode)
    hidden_states = constrain(
        self.sharding, hidden_states, "hidden_states", ("activation_batch", "activation_length", "activation_embed")
    )
    # Text always uses `condition_embedder.text_embedder` (even in action mode).
    text_hidden_states = self.condition_embedder.text_embedder(text_emb)
    rotary_emb = self.rope(grid_id)

    cache_slots = kv_cache.allocate_slots(hidden_states.shape[1]) if kv_cache is not None else None
    should_commit = kv_cache is not None and cache_mode > 0
    new_k_layers = []
    new_v_layers = []

    for i, block in enumerate(self.blocks):
      layer_k = kv_cache.k[i] if kv_cache is not None else None
      layer_v = kv_cache.v[i] if kv_cache is not None else None
      layer_mask = kv_cache.mask if kv_cache is not None else None
      hidden_states, new_k, new_v = block(
          hidden_states,
          text_hidden_states,
          timestep_proj,
          rotary_emb,
          layer_k_cache=layer_k,
          layer_v_cache=layer_v,
          cache_mask=layer_mask,
          cache_slots=cache_slots,
      )
      if should_commit:
        new_k_layers.append(new_k)
        new_v_layers.append(new_v)

    table = self.scale_shift_table[...][None, :, :, :] + temb.astype(jnp.float32)[:, :, None, :]
    shift, scale = table[:, :, 0, :], table[:, :, 1, :]
    hidden_states = (self.norm_out(hidden_states.astype(jnp.float32)) * (1.0 + scale) + shift).astype(hidden_states.dtype)
    output = self._project_outputs(hidden_states, action_mode=action_mode)

    next_cache = (
        kv_cache.commit(
            new_k_layers,
            new_v_layers,
            cache_slots,
            is_pred=(cache_mode == 1),
        )
        if should_commit
        else kv_cache
    )
    return output, next_cache

  def forward_train(
      self,
      noisy_latents: jax.Array,
      cond_latents: jax.Array,
      video_timesteps: jax.Array,
      video_cond_timesteps: jax.Array,
      noisy_actions: jax.Array,
      cond_actions: jax.Array,
      action_timesteps: jax.Array,
      action_cond_timesteps: jax.Array,
      text_emb: jax.Array,
      video_grid_id: Optional[jax.Array] = None,
      action_grid_id: Optional[jax.Array] = None,
      latent_mask: Optional[jax.Array] = None,
      *,
      chunk_size: int = 4,
      window_size: int = 30,
  ) -> Tuple[jax.Array, jax.Array]:
    """Teacher-Forced joint video+action training forward pass (ports `WanTransformer3DModel.forward_train`).

    Concatenates `[noisy_video, cond_video, noisy_action, cond_action]` along the sequence axis with a
    block-causal Teacher-Forcing self-attention mask, runs all transformer blocks (under `remat_policy` if
    configured), and returns 5D `(video_pred, action_pred)` matching `noisy_latents` / `noisy_actions` shapes.
    """
    b, _, l_f, l_h, l_w = noisy_latents.shape
    _, _, a_f, a_h, a_w = noisy_actions.shape
    if video_grid_id is None:
      vid_grid = jnp.asarray(
          get_mesh_id(
              l_f // self.patch_size[0],
              l_h // self.patch_size[1],
              l_w // self.patch_size[2],
              t=0,
              f_w=1,
              f_shift=0,
              action=False,
          )
      )
      video_grid_id = jnp.broadcast_to(vid_grid[None], (b, *vid_grid.shape))
    if action_grid_id is None:
      act_grid = jnp.asarray(get_mesh_id(a_f, a_h, a_w, t=1, f_w=1, f_shift=0, action=True))
      action_grid_id = jnp.broadcast_to(act_grid[None], (b, *act_grid.shape))

    noisy_vid_h, noisy_vid_temb, noisy_vid_proj = self._prepare_inputs(
        noisy_latents.astype(self.dtype), video_timesteps, action_mode=False, per_frame=True
    )
    cond_vid_h, _, cond_vid_proj = self._prepare_inputs(
        cond_latents.astype(self.dtype), video_cond_timesteps, action_mode=False, per_frame=True
    )
    noisy_act_h, noisy_act_temb, noisy_act_proj = self._prepare_inputs(
        noisy_actions.astype(self.dtype), action_timesteps, action_mode=True, per_frame=True
    )
    cond_act_h, _, cond_act_proj = self._prepare_inputs(
        cond_actions.astype(self.dtype), action_cond_timesteps, action_mode=True, per_frame=True
    )

    l_v = noisy_vid_h.shape[1]
    l_a = noisy_act_h.shape[1]
    f_v = noisy_vid_temb.shape[1]
    f_a = noisy_act_temb.shape[1]
    v_spatial = l_v // f_v
    a_spatial = l_a // f_a
    unpacked_layout = (f_v, v_spatial, f_a, a_spatial)
    hidden_states = jnp.concatenate([noisy_vid_h, cond_vid_h, noisy_act_h, cond_act_h], axis=1)
    hidden_states = constrain(
        self.sharding, hidden_states, "hidden_states", ("activation_batch", "activation_length", "activation_embed")
    )
    timestep_proj = jnp.concatenate([noisy_vid_proj, cond_vid_proj, noisy_act_proj, cond_act_proj], axis=1)
    timestep_proj = constrain(
        self.sharding, timestep_proj, "timestep_proj", ("activation_batch", None, None, "activation_embed")
    )

    full_grid_id = jnp.concatenate([video_grid_id, video_grid_id, action_grid_id, action_grid_id], axis=2)
    cos, sin = self.rope(full_grid_id)
    cos = jnp.repeat(cos, 2, axis=-1)
    sin = jnp.repeat(sin, 2, axis=-1)
    rotary_emb = (
        constrain(self.sharding, cos, "rope_cos", ("activation_batch", "activation_length", None, None)),
        constrain(self.sharding, sin, "rope_sin", ("activation_batch", "activation_length", None, None)),
    )
    text_hidden_states = self.condition_embedder.text_embedder(text_emb.astype(self.dtype))
    text_hidden_states = constrain(
        self.sharding, text_hidden_states, "text_hidden_states", ("activation_batch", None, "activation_embed")
    )
    splash_mask_np = _build_teacher_forcing_mask_np(
        noisy_latents.shape, noisy_actions.shape, chunk_size, window_size, self.patch_size
    )
    use_splash = (
        self.blocks[0].attn1.attention in ("flash", "wan_flash")
        and (2 * l_v + 2 * l_a) >= self.blocks[0].attn1.flash_min_seq_length
    )
    splash_segment_ids = None
    if latent_mask is not None:
      # Isolate valid frames (seg=1) from zero-padded short-episode tail frames (seg=0).
      frame_valid = latent_mask.astype(jnp.int32)  # (B, F)
      vid_seg = jnp.repeat(frame_valid, v_spatial, axis=1)
      act_seg = jnp.repeat(frame_valid, a_spatial, axis=1)
      splash_segment_ids = jnp.concatenate([vid_seg, vid_seg, act_seg, act_seg], axis=1)
      splash_segment_ids = constrain(
          self.sharding, splash_segment_ids, "splash_segment_ids", ("activation_batch", "activation_length")
      )
      if use_splash:
        self_attn_mask = None
      else:
        same_seg = splash_segment_ids[:, None, :, None] == splash_segment_ids[:, None, None, :]
        self_attn_mask = jnp.asarray(splash_mask_np)[None, None, :, :] & same_seg
    else:
      self_attn_mask = None if use_splash else jnp.asarray(splash_mask_np)[None, None, :, :]

    block_fn = self._maybe_remat(
        lambda blk, h, e, t, r, m, seg: blk(
            h,
            e,
            t,
            r,
            self_attn_mask=m,
            splash_mask_np=splash_mask_np,
            splash_segment_ids=seg,
            unpacked_layout=unpacked_layout,
        )[0]
    )
    for block in self.blocks:
      hidden_states = block_fn(
          block, hidden_states, text_hidden_states, timestep_proj, rotary_emb, self_attn_mask, splash_segment_ids
      )

    # Apply output LayerNorm + AdaLN modulation only to noisy video & action slices via pure per-frame broadcast.
    sst = self.scale_shift_table[...][None, :, :, :]  # (1, 1, 2, C)
    vid_table = sst + noisy_vid_temb.astype(jnp.float32)[:, :, None, :]
    act_table = sst + noisy_act_temb.astype(jnp.float32)[:, :, None, :]
    vid_h = hidden_states[:, :l_v, :].reshape(b, f_v, v_spatial, -1)
    act_h = hidden_states[:, 2 * l_v : 2 * l_v + l_a, :].reshape(b, f_a, a_spatial, -1)
    vid_h = (self.norm_out(vid_h.astype(jnp.float32)) * (1.0 + vid_table[:, :, 1:2, :]) + vid_table[:, :, 0:1, :]).astype(
        hidden_states.dtype
    )
    act_h = (self.norm_out(act_h.astype(jnp.float32)) * (1.0 + act_table[:, :, 1:2, :]) + act_table[:, :, 0:1, :]).astype(
        hidden_states.dtype
    )

    vid_seq = self._project_outputs(vid_h.reshape(b, l_v, -1), action_mode=False)
    vid_pred = data_seq_to_patch(self.patch_size, vid_seq, l_f, l_h, l_w, batch_size=b)
    act_seq = self._project_outputs(act_h.reshape(b, l_a, -1), action_mode=True)
    act_pred = jnp.transpose(act_seq.reshape(b, a_f, a_h, a_w, self.action_dim), (0, 4, 1, 2, 3))
    return vid_pred, act_pred

  def forward_train_packed(
      self,
      noisy_latents: jax.Array,
      cond_latents: jax.Array,
      video_timesteps: jax.Array,
      video_cond_timesteps: jax.Array,
      noisy_actions: jax.Array,
      cond_actions: jax.Array,
      action_timesteps: jax.Array,
      action_cond_timesteps: jax.Array,
      text_emb: jax.Array,
      video_grid_id: jax.Array,
      action_grid_id: jax.Array,
      sa_fwd_mask: dict[str, jax.Array],
      sa_dkv_mask: dict[str, jax.Array],
      ca_fwd_mask: dict[str, jax.Array],
      ca_dkv_mask: dict[str, jax.Array],
      *,
      s_pad: int,
      block_size: int = 512,
  ) -> Tuple[jax.Array, jax.Array]:
    """Multi-episode packed Teacher-Forcing forward pass (B200 FlexAttention parity on TPU).

    Uses the `CLEAN | NOISY` packed token ordering (100% permutation-equivariant to PyTorch's layout) with
    compact dynamic SplashAttention `MaskInfo` dicts for both self-attention and per-episode cross-attention.
    Does not affect the unpacked `forward_train` path.
    """
    b, _, l_f, l_h, l_w = noisy_latents.shape
    _, _, a_f, a_h, a_w = noisy_actions.shape
    if self.patch_size[0] != 1:
      raise ValueError(f"forward_train_packed requires patch_size[0] == 1, got {self.patch_size[0]}")
    if l_f != a_f:
      raise ValueError(f"Latent frames ({l_f}) != action frames ({a_f})")

    noisy_vid_h, noisy_vid_temb, noisy_vid_proj = self._prepare_inputs(
        noisy_latents.astype(self.dtype), video_timesteps, action_mode=False, per_frame=True
    )
    cond_vid_h, _, cond_vid_proj = self._prepare_inputs(
        cond_latents.astype(self.dtype), video_cond_timesteps, action_mode=False, per_frame=True
    )
    noisy_act_h, noisy_act_temb, noisy_act_proj = self._prepare_inputs(
        noisy_actions.astype(self.dtype), action_timesteps, action_mode=True, per_frame=True
    )
    cond_act_h, _, cond_act_proj = self._prepare_inputs(
        cond_actions.astype(self.dtype), action_cond_timesteps, action_mode=True, per_frame=True
    )

    v_spatial = noisy_vid_h.shape[1] // l_f
    a_spatial = noisy_act_h.shape[1] // a_f
    hpf = v_spatial + a_spatial
    half_len = l_f * hpf
    tail_pad = s_pad - 2 * half_len
    if tail_pad < 0:
      raise ValueError(f"s_pad={s_pad} < 2 * half_len={2 * half_len}")

    dim = noisy_vid_h.shape[-1]
    clean_h = jnp.concatenate(
        [cond_vid_h.reshape(b, l_f, v_spatial, dim), cond_act_h.reshape(b, l_f, a_spatial, dim)], axis=2
    ).reshape(b, half_len, dim)
    noisy_h = jnp.concatenate(
        [noisy_vid_h.reshape(b, l_f, v_spatial, dim), noisy_act_h.reshape(b, l_f, a_spatial, dim)], axis=2
    ).reshape(b, half_len, dim)
    hidden_states = jnp.concatenate([clean_h, noisy_h], axis=1)
    if tail_pad > 0:
      hidden_states = jnp.pad(hidden_states, ((0, 0), (0, tail_pad), (0, 0)))
    hidden_states = constrain(
        self.sharding, hidden_states, "hidden_states", ("activation_batch", "activation_length", "activation_embed")
    )

    timestep_proj = jnp.concatenate([cond_vid_proj, cond_act_proj, noisy_vid_proj, noisy_act_proj], axis=1)
    timestep_proj = constrain(
        self.sharding, timestep_proj, "timestep_proj", ("activation_batch", None, None, "activation_embed")
    )
    packed_layout = (l_f, v_spatial, a_spatial, tail_pad)

    half_grid = jnp.concatenate(
        [video_grid_id.reshape(b, 4, l_f, v_spatial), action_grid_id.reshape(b, 4, a_f, a_spatial)], axis=3
    ).reshape(b, 4, half_len)
    full_grid_id = jnp.concatenate([half_grid, half_grid], axis=2)
    if tail_pad > 0:
      full_grid_id = jnp.pad(full_grid_id, ((0, 0), (0, 0), (0, tail_pad)))
    cos, sin = self.rope(full_grid_id)
    cos = jnp.repeat(cos, 2, axis=-1)
    sin = jnp.repeat(sin, 2, axis=-1)
    rotary_emb = (
        constrain(self.sharding, cos, "rope_cos", ("activation_batch", "activation_length", None, None)),
        constrain(self.sharding, sin, "rope_sin", ("activation_batch", "activation_length", None, None)),
    )

    def _unpack_mask_pair(fwd_m: dict[str, jax.Array], dkv_m: dict[str, jax.Array]):
      if "partial_mask_blocks_packed" not in fwd_m:
        return fwd_m, dkv_m
      fwd_pb = jnp.unpackbits(fwd_m["partial_mask_blocks_packed"], axis=-1).astype(jnp.int8)
      dkv_pb = jnp.swapaxes(fwd_pb, -1, -2)
      fwd_out = {k: v for k, v in fwd_m.items() if k != "partial_mask_blocks_packed"}
      fwd_out["partial_mask_blocks"] = fwd_pb
      dkv_out = {k: v for k, v in dkv_m.items() if k != "partial_mask_blocks_packed"}
      dkv_out["partial_mask_blocks"] = dkv_pb
      return fwd_out, dkv_out

    sa_fwd_mask, sa_dkv_mask = _unpack_mask_pair(sa_fwd_mask, sa_dkv_mask)
    ca_fwd_mask, ca_dkv_mask = _unpack_mask_pair(ca_fwd_mask, ca_dkv_mask)

    text_hidden_states = self.condition_embedder.text_embedder(text_emb.astype(self.dtype))
    text_hidden_states = constrain(
        self.sharding, text_hidden_states, "text_hidden_states", ("activation_batch", None, "activation_embed")
    )

    block_fn = self._maybe_remat(
        lambda blk, h, e, t, r, saf, sad, calf, cad: blk(
            h,
            e,
            t,
            r,
            dynamic_sa_mask_pair=(saf, sad, block_size),
            dynamic_ca_mask_pair=(calf, cad, block_size),
            packed_layout=packed_layout,
        )[0]
    )
    for block in self.blocks:
      hidden_states = block_fn(
          block,
          hidden_states,
          text_hidden_states,
          timestep_proj,
          rotary_emb,
          sa_fwd_mask,
          sa_dkv_mask,
          ca_fwd_mask,
          ca_dkv_mask,
      )

    # Apply output LayerNorm + AdaLN modulation separately to video and action slices using pure per-frame
    # broadcast (zero lax.gather/scatter_add and clean (B, l_f, spatial, C) shapes for XLA TPU fusion lowering).
    noisy_out = hidden_states[:, half_len : 2 * half_len, :].reshape(b, l_f, hpf, dim)
    vid_h = noisy_out[:, :, :v_spatial, :]
    act_h = noisy_out[:, :, v_spatial:, :]
    sst = self.scale_shift_table[...][None, :, :, :]  # (1, 1, 2, C)
    vid_table = sst + noisy_vid_temb.astype(jnp.float32)[:, :, None, :]
    act_table = sst + noisy_act_temb.astype(jnp.float32)[:, :, None, :]
    vid_h = (self.norm_out(vid_h.astype(jnp.float32)) * (1.0 + vid_table[:, :, 1:2, :]) + vid_table[:, :, 0:1, :]).astype(
        noisy_out.dtype
    )
    act_h = (self.norm_out(act_h.astype(jnp.float32)) * (1.0 + act_table[:, :, 1:2, :]) + act_table[:, :, 0:1, :]).astype(
        noisy_out.dtype
    )

    vid_seq = self._project_outputs(vid_h.reshape(b, l_f * v_spatial, dim), action_mode=False)
    vid_pred = data_seq_to_patch(self.patch_size, vid_seq, l_f, l_h, l_w, batch_size=b)
    act_seq = self._project_outputs(act_h.reshape(b, a_f * a_spatial, dim), action_mode=True)
    act_pred = jnp.transpose(act_seq.reshape(b, a_f, a_h, a_w, self.action_dim), (0, 4, 1, 2, 3))
    return vid_pred, act_pred
