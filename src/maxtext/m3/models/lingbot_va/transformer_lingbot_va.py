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

import math
from typing import Any, Optional, Sequence, Tuple

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.m3.core.sharding import Sharding
from maxtext.m3.models.wan.transformer_wan import (
    AttentionOp,
    FP32LayerNorm,
    PixArtAlphaTextProjection,
    TimestepEmbedding,
    Timesteps,
    WanFeedForward,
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


def _apply_interleaved_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
  """Applies interleaved complex rotary embedding matching `torch.view_as_complex(x) * polar(1, freqs)`."""
  x_f32 = x.astype(jnp.float32).reshape(*x.shape[:-1], -1, 2)
  x_real, x_imag = x_f32[..., 0], x_f32[..., 1]
  out_real = x_real * cos - x_imag * sin
  out_imag = x_real * sin + x_imag * cos
  return jnp.stack([out_real, out_imag], axis=-1).reshape(x.shape).astype(x.dtype)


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
  ):
    self.heads = heads
    self.dim_head = dim_head
    self.inner_dim = heads * dim_head
    self.scale = dim_head**-0.5
    self.dtype = dtype
    self.attention_op = AttentionOp(
        sharding=sharding,
        attention_kernel=attention,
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
  ) -> Tuple[jax.Array, Optional[jax.Array], Optional[jax.Array]]:
    batch, q_len, _ = q_in.shape
    kv_len = k_in.shape[1]

    query = self.norm_q(self.query(q_in).astype(jnp.float32)).astype(q_in.dtype)
    key = self.norm_k(self.key(k_in).astype(jnp.float32)).astype(k_in.dtype)
    value = self.value(v_in)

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

    # `AttentionOp` expects [B, H, S, D] and returns [B, S, H * D].
    out = self.attention_op.apply_attention(
        jnp.transpose(query, (0, 2, 1, 3)),
        jnp.transpose(key_for_attn, (0, 2, 1, 3)),
        jnp.transpose(val_for_attn, (0, 2, 1, 3)),
        attention_mask=attn_mask,
    ).astype(query.dtype)
    out = self.proj_attn(out)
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
  ):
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
  ) -> Tuple[jax.Array, Optional[jax.Array], Optional[jax.Array]]:
    # temb: (B, L, 6, C); adaln_scale_shift_table: (1, 6, C) -> (B, L, 6, C)
    table = self.adaln_scale_shift_table[...][None, :, :, :] + temb.astype(jnp.float32)
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = [table[:, :, i, :] for i in range(6)]

    # 1. Self-attention
    norm_h = (self.norm1(hidden_states.astype(jnp.float32)) * (1.0 + scale_msa) + shift_msa).astype(hidden_states.dtype)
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
    )
    hidden_states = (hidden_states.astype(jnp.float32) + attn_out.astype(jnp.float32) * gate_msa).astype(
        hidden_states.dtype
    )

    # 2. Cross-attention
    norm_h = self.norm2(hidden_states.astype(jnp.float32)).astype(hidden_states.dtype)
    cross_out, _, _ = self.attn2(
        norm_h,
        encoder_hidden_states,
        encoder_hidden_states,
        rotary_emb=None,
        attention_mask=cross_attn_mask,
    )
    hidden_states = hidden_states + cross_out

    # 3. Feed-forward
    norm_h = (self.norm3(hidden_states.astype(jnp.float32)) * (1.0 + c_scale_msa) + c_shift_msa).astype(
        hidden_states.dtype
    )
    ff_out = self.ffn(norm_h, deterministic=True)
    hidden_states = (hidden_states.astype(jnp.float32) + ff_out.astype(jnp.float32) * c_gate_msa).astype(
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
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Optional[Sharding] = None,
      mesh: Optional[jax.sharding.Mesh] = None,
      scan_layers: bool = False,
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
  ) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Embeds modality tokens and per-token timestep conditioning for video or action mode."""
    if action_mode:
      hidden_states = self._embed_action(noisy_latents)
      repeat_spatial = noisy_latents.shape[-2] * noisy_latents.shape[-1]
      cond_embedder = self.condition_embedder_action
    else:
      hidden_states = self._embed_video(noisy_latents)
      repeat_spatial = (noisy_latents.shape[-2] // self.patch_size[1]) * (noisy_latents.shape[-1] // self.patch_size[2])
      cond_embedder = self.condition_embedder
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
