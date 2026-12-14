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

"""Wan 2.2 Speech-to-Video (S2V) Diffusion Transformer (Flax NNX).

Ports `WanModel_S2V` from `Wan-Video/Wan2.2` (`wan/modules/s2v/model_s2v.py`, `audio_utils.py`,
`auxi_blocks.py`, `motioner.py`, `s2v_utils.py`), reusing the M3 Wan attention kernels, norms,
and sharding annotations from `transformer_wan.py`.
"""

import math
from typing import Optional, Sequence, Tuple

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from maxtext.m3.core.sharding import Sharding
import numpy as np

# Reuse Wan's attention/FFN/norm/timestep primitives while keeping S2V in its own module (matching upstream
# Wan2.2 `model_s2v.py` and diffusers' per-variant `transformer_wan_*.py` split): S2V adds audio/motion/FramePack
# submodules, layer-subset audio injection (unscanned), split-segment zero-timestep AdaLN, and negative-time RoPE,
# and leaving `transformer_wan.py` untouched keeps T2V/I2V/TI2V isolated.
from .transformer_wan import (
    FP32LayerNorm,
    TimestepEmbedding,
    WanAttention,
    WanFeedForward,
    get_sinusoidal_embeddings,
)
from .utils_wan import BATCH, BlockSizes, D_KV, HEAD, LENGTH, constrain, param_metadata


def _rope_params(max_seq_len: int, dim: int, theta: float = 10000.0) -> jax.Array:
  """Computes 1D complex rotary frequencies `(max_seq_len, dim // 2)` on-device in float32/complex64."""
  if dim % 2 != 0:
    raise ValueError(f"RoPE dim must be even, got {dim}.")
  positions = jnp.arange(max_seq_len, dtype=jnp.float32)
  inv_freq = 1.0 / jnp.power(jnp.float32(theta), jnp.arange(0, dim, 2, dtype=jnp.float32) / dim)
  angles = jnp.outer(positions, inv_freq)
  return jax.lax.complex(jnp.cos(angles), jnp.sin(angles))


def _rope_precompute(
    grids: Sequence[Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]],
    head_dim: int,
    max_seq_len: int = 1024,
) -> jax.Array:
  """Computes 3D S2V complex rotary frequencies on-device for arbitrary positive/negative/strided grids.

  Matches `wan/modules/s2v/s2v_utils.py:rope_precompute`. Each entry of `grids` is
  `((f_o, h_o, w_o), (f, h, w), (t_f, t_h, t_w))`. Returns `(total_seq_len, head_dim // 2)` complex64.
  """
  d = head_dim
  freqs_f = _rope_params(max_seq_len, d - 4 * (d // 6))
  freqs_h = _rope_params(max_seq_len, 2 * (d // 6))
  freqs_w = _rope_params(max_seq_len, 2 * (d // 6))

  parts = []
  for (f_o, h_o, w_o), (f, h, w), (t_f, t_h, t_w) in grids:
    seq_f, seq_h, seq_w = f - f_o, h - h_o, w - w_o
    if seq_f * seq_h * seq_w <= 0:
      continue
    if f_o >= 0:
      f_sam = jnp.asarray(np.linspace(f_o, t_f + f_o - 1, seq_f, dtype=np.float64).astype(np.int32))
      f_part = freqs_f[f_sam]
    else:
      f_sam = jnp.asarray(np.linspace(-f_o, -t_f - f_o + 1, seq_f, dtype=np.float64).astype(np.int32))
      f_part = jnp.conj(freqs_f[f_sam])
    h_sam = jnp.asarray(np.linspace(h_o, t_h + h_o - 1, seq_h, dtype=np.float64).astype(np.int32))
    w_sam = jnp.asarray(np.linspace(w_o, t_w + w_o - 1, seq_w, dtype=np.float64).astype(np.int32))

    f_grid = jnp.broadcast_to(f_part[:, None, None, :], (seq_f, seq_h, seq_w, f_part.shape[-1]))
    h_grid = jnp.broadcast_to(freqs_h[h_sam][None, :, None, :], (seq_f, seq_h, seq_w, freqs_h.shape[-1]))
    w_grid = jnp.broadcast_to(freqs_w[w_sam][None, None, :, :], (seq_f, seq_h, seq_w, freqs_w.shape[-1]))
    parts.append(jnp.concatenate([f_grid, h_grid, w_grid], axis=-1).reshape(seq_f * seq_h * seq_w, -1))

  return jnp.concatenate(parts, axis=0)


class CausalConv1d(nnx.Module):
  """1D causal convolution with replicate left padding (`pad_mode='replicate'`)."""

  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      kernel_size: int = 3,
      stride: int = 1,
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    self.pad_left = kernel_size - 1
    self.conv = nnx.Conv(
        in_features=in_channels,
        out_features=out_channels,
        kernel_size=(kernel_size,),
        strides=(stride,),
        padding="VALID",
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    # x: [B, T, C]
    if self.pad_left > 0:
      x = jnp.pad(x, ((0, 0), (self.pad_left, 0), (0, 0)), mode="edge")
    return self.conv(x)


class MotionEncoderTC(nnx.Module):
  """Temporal-convolutional audio motion encoder (`MotionEncoder_tc` in Wan 2.2 S2V)."""

  def __init__(
      self,
      in_dim: int,
      hidden_dim: int,
      num_heads: int = 4,
      need_global: bool = True,
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    self.num_heads = num_heads
    self.need_global = need_global
    conv_kw = {"dtype": dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs}
    self.conv1_local = CausalConv1d(in_dim, (hidden_dim // 4) * num_heads, kernel_size=3, stride=1, **conv_kw)
    if need_global:
      self.conv1_global = CausalConv1d(in_dim, hidden_dim // 4, kernel_size=3, stride=1, **conv_kw)
      self.final_linear = nnx.Linear(
          in_features=hidden_dim,
          out_features=hidden_dim,
          use_bias=True,
          dtype=dtype,
          param_dtype=weights_dtype,
          precision=precision,
          rngs=rngs,
      )
    self.conv2 = CausalConv1d(hidden_dim // 4, hidden_dim // 2, kernel_size=3, stride=2, **conv_kw)
    self.conv3 = CausalConv1d(hidden_dim // 2, hidden_dim, kernel_size=3, stride=2, **conv_kw)
    self.norm1 = FP32LayerNorm(rngs=rngs, dim=hidden_dim // 4, eps=1e-6, elementwise_affine=False)
    self.norm2 = FP32LayerNorm(rngs=rngs, dim=hidden_dim // 2, eps=1e-6, elementwise_affine=False)
    self.norm3 = FP32LayerNorm(rngs=rngs, dim=hidden_dim, eps=1e-6, elementwise_affine=False)
    self.padding_tokens = nnx.Param(jnp.zeros((1, 1, 1, hidden_dim), dtype=weights_dtype))

  def _temporal_pyramid(self, x: jax.Array) -> jax.Array:
    x = jax.nn.silu(self.norm1(x))
    x = self.conv2(x)
    x = jax.nn.silu(self.norm2(x))
    x = self.conv3(x)
    x = jax.nn.silu(self.norm3(x))
    return x

  def __call__(self, x: jax.Array) -> Tuple[jax.Array, jax.Array] | jax.Array:
    # x: [B, T, in_dim]
    b, t, _ = x.shape
    x_local = self.conv1_local(x)  # [B, T, num_heads * (hidden_dim // 4)]
    # Match einops 'b (n c) t -> (b n) t c' in channel-last layout.
    x_local = x_local.reshape(b, t, self.num_heads, -1).transpose(0, 2, 1, 3).reshape(b * self.num_heads, t, -1)
    x_local = self._temporal_pyramid(x_local)
    t_out = x_local.shape[1]
    x_local = x_local.reshape(b, self.num_heads, t_out, -1).transpose(0, 2, 1, 3)  # [B, T_out, num_heads, hidden_dim]
    padding = jnp.broadcast_to(self.padding_tokens[...].astype(x_local.dtype), (b, t_out, 1, x_local.shape[-1]))
    x_local = jnp.concatenate([x_local, padding], axis=-2)  # [B, T_out, num_heads + 1, hidden_dim]

    if not self.need_global:
      return x_local

    x_global = self.conv1_global(x)  # [B, T, hidden_dim // 4]
    x_global = self._temporal_pyramid(x_global)  # [B, T_out, hidden_dim]
    x_global = self.final_linear(x_global)  # [B, T_out, hidden_dim]
    x_global = x_global[:, :, None, :]  # [B, T_out, 1, hidden_dim]
    return x_global, x_local


class CausalAudioEncoder(nnx.Module):
  """Weighted sum over Wav2Vec2 hidden layers followed by `MotionEncoderTC`."""

  def __init__(
      self,
      dim: int = 1024,
      num_layers: int = 25,
      out_dim: int = 5120,
      num_token: int = 4,
      need_global: bool = True,
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      rngs: nnx.Rngs,
  ):
    self.encoder = MotionEncoderTC(
        in_dim=dim,
        hidden_dim=out_dim,
        num_heads=num_token,
        need_global=need_global,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.weights = nnx.Param(jnp.full((1, num_layers, 1, 1), 0.01, dtype=jnp.float32))

  def __call__(self, features: jax.Array):
    # features: [B, num_layers, audio_dim, T_a] -> compute in float32 matching torch autocast(fp32).
    weights = jax.nn.silu(self.weights[...].astype(jnp.float32))
    weights_sum = jnp.sum(weights, axis=1, keepdims=True)
    weighted = jnp.sum((features.astype(jnp.float32) * weights) / weights_sum, axis=1)  # [B, audio_dim, T_a]
    weighted = jnp.transpose(weighted, (0, 2, 1))  # [B, T_a, audio_dim]
    return self.encoder(weighted)


class AdaLayerNormS2V(nnx.Module):
  """Diffusers `AdaLayerNorm(..., chunk_dim=1, norm_eps=1e-5)` used by `AudioInjector_WAN`."""

  def __init__(
      self,
      embedding_dim: int,
      output_dim: int,
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    self.linear = nnx.Linear(
        in_features=embedding_dim,
        out_features=output_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_metadata=param_metadata(sharding, "adain_linear_kernel", ("embed", "mlp")),
        bias_metadata=param_metadata(sharding, "adain_linear_bias", ("mlp",)),
        rngs=rngs,
    )
    self.norm = FP32LayerNorm(rngs=rngs, dim=output_dim // 2, eps=1e-5, elementwise_affine=False)

  def __call__(self, x: jax.Array, temb: jax.Array) -> jax.Array:
    # x: [B*F, N, D], temb: [B*F, D]
    proj = self.linear(jax.nn.silu(temb))
    # chunk_dim=1 in diffusers AdaLayerNorm splits as (shift, scale).
    shift, scale = jnp.split(proj, 2, axis=1)
    return (self.norm(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]).astype(x.dtype)


class AudioInjectorWAN(nnx.Module):
  """Per-frame audio cross-attention and AdaLayerNorm injected at selected DiT layers."""

  def __init__(
      self,
      dim: int,
      num_heads: int,
      inject_layers: Sequence[int],
      enable_adain: bool = True,
      eps: float = 1e-6,
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      sharding: Sharding | None,
      rngs: nnx.Rngs,
  ):
    self.inject_layer_to_id = {layer_idx: i for i, layer_idx in enumerate(inject_layers)}
    self.enable_adain = enable_adain
    num_inject = len(inject_layers)

    self.injector = nnx.List(
        [
            WanAttention(
                rngs=rngs,
                query_dim=dim,
                heads=num_heads,
                dim_head=dim // num_heads,
                qk_norm="rms_norm_across_heads",
                eps=eps,
                sharding=sharding,
                dtype=dtype,
                weights_dtype=weights_dtype,
                precision=precision,
                attention_kernel="dot_product",
                is_self_attention=False,
            )
            for _ in range(num_inject)
        ]
    )
    self.injector_pre_norm_feat = nnx.List(
        [FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False) for _ in range(num_inject)]
    )
    if enable_adain:
      self.injector_adain_layers = nnx.List(
          [
              AdaLayerNormS2V(
                  embedding_dim=dim,
                  output_dim=dim * 2,
                  dtype=dtype,
                  weights_dtype=weights_dtype,
                  precision=precision,
                  sharding=sharding,
                  rngs=rngs,
              )
              for _ in range(num_inject)
          ]
      )

  def __call__(
      self,
      block_idx: int,
      hidden_states: jax.Array,
      original_seq_len: int,
      merged_audio_emb: jax.Array,
      audio_emb_global: Optional[jax.Array],
  ) -> jax.Array:
    if block_idx not in self.inject_layer_to_id:
      return hidden_states
    audio_id = self.inject_layer_to_id[block_idx]
    b, num_frames, n_audio, dim = merged_audio_emb.shape
    x_noisy = hidden_states[:, :original_seq_len, :]
    tokens_per_frame = original_seq_len // num_frames
    x_per_frame = x_noisy.reshape(b * num_frames, tokens_per_frame, dim)

    if self.enable_adain and audio_emb_global is not None:
      temb = audio_emb_global.reshape(b * num_frames, -1, dim)[:, 0, :].astype(x_per_frame.dtype)
      attn_in = self.injector_adain_layers[audio_id](x_per_frame, temb=temb)
    else:
      attn_in = self.injector_pre_norm_feat[audio_id](x_per_frame)

    audio_ctx = merged_audio_emb.reshape(b * num_frames, n_audio, dim).astype(attn_in.dtype)
    residual = self.injector[audio_id](hidden_states=attn_in, encoder_hidden_states=audio_ctx)
    residual = residual.reshape(b, original_seq_len, dim)
    updated_noisy = x_noisy + residual
    if original_seq_len == hidden_states.shape[1]:
      return updated_noisy
    return jnp.concatenate([updated_noisy, hidden_states[:, original_seq_len:, :]], axis=1)


class FramePackMotioner(nnx.Module):
  """Multi-scale 3D conv motion packer (`FramePackMotioner` in Wan 2.2 S2V)."""

  def __init__(
      self,
      inner_dim: int = 5120,
      in_channels: int = 16,
      zip_frame_buckets: Tuple[int, int, int] = (1, 2, 16),
      drop_mode: str = "pad" + "d",  # upstream Wan2.2 config literal
      *,
      dtype: jnp.dtype,
      weights_dtype: jnp.dtype,
      precision: Optional[jax.lax.Precision],
      sharding: Sharding | None,
      rngs: nnx.Rngs,
  ):
    self.zip_frame_buckets = tuple(zip_frame_buckets)
    self.total_bucket_frames = sum(self.zip_frame_buckets)
    self.drop_mode = drop_mode
    conv_kw = {
        "in_features": in_channels,
        "out_features": inner_dim,
        "padding": "VALID",
        "use_bias": True,
        "dtype": dtype,
        "param_dtype": weights_dtype,
        "precision": precision,
        "kernel_metadata": param_metadata(sharding, "frame_packer_kernel", (None, None, None, None, "conv_out")),
        "rngs": rngs,
    }
    self.proj = nnx.Conv(kernel_size=(1, 2, 2), strides=(1, 2, 2), **conv_kw)
    self.proj_2x = nnx.Conv(kernel_size=(2, 4, 4), strides=(2, 4, 4), **conv_kw)
    self.proj_4x = nnx.Conv(kernel_size=(4, 8, 8), strides=(4, 8, 8), **conv_kw)

  def rope_grids(
      self,
      lat_height: int,
      lat_width: int,
      add_last_motion: int = 2,
  ) -> list[Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]]:
    """Returns negative-time 3D RoPE grid descriptors for the packed motion buckets."""
    b0, b1, b2 = self.zip_frame_buckets
    grids = []
    if not (add_last_motion < 2 and self.drop_mode == "drop"):
      start_t = -b0
      grids.append(
          ((start_t, 0, 0), (start_t + b0, lat_height // 2, lat_width // 2), (b0, lat_height // 2, lat_width // 2))
      )
    if not (add_last_motion < 1 and self.drop_mode == "drop"):
      start_t = -(b0 + b1)
      grids.append(
          ((start_t, 0, 0), (start_t + b1 // 2, lat_height // 4, lat_width // 4), (b1, lat_height // 2, lat_width // 2))
      )
    start_t = -(b0 + b1 + b2)
    grids.append(
        ((start_t, 0, 0), (start_t + b2 // 4, lat_height // 8, lat_width // 8), (b2, lat_height // 2, lat_width // 2))
    )
    return grids

  def __call__(self, motion_latents: jax.Array, add_last_motion: int = 2) -> jax.Array:
    # motion_latents: [B, C, T_m, H_lat, W_lat]
    b, c, t_m, lat_h, lat_w = motion_latents.shape
    total_f = self.total_bucket_frames
    padd_lat = jnp.zeros((b, c, total_f, lat_h, lat_w), dtype=motion_latents.dtype)
    overlap = min(total_f, t_m)
    if overlap > 0:
      padd_lat = padd_lat.at[:, :, -overlap:, :, :].set(motion_latents[:, :, -overlap:, :, :])

    if add_last_motion < 2 and self.drop_mode != "drop":
      zero_end_frame = sum(self.zip_frame_buckets[: len(self.zip_frame_buckets) - add_last_motion - 1])
      if zero_end_frame > 0:
        padd_lat = padd_lat.at[:, :, -zero_end_frame:, :, :].set(0)

    # Split trailing total_f frames into (16, 2, 1) -> (4x, 2x, post).
    _, b1, b2 = self.zip_frame_buckets
    clean_4x = padd_lat[:, :, :b2, :, :]
    clean_2x = padd_lat[:, :, b2 : b2 + b1, :, :]
    clean_post = padd_lat[:, :, b2 + b1 :, :, :]

    def _patch(conv_layer, x):
      # [B, C, F, H, W] -> [B, F, H, W, C] -> conv -> [B, F'*H'*W', inner_dim]
      y = conv_layer(jnp.transpose(x, (0, 2, 3, 4, 1)))
      return y.reshape(b, -1, y.shape[-1])

    tok_post = _patch(self.proj, clean_post)
    tok_2x = _patch(self.proj_2x, clean_2x)
    tok_4x = _patch(self.proj_4x, clean_4x)

    parts = []
    if not (add_last_motion < 2 and self.drop_mode == "drop"):
      parts.append(tok_post)
    if not (add_last_motion < 1 and self.drop_mode == "drop"):
      parts.append(tok_2x)
    parts.append(tok_4x)
    return jnp.concatenate(parts, axis=1)


class WanS2VTransformerBlock(nnx.Module):
  """Wan S2V DiT block with split-segment AdaLN (noisy tokens vs zero-timestep ref/motion tokens)."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      ffn_dim: int,
      num_heads: int,
      eps: float = 1e-6,
      flash_min_seq_length: int = 4096,
      flash_block_sizes: Optional[BlockSizes] = None,
      sharding: Sharding | None = None,
      dtype: jnp.dtype = jnp.float32,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: Optional[jax.lax.Precision] = None,
      attention: str = "dot_product",
      mask_padding_tokens: bool = True,
      attention_config: Optional[dict] = None,
  ):
    self.norm1 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False)
    self.attn1 = WanAttention(
        rngs=rngs,
        query_dim=dim,
        heads=num_heads,
        dim_head=dim // num_heads,
        qk_norm="rms_norm_across_heads",
        eps=eps,
        flash_min_seq_length=flash_min_seq_length,
        flash_block_sizes=flash_block_sizes,
        sharding=sharding,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        attention_kernel=attention,
        is_self_attention=True,
        mask_padding_tokens=mask_padding_tokens,
        residual_checkpoint_name="self_attn",
        attention_config=attention_config,
    )
    self.norm2 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=True)
    self.attn2 = WanAttention(
        rngs=rngs,
        query_dim=dim,
        heads=num_heads,
        dim_head=dim // num_heads,
        qk_norm="rms_norm_across_heads",
        eps=eps,
        flash_min_seq_length=flash_min_seq_length,
        flash_block_sizes=flash_block_sizes,
        sharding=sharding,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        attention_kernel=attention,
        is_self_attention=False,
        mask_padding_tokens=mask_padding_tokens,
        residual_checkpoint_name="cross_attn",
        attention_config=attention_config,
    )
    self.norm3 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False)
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
    self.sharding = sharding
    self.adaln_scale_shift_table = nnx.Param(
        jax.random.normal(rngs.params(), (1, 6, dim), dtype=jnp.float32) / dim**0.5,
    )

  def _apply_split_mod(self, x: jax.Array, mod_a: jax.Array, mod_b: jax.Array, seg_idx: int) -> jax.Array:
    """Applies `mod_a` to `[:, :seg_idx]` and `mod_b` to `[:, seg_idx:]` without materializing per-token tables."""
    if seg_idx >= x.shape[1]:
      return x * mod_a
    if seg_idx <= 0:
      return x * mod_b
    return jnp.concatenate([x[:, :seg_idx] * mod_a, x[:, seg_idx:] * mod_b], axis=1)

  def _apply_split_shift_scale(
      self,
      x: jax.Array,
      shift_a: jax.Array,
      scale_a: jax.Array,
      shift_b: jax.Array,
      scale_b: jax.Array,
      seg_idx: int,
  ) -> jax.Array:
    """Applies `(shift_a, scale_a)` to `[:, :seg_idx]` and `(shift_b, scale_b)` to `[:, seg_idx:]`."""
    if seg_idx >= x.shape[1]:
      return x * (1.0 + scale_a) + shift_a
    if seg_idx <= 0:
      return x * (1.0 + scale_b) + shift_b
    part_a = x[:, :seg_idx] * (1.0 + scale_a) + shift_a
    part_b = x[:, seg_idx:] * (1.0 + scale_b) + shift_b
    return jnp.concatenate([part_a, part_b], axis=1)

  def __call__(
      self,
      hidden_states: jax.Array,
      encoder_hidden_states: jax.Array,
      e_noisy: jax.Array,
      e_zero: jax.Array,
      seg_idx: int,
      rotary_emb: jax.Array,
  ) -> jax.Array:
    # e_noisy, e_zero: [B, 6, dim] float32
    table = self.adaln_scale_shift_table[...].astype(jnp.float32)
    s0_a, sc0_a, g0_a, s1_a, sc1_a, g1_a = jnp.split(table + e_noisy.astype(jnp.float32), 6, axis=1)
    s0_b, sc0_b, g0_b, s1_b, sc1_b, g1_b = jnp.split(table + e_zero.astype(jnp.float32), 6, axis=1)
    hidden_states = constrain(self.sharding, hidden_states, "block_hidden", (BATCH, LENGTH, HEAD))
    hidden_states = checkpoint_name(hidden_states, "hidden_states")
    encoder_hidden_states = constrain(self.sharding, encoder_hidden_states, "block_encoder_hidden", (BATCH, LENGTH, D_KV))

    # 1. Self-attention
    norm_x = self.norm1(hidden_states.astype(jnp.float32))
    norm_x = self._apply_split_shift_scale(norm_x, s0_a, sc0_a, s0_b, sc0_b, seg_idx).astype(hidden_states.dtype)
    attn_out = self.attn1(hidden_states=norm_x, encoder_hidden_states=norm_x, rotary_emb=rotary_emb)
    hidden_states = (
        hidden_states.astype(jnp.float32) + self._apply_split_mod(attn_out.astype(jnp.float32), g0_a, g0_b, seg_idx)
    ).astype(hidden_states.dtype)

    # 2. Text cross-attention
    cross_in = self.norm2(hidden_states.astype(jnp.float32)).astype(hidden_states.dtype)
    hidden_states = hidden_states + self.attn2(hidden_states=cross_in, encoder_hidden_states=encoder_hidden_states)

    # 3. Feed-forward
    norm2_x = self.norm3(hidden_states.astype(jnp.float32))
    norm2_x = self._apply_split_shift_scale(norm2_x, s1_a, sc1_a, s1_b, sc1_b, seg_idx).astype(hidden_states.dtype)
    ff_out = self.ffn(norm2_x)
    hidden_states = (
        hidden_states.astype(jnp.float32) + self._apply_split_mod(ff_out.astype(jnp.float32), g1_a, g1_b, seg_idx)
    ).astype(hidden_states.dtype)
    return hidden_states


class WanS2VModel(nnx.Module):
  """Wan 2.2 Speech-to-Video (S2V) Diffusion Transformer (`WanModel_S2V` in `Wan-Video/Wan2.2`)."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      *,
      dim: int,
      ffn_dim: int,
      freq_dim: int,
      in_dim: int,
      out_dim: int,
      text_dim: int,
      num_heads: int,
      num_layers: int,
      patch_size: Tuple[int, int, int],
      eps: float,
      cond_dim: int,
      audio_dim: int,
      num_audio_token: int,
      num_audio_layers: int,
      enable_adain: bool,
      adain_mode: str,
      audio_inject_layers: Sequence[int],
      zero_timestep: bool,
      enable_framepack: bool,
      framepack_drop_mode: str,
      add_last_motion: bool,
      rope_max_seq_len: int = 1024,
      flash_min_seq_length: int = 4096,
      flash_block_sizes: Optional[BlockSizes] = None,
      sharding: Sharding | None = None,
      dtype: jnp.dtype = jnp.float32,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: Optional[jax.lax.Precision] = None,
      attention: str = "dot_product",
      mask_padding_tokens: bool = True,
      use_base2_exp: bool = False,
      use_experimental_scheduler: bool = False,
      ulysses_shards: int = -1,
      ulysses_attention_chunks: int = 1,
      attention_config: Optional[dict] = None,
  ):
    if adain_mode != "attn_norm":
      raise ValueError(f"Only adain_mode='attn_norm' is supported, got {adain_mode!r}.")
    if not enable_framepack:
      raise ValueError("Only enable_framepack=True is supported for WanS2VModel.")
    if dim % num_heads != 0 or (dim // num_heads) % 2 != 0:
      raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}) with even head_dim.")
    bad_layers = [idx for idx in audio_inject_layers if idx < 0 or idx >= num_layers]
    if bad_layers:
      raise ValueError(f"audio_inject_layers {bad_layers} out of range for num_layers={num_layers}.")
    self.dim = dim
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.in_channels = in_dim
    self.out_channels = out_dim
    self.freq_dim = freq_dim
    self.patch_size = tuple(patch_size)
    self.num_layers = num_layers
    self.cond_dim = cond_dim
    self.enable_adain = enable_adain
    self.zero_timestep = zero_timestep
    self.add_last_motion = bool(add_last_motion)
    self.rope_max_seq_len = rope_max_seq_len

    attention_config = {
        "use_base2_exp": use_base2_exp,
        "use_experimental_scheduler": use_experimental_scheduler,
        "ulysses_shards": ulysses_shards,
        "ulysses_attention_chunks": ulysses_attention_chunks,
        **(attention_config or {}),
    }

    # 1. Patch & pose-condition embeddings
    self.patch_embedding = nnx.Conv(
        in_features=in_dim,
        out_features=dim,
        kernel_size=self.patch_size,
        strides=self.patch_size,
        padding="VALID",
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_metadata=param_metadata(sharding, "patch_embedding_kernel", (None, None, None, None, "conv_out")),
        rngs=rngs,
    )
    if cond_dim > 0:
      self.cond_encoder = nnx.Conv(
          in_features=cond_dim,
          out_features=dim,
          kernel_size=self.patch_size,
          strides=self.patch_size,
          padding="VALID",
          use_bias=True,
          dtype=dtype,
          param_dtype=weights_dtype,
          precision=precision,
          kernel_metadata=param_metadata(sharding, "cond_encoder_kernel", (None, None, None, None, "conv_out")),
          rngs=rngs,
      )
    else:
      self.cond_encoder = None

    # 2. Time & text embeddings (kept in float32 matching WanModel_S2V autocast(fp32))
    self.time_embedder = TimestepEmbedding(
        rngs=rngs,
        in_channels=freq_dim,
        time_embed_dim=dim,
        act_fn="silu",
        dtype=jnp.float32,
        weights_dtype=jnp.float32,
        precision=precision,
        sharding=sharding,
    )
    self.time_proj = nnx.Linear(
        in_features=dim,
        out_features=dim * 6,
        use_bias=True,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=precision,
        kernel_metadata=param_metadata(sharding, "time_proj_kernel", ("embed", "mlp")),
        bias_metadata=param_metadata(sharding, "time_proj_bias", ("mlp",)),
        rngs=rngs,
    )
    self.text_embedder = TimestepEmbedding(
        rngs=rngs,
        in_channels=text_dim,
        time_embed_dim=dim,
        act_fn="gelu_tanh",
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        sharding=sharding,
    )

    # 3. Audio encoder, injector, motion packer, and modality mask embedding
    self.causal_audio_encoder = CausalAudioEncoder(
        dim=audio_dim,
        num_layers=num_audio_layers,
        out_dim=dim,
        num_token=num_audio_token,
        need_global=enable_adain,
        dtype=jnp.float32,
        weights_dtype=jnp.float32,
        precision=precision,
        rngs=rngs,
    )
    self.audio_injector = AudioInjectorWAN(
        dim=dim,
        num_heads=num_heads,
        inject_layers=audio_inject_layers,
        enable_adain=enable_adain,
        eps=eps,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )
    self.frame_packer = FramePackMotioner(
        inner_dim=dim,
        in_channels=in_dim,
        zip_frame_buckets=(1, 2, 16),
        drop_mode=framepack_drop_mode,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )
    self.trainable_cond_mask = nnx.Embed(
        num_embeddings=3,
        features=dim,
        dtype=dtype,
        param_dtype=weights_dtype,
        rngs=rngs,
    )

    # 4. Transformer blocks (unscanned because audio injection applies to a subset of layers)
    self.blocks = nnx.List(
        [
            WanS2VTransformerBlock(
                rngs=rngs,
                dim=dim,
                ffn_dim=ffn_dim,
                num_heads=num_heads,
                eps=eps,
                flash_min_seq_length=flash_min_seq_length,
                flash_block_sizes=flash_block_sizes,
                sharding=sharding,
                dtype=dtype,
                weights_dtype=weights_dtype,
                precision=precision,
                attention=attention,
                mask_padding_tokens=mask_padding_tokens,
                attention_config=attention_config,
            )
            for _ in range(num_layers)
        ]
    )

    # 5. Output head
    self.norm_out = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False)
    self.proj_out = nnx.Linear(
        in_features=dim,
        out_features=out_dim * math.prod(self.patch_size),
        use_bias=True,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_metadata=param_metadata(sharding, "proj_out_kernel", ("embed", None)),
        rngs=rngs,
    )
    self.scale_shift_table = nnx.Param(
        jax.random.normal(rngs.params(), (1, 2, dim), dtype=jnp.float32) / dim**0.5,
    )

  def __call__(
      self,
      hidden_states: jax.Array,
      timestep: jax.Array,
      encoder_hidden_states: jax.Array,
      ref_latents: jax.Array,
      motion_latents: jax.Array,
      cond_states: jax.Array,
      audio_input: jax.Array,
      motion_frames: Tuple[int, int] = (73, 19),
      drop_motion_frames: bool = False,
      add_last_motion: int = 2,
  ) -> jax.Array:
    """Forward pass matching `WanModel_S2V.forward`.

    Args:
      hidden_states: Noisy latents `[B, C, F, H, W]`.
      timestep: Diffusion timesteps `[B]`.
      encoder_hidden_states: T5 text embeddings `[B, text_len, text_dim]`.
      ref_latents: Reference image latent `[B, C, 1, H, W]`.
      motion_latents: Trailing motion clip latents `[B, C, T_m, H, W]`.
      cond_states: Pose condition latents `[B, cond_dim, F, H, W]` (zeros when unused).
      audio_input: Bucketed Wav2Vec2 features `[B, num_audio_layers, audio_dim, infer_frames]`.
      motion_frames: `(pixel_motion_frames, latent_motion_frames)`, default `(73, 19)`.
      drop_motion_frames: If True, omit motion tokens (used on clip 0 when `drop_first_motion=True`).
      add_last_motion: FramePack motion granularity (0, 1, or 2).
    """
    b, _, num_frames, lat_h, lat_w = hidden_states.shape
    p_t, p_h, p_w = self.patch_size
    f_p, h_p, w_p = num_frames // p_t, lat_h // p_h, lat_w // p_w
    effective_add_last = int(self.add_last_motion) * add_last_motion

    # 1. Causal audio encoding (prepend motion_frames[0] copies of frame 0, then slice off motion_frames[1]).
    motion_pixel_frames, motion_lat_frames = motion_frames
    audio_pad = jnp.repeat(audio_input[..., 0:1], motion_pixel_frames, axis=-1)
    audio_cat = jnp.concatenate([audio_pad, audio_input], axis=-1)
    if self.enable_adain:
      audio_emb_global, audio_emb = self.causal_audio_encoder(audio_cat)
      audio_emb_global = audio_emb_global[:, motion_lat_frames:, :, :]
    else:
      audio_emb = self.causal_audio_encoder(audio_cat)
      audio_emb_global = None
    merged_audio_emb = audio_emb[:, motion_lat_frames:, :, :]

    # 2. Patch embedding + pose condition embedding
    x = self.patch_embedding(jnp.transpose(hidden_states, (0, 2, 3, 4, 1)))  # [B, f_p, h_p, w_p, dim]
    if self.cond_encoder is not None:
      x = x + self.cond_encoder(jnp.transpose(cond_states, (0, 2, 3, 4, 1)))
    x = x.reshape(b, f_p * h_p * w_p, self.dim)
    original_seq_len = x.shape[1]

    # 3. Reference image tokens (RoPE temporal index 30..31)
    ref_tok = self.patch_embedding(jnp.transpose(ref_latents, (0, 2, 3, 4, 1)))
    ref_h_p, ref_w_p = ref_tok.shape[2], ref_tok.shape[3]
    ref_tok = ref_tok.reshape(b, -1, self.dim)
    ref_seq_len = ref_tok.shape[1]

    grids = [
        ((0, 0, 0), (f_p, h_p, w_p), (f_p, h_p, w_p)),
        ((30, 0, 0), (31, ref_h_p, ref_w_p), (1, ref_h_p, ref_w_p)),
    ]
    seq_parts = [x, ref_tok]
    mask_parts = [
        jnp.zeros((b, original_seq_len), dtype=jnp.int32),
        jnp.ones((b, ref_seq_len), dtype=jnp.int32),
    ]

    # 4. Motion tokens via FramePackMotioner (negative temporal RoPE indices)
    if not drop_motion_frames:
      if lat_h % 8 != 0 or lat_w % 8 != 0:
        raise ValueError(
            f"FramePackMotioner requires latent height/width divisible by 8 (pixel size divisible by 64); "
            f"got latent {lat_h}x{lat_w}."
        )
      mot_tok = self.frame_packer(motion_latents, add_last_motion=effective_add_last)
      seq_parts.append(mot_tok)
      mask_parts.append(jnp.full((b, mot_tok.shape[1]), 2, dtype=jnp.int32))
      grids.extend(self.frame_packer.rope_grids(lat_h, lat_w, add_last_motion=effective_add_last))

    x = jnp.concatenate(seq_parts, axis=1)
    mask_input = jnp.concatenate(mask_parts, axis=1)
    x = x + self.trainable_cond_mask(mask_input).astype(x.dtype)

    # 3D RoPE computed on-device: (1, 1, total_seq_len, head_dim // 2) complex64
    rotary_emb = _rope_precompute(grids, self.head_dim, self.rope_max_seq_len)[None, None, :, :]

    # 5. Timestep & text conditioning
    t_in = timestep.astype(jnp.float32)
    if self.zero_timestep:
      t_in = jnp.concatenate([t_in, jnp.zeros((1,), dtype=jnp.float32)], axis=0)
    t_freq = get_sinusoidal_embeddings(t_in, self.freq_dim, freq_shift=0, flip_sin_to_cos=True)
    e = self.time_embedder(t_freq)  # [B (+1), dim] float32
    e0 = self.time_proj(jax.nn.silu(e)).reshape(-1, 6, self.dim)  # [B (+1), 6, dim] float32
    if self.zero_timestep:
      e_head = e[:-1]
      e_noisy = e0[:-1]
      e_zero = jnp.broadcast_to(e0[-1:], (b, 6, self.dim))
      seg_idx = original_seq_len
    else:
      e_head = e
      e_noisy = e0
      e_zero = e0
      seg_idx = 0

    context = self.text_embedder(encoder_hidden_states)

    # 6. Transformer blocks + audio injection
    for idx, block in enumerate(self.blocks):
      x = block(
          hidden_states=x,
          encoder_hidden_states=context,
          e_noisy=e_noisy,
          e_zero=e_zero,
          seg_idx=seg_idx,
          rotary_emb=rotary_emb,
      )
      x = self.audio_injector(
          block_idx=idx,
          hidden_states=x,
          original_seq_len=original_seq_len,
          merged_audio_emb=merged_audio_emb,
          audio_emb_global=audio_emb_global,
      )

    # 7. Output head + unpatchify (keep only noisy video tokens)
    x = x[:, :original_seq_len, :]
    shift, scale = jnp.split(self.scale_shift_table[...].astype(jnp.float32) + e_head[:, None, :], 2, axis=1)
    x = self.proj_out((self.norm_out(x.astype(jnp.float32)) * (1.0 + scale) + shift).astype(x.dtype))

    # Unpatchify: [B, f_p*h_p*w_p, p_t*p_h*p_w*out_channels] -> [B, out_channels, F, H, W]
    x = x.reshape(b, f_p, h_p, w_p, p_t, p_h, p_w, self.out_channels)
    x = jnp.einsum("bfhwpqrc->bcfphqwr", x)
    return x.reshape(b, self.out_channels, num_frames, lat_h, lat_w)
