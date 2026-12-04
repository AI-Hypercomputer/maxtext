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

r"""Motus trimodal Mixture-of-Transformers (MoT) denoiser in pure Flax NNX.

Port of `motus-robotics/Motus` (`models/motus.py`, `models/action_expert.py`,
`models/und_expert.py`, `bak/wan/modules/model.py`).

Three modality experts share a single joint self-attention operation at every layer
in the Wan2.2 video head space (24 heads x 128 head_dim = 3072):

    video_tokens [B, L_v, 3072]   action_tokens [B, L_a, 1024]   und_tokens [B, L_u, 512]
         | (AdaLN + RoPE)              | (AdaLN, no RoPE)             | (LN, no RoPE)
         +-------------------- Trimodal Joint Attention --------------+
         v                             v                              v
    + T5 Cross-Attention          (no cross-attn)                (no cross-attn)
         v                             v                              v
    + AdaLN FFN                   + AdaLN FFN                    + FFN
         v                             v
    Wan Head + Unpatchify         ActionDecoder (slice actions)
         v                             v
    video_velocity                action_velocity

Sharding follows the Wan family: `sharding` (a `WanSharding` built from the YAML's
`logical_axis_rules`) annotates weights with `out_sharding` metadata and constrains
activations; `sharding=None` runs mesh-free (checkpoint conversion, CPU unit tests).
"""

import math
import re
from typing import Optional, Sequence, Tuple

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common import common_types
from maxtext.m3.core.sharding import Sharding
from maxtext.m3.models.wan.transformer_wan import AttentionOp
from maxtext.m3.models.wan.utils_wan import (
    BlockSizes,
    SELF_ATTN_HEAD,
    SELF_ATTN_KV_LENGTH,
    SELF_ATTN_Q_LENGTH,
    constrain,
    param_metadata,
)

Array = common_types.Array
BATCH = common_types.BATCH
D_KV = common_types.D_KV

_VIDEO_ACTIVATION_AXES = ("activation_batch", "activation_length", "activation_embed")


# ==============================================================================
# Stateless Math Primitives (RoPE, Sinusoidal Embeddings, Patchify)
# ==============================================================================


def sinusoidal_embedding_1d(dim: int, position: Array) -> Array:
  """Wan-style 1D sinusoidal timestep embedding: `[cos, sin]` order, float32."""
  if dim % 2 != 0:
    raise ValueError(f"sinusoidal_embedding_1d requires even dim, got {dim}.")
  half = dim // 2
  pos = position.astype(jnp.float32)
  freqs = jnp.power(10000.0, -jnp.arange(half, dtype=jnp.float32) / float(half))
  sinusoid = jnp.outer(pos, freqs)
  return jnp.concatenate([jnp.cos(sinusoid), jnp.sin(sinusoid)], axis=-1)


def get_1d_sincos_pos_embed(embed_dim: int, seq_len: int) -> np.ndarray:
  """Fixed 1D sin-cos positional embedding (`[sin, cos]` order) for ActionExpert."""
  if embed_dim % 2 != 0:
    raise ValueError(f"get_1d_sincos_pos_embed requires even embed_dim, got {embed_dim}.")
  omega = np.arange(embed_dim // 2, dtype=np.float64) / (embed_dim / 2.0)
  omega = 1.0 / (10000.0**omega)
  pos = np.arange(seq_len, dtype=np.float64)
  out = np.einsum("m,d->md", pos, omega)
  emb = np.concatenate([np.sin(out), np.cos(out)], axis=1).astype(np.float32)
  return emb[None, :, :]  # [1, seq_len, embed_dim]


def compute_wan_3d_rope_cos_sin(
    grid_sizes: Tuple[int, int, int],
    head_dim: int,
    theta: float = 10000.0,
) -> Tuple[Array, Array]:
  """Precomputes 3D RoPE (cos, sin) of shape `[F*H*W, head_dim // 2]` matching Motus `rope_apply`."""
  f_len, h_len, w_len = grid_sizes
  c_total = head_dim // 2
  c_f = c_total - 2 * (c_total // 3)
  c_h = c_total // 3
  c_w = c_total // 3

  def _axis_angles(length: int, c_axis: int) -> Array:
    dim_axis = 2 * c_axis
    inv_freq = 1.0 / jnp.power(theta, jnp.arange(0, dim_axis, 2, dtype=jnp.float32) / float(dim_axis))
    return jnp.outer(jnp.arange(length, dtype=jnp.float32), inv_freq)  # [length, c_axis]

  ang_f = jnp.broadcast_to(_axis_angles(f_len, c_f)[:, None, None, :], (f_len, h_len, w_len, c_f))
  ang_h = jnp.broadcast_to(_axis_angles(h_len, c_h)[None, :, None, :], (f_len, h_len, w_len, c_h))
  ang_w = jnp.broadcast_to(_axis_angles(w_len, c_w)[None, None, :, :], (f_len, h_len, w_len, c_w))
  angles = jnp.concatenate([ang_f, ang_h, ang_w], axis=-1).reshape(f_len * h_len * w_len, c_total)
  return jnp.cos(angles), jnp.sin(angles)


def apply_wan_3d_rope(x: Array, cos: Array, sin: Array) -> Array:
  """Applies complex-pair 3D RoPE to `[B, L, H, D]` video Q/K in float32 (matching `rope_apply`)."""
  x32 = x.astype(jnp.float32)
  x_pairs = x32.reshape(*x32.shape[:-1], -1, 2)
  x_real = x_pairs[..., 0]
  x_imag = x_pairs[..., 1]
  c = cos[None, :, None, :]
  s = sin[None, :, None, :]
  out_real = x_real * c - x_imag * s
  out_imag = x_real * s + x_imag * c
  return jnp.stack([out_real, out_imag], axis=-1).reshape(x.shape)


def _unpatchify(x: Array, grid_sizes: Tuple[int, int, int], patch_size: Tuple[int, int, int], out_dim: int) -> Array:
  """Reconstructs `[B, out_dim, F, H, W]` from `[B, F'*H'*W', prod(patch_size)*out_dim]`."""
  f_p, h_p, w_p = grid_sizes
  p_t, p_h, p_w = patch_size
  b = x.shape[0]
  x = x.reshape(b, f_p, h_p, w_p, p_t, p_h, p_w, out_dim)
  x = jnp.einsum("bfhwpqrc->bcfphqwr", x)
  return x.reshape(b, out_dim, f_p * p_t, h_p * p_h, w_p * p_w)


# ==============================================================================
# Normalization & Linear Building Blocks
# ==============================================================================


class MotusRMSNorm(nnx.Module):
  """WanRMSNorm: float32 RMS normalization across the full hidden dimension, scaled by `scale`."""

  def __init__(
      self,
      dim: int,
      eps: float = 1e-6,
      weights_dtype: jnp.dtype = jnp.float32,
      sharding: Sharding | None = None,
      tensor_name: str = "rms_norm_scale",
  ):
    self.dim = dim
    self.eps = eps
    self.scale = nnx.Param(
        nnx.initializers.ones(None, (dim,), weights_dtype),
        **param_metadata(sharding, tensor_name, (None,)),
    )

  def __call__(self, x: Array) -> Array:
    x32 = x.astype(jnp.float32)
    normed = x32 * jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + self.eps)
    return normed.astype(x.dtype) * self.scale[...].astype(x.dtype)


class MotusLayerNorm(nnx.Module):
  """WanLayerNorm: float32 LayerNorm with optional affine parameters."""

  def __init__(
      self,
      dim: int,
      eps: float = 1e-6,
      elementwise_affine: bool = False,
      weights_dtype: jnp.dtype = jnp.float32,
      sharding: Sharding | None = None,
      tensor_name: str = "layer_norm",
  ):
    self.dim = dim
    self.eps = eps
    self.elementwise_affine = elementwise_affine
    if elementwise_affine:
      self.scale = nnx.Param(
          nnx.initializers.ones(None, (dim,), weights_dtype),
          **param_metadata(sharding, f"{tensor_name}_scale", (None,)),
      )
      self.bias = nnx.Param(
          nnx.initializers.zeros(None, (dim,), weights_dtype),
          **param_metadata(sharding, f"{tensor_name}_bias", (None,)),
      )
    else:
      self.scale = nnx.data(None)
      self.bias = nnx.data(None)

  def __call__(self, x: Array) -> Array:
    x32 = x.astype(jnp.float32)
    mean = jnp.mean(x32, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x32 - mean), axis=-1, keepdims=True)
    normed = (x32 - mean) * jax.lax.rsqrt(var + self.eps)
    if self.elementwise_affine:
      normed = normed * self.scale[...].astype(jnp.float32) + self.bias[...].astype(jnp.float32)
    return normed.astype(x.dtype)


def _linear(
    rngs: nnx.Rngs,
    in_features: int,
    out_features: int,
    axes: Tuple[Optional[str], Optional[str]],
    tensor_name: str,
    sharding: Sharding | None,
    dtype: jnp.dtype,
    weights_dtype: jnp.dtype,
    precision: Optional[jax.lax.Precision],
    use_bias: bool = True,
) -> nnx.Linear:
  """`nnx.Linear` with lecun-normal / zero init and logical sharding metadata."""
  return nnx.Linear(
      in_features,
      out_features,
      use_bias=use_bias,
      rngs=rngs,
      dtype=dtype,
      param_dtype=weights_dtype,
      precision=precision,
      kernel_init=nnx.initializers.lecun_normal(),
      kernel_metadata=param_metadata(sharding, f"{tensor_name}_kernel", axes),
      bias_init=nnx.initializers.zeros,
      bias_metadata=param_metadata(sharding, f"{tensor_name}_bias", (axes[1],)),
  )


def _parse_mlp_depth(projector_type: str) -> int:
  """Parses Motus projector specs: `'linear'` -> 1, `'mlp{N}x_silu'` -> N."""
  if projector_type == "linear":
    return 1
  match = re.match(r"^mlp(\d+)x_silu$", projector_type)
  if match:
    return int(match.group(1))
  raise ValueError(f"Unknown projector type: {projector_type!r}")


class SiLUMLP(nnx.Module):
  """Multi-layer SiLU MLP matching Motus `build_mlp` / `build_condition_adapter`."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      in_features: int,
      out_features: int,
      projector_type: str = "mlp3x_silu",
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
      tensor_name: str = "silu_mlp",
  ):
    self.projector_type = projector_type
    depth = _parse_mlp_depth(projector_type)
    layers = []
    for i in range(depth):
      in_dim = in_features if i == 0 else out_features
      layers.append(
          _linear(
              rngs,
              in_dim,
              out_features,
              axes=(None, None),
              tensor_name=f"{tensor_name}_{i}",
              sharding=sharding,
              dtype=dtype,
              weights_dtype=weights_dtype,
              precision=precision,
              use_bias=True,
          )
      )
    self.layers = nnx.List(layers)

  def __call__(self, x: Array) -> Array:
    for i, layer in enumerate(self.layers):
      if i > 0:
        x = nnx.silu(x)
      x = layer(x)
    return x


# ==============================================================================
# Video Expert (Wan 2.2 DiT)
# ==============================================================================


class WanVideoSelfAttention(nnx.Module):
  """Wan2.2 self-attention projections (Q, K, V, O, QK-RMSNorm) for the video stream."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      num_heads: int,
      qk_norm: bool = True,
      eps: float = 1e-6,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    if dim % num_heads != 0:
      raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
    self.dim = dim
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.qk_norm = qk_norm
    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    self.q = _linear(rngs, dim, dim, ("embed", "heads"), "wan_self_q", **common)
    self.k = _linear(rngs, dim, dim, ("embed", "heads"), "wan_self_k", **common)
    self.v = _linear(rngs, dim, dim, ("embed", "heads"), "wan_self_v", **common)
    self.o = _linear(rngs, dim, dim, ("heads", "embed"), "wan_self_o", **common)
    if qk_norm:
      self.norm_q = MotusRMSNorm(dim, eps=eps, weights_dtype=jnp.float32, sharding=sharding, tensor_name="wan_norm_q")
      self.norm_k = MotusRMSNorm(dim, eps=eps, weights_dtype=jnp.float32, sharding=sharding, tensor_name="wan_norm_k")
    else:
      self.norm_q = nnx.data(None)
      self.norm_k = nnx.data(None)

  def project_qkv(self, x: Array) -> Tuple[Array, Array, Array]:
    b, seq_len, _ = x.shape
    q = self.q(x)
    k = self.k(x)
    v = self.v(x)
    if self.norm_q is not None:
      q = self.norm_q(q)
      k = self.norm_k(k)
    q = q.reshape(b, seq_len, self.num_heads, self.head_dim)
    k = k.reshape(b, seq_len, self.num_heads, self.head_dim)
    v = v.reshape(b, seq_len, self.num_heads, self.head_dim)
    return q, k, v


class WanVideoCrossAttention(nnx.Module):
  """Wan2.2 cross-attention over pre-projected T5 text context."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      num_heads: int,
      qk_norm: bool = True,
      eps: float = 1e-6,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    self.dim = dim
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.qk_norm = qk_norm
    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    self.q = _linear(rngs, dim, dim, ("embed", "heads"), "wan_cross_q", **common)
    self.k = _linear(rngs, dim, dim, ("embed", "heads"), "wan_cross_k", **common)
    self.v = _linear(rngs, dim, dim, ("embed", "heads"), "wan_cross_v", **common)
    self.o = _linear(rngs, dim, dim, ("heads", "embed"), "wan_cross_o", **common)
    if qk_norm:
      self.norm_q = MotusRMSNorm(
          dim, eps=eps, weights_dtype=jnp.float32, sharding=sharding, tensor_name="wan_cross_norm_q"
      )
      self.norm_k = MotusRMSNorm(
          dim, eps=eps, weights_dtype=jnp.float32, sharding=sharding, tensor_name="wan_cross_norm_k"
      )
    else:
      self.norm_q = nnx.data(None)
      self.norm_k = nnx.data(None)

  def __call__(self, x: Array, context: Array) -> Array:
    b, q_len, _ = x.shape
    kv_len = context.shape[1]
    q = self.q(x)
    k = self.k(context)
    v = self.v(context)
    if self.norm_q is not None:
      q = self.norm_q(q)
      k = self.norm_k(k)
    q = q.reshape(b, q_len, self.num_heads, self.head_dim)
    k = k.reshape(b, kv_len, self.num_heads, self.head_dim)
    v = v.reshape(b, kv_len, self.num_heads, self.head_dim)
    out = jax.nn.dot_product_attention(q, k, v, scale=self.head_dim**-0.5)
    return self.o(out.reshape(b, q_len, self.dim))


class WanVideoExpertBlock(nnx.Module):
  """Single Wan2.2 transformer block owning video-side attention, cross-attention, FFN, and AdaLN."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      ffn_dim: int,
      num_heads: int,
      qk_norm: bool = True,
      cross_attn_norm: bool = True,
      eps: float = 1e-6,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    self.dim = dim
    self.dtype = dtype
    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    self.norm1 = MotusLayerNorm(dim, eps=eps, elementwise_affine=False)
    self.self_attn = WanVideoSelfAttention(rngs, dim, num_heads, qk_norm=qk_norm, eps=eps, **common)
    self.norm3 = (
        MotusLayerNorm(
            dim, eps=eps, elementwise_affine=True, weights_dtype=jnp.float32, sharding=sharding, tensor_name="wan_norm3"
        )
        if cross_attn_norm
        else nnx.data(None)
    )
    self.cross_attn = WanVideoCrossAttention(rngs, dim, num_heads, qk_norm=qk_norm, eps=eps, **common)
    self.norm2 = MotusLayerNorm(dim, eps=eps, elementwise_affine=False)
    self.ffn_0 = _linear(rngs, dim, ffn_dim, ("embed", "mlp"), "wan_ffn_0", **common)
    self.ffn_2 = _linear(rngs, ffn_dim, dim, ("mlp", "embed"), "wan_ffn_2", **common)
    self.modulation = nnx.Param(
        nnx.initializers.normal(stddev=dim**-0.5)(rngs.params(), (1, 6, dim), jnp.float32),
        **param_metadata(sharding, "wan_modulation", (None, None, None)),
    )

  def compute_adaln(self, video_adaln_params: Array) -> Tuple[Array, ...]:
    mod = self.modulation[...][None, :, :, :].astype(jnp.float32) + video_adaln_params.astype(jnp.float32)
    return tuple(jnp.squeeze(chunk, axis=2) for chunk in jnp.split(mod, 6, axis=2))

  def apply_cross_attn(self, video_tokens: Array, t5_context: Array) -> Array:
    normed = self.norm3(video_tokens) if self.norm3 is not None else video_tokens
    return video_tokens + self.cross_attn(normed, t5_context)

  def apply_ffn(self, video_tokens: Array, v_mod: Tuple[Array, ...]) -> Array:
    ffn_in = (self.norm2(video_tokens).astype(jnp.float32) * (1.0 + v_mod[4]) + v_mod[3]).astype(self.dtype)
    ffn_out = self.ffn_2(nnx.gelu(self.ffn_0(ffn_in), approximate=True))
    return (video_tokens.astype(jnp.float32) + ffn_out.astype(jnp.float32) * v_mod[5]).astype(self.dtype)


class WanVideoHead(nnx.Module):
  """Wan2.2 output head with 2-way AdaLN modulation."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      out_dim: int,
      patch_size: Tuple[int, int, int],
      eps: float = 1e-6,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    self.dtype = dtype
    proj_dim = math.prod(patch_size) * out_dim
    self.norm = MotusLayerNorm(dim, eps=eps, elementwise_affine=False)
    self.head = _linear(
        rngs,
        dim,
        proj_dim,
        axes=("embed", None),
        tensor_name="wan_head",
        sharding=sharding,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        use_bias=True,
    )
    self.modulation = nnx.Param(
        nnx.initializers.normal(stddev=dim**-0.5)(rngs.params(), (1, 2, dim), jnp.float32),
        **param_metadata(sharding, "wan_head_modulation", (None, None, None)),
    )

  def __call__(self, x: Array, time_emb: Array) -> Array:
    mod = self.modulation[...][None, :, :, :].astype(jnp.float32) + time_emb[:, :, None, :].astype(jnp.float32)
    e0, e1 = (jnp.squeeze(chunk, axis=2) for chunk in jnp.split(mod, 2, axis=2))
    head_in = (self.norm(x).astype(jnp.float32) * (1.0 + e1) + e0).astype(self.dtype)
    return self.head(head_in)


class WanVideoExpert(nnx.Module):
  """Wan2.2-5B Video Expert container (patchify, text/time embedders, blocks, head)."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      patch_size: Tuple[int, int, int] = (1, 2, 2),
      in_channels: int = 48,
      out_channels: int = 48,
      dim: int = 3072,
      ffn_dim: int = 14336,
      freq_dim: int = 256,
      text_dim: int = 4096,
      num_heads: int = 24,
      num_layers: int = 30,
      qk_norm: bool = True,
      cross_attn_norm: bool = True,
      eps: float = 1e-6,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    self.patch_size = tuple(patch_size)
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.dim = dim
    self.ffn_dim = ffn_dim
    self.freq_dim = freq_dim
    self.text_dim = text_dim
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.num_layers = num_layers
    self.dtype = dtype

    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    fp32_common = {"sharding": sharding, "dtype": jnp.float32, "weights_dtype": jnp.float32, "precision": precision}

    self.patch_embedding = nnx.Conv(
        in_features=in_channels,
        out_features=dim,
        kernel_size=self.patch_size,
        strides=self.patch_size,
        padding="VALID",
        use_bias=True,
        rngs=rngs,
        dtype=dtype,
        param_dtype=weights_dtype,
        precision=precision,
        kernel_metadata=param_metadata(sharding, "wan_patch_kernel", (None, None, None, None, "embed")),
        bias_metadata=param_metadata(sharding, "wan_patch_bias", ("embed",)),
    )
    self.text_embedding_0 = _linear(rngs, text_dim, dim, (None, "embed"), "wan_text_0", **common)
    self.text_embedding_2 = _linear(rngs, dim, dim, ("embed", None), "wan_text_2", **common)
    self.time_embedding_0 = _linear(rngs, freq_dim, dim, (None, None), "wan_time_0", **fp32_common)
    self.time_embedding_2 = _linear(rngs, dim, dim, (None, None), "wan_time_2", **fp32_common)
    self.time_projection = _linear(rngs, dim, dim * 6, (None, None), "wan_time_proj", **fp32_common)

    self.blocks = nnx.List(
        [
            WanVideoExpertBlock(
                rngs,
                dim=dim,
                ffn_dim=ffn_dim,
                num_heads=num_heads,
                qk_norm=qk_norm,
                cross_attn_norm=cross_attn_norm,
                eps=eps,
                **common,
            )
            for _ in range(num_layers)
        ]
    )
    self.head = WanVideoHead(rngs, dim=dim, out_dim=out_channels, patch_size=self.patch_size, eps=eps, **common)

  def patchify(self, video_latent: Array) -> Tuple[Array, Tuple[int, int, int]]:
    """Patchifies `[B, C_in, F, H, W]` -> (`[B, F'*H'*W', dim]`, `(F', H', W')`)."""
    # nnx.Conv expects channel-last [B, F, H, W, C_in].
    x = jnp.transpose(video_latent.astype(self.dtype), (0, 2, 3, 4, 1))
    patched = self.patch_embedding(x)  # [B, F', H', W', dim]
    b, f_p, h_p, w_p, d = patched.shape
    return patched.reshape(b, f_p * h_p * w_p, d), (f_p, h_p, w_p)

  def project_text(self, text_embeddings: Array) -> Array:
    """Projects T5 text embeddings `[B, L_t, text_dim]` -> `[B, L_t, dim]`."""
    return self.text_embedding_2(nnx.gelu(self.text_embedding_0(text_embeddings.astype(self.dtype)), approximate=True))

  def get_time_embedding(self, timestep: Array) -> Tuple[Array, Array]:
    """Computes float32 `(time_emb [B, L_t_or_1, dim], adaln_params [B, L_t_or_1, 6, dim])`."""
    if timestep.ndim == 1:
      b = timestep.shape[0]
      seq_t = 1
      t_flat = timestep
    else:
      b, seq_t = timestep.shape
      t_flat = timestep.reshape(-1)
    sin_emb = sinusoidal_embedding_1d(self.freq_dim, t_flat).reshape(b, seq_t, self.freq_dim)
    t_emb = self.time_embedding_2(nnx.silu(self.time_embedding_0(sin_emb)))
    t_proj = self.time_projection(nnx.silu(t_emb)).reshape(b, seq_t, 6, self.dim)
    return t_emb.astype(jnp.float32), t_proj.astype(jnp.float32)

  def apply_head(self, video_tokens: Array, time_emb: Array, grid_sizes: Tuple[int, int, int]) -> Array:
    """Applies output head + unpatchify -> `[B, out_channels, F, H, W]` float32."""
    out = self.head(video_tokens, time_emb)
    return _unpatchify(out, grid_sizes, self.patch_size, self.out_channels).astype(jnp.float32)


# ==============================================================================
# Action Expert
# ==============================================================================


class StateActionEncoder(nnx.Module):
  """Encodes `[B, 1, state_dim]` + `[B, action_chunk_size, action_dim]` + optional registers."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      state_dim: int,
      action_dim: int,
      dim: int,
      chunk_size: int,
      num_registers: int,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    self.state_encoder = SiLUMLP(rngs, state_dim, dim, "mlp3x_silu", tensor_name="state_enc", **common)
    self.action_encoder = SiLUMLP(rngs, action_dim, dim, "mlp3x_silu", tensor_name="action_enc", **common)
    max_seq_len = chunk_size + 1 + num_registers
    self.pos_embedding = nnx.data(get_1d_sincos_pos_embed(dim, max_seq_len))
    self.dtype = dtype

  def __call__(self, state_tokens: Array, action_tokens: Array, registers: Optional[Array] = None) -> Array:
    state_enc = self.state_encoder(state_tokens.astype(self.dtype))
    action_enc = self.action_encoder(action_tokens.astype(self.dtype))
    parts = [state_enc, action_enc]
    if registers is not None:
      parts.append(registers.astype(self.dtype))
    encoded = jnp.concatenate(parts, axis=1)
    seq_len = encoded.shape[1]
    pos = jnp.asarray(self.pos_embedding[:, :seq_len, :], dtype=encoded.dtype)
    return encoded + pos


class ActionEncoder(nnx.Module):
  """Action-only encoder for `training_mode == 'pretrain'` (no robot state token)."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      action_dim: int,
      dim: int,
      chunk_size: int,
      num_registers: int,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    self.action_encoder = SiLUMLP(rngs, action_dim, dim, "mlp3x_silu", tensor_name="action_enc", **common)
    max_seq_len = chunk_size + num_registers
    self.pos_embedding = nnx.data(get_1d_sincos_pos_embed(dim, max_seq_len))
    self.dtype = dtype

  def __call__(self, state_tokens: Optional[Array], action_tokens: Array, registers: Optional[Array] = None) -> Array:
    del state_tokens
    encoded = self.action_encoder(action_tokens.astype(self.dtype))
    if registers is not None:
      encoded = jnp.concatenate([encoded, registers.astype(self.dtype)], axis=1)
    seq_len = encoded.shape[1]
    pos = jnp.asarray(self.pos_embedding[:, :seq_len, :], dtype=encoded.dtype)
    return encoded + pos


class ActionExpertBlock(nnx.Module):
  """Single Action Expert block projecting action tokens into the shared Wan head space."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      ffn_dim: int,
      wan_dim: int,
      wan_num_heads: int,
      eps: float = 1e-6,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    if wan_dim % wan_num_heads != 0:
      raise ValueError(f"wan_dim ({wan_dim}) must be divisible by wan_num_heads ({wan_num_heads}).")
    self.dim = dim
    self.wan_dim = wan_dim
    self.wan_num_heads = wan_num_heads
    self.wan_head_dim = wan_dim // wan_num_heads
    self.dtype = dtype
    self.precision = precision

    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    self.norm1 = MotusLayerNorm(dim, eps=eps, elementwise_affine=False)
    self.norm2 = MotusLayerNorm(dim, eps=eps, elementwise_affine=False)

    qkv_std = (dim * self.wan_head_dim) ** -0.5
    self.wan_action_qkv = nnx.Param(
        nnx.initializers.normal(stddev=qkv_std)(rngs.params(), (3, wan_num_heads, dim, self.wan_head_dim), weights_dtype),
        **param_metadata(sharding, "action_qkv", (None, "heads", None, None)),
    )
    self.wan_action_o = _linear(rngs, wan_dim, dim, ("heads", None), "action_o", use_bias=False, **common)
    self.wan_action_norm_q = MotusRMSNorm(
        wan_dim, eps=eps, weights_dtype=jnp.float32, sharding=sharding, tensor_name="action_norm_q"
    )
    self.wan_action_norm_k = MotusRMSNorm(
        wan_dim, eps=eps, weights_dtype=jnp.float32, sharding=sharding, tensor_name="action_norm_k"
    )
    self.ffn_0 = _linear(rngs, dim, ffn_dim, (None, "mlp"), "action_ffn_0", **common)
    self.ffn_2 = _linear(rngs, ffn_dim, dim, ("mlp", None), "action_ffn_2", **common)
    self.modulation = nnx.Param(
        nnx.initializers.normal(stddev=dim**-0.5)(rngs.params(), (1, 6, dim), jnp.float32),
        **param_metadata(sharding, "action_modulation", (None, None, None)),
    )

  def compute_adaln(self, action_adaln_params: Array) -> Tuple[Array, ...]:
    mod = self.modulation[...][None, :, :, :].astype(jnp.float32) + action_adaln_params.astype(jnp.float32)
    return tuple(jnp.squeeze(chunk, axis=2) for chunk in jnp.split(mod, 6, axis=2))

  def project_qkv(self, action_tokens: Array, a_mod: Tuple[Array, ...]) -> Tuple[Array, Array, Array]:
    b, seq_len, _ = action_tokens.shape
    norm_action = (self.norm1(action_tokens).astype(jnp.float32) * (1.0 + a_mod[1]) + a_mod[0]).astype(self.dtype)
    qkv = jnp.einsum(
        "btd,knde->kbtne",
        norm_action,
        self.wan_action_qkv[...].astype(self.dtype),
        precision=self.precision,
    )
    q_h, k_h, v_h = qkv[0], qkv[1], qkv[2]
    q = self.wan_action_norm_q(q_h.reshape(b, seq_len, self.wan_dim)).reshape(
        b, seq_len, self.wan_num_heads, self.wan_head_dim
    )
    k = self.wan_action_norm_k(k_h.reshape(b, seq_len, self.wan_dim)).reshape(
        b, seq_len, self.wan_num_heads, self.wan_head_dim
    )
    v = v_h.reshape(b, seq_len, self.wan_num_heads, self.wan_head_dim)
    return q, k, v

  def apply_ffn(self, action_tokens: Array, a_mod: Tuple[Array, ...]) -> Array:
    ffn_in = (self.norm2(action_tokens).astype(jnp.float32) * (1.0 + a_mod[4]) + a_mod[3]).astype(self.dtype)
    ffn_out = self.ffn_2(nnx.gelu(self.ffn_0(ffn_in), approximate=True))
    return (action_tokens.astype(jnp.float32) + ffn_out.astype(jnp.float32) * a_mod[5]).astype(self.dtype)


class ActionDecoder(nnx.Module):
  """Output head decoding action velocity predictions with 2-way AdaLN modulation."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      action_dim: int,
      eps: float = 1e-6,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    self.dtype = dtype
    self.norm = MotusLayerNorm(dim, eps=eps, elementwise_affine=False)
    self.action_head = SiLUMLP(
        rngs,
        dim,
        action_dim,
        projector_type="mlp1x_silu",
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=precision,
        sharding=sharding,
        tensor_name="action_head",
    )
    self.modulation = nnx.Param(
        nnx.initializers.normal(stddev=dim**-0.5)(rngs.params(), (1, 2, dim), jnp.float32),
        **param_metadata(sharding, "action_decoder_modulation", (None, None, None)),
    )

  def __call__(self, x: Array, time_emb: Array) -> Array:
    mod = self.modulation[...][None, :, :, :].astype(jnp.float32) + time_emb[:, :, None, :].astype(jnp.float32)
    e0, e1 = (jnp.squeeze(chunk, axis=2) for chunk in jnp.split(mod, 2, axis=2))
    z = (self.norm(x).astype(jnp.float32) * (1.0 + e1) + e0).astype(self.dtype)
    return self.action_head(z)


class ActionExpert(nnx.Module):
  """Action Expert model (~641M params at default dims) for robot action flow matching."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int = 1024,
      ffn_dim: int = 4096,
      num_layers: int = 30,
      state_dim: int = 14,
      action_dim: int = 14,
      chunk_size: int = 17,
      num_registers: int = 4,
      wan_dim: int = 3072,
      wan_num_heads: int = 24,
      freq_dim: int = 256,
      eps: float = 1e-6,
      training_mode: str = "finetune",
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    self.dim = dim
    self.ffn_dim = ffn_dim
    self.num_layers = num_layers
    self.state_dim = state_dim
    self.action_dim = action_dim
    self.chunk_size = chunk_size
    self.num_registers = num_registers
    self.freq_dim = freq_dim
    self.training_mode = training_mode
    self.dtype = dtype

    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    fp32_common = {"sharding": sharding, "dtype": jnp.float32, "weights_dtype": jnp.float32, "precision": precision}

    if training_mode == "pretrain":
      self.input_encoder = ActionEncoder(
          rngs, action_dim=action_dim, dim=dim, chunk_size=chunk_size, num_registers=num_registers, **common
      )
    else:
      self.input_encoder = StateActionEncoder(
          rngs,
          state_dim=state_dim,
          action_dim=action_dim,
          dim=dim,
          chunk_size=chunk_size,
          num_registers=num_registers,
          **common,
      )

    self.time_embedding_0 = _linear(rngs, freq_dim, dim, (None, None), "action_time_0", **fp32_common)
    self.time_embedding_2 = _linear(rngs, dim, dim, (None, None), "action_time_2", **fp32_common)
    self.time_projection = _linear(rngs, dim, dim * 6, (None, None), "action_time_proj", **fp32_common)

    self.blocks = nnx.List(
        [
            ActionExpertBlock(
                rngs,
                dim=dim,
                ffn_dim=ffn_dim,
                wan_dim=wan_dim,
                wan_num_heads=wan_num_heads,
                eps=eps,
                **common,
            )
            for _ in range(num_layers)
        ]
    )

    if num_registers > 0:
      self.registers = nnx.Param(
          nnx.initializers.normal(stddev=0.02)(rngs.params(), (1, num_registers, dim), weights_dtype),
          **param_metadata(sharding, "action_registers", (None, None, None)),
      )
    else:
      self.registers = nnx.data(None)

    self.decoder = ActionDecoder(rngs, dim=dim, action_dim=action_dim, eps=eps, **common)

  def get_time_embedding(self, timestep: Array) -> Tuple[Array, Array]:
    """Computes float32 `(time_emb [B, L_t_or_1, dim], adaln_params [B, L_t_or_1, 6, dim])`."""
    if timestep.ndim == 1:
      b = timestep.shape[0]
      seq_t = 1
      t_flat = timestep
    else:
      b, seq_t = timestep.shape
      t_flat = timestep.reshape(-1)
    sin_emb = sinusoidal_embedding_1d(self.freq_dim, t_flat).reshape(b, seq_t, self.freq_dim)
    a_e = self.time_embedding_2(nnx.silu(self.time_embedding_0(sin_emb)))
    a_e0 = self.time_projection(nnx.silu(a_e)).reshape(b, seq_t, 6, self.dim)
    return a_e.astype(jnp.float32), a_e0.astype(jnp.float32)

  def encode_inputs(self, state_tokens: Optional[Array], action_latent: Array) -> Array:
    """Encodes robot state + noisy action chunk + optional register tokens."""
    b = action_latent.shape[0]
    registers = None
    if self.registers is not None:
      registers = jnp.broadcast_to(self.registers[...], (b, self.num_registers, self.dim))
    if self.training_mode == "pretrain":
      return self.input_encoder(None, action_latent, registers)
    if state_tokens is None:
      raise ValueError("state_tokens is required when training_mode != 'pretrain'.")
    if state_tokens.ndim == 2:
      state_tokens = state_tokens[:, None, :]
    return self.input_encoder(state_tokens, action_latent, registers)

  def decode_actions(self, action_tokens: Array, action_head_time_emb: Array) -> Array:
    """Decodes action velocity and slices out the state token and trailing register tokens."""
    full_pred = self.decoder(action_tokens, action_head_time_emb)
    start = 0 if self.training_mode == "pretrain" else 1
    end = full_pred.shape[1] - self.num_registers
    return full_pred[:, start:end, :].astype(jnp.float32)


# ==============================================================================
# Understanding Expert (Qwen3-VL feature adapter + MoT blocks)
# ==============================================================================


class UndExpertBlock(nnx.Module):
  """Single Understanding Expert block projecting VLM tokens into the shared Wan head space."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int,
      ffn_dim: int,
      wan_dim: int,
      wan_num_heads: int,
      eps: float = 1e-5,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    self.dim = dim
    self.wan_dim = wan_dim
    self.wan_num_heads = wan_num_heads
    self.wan_head_dim = wan_dim // wan_num_heads
    self.dtype = dtype
    self.precision = precision

    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    self.norm1 = MotusLayerNorm(dim, eps=eps, elementwise_affine=False)
    self.norm2 = MotusLayerNorm(dim, eps=eps, elementwise_affine=False)

    qkv_std = (dim * self.wan_head_dim) ** -0.5
    self.wan_und_qkv = nnx.Param(
        nnx.initializers.normal(stddev=qkv_std)(rngs.params(), (3, wan_num_heads, dim, self.wan_head_dim), weights_dtype),
        **param_metadata(sharding, "und_qkv", (None, "heads", None, None)),
    )
    self.wan_und_o = _linear(rngs, wan_dim, dim, ("heads", None), "und_o", use_bias=False, **common)
    self.wan_und_norm_q = MotusRMSNorm(
        wan_dim, eps=eps, weights_dtype=jnp.float32, sharding=sharding, tensor_name="und_norm_q"
    )
    self.wan_und_norm_k = MotusRMSNorm(
        wan_dim, eps=eps, weights_dtype=jnp.float32, sharding=sharding, tensor_name="und_norm_k"
    )
    self.ffn_0 = _linear(rngs, dim, ffn_dim, (None, "mlp"), "und_ffn_0", **common)
    self.ffn_2 = _linear(rngs, ffn_dim, dim, ("mlp", None), "und_ffn_2", **common)

  def project_qkv(self, und_tokens: Array) -> Tuple[Array, Array, Array]:
    b, seq_len, _ = und_tokens.shape
    norm_und = self.norm1(und_tokens).astype(self.dtype)
    qkv = jnp.einsum(
        "btd,knde->kbtne",
        norm_und,
        self.wan_und_qkv[...].astype(self.dtype),
        precision=self.precision,
    )
    q_h, k_h, v_h = qkv[0], qkv[1], qkv[2]
    q = self.wan_und_norm_q(q_h.reshape(b, seq_len, self.wan_dim)).reshape(
        b, seq_len, self.wan_num_heads, self.wan_head_dim
    )
    k = self.wan_und_norm_k(k_h.reshape(b, seq_len, self.wan_dim)).reshape(
        b, seq_len, self.wan_num_heads, self.wan_head_dim
    )
    v = v_h.reshape(b, seq_len, self.wan_num_heads, self.wan_head_dim)
    return q, k, v

  def apply_ffn(self, und_tokens: Array) -> Array:
    ffn_out = self.ffn_2(nnx.gelu(self.ffn_0(self.norm2(und_tokens).astype(self.dtype)), approximate=True))
    return (und_tokens + ffn_out).astype(self.dtype)


class UndExpert(nnx.Module):
  """Understanding Expert adapting Qwen3-VL hidden states into the trimodal MoT trunk."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      dim: int = 512,
      ffn_dim: int = 2048,
      num_layers: int = 30,
      vlm_input_dim: int = 2048,
      vlm_projector_type: str = "mlp3x_silu",
      wan_dim: int = 3072,
      wan_num_heads: int = 24,
      eps: float = 1e-5,
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
  ):
    self.dim = dim
    self.ffn_dim = ffn_dim
    self.num_layers = num_layers
    self.vlm_input_dim = vlm_input_dim
    self.vlm_projector_type = vlm_projector_type
    self.dtype = dtype

    common = {"sharding": sharding, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision}
    self.vlm_adapter = SiLUMLP(
        rngs,
        vlm_input_dim,
        dim,
        projector_type=vlm_projector_type,
        tensor_name="vlm_adapter",
        **common,
    )
    self.blocks = nnx.List(
        [
            UndExpertBlock(
                rngs,
                dim=dim,
                ffn_dim=ffn_dim,
                wan_dim=wan_dim,
                wan_num_heads=wan_num_heads,
                eps=eps,
                **common,
            )
            for _ in range(num_layers)
        ]
    )


# ==============================================================================
# Top-Level Trimodal MoT Transformer
# ==============================================================================


class MotusMoTTransformer(nnx.Module):
  """Motus 3-Expert Mixture-of-Transformers (Wan2.2 Video + Action + Understanding).

  Supports UniDiffuser-style dual timesteps `(video_timestep, action_timestep)` for
  joint video-action generation, World Model mode (fixed action), or VLA mode.
  """

  def __init__(
      self,
      rngs: nnx.Rngs,
      # Video expert (Wan2.2-5B) parameters
      patch_size: Sequence[int] = (1, 2, 2),
      in_channels: int = 48,
      out_channels: int = 48,
      wan_dim: int = 3072,
      wan_ffn_dim: int = 14336,
      wan_num_heads: int = 24,
      num_layers: int = 30,
      freq_dim: int = 256,
      text_dim: int = 4096,
      qk_norm: bool = True,
      cross_attn_norm: bool = True,
      wan_eps: float = 1e-6,
      # Action expert parameters
      action_expert_dim: int = 1024,
      action_expert_ffn_dim: int = 4096,
      state_dim: int = 14,
      action_dim: int = 14,
      action_chunk_size: int = 16,
      num_registers: int = 4,
      action_eps: float = 1e-6,
      training_mode: str = "finetune",
      # Understanding expert parameters
      und_expert_dim: int = 512,
      und_expert_ffn_dim: int = 2048,
      vlm_input_dim: int = 2048,
      vlm_projector_type: str = "mlp3x_silu",
      und_eps: float = 1e-5,
      # Runtime / sharding parameters
      dtype: jnp.dtype = jnp.bfloat16,
      weights_dtype: jnp.dtype = jnp.bfloat16,
      precision: Optional[jax.lax.Precision] = None,
      sharding: Sharding | None = None,
      attention: str = "dot_product",
      flash_block_sizes: Optional[BlockSizes] = None,
      flash_min_seq_length: int = 4096,
      mask_padding_tokens: bool = True,
  ):
    self.patch_size = tuple(patch_size)
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.wan_dim = wan_dim
    self.wan_num_heads = wan_num_heads
    self.wan_head_dim = wan_dim // wan_num_heads
    self.num_layers = num_layers
    self.action_dim = action_dim
    self.state_dim = state_dim
    self.action_chunk_size = action_chunk_size
    self.num_registers = num_registers
    self.training_mode = training_mode
    self.dtype = jnp.dtype(dtype)
    self.weights_dtype = jnp.dtype(weights_dtype)
    self.sharding = sharding
    self.attention = attention

    chunk_size_for_expert = action_chunk_size if training_mode == "pretrain" else action_chunk_size + 1

    common = {
        "dtype": self.dtype,
        "weights_dtype": self.weights_dtype,
        "precision": precision,
        "sharding": sharding,
    }
    self.wan_model = WanVideoExpert(
        rngs,
        patch_size=self.patch_size,
        in_channels=in_channels,
        out_channels=out_channels,
        dim=wan_dim,
        ffn_dim=wan_ffn_dim,
        freq_dim=freq_dim,
        text_dim=text_dim,
        num_heads=wan_num_heads,
        num_layers=num_layers,
        qk_norm=qk_norm,
        cross_attn_norm=cross_attn_norm,
        eps=wan_eps,
        **common,
    )
    self.action_expert = ActionExpert(
        rngs,
        dim=action_expert_dim,
        ffn_dim=action_expert_ffn_dim,
        num_layers=num_layers,
        state_dim=state_dim,
        action_dim=action_dim,
        chunk_size=chunk_size_for_expert,
        num_registers=num_registers,
        wan_dim=wan_dim,
        wan_num_heads=wan_num_heads,
        freq_dim=freq_dim,
        eps=action_eps,
        training_mode=training_mode,
        **common,
    )
    self.und_expert = UndExpert(
        rngs,
        dim=und_expert_dim,
        ffn_dim=und_expert_ffn_dim,
        num_layers=num_layers,
        vlm_input_dim=vlm_input_dim,
        vlm_projector_type=vlm_projector_type,
        wan_dim=wan_dim,
        wan_num_heads=wan_num_heads,
        eps=und_eps,
        **common,
    )

    self.joint_attention_op = nnx.data(None)
    if attention == "flash":
      self.joint_attention_op = AttentionOp(
          sharding=sharding,
          attention_kernel="flash",
          scale=self.wan_head_dim**-0.5,
          heads=wan_num_heads,
          dim_head=self.wan_head_dim,
          axis_names_q=(BATCH, SELF_ATTN_HEAD, SELF_ATTN_Q_LENGTH, D_KV),
          axis_names_kv=(BATCH, SELF_ATTN_HEAD, SELF_ATTN_KV_LENGTH, D_KV),
          flash_min_seq_length=flash_min_seq_length,
          flash_block_sizes=flash_block_sizes,
          dtype=self.dtype,
          mask_padding_tokens=mask_padding_tokens,
      )

  def _run_joint_attention(self, q: Array, k: Array, v: Array) -> Array:
    """Runs trimodal attention on `[B, L_total, H, D]` -> `[B, L_total, H, D]`."""
    if self.joint_attention_op is None:
      return jax.nn.dot_product_attention(q, k, v, scale=self.wan_head_dim**-0.5)
    q_t, k_t, v_t = (jnp.transpose(x, (0, 2, 1, 3)) for x in (q, k, v))
    out = self.joint_attention_op.apply_attention(q_t, k_t, v_t)
    return jnp.transpose(out, (0, 2, 1, 3))

  def __call__(
      self,
      video_latent: Array,
      video_timestep: Array,
      action_latent: Optional[Array] = None,
      action_timestep: Optional[Array] = None,
      state_tokens: Optional[Array] = None,
      t5_context: Optional[Array] = None,
      und_features: Optional[Array] = None,
      und_tokens: Optional[Array] = None,
      t5_context_precomputed: bool = False,
  ) -> Tuple[Array, Optional[Array]]:
    """Trimodal MoT forward pass predicting `(video_velocity, action_velocity)`.

    Args:
      video_latent: Noisy video latent `[B, in_channels, F, H, W]`.
      video_timestep: Video diffusion timestep `[B]` or `[B, L_v]` (scaled in `[0, 1000]`).
      action_latent: Optional noisy action chunk `[B, action_chunk_size, action_dim]`.
      action_timestep: Action diffusion timestep `[B]` or `[B, L_a]` (defaults to `video_timestep`).
      state_tokens: Robot state `[B, state_dim]` or `[B, 1, state_dim]` (required in `finetune` mode
        when `action_latent` is provided).
      t5_context: Optional T5 text embeddings `[B, L_t, text_dim]` (or `[B, L_t, wan_dim]` if
        `t5_context_precomputed=True`).
      und_features: Optional raw VLM last-layer features `[B, L_u, vlm_input_dim]`.
      und_tokens: Optional pre-adapted understanding tokens `[B, L_u, und_expert_dim]`.
      t5_context_precomputed: If True, `t5_context` is already projected to `wan_dim`.

    Returns:
      `(video_velocity [B, out_channels, F, H, W], action_velocity [B, action_chunk_size, action_dim] | None)`.
    """
    # 1. Prepare modality tokens.
    video_tokens, grid_sizes = self.wan_model.patchify(video_latent)
    video_tokens = constrain(self.sharding, video_tokens, "video_tokens", _VIDEO_ACTIVATION_AXES)
    b, l_v, _ = video_tokens.shape

    video_head_time_emb, video_adaln_params = self.wan_model.get_time_embedding(video_timestep)
    cos_v, sin_v = compute_wan_3d_rope_cos_sin(grid_sizes, self.wan_head_dim)

    processed_t5 = None
    if t5_context is not None:
      processed_t5 = t5_context.astype(self.dtype) if t5_context_precomputed else self.wan_model.project_text(t5_context)

    action_tokens = None
    action_head_time_emb = None
    action_adaln_params = None
    if action_latent is not None:
      action_tokens = self.action_expert.encode_inputs(state_tokens, action_latent)
      t_act = video_timestep if action_timestep is None else action_timestep
      action_head_time_emb, action_adaln_params = self.action_expert.get_time_embedding(t_act)

    if und_tokens is None and und_features is not None:
      und_tokens = self.und_expert.vlm_adapter(und_features.astype(self.dtype))
    elif und_tokens is not None:
      und_tokens = und_tokens.astype(self.dtype)

    # 2. Trimodal MoT transformer stack.
    for layer_idx in range(self.num_layers):
      wan_block = self.wan_model.blocks[layer_idx]
      v_mod = wan_block.compute_adaln(video_adaln_params)

      # Video Q, K, V with 3D RoPE.
      norm_video = (wan_block.norm1(video_tokens).astype(jnp.float32) * (1.0 + v_mod[1]) + v_mod[0]).astype(self.dtype)
      q_v, k_v, v_v = wan_block.self_attn.project_qkv(norm_video)
      q_v = apply_wan_3d_rope(q_v, cos_v, sin_v).astype(self.dtype)
      k_v = apply_wan_3d_rope(k_v, cos_v, sin_v).astype(self.dtype)

      q_parts = [q_v]
      k_parts = [k_v]
      v_parts = [v_v]

      # Action Q, K, V (no RoPE).
      a_mod = None
      l_a = 0
      if action_tokens is not None:
        action_block = self.action_expert.blocks[layer_idx]
        a_mod = action_block.compute_adaln(action_adaln_params)
        q_a, k_a, v_a = action_block.project_qkv(action_tokens, a_mod)
        q_parts.append(q_a)
        k_parts.append(k_a)
        v_parts.append(v_a)
        l_a = action_tokens.shape[1]

      # Understanding Q, K, V (no RoPE).
      l_u = 0
      if und_tokens is not None:
        und_block = self.und_expert.blocks[layer_idx]
        q_u, k_u, v_u = und_block.project_qkv(und_tokens)
        q_parts.append(q_u)
        k_parts.append(k_u)
        v_parts.append(v_u)
        l_u = und_tokens.shape[1]

      # Shared joint attention across all present modalities.
      q_cat = jnp.concatenate(q_parts, axis=1)
      k_cat = jnp.concatenate(k_parts, axis=1)
      v_cat = jnp.concatenate(v_parts, axis=1)
      attn_out = self._run_joint_attention(q_cat, k_cat, v_cat)

      # Split outputs and apply per-expert output projections & residuals.
      v_out = wan_block.self_attn.o(attn_out[:, :l_v, :, :].reshape(b, l_v, self.wan_dim))
      video_tokens = (video_tokens.astype(jnp.float32) + v_out.astype(jnp.float32) * v_mod[2]).astype(self.dtype)

      offset = l_v
      if action_tokens is not None:
        action_block = self.action_expert.blocks[layer_idx]
        a_out = action_block.wan_action_o(attn_out[:, offset : offset + l_a, :, :].reshape(b, l_a, self.wan_dim))
        action_tokens = (action_tokens.astype(jnp.float32) + a_out.astype(jnp.float32) * a_mod[2]).astype(self.dtype)
        offset += l_a

      if und_tokens is not None:
        und_block = self.und_expert.blocks[layer_idx]
        u_out = und_block.wan_und_o(attn_out[:, offset : offset + l_u, :, :].reshape(b, l_u, self.wan_dim))
        und_tokens = (und_tokens + u_out).astype(self.dtype)

      # Video cross-attention with T5 embeddings.
      if processed_t5 is not None:
        video_tokens = wan_block.apply_cross_attn(video_tokens, processed_t5)

      # Per-expert FFNs.
      video_tokens = wan_block.apply_ffn(video_tokens, v_mod)
      video_tokens = constrain(self.sharding, video_tokens, "video_tokens", _VIDEO_ACTIVATION_AXES)
      if action_tokens is not None:
        action_tokens = self.action_expert.blocks[layer_idx].apply_ffn(action_tokens, a_mod)
      if und_tokens is not None:
        und_tokens = self.und_expert.blocks[layer_idx].apply_ffn(und_tokens)

    # 3. Output heads.
    video_velocity = self.wan_model.apply_head(video_tokens, video_head_time_emb, grid_sizes)
    action_velocity = None
    if action_tokens is not None:
      action_velocity = self.action_expert.decode_actions(action_tokens, action_head_time_emb)

    return video_velocity, action_velocity
