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

"""Qwen3-VL Multimodal Model Family in m3 format.

Self-contained NNX implementation for multimodal forward passes:
- No imports from maxtext.layers.
- NNX parameters and built-ins preserve existing checkpoint paths.
- Pure RoPE functions: apply_vision_rope (2D) and apply_mrope (3D).
- Qwen3VLDecoder inherits directly from Qwen3Decoder.
- Reuses Qwen3MLP from qwen3.
- Parameter hierarchy matches legacy checkpoints (Qwen3VLVisionEncoder_0, Qwen3VLVisionProjector_0).
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Optional, Sequence, Union, overload
from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

from maxtext.common.common_types import Config, MultimodalInput
from maxtext.m3.core import kernels
from maxtext.m3.core.interfaces import CausalLM, CausalLMOutput
from maxtext.m3.core.sharding import (
    DefaultSharding,
    ServingSharding,
    Sharding,
    check_mesh,
    end_eager_placement,
    enter_mesh_scope,
    is_serving_config,
    param_metadata,
)
from maxtext.m3.models.qwen3.modeling_qwen3 import (
    Qwen3Decoder,
    Qwen3MLP,
    norm_kwargs,
)
from maxtext.m3.models.qwen3_vl.qwen3_vl_config import Qwen3VLConfig

# ---------------------------------------------------------------------------
# Core Pure Linear Layer
# ---------------------------------------------------------------------------


class DenseGeneral(nnx.Module):
  """Self-contained linear layer matching legacy checkpoint kernel/bias structure."""

  def __init__(
      self,
      in_features_shape: Union[int, tuple[int, ...]],
      out_features_shape: Union[int, tuple[int, ...]],
      use_bias: bool = True,
      dtype: Any = jnp.float32,
      weight_dtype: Any = jnp.float32,
      rngs: Optional[nnx.Rngs] = None,
      kernel_metadata: Optional[dict[str, Any]] = None,
  ):
    self.in_features_shape = (in_features_shape,) if isinstance(in_features_shape, int) else tuple(in_features_shape)
    self.out_features_shape = (out_features_shape,) if isinstance(out_features_shape, int) else tuple(out_features_shape)
    self.use_bias = use_bias
    self.dtype = dtype
    self.weight_dtype = weight_dtype

    kernel_shape = self.in_features_shape + self.out_features_shape
    bias_shape = self.out_features_shape
    meta = kernel_metadata or {}

    if rngs is not None:
      fan_in = np.prod(self.in_features_shape)
      init_fn = nnx.initializers.normal(stddev=float(fan_in) ** -0.5)
      self.kernel = nnx.Param(init_fn(rngs.params(), kernel_shape, weight_dtype), **meta)
      if use_bias:
        self.bias = nnx.Param(jnp.zeros(bias_shape, dtype=weight_dtype))
      else:
        self.bias = None
    else:
      self.kernel = nnx.Param(jnp.zeros(kernel_shape, dtype=weight_dtype), **meta)
      if use_bias:
        self.bias = nnx.Param(jnp.zeros(bias_shape, dtype=weight_dtype))
      else:
        self.bias = None

  def __call__(self, x: jax.Array) -> jax.Array:
    num_in_axes = len(self.in_features_shape)
    x_in_axes = tuple(range(x.ndim - num_in_axes, x.ndim))
    kernel_in_axes = tuple(range(num_in_axes))
    out = jnp.tensordot(x.astype(self.dtype), self.kernel[...].astype(self.dtype), axes=(x_in_axes, kernel_in_axes))
    if self.bias is not None:
      out = out + self.bias[...].astype(self.dtype)
    return out.astype(self.dtype)


# ---------------------------------------------------------------------------
# Pure RoPE Mathematics: Vision 2D RoPE & Language 3D M-RoPE
# ---------------------------------------------------------------------------


def generate_block_coords(
    video_grid_thw: jax.Array, max_patches: int, merge_size: int = 2
) -> tuple[jax.Array, jax.Array]:
  """Generate row and col coordinates in block-based order for padded video."""
  V_T = video_grid_thw[:, 0:1]
  V_H = video_grid_thw[:, 1:2]
  V_W = video_grid_thw[:, 2:3]

  merged_w = V_W // merge_size
  V_len = V_T * V_H * V_W

  idx = jnp.arange(max_patches, dtype=jnp.int32)[None, :]
  is_valid = idx < V_len

  stride_lh = V_H * V_W
  safe_stride_lh = jnp.maximum(stride_lh, 1)
  s_idx = idx % safe_stride_lh

  intra_col = s_idx % merge_size
  intra_row = (s_idx // merge_size) % merge_size

  safe_merged_w = jnp.maximum(merged_w, 1)
  block_elements = merge_size * merge_size
  block_col = (s_idx // block_elements) % safe_merged_w
  block_row = s_idx // (safe_merged_w * block_elements)

  row = jnp.where(is_valid, block_row * merge_size + intra_row, 0)
  col = jnp.where(is_valid, block_col * merge_size + intra_col, 0)

  return row, col


def apply_vision_rope(
    inputs: jax.Array,
    num_frames: int,
    height: int,
    width: int,
    spatial_merge_size: int = 2,
    rope_theta: float = 10000.0,
    valid_grid: Optional[tuple[int, int, int] | jax.Array] = None,
    token_mask: Optional[jax.Array] = None,
) -> jax.Array:
  """Applies 2D rotary position embeddings to vision patch tokens."""
  is_3d = inputs.ndim == 3
  if is_3d:
    inputs = inputs[None, :, :, :]

  batch_size = inputs.shape[0]
  head_dim = inputs.shape[-1]
  max_patches = num_frames * height * width

  if valid_grid is not None:
    if isinstance(valid_grid, (tuple, list)):
      valid_grid_arr = jnp.array([valid_grid], dtype=jnp.int32)
    elif valid_grid.ndim == 1:
      valid_grid_arr = valid_grid[None, :]
    else:
      valid_grid_arr = valid_grid
  else:
    valid_grid_arr = jnp.tile(
        jnp.array([[num_frames, height, width]], dtype=jnp.int32),
        (batch_size, 1),
    )

  row, col = generate_block_coords(valid_grid_arr, max_patches, spatial_merge_size)

  max_hw = max(height, width)
  inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, head_dim // 2, 2, dtype=jnp.float32) / (head_dim // 2)))
  positions = jnp.arange(max_hw, dtype=jnp.float32)
  freq_table = jnp.outer(positions, inv_freq)

  row_freqs = freq_table[row]
  col_freqs = freq_table[col]
  embeddings = jnp.concatenate([row_freqs, col_freqs], axis=-1)
  embeddings = jnp.concatenate([embeddings, embeddings], axis=-1)

  cos_emb = jnp.cos(embeddings)
  sin_emb = jnp.sin(embeddings)

  if token_mask is not None:
    is_valid = token_mask[:, :, None]
    cos_emb = jnp.where(is_valid, cos_emb, 1.0)
    sin_emb = jnp.where(is_valid, sin_emb, 0.0)

  cos_emb = cos_emb[:, :, None, :].astype(inputs.dtype)
  sin_emb = sin_emb[:, :, None, :].astype(inputs.dtype)

  x1 = inputs[..., : head_dim // 2]
  x2 = inputs[..., head_dim // 2 :]
  rotated = jnp.concatenate([-x2, x1], axis=-1)

  out = inputs * cos_emb + rotated * sin_emb
  if is_3d:
    out = out[0]
  return out


def _apply_interleaved_mrope(freqs: jax.Array, mrope_section: tuple[int, int, int]) -> jax.Array:
  freqs_t = freqs[..., 0, :]
  for dim_idx, offset in enumerate([1, 2], start=1):
    section_size = mrope_section[dim_idx] * 3
    idx = slice(offset, section_size, 3)
    freqs_t = freqs_t.at[..., idx].set(freqs[..., dim_idx, idx])
  return freqs_t


def apply_mrope(
    x: jax.Array,
    positions: jax.Array,
    mrope_section: tuple[int, int, int] = (24, 20, 20),
    rope_theta: float = 5000000.0,
) -> jax.Array:
  """Applies 3D Multimodal Rotary Position Embeddings (M-RoPE) matching HuggingFace and MaxText."""

  b, _, _, d = x.shape
  half_dim = d // 2

  # The preprocessor supplies (batch, sequence, 3); text-only positions are (batch, sequence).
  if positions.ndim == 3 and positions.shape[-1] == 1:
    positions = jnp.squeeze(positions, axis=-1)
  if positions.ndim == 2:
    positions = jnp.broadcast_to(positions[..., None], positions.shape + (3,))
  if positions.shape != (b, x.shape[1], 3):
    raise ValueError(f"positions must have shape {(b, x.shape[1], 3)}, got {positions.shape}")

  fraction = 2.0 * jnp.arange(0, half_dim, 1, dtype=jnp.float32) / d
  timescale = 1.0 * (rope_theta / 1.0) ** fraction
  inv_freq = 1.0 / timescale

  freqs = positions[..., None] * inv_freq[None, None, None, :]
  freqs = _apply_interleaved_mrope(freqs, mrope_section)

  emb = jnp.concatenate([freqs, freqs], axis=-1)
  cos = jnp.cos(emb)[:, :, None, :].astype(x.dtype)
  sin = jnp.sin(emb)[:, :, None, :].astype(x.dtype)

  x1 = x[..., :half_dim]
  x2 = x[..., half_dim:]
  rotated = jnp.concatenate([-x2, x1], axis=-1)
  return (x * cos) + (rotated * sin)


# ---------------------------------------------------------------------------
# Self-contained Vision Tower Components
# ---------------------------------------------------------------------------


class Qwen3VLVisionPatchEmbed(nnx.Module):
  """3D convolution-based patch embedding for vision inputs."""

  def __init__(
      self,
      config: Config,
      dtype: Any = jnp.float32,
      weight_dtype: Any = jnp.float32,
      rngs: Optional[nnx.Rngs] = None,
  ):
    cfg = Qwen3VLConfig.from_config(config)
    self.config = cfg
    self.patch_size = cfg.vision_patch_size
    self.temporal_patch_size = cfg.vision_temporal_patch_size
    self.in_channels = cfg.vision_in_channels
    self.embed_dim = cfg.vision_hidden_size

    kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)

    self.proj = nnx.Conv(
        in_features=self.in_channels,
        out_features=self.embed_dim,
        kernel_size=kernel_size,
        strides=kernel_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=weight_dtype,
        rngs=rngs,
    )

  def __call__(
      self, hidden_states: jax.Array, video_mask: Optional[jax.Array] = None
  ) -> tuple[jax.Array, Optional[jax.Array]]:
    hidden_states = jnp.transpose(hidden_states, (0, 2, 3, 4, 1))
    hidden_states = self.proj(hidden_states)
    batch_size = hidden_states.shape[0]
    seq_len = hidden_states.shape[1] * hidden_states.shape[2] * hidden_states.shape[3]
    hidden_states = hidden_states.reshape(batch_size, seq_len, self.embed_dim)

    attention_mask = None
    if video_mask is not None:
      mask_patch_elements = self.temporal_patch_size * self.patch_size * self.patch_size
      attention_mask = video_mask.reshape(video_mask.shape[0], -1, mask_patch_elements).max(axis=-1).astype(jnp.int32)

    return hidden_states, attention_mask


class Qwen3VLVisionPosEmbedInterpolate(nnx.Module):
  """Self-contained bilinear interpolation of learned 2D positional embeddings."""

  def __init__(
      self,
      num_position_embeddings: int = 2304,
      hidden_size: int = 1024,
      spatial_merge_size: int = 2,
      dtype: Any = jnp.float32,
      rngs: Optional[nnx.Rngs] = None,
  ):
    self.num_position_embeddings = num_position_embeddings
    self.hidden_size = hidden_size
    self.spatial_merge_size = spatial_merge_size
    self.dtype = dtype
    self.num_grid_per_side = int(num_position_embeddings**0.5)

    if rngs is not None:
      init_fn = nnx.initializers.normal(stddev=self.hidden_size**-0.5)
      self.pos_embed = nnx.Param(init_fn(rngs.params(), (self.num_position_embeddings, self.hidden_size), self.dtype))
    else:
      self.pos_embed = nnx.Param(jnp.zeros((self.num_position_embeddings, self.hidden_size), dtype=self.dtype))

  def __call__(
      self,
      num_frames: int,
      height: int,
      width: int,
      video_grid_thw: Optional[jax.Array] = None,
      attention_mask: Optional[jax.Array] = None,
  ) -> jax.Array:
    if video_grid_thw is not None:
      if isinstance(video_grid_thw, (tuple, list)):
        video_grid_thw = jnp.array([video_grid_thw], dtype=jnp.int32)
      elif video_grid_thw.ndim == 1:
        video_grid_thw = video_grid_thw[None, :]
      batch_size = video_grid_thw.shape[0]
    elif attention_mask is not None:
      batch_size = attention_mask.shape[0]
    else:
      batch_size = 1

    max_patches = num_frames * height * width

    if video_grid_thw is None:
      video_grid_thw = jnp.tile(
          jnp.array([[num_frames, height, width]], dtype=jnp.int32),
          (batch_size, 1),
      )
    if attention_mask is None:
      attention_mask = jnp.ones((batch_size, max_patches), dtype=jnp.int32)

    row, col = generate_block_coords(video_grid_thw, max_patches, self.spatial_merge_size)
    V_H = video_grid_thw[:, 1:2]
    V_W = video_grid_thw[:, 2:3]
    row_norm = row / jnp.maximum(V_H - 1, 1)
    col_norm = col / jnp.maximum(V_W - 1, 1)

    N = self.num_grid_per_side
    table = self.pos_embed[...].reshape(N, N, self.hidden_size)

    y = row_norm * (N - 1)
    x = col_norm * (N - 1)

    y0 = jnp.floor(y).astype(jnp.int32)
    x0 = jnp.floor(x).astype(jnp.int32)
    y1 = jnp.minimum(y0 + 1, N - 1)
    x1 = jnp.minimum(x0 + 1, N - 1)

    dy = (y - y0)[:, :, None]
    dx = (x - x0)[:, :, None]

    embed_00 = table[y0, x0]
    embed_01 = table[y0, x1]
    embed_10 = table[y1, x0]
    embed_11 = table[y1, x1]

    interpolated = (
        (1.0 - dy) * (1.0 - dx) * embed_00 + (1.0 - dy) * dx * embed_01 + dy * (1.0 - dx) * embed_10 + dy * dx * embed_11
    )
    return interpolated * attention_mask[:, :, None]


class Qwen3VLVisionAttn(nnx.Module):
  """Self-contained Q/K/V/Out projection matching legacy checkpoint parameter paths."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: Optional[nnx.Rngs] = None,
  ):
    cfg = Qwen3VLConfig.from_config(config)
    self.config = cfg
    self.num_heads = cfg.vision_num_heads
    self.head_dim = cfg.vision_hidden_size // self.num_heads
    self.hidden_size = cfg.vision_hidden_size
    vision_dtype = jnp.dtype(cfg.vision_dtype.value)
    param_dtype = jnp.dtype(cfg.param_dtype.value)

    self.query = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=(self.num_heads, self.head_dim),
        dtype=vision_dtype,
        weight_dtype=param_dtype,
        rngs=rngs,
    )
    self.key = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=(self.num_heads, self.head_dim),
        dtype=vision_dtype,
        weight_dtype=param_dtype,
        rngs=rngs,
    )
    self.value = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=(self.num_heads, self.head_dim),
        dtype=vision_dtype,
        weight_dtype=param_dtype,
        rngs=rngs,
    )
    self.out = DenseGeneral(
        in_features_shape=(self.num_heads, self.head_dim),
        out_features_shape=self.hidden_size,
        dtype=vision_dtype,
        weight_dtype=param_dtype,
        rngs=rngs,
    )


class Qwen3VLVisionAttention(nnx.Module):
  """Vision attention wrapper matching legacy checkpoint hierarchy."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: Optional[nnx.Rngs] = None,
  ):
    cfg = Qwen3VLConfig.from_config(config)
    self.config = cfg
    self.num_heads = cfg.vision_num_heads
    self.head_dim = cfg.vision_hidden_size // self.num_heads
    self.hidden_size = cfg.vision_hidden_size
    self.attn = Qwen3VLVisionAttn(cfg, rngs=rngs)

  def __call__(
      self,
      hidden_states: jax.Array,
      num_frames: int,
      height: int,
      width: int,
      attention_mask: Optional[jax.Array] = None,
      valid_grid: Optional[tuple[int, int, int]] = None,
  ) -> jax.Array:
    q = self.attn.query(hidden_states)  # (b, s, num_heads, head_dim)
    k = self.attn.key(hidden_states)  # (b, s, num_heads, head_dim)
    v = self.attn.value(hidden_states)  # (b, s, num_heads, head_dim)

    q = apply_vision_rope(
        q,
        num_frames,
        height,
        width,
        self.config.vision_spatial_merge_size,
        self.config.vision_rope_theta,
        valid_grid=valid_grid,
        token_mask=attention_mask,
    )
    k = apply_vision_rope(
        k,
        num_frames,
        height,
        width,
        self.config.vision_spatial_merge_size,
        self.config.vision_rope_theta,
        valid_grid=valid_grid,
        token_mask=attention_mask,
    )

    q = q * (self.head_dim**-0.5)

    score_dtype = jnp.float32 if self.config.float32_logits else q.dtype
    scores = jnp.einsum("bshd,bthd->bhst", q.astype(score_dtype), k.astype(score_dtype))
    if attention_mask is not None:
      mask = attention_mask[:, None, None, :]
      scores = jnp.where(mask, scores, -1e10)

    weights = jax.nn.softmax(scores, axis=-1).astype(v.dtype)
    attn_out = jnp.einsum("bhst,bthd->bshd", weights, v)
    return self.attn.out(attn_out)


class Qwen3VLVisionBlock(nnx.Module):
  """Vision transformer block with LayerNorm, Attention, and GELU MLP."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: Optional[nnx.Rngs] = None,
  ):
    cfg = Qwen3VLConfig.from_config(config)
    self.config = cfg
    hs = cfg.vision_hidden_size
    inter_dim = cfg.vision_intermediate_size
    vision_dtype = jnp.dtype(cfg.vision_dtype.value)
    param_dtype = jnp.dtype(cfg.param_dtype.value)

    self.ln1 = nnx.LayerNorm(num_features=hs, epsilon=cfg.rms_norm_eps, rngs=rngs)
    self.ln2 = nnx.LayerNorm(num_features=hs, epsilon=cfg.rms_norm_eps, rngs=rngs)
    self.attn = Qwen3VLVisionAttention(config=cfg, rngs=rngs)

    self.mlp = DenseGeneral(
        in_features_shape=hs,
        out_features_shape=inter_dim,
        dtype=vision_dtype,
        weight_dtype=param_dtype,
        rngs=rngs,
    )
    self.mlp_out = DenseGeneral(
        in_features_shape=inter_dim,
        out_features_shape=hs,
        dtype=vision_dtype,
        weight_dtype=param_dtype,
        rngs=rngs,
    )

  def __call__(
      self,
      x: jax.Array,
      num_frames: int,
      height: int,
      width: int,
      attention_mask: Optional[jax.Array] = None,
      valid_grid: Optional[tuple[int, int, int]] = None,
  ) -> jax.Array:
    x = x + self.attn(
        self.ln1(x),
        num_frames=num_frames,
        height=height,
        width=width,
        attention_mask=attention_mask,
        valid_grid=valid_grid,
    )
    y = self.ln2(x)
    y = self.mlp(y)
    y = jax.nn.gelu(y)
    y = self.mlp_out(y)
    return x + y


class Qwen3VLVisionPatchMerger(nnx.Module):
  """Vision patch merger that spatially merges patches using an MLP."""

  def __init__(
      self,
      config: Config,
      use_postshuffle_norm: bool = False,
      dtype: Any = jnp.float32,
      weight_dtype: Any = jnp.float32,
      rngs: Optional[nnx.Rngs] = None,
  ):
    cfg = Qwen3VLConfig.from_config(config)
    self.config = cfg
    self.use_postshuffle_norm = use_postshuffle_norm
    self.dtype = dtype
    self.weight_dtype = weight_dtype

    spatial_merge_size = cfg.vision_spatial_merge_size
    base_hidden_size = cfg.vision_hidden_size
    out_hidden_size = cfg.vision_out_hidden_size

    self.hidden_size = base_hidden_size * (spatial_merge_size**2)

    ln_features = self.hidden_size if use_postshuffle_norm else base_hidden_size
    self.ln_q = nnx.LayerNorm(
        num_features=ln_features,
        epsilon=cfg.rms_norm_eps,
        dtype=dtype,
        rngs=rngs,
    )

    self.mlp_0 = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=self.hidden_size,
        dtype=dtype,
        weight_dtype=weight_dtype,
        rngs=rngs,
    )
    self.mlp_2 = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=out_hidden_size,
        dtype=dtype,
        weight_dtype=weight_dtype,
        rngs=rngs,
    )

  def __call__(self, hidden: jax.Array) -> jax.Array:
    spatial_merge_size = self.config.vision_spatial_merge_size
    base_hidden_size = self.config.vision_hidden_size
    tokens_per_block = spatial_merge_size**2

    batch_size = hidden.shape[0]
    seq_len = hidden.shape[1]
    num_blocks = seq_len // tokens_per_block

    hidden = hidden.reshape(batch_size, num_blocks, tokens_per_block * base_hidden_size)

    if self.use_postshuffle_norm:
      hidden = self.ln_q(hidden)
    else:
      hidden_unmerged = hidden.reshape(batch_size, seq_len, base_hidden_size)
      hidden_unmerged = self.ln_q(hidden_unmerged)
      hidden = hidden_unmerged.reshape(batch_size, num_blocks, tokens_per_block * base_hidden_size)

    hidden = self.mlp_0(hidden)
    hidden = jax.nn.gelu(hidden)
    hidden = self.mlp_2(hidden)
    return hidden


class Qwen3VLVisionEncoder(nnx.Module):
  """Vision encoder with patch embedding, positional interpolation, and blocks."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: Optional[nnx.Rngs] = None,
  ):
    cfg = Qwen3VLConfig.from_config(config)
    self.config = cfg
    self.patch_embed = Qwen3VLVisionPatchEmbed(config=cfg, rngs=rngs)

    num_pos = cfg.vision_num_position_embeddings
    hs = cfg.vision_hidden_size
    self.spatial_merge_size = cfg.vision_spatial_merge_size

    self.pos_embed_interpolate = Qwen3VLVisionPosEmbedInterpolate(
        num_position_embeddings=num_pos,
        hidden_size=hs,
        spatial_merge_size=self.spatial_merge_size,
        rngs=rngs,
    )

    self.depth = cfg.vision_depth
    for i in range(self.depth):
      setattr(self, f"blocks_{i}", Qwen3VLVisionBlock(config=cfg, rngs=rngs))

    self.deep_idx = tuple(cfg.deepstack_visual_indexes)
    for i, _ in enumerate(self.deep_idx):
      setattr(self, f"merger_{i}", Qwen3VLVisionPatchMerger(config=cfg, use_postshuffle_norm=True, rngs=rngs))

  def __call__(
      self,
      hidden_states: jax.Array,
      video_mask: Optional[jax.Array] = None,
      video_grid_thw: Optional[Any] = None,
  ):
    batch_size, _, num_frames, height, width = hidden_states.shape
    num_frames = num_frames // self.config.vision_temporal_patch_size
    height = height // self.config.vision_patch_size
    width = width // self.config.vision_patch_size
    attention_mask = None
    if video_mask is not None:
      mask_patch_elements = (
          self.config.vision_temporal_patch_size * self.config.vision_patch_size * self.config.vision_patch_size
      )
      attention_mask = video_mask.reshape(batch_size, -1, mask_patch_elements).max(axis=-1).astype(jnp.int32)
    hidden_states = hidden_states.reshape(
        -1,
        self.config.vision_in_channels,
        self.config.vision_temporal_patch_size,
        self.config.vision_patch_size,
        self.config.vision_patch_size,
    )

    x, _ = self.patch_embed(hidden_states)
    x = x.reshape(batch_size, -1, self.config.vision_hidden_size)
    pos = self.pos_embed_interpolate(
        num_frames,
        height,
        width,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
    )
    x = x + pos
    valid_grid = video_grid_thw

    h_traj = []
    for i in range(self.depth):
      blk = getattr(self, f"blocks_{i}")
      x = blk(
          x,
          num_frames=num_frames,
          height=height,
          width=width,
          attention_mask=attention_mask,
          valid_grid=valid_grid,
      )
      h_traj.append(x)

    deep_feats = []
    for i, idx in enumerate(self.deep_idx):
      merger = getattr(self, f"merger_{i}")
      deep_feats.append(merger(h_traj[idx]))

    return x, deep_feats


class Qwen3VLVisionProjector(nnx.Module):
  """Projection layer converting vision encoder output to model embedding space."""

  def __init__(self, config: Config, *, rngs: Optional[nnx.Rngs] = None):
    cfg = Qwen3VLConfig.from_config(config)
    self.config = cfg
    self.merger = Qwen3VLVisionPatchMerger(config=cfg, use_postshuffle_norm=False, rngs=rngs)

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    return self.merger(hidden_states)


class Qwen3VLVisionTower(nnx.Module):
  """Container module holding Qwen3VLVisionEncoder_0 and Qwen3VLVisionProjector_0 to match checkpoint."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      freeze_vision_encoder_params: bool = True,
      rngs: Optional[nnx.Rngs] = None,
  ):
    cfg = Qwen3VLConfig.from_config(config)
    self.config = cfg
    self.freeze_vision_encoder_params = freeze_vision_encoder_params
    self.Qwen3VLVisionEncoder_0 = Qwen3VLVisionEncoder(config=cfg, rngs=rngs)
    self.Qwen3VLVisionProjector_0 = Qwen3VLVisionProjector(config=cfg, rngs=rngs)

  def __call__(
      self,
      input_images: Optional[jax.Array] = None,
      input_masks: Optional[jax.Array] = None,
      video_grid_thw: Optional[Any] = None,
      deterministic: bool = True,
  ):
    del deterministic
    enc_out, deep_feats = self.Qwen3VLVisionEncoder_0(
        input_images,
        video_mask=input_masks,
        video_grid_thw=video_grid_thw,
    )
    if self.freeze_vision_encoder_params:
      enc_out = jax.lax.stop_gradient(enc_out)
      deep_feats = [jax.lax.stop_gradient(feat) for feat in deep_feats]
    proj_out = self.Qwen3VLVisionProjector_0(enc_out)
    return proj_out, deep_feats


# ---------------------------------------------------------------------------
# Qwen3-VL Text Attention & Decoder
# ---------------------------------------------------------------------------


class Qwen3VLAttention(nnx.Module):
  """Qwen3-VL text attention with multi-axis projections, 3D MRoPE, and optional paged-KV serving."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Optional[Sharding] = None,
  ):
    entered_mesh = mesh is not None and jax.sharding.get_abstract_mesh().empty
    with enter_mesh_scope(mesh):
      cfg = Qwen3VLConfig.from_config(config)
      self.config = cfg
      self.sharding = sharding or _default_sharding(config)
      s = self.sharding
      self.attention_kernel = kernels.attention_from_config(config, s, mesh=mesh) if is_serving_config(config) else None
      self.num_query_heads = cfg.num_attention_heads
      self.num_kv_heads = cfg.num_key_value_heads
      self.head_dim = cfg.head_dim
      dtype = jnp.dtype(cfg.compute_dtype.value)
      self.dtype = dtype
      param_dtype = jnp.dtype(cfg.param_dtype.value)
      is_serving = self.attention_kernel is not None

      def _meta(name: str, axes: tuple[str, ...]) -> Optional[dict[str, Any]]:
        return param_metadata(s, name, axes) if is_serving else None

      self.query = DenseGeneral(
          in_features_shape=cfg.hidden_size,
          out_features_shape=(self.num_query_heads, self.head_dim),
          use_bias=False,
          dtype=dtype,
          weight_dtype=param_dtype,
          rngs=rngs,
          kernel_metadata=_meta("query", ("embed", "heads", "head_dim")),
      )
      self.key = DenseGeneral(
          in_features_shape=cfg.hidden_size,
          out_features_shape=(self.num_kv_heads, self.head_dim),
          use_bias=False,
          dtype=dtype,
          weight_dtype=param_dtype,
          rngs=rngs,
          kernel_metadata=_meta("key", ("embed", "kv_heads", "head_dim")),
      )
      self.value = DenseGeneral(
          in_features_shape=cfg.hidden_size,
          out_features_shape=(self.num_kv_heads, self.head_dim),
          use_bias=False,
          dtype=dtype,
          weight_dtype=param_dtype,
          rngs=rngs,
          kernel_metadata=_meta("value", ("embed", "kv_heads", "head_dim")),
      )
      self.out = DenseGeneral(
          in_features_shape=(self.num_query_heads, self.head_dim),
          out_features_shape=cfg.hidden_size,
          use_bias=False,
          dtype=dtype,
          weight_dtype=param_dtype,
          rngs=rngs,
          kernel_metadata=_meta("out", ("heads", "head_dim", "embed")),
      )

      if is_serving:
        self.query_norm = nnx.RMSNorm(num_features=self.head_dim, **norm_kwargs(cfg, s, "query_norm", rngs))
        self.key_norm = nnx.RMSNorm(num_features=self.head_dim, **norm_kwargs(cfg, s, "key_norm", rngs))
      else:
        norm_kw = {
            "epsilon": cfg.rms_norm_eps,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "rngs": rngs,
        }
        self.query_norm = nnx.RMSNorm(num_features=self.head_dim, **norm_kw)
        self.key_norm = nnx.RMSNorm(num_features=self.head_dim, **norm_kw)
    if entered_mesh:
      end_eager_placement(self)

  def __call__(
      self,
      inputs: jax.Array,
      decoder_positions: Optional[jax.Array] = None,
      decoder_segment_ids: Optional[jax.Array] = None,
      deterministic: bool = False,
      *,
      kv_cache: Optional[jax.Array] = None,
      attention_metadata: Any = None,
  ) -> jax.Array | tuple[jax.Array, jax.Array]:
    del deterministic
    s = inputs.shape[1]
    is_serving = self.attention_kernel is not None
    if is_serving:
      inputs = self.sharding.constrain(inputs, "attn_in", ("batch", "length", "embed"))
    query = checkpoint_name(self.query(inputs), "query_proj")
    key = checkpoint_name(self.key(inputs), "key_proj")
    value = checkpoint_name(self.value(inputs), "value_proj")
    if is_serving:
      query = self.sharding.constrain(query, "query", ("batch", "length", "heads", "head_dim"))
      key = self.sharding.constrain(key, "key", ("batch", "length", "kv_heads", "head_dim"))
      value = self.sharding.constrain(value, "value", ("batch", "length", "kv_heads", "head_dim"))

    query = self.query_norm(query)
    key = self.key_norm(key)

    if decoder_positions is not None:
      query = apply_mrope(
          query, decoder_positions, mrope_section=self.config.mrope_section, rope_theta=self.config.rope_theta
      )
      key = apply_mrope(
          key, decoder_positions, mrope_section=self.config.mrope_section, rope_theta=self.config.rope_theta
      )

    query = query * (self.head_dim**-0.5)

    if kv_cache is not None:
      if self.attention_kernel is None:
        raise ValueError("kv_cache requires a paged-attention serving config (e.g. attention='vllm_rpa').")
      if attention_metadata is None:
        raise ValueError("attention_metadata is required when passing kv_cache.")
      if decoder_segment_ids is not None:
        raise ValueError(
            "decoder_segment_ids is not supported with kv_cache; sequence isolation comes from attention_metadata."
        )
      attn_out, kv_cache = self.attention_kernel(
          query.astype(self.dtype),
          key.astype(self.dtype),
          value.astype(self.dtype),
          kv_cache=kv_cache,
          attention_metadata=attention_metadata,
      )
      attn_out = checkpoint_name(
          self.sharding.constrain(attn_out.astype(self.dtype), "attention_out", ("batch", "length", "heads", "head_dim")),
          "context",
      )
      out = checkpoint_name(self.out(attn_out), "out_proj")
      out = self.sharding.constrain(out, "attn_proj", ("batch", "norm_length", "embed"))
      return out, kv_cache
    if self.attention_kernel is not None:
      raise ValueError("A paged-attention serving config requires kv_cache and attention_metadata.")

    # Group query heads without materializing repeated keys and values.
    groups = self.num_query_heads // self.num_kv_heads
    query = query.reshape(inputs.shape[0], s, self.num_kv_heads, groups, self.head_dim)
    score_dtype = jnp.float32 if self.config.float32_logits else query.dtype
    scores = jnp.einsum("bskgd,btkd->bkgst", query.astype(score_dtype), key.astype(score_dtype))
    causal_mask = jnp.tril(jnp.ones((s, s), dtype=bool))[None, :, :]
    if decoder_segment_ids is not None:
      causal_mask = causal_mask & (decoder_segment_ids[:, :, None] == decoder_segment_ids[:, None, :])
    scores = jnp.where(causal_mask[:, None, None, :, :], scores, -1e10)
    weights = jax.nn.softmax(scores, axis=-1).astype(value.dtype)
    attn_out = jnp.einsum("bkgst,btkd->bskgd", weights, value)
    attn_out = checkpoint_name(
        attn_out.reshape(inputs.shape[0], s, self.num_query_heads, self.head_dim),
        "context",
    )
    return checkpoint_name(self.out(attn_out), "out_proj")


class Qwen3VLDecoderLayer(nnx.Module):
  """Qwen3-VL Decoder Layer with Qwen3VLAttention and Qwen3MLP."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Optional[Sharding] = None,
  ):
    cfg = Qwen3VLConfig.from_config(config)
    self.config = cfg
    self.dtype = jnp.dtype(cfg.compute_dtype.value)
    s = sharding or _default_sharding(config)
    self.sharding = s
    self.pre_self_attention_layer_norm = nnx.RMSNorm(
        num_features=cfg.hidden_size, **norm_kwargs(cfg, s, "pre_self_attention_layer_norm", rngs)
    )
    self.post_self_attention_layer_norm = nnx.RMSNorm(
        num_features=cfg.hidden_size, **norm_kwargs(cfg, s, "post_self_attention_layer_norm", rngs)
    )
    # The attention uses `DenseGeneral` and applies `param_metadata` only under `ServingSharding`; training stays as-is.
    self.self_attention = Qwen3VLAttention(config, mesh=mesh, rngs=rngs, sharding=s)
    self.mlp = Qwen3MLP(cfg, rngs=rngs, sharding=s)

  def __call__(
      self,
      inputs: jax.Array,
      decoder_segment_ids: Optional[jax.Array] = None,
      decoder_positions: Optional[jax.Array] = None,
      deterministic: bool = False,
      *,
      kv_cache: Optional[jax.Array] = None,
      attention_metadata: Any = None,
      **kwargs,
  ) -> jax.Array | tuple[jax.Array, jax.Array]:
    if self.self_attention.attention_kernel is not None:
      inputs = self.sharding.constrain(inputs, "decoder_layer_input", ("batch", "norm_length", "embed"))
    inputs = checkpoint_name(inputs, "decoder_layer_input")
    normed_attn_in = self.pre_self_attention_layer_norm(inputs)
    attn_res = self.self_attention(
        normed_attn_in,
        decoder_positions=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        deterministic=deterministic,
        kv_cache=kv_cache,
        attention_metadata=attention_metadata,
    )
    if kv_cache is not None:
      attn_out, kv_cache = attn_res
    else:
      attn_out = attn_res
    x = (inputs + attn_out).astype(self.dtype)

    normed_mlp_in = self.post_self_attention_layer_norm(x)
    mlp_out = self.mlp(normed_mlp_in)
    output = (x + mlp_out).astype(self.dtype)
    return (output, kv_cache) if kv_cache is not None else output


def deepstack_process(hidden_states: jax.Array, mask: jax.Array, visual_embeds: jax.Array) -> jax.Array:
  """Adds deepstack visual features to hidden states at visual token positions."""
  if hidden_states.ndim != 3 or visual_embeds.ndim != 3:
    raise ValueError(f"hidden_states and visual_embeds must be 3D, got {hidden_states.shape} and {visual_embeds.shape}.")
  if mask.shape != hidden_states.shape[:2]:
    raise ValueError(f"mask shape {mask.shape} must match hidden_states[:2] {hidden_states.shape[:2]}.")
  if visual_embeds.shape[0] != hidden_states.shape[0] or visual_embeds.shape[2] != hidden_states.shape[2]:
    raise ValueError(
        f"visual_embeds batch/embed dims {visual_embeds.shape} must match hidden_states {hidden_states.shape}."
    )
  if visual_embeds.shape[1] == 0:
    return hidden_states
  mask_bool = mask != 0
  cumsum = jnp.cumsum(mask_bool, axis=1)
  in_bounds = mask_bool & (cumsum <= visual_embeds.shape[1])
  visual_token_idx = jnp.clip(cumsum - 1, 0, visual_embeds.shape[1] - 1)
  batch_idx = jnp.arange(hidden_states.shape[0])[:, jnp.newaxis]
  visual_embeds_scattered = visual_embeds[batch_idx, visual_token_idx, :].astype(hidden_states.dtype)
  zero = jnp.asarray(0, dtype=hidden_states.dtype)
  return hidden_states + jnp.where(in_bounds[:, :, jnp.newaxis], visual_embeds_scattered, zero)


def _apply_deepstack(
    hidden_states: jax.Array,
    layer_idx: int,
    deepstack_embeds: Optional[Sequence[jax.Array]],
    mask: Optional[jax.Array],
    feature_mask: Optional[jax.Array],
) -> jax.Array:
  """Adds the DeepStack visual feature for `layer_idx` when both feature and mask are present."""
  if deepstack_embeds is None or layer_idx >= len(deepstack_embeds):
    return hidden_states
  feat = deepstack_embeds[layer_idx]
  if feat is None or mask is None:
    return hidden_states
  if feature_mask is not None:
    feat = _compact_visual_features(feat, feature_mask)
    valid_count = feature_mask.astype(jnp.bool_).sum(axis=1, keepdims=True)
    mask_bool = mask != 0
    mask = mask_bool & (jnp.cumsum(mask_bool, axis=1) <= valid_count)
  return deepstack_process(hidden_states, mask, feat)


class Qwen3VLDecoder(Qwen3Decoder):
  """Qwen3-VL decoder stack specializing the dense Qwen3 layers."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Optional[Sharding] = None,
  ):
    cfg = Qwen3VLConfig.from_config(config)
    self.vl_config = cfg
    super().__init__(
        config, mesh, rngs=rngs, layer_cls=Qwen3VLDecoderLayer, sharding=sharding or _default_sharding(config)
    )
    self.config = cfg

  def __call__(
      self,
      shared_embedding: Any,
      decoder_input_tokens: jax.Array,
      decoder_positions: Optional[jax.Array] = None,
      decoder_segment_ids: Optional[jax.Array] = None,
      deepstack_visual_embeds: Optional[Sequence[jax.Array]] = None,
      multimodal_input: Optional[MultimodalInput] = None,
      deterministic: bool = False,
      deepstack_video_embeds: Optional[Sequence[jax.Array]] = None,
      return_logits: bool = True,
      *,
      decoder_input_embeddings: Optional[jax.Array] = None,
      deepstack_visual_mask: Optional[jax.Array] = None,
      kv_caches: Optional[Sequence[jax.Array]] = None,
      attention_metadata: Any = None,
  ) -> tuple[jax.Array | None, Any]:
    if decoder_input_embeddings is None:
      y = shared_embedding(decoder_input_tokens)
    else:
      y = self.sharding.constrain(
          decoder_input_embeddings.astype(self.dtype), "embedded_inputs", ("batch", "norm_length", "embed")
      )
    image_mask = deepstack_visual_mask
    video_mask = None
    use_mm = decoder_input_embeddings is None and multimodal_input is not None
    if use_mm:
      if multimodal_input.image_embeddings is not None:
        if multimodal_input.video_embeddings is None:
          image_mask = (decoder_input_tokens == self.vl_config.image_token_id) | (
              decoder_input_tokens == self.vl_config.video_token_id
          )
        else:
          image_mask = decoder_input_tokens == self.vl_config.image_token_id
        if multimodal_input.image_masks is not None:
          valid_count = multimodal_input.image_masks.sum(axis=1, keepdims=True)
          image_mask = image_mask & (jnp.cumsum(image_mask, axis=1) <= valid_count)
        y = merge_multimodal_embeddings(
            text_embeddings=y,
            multimodal_embeddings=multimodal_input.image_embeddings,
            mask=image_mask,
            feature_mask=multimodal_input.image_masks,
        )
      if multimodal_input.video_embeddings is not None:
        video_mask = decoder_input_tokens == self.vl_config.video_token_id
        if multimodal_input.video_masks is not None:
          valid_count = multimodal_input.video_masks.sum(axis=1, keepdims=True)
          video_mask = video_mask & (jnp.cumsum(video_mask, axis=1) <= valid_count)
        y = merge_multimodal_embeddings(
            text_embeddings=y,
            multimodal_embeddings=multimodal_input.video_embeddings,
            mask=video_mask,
            feature_mask=multimodal_input.video_masks,
        )

    image_deepstack = deepstack_visual_embeds if image_mask is not None else None
    video_deepstack = deepstack_video_embeds
    if video_deepstack is None and image_mask is None and video_mask is not None:
      video_deepstack = deepstack_visual_embeds
    image_feature_mask = multimodal_input.image_masks if use_mm else None
    video_feature_mask = multimodal_input.video_masks if use_mm else None

    if kv_caches is not None:
      if not isinstance(self.layers, nnx.Sequential):
        raise ValueError(
            f"Paged KV-cache serving runs decoder layers one by one and requires an `nnx.Sequential`; "
            f"got {type(self.layers).__name__}. Pass `scan_layers=false` or unscan the model after loading "
            f"(`m3.infra.scan.unscan`)."
        )
      layers = list(self.layers.layers)
      if len(kv_caches) != len(layers):
        raise ValueError(f"Got {len(kv_caches)} KV caches for {len(layers)} decoder layers.")
      updated_caches = list(kv_caches)
      for lyr, layer in enumerate(layers):
        y, updated_caches[lyr] = layer(
            y,
            decoder_segment_ids=decoder_segment_ids,
            decoder_positions=decoder_positions,
            deterministic=deterministic,
            kv_cache=updated_caches[lyr],
            attention_metadata=kernels.layer_attention_metadata(attention_metadata, lyr),
        )
        y = _apply_deepstack(y, lyr, image_deepstack, image_mask, image_feature_mask)
        y = _apply_deepstack(y, lyr, video_deepstack, video_mask, video_feature_mask)
      return y, updated_caches

    call_layer = getattr(self.layers, "call_layer", None)
    layers_iter = self.layers if hasattr(self.layers, "__iter__") else self.layers.layers
    for lyr, layer in enumerate(layers_iter):
      if call_layer is not None:
        y = call_layer(
            lyr,
            y,
            decoder_segment_ids=decoder_segment_ids,
            decoder_positions=decoder_positions,
            deterministic=deterministic,
        )
      else:
        y = layer(
            y,
            decoder_segment_ids=decoder_segment_ids,
            decoder_positions=decoder_positions,
            deterministic=deterministic,
        )
      y = _apply_deepstack(y, lyr, image_deepstack, image_mask, image_feature_mask)
      y = _apply_deepstack(y, lyr, video_deepstack, video_mask, video_feature_mask)

    logits = self.apply_output_head(shared_embedding, y, deterministic=deterministic) if return_logits else None
    return logits, y


def _compact_visual_features(features: jax.Array, feature_mask: jax.Array) -> jax.Array:
  """Move valid features to the front, preserving their preprocessor order."""
  indices = jnp.argsort(~feature_mask.astype(jnp.bool_), axis=1, stable=True)
  return jnp.take_along_axis(features, indices[..., None], axis=1)


def merge_multimodal_embeddings(
    text_embeddings: jax.Array,
    multimodal_embeddings: jax.Array,
    mask: jax.Array,
    feature_mask: Optional[jax.Array] = None,
) -> jax.Array:
  """Merges visual tokens into text embeddings at mask positions."""
  batch_size, _, d_model = text_embeddings.shape
  flat_mm = multimodal_embeddings.reshape(batch_size, -1, d_model).astype(text_embeddings.dtype)
  if feature_mask is not None:
    flat_mm = _compact_visual_features(flat_mm, feature_mask)
    mask = mask & (jnp.cumsum(mask, axis=1) <= feature_mask.sum(axis=1, keepdims=True))

  def _merge_single(t_emb, m_emb, m_mask):
    cumsum_mask = jnp.cumsum(m_mask != 0)
    mask_bool = (m_mask != 0) & (cumsum_mask <= m_emb.shape[0])
    mask_expanded = mask_bool[:, jnp.newaxis]
    mm_idx = jnp.clip(cumsum_mask - 1, 0, m_emb.shape[0] - 1)
    mm_aligned = m_emb[mm_idx, :]
    return jnp.where(mask_expanded, mm_aligned, t_emb)

  return jax.vmap(_merge_single, in_axes=(0, 0, 0))(text_embeddings, flat_mm, mask)


def _default_sharding(config: Any) -> Sharding:
  """Selects `ServingSharding` for vLLM serving and `DefaultSharding` otherwise (presets unsupported)."""
  return ServingSharding() if is_serving_config(config) else DefaultSharding()


def check_construction_mesh(sharding: Optional[Sharding] = None) -> None:
  """Refuses a mesh in scope that `Qwen3VLModel` cannot use (`core.sharding.check_mesh`)."""
  mesh = jax.sharding.get_abstract_mesh()
  if not mesh.empty:
    if sharding is None or isinstance(sharding, DefaultSharding):
      check_mesh(mesh, ("data", "fsdp", "tensor", "expert"))
    else:
      check_mesh(mesh, sharding.mesh_axis_names, required=sharding.required_mesh_axes)
    if any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
      raise ValueError("m3 Qwen3-VL does not implement shard_mode='explicit' yet. Use shard_mode='auto'.")


class Qwen3VLModel(CausalLM):
  """Top-level self-contained Qwen3-VL multimodal model in m3 format."""

  # DeepStack injects visual features between individual decoder layers, so `infra.scan` must not stack them.
  supports_scan: ClassVar[bool] = False

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Optional[Sharding] = None,
      freeze_vision_encoder_params: bool | None = None,
      **kwargs,
  ):
    """`freeze_vision_encoder_params` stops gradients at the vision encoder output. It is a training setting, not
    part of `Qwen3VLConfig`: when not given, it is `config.freeze_vision_encoder_params` for a `pyconfig` config and
    True (the `TrainingConfig.optimizer` default) for a `Qwen3VLConfig`."""
    self.sharding = sharding or _default_sharding(config)
    check_construction_mesh(self.sharding)
    if freeze_vision_encoder_params is None:
      freeze_vision_encoder_params = True if isinstance(config, Qwen3VLConfig) else config.freeze_vision_encoder_params
    cfg = Qwen3VLConfig.from_config(config)
    # The caller's config (a `pyconfig` or a `Qwen3VLConfig`), as in `Qwen3Model`; `vl_config` is the typed view.
    self.config = config
    self.vl_config = cfg
    self.mesh = mesh
    self.freeze_vision_encoder_params = bool(freeze_vision_encoder_params)

    # 1. Vision Tower matching checkpoint parameter hierarchy.
    self.vision_encoder = (
        Qwen3VLVisionTower(config=cfg, freeze_vision_encoder_params=freeze_vision_encoder_params, rngs=rngs)
        if cfg.use_multimodal
        else None
    )

    # 2. Text LLM Token Embedder & Decoder
    self.token_embedder = nnx.Embed(
        num_embeddings=cfg.vocab_size,
        features=cfg.hidden_size,
        dtype=jnp.dtype(cfg.compute_dtype.value),
        param_dtype=jnp.dtype(cfg.param_dtype.value),
        embedding_metadata=param_metadata(self.sharding, "token_embedder", ("vocab", "embed")),
        rngs=rngs,
    )
    self.decoder = Qwen3VLDecoder(
        config=config,
        mesh=mesh,
        rngs=rngs,
        sharding=self.sharding,
    )

  def apply_output_head(self, hidden_states: jax.Array) -> jax.Array:
    """Projects pre-head hidden states to vocabulary logits."""
    return self.decoder.apply_output_head(
        shared_embedding=self.token_embedder,
        y=hidden_states,
        deterministic=True,
    )

  def _downsample_visual_mask(self, mask: Optional[jax.Array], batch_size: int) -> Optional[jax.Array]:
    if mask is None:
      return None
    patch_elements = self.vl_config.vision_temporal_patch_size * self.vl_config.vision_patch_size**2
    patch_mask = mask.reshape(batch_size, -1, patch_elements).any(axis=-1)
    return patch_mask.reshape(batch_size, -1, self.vl_config.vision_spatial_merge_size**2).any(axis=-1)

  def trainable_mask(self, params: Any) -> Any:
    """Marks `vision_encoder.Qwen3VLVisionEncoder_0` leaves as frozen when `freeze_vision_encoder_params` is set."""
    if not self.freeze_vision_encoder_params:
      return super().trainable_mask(params)

    def _is_trainable(path: tuple[Any, ...], _: Any) -> bool:
      path_str = jax.tree_util.keystr(path, simple=True, separator=".")
      return not path_str.startswith("vision_encoder.Qwen3VLVisionEncoder_0.")

    return jax.tree_util.tree_map_with_path(_is_trainable, params)

  @overload
  def __call__(
      self,
      inputs: jax.Array,
      positions: Optional[jax.Array] = None,
      segment_ids: Optional[jax.Array] = None,
      *,
      targets: Optional[jax.Array] = None,
      weights: Optional[jax.Array] = None,
      extras: Optional[Mapping[str, jax.Array]] = None,
      return_logits: bool = True,
      deterministic: bool = True,
      decoder_input_embeddings: Optional[jax.Array] = None,
      kv_caches: None = None,
      attention_metadata: Any = None,
      deepstack_visual_embeds: Optional[Sequence[jax.Array]] = None,
      deepstack_visual_mask: Optional[jax.Array] = None,
  ) -> CausalLMOutput:
    ...

  @overload
  def __call__(
      self,
      inputs: jax.Array,
      positions: Optional[jax.Array] = None,
      segment_ids: Optional[jax.Array] = None,
      *,
      targets: Optional[jax.Array] = None,
      weights: Optional[jax.Array] = None,
      extras: Optional[Mapping[str, jax.Array]] = None,
      return_logits: bool = True,
      deterministic: bool = True,
      decoder_input_embeddings: Optional[jax.Array] = None,
      kv_caches: Sequence[jax.Array],
      attention_metadata: Any = None,
      deepstack_visual_embeds: Optional[Sequence[jax.Array]] = None,
      deepstack_visual_mask: Optional[jax.Array] = None,
  ) -> tuple[jax.Array, list[jax.Array]]:
    ...

  def __call__(
      self,
      inputs: jax.Array,
      positions: Optional[jax.Array] = None,
      segment_ids: Optional[jax.Array] = None,
      *,
      targets: Optional[jax.Array] = None,
      weights: Optional[jax.Array] = None,
      extras: Optional[Mapping[str, jax.Array]] = None,
      return_logits: bool = True,
      deterministic: bool = True,
      decoder_input_embeddings: Optional[jax.Array] = None,
      kv_caches: Optional[Sequence[jax.Array]] = None,
      attention_metadata: Any = None,
      deepstack_visual_embeds: Optional[Sequence[jax.Array]] = None,
      deepstack_visual_mask: Optional[jax.Array] = None,
  ) -> CausalLMOutput | tuple[jax.Array, list[jax.Array]]:
    """Executes Qwen3-VL forward pass; returns `(hidden_states, kv_caches)` when serving, else `CausalLMOutput`."""
    del targets, weights
    encoder_images = extras.get("images") if extras is not None else None
    encoder_image_masks = extras.get("image_masks") if extras is not None else None
    encoder_videos = extras.get("videos") if extras is not None else None
    encoder_video_masks = extras.get("video_masks") if extras is not None else None
    encoder_video_grid_thw = extras.get("video_grid_thw") if extras is not None else None
    if decoder_input_embeddings is not None and (encoder_images is not None or encoder_videos is not None):
      raise ValueError("Cannot pass both precomputed decoder_input_embeddings and raw images or videos in extras.")
    if deepstack_visual_embeds is not None:
      if encoder_images is not None or encoder_videos is not None:
        raise ValueError("Cannot pass both precomputed deepstack_visual_embeds and raw images or videos in extras.")
      if deepstack_visual_mask is None:
        raise ValueError("deepstack_visual_mask is required when passing precomputed deepstack_visual_embeds.")

    # Process vision inputs if provided
    image_embeddings = None
    image_deepstack = deepstack_visual_embeds
    video_embeddings = None
    video_deepstack = None

    if self.vl_config.use_multimodal and self.vision_encoder is not None:
      if encoder_images is not None:
        image_embeddings, image_deepstack = self.vision_encoder(
            input_images=encoder_images,
            input_masks=encoder_image_masks,
            video_grid_thw=encoder_video_grid_thw if encoder_videos is None else None,
        )
      if encoder_videos is not None:
        video_embeddings, video_deepstack = self.vision_encoder(
            input_images=encoder_videos,
            input_masks=encoder_video_masks,
            video_grid_thw=encoder_video_grid_thw,
        )

    if positions is None:
      positions = jnp.broadcast_to(
          jnp.arange(inputs.shape[1], dtype=jnp.int32)[None, :],
          inputs.shape,
      )

    # Keep encoded modality features together at the decoder fusion boundary.
    multimodal_input = None
    if image_embeddings is not None or video_embeddings is not None:
      image_feature_mask = (
          self._downsample_visual_mask(encoder_image_masks, image_embeddings.shape[0])
          if image_embeddings is not None
          else None
      )
      video_feature_mask = (
          self._downsample_visual_mask(encoder_video_masks, video_embeddings.shape[0])
          if video_embeddings is not None
          else None
      )
      multimodal_input = MultimodalInput(
          image_embeddings=image_embeddings,
          image_masks=image_feature_mask,
          video_embeddings=video_embeddings,
          video_masks=video_feature_mask,
      )

    # Decoder forward pass
    out = self.decoder(
        shared_embedding=self.token_embedder,
        decoder_input_tokens=inputs,
        decoder_positions=positions,
        decoder_segment_ids=segment_ids,
        deterministic=deterministic,
        deepstack_visual_embeds=image_deepstack,
        deepstack_video_embeds=video_deepstack,
        multimodal_input=multimodal_input,
        return_logits=return_logits,
        decoder_input_embeddings=decoder_input_embeddings,
        deepstack_visual_mask=deepstack_visual_mask,
        kv_caches=kv_caches,
        attention_metadata=attention_metadata,
    )
    if kv_caches is not None:
      return out
    logits, hidden_states = out
    return CausalLMOutput(logits=logits, hidden_states=hidden_states)


def create_qwen3_vl_model(
    config: Config,
    mesh: Optional[Mesh] = None,
    *,
    rngs: Optional[nnx.Rngs] = None,
    **kwargs,
) -> Qwen3VLModel:
  """Factory function creating a Qwen3VLModel instance."""
  if rngs is None:
    rngs = nnx.Rngs(0)
  return Qwen3VLModel(config, mesh, rngs=rngs, **kwargs)
