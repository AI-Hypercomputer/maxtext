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

r"""Pi0.5 (PI05) Vision-Language-Action model in pure Flax NNX.

Port of Hugging Face `transformers.PI05ForConditionalGeneration`
(`transformers/models/pi05/modeling_pi05.py`) for flow-matching action
generation. The parameter tree mirrors the HF module hierarchy 1:1 so
`param_mapping.PI05_HF_TO_MAXTEXT` is a clean rename plus Linear/Conv
transposes.

Architecture (2-expert Mixture-of-Transformers):
  1. **VLM Expert (PaliGemma-2B)**:
     - SigLIP vision tower (`PI05SiglipVisionModel`) + `PI05MultiModalProjector`
     - 18-layer Gemma-2B language model (`GemmaModel`) with bidirectional
       attention over the multimodal prefix (image tokens + prompt tokens).
     - Runs once per observation to produce per-layer `(K_prefix, V_prefix)`.
  2. **Action Expert (Gemma-300M with adaRMSNorm)**:
     - Sinusoidal timestep embedding + SiLU MLP + linear action projection
       (`PI05ActionTimeEmbedding`).
     - 18-layer Gemma-300M decoder (`PI05ActionExpertModel`) where every norm is
       a timestep-conditioned `PI05AdaptiveRMSNorm` (scale, shift, residual gate).
     - Each layer attends jointly over `[K_prefix, K_suffix]` /
       `[V_prefix, V_suffix]` with bidirectional attention within the action
       chunk and full attention to valid prefix tokens.
     - Linear `action_out_proj` predicts the flow-matching velocity field,
       integrated from `t = 1` to `t = 0` via Euler steps (`sample_actions`).
"""

import copy
import math
from typing import Any, Optional, Sequence, Tuple

from flax import nnx
import jax
import jax.numpy as jnp

from maxtext.common import common_types
from maxtext.m3.core.sharding import Sharding

Array = common_types.Array

# Default sub-configs matching `lerobot/pi05_base` / `transformers.PI05Config()`.
DEFAULT_VLM_CONFIG: dict[str, Any] = {
    "text_config": {
        "hidden_size": 2048,
        "num_hidden_layers": 18,
        "intermediate_size": 16384,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 257152,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    "vision_config": {
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "patch_size": 14,
        "image_size": 224,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "num_channels": 3,
        "layer_norm_eps": 1e-6,
    },
    "projection_dim": 2048,
    "image_token_id": 257152,
}

DEFAULT_DIT_CONFIG: dict[str, Any] = {
    "hidden_size": 1024,
    "num_hidden_layers": 18,
    "intermediate_size": 4096,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
}


def _merge_config(defaults: dict[str, Any], overrides: Optional[dict[str, Any]]) -> dict[str, Any]:
  """Recursively merges `overrides` into a deep copy of `defaults`."""
  merged = copy.deepcopy(defaults)
  if not overrides:
    return merged
  for k, v in overrides.items():
    if isinstance(v, dict) and isinstance(merged.get(k), dict):
      merged[k] = _merge_config(merged[k], v)
    else:
      merged[k] = v
  return merged


def _extract_rope_theta(cfg: dict[str, Any], default: float = 10000.0) -> float:
  """Reads `rope_theta` from either flat key or HF `rope_parameters` dict."""
  if "rope_parameters" in cfg and isinstance(cfg["rope_parameters"], dict):
    if "rope_theta" in cfg["rope_parameters"]:
      return float(cfg["rope_parameters"]["rope_theta"])
  return float(cfg.get("rope_theta", default))


def _param_metadata(sharding: Optional[Sharding], name: str, axes: Sequence[str]) -> dict[str, Any]:
  """Returns NNX `*_metadata` dict with logical sharding when `sharding` is provided."""
  if sharding is None:
    return {}
  return {"sharding": sharding(name, tuple(axes))}


def _rotate_half(x: Array) -> Array:
  """Rotates half the hidden dims of `x`: `[-x2, x1]`."""
  half = x.shape[-1] // 2
  return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def compute_rope_cos_sin(
    position_ids: Array,
    head_dim: int,
    rope_theta: float,
    dtype: jnp.dtype,
) -> Tuple[Array, Array]:
  """Computes half-split RoPE `(cos, sin)` of shape `[B, L, head_dim]` in `dtype`."""
  inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
  freqs = position_ids[..., None].astype(jnp.float32) * inv_freq[None, None, :]
  emb = jnp.concatenate([freqs, freqs], axis=-1)
  return jnp.cos(emb).astype(dtype), jnp.sin(emb).astype(dtype)


def apply_rotary_pos_emb(q: Array, k: Array, cos: Array, sin: Array) -> Tuple[Array, Array]:
  """Applies half-split RoPE to `[B, L, H, D]` query/key tensors with `[B, L, D]` cos/sin."""
  cos_b = cos[:, :, None, :]
  sin_b = sin[:, :, None, :]
  q_embed = (q * cos_b) + (_rotate_half(q) * sin_b)
  k_embed = (k * cos_b) + (_rotate_half(k) * sin_b)
  return q_embed, k_embed


def _repeat_kv(x: Array, num_kv_groups: int) -> Array:
  """Repeats KV heads `[B, L, H_kv, D]` -> `[B, L, H_kv * num_kv_groups, D]`."""
  if num_kv_groups == 1:
    return x
  b, length, num_kv_heads, head_dim = x.shape
  x = jnp.broadcast_to(x[:, :, :, None, :], (b, length, num_kv_heads, num_kv_groups, head_dim))
  return x.reshape(b, length, num_kv_heads * num_kv_groups, head_dim)


def _attention_sdpa(
    query: Array,
    key: Array,
    value: Array,
    scaling: float,
    attention_mask: Optional[Array] = None,
    precision: Any = None,
) -> Array:
  """Scaled dot-product attention on `[B, L_q, H, D]` / `[B, L_kv, H, D]` with fp32 softmax."""
  attn_weights = jnp.einsum("bqhd,bkhd->bhqk", query, key, precision=precision) * scaling
  if attention_mask is not None:
    attn_weights = attn_weights + attention_mask
  attn_weights = jax.nn.softmax(attn_weights.astype(jnp.float32), axis=-1).astype(query.dtype)
  return jnp.einsum("bhqk,bkhd->bqhd", attn_weights, value, precision=precision)


def _make_additive_mask(valid_kv: Array, dtype: jnp.dtype) -> Array:
  """Converts a `[B, L_kv]` boolean/0-1 mask into an additive `[B, 1, 1, L_kv]` attention bias."""
  min_val = jnp.finfo(dtype).min
  return jnp.where(valid_kv[:, None, None, :].astype(jnp.bool_), jnp.zeros((), dtype=dtype), min_val)


# ==============================================================================
# 1. SigLIP Vision Tower & Multimodal Projector
# ==============================================================================


class PI05SiglipVisionEmbeddings(nnx.Module):
  """Patch Conv2d + learned 1D positional embedding for SigLIP."""

  def __init__(
      self,
      hidden_size: int = 1152,
      image_size: int = 224,
      patch_size: int = 14,
      num_channels: int = 3,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.embed_dim = hidden_size
    self.image_size = image_size
    self.patch_size = patch_size
    self.num_patches = (image_size // patch_size) ** 2
    self.patch_embedding = nnx.Conv(
        in_features=num_channels,
        out_features=hidden_size,
        kernel_size=(patch_size, patch_size),
        strides=(patch_size, patch_size),
        padding="VALID",
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.position_embedding = nnx.Embed(
        num_embeddings=self.num_patches,
        features=hidden_size,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )

  def __call__(self, pixel_values: Array) -> Array:
    """Embeds `[N, C, H, W]` images into `[N, num_patches, hidden_size]` patch tokens."""
    # PyTorch NCHW -> Flax NHWC; row-major flattening matches PyTorch flatten(2).transpose(1, 2).
    x = jnp.transpose(pixel_values, (0, 2, 3, 1))
    patch_embeds = self.patch_embedding(x)
    embeddings = patch_embeds.reshape(patch_embeds.shape[0], -1, self.embed_dim)
    pos_ids = jnp.arange(self.num_patches, dtype=jnp.int32)[None, :]
    return embeddings + self.position_embedding(pos_ids)


class PI05SiglipAttention(nnx.Module):
  """Bidirectional multi-head self-attention for SigLIP."""

  def __init__(
      self,
      hidden_size: int = 1152,
      num_attention_heads: int = 16,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.embed_dim = hidden_size
    self.num_heads = num_attention_heads
    if hidden_size % num_attention_heads != 0:
      raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})")
    self.head_dim = hidden_size // num_attention_heads
    self.scale = self.head_dim**-0.5
    self.precision = precision

    linear_kw = {"use_bias": True, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
    self.q_proj = nnx.Linear(hidden_size, hidden_size, **linear_kw)
    self.k_proj = nnx.Linear(hidden_size, hidden_size, **linear_kw)
    self.v_proj = nnx.Linear(hidden_size, hidden_size, **linear_kw)
    self.out_proj = nnx.Linear(hidden_size, hidden_size, **linear_kw)

  def __call__(self, hidden_states: Array) -> Array:
    b, length, _ = hidden_states.shape
    q = self.q_proj(hidden_states).reshape(b, length, self.num_heads, self.head_dim)
    k = self.k_proj(hidden_states).reshape(b, length, self.num_heads, self.head_dim)
    v = self.v_proj(hidden_states).reshape(b, length, self.num_heads, self.head_dim)
    attn_out = _attention_sdpa(q, k, v, scaling=self.scale, precision=self.precision)
    return self.out_proj(attn_out.reshape(b, length, self.embed_dim))


class PI05SiglipMLP(nnx.Module):
  """Two-layer GELU (tanh-approx) MLP for SigLIP."""

  def __init__(
      self,
      hidden_size: int = 1152,
      intermediate_size: int = 4304,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    linear_kw = {"use_bias": True, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
    self.fc1 = nnx.Linear(hidden_size, intermediate_size, **linear_kw)
    self.fc2 = nnx.Linear(intermediate_size, hidden_size, **linear_kw)

  def __call__(self, hidden_states: Array) -> Array:
    return self.fc2(jax.nn.gelu(self.fc1(hidden_states), approximate=True))


class PI05SiglipEncoderLayer(nnx.Module):
  """Pre-LayerNorm transformer encoder block for SigLIP."""

  def __init__(
      self,
      hidden_size: int = 1152,
      intermediate_size: int = 4304,
      num_attention_heads: int = 16,
      layer_norm_eps: float = 1e-6,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    ln_kw = {"epsilon": layer_norm_eps, "dtype": dtype, "param_dtype": param_dtype, "rngs": rngs}
    self.layer_norm1 = nnx.LayerNorm(hidden_size, **ln_kw)
    self.self_attn = PI05SiglipAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.layer_norm2 = nnx.LayerNorm(hidden_size, **ln_kw)
    self.mlp = PI05SiglipMLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )

  def __call__(self, hidden_states: Array) -> Array:
    residual = hidden_states
    hidden_states = self.self_attn(self.layer_norm1(hidden_states))
    hidden_states = residual + hidden_states

    residual = hidden_states
    hidden_states = self.mlp(self.layer_norm2(hidden_states))
    return residual + hidden_states


class PI05SiglipEncoder(nnx.Module):
  """Stack of SigLIP encoder layers."""

  def __init__(
      self,
      num_hidden_layers: int = 27,
      hidden_size: int = 1152,
      intermediate_size: int = 4304,
      num_attention_heads: int = 16,
      layer_norm_eps: float = 1e-6,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.layers = nnx.List(
        [
            PI05SiglipEncoderLayer(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_attention_heads=num_attention_heads,
                layer_norm_eps=layer_norm_eps,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
            for _ in range(num_hidden_layers)
        ]
    )

  def __call__(self, hidden_states: Array) -> Array:
    for layer in self.layers:
      hidden_states = layer(hidden_states)
    return hidden_states


class PI05SiglipVisionModel(nnx.Module):
  """SigLIP vision tower (`vision_use_head=False`, as used by PaliGemma / Pi0.5)."""

  def __init__(
      self,
      vision_config: dict[str, Any],
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    hidden_size = int(vision_config["hidden_size"])
    layer_norm_eps = float(vision_config.get("layer_norm_eps", 1e-6))
    self.embeddings = PI05SiglipVisionEmbeddings(
        hidden_size=hidden_size,
        image_size=int(vision_config.get("image_size", 224)),
        patch_size=int(vision_config.get("patch_size", 14)),
        num_channels=int(vision_config.get("num_channels", 3)),
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.encoder = PI05SiglipEncoder(
        num_hidden_layers=int(vision_config.get("num_hidden_layers", 27)),
        hidden_size=hidden_size,
        intermediate_size=int(vision_config.get("intermediate_size", 4304)),
        num_attention_heads=int(vision_config.get("num_attention_heads", 16)),
        layer_norm_eps=layer_norm_eps,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.post_layernorm = nnx.LayerNorm(
        hidden_size,
        epsilon=layer_norm_eps,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )

  def __call__(self, pixel_values: Array) -> Array:
    hidden_states = self.embeddings(pixel_values)
    hidden_states = self.encoder(hidden_states)
    return self.post_layernorm(hidden_states)


class PI05MultiModalProjector(nnx.Module):
  """Linear projection from SigLIP vision features to Gemma VLM hidden size."""

  def __init__(
      self,
      vision_hidden_size: int = 1152,
      projection_dim: int = 2048,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.linear = nnx.Linear(
        vision_hidden_size,
        projection_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )

  def __call__(self, image_features: Array) -> Array:
    return self.linear(image_features)


# ==============================================================================
# 2. Shared Gemma Building Blocks & VLM Language Backbone (Gemma-2B)
# ==============================================================================


class GemmaRMSNorm(nnx.Module):
  """Zero-centered RMSNorm: `rsqrt(mean(x^2) + eps) * (1 + weight)` in float32."""

  def __init__(
      self,
      hidden_size: int,
      eps: float = 1e-6,
      param_dtype: jnp.dtype = jnp.float32,
      sharding: Optional[Sharding] = None,
  ):
    self.eps = eps
    self.weight = nnx.Param(
        jnp.zeros((hidden_size,), dtype=param_dtype),
        **_param_metadata(sharding, "norm", ("norm",)),
    )

  def __call__(self, x: Array) -> Array:
    x_f32 = x.astype(jnp.float32)
    normed = x_f32 * jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + self.eps)
    out = normed * (1.0 + self.weight[...].astype(jnp.float32))
    return out.astype(x.dtype)


class GemmaMLP(nnx.Module):
  """Gated GELU (tanh-approx) MLP shared by the VLM and Action experts."""

  def __init__(
      self,
      hidden_size: int,
      intermediate_size: int,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    common = {"use_bias": False, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
    self.gate_proj = nnx.Linear(
        hidden_size,
        intermediate_size,
        kernel_metadata=_param_metadata(sharding, "mlp_in", ("embed", "mlp")),
        **common,
    )
    self.up_proj = nnx.Linear(
        hidden_size,
        intermediate_size,
        kernel_metadata=_param_metadata(sharding, "mlp_in", ("embed", "mlp")),
        **common,
    )
    self.down_proj = nnx.Linear(
        intermediate_size,
        hidden_size,
        kernel_metadata=_param_metadata(sharding, "mlp_out", ("mlp", "embed")),
        **common,
    )

  def __call__(self, x: Array) -> Array:
    return self.down_proj(jax.nn.gelu(self.gate_proj(x), approximate=True) * self.up_proj(x))


class GemmaAttention(nnx.Module):
  """Grouped-query self-attention for the Gemma VLM prefix encoder."""

  def __init__(
      self,
      hidden_size: int,
      num_attention_heads: int,
      num_key_value_heads: int,
      head_dim: int,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.num_heads = num_attention_heads
    self.num_kv_heads = num_key_value_heads
    self.head_dim = head_dim
    self.num_kv_groups = num_attention_heads // num_key_value_heads
    self.scaling = head_dim**-0.5
    self.precision = precision

    common = {"use_bias": False, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
    self.q_proj = nnx.Linear(
        hidden_size,
        num_attention_heads * head_dim,
        kernel_metadata=_param_metadata(sharding, "q_proj", ("embed", "heads")),
        **common,
    )
    self.k_proj = nnx.Linear(
        hidden_size,
        num_key_value_heads * head_dim,
        kernel_metadata=_param_metadata(sharding, "k_proj", ("embed", "kv")),
        **common,
    )
    self.v_proj = nnx.Linear(
        hidden_size,
        num_key_value_heads * head_dim,
        kernel_metadata=_param_metadata(sharding, "v_proj", ("embed", "kv")),
        **common,
    )
    self.o_proj = nnx.Linear(
        num_attention_heads * head_dim,
        hidden_size,
        kernel_metadata=_param_metadata(sharding, "o_proj", ("heads", "embed")),
        **common,
    )

  def __call__(
      self,
      hidden_states: Array,
      position_embeddings: Tuple[Array, Array],
      attention_mask: Optional[Array] = None,
  ) -> Tuple[Array, Tuple[Array, Array]]:
    b, length, _ = hidden_states.shape
    q = self.q_proj(hidden_states).reshape(b, length, self.num_heads, self.head_dim)
    k = self.k_proj(hidden_states).reshape(b, length, self.num_kv_heads, self.head_dim)
    v = self.v_proj(hidden_states).reshape(b, length, self.num_kv_heads, self.head_dim)

    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    kv_cache = (k, v)

    k_rep = _repeat_kv(k, self.num_kv_groups)
    v_rep = _repeat_kv(v, self.num_kv_groups)
    attn_out = _attention_sdpa(
        q, k_rep, v_rep, scaling=self.scaling, attention_mask=attention_mask, precision=self.precision
    )
    attn_out = self.o_proj(attn_out.reshape(b, length, self.num_heads * self.head_dim))
    return attn_out, kv_cache


class GemmaDecoderLayer(nnx.Module):
  """Single Gemma-2B transformer layer for the VLM expert."""

  def __init__(
      self,
      hidden_size: int,
      intermediate_size: int,
      num_attention_heads: int,
      num_key_value_heads: int,
      head_dim: int,
      rms_norm_eps: float = 1e-6,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.self_attn = GemmaAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )
    self.mlp = GemmaMLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )
    self.input_layernorm = GemmaRMSNorm(hidden_size, eps=rms_norm_eps, param_dtype=param_dtype, sharding=sharding)
    self.post_attention_layernorm = GemmaRMSNorm(
        hidden_size, eps=rms_norm_eps, param_dtype=param_dtype, sharding=sharding
    )

  def __call__(
      self,
      hidden_states: Array,
      position_embeddings: Tuple[Array, Array],
      attention_mask: Optional[Array] = None,
  ) -> Tuple[Array, Tuple[Array, Array]]:
    residual = hidden_states
    attn_out, kv_cache = self.self_attn(
        self.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
    )
    hidden_states = residual + attn_out

    residual = hidden_states
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
    return residual + hidden_states, kv_cache


class GemmaModel(nnx.Module):
  """Gemma-2B text backbone of PaliGemma, returning final hidden states and per-layer KV cache."""

  def __init__(
      self,
      text_config: dict[str, Any],
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.hidden_size = int(text_config["hidden_size"])
    self.vocab_size = int(text_config["vocab_size"])
    num_heads = int(text_config["num_attention_heads"])
    num_kv_heads = int(text_config.get("num_key_value_heads", num_heads))
    self.head_dim = int(text_config.get("head_dim", self.hidden_size // num_heads))
    self.rope_theta = _extract_rope_theta(text_config, default=10000.0)
    rms_norm_eps = float(text_config.get("rms_norm_eps", 1e-6))

    self.embed_tokens = nnx.Embed(
        num_embeddings=self.vocab_size,
        features=self.hidden_size,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.layers = nnx.List(
        [
            GemmaDecoderLayer(
                hidden_size=self.hidden_size,
                intermediate_size=int(text_config["intermediate_size"]),
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=self.head_dim,
                rms_norm_eps=rms_norm_eps,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                sharding=sharding,
                rngs=rngs,
            )
            for _ in range(int(text_config["num_hidden_layers"]))
        ]
    )
    self.norm = GemmaRMSNorm(self.hidden_size, eps=rms_norm_eps, param_dtype=param_dtype, sharding=sharding)

  def embed_input_ids(self, input_ids: Array) -> Array:
    """Scaled Gemma word embedding (`embed_tokens(ids) * sqrt(hidden_size)`)."""
    embeds = self.embed_tokens(input_ids)
    scale = jnp.asarray(self.hidden_size**0.5, dtype=self.embed_tokens.embedding.dtype)
    return embeds * scale

  def __call__(
      self,
      inputs_embeds: Array,
      attention_mask: Optional[Array] = None,
      position_ids: Optional[Array] = None,
  ) -> Tuple[Array, Tuple[Tuple[Array, Array], ...]]:
    b, length, _ = inputs_embeds.shape
    if position_ids is None:
      # PaliGemma default positions are 1-indexed when no attention_mask/position_ids are given.
      position_ids = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32)[None, :] + 1, (b, length))

    additive_mask = None
    if attention_mask is not None:
      # Bidirectional within prefix, masking out padded key positions.
      additive_mask = _make_additive_mask(attention_mask, inputs_embeds.dtype)

    position_embeddings = compute_rope_cos_sin(position_ids, self.head_dim, self.rope_theta, inputs_embeds.dtype)

    hidden_states = inputs_embeds
    kv_caches = []
    for layer in self.layers:
      hidden_states, layer_kv = layer(
          hidden_states,
          position_embeddings=position_embeddings,
          attention_mask=additive_mask,
      )
      kv_caches.append(layer_kv)
    hidden_states = self.norm(hidden_states)
    return hidden_states, tuple(kv_caches)


class PI05PaliGemmaModel(nnx.Module):
  """PaliGemma VLM expert: SigLIP vision tower + linear projector + Gemma-2B."""

  def __init__(
      self,
      vlm_config: dict[str, Any],
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    vision_config = vlm_config["vision_config"]
    text_config = vlm_config["text_config"]
    projection_dim = int(vlm_config.get("projection_dim", text_config["hidden_size"]))
    self.image_token_id = int(vlm_config.get("image_token_id", 257152))

    self.vision_tower = PI05SiglipVisionModel(
        vision_config=vision_config,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.multi_modal_projector = PI05MultiModalProjector(
        vision_hidden_size=int(vision_config["hidden_size"]),
        projection_dim=projection_dim,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.language_model = GemmaModel(
        text_config=text_config,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )

  def get_image_features(self, pixel_values: Array) -> Array:
    """Encodes `[N, C, H, W]` images into projected `[N, num_patches, projection_dim]` tokens."""
    return self.multi_modal_projector(self.vision_tower(pixel_values))

  def __call__(
      self,
      inputs_embeds: Array,
      attention_mask: Optional[Array] = None,
      position_ids: Optional[Array] = None,
  ) -> Tuple[Array, Tuple[Tuple[Array, Array], ...]]:
    return self.language_model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )


# ==============================================================================
# 3. Action Expert (Gemma-300M with adaRMSNorm) & Timestep Embedding
# ==============================================================================


class PI05AdaptiveRMSNorm(nnx.Module):
  """RMSNorm whose scale, shift, and residual gate are predicted from `timestep_embeds`."""

  def __init__(
      self,
      hidden_size: int,
      eps: float = 1e-6,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.eps = eps
    self.dense = nnx.Linear(
        hidden_size,
        3 * hidden_size,
        use_bias=True,
        kernel_init=nnx.initializers.zeros_init(),
        bias_init=nnx.initializers.zeros_init(),
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )

  def __call__(self, hidden_states: Array, timestep_embeds: Array) -> Tuple[Array, Array]:
    input_dtype = hidden_states.dtype
    x_f32 = hidden_states.astype(jnp.float32)
    normed = x_f32 * jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + self.eps)
    modulation = self.dense(timestep_embeds)[:, None, :]
    scale, shift, gate = jnp.split(modulation, 3, axis=-1)
    out = normed * (1.0 + scale.astype(jnp.float32)) + shift.astype(jnp.float32)
    return out.astype(input_dtype), gate.astype(input_dtype)


class PI05ActionAttention(nnx.Module):
  """Joint prefix+suffix grouped-query attention for the Pi0.5 Action Expert."""

  def __init__(
      self,
      hidden_size: int,
      num_attention_heads: int,
      num_key_value_heads: int,
      head_dim: int,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.num_heads = num_attention_heads
    self.num_kv_heads = num_key_value_heads
    self.head_dim = head_dim
    self.num_kv_groups = num_attention_heads // num_key_value_heads
    self.scaling = head_dim**-0.5
    self.precision = precision

    common = {"use_bias": False, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
    self.q_proj = nnx.Linear(
        hidden_size,
        num_attention_heads * head_dim,
        kernel_metadata=_param_metadata(sharding, "q_proj", ("embed", "heads")),
        **common,
    )
    self.k_proj = nnx.Linear(
        hidden_size,
        num_key_value_heads * head_dim,
        kernel_metadata=_param_metadata(sharding, "k_proj", ("embed", "kv")),
        **common,
    )
    self.v_proj = nnx.Linear(
        hidden_size,
        num_key_value_heads * head_dim,
        kernel_metadata=_param_metadata(sharding, "v_proj", ("embed", "kv")),
        **common,
    )
    self.o_proj = nnx.Linear(
        num_attention_heads * head_dim,
        hidden_size,
        kernel_metadata=_param_metadata(sharding, "o_proj", ("heads", "embed")),
        **common,
    )

  def __call__(
      self,
      hidden_states: Array,
      position_embeddings: Tuple[Array, Array],
      prefix_kv: Optional[Tuple[Array, Array]] = None,
      attention_mask: Optional[Array] = None,
  ) -> Array:
    b, length, _ = hidden_states.shape
    q = self.q_proj(hidden_states).reshape(b, length, self.num_heads, self.head_dim)
    k = self.k_proj(hidden_states).reshape(b, length, self.num_kv_heads, self.head_dim)
    v = self.v_proj(hidden_states).reshape(b, length, self.num_kv_heads, self.head_dim)

    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    if prefix_kv is not None:
      k_prefix, v_prefix = prefix_kv
      k = jnp.concatenate([k_prefix.astype(k.dtype), k], axis=1)
      v = jnp.concatenate([v_prefix.astype(v.dtype), v], axis=1)

    k_rep = _repeat_kv(k, self.num_kv_groups)
    v_rep = _repeat_kv(v, self.num_kv_groups)
    attn_out = _attention_sdpa(
        q, k_rep, v_rep, scaling=self.scaling, attention_mask=attention_mask, precision=self.precision
    )
    return self.o_proj(attn_out.reshape(b, length, self.num_heads * self.head_dim))


class PI05ActionDecoderLayer(nnx.Module):
  """Single Gemma-300M Action Expert layer with adaRMSNorm modulation."""

  def __init__(
      self,
      hidden_size: int,
      intermediate_size: int,
      num_attention_heads: int,
      num_key_value_heads: int,
      head_dim: int,
      rms_norm_eps: float = 1e-6,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.self_attn = PI05ActionAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )
    self.mlp = GemmaMLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )
    norm_kw = {"eps": rms_norm_eps, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
    self.input_layernorm = PI05AdaptiveRMSNorm(hidden_size, **norm_kw)
    self.post_attention_layernorm = PI05AdaptiveRMSNorm(hidden_size, **norm_kw)

  def __call__(
      self,
      hidden_states: Array,
      timestep_embeds: Array,
      position_embeddings: Tuple[Array, Array],
      prefix_kv: Optional[Tuple[Array, Array]] = None,
      attention_mask: Optional[Array] = None,
  ) -> Array:
    residual = hidden_states
    normed, gate = self.input_layernorm(hidden_states, timestep_embeds)
    attn_out = self.self_attn(
        normed,
        position_embeddings=position_embeddings,
        prefix_kv=prefix_kv,
        attention_mask=attention_mask,
    )
    hidden_states = residual + gate * attn_out

    residual = hidden_states
    normed, gate = self.post_attention_layernorm(hidden_states, timestep_embeds)
    hidden_states = self.mlp(normed)
    return residual + gate * hidden_states


class PI05ActionExpertModel(nnx.Module):
  """18-layer Gemma-300M Action Expert with timestep-conditioned adaRMSNorm."""

  def __init__(
      self,
      dit_config: dict[str, Any],
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    hidden_size = int(dit_config["hidden_size"])
    num_heads = int(dit_config["num_attention_heads"])
    num_kv_heads = int(dit_config.get("num_key_value_heads", num_heads))
    self.head_dim = int(dit_config.get("head_dim", hidden_size // num_heads))
    self.rope_theta = _extract_rope_theta(dit_config, default=10000.0)
    rms_norm_eps = float(dit_config.get("rms_norm_eps", 1e-6))

    self.layers = nnx.List(
        [
            PI05ActionDecoderLayer(
                hidden_size=hidden_size,
                intermediate_size=int(dit_config["intermediate_size"]),
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=self.head_dim,
                rms_norm_eps=rms_norm_eps,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                sharding=sharding,
                rngs=rngs,
            )
            for _ in range(int(dit_config["num_hidden_layers"]))
        ]
    )
    self.norm = PI05AdaptiveRMSNorm(
        hidden_size,
        eps=rms_norm_eps,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )

  def __call__(
      self,
      inputs_embeds: Array,
      timestep_embeds: Array,
      prefix_kv_cache: Optional[Sequence[Tuple[Array, Array]]] = None,
      attention_mask: Optional[Array] = None,
      position_ids: Optional[Array] = None,
  ) -> Array:
    b, length, _ = inputs_embeds.shape
    if position_ids is None:
      past_len = prefix_kv_cache[0][0].shape[1] if prefix_kv_cache else 0
      position_ids = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32)[None, :] + past_len, (b, length))

    position_embeddings = compute_rope_cos_sin(position_ids, self.head_dim, self.rope_theta, inputs_embeds.dtype)
    hidden_states = inputs_embeds
    for idx, layer in enumerate(self.layers):
      prefix_kv = prefix_kv_cache[idx] if prefix_kv_cache is not None else None
      hidden_states = layer(
          hidden_states,
          timestep_embeds=timestep_embeds,
          position_embeddings=position_embeddings,
          prefix_kv=prefix_kv,
          attention_mask=attention_mask,
      )
    hidden_states, _ = self.norm(hidden_states, timestep_embeds)
    return hidden_states


class PI05ActionTimeEmbedding(nnx.Module):
  """Projects noisy actions and sinusoidal diffusion timesteps into the Action Expert space."""

  def __init__(
      self,
      max_action_dim: int = 32,
      dit_hidden_size: int = 1024,
      min_period: float = 4e-3,
      max_period: float = 4.0,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    if dit_hidden_size % 2 != 0:
      raise ValueError(f"dit_hidden_size ({dit_hidden_size}) must be even")
    self.dit_hidden_size = dit_hidden_size
    self.min_period = float(min_period)
    self.max_period = float(max_period)

    linear_kw = {"use_bias": True, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
    self.action_in_proj = nnx.Linear(max_action_dim, dit_hidden_size, **linear_kw)
    self.time_mlp_in = nnx.Linear(dit_hidden_size, dit_hidden_size, **linear_kw)
    self.time_mlp_out = nnx.Linear(dit_hidden_size, dit_hidden_size, **linear_kw)

  def sinusoidal_embedding(self, timestep: Array) -> Array:
    """Computes float32 `[sin, cos]` timestep embeddings matching `PI05TimestepEmbeddings`."""
    fraction = jnp.linspace(0.0, 1.0, self.dit_hidden_size // 2, dtype=jnp.float32)
    period = self.min_period * (self.max_period / self.min_period) ** fraction
    sinusoid_freq = (1.0 / period) * (2.0 * math.pi)
    emb = sinusoid_freq[None, :] * timestep.astype(jnp.float32)[:, None]
    return jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=-1)

  def __call__(self, noise: Array, timestep: Array) -> Tuple[Array, Array]:
    action_embeds = self.action_in_proj(noise)
    time_embeds = self.sinusoidal_embedding(timestep).astype(action_embeds.dtype)
    time_embeds = jax.nn.silu(self.time_mlp_out(jax.nn.silu(self.time_mlp_in(time_embeds))))
    return action_embeds, time_embeds


# ==============================================================================
# 4. Top-Level PI05Model & PI05ForConditionalGeneration
# ==============================================================================


class PI05Model(nnx.Module):
  """Two-expert Pi0.5 backbone pairing PaliGemma VLM (`vlm`) with Gemma-300M DiT (`dit`)."""

  def __init__(
      self,
      vlm_config: dict[str, Any],
      dit_config: dict[str, Any],
      chunk_size: int = 50,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.chunk_size = int(chunk_size)
    self.image_token_id = int(vlm_config.get("image_token_id", 257152))
    self.dit = PI05ActionExpertModel(
        dit_config=dit_config,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )
    self.vlm = PI05PaliGemmaModel(
        vlm_config=vlm_config,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )

  def embed_prefix(
      self,
      input_ids: Array,
      pixel_values: Array,
      pixel_attention_mask: Array,
  ) -> Array:
    """Merges multi-camera SigLIP image features into Gemma text token embeddings."""
    batch_size, max_num_cameras = pixel_attention_mask.shape
    flat_pixels = pixel_values.reshape((-1, *pixel_values.shape[2:]))
    image_features = self.vlm.get_image_features(flat_pixels)
    tokens_per_image, hidden_size = image_features.shape[1], image_features.shape[2]
    image_features = image_features.reshape(batch_size, max_num_cameras * tokens_per_image, hidden_size)

    special_image_mask = input_ids == self.image_token_id
    image_token_rank = jnp.cumsum(special_image_mask.astype(jnp.int32), axis=-1) - 1
    camera_rank = image_token_rank // tokens_per_image
    token_offset = image_token_rank - camera_rank * tokens_per_image
    pixel_mask_bool = pixel_attention_mask.astype(jnp.bool_)
    camera_slot = jnp.cumsum(pixel_mask_bool.astype(jnp.int32), axis=-1) - 1
    camera_match = (camera_slot[:, None, :] == camera_rank[..., None]) & pixel_mask_bool[:, None, :]
    feature_index = jnp.argmax(camera_match.astype(jnp.int32), axis=-1) * tokens_per_image + token_offset
    feature_index = jnp.clip(feature_index, 0, max_num_cameras * tokens_per_image - 1)
    image_embeds = jnp.take_along_axis(image_features, feature_index[..., None], axis=1)

    safe_ids = jnp.where(special_image_mask, jnp.zeros_like(input_ids), input_ids)
    inputs_embeds = self.vlm.language_model.embed_input_ids(safe_ids)
    image_embeds = image_embeds.astype(inputs_embeds.dtype)
    return jnp.where(special_image_mask[..., None], image_embeds, inputs_embeds)

  def encode_prefix(
      self,
      input_ids: Array,
      pixel_values: Array,
      pixel_attention_mask: Array,
      attention_mask: Optional[Array] = None,
      position_ids: Optional[Array] = None,
  ) -> Tuple[Tuple[Array, Array], ...]:
    """Runs the VLM prefix once and returns per-layer `(K_prefix, V_prefix)` tensors."""
    if attention_mask is not None and position_ids is None:
      position_ids = jnp.cumsum(attention_mask.astype(jnp.int32), axis=-1) - 1
    inputs_embeds = self.embed_prefix(input_ids, pixel_values, pixel_attention_mask)
    _, prefix_kv_cache = self.vlm(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    return prefix_kv_cache

  def forward_dit(
      self,
      action_embeds: Array,
      timestep_embeds: Array,
      prefix_kv_cache: Sequence[Tuple[Array, Array]],
      attention_mask: Optional[Array] = None,
  ) -> Array:
    """Runs the Action Expert over `action_embeds` attending to `prefix_kv_cache` + itself."""
    batch_size, action_len, _ = action_embeds.shape
    dit_position_ids = None
    additive_mask = None
    if attention_mask is not None:
      if attention_mask.ndim != 2:
        raise ValueError("Only 2D attention masks are supported.")
      noise_mask = jnp.ones((batch_size, action_len), dtype=attention_mask.dtype)
      dit_attention_mask = jnp.concatenate([attention_mask, noise_mask], axis=1)
      dit_position_ids = (jnp.cumsum(dit_attention_mask.astype(jnp.int32), axis=1) - 1)[:, -action_len:]
      # Suffix tokens attend bidirectionally to all valid prefix tokens and all suffix tokens.
      additive_mask = _make_additive_mask(dit_attention_mask, action_embeds.dtype)

    return self.dit(
        inputs_embeds=action_embeds,
        timestep_embeds=timestep_embeds,
        prefix_kv_cache=prefix_kv_cache,
        attention_mask=additive_mask,
        position_ids=dit_position_ids,
    )


class PI05ForConditionalGeneration(nnx.Module):
  """Pi0.5 VLA model with action projection heads and Euler flow-matching inference."""

  def __init__(
      self,
      vlm_config: Optional[dict[str, Any]] = None,
      dit_config: Optional[dict[str, Any]] = None,
      chunk_size: int = 50,
      max_action_dim: int = 32,
      num_inference_steps: int = 10,
      min_period: float = 4e-3,
      max_period: float = 4.0,
      dtype: jnp.dtype = jnp.float32,
      param_dtype: jnp.dtype = jnp.float32,
      precision: Any = None,
      sharding: Optional[Sharding] = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.vlm_config = _merge_config(DEFAULT_VLM_CONFIG, vlm_config)
    self.dit_config = _merge_config(DEFAULT_DIT_CONFIG, dit_config)
    self.chunk_size = int(chunk_size)
    self.max_action_dim = int(max_action_dim)
    self.num_inference_steps = int(num_inference_steps)
    self.min_period = float(min_period)
    self.max_period = float(max_period)
    self.dtype = jnp.dtype(dtype)
    self.expert_hidden_size = int(self.dit_config["hidden_size"])

    self.model = PI05Model(
        vlm_config=self.vlm_config,
        dit_config=self.dit_config,
        chunk_size=self.chunk_size,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        sharding=sharding,
        rngs=rngs,
    )
    self.embed_action_time = PI05ActionTimeEmbedding(
        max_action_dim=self.max_action_dim,
        dit_hidden_size=self.expert_hidden_size,
        min_period=self.min_period,
        max_period=self.max_period,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )
    self.action_out_proj = nnx.Linear(
        self.expert_hidden_size,
        self.max_action_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        rngs=rngs,
    )

  def encode_prefix(
      self,
      input_ids: Array,
      pixel_values: Array,
      pixel_attention_mask: Array,
      attention_mask: Optional[Array] = None,
      position_ids: Optional[Array] = None,
  ) -> Tuple[Tuple[Array, Array], ...]:
    """Encodes images and text through the VLM expert, returning the prefix KV cache."""
    return self.model.encode_prefix(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_attention_mask=pixel_attention_mask,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )

  def predict_velocity(
      self,
      noise: Array,
      timestep: Array,
      prefix_kv_cache: Sequence[Tuple[Array, Array]],
      attention_mask: Optional[Array] = None,
  ) -> Array:
    """Predicts flow-matching velocity `[B, chunk_size, max_action_dim]` for one step."""
    action_embeds, timestep_embeds = self.embed_action_time(noise, timestep)
    dit_hidden = self.model.forward_dit(
        action_embeds=action_embeds,
        timestep_embeds=timestep_embeds,
        prefix_kv_cache=prefix_kv_cache,
        attention_mask=attention_mask,
    )
    return self.action_out_proj(dit_hidden[:, -self.chunk_size :, :])

  def __call__(
      self,
      input_ids: Optional[Array] = None,
      pixel_values: Optional[Array] = None,
      noise: Optional[Array] = None,
      timestep: Optional[Array] = None,
      pixel_attention_mask: Optional[Array] = None,
      attention_mask: Optional[Array] = None,
      position_ids: Optional[Array] = None,
      prefix_kv_cache: Optional[Sequence[Tuple[Array, Array]]] = None,
  ) -> Tuple[Array, Tuple[Tuple[Array, Array], ...]]:
    """Single forward pass: encodes prefix if needed and predicts action velocity."""
    if prefix_kv_cache is None:
      if input_ids is None or pixel_values is None or pixel_attention_mask is None:
        raise ValueError("Must provide (input_ids, pixel_values, pixel_attention_mask) when prefix_kv_cache is None.")
      prefix_kv_cache = self.encode_prefix(
          input_ids=input_ids,
          pixel_values=pixel_values,
          pixel_attention_mask=pixel_attention_mask,
          attention_mask=attention_mask,
          position_ids=position_ids,
      )
    if noise is None or timestep is None:
      raise ValueError("`noise` and `timestep` must be provided to PI05ForConditionalGeneration.__call__.")
    velocity = self.predict_velocity(
        noise=noise,
        timestep=timestep,
        prefix_kv_cache=prefix_kv_cache,
        attention_mask=attention_mask,
    )
    return velocity, tuple(prefix_kv_cache)

  def sample_actions(
      self,
      input_ids: Array,
      pixel_values: Array,
      noise: Array,
      pixel_attention_mask: Array,
      attention_mask: Optional[Array] = None,
      num_steps: Optional[int] = None,
  ) -> Array:
    """Runs Euler flow-matching denoising from `t = 1.0` to `t = 0.0` to generate actions."""
    steps = int(num_steps or self.num_inference_steps)
    batch_size = input_ids.shape[0]
    prefix_kv_cache = self.encode_prefix(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_attention_mask=pixel_attention_mask,
        attention_mask=attention_mask,
    )
    dt = -1.0 / steps
    x = noise
    for step in range(steps):
      time_val = 1.0 + step * dt
      timestep = jnp.full((batch_size,), time_val, dtype=jnp.float32)
      velocity = self.predict_velocity(
          noise=x,
          timestep=timestep,
          prefix_kv_cache=prefix_kv_cache,
          attention_mask=attention_mask,
      )
      x = x + dt * velocity
    return x
