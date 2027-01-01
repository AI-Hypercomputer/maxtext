# Copyright 2023–2027 Google LLC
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

"""Pure Flax NNX LingBot-World causal DiT (`WanModelFast`) with 3D RoPE, camera FiLM, and rolling sink KV cache.

LingBot-World shares the Wan 2.1 I2V backbone, so the pieces whose math is identical come from
`wan/transformer_wan.py`: the timestep / text embedders (`WanTimeTextImageEmbedding`), the 3D RoPE tables
(`WanRotaryPosEmbed`), the tanh-GELU FFN (`WanFeedForward`) and the float32 LayerNorms (`FP32LayerNorm`). This file
keeps only what LingBot adds or computes differently: causal
self-attention with the rolling-sink KV cache, cached text cross-attention (torch `WanRMSNorm` QK norm and
float32-softmax attention), the Plucker camera stem and per-block camera FiLM, the float32 residual stream, the
float32 / `Precision.HIGHEST` modulated head and the float64-accurate sinusoidal timestep embedding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import functools
import math
from typing import Any

import flax.struct
from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.m3.core.sharding import enter_mesh_scope
from maxtext.m3.core.sharding import Sharding
from maxtext.m3.core.sharding import TensorType
from maxtext.m3.models.wan.transformer_wan import FP32LayerNorm
from maxtext.m3.models.wan.transformer_wan import WanFeedForward
from maxtext.m3.models.wan.transformer_wan import WanRotaryPosEmbed
from maxtext.m3.models.wan.transformer_wan import WanTimeTextImageEmbedding
from maxtext.m3.models.wan.utils_wan import param_metadata as _param_meta


def _constrain_activation(
    sharding: Sharding | None,
    x: jax.Array,
    name: str,
    wan_axes: Sequence[str | None],
    default_axes: Sequence[str | None],
) -> jax.Array:
  """Applies `sharding.constrain` using Wan activation rules when defined, else standard M3 logical axes."""
  if sharding is None:
    return x
  rule_names = {k for k, _ in getattr(sharding, "rules", ())}
  axes = wan_axes if rule_names and all(ax is None or ax in rule_names for ax in wan_axes) else default_axes
  return sharding.constrain(x, name, axes)


def _resolve_active_mesh(mesh: jax.sharding.Mesh | None) -> jax.sharding.Mesh | None:
  """Resolves explicit `mesh` or ambient `jax.set_mesh` physical mesh when non-empty."""
  if mesh is not None and not mesh.empty:
    return mesh
  abstract_mesh = jax.sharding.get_abstract_mesh()
  if abstract_mesh.empty:
    return None
  get_concrete = getattr(jax.sharding, "get_mesh", None)
  if callable(get_concrete):
    try:
      env_mesh = get_concrete()
    except ValueError:
      return None
    if isinstance(env_mesh, jax.sharding.Mesh) and not env_mesh.empty:
      return env_mesh
  return None


def _validate_local_attn_and_sink(local_attn_size: int, sink_size: int) -> None:
  """Validates `local_attn_size` (`-1` or `> 0`) and `sink_size` (`0 <= sink_size < local_attn_size`)."""
  if local_attn_size == -1:
    if sink_size < 0:
      raise ValueError(f"Expected sink_size >= 0 when local_attn_size == -1, got sink_size={sink_size}.")
    return
  if local_attn_size <= 0:
    raise ValueError(f"Expected local_attn_size == -1 or > 0, got local_attn_size={local_attn_size}.")
  if not 0 <= sink_size < local_attn_size:
    raise ValueError(
        "Expected 0 <= sink_size < local_attn_size when local_attn_size != -1, "
        f"got sink_size={sink_size}, local_attn_size={local_attn_size}."
    )


def _filter_divisible_mesh_axes(entry: Any, dim_size: int, mesh_shape: Mapping[str, int]) -> Any:
  """Keeps mesh axis/axes in `entry` whose product divides `dim_size` (falling back to `None` when indivisible)."""
  if entry is None:
    return None
  axes = (entry,) if isinstance(entry, str) else tuple(entry)
  full_prod = math.prod(int(mesh_shape.get(ax, 1)) for ax in axes)
  if dim_size % full_prod == 0:
    return entry
  kept: list[str] = []
  rem = int(dim_size)
  for ax in axes:
    ax_sz = int(mesh_shape.get(ax, 1))
    if rem % ax_sz == 0 and ax_sz > 1:
      kept.append(ax)
      rem //= ax_sz
  if not kept:
    return None
  return kept[0] if len(kept) == 1 else tuple(kept)


def _resolve_cache_spec_and_axes(
    sharding: Sharding,
    name: str,
    batch_size: int,
    num_heads: int,
    active_mesh: jax.sharding.Mesh | None,
) -> tuple[P, tuple[str | None, ...]]:
  """Resolves 5D `(layers, batch, seq, heads, head_dim)` cache `PartitionSpec` using `activation_heads`."""
  rule_names = {k for k, _ in getattr(sharding, "rules", ())}
  batch_axis = "activation_batch" if "activation_batch" in rule_names else "batch"
  heads_axis = "activation_heads" if "activation_heads" in rule_names else "heads"
  logical_axes: tuple[str | None, ...] = (None, batch_axis, None, heads_axis, None)
  raw_spec = sharding(name, logical_axes, TensorType.ACTIVATION)
  mesh_shape: Mapping[str, int] | None = None
  if active_mesh is not None:
    mesh_shape = active_mesh.shape
  else:
    abs_mesh = jax.sharding.get_abstract_mesh()
    if not abs_mesh.empty:
      mesh_shape = abs_mesh.shape
  if mesh_shape is None:
    return raw_spec, logical_axes
  spec_entries = list(raw_spec) + [None] * (5 - len(raw_spec))
  spec_entries[1] = _filter_divisible_mesh_axes(spec_entries[1], batch_size, mesh_shape)
  spec_entries[3] = _filter_divisible_mesh_axes(spec_entries[3], num_heads, mesh_shape)
  return P(*spec_entries), logical_axes


@flax.struct.dataclass
class LingBotKVCache:
  """Immutable PyTree holding per-layer causal self-attention K/V cache."""

  k: jax.Array
  v: jax.Array
  global_end_index: jax.Array
  local_end_index: jax.Array

  @classmethod
  def init(
      cls,
      num_layers: int,
      batch_size: int,
      kv_cache_size: int,
      num_heads: int,
      head_dim: int,
      dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      mesh: jax.sharding.Mesh | None = None,
  ) -> LingBotKVCache:
    """Allocates zeroed per-layer K/V cache buffers directly on target SPMD `NamedSharding`."""
    shape = (num_layers, batch_size, kv_cache_size, num_heads, head_dim)
    if sharding is not None:
      active_mesh = _resolve_active_mesh(mesh)
      spec, logical_axes = _resolve_cache_spec_and_axes(sharding, "kv_cache", batch_size, num_heads, active_mesh)
      if active_mesh is not None:
        ns = jax.sharding.NamedSharding(active_mesh, spec)
        rep = jax.sharding.NamedSharding(active_mesh, P())
        k = jnp.zeros(shape, dtype=dtype, device=ns)
        v = jnp.zeros(shape, dtype=dtype, device=ns)
        g_idx = jnp.zeros((), dtype=jnp.int32, device=rep)
        l_idx = jnp.zeros((), dtype=jnp.int32, device=rep)
        return cls(k=k, v=v, global_end_index=g_idx, local_end_index=l_idx)
      k = sharding.constrain(jnp.zeros(shape, dtype=dtype), "kv_cache_k", logical_axes)
      v = sharding.constrain(jnp.zeros(shape, dtype=dtype), "kv_cache_v", logical_axes)
      g_idx = jnp.zeros((), dtype=jnp.int32)
      l_idx = jnp.zeros((), dtype=jnp.int32)
      return cls(k=k, v=v, global_end_index=g_idx, local_end_index=l_idx)
    k = jnp.zeros(shape, dtype=dtype)
    v = jnp.zeros(shape, dtype=dtype)
    g_idx = jnp.zeros((), dtype=jnp.int32)
    l_idx = jnp.zeros((), dtype=jnp.int32)
    return cls(k=k, v=v, global_end_index=g_idx, local_end_index=l_idx)


@flax.struct.dataclass
class LingBotCrossAttnCache:
  """Immutable PyTree holding per-layer projected and `norm_k`-normalized text K/V."""

  k: jax.Array
  v: jax.Array
  is_init: jax.Array

  @classmethod
  def init(
      cls,
      num_layers: int,
      batch_size: int,
      text_len: int,
      num_heads: int,
      head_dim: int,
      dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      mesh: jax.sharding.Mesh | None = None,
  ) -> LingBotCrossAttnCache:
    """Allocates zeroed cross-attention K/V cache directly on target SPMD `NamedSharding`."""
    shape = (num_layers, batch_size, text_len, num_heads, head_dim)
    if sharding is not None:
      active_mesh = _resolve_active_mesh(mesh)
      spec, logical_axes = _resolve_cache_spec_and_axes(sharding, "crossattn_cache", batch_size, num_heads, active_mesh)
      if active_mesh is not None:
        ns = jax.sharding.NamedSharding(active_mesh, spec)
        rep = jax.sharding.NamedSharding(active_mesh, P())
        k = jnp.zeros(shape, dtype=dtype, device=ns)
        v = jnp.zeros(shape, dtype=dtype, device=ns)
        is_init = jnp.zeros((), dtype=jnp.bool_, device=rep)
        return cls(k=k, v=v, is_init=is_init)
      k = sharding.constrain(jnp.zeros(shape, dtype=dtype), "crossattn_cache_k", logical_axes)
      v = sharding.constrain(jnp.zeros(shape, dtype=dtype), "crossattn_cache_v", logical_axes)
      is_init = jnp.zeros((), dtype=jnp.bool_)
      return cls(k=k, v=v, is_init=is_init)
    k = jnp.zeros(shape, dtype=dtype)
    v = jnp.zeros(shape, dtype=dtype)
    is_init = jnp.zeros((), dtype=jnp.bool_)
    return cls(k=k, v=v, is_init=is_init)


@functools.lru_cache(maxsize=32)
def _sinusoidal_inv_freq_split(half: int) -> tuple[np.ndarray, np.ndarray]:
  """Precomputes 12-bit-split `float64` inverse frequencies so `float32` modular phase matches `float64` to `< 2e-7`."""
  inv_f64 = np.power(10000.0, -np.arange(half, dtype=np.float64) / float(half))
  inv_hi = np.ldexp(np.round(np.ldexp(inv_f64, 12)), -12).astype(np.float32)
  inv_lo = (inv_f64 - inv_hi.astype(np.float64)).astype(np.float32)
  return inv_hi, inv_lo


def sinusoidal_embedding_1d(freq_dim: int, position: jax.Array) -> jax.Array:
  """Computes 1D `[cos, sin]` timestep embeddings in `jnp.float32` matching `torch.float64`."""
  if freq_dim % 2 != 0:
    raise ValueError(f"freq_dim must be even, got {freq_dim}")
  half = freq_dim // 2
  inv_hi_np, inv_lo_np = _sinusoidal_inv_freq_split(half)
  inv_hi = jnp.asarray(inv_hi_np, dtype=jnp.float32)
  inv_lo = jnp.asarray(inv_lo_np, dtype=jnp.float32)

  pos = jnp.asarray(position, dtype=jnp.float32)[..., None]
  use_split = jnp.abs(pos) < 16384.0
  pos_hi = jnp.where(use_split, jnp.trunc(pos), pos)
  pos_lo = jnp.where(use_split, pos - pos_hi, 0.0)

  p1 = pos_hi * inv_hi
  p2 = pos_lo * inv_hi + pos * inv_lo

  two_pi = 2.0 * math.pi
  tp_a = float(math.ldexp(round(math.ldexp(two_pi, 14)), -14))
  tp_b = float(two_pi - tp_a)
  k = jnp.round((p1 + p2) * (1.0 / two_pi))
  angle = jnp.where(use_split, (p1 - k * tp_a) + (p2 - k * tp_b), pos * (inv_hi + inv_lo))
  return jnp.concatenate([jnp.cos(angle), jnp.sin(angle)], axis=-1)


class LingBotRMSNorm(nnx.Module):
  """Full-hidden-dim `fp32` RMSNorm matching `WanRMSNorm` (`model.py:70-87`)."""

  def __init__(
      self,
      dim: int,
      eps: float = 1e-6,
      *,
      sharding: Sharding | None = None,
  ):
    self.dim = dim
    self.eps = eps
    self.scale = nnx.Param(jnp.ones((dim,), dtype=jnp.float32), **_param_meta(sharding, "rms_norm_scale", (None,)))

  def __call__(self, x: jax.Array) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + self.eps)
    normed = (x_f32 * rms).astype(x.dtype)
    # Matches `WanRMSNorm.forward` (`normed.type_as(x) * self.weight` with fp32 weight), keeping Q/K fp32 into RoPE.
    return normed * self.scale[...]


_Q_TILE_SIZE = 512


def _sdpa_fp32(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    mask: jax.Array | None = None,
    precision: jax.lax.Precision | None = None,
    out_dtype: Any = jnp.float32,
) -> jax.Array:
  """Exact `float32`-softmax scaled dot-product attention on `(B, L, N, D)` with HBM-safe query tiling for large `L`."""
  bsz, q_len, num_heads, head_dim = q.shape
  k_len = k.shape[1]
  scale = float(head_dim) ** -0.5
  neg_large = jnp.finfo(jnp.float32).min

  # Normalize mask to broadcastable `(B_or_1, N_or_1, Q, K)` when provided.
  norm_mask = None
  if mask is not None:
    if mask.ndim == 1:
      norm_mask = mask[None, None, None, :]
    elif mask.ndim == 2:
      norm_mask = mask[None, None, :, :]
    elif mask.ndim == 3:
      norm_mask = mask[:, None, :, :]
    else:
      norm_mask = mask

  def _attend_chunk(q_chunk: jax.Array, mask_chunk: jax.Array | None) -> jax.Array:
    # bf16 x bf16 products are exact in fp32, so fp32 accumulation matches upcasting first without the full-K copy.
    logits = jnp.einsum("bqnd,bknd->bnqk", q_chunk, k, precision=precision, preferred_element_type=jnp.float32) * scale
    if mask_chunk is not None:
      if mask_chunk.dtype == jnp.bool_:
        logits = jnp.where(mask_chunk, logits, neg_large)
      else:
        logits = logits + mask_chunk.astype(jnp.float32)
    probs = jax.nn.softmax(logits, axis=-1)
    if mask_chunk is not None and mask_chunk.dtype == jnp.bool_:
      any_valid = jnp.any(mask_chunk, axis=-1, keepdims=True)
      probs = jnp.where(any_valid, probs, 0.0)
    out = jnp.einsum("bnqk,bknd->bqnd", probs.astype(v.dtype), v, precision=precision)
    return out.astype(out_dtype)

  if q_len * k_len <= 262144 or q_len <= _Q_TILE_SIZE:
    return _attend_chunk(q, norm_mask)

  tile_q = _Q_TILE_SIZE
  pad_q = (-q_len) % tile_q
  q_padded = jnp.pad(q, ((0, 0), (0, pad_q), (0, 0), (0, 0))) if pad_q else q
  num_tiles = (q_len + pad_q) // tile_q
  q_tiled = q_padded.reshape(bsz, num_tiles, tile_q, num_heads, head_dim).transpose(1, 0, 2, 3, 4)
  if norm_mask is not None and norm_mask.shape[2] == q_len:
    m_b, m_n, _, m_k = norm_mask.shape
    m_padded = jnp.pad(norm_mask, ((0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q else norm_mask
    mask_tiled = m_padded.reshape(m_b, m_n, num_tiles, tile_q, m_k).transpose(2, 0, 1, 3, 4)

    def _scan_masked(_, inputs):
      q_blk, m_blk = inputs
      return None, _attend_chunk(q_blk, m_blk)

    _, out_tiled = jax.lax.scan(_scan_masked, None, (q_tiled, mask_tiled))
  else:

    def _scan_bcast(_, q_blk):
      return None, _attend_chunk(q_blk, norm_mask)

    _, out_tiled = jax.lax.scan(_scan_bcast, None, q_tiled)

  out_full = out_tiled.transpose(1, 0, 2, 3, 4).reshape(bsz, q_len + pad_q, num_heads, head_dim)
  return out_full[:, :q_len] if pad_q else out_full


def apply_complex_rope(xq: jax.Array, xk: jax.Array, freqs_cis: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Rotates interleaved channel pairs of `xq` / `xk` by complex `freqs_cis` (cos / sin cast to `xq.dtype`)."""
  cos = jnp.real(freqs_cis).astype(xq.dtype)
  sin = jnp.imag(freqs_cis).astype(xq.dtype)
  xq_reshaped = xq.reshape(*xq.shape[:-1], -1, 2)
  xk_reshaped = xk.reshape(*xk.shape[:-1], -1, 2)
  xq_0, xq_1 = xq_reshaped[..., 0], xq_reshaped[..., 1]
  xk_0, xk_1 = xk_reshaped[..., 0], xk_reshaped[..., 1]
  xq_out = jnp.stack([xq_0 * cos - xq_1 * sin, xq_0 * sin + xq_1 * cos], axis=-1).reshape(xq.shape)
  xk_out = jnp.stack([xk_0 * cos - xk_1 * sin, xk_0 * sin + xk_1 * cos], axis=-1).reshape(xk.shape)
  return xq_out, xk_out


class CausalWanSelfAttention(nnx.Module):
  """Chunked causal self-attention with full-dim QK RMSNorm, 3D RoPE, and static-shape rolling sink KV cache."""

  def __init__(
      self,
      dim: int,
      num_heads: int,
      local_attn_size: int = -1,
      sink_size: int = 0,
      qk_norm: bool = True,
      eps: float = 1e-6,
      *,
      dtype: Any = jnp.bfloat16,
      weights_dtype: Any = jnp.bfloat16,
      precision: jax.lax.Precision | None = None,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if dim % num_heads != 0:
      raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
    _validate_local_attn_and_sink(int(local_attn_size), int(sink_size))
    self.dim = dim
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.local_attn_size = int(local_attn_size)
    self.sink_size = int(sink_size)
    self.qk_norm = qk_norm
    self.eps = eps
    self.dtype = dtype
    self.sharding = sharding

    qkv_kw = {
        "use_bias": True,
        "dtype": dtype,
        "param_dtype": weights_dtype,
        "precision": precision,
        "kernel_init": nnx.initializers.xavier_uniform(),
        "bias_init": nnx.initializers.zeros_init(),
    }
    self.q = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "self_attn_q_kernel", ("embed", "heads")),
        bias_metadata=_param_meta(sharding, "self_attn_q_bias", ("heads",)),
        rngs=rngs,
        **qkv_kw,
    )
    self.k = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "self_attn_k_kernel", ("embed", "heads")),
        bias_metadata=_param_meta(sharding, "self_attn_k_bias", ("heads",)),
        rngs=rngs,
        **qkv_kw,
    )
    self.v = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "self_attn_v_kernel", ("embed", "heads")),
        bias_metadata=_param_meta(sharding, "self_attn_v_bias", ("heads",)),
        rngs=rngs,
        **qkv_kw,
    )
    self.o = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "self_attn_o_kernel", ("heads", "embed")),
        bias_metadata=_param_meta(sharding, "self_attn_o_bias", ("embed",)),
        rngs=rngs,
        **qkv_kw,
    )
    self.norm_q = LingBotRMSNorm(dim, eps=eps, sharding=sharding) if qk_norm else None
    self.norm_k = LingBotRMSNorm(dim, eps=eps, sharding=sharding) if qk_norm else None
    self.precision = precision

  def __call__(
      self,
      x: jax.Array,
      grid_fhw: tuple[int, int, int],
      rotary_emb: jax.Array,
      *,
      layer_kv: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
      current_start: int | jax.Array = 0,
      max_attention_size: int = 1_000_000,
      attn_mask: jax.Array | None = None,
      local_attn_size: int | None = None,
      sink_size: int | None = None,
  ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None]:
    """`rotary_emb` is the complex `(1, 1, L, head_dim // 2)` `WanRotaryPosEmbed` table offset to this chunk."""
    bsz, s, n, d = x.shape[0], x.shape[1], self.num_heads, self.head_dim
    x_in = x.astype(self.dtype)

    q = checkpoint_name(self.q(x_in), "query_proj")
    k = checkpoint_name(self.k(x_in), "key_proj")
    v = checkpoint_name(self.v(x_in), "value_proj").reshape(bsz, s, n, d)
    if self.norm_q is not None:
      q = self.norm_q(q)
    if self.norm_k is not None:
      k = self.norm_k(k)
    q = q.reshape(bsz, s, n, d)
    k = k.reshape(bsz, s, n, d)
    q = _constrain_activation(
        self.sharding,
        q,
        "self_attn_q",
        ("activation_batch", "activation_self_attn_q_length", "activation_self_attn_heads", None),
        ("batch", "length", "heads", "head_dim"),
    )
    k = _constrain_activation(
        self.sharding,
        k,
        "self_attn_k",
        ("activation_batch", "activation_self_attn_kv_length", "activation_self_attn_heads", None),
        ("batch", "kv_length", "kv_heads", "head_dim"),
    )
    v = _constrain_activation(
        self.sharding,
        v,
        "self_attn_v",
        ("activation_batch", "activation_self_attn_kv_length", "activation_self_attn_heads", None),
        ("batch", "kv_length", "kv_heads", "head_dim"),
    )

    frame_seqlen = int(grid_fhw[1]) * int(grid_fhw[2])
    cur_start = jnp.asarray(current_start, dtype=jnp.int32)

    # RoPE in float32 like torch `causal_rope_apply` (q / k are already float32 after the QK RMSNorm).
    roped_q, roped_k = apply_complex_rope(
        q.astype(jnp.float32), k.astype(jnp.float32), rotary_emb.reshape(1, s, 1, d // 2)
    )
    roped_q = roped_q.astype(q.dtype).astype(v.dtype)
    roped_k = roped_k.astype(k.dtype).astype(v.dtype)

    if layer_kv is None:
      attn_out = _sdpa_fp32(roped_q, roped_k, v, mask=attn_mask, precision=self.precision, out_dtype=v.dtype)
      attn_out = _constrain_activation(
          self.sharding,
          attn_out,
          "self_attn_out",
          ("activation_batch", "activation_self_attn_q_length", "activation_self_attn_heads", None),
          ("batch", "length", "heads", "head_dim"),
      )
      proj = checkpoint_name(self.o(attn_out.reshape(bsz, s, n * d).astype(self.dtype)), "out_proj")
      proj = _constrain_activation(
          self.sharding,
          proj,
          "self_attn_proj",
          ("activation_batch", "activation_length", "activation_embed"),
          ("batch", "length", "embed"),
      )
      return proj, None

    k_buf, v_buf, prev_global_end, prev_local_end = layer_kv
    eff_local_attn = self.local_attn_size if local_attn_size is None else int(local_attn_size)
    eff_sink = self.sink_size if sink_size is None else int(sink_size)
    _validate_local_attn_and_sink(eff_local_attn, eff_sink)
    kv_cache_size = k_buf.shape[1]
    cur_end = cur_start + s
    sink_tokens = eff_sink * frame_seqlen

    roped_k_cast = roped_k.astype(k_buf.dtype)
    v_cast = v.astype(v_buf.dtype)

    if eff_local_attn == -1:
      local_start = cur_start
      local_end = cur_end
      k_updated = jax.lax.dynamic_update_slice(k_buf, roped_k_cast, (0, local_start, 0, 0))
      v_updated = jax.lax.dynamic_update_slice(v_buf, v_cast, (0, local_start, 0, 0))
    else:
      should_evict = (cur_end > prev_global_end) & ((s + prev_local_end) > kv_cache_size)
      num_evicted = jnp.where(should_evict, (s + prev_local_end) - kv_cache_size, jnp.int32(0))

      def _evict_and_roll(kv_pair: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        kb, vb = kv_pair
        tail_len = kv_cache_size - sink_tokens
        src_tail = jnp.minimum(
            jnp.arange(sink_tokens, kv_cache_size, dtype=jnp.int32) + num_evicted,
            kv_cache_size - 1,
        )
        if sink_tokens > 0 and tail_len > 0:
          kb_next = jnp.concatenate([kb[:, :sink_tokens], jnp.take(kb, src_tail, axis=1)], axis=1)
          vb_next = jnp.concatenate([vb[:, :sink_tokens], jnp.take(vb, src_tail, axis=1)], axis=1)
        elif tail_len > 0:
          kb_next = jnp.take(kb, src_tail, axis=1)
          vb_next = jnp.take(vb, src_tail, axis=1)
        else:
          kb_next, vb_next = kb, vb
        return kb_next, vb_next

      k_rolled, v_rolled = jax.lax.cond(should_evict, _evict_and_roll, lambda kv_pair: kv_pair, (k_buf, v_buf))
      local_end = prev_local_end + (cur_end - prev_global_end) - num_evicted
      local_start = jnp.maximum(jnp.int32(0), local_end - s)
      k_updated = jax.lax.dynamic_update_slice(k_rolled, roped_k_cast, (0, local_start, 0, 0))
      v_updated = jax.lax.dynamic_update_slice(v_rolled, v_cast, (0, local_start, 0, 0))

    max_attn = jnp.asarray(max_attention_size, dtype=jnp.int32)
    win_start = jnp.maximum(jnp.int32(0), local_end - max_attn)
    kv_indices = jnp.arange(kv_cache_size, dtype=jnp.int32)
    # `[win_start, local_end)` matches `WanSelfAttentionFast.forward` (`max_attn >= local_end` keeps sinks).
    valid_kv = (kv_indices >= win_start) & (kv_indices < local_end)

    attn_out = _sdpa_fp32(
        roped_q,
        k_updated,
        v_updated,
        mask=valid_kv,
        precision=self.precision,
        out_dtype=v.dtype,
    )
    attn_out = _constrain_activation(
        self.sharding,
        attn_out,
        "self_attn_out",
        ("activation_batch", "activation_self_attn_q_length", "activation_self_attn_heads", None),
        ("batch", "length", "heads", "head_dim"),
    )
    proj = checkpoint_name(self.o(attn_out.reshape(bsz, s, n * d).astype(self.dtype)), "out_proj")
    proj = _constrain_activation(
        self.sharding,
        proj,
        "self_attn_proj",
        ("activation_batch", "activation_length", "activation_embed"),
        ("batch", "length", "embed"),
    )
    return proj, (k_updated, v_updated, cur_end, local_end)


class WanCrossAttention(nnx.Module):
  """Text cross-attention with full-dim QK RMSNorm and single-compile `LingBotCrossAttnCache` reuse."""

  def __init__(
      self,
      dim: int,
      num_heads: int,
      qk_norm: bool = True,
      eps: float = 1e-6,
      *,
      dtype: Any = jnp.bfloat16,
      weights_dtype: Any = jnp.bfloat16,
      precision: jax.lax.Precision | None = None,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if dim % num_heads != 0:
      raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
    self.dim = dim
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.qk_norm = qk_norm
    self.eps = eps
    self.dtype = dtype
    self.sharding = sharding
    self.precision = precision

    qkv_kw = {
        "use_bias": True,
        "dtype": dtype,
        "param_dtype": weights_dtype,
        "precision": precision,
        "kernel_init": nnx.initializers.xavier_uniform(),
        "bias_init": nnx.initializers.zeros_init(),
    }
    self.q = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "cross_attn_q_kernel", ("embed", "heads")),
        bias_metadata=_param_meta(sharding, "cross_attn_q_bias", ("heads",)),
        rngs=rngs,
        **qkv_kw,
    )
    self.k = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "cross_attn_k_kernel", ("embed", "heads")),
        bias_metadata=_param_meta(sharding, "cross_attn_k_bias", ("heads",)),
        rngs=rngs,
        **qkv_kw,
    )
    self.v = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "cross_attn_v_kernel", ("embed", "heads")),
        bias_metadata=_param_meta(sharding, "cross_attn_v_bias", ("heads",)),
        rngs=rngs,
        **qkv_kw,
    )
    self.o = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "cross_attn_o_kernel", ("heads", "embed")),
        bias_metadata=_param_meta(sharding, "cross_attn_o_bias", ("embed",)),
        rngs=rngs,
        **qkv_kw,
    )
    self.norm_q = LingBotRMSNorm(dim, eps=eps, sharding=sharding) if qk_norm else None
    self.norm_k = LingBotRMSNorm(dim, eps=eps, sharding=sharding) if qk_norm else None

  def __call__(
      self,
      x: jax.Array,
      context: jax.Array,
      *,
      layer_cross: tuple[jax.Array, jax.Array, jax.Array] | None = None,
  ) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None]:
    bsz, s, n, d = x.shape[0], x.shape[1], self.num_heads, self.head_dim
    x_in = x.astype(self.dtype)
    ctx_in = context.astype(self.dtype)

    q = checkpoint_name(self.q(x_in), "query_proj")
    if self.norm_q is not None:
      q = self.norm_q(q)
    q = q.reshape(bsz, s, n, d).astype(self.dtype)
    q = _constrain_activation(
        self.sharding,
        q,
        "cross_attn_q",
        ("activation_batch", "activation_cross_attn_q_length", "activation_cross_attn_heads", None),
        ("batch", "length", "heads", "head_dim"),
    )

    def _project_ctx(_: Any, target_k_dtype: Any, target_v_dtype: Any) -> tuple[jax.Array, jax.Array]:
      k_proj = checkpoint_name(self.k(ctx_in), "key_proj")
      if self.norm_k is not None:
        k_proj = self.norm_k(k_proj)
      k_proj = k_proj.reshape(bsz, ctx_in.shape[1], n, d).astype(target_k_dtype)
      v_proj = checkpoint_name(self.v(ctx_in), "value_proj").reshape(bsz, ctx_in.shape[1], n, d).astype(target_v_dtype)
      k_proj = _constrain_activation(
          self.sharding,
          k_proj,
          "cross_attn_k",
          ("activation_batch", "activation_cross_attn_kv_length", "activation_cross_attn_heads", None),
          ("batch", "kv_length", "kv_heads", "head_dim"),
      )
      v_proj = _constrain_activation(
          self.sharding,
          v_proj,
          "cross_attn_v",
          ("activation_batch", "activation_cross_attn_kv_length", "activation_cross_attn_heads", None),
          ("batch", "kv_length", "kv_heads", "head_dim"),
      )
      return k_proj, v_proj

    if layer_cross is None:
      k, v = _project_ctx(None, self.dtype, self.dtype)
      attn_out = _sdpa_fp32(q, k, v, mask=None, precision=self.precision, out_dtype=self.dtype)
      attn_out = _constrain_activation(
          self.sharding,
          attn_out,
          "cross_attn_out",
          ("activation_batch", "activation_cross_attn_q_length", "activation_cross_attn_heads", None),
          ("batch", "length", "heads", "head_dim"),
      )
      proj = checkpoint_name(self.o(attn_out.reshape(bsz, s, n * d).astype(self.dtype)), "out_proj")
      proj = _constrain_activation(
          self.sharding,
          proj,
          "cross_attn_proj",
          ("activation_batch", "activation_length", "activation_embed"),
          ("batch", "length", "embed"),
      )
      return proj, None

    cx_k, cx_v, is_init_flag = layer_cross
    k, v = jax.lax.cond(
        jnp.asarray(is_init_flag, dtype=jnp.bool_),
        lambda _: (cx_k, cx_v),
        lambda _: _project_ctx(None, cx_k.dtype, cx_v.dtype),
        operand=None,
    )
    attn_out = _sdpa_fp32(q, k, v, mask=None, precision=self.precision, out_dtype=self.dtype)
    attn_out = _constrain_activation(
        self.sharding,
        attn_out,
        "cross_attn_out",
        ("activation_batch", "activation_cross_attn_q_length", "activation_cross_attn_heads", None),
        ("batch", "length", "heads", "head_dim"),
    )
    proj = checkpoint_name(self.o(attn_out.reshape(bsz, s, n * d).astype(self.dtype)), "out_proj")
    proj = _constrain_activation(
        self.sharding,
        proj,
        "cross_attn_proj",
        ("activation_batch", "activation_length", "activation_embed"),
        ("batch", "length", "embed"),
    )
    return proj, (k, v)


class CausalWanAttentionBlock(nnx.Module):
  """LingBot-World DiT block with `fp32` residual stream, 6-way AdaLN modulation, and Plucker camera FiLM."""

  def __init__(
      self,
      dim: int,
      ffn_dim: int,
      num_heads: int,
      local_attn_size: int = -1,
      sink_size: int = 0,
      qk_norm: bool = True,
      cross_attn_norm: bool = True,
      eps: float = 1e-6,
      *,
      dtype: Any = jnp.bfloat16,
      weights_dtype: Any = jnp.bfloat16,
      precision: jax.lax.Precision | None = None,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    self.dim = dim
    self.dtype = dtype
    self.sharding = sharding
    self.norm1 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False, use_fast_variance=False)
    self.self_attn = CausalWanSelfAttention(
        dim=dim,
        num_heads=num_heads,
        local_attn_size=local_attn_size,
        sink_size=sink_size,
        qk_norm=qk_norm,
        eps=eps,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=jax.lax.Precision.DEFAULT if precision is None else precision,
        sharding=sharding,
        rngs=rngs,
    )
    self.norm3 = FP32LayerNorm(
        rngs=rngs,
        dim=dim,
        eps=eps,
        elementwise_affine=cross_attn_norm,
        use_fast_variance=False,
        sharding=sharding,
    )
    self.cross_attn = WanCrossAttention(
        dim=dim,
        num_heads=num_heads,
        qk_norm=qk_norm,
        eps=eps,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=jax.lax.Precision.DEFAULT if precision is None else precision,
        sharding=sharding,
        rngs=rngs,
    )
    self.norm2 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False, use_fast_variance=False)
    self.ffn = WanFeedForward(
        rngs=rngs,
        dim=dim,
        inner_dim=ffn_dim,
        activation_fn="gelu-approximate",
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=jax.lax.Precision.DEFAULT if precision is None else precision,
        sharding=sharding,
    )

    mod_init = jax.random.normal(rngs.params(), (1, 6, dim), dtype=jnp.float32) / math.sqrt(float(dim))
    self.modulation = nnx.Param(mod_init, **_param_meta(sharding, "block_modulation", (None, None, "embed")))

    cam_kw = {
        "use_bias": True,
        "dtype": dtype,
        "param_dtype": weights_dtype,
        "precision": precision,
        "kernel_init": nnx.initializers.xavier_uniform(),
        "bias_init": nnx.initializers.zeros_init(),
    }
    self.cam_injector_layer1 = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "cam_injector_layer1_kernel", ("embed", "mlp")),
        bias_metadata=_param_meta(sharding, "cam_injector_layer1_bias", ("mlp",)),
        rngs=rngs,
        **cam_kw,
    )
    self.cam_injector_layer2 = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "cam_injector_layer2_kernel", ("mlp", "embed")),
        bias_metadata=_param_meta(sharding, "cam_injector_layer2_bias", ("embed",)),
        rngs=rngs,
        **cam_kw,
    )
    self.cam_scale_layer = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "cam_scale_layer_kernel", (None, "embed")),
        bias_metadata=_param_meta(sharding, "cam_scale_layer_bias", ("embed",)),
        rngs=rngs,
        **cam_kw,
    )
    self.cam_shift_layer = nnx.Linear(
        dim,
        dim,
        kernel_metadata=_param_meta(sharding, "cam_shift_layer_kernel", (None, "embed")),
        bias_metadata=_param_meta(sharding, "cam_shift_layer_bias", ("embed",)),
        rngs=rngs,
        **cam_kw,
    )

  def __call__(
      self,
      x: jax.Array,
      e0: jax.Array,
      grid_fhw: tuple[int, int, int],
      rotary_emb: jax.Array,
      context: jax.Array,
      c2ws_emb: jax.Array | None = None,
      *,
      layer_kv: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
      layer_cross: tuple[jax.Array, jax.Array, jax.Array] | None = None,
      current_start: int | jax.Array = 0,
      max_attention_size: int = 1_000_000,
      attn_mask: jax.Array | None = None,
      local_attn_size: int | None = None,
      sink_size: int | None = None,
  ) -> tuple[
      jax.Array,
      tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None,
      tuple[jax.Array, jax.Array] | None,
  ]:
    e_mod = jnp.expand_dims(self.modulation[...].astype(jnp.float32), axis=0) + e0.astype(jnp.float32)
    m0, m1, m2, m3, m4, m5 = (chunk.squeeze(2) for chunk in jnp.split(e_mod, 6, axis=2))

    x_res = x.astype(jnp.float32)
    sa_in = (self.norm1(x_res).astype(jnp.float32) * (1.0 + m1) + m0).astype(self.dtype)
    y_sa, next_layer_kv = self.self_attn(
        sa_in,
        grid_fhw=grid_fhw,
        rotary_emb=rotary_emb,
        layer_kv=layer_kv,
        current_start=current_start,
        max_attention_size=max_attention_size,
        attn_mask=attn_mask,
        local_attn_size=local_attn_size,
        sink_size=sink_size,
    )
    x_res = x_res + y_sa.astype(jnp.float32) * m2

    if c2ws_emb is not None:
      cam_in = c2ws_emb.astype(self.dtype)
      cam_h = self.cam_injector_layer2(jax.nn.silu(self.cam_injector_layer1(cam_in)).astype(self.dtype)) + cam_in
      cam_scale = self.cam_scale_layer(cam_h).astype(jnp.float32)
      cam_shift = self.cam_shift_layer(cam_h).astype(jnp.float32)
      x_res = (1.0 + cam_scale) * x_res + cam_shift

    cx_in = self.norm3(x_res).astype(self.dtype)
    y_cx, next_layer_cross = self.cross_attn(cx_in, context, layer_cross=layer_cross)
    x_res = x_res + y_cx.astype(jnp.float32)

    ffn_in = (self.norm2(x_res).astype(jnp.float32) * (1.0 + m4) + m3).astype(self.dtype)
    y_ffn = _constrain_activation(
        self.sharding,
        self.ffn(ffn_in),
        "ffn_out",
        ("activation_batch", "activation_length", "activation_embed"),
        ("batch", "length", "embed"),
    )
    x_res = x_res + y_ffn.astype(jnp.float32) * m5
    return x_res, next_layer_kv, next_layer_cross


class CausalHead(nnx.Module):
  """Modulated `fp32` output projection head matching `CausalHead` (`model_fast.py:317-354`)."""

  def __init__(
      self,
      dim: int,
      out_dim: int,
      patch_size: Sequence[int] = (1, 2, 2),
      eps: float = 1e-6,
      *,
      precision: jax.lax.Precision | None = None,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    self.dim = dim
    self.out_dim = out_dim
    self.patch_size = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    self.eps = eps

    del precision
    proj_dim = math.prod(self.patch_size) * out_dim
    self.norm = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False, use_fast_variance=False)
    self.head = nnx.Linear(
        dim,
        proj_dim,
        use_bias=True,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        kernel_init=nnx.initializers.xavier_uniform(),
        bias_init=nnx.initializers.zeros_init(),
        kernel_metadata=_param_meta(sharding, "head_kernel", ("embed", None)),
        bias_metadata=_param_meta(sharding, "head_bias", (None,)),
        rngs=rngs,
    )
    mod_init = jax.random.normal(rngs.params(), (1, 2, dim), dtype=jnp.float32) / math.sqrt(float(dim))
    self.modulation = nnx.Param(mod_init, **_param_meta(sharding, "head_modulation", (None, None, "embed")))

  def __call__(self, x: jax.Array, e: jax.Array) -> jax.Array:
    e_h = jnp.expand_dims(self.modulation[...].astype(jnp.float32), axis=0) + jnp.expand_dims(
        e.astype(jnp.float32), axis=2
    )
    h0, h1 = (chunk.squeeze(2) for chunk in jnp.split(e_h, 2, axis=2))
    normed = self.norm(x.astype(jnp.float32)).astype(jnp.float32)
    return self.head(normed * (1.0 + h1) + h0)


def _create_stacked_blocks(
    num_layers: int,
    *,
    dim: int,
    ffn_dim: int,
    num_heads: int,
    local_attn_size: int,
    sink_size: int,
    qk_norm: bool,
    cross_attn_norm: bool,
    eps: float,
    dtype: Any,
    weights_dtype: Any,
    precision: jax.lax.Precision | None,
    sharding: Sharding | None,
    rngs: nnx.Rngs,
) -> CausalWanAttentionBlock:
  """Constructs `num_layers` stacked `CausalWanAttentionBlock` layers via `nnx.vmap` with `P(None, *spec)`."""

  def _init_single(r: nnx.Rngs) -> CausalWanAttentionBlock:
    return CausalWanAttentionBlock(
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        local_attn_size=local_attn_size,
        sink_size=sink_size,
        qk_norm=qk_norm,
        cross_attn_norm=cross_attn_norm,
        eps=eps,
        dtype=dtype,
        weights_dtype=weights_dtype,
        precision=jax.lax.Precision.DEFAULT if precision is None else precision,
        sharding=sharding,
        rngs=r,
    )

  return nnx.vmap(
      _init_single,
      in_axes=0,
      out_axes=0,
      transform_metadata={nnx.PARTITION_NAME: None},
  )(rngs.split(num_layers))


class LingBotModel(nnx.Module):
  """Pure Flax NNX LingBot-World causal DiT (`WanModelFast`) with Plucker camera FiLM & rolling sink KV cache."""

  def __init__(
      self,
      model_type: str = "i2v",
      control_type: str = "cam",
      patch_size: Sequence[int] = (1, 2, 2),
      text_len: int = 512,
      in_dim: int = 36,
      dim: int = 5120,
      ffn_dim: int = 13824,
      freq_dim: int = 256,
      text_dim: int = 4096,
      out_dim: int = 16,
      num_heads: int = 40,
      num_layers: int = 40,
      local_attn_size: int = -1,
      sink_size: int = 0,
      qk_norm: bool = True,
      cross_attn_norm: bool = True,
      eps: float = 1e-6,
      rope_max_seq_len: int = 1024,
      *,
      rngs: nnx.Rngs,
      dtype: Any = jnp.bfloat16,
      weights_dtype: Any = jnp.bfloat16,
      precision: jax.lax.Precision | None = None,
      attention: str = "dot_product",
      scan_layers: bool = True,
      sharding: Sharding | None = None,
      mesh: jax.sharding.Mesh | None = None,
  ):
    if not isinstance(rngs, nnx.Rngs):
      raise ValueError(f"LingBotModel requires a valid nnx.Rngs instance, got {rngs!r}.")
    if dim % num_heads != 0:
      raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
    if control_type not in ("cam", "act"):
      raise ValueError(f"Unsupported control_type {control_type!r}; expected 'cam' or 'act'.")
    if attention != "dot_product":
      raise ValueError(f"Unsupported attention {attention!r}; LingBotModel currently supports only 'dot_product'.")
    _validate_local_attn_and_sink(int(local_attn_size), int(sink_size))

    self.model_type = model_type
    self.control_type = control_type
    self.patch_size = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    self.text_len = int(text_len)
    self.in_dim = int(in_dim)
    self.dim = int(dim)
    self.ffn_dim = int(ffn_dim)
    self.freq_dim = int(freq_dim)
    self.text_dim = int(text_dim)
    self.out_dim = int(out_dim)
    self.num_heads = int(num_heads)
    self.head_dim = self.dim // self.num_heads
    self.num_layers = int(num_layers)
    self.local_attn_size = int(local_attn_size)
    self.sink_size = int(sink_size)
    self.qk_norm = bool(qk_norm)
    self.cross_attn_norm = bool(cross_attn_norm)
    self.eps = float(eps)
    self.rope_max_seq_len = int(rope_max_seq_len)
    self.dtype = dtype
    self.weights_dtype = weights_dtype
    self.precision = precision
    self.attention = attention
    self.scan_layers = bool(scan_layers)
    self.sharding = sharding
    # Host float64 tables (cos / sin within 0.5 float32 ulp) like torch `rope_params` in float64.
    self.rope = WanRotaryPosEmbed(self.head_dim, self.patch_size, self.rope_max_seq_len, host_float64=True)

    with enter_mesh_scope(mesh):
      self.patch_embedding = nnx.Conv(
          in_features=self.in_dim,
          out_features=self.dim,
          kernel_size=self.patch_size,
          strides=self.patch_size,
          padding="VALID",
          use_bias=True,
          dtype=dtype,
          param_dtype=weights_dtype,
          precision=precision,
          kernel_init=nnx.initializers.xavier_uniform(),
          bias_init=nnx.initializers.zeros_init(),
          kernel_metadata=_param_meta(sharding, "patch_embedding_kernel", (None, None, None, None, "embed")),
          bias_metadata=_param_meta(sharding, "patch_embedding_bias", ("embed",)),
          rngs=rngs,
      )

      control_dim = 6 if control_type == "cam" else 7
      cam_stem_in = control_dim * 64 * math.prod(self.patch_size)
      bf16_lin_kw = {
          "use_bias": True,
          "dtype": dtype,
          "param_dtype": weights_dtype,
          "precision": precision,
          "kernel_init": nnx.initializers.xavier_uniform(),
          "bias_init": nnx.initializers.zeros_init(),
      }
      self.patch_embedding_wancamctrl = nnx.Linear(
          cam_stem_in,
          self.dim,
          kernel_metadata=_param_meta(sharding, "patch_embedding_wancamctrl_kernel", (None, "embed")),
          bias_metadata=_param_meta(sharding, "patch_embedding_wancamctrl_bias", ("embed",)),
          rngs=rngs,
          **bf16_lin_kw,
      )
      self.c2ws_hidden_states_layer1 = nnx.Linear(
          self.dim,
          self.dim,
          kernel_metadata=_param_meta(sharding, "c2ws_hidden_states_layer1_kernel", ("embed", "heads")),
          bias_metadata=_param_meta(sharding, "c2ws_hidden_states_layer1_bias", ("heads",)),
          rngs=rngs,
          **bf16_lin_kw,
      )
      self.c2ws_hidden_states_layer2 = nnx.Linear(
          self.dim,
          self.dim,
          kernel_metadata=_param_meta(sharding, "c2ws_hidden_states_layer2_kernel", ("heads", "embed")),
          bias_metadata=_param_meta(sharding, "c2ws_hidden_states_layer2_bias", ("embed",)),
          rngs=rngs,
          **bf16_lin_kw,
      )

      # Wan timestep / text embedders: the time MLP and its 6-way projection in float32 / `Precision.HIGHEST`
      # (torch keeps them in float32), the tanh-GELU text MLP in the model dtype (no CLIP image branch).
      self.condition_embedder = WanTimeTextImageEmbedding(
          rngs=rngs,
          dim=self.dim,
          time_freq_dim=self.freq_dim,
          time_proj_dim=self.dim * 6,
          text_embed_dim=self.text_dim,
          image_embed_dim=None,
          dtype=jnp.dtype(jnp.float32),
          weights_dtype=jnp.dtype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
          sharding=sharding,
          text_embedder_dtype=dtype,
          text_embedder_weights_dtype=weights_dtype,
          text_embedder_precision=precision,
      )

      if self.scan_layers:
        self.blocks = _create_stacked_blocks(
            num_layers=self.num_layers,
            dim=self.dim,
            ffn_dim=self.ffn_dim,
            num_heads=self.num_heads,
            local_attn_size=self.local_attn_size,
            sink_size=self.sink_size,
            qk_norm=self.qk_norm,
            cross_attn_norm=self.cross_attn_norm,
            eps=self.eps,
            dtype=dtype,
            weights_dtype=weights_dtype,
            precision=precision,
            sharding=sharding,
            rngs=rngs,
        )
      else:
        # Uses `nnx.data([...])` matching `wan/transformer_wan.py` so unscanned Orbax paths stay `blocks/<i>/...`.
        self.blocks = nnx.data(
            [
                CausalWanAttentionBlock(
                    dim=self.dim,
                    ffn_dim=self.ffn_dim,
                    num_heads=self.num_heads,
                    local_attn_size=self.local_attn_size,
                    sink_size=self.sink_size,
                    qk_norm=self.qk_norm,
                    cross_attn_norm=self.cross_attn_norm,
                    eps=self.eps,
                    dtype=dtype,
                    weights_dtype=weights_dtype,
                    precision=precision,
                    sharding=sharding,
                    rngs=rngs,
                )
                for _ in range(self.num_layers)
            ]
        )

      self.head = CausalHead(
          dim=self.dim,
          out_dim=self.out_dim,
          patch_size=self.patch_size,
          eps=self.eps,
          precision=precision,
          sharding=sharding,
          rngs=rngs,
      )

  def __call__(
      self,
      hidden_states: jax.Array,
      timestep: jax.Array,
      encoder_hidden_states: jax.Array,
      condition: jax.Array | None = None,
      c2ws_plucker_emb: jax.Array | None = None,
      *,
      kv_cache: LingBotKVCache | None = None,
      crossattn_cache: LingBotCrossAttnCache | None = None,
      current_start: int | jax.Array = 0,
      max_attention_size: int | None = None,
      attn_mask: jax.Array | None = None,
      local_attn_size: int | None = None,
      sink_size: int | None = None,
  ) -> jax.Array | tuple[jax.Array, LingBotKVCache | None, LingBotCrossAttnCache | None]:
    x_in = jnp.concatenate([hidden_states, condition], axis=1) if condition is not None else hidden_states
    bsz, _, f_lat, lat_h, lat_w = x_in.shape
    p_t, p_h, p_w = self.patch_size
    f_p = f_lat // p_t
    h_p = lat_h // p_h
    w_p = lat_w // p_w
    seq_len = f_p * h_p * w_p
    grid_fhw = (f_p, h_p, w_p)

    x_cl = jnp.transpose(x_in.astype(self.dtype), (0, 2, 3, 4, 1))
    x = self.patch_embedding(x_cl).reshape(bsz, seq_len, self.dim).astype(jnp.float32)

    t_arr = jnp.asarray(timestep, dtype=jnp.float32)
    if t_arr.ndim == 0:
      t_2d = jnp.broadcast_to(t_arr[None, None], (bsz, 1))
    elif t_arr.ndim == 1:
      t_2d = jnp.broadcast_to(t_arr[:, None], (bsz, 1))
    else:
      t_2d = jnp.broadcast_to(t_arr, (bsz, t_arr.shape[1]))
    t_seq = t_2d.shape[1]
    t_sin = sinusoidal_embedding_1d(self.freq_dim, t_2d.reshape(-1)).reshape(bsz, t_seq, self.freq_dim)
    # Uniform (0D/1D) timesteps stay length 1 and broadcast across tokens in blocks/head (avoiding a
    # ~550 MiB float32 `e0` materialization), while 2D per-token timesteps keep `t_seq = seq_len`.
    embedder = self.condition_embedder
    e = embedder.time_embedder(t_sin)
    e0 = embedder.time_proj(embedder.act_fn(e)).reshape(bsz, t_seq, 6, self.dim)

    txt = jnp.asarray(encoder_hidden_states, dtype=self.dtype)
    if txt.shape[1] < self.text_len:
      pad_zeros = jnp.zeros((bsz, self.text_len - txt.shape[1], txt.shape[2]), dtype=self.dtype)
      txt = jnp.concatenate([txt, pad_zeros], axis=1)
    elif txt.shape[1] > self.text_len:
      txt = txt[:, : self.text_len, :]
    context = embedder.text_embedder(txt)

    if c2ws_plucker_emb is not None:
      cam_in = jnp.asarray(c2ws_plucker_emb, dtype=self.dtype)
      cam_c = cam_in.shape[1]
      cam_tok = (
          cam_in.reshape(bsz, cam_c, f_p, p_t, h_p, p_h, w_p, p_w)
          .transpose(0, 2, 4, 6, 1, 3, 5, 7)
          .reshape(bsz, seq_len, cam_c * p_t * p_h * p_w)
      )
      cam_tok = self.patch_embedding_wancamctrl(cam_tok)
      cam_res = self.c2ws_hidden_states_layer2(jax.nn.silu(self.c2ws_hidden_states_layer1(cam_tok)).astype(self.dtype))
      cam_cond: jax.Array | None = (cam_tok + cam_res).astype(self.dtype)
    else:
      cam_cond = None

    # RoPE frame positions start at this chunk's first frame (`current_start` is a token offset).
    start_frame = jnp.asarray(current_start, dtype=jnp.int32) // (h_p * w_p)
    rotary_emb = self.rope(x_cl, start_frame=start_frame)

    eff_local_attn = self.local_attn_size if local_attn_size is None else int(local_attn_size)
    eff_sink = self.sink_size if sink_size is None else int(sink_size)
    _validate_local_attn_and_sink(eff_local_attn, eff_sink)

    use_kv = kv_cache is not None
    use_cx = crossattn_cache is not None
    if max_attention_size is not None:
      eff_max_attn_size = int(max_attention_size)
    elif use_kv:
      eff_max_attn_size = int(kv_cache.k.shape[2]) if eff_local_attn == -1 else eff_local_attn * h_p * w_p
    else:
      eff_max_attn_size = seq_len

    prev_g_end = kv_cache.global_end_index if use_kv else None
    prev_l_end = kv_cache.local_end_index if use_kv else None
    prev_cx_init = crossattn_cache.is_init if use_cx else None

    if self.scan_layers:
      scanned_blocks = self.blocks
      assert isinstance(scanned_blocks, CausalWanAttentionBlock)
      block_gdef, block_params, block_non_params = nnx.split(scanned_blocks, nnx.Param, ...)

      def _run_scanned_layer(
          p_slice: Any,
          np_slice: Any,
          x_layer: jax.Array,
          kv_k_i: jax.Array | None,
          kv_v_i: jax.Array | None,
          cx_k_i: jax.Array | None,
          cx_v_i: jax.Array | None,
      ) -> tuple[
          jax.Array,
          jax.Array | None,
          jax.Array | None,
          jax.Array | None,
          jax.Array | None,
          jax.Array | None,
          jax.Array | None,
      ]:
        layer_mod = nnx.merge(block_gdef, p_slice, np_slice)
        l_kv = (
            (kv_k_i, kv_v_i, prev_g_end, prev_l_end)
            if kv_k_i is not None and kv_v_i is not None and prev_g_end is not None and prev_l_end is not None
            else None
        )
        l_cx = (
            (cx_k_i, cx_v_i, prev_cx_init)
            if cx_k_i is not None and cx_v_i is not None and prev_cx_init is not None
            else None
        )
        x_next, next_kv, next_cx = layer_mod(
            x_layer,
            e0,
            grid_fhw,
            rotary_emb,
            context,
            c2ws_emb=cam_cond,
            layer_kv=l_kv,
            layer_cross=l_cx,
            current_start=current_start,
            max_attention_size=eff_max_attn_size,
            attn_mask=attn_mask,
            local_attn_size=eff_local_attn,
            sink_size=eff_sink,
        )
        nk, nv, ng, nl = next_kv if next_kv is not None else (None, None, None, None)
        nck, ncv = next_cx if next_cx is not None else (None, None)
        return x_next, nk, nv, ng, nl, nck, ncv

      scan_xs = (
          block_params,
          block_non_params,
          kv_cache.k if kv_cache is not None else None,
          kv_cache.v if kv_cache is not None else None,
          crossattn_cache.k if crossattn_cache is not None else None,
          crossattn_cache.v if crossattn_cache is not None else None,
      )

      def _scan_body(carry: jax.Array, xs: Any) -> tuple[jax.Array, tuple[Any, ...]]:
        p_s, np_s, k_s, v_s, ck_s, cv_s = xs
        x_next, nk, nv, ng, nl, nck, ncv = _run_scanned_layer(p_s, np_s, carry, k_s, v_s, ck_s, cv_s)
        return x_next, (nk, nv, ng, nl, nck, ncv)

      x, (all_nk, all_nv, all_ng, all_nl, all_nck, all_ncv) = jax.lax.scan(_scan_body, x, scan_xs)
      next_kv_cache = (
          LingBotKVCache(
              k=all_nk,
              v=all_nv,
              global_end_index=all_ng[-1],
              local_end_index=all_nl[-1],
          )
          if use_kv
          else None
      )
      next_cross_cache = (
          LingBotCrossAttnCache(
              k=all_nck,
              v=all_ncv,
              is_init=jnp.ones((), dtype=jnp.bool_),
          )
          if use_cx
          else None
      )
    else:
      nk_list: list[jax.Array] = []
      nv_list: list[jax.Array] = []
      nck_list: list[jax.Array] = []
      ncv_list: list[jax.Array] = []
      last_ng: jax.Array | None = None
      last_nl: jax.Array | None = None

      unscanned_blocks = self.blocks
      assert isinstance(unscanned_blocks, list)
      for idx, block in enumerate(unscanned_blocks):
        l_kv = (
            (kv_cache.k[idx], kv_cache.v[idx], prev_g_end, prev_l_end)
            if kv_cache is not None and prev_g_end is not None and prev_l_end is not None
            else None
        )
        l_cx = (
            (crossattn_cache.k[idx], crossattn_cache.v[idx], prev_cx_init)
            if crossattn_cache is not None and prev_cx_init is not None
            else None
        )
        x, next_kv, next_cx = block(
            x,
            e0,
            grid_fhw,
            rotary_emb,
            context,
            c2ws_emb=cam_cond,
            layer_kv=l_kv,
            layer_cross=l_cx,
            current_start=current_start,
            max_attention_size=eff_max_attn_size,
            attn_mask=attn_mask,
            local_attn_size=eff_local_attn,
            sink_size=eff_sink,
        )
        nk, nv, ng, nl = next_kv if next_kv is not None else (None, None, None, None)
        nck, ncv = next_cx if next_cx is not None else (None, None)
        if use_kv and nk is not None and nv is not None:
          nk_list.append(nk)
          nv_list.append(nv)
          last_ng = ng
          last_nl = nl
        if use_cx and nck is not None and ncv is not None:
          nck_list.append(nck)
          ncv_list.append(ncv)

      next_kv_cache = (
          LingBotKVCache(
              k=jnp.stack(nk_list, axis=0),
              v=jnp.stack(nv_list, axis=0),
              global_end_index=last_ng if last_ng is not None else jnp.zeros((), dtype=jnp.int32),
              local_end_index=last_nl if last_nl is not None else jnp.zeros((), dtype=jnp.int32),
          )
          if use_kv
          else None
      )
      next_cross_cache = (
          LingBotCrossAttnCache(
              k=jnp.stack(nck_list, axis=0),
              v=jnp.stack(ncv_list, axis=0),
              is_init=jnp.ones((), dtype=jnp.bool_),
          )
          if use_cx
          else None
      )

    head_out = self.head(x, e)
    out = head_out.reshape(bsz, f_p, h_p, w_p, p_t, p_h, p_w, self.out_dim)
    out = jnp.transpose(out, (0, 7, 1, 4, 2, 5, 3, 6))
    out = out.reshape(bsz, self.out_dim, f_lat, lat_h, lat_w).astype(jnp.float32)

    if not use_kv and not use_cx:
      return out
    return out, next_kv_cache, next_cross_cache


__all__ = [
    "CausalHead",
    "CausalWanAttentionBlock",
    "CausalWanSelfAttention",
    "LingBotCrossAttnCache",
    "LingBotKVCache",
    "LingBotModel",
    "LingBotRMSNorm",
    "WanCrossAttention",
    "sinusoidal_embedding_1d",
]
