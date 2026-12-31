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

"""Leaf normalization, short-convolution, and residual modules for Inkling-2."""

import math

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core.sharding import DefaultSharding, Sharding, param_metadata

_DType = jax.typing.DTypeLike
_Shard = Sharding | None
_OptArr = jax.Array | None


def unweighted_rms_norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Applies scale-free RMS normalization in float32 (preserving float64 under x64)."""
  prec = jnp.result_type(x.dtype, jnp.float32)
  x_hi = x.astype(prec)
  return (x_hi * jax.lax.rsqrt(jnp.mean(jnp.square(x_hi), axis=-1, keepdims=True) + eps)).astype(x.dtype)


class Inkling2RMSNorm(nnx.Module):
  """RMSNorm accumulating variance in float32 (or float64) before applying a learned weight."""

  def __init__(
      self, dim: int, eps: float = 1e-6, *, param_dtype: _DType = jnp.bfloat16, sharding: _Shard = None, rngs=None
  ):
    del rngs
    self.eps = eps
    meta = param_metadata(sharding or DefaultSharding(), "weight", ("norm",))
    self.weight = nnx.Param(jnp.ones((dim,), dtype=param_dtype), **meta)

  def __call__(self, x: jax.Array) -> jax.Array:
    prec = jnp.result_type(x.dtype, jnp.float32)
    return (self.weight[...].astype(prec) * unweighted_rms_norm(x.astype(prec), self.eps)).astype(x.dtype)


def _prepare_conv_inputs(
    x_hi: jax.Array, segment_ids: _OptArr, conv_state: _OptArr, kernel_size: int, return_state: bool
) -> tuple[jax.Array, jax.Array, jax.Array, _OptArr]:
  """Builds context, windows, and optional decode state retaining only the trailing contiguous run
  of the final non-zero segment (zero-filling breaks/zero gaps, keeping all-zero conv_state);
  conv_state holds history for one active decode segment matching segment_ids[:, :1].
  """
  b, t, c = x_hi.shape
  if segment_ids is not None and segment_ids.shape != (b, t):
    raise ValueError(f"segment_ids shape {segment_ids.shape} must match (batch, seq_len)=({b}, {t}).")
  hist = kernel_size - 1
  if conv_state is not None and conv_state.shape != (b, hist, c):
    raise ValueError(f"conv_state shape {conv_state.shape} must match ({b}, {hist}, {c}).")

  x_masked = x_hi if segment_ids is None else jnp.where((segment_ids != 0)[:, :, None], x_hi, 0.0)
  prefix = jnp.zeros((b, hist, c), x_hi.dtype) if conv_state is None else conv_state.astype(x_hi.dtype)
  x_padded = jnp.concatenate([prefix, x_masked], axis=1)
  cur_seg = jnp.ones((b, t), jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
  has_cs = conv_state is not None and t > 0
  seg_prefix = jnp.broadcast_to(cur_seg[:, :1], (b, hist)) if has_cs else jnp.zeros((b, hist), jnp.int32)
  seg_win = jnp.concatenate([seg_prefix, cur_seg], axis=1)

  nxt_s = None
  if return_state:
    if hist == 0:
      nxt_s = jnp.zeros((b, 0, c), dtype=x_hi.dtype)
    elif segment_ids is None:
      nxt_s = x_padded[:, -hist:, :]
    elif t == 0:
      nxt_s = prefix
    else:
      valid = cur_seg != 0
      has_valid = jnp.any(valid, axis=1)
      pos = jnp.arange(t, dtype=jnp.int32)[None, :]
      last_idx = jnp.max(jnp.where(valid, pos, -1), axis=1)
      last_seg = jnp.take_along_axis(cur_seg, jnp.maximum(last_idx, 0)[:, None], axis=1)[:, 0]
      is_break = (pos <= last_idx[:, None]) & (cur_seg != last_seg[:, None])
      last_break = jnp.max(jnp.where(is_break, pos, -1), axis=1)
      run_len = jnp.where(has_valid, last_idx - last_break, 0)
      no_break = last_break < 0
      offsets = jnp.arange(hist, 0, -1, dtype=jnp.int32)[None, :]
      src_x_idx = jnp.clip(last_idx[:, None] - (offsets - 1), 0, t - 1)
      fx = jnp.take_along_axis(x_masked, src_x_idx[:, :, None], axis=1)
      src_p_idx = jnp.minimum(jnp.arange(hist, dtype=jnp.int32)[None, :] + run_len[:, None], hist - 1)
      fp = jnp.take_along_axis(prefix, src_p_idx[:, :, None], axis=1)
      use_x = offsets <= run_len[:, None]
      use_p = (~use_x) & no_break[:, None]
      built = jnp.where(use_x[:, :, None], fx, jnp.where(use_p[:, :, None], fp, 0.0))
      nxt_s = jnp.where(has_valid[:, None, None], built, prefix)
  return x_padded, seg_win, cur_seg, nxt_s


class Inkling2StaticShortConvolution(nnx.Module):
  """Depthwise causal short convolution with strict-FP32 kernel `[K, C]` (oldest -> current)."""

  def __init__(
      self,
      channels: int,
      kernel_size: int = 4,
      channel_sharding_axis: str = "conv_channels",
      *,
      param_dtype: _DType = jnp.float32,
      sharding: _Shard = None,
      rngs: nnx.Rngs,
  ):
    self.kernel_size = kernel_size
    s = sharding or DefaultSharding()
    # Index 0 holds `t - (K - 1)` and index `K - 1` holds current token `t`, matching `causal_conv1d_from_window`.
    init_val = nnx.initializers.lecun_normal()(rngs.params(), (kernel_size, channels), param_dtype)
    self.conv1d_kernel = nnx.Param(init_val, **param_metadata(s, "conv1d_kernel", (None, channel_sharding_axis)))

  def __call__(
      self, x: jax.Array, *, segment_ids: _OptArr = None, conv_state: _OptArr = None, return_state: bool = False
  ) -> jax.Array | tuple[jax.Array, jax.Array]:
    prec = jnp.result_type(x.dtype, jnp.float32)
    x_hi = x.astype(prec)
    xp, sw, cs, ns = _prepare_conv_inputs(x_hi, segment_ids, conv_state, self.kernel_size, return_state)
    conv_hi = m3_kernels.causal_conv1d_from_window(xp, self.conv1d_kernel[...].astype(prec), sw, cs, prec)
    out = ((conv_hi + x_hi) / math.sqrt(self.kernel_size + 1)).astype(x.dtype)
    return (out, ns) if return_state else out


def _proj(in_f: int, out_f: int, s: Sharding, name: str, dt: _DType, *, rngs: nnx.Rngs, axes=(None, None)) -> nnx.Linear:
  """Builds a bias-free Linear layer with conditional Precision.HIGHEST for non-bfloat16 weights."""
  prec = jax.lax.Precision.HIGHEST if jnp.dtype(dt) != jnp.bfloat16 else None
  meta = param_metadata(s, name, axes)
  return nnx.Linear(in_f, out_f, use_bias=False, param_dtype=dt, precision=prec, kernel_metadata=meta, rngs=rngs)


class Inkling2DynamicShortConvolution(nnx.Module):
  """Causal depthwise short convolution combining static `[K, C]` and per-token head-shared taps."""

  def __init__(
      self,
      channels: int,
      input_size: int,
      num_heads: int,
      kernel_size: int = 4,
      *,
      param_dtype: _DType = jnp.bfloat16,
      sharding: _Shard = None,
      rngs: nnx.Rngs,
  ):
    if channels % num_heads != 0:
      raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads}).")
    self.channels, self.num_heads = channels, num_heads
    self.head_dim, self.kernel_size = channels // num_heads, kernel_size
    s = sharding or DefaultSharding()
    # Index 0 holds lag 0 (current token `t`), opposite to static short convolution.
    sw_meta = param_metadata(s, "static_weight", (None, "kv_heads"))
    self.static_weight = nnx.Param(jnp.zeros((kernel_size, channels), dtype=param_dtype), **sw_meta)
    w_ax = ("embed", "kv_heads")
    self.weight_proj = _proj(input_size, num_heads * kernel_size, s, "weight_proj", param_dtype, rngs=rngs, axes=w_ax)

  def __call__(
      self,
      x: jax.Array,
      dynamic_input: jax.Array,
      *,
      segment_ids: _OptArr = None,
      conv_state: _OptArr = None,
      return_state: bool = False,
  ) -> jax.Array | tuple[jax.Array, jax.Array]:
    b, t, _ = x.shape
    prec = jnp.result_type(x.dtype, jnp.float32)
    dyn_w = self.weight_proj(dynamic_input).astype(prec).reshape(b, t, self.num_heads, 1, self.kernel_size)
    static_w = self.static_weight[...].astype(prec).T.reshape(1, 1, self.num_heads, self.head_dim, self.kernel_size)
    weights = static_w + dyn_w

    x_hi = x.astype(prec)
    xp, sw, cs, ns = _prepare_conv_inputs(x_hi, segment_ids, conv_state, self.kernel_size, return_state)
    run_valid, taps_rev = cs != 0, []
    for k in range(self.kernel_size - 1, -1, -1):
      if k < self.kernel_size - 1:
        run_valid = run_valid & (sw[:, k : k + t] == cs)
      taps_rev.append(jnp.where(run_valid[:, :, None], xp[:, k : k + t, :], 0.0))
    # `taps_rev` is ordered from lag 0 (k = K - 1) to lag K - 1 (k = 0), matching `static_weight` and `weight_proj`.
    windows_lag = jnp.stack(taps_rev, axis=-1).reshape(b, t, self.num_heads, self.head_dim, self.kernel_size)
    conv_hi = jnp.sum(windows_lag * weights, axis=-1).reshape(b, t, self.channels)
    out = ((conv_hi + x_hi) / math.sqrt(2 * self.kernel_size + 1)).astype(x.dtype)
    return (out, ns) if return_state else out


def _normalized_value_attn_res(
    query: jax.Array, block_states: jax.Array, partial_state: jax.Array, eps: float
) -> jax.Array:
  """Attends over RMS-normalized `[block_states, partial_state]` used as both keys and values."""
  prec = jnp.result_type(block_states.dtype, partial_state.dtype, query.dtype, jnp.float32)
  stacked = jnp.concatenate([block_states.astype(prec), partial_state.astype(prec)[..., None, :]], axis=-2)
  normed = unweighted_rms_norm(stacked, eps)
  q_hi = query.astype(prec)
  logits = jnp.einsum("qd,btsd->btqs", q_hi, normed, precision=jax.lax.Precision.HIGHEST) * (stacked.shape[-1] ** -0.5)
  probs = jax.nn.softmax(logits, axis=-1)
  return jnp.einsum("btqs,btsd->btqd", probs, normed, precision=jax.lax.Precision.HIGHEST)


class Inkling2BlockAttentionResidual(nnx.Module):
  """Normalized-value block attention residual read site (1 query for sliding/MLP, 3 for global Q/K/V)."""

  def __init__(
      self,
      hidden_size: int,
      num_queries: int = 1,
      eps: float = 1e-6,
      *,
      param_dtype: _DType = jnp.float32,
      sharding: _Shard = None,
      rngs=None,
  ):
    del rngs
    if num_queries < 1:
      raise ValueError(f"num_queries must be >= 1; got {num_queries}.")
    self.hidden_size, self.num_queries, self.eps = hidden_size, num_queries, eps
    shape = (hidden_size,) if num_queries == 1 else (num_queries, hidden_size)
    axes = (None,) if num_queries == 1 else (None, None)
    q_meta = param_metadata(sharding or DefaultSharding(), "query", axes)
    self.query = nnx.Param(jnp.zeros(shape, dtype=param_dtype), **q_meta)

  def __call__(self, block_states: jax.Array, partial_state: jax.Array) -> jax.Array:
    q = self.query[...].reshape(self.num_queries, self.hidden_size)
    out = _normalized_value_attn_res(q, block_states, partial_state, self.eps)
    return out[..., 0, :] if self.num_queries == 1 else out


class Inkling2MessageAttentionResidual(nnx.Module):
  """Cross-pass message reader returning `(q, k, v, mlp)` messages for one looped decoder layer."""

  def __init__(
      self,
      num_loop_layers: int,
      hidden_size: int,
      eps: float = 1e-6,
      *,
      param_dtype: _DType = jnp.float32,
      sharding: _Shard = None,
      rngs=None,
  ):
    del rngs
    self.eps = eps
    q_meta = param_metadata(sharding or DefaultSharding(), "query", (None, None, None))
    self.query = nnx.Param(jnp.zeros((num_loop_layers, 4, hidden_size), dtype=param_dtype), **q_meta)

  def __call__(self, prev_block_states: jax.Array, prev_hidden_states: jax.Array, loop_layer_idx: int) -> jax.Array:
    return _normalized_value_attn_res(self.query[...][loop_layer_idx], prev_block_states, prev_hidden_states, self.eps)


class Inkling2MessageGate(nnx.Module):
  """Low-rank tanh gate mixing hidden states and a cross-pass message in float32."""

  def __init__(
      self,
      hidden_size: int,
      gate_rank: int = 64,
      eps: float = 1e-6,
      *,
      param_dtype: _DType = jnp.bfloat16,
      gate_param_dtype: _DType = jnp.float32,
      sharding: _Shard = None,
      rngs: nnx.Rngs,
  ):
    self.eps = eps
    s = sharding or DefaultSharding()
    self.down_proj = _proj(2 * hidden_size, gate_rank, s, "down_proj", param_dtype, rngs=rngs)
    self.forget_gate_proj = _proj(gate_rank, hidden_size, s, "forget_gate_proj", gate_param_dtype, rngs=rngs)
    self.message_gate_proj = _proj(gate_rank, hidden_size, s, "message_gate_proj", gate_param_dtype, rngs=rngs)

  def __call__(self, hidden_states: jax.Array, message: jax.Array) -> jax.Array:
    prec = jnp.result_type(hidden_states.dtype, message.dtype, jnp.float32)
    h_hi, m_hi = hidden_states.astype(prec), message.astype(prec)
    cat = jnp.concatenate([unweighted_rms_norm(h_hi, self.eps), unweighted_rms_norm(m_hi, self.eps)], axis=-1)
    u = self.down_proj(cat.astype(self.down_proj.kernel[...].dtype)).astype(prec)
    forget = jnp.tanh(self.forget_gate_proj(u))
    gain = jnp.tanh(self.message_gate_proj(u))
    return (1.0 - forget) * h_hi + gain * m_hi
