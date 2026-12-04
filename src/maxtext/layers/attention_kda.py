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

"""Kimi Delta Attention (KDA) Linear Attention Layer.

This module implements the Kimi Delta Attention (KDA) mechanism for Kimi-K3 models.
KDA is a linear attention architecture with data-dependent channel-wise decay,
causal short convolutions, chunked WY representations for parallel training/prefill,
and autoregressive recurrent state updating for single-step decoding.

Key operations:
1. 3 separate 1D causal depthwise convolutions on Q, K, V with kernel_size=4 and SiLU activation.
2. Data-dependent channel decay (log space, computed in fp32; see `kda_gate`):
   g_raw = W_{f_b}(W_{f_a} x)  (hidden_size -> head_dim -> projection_size)
   g = gate_lower_bound * sigmoid(exp(A_log) * (g_raw + dt_bias))   if gate_lower_bound is set
   g = -exp(A_log) * softplus(g_raw + dt_bias)                       otherwise
3. Step size beta:
   beta = sigmoid(W_b x)  (hidden_size -> num_heads)
4. L2-norm on Q, K along head dimension D, scaled by 1/sqrt(D) on Q.
5. Chunked WY scan (jax_chunk_kimi_delta_rule) for parallel chunked solve and inter-chunk scan, or
   the tokamax KDA kernel (tokamax_kimi_delta_rule; `kda_kernel='tokamax'`), which fuses steps 2 and 4.
6. Autoregressive recurrent step (jax_ar_kimi_delta_rule) for single-token decode.
7. Output gated RMSNorm:
   y = W_o(RMSNorm(o) * sigmoid(W_g x))
"""

import functools
import math
from typing import Optional, Tuple

from flax import nnx
import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import Mesh

from maxtext.common.common_types import (
    Array,
    Config,
    DType,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_TRAIN,
    ShardMode,
)
from maxtext.layers.initializers import nd_dense_init, NdInitializer
from maxtext.layers.linears import DenseGeneral
from maxtext.layers.normalizations import RMSNorm, l2norm
from maxtext.utils.sharding import (
    get_logical_axis_rules,
    logical_to_mesh_axes,
    remove_incompatible_mesh_axes_from_partition_spec,
)


# ==============================================================================
# 1D Causal Depthwise Short Convolution
# ==============================================================================
class ShortConvolution(nnx.Module):
  """1D Causal Depthwise Convolution module.

  Like `fla.modules.ShortConvolution`, the conv and activation are computed in float32 (the
  released checkpoint stores the conv weights in F32) and the result is cast back to `dtype`.
  """

  def __init__(
      self,
      hidden_size: int,
      kernel_size: int = 4,
      activation: str = "silu",
      dtype: DType = jnp.float32,
      weight_dtype: DType = jnp.float32,
      kernel_init: nnx.initializers.Initializer = nnx.initializers.lecun_normal(),
      kernel_axes: tuple[None | str, ...] = (),
      *,
      rngs: Optional[nnx.Rngs] = None,
  ):
    """Initializes ShortConvolution.

    Args:
      hidden_size: Number of feature channels.
      kernel_size: 1D convolution window size (default: 4).
      activation: Activation function name applied after conv ('silu' or 'none').
      dtype: Output (and returned cache) dtype; the conv itself is computed in float32.
      weight_dtype: Weight parameter dtype.
      kernel_init: Kernel weight initializer.
      kernel_axes: Logical partition axes for kernel sharding.
      rngs: Flax NNX random number generators.
    """
    self.hidden_size = hidden_size
    self.kernel_size = kernel_size
    self.activation = activation
    self.dtype = dtype
    self.weight_dtype = weight_dtype
    self.kernel_axes = kernel_axes

    # Kernel shape in MaxText/JAX: [kernel_size, 1, hidden_size]
    # Corresponding PyTorch shape in HF: [hidden_size, 1, kernel_size]
    if rngs is not None:
      kernel_val = kernel_init(rngs.params(), (kernel_size, 1, hidden_size), weight_dtype)
    else:
      kernel_val = jnp.zeros((kernel_size, 1, hidden_size), dtype=weight_dtype)

    self.kernel = nnx.Param(kernel_val, out_sharding=kernel_axes)

  def __call__(
      self,
      x: Array,
      cache: Optional[Array] = None,
      output_final_state: bool = False,
      valid_mask: Optional[Array] = None,
  ) -> Tuple[Array, Optional[Array]]:
    """Applies causal depthwise 1D convolution.

    Args:
      x: Input tensor of shape [batch_size, seq_len, hidden_size].
      cache: Optional convolution history cache of shape [batch_size, kernel_size - 1, hidden_size].
      output_final_state: Whether to return updated cache state.
      valid_mask: Optional bool [batch_size, seq_len], False on padding. Padding inputs are zeroed and
        the returned cache holds the `kernel_size - 1` inputs ending at the last valid position, so
        right padding never enters the cache. Padding must be trailing (valid tokens form a prefix).

    Returns:
      Tuple of (convolved_output, next_cache_state).
    """
    _, _, c = x.shape
    k = self.kernel_size
    f32 = jnp.float32
    kernel = self.kernel.get_value().astype(f32)

    x = x.astype(f32)
    if valid_mask is not None:
      x = jnp.where(valid_mask[..., None], x, 0.0)
    if cache is not None:
      x_cat = jnp.concatenate([cache.astype(f32), x], axis=1)
    else:
      x_cat = jnp.pad(x, ((0, 0), (k - 1, 0), (0, 0)))

    # Compute depthwise 1D convolution
    out = lax.conv_general_dilated(
        lhs=x_cat,
        rhs=kernel,
        window_strides=(1,),
        padding="VALID",
        dimension_numbers=("NWC", "WIO", "NWC"),
        feature_group_count=c,
    )

    if self.activation == "silu":
      out = jax.nn.silu(out)

    final_state = None
    if output_final_state:
      if valid_mask is None:
        final_state = x_cat[:, -(k - 1) :, :]
      else:
        # x_cat[t + k - 1] is input position t, so the window ending at the last valid position
        # `last` is x_cat[last + 1 : last + k]; with no valid token (last = -1) it is the old cache.
        positions = jnp.arange(valid_mask.shape[1])
        last = jnp.max(jnp.where(valid_mask, positions[None, :], -1), axis=1)  # [B]
        idx = last[:, None] + 1 + jnp.arange(k - 1)[None, :]  # [B, k - 1]
        final_state = jnp.take_along_axis(x_cat, idx[..., None], axis=1)
      final_state = final_state.astype(self.dtype)

    return out.astype(self.dtype), final_state


# ==============================================================================
# KDA Decay Gate
# ==============================================================================
def kda_gate(
    g_raw: Array,
    a_log: Array,
    dt_bias: Array,
    lower_bound: Optional[float],
) -> Array:
  """Per-channel log-space KDA decay `g` (fp32), matching `fla`'s in-kernel gate.

  With a lower bound (Kimi-K3 ships `gate_lower_bound=-5.0`) `fla` switches the activation
  to a bounded sigmoid; it is NOT the softplus gate clamped at the bound:
      g = lower_bound * sigmoid(exp(A_log) * (g_raw + dt_bias))      in [lower_bound, 0)
  Without one it is the original Mamba-style gate:
      g = -exp(A_log) * softplus(g_raw + dt_bias)
  See `fla/ops/kda/gate.py` (`naive_kda_lowerbound_gate`, kernel `USE_LOWER_BOUND` branch).
  Like the `fla` kernel, the gate is computed in fp32 regardless of the activation dtype.

  Args:
    g_raw: Raw gate projection `[..., num_heads, head_dim]`.
    a_log: Per-head log rate `[num_heads]`.
    dt_bias: Per-channel bias `[num_heads * head_dim]`.
    lower_bound: Gate lower bound (negative), or None for the softplus gate.

  Returns:
    fp32 log-decay of the same shape as `g_raw`.
  """
  num_heads, head_dim = g_raw.shape[-2:]
  x = g_raw.astype(jnp.float32) + dt_bias.astype(jnp.float32).reshape(num_heads, head_dim)
  rate = jnp.exp(a_log.astype(jnp.float32)).reshape(num_heads, 1)
  if lower_bound is not None:
    return lower_bound * jax.nn.sigmoid(rate * x)
  return -rate * jax.nn.softplus(x)


# ==============================================================================
# Chunked WY Linear Attention Scan for KDA
# ==============================================================================
def jax_chunk_kimi_delta_rule(
    query: Array,
    key: Array,
    value: Array,
    g: Array,
    beta: Array,
    chunk_size: int = 64,
    initial_state: Optional[Array] = None,
    compute_dtype: DType = jnp.float32,
) -> Tuple[Array, Optional[Array]]:
  """Reference (pure-JAX) chunked WY implementation of Kimi Delta Attention (KDA).

  Handles intra-chunk DPLR / WY solver and inter-chunk state recurrence with
  per-channel decay vector g in R^{H x D}.

  Note: every chunk's intra-chunk work (the `[B, H, C, C, D]` relative-decay terms, the WY solve
  and the chunk output) runs inside one `jax.checkpoint`-ed `lax.scan` step, so peak memory is
  `O(B * H * C^2 * D)` independent of the sequence length; the backward pass recomputes a chunk's
  intermediates instead of saving them for all `T / C` chunks. There is no segment-id (packing)
  support: the state is carried across the whole sequence (zero `g` / `beta` on padding positions
  to leave the state untouched there, as `KimiDeltaAttention` does for `decoder_segment_ids == 0`).

  Args:
    query: Query tensor [batch_size, seq_len, num_heads, head_dim].
    key: Key tensor [batch_size, seq_len, num_heads, head_dim].
    value: Value tensor [batch_size, seq_len, num_heads, v_dim].
    g: Channel decay tensor in log space [batch_size, seq_len, num_heads, head_dim].
    beta: Step size tensor [batch_size, seq_len, num_heads].
    chunk_size: Block chunk size for WY representation (default: 64).
    initial_state: Optional initial recurrent state [batch_size, num_heads, head_dim, v_dim].
    compute_dtype: Precision of q/k/v. The decay `g`, its cumsum, `beta`, the WY solve and the
      recurrent state are always float32: in bf16 the cumsum of a 64-token chunk at the gate's
      lower bound (~-320) has a spacing of 2.0, so `g_cumsum[i] - g_cumsum[j]` cancels badly.

  Returns:
    Tuple of (attn_output, final_recurrent_state); the state is float32.
  """
  initial_dtype = query.dtype
  b, seq_len, h, d = key.shape
  v_dim = value.shape[-1]
  prec = lax.Precision.HIGHEST
  f32 = jnp.float32

  query = query.astype(compute_dtype)
  key = key.astype(compute_dtype)
  value = value.astype(compute_dtype)
  g = g.astype(f32)
  beta = beta.astype(f32)

  # Sequence padding to multiple of chunk_size
  pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
  if pad_len > 0:

    def pad_fn(x, val=0.0):
      return jnp.pad(x, ((0, 0), (0, pad_len)) + ((0, 0),) * (x.ndim - 2), constant_values=val)

    query = pad_fn(query)
    key = pad_fn(key)
    value = pad_fn(value)
    g = pad_fn(g, val=0.0)
    beta = pad_fn(beta)

  total_len = query.shape[1]
  num_chunks = total_len // chunk_size

  # Reshape to (num_chunks, batch, num_heads, chunk_size, dim): the scan runs over the chunk axis.
  def to_chunk_vec(x):
    return x.reshape(b, num_chunks, chunk_size, h, -1).transpose(1, 0, 3, 2, 4)

  def to_chunk_scl(x):
    return x.reshape(b, num_chunks, chunk_size, h).transpose(1, 0, 3, 2)

  xs = (
      to_chunk_vec(query),  # [N, B, H, C, D]
      to_chunk_vec(key),  # [N, B, H, C, D]
      to_chunk_vec(value),  # [N, B, H, C, V]
      to_chunk_vec(g),  # [N, B, H, C, D]
      to_chunk_scl(beta),  # [N, B, H, C]
  )

  if initial_state is None:
    h_init = jnp.zeros((b, h, d, v_dim), dtype=f32)
  else:
    h_init = initial_state.astype(f32)

  identity = jnp.eye(chunk_size, dtype=f32)
  # Strictly-lower (WY system) and lower-incl.-diagonal (chunk output) masks, broadcast over [B, H, ., ., D].
  strict_mask_b = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=-1)[None, None, :, :, None]
  causal_mask_b = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=0)[None, None, :, :, None]

  def masked_exp_diff(g_cumsum_i, mask_b):
    """exp(g_cumsum[i] - g_cumsum[j]) on `mask_b`, else 0: [B, H, C, C, D]."""
    g_diff = g_cumsum_i[:, :, :, None, :] - g_cumsum_i[:, :, None, :, :]
    # Mask before exp(): g_diff > 0 above the diagonal can overflow to inf, and even though the outer
    # `where` discards it in the forward pass, its gradient there is 0 * inf = NaN.
    return jnp.where(mask_b, jnp.exp(jnp.where(mask_b, g_diff, 0.0)), 0.0)

  # Rematerialized per chunk: without the checkpoint, the scan would save every chunk's
  # [B, H, C, C, D] intermediates for the backward pass, i.e. O(T * C * H * D) memory again.
  @jax.checkpoint
  def scan_body(h_prev, args):
    q_i, k_i, v_i, g_i, beta_i = args  # [B, H, C, D/V], beta_i [B, H, C]

    # =======================================================================
    # Intra-chunk WY representation (with stable relative decay)
    # =======================================================================
    g_cumsum = jnp.cumsum(g_i, axis=2)  # [B, H, C, D]

    # S_mat intra-chunk decay: g_diff[i, j] = g_cumsum[i] - g_cumsum[j] <= 0 for i > j
    exp_g_diff = masked_exp_diff(g_cumsum, strict_mask_b)  # [B, H, C, C, D]
    kk = k_i[:, :, :, None, :] * k_i[:, :, None, :, :]  # [B, H, C, C, D]
    s_mat = beta_i[..., None] * jnp.sum(kk * exp_g_diff, axis=-1)  # [B, H, C, C]

    identity_broadcasted = jnp.broadcast_to(identity, s_mat.shape)
    a_mat = jax.scipy.linalg.solve_triangular(identity + s_mat, identity_broadcasted, lower=True, unit_diagonal=True)

    # WY factors
    v_beta = beta_i[..., None] * v_i  # [B, H, C, V]
    u_i = jnp.matmul(a_mat, v_beta, precision=prec)  # [B, H, C, V]
    k_beta_decay = beta_i[..., None] * k_i * jnp.exp(g_cumsum)  # [B, H, C, D]
    w_i = jnp.matmul(a_mat, k_beta_decay, precision=prec)  # [B, H, C, D]

    # =======================================================================
    # Inter-chunk recurrence
    # =======================================================================
    # Inter-chunk carry subtraction
    v_prime_carry = jnp.matmul(w_i, h_prev, precision=prec)
    v_new = u_i - v_prime_carry  # [B, H, C, V]

    # Inter-chunk output
    q_decay_i = q_i * jnp.exp(g_cumsum)  # [B, H, C, D]
    attn_inter = jnp.matmul(q_decay_i, h_prev, precision=prec)  # [B, H, C, V]

    # Intra-chunk output
    exp_g_diff_i = masked_exp_diff(g_cumsum, causal_mask_b)  # [B, H, C, C, D]
    qk = q_i[:, :, :, None, :] * k_i[:, :, None, :, :]  # [B, H, C, C, D]
    attn_intra = jnp.sum(qk * exp_g_diff_i, axis=-1)  # [B, H, C, C]

    o_i = attn_inter + jnp.matmul(attn_intra, v_new, precision=prec)  # [B, H, C, V]

    # Recurrent state update to chunk boundary
    g_last = g_cumsum[..., -1, :]  # [B, H, D]
    h_decayed = jnp.exp(g_last[..., :, None]) * h_prev  # [B, H, D, V]
    k_end = k_i * jnp.exp(g_last[..., None, :] - g_cumsum)  # [B, H, C, D]
    h_new = h_decayed + jnp.matmul(k_end.swapaxes(-1, -2), v_new, precision=prec)  # [B, H, D, V]

    return h_new, o_i

  final_h, o_chunks = lax.scan(scan_body, h_init, xs)

  # Reshape chunks back to [B, T_padded, H, V]
  o = o_chunks.transpose(1, 0, 3, 2, 4).reshape(b, total_len, h, v_dim)

  if pad_len > 0:
    o = o[:, :seq_len, :, :]

  return o.astype(initial_dtype), final_h


# ==============================================================================
# Factored small-chunk KDA (matmul-only intra-chunk terms)
# ==============================================================================
# Largest |exponent| the factored decay may reach: exp(+-85) is ~1e+-37, inside the float32 normal range.
_FACTORED_KDA_MAX_LOG_DECAY = 85.0


def _unit_lower_triangular_inverse(l_strict: Array, precision) -> Array:
  """Exact `(I + L)^-1` for strictly-lower `L` `[..., C, C]` (C a power of two) by block doubling.

  Uses `inv([[A, 0], [X, D]]) = [[A^-1, 0], [-D^-1 X A^-1, D^-1]]`, doubling the block size from 1 to C:
  `2 * log2(C)` batched matmuls and no triangular solve. Unlike the Neumann product
  `(I - L)(I + L^2)(I + L^4)...`, it never forms high powers of `L`, whose entries grow
  combinatorially (and then cancel) when consecutive keys are strongly correlated.
  """
  c = l_strict.shape[-1]
  idx = jnp.arange(c)
  inv = jnp.broadcast_to(jnp.eye(c, dtype=l_strict.dtype), l_strict.shape)
  m = 1
  while m < c:
    same_block = (idx[:, None] // (2 * m)) == (idx[None, :] // (2 * m))
    lower_left = same_block & ((idx[:, None] % (2 * m)) >= m) & ((idx[None, :] % (2 * m)) < m)
    update = jnp.matmul(jnp.matmul(inv, l_strict, precision=precision), inv, precision=precision)
    inv = inv - jnp.where(lower_left, update, 0.0)
    m *= 2
  return inv


def jax_factored_chunk_kimi_delta_rule(
    query: Array,
    key: Array,
    value: Array,
    g: Array,
    beta: Array,
    chunk_size: int = 16,
    initial_state: Optional[Array] = None,
    *,
    g_lower_bound: float,
) -> Tuple[Array, Array]:
  """Chunked KDA whose intra-chunk terms are plain matmuls, computed for all chunks in parallel.

  `jax_chunk_kimi_delta_rule` builds the per-channel relative decays `exp(G_i - G_j)` as
  `[B, H, C, C, D]` tensors inside its scan. Here they are factored around the chunk midpoint `r`:

      sum_d a_i[d] b_j[d] exp(G_i[d] - G_j[d]) = (a_i * exp(G_i - G_r)) . (b_j * exp(G_r - G_j))

  so the WY system and the intra-chunk attention are `[C, D] x [D, C]` matmuls. The factors reach
  `exp(|g_lower_bound| * C / 2)`, which is only representable for a bounded gate and a small chunk
  (checked below); every product on or below the diagonal is still <= 1 in magnitude and is formed
  from factors of full relative precision. All intra-chunk work (including the WY inverse) is
  batched over the chunk axis; only the `[B, H, D, V]` state recurrence runs in a `lax.scan`, over
  `T / C` steps. Autodiff of that scan saves one state per chunk (`T / C` states, not `T`).

  There is no segment-id support, as in `jax_chunk_kimi_delta_rule`: zero `key` (or `beta`) and `g`
  on padding positions to leave the state untouched there.

  Args:
    query: `[B, T, H, D]`, already L2-normalized and scaled.
    key: `[B, T, H, D]`, already L2-normalized.
    value: `[B, T, H, V]`.
    g: Per-channel log decay `[B, T, H, D]`, in `[g_lower_bound, 0]`.
    beta: Step size `[B, T, H]`.
    chunk_size: Chunk length (power of two).
    initial_state: Optional recurrent state `[B, H, D, V]`.
    g_lower_bound: Lower bound of `g` (negative), e.g. the bounded-sigmoid gate's `lower_bound`.

  Returns:
    Tuple of (output `[B, T, H, V]`, final state `[B, H, D, V]`), both float32.
  """
  c = chunk_size
  if c < 2 or c & (c - 1):
    raise ValueError(f"chunk_size must be a power of two >= 2, got {c}.")
  if g_lower_bound is None or not g_lower_bound < 0:
    raise ValueError("The factored KDA kernel needs a bounded gate (negative g_lower_bound).")
  if abs(g_lower_bound) * (c // 2) > _FACTORED_KDA_MAX_LOG_DECAY:
    raise ValueError(
        f"chunk_size={c} with g_lower_bound={g_lower_bound} needs exp(+-{abs(g_lower_bound) * (c // 2)}), outside"
        f" the float32 range of the factored decay (limit {_FACTORED_KDA_MAX_LOG_DECAY}); use a smaller chunk."
    )
  prec = lax.Precision.HIGHEST
  f32 = jnp.float32
  b, seq_len, h, d = key.shape
  v_dim = value.shape[-1]
  query, key, value, g, beta = (x.astype(f32) for x in (query, key, value, g, beta))

  pad_len = (-seq_len) % c
  if pad_len:

    def pad_fn(x):
      return jnp.pad(x, ((0, 0), (0, pad_len)) + ((0, 0),) * (x.ndim - 2))

    query, key, value, g, beta = pad_fn(query), pad_fn(key), pad_fn(value), pad_fn(g), pad_fn(beta)
  num_chunks = (seq_len + pad_len) // c

  def to_chunks(x):  # [B, T, H, X] -> [B, H, N, C, X]
    return x.reshape(b, num_chunks, c, h, -1).transpose(0, 3, 1, 2, 4)

  q, k, v, g = to_chunks(query), to_chunks(key), to_chunks(value), to_chunks(g)
  beta = to_chunks(beta[..., None])  # [B, H, N, C, 1]

  g_cumsum = jnp.cumsum(g, axis=3)  # [B, H, N, C, D], <= 0
  g_ref = g_cumsum[..., c // 2 - 1 : c // 2, :]  # chunk midpoint: |g_cumsum - g_ref| <= |g_lower_bound| * C / 2
  row_decay = jnp.exp(g_cumsum - g_ref)
  col_decay = jnp.exp(g_ref - g_cumsum)
  decay = jnp.exp(g_cumsum)  # decay from the chunk start, <= 1

  # Entries above the diagonal can overflow (their factors both exceed 1); they are masked, and the masked
  # entries get a zero cotangent, so neither the forward nor the backward pass sees them.
  k_col_t = (k * col_decay).swapaxes(-1, -2)  # [B, H, N, D, C]
  strict_mask = jnp.tril(jnp.ones((c, c), dtype=bool), k=-1)
  causal_mask = jnp.tril(jnp.ones((c, c), dtype=bool), k=0)
  kk = jnp.where(strict_mask, jnp.matmul(k * row_decay, k_col_t, precision=prec), 0.0)  # [B, H, N, C, C]
  qk = jnp.where(causal_mask, jnp.matmul(q * row_decay, k_col_t, precision=prec), 0.0)

  # WY factors: u = u0 - w @ state are the per-token delta-rule writes of a chunk entered with `state`.
  a_mat = _unit_lower_triangular_inverse(beta * kk, prec)
  u0 = jnp.matmul(a_mat, beta * v, precision=prec)  # [B, H, N, C, V]
  w = jnp.matmul(a_mat, beta * k * decay, precision=prec)  # [B, H, N, C, D]

  q_decay = q * decay
  g_last = g_cumsum[..., -1:, :]  # [B, H, N, 1, D]
  k_end_t = (k * jnp.exp(g_last - g_cumsum)).swapaxes(-1, -2)  # [B, H, N, D, C]
  state_decay = jnp.exp(g_last).swapaxes(-1, -2)  # [B, H, N, D, 1]

  if initial_state is None:
    state = jnp.zeros((b, h, d, v_dim), dtype=f32)
  else:
    state = initial_state.astype(f32)

  def scan_body(state, xs):
    u0_i, w_i, q_decay_i, qk_i, k_end_t_i, state_decay_i = xs
    u = u0_i - jnp.matmul(w_i, state, precision=prec)  # [B, H, C, V]
    o_i = jnp.matmul(q_decay_i, state, precision=prec) + jnp.matmul(qk_i, u, precision=prec)
    state = state_decay_i * state + jnp.matmul(k_end_t_i, u, precision=prec)
    return state, o_i

  xs = tuple(jnp.moveaxis(x, 2, 0) for x in (u0, w, q_decay, qk, k_end_t, state_decay))
  final_state, o_chunks = lax.scan(scan_body, state, xs)  # o_chunks [N, B, H, C, V]
  o = o_chunks.transpose(1, 0, 3, 2, 4).reshape(b, num_chunks * c, h, v_dim)
  return o[:, :seq_len], final_state


# ==============================================================================
# tokamax KDA kernel
# ==============================================================================
TOKAMAX_KDA_CHUNK_SIZE = 64  # The only chunk size the tokamax KDA backends support.


def _tokamax_kda_op():
  """Returns the public `tokamax.ops.kimi_delta_attention`, or raises."""
  try:
    from tokamax import ops as tokamax_ops  # pylint: disable=import-outside-toplevel

    return tokamax_ops.kimi_delta_attention
  except (ImportError, AttributeError) as e:
    raise ImportError(
        "kda_kernel='tokamax' needs a tokamax build with `tokamax.ops.kimi_delta_attention` (tokamax>=0.0.17)."
    ) from e


def disable_tokamax_kda_input_checks() -> None:
  """Turns tokamax KDA's `checkify.debug_check` on `beta` into a no-op (process-wide, idempotent).

  Why: the check binds an effectful `check` primitive (an `ErrorEffect`) inside the op, and JAX
  partial eval never rematerializes effectful equations. Inside `jax.checkpoint` (per-layer
  remat) that makes the op's whole forward "always run, always saved": its `remat_opt`
  residuals (the f32 head-first q/k/v/gate, beta, output, ...) and its output become saved
  activations regardless of the remat policy, and under `lax.scan` they are stacked over
  iterations. Without the effect, `remat_opt` behaves as intended (nothing saved under
  save-nothing remat). The check is debug-only (it does nothing unless the computation is
  `checkify`-ed), and MaxText always feeds a sigmoid `beta`, which is in [0, 1].
  """
  from tokamax._src.ops.kda import base as tokamax_kda_base  # pylint: disable=import-outside-toplevel

  if not hasattr(tokamax_kda_base, "_validate_beta"):
    # Fail loudly: silently attaching an unused attribute would leave the effect in place and defeat remat.
    raise RuntimeError(
        "tokamax KDA no longer defines `_src.ops.kda.base._validate_beta`; update "
        "`disable_tokamax_kda_input_checks` or set kda_tokamax_remat_safe=False."
    )
  if not getattr(tokamax_kda_base, "_maxtext_input_checks_disabled", False):
    tokamax_kda_base._validate_beta = lambda beta: None  # pylint: disable=protected-access
    tokamax_kda_base._maxtext_input_checks_disabled = True  # pylint: disable=protected-access


def tokamax_kimi_delta_rule(
    query: Array,
    key: Array,
    value: Array,
    g_raw: Array,
    beta: Array,
    a_log: Array,
    dt_bias: Array,
    *,
    lower_bound: float,
    implementation: str = "auto",
    segment_ids: Optional[Array] = None,
    max_num_segments: Optional[int] = None,
    initial_state: Optional[Array] = None,
    output_final_state: bool = False,
    disable_input_checks: bool = False,
) -> Tuple[Array, Optional[Array]]:
  """KDA chunked core via `tokamax.ops.kimi_delta_attention`, in MaxText's `[B, T, H, D]` layout.

  Unlike `jax_chunk_kimi_delta_rule`, the gate activation and the q/k L2-norm (with the default
  1/sqrt(D) query scale) run inside the kernel, which also provides the custom VJP for them.

  Args:
    query: Raw (pre-L2-norm, unscaled) query `[B, T, H, K]`.
    key: Raw (pre-L2-norm) key `[B, T, H, K]`.
    value: Value `[B, T, H, V]`.
    g_raw: Raw gate projection `[B, T, H, K]` (activated in-kernel, see `kda_gate`).
    beta: Post-sigmoid step size `[B, T, H]`.
    a_log: Per-head log rate `[H]`.
    dt_bias: Per-channel gate bias `[H * K]`.
    lower_bound: Gate lower bound (required: the tokamax chunked kernels need the bounded gate).
    implementation: tokamax backend: "mosaic", "xla_chunked", "xla", or "auto" (Mosaic when
      available and supported on the device, else "xla_chunked").
    segment_ids: Optional 1-indexed packed-document ids `[B, T]` (0 = padding); the recurrent
      state resets at every document boundary.
    max_num_segments: Static upper bound on documents per row; required with `segment_ids`.
    initial_state: Optional recurrent state `[B, H, K, V]` (not supported with `segment_ids`).
    output_final_state: Whether to return the final state `[B, H, K, V]` (not supported with
      `segment_ids`).
    disable_input_checks: Call `disable_tokamax_kda_input_checks` first (keeps the op remat-friendly).

  Returns:
    Tuple of (output `[B, T, H, V]` in `value.dtype`, final state or None).
  """
  kimi_delta_attention = _tokamax_kda_op()
  if disable_input_checks:
    disable_tokamax_kda_input_checks()
  if lower_bound is None:
    raise ValueError("kda_kernel='tokamax' requires gate_lower_bound (the tokamax chunked kernels need it).")
  if segment_ids is not None and (initial_state is not None or output_final_state):
    raise NotImplementedError("tokamax KDA with segment_ids does not support initial/final recurrent state.")

  seq_len = query.shape[1]
  if segment_ids is None and seq_len % TOKAMAX_KDA_CHUNK_SIZE:
    # Fixed-length inputs must be chunk-aligned. Mark the whole row as one document instead: the
    # kernel pads it internally and padding never reaches the outputs or the final state.
    segment_ids = jnp.ones(query.shape[:2], dtype=jnp.int32)
    max_num_segments = 1
    if initial_state is not None or output_final_state:
      raise NotImplementedError(
          f"tokamax KDA with recurrent state needs seq_len % {TOKAMAX_KDA_CHUNK_SIZE} == 0, got {seq_len}."
      )

  def head_first(x):  # [B, T, H, ...] -> [H, B, T, ...]
    return jnp.moveaxis(x, 2, 0)

  state = None if initial_state is None else initial_state[:, None]  # [B, 1, H, K, V]
  call = functools.partial(
      kimi_delta_attention,
      head_first(query),
      head_first(key),
      head_first(value),
      head_first(g_raw),
      head_first(beta),
      a_log=a_log,
      delta_time_bias=dt_bias,
      initial_state=state,
      output_final_state=output_final_state,
      use_qk_l2norm=True,
      use_gate_in_kernel=True,
      segment_ids=segment_ids,
      lower_bound=lower_bound,
      max_num_segments=max_num_segments,
  )
  if implementation == "auto":
    # Mosaic when this tokamax build registers it (TPU v6+), else the pure-JAX chunked kernel. An unregistered
    # backend raises "Unknown implementation" before anything is traced.
    try:
      out, final_state = call(implementation=("mosaic", "xla_chunked"))
    except ValueError as e:
      if "Unknown implementation" not in str(e):
        raise
      out, final_state = call(implementation=("xla_chunked",))
  else:
    out, final_state = call(implementation=implementation)
  out = jnp.moveaxis(out, 0, 2).astype(value.dtype)  # [H, B, T, V] -> [B, T, H, V]
  return out, (None if final_state is None else final_state[:, 0])


# ==============================================================================
# Autoregressive Single-Step Decoding for KDA
# ==============================================================================
def jax_ar_kimi_delta_rule(
    query: Array,
    key: Array,
    value: Array,
    g: Array,
    beta: Array,
    initial_state: Optional[Array] = None,
    compute_dtype: DType = jnp.float32,
) -> Tuple[Array, Array]:
  """Single-token recurrent step for autoregressive decoding (seq_len == 1).

  Args:
    query: Query tensor [batch_size, 1, num_heads, head_dim] or [batch_size, num_heads, head_dim].
    key: Key tensor [batch_size, 1, num_heads, head_dim] or [batch_size, num_heads, head_dim].
    value: Value tensor [batch_size, 1, num_heads, v_dim] or [batch_size, num_heads, v_dim].
    g: Channel decay tensor [batch_size, 1, num_heads, head_dim] or [batch_size, num_heads, head_dim].
    beta: Step size tensor [batch_size, 1, num_heads] or [batch_size, num_heads].
    initial_state: Recurrent state tensor [batch_size, num_heads, head_dim, v_dim].
    compute_dtype: Precision of q/k/v; `g`, `beta` and the recurrent state are always float32.

  Returns:
    Tuple of (output, next_state); the state is float32.
  """
  initial_dtype = query.dtype
  has_seq_dim = query.ndim == 4

  if has_seq_dim:
    query = query.squeeze(1)
    key = key.squeeze(1)
    value = value.squeeze(1)
    g = g.squeeze(1)
    beta = beta.squeeze(1)

  b, h, d = key.shape
  v_dim = value.shape[-1]
  f32 = jnp.float32

  query = query.astype(compute_dtype)
  key = key.astype(compute_dtype)
  value = value.astype(compute_dtype)
  g = g.astype(f32)
  beta = beta.astype(f32)

  if initial_state is None:
    state = jnp.zeros((b, h, d, v_dim), dtype=f32)
  else:
    state = initial_state.astype(f32)

  prec = lax.Precision.HIGHEST
  alpha = jnp.exp(g)  # [B, H, D]
  k_alpha = key * alpha  # [B, H, D]

  # v_prime_carry = (k_alpha)^T @ state -> [B, H, V]
  v_prime_carry = jnp.einsum("bhi,bhiv->bhv", k_alpha, state, precision=prec)
  v_new = beta[..., None] * (value - v_prime_carry)  # [B, H, V]

  # Attention output
  q_alpha = query * alpha  # [B, H, D]
  attn_inter = jnp.einsum("bhi,bhiv->bhv", q_alpha, state, precision=prec)  # [B, H, V]
  attn_intra = jnp.sum(query * key, axis=-1, keepdims=True)  # [B, H, 1]
  core_out = attn_inter + attn_intra * v_new  # [B, H, V]

  # State update: diag(alpha) @ state + key \otimes v_new
  new_state = alpha[..., :, None] * state + jnp.einsum("bhi,bhv->bhiv", key, v_new, precision=prec)

  if has_seq_dim:
    core_out = core_out[:, None, :, :]

  return core_out.astype(initial_dtype), new_state


# ==============================================================================
# Top-Level Kimi Delta Attention (KDA) NNX Module
# ==============================================================================
class KimiDeltaAttention(nnx.Module):
  """Kimi Delta Attention (KDA) Linear Attention Module.

  The recurrent state is `[B, H, K, V]`; HF / fla (`transpose_state_layout=True`) store it as
  `[B, H, V, K]`, so swap the last two axes when exchanging state with them.

  Limitations:
    * No packed-sequence support: `decoder_segment_ids` is only used as a padding mask (0 =
      padding); every non-zero id is treated as one segment, so the short-conv history and the
      recurrent state are carried across document boundaries within a row.
    * Decode state is passed explicitly (`conv_state`, `recurrent_state`) and returned as a
      3-tuple; it is not wired into MaxText's KV-cache variables, so a caller that does not
      thread the state through starts every decode step from a zero state.
  """

  def __init__(
      self,
      config: Optional[Config] = None,
      hidden_size: int = 7168,
      num_heads: int = 96,
      head_dim: int = 128,
      conv_size: int = 4,
      chunk_size: int = 64,
      rms_norm_eps: float = 1e-5,
      gate_lower_bound: Optional[float] = -5.0,
      compute_dtype: DType = jnp.float32,
      dtype: DType = jnp.float32,
      weight_dtype: DType = jnp.float32,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "truncated_normal"),
      shard_mode: ShardMode = ShardMode.AUTO,
      matmul_precision: str = "default",
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
  ):
    """Initializes KimiDeltaAttention module.

    Args:
      config: Optional MaxText Config object. When given, it overrides every keyword below
        (`emb_dim`, `num_query_heads`, `head_dim`, `short_conv_kernel_size`, `kda_chunk_size`,
        `normalization_layer_epsilon`, `kda_gate_lower_bound`, `kda_compute_dtype`, `dtype`,
        `weight_dtype`, `shard_mode`, `matmul_precision`).
      hidden_size: Model hidden size (default: 7168).
      num_heads: Number of attention heads (default: 96).
      head_dim: Dimension per head (default: 128).
      conv_size: 1D convolution window size (default: 4).
      chunk_size: Chunk size for WY linear attention scan (default: 64).
      rms_norm_eps: Epsilon for output RMSNorm (default: 1e-5).
      gate_lower_bound: Lower bound of the bounded-sigmoid decay gate (default: -5.0);
        None selects the softplus gate. See `kda_gate`.
      compute_dtype: Precision of q/k/v in the KDA core (and of the q/k L2-norm). The decay
        gate, its cumsum, beta, the WY solve and the recurrent state are always float32, as
        in fla; the core output is cast back to `dtype`.
      dtype: Computation dtype.
      weight_dtype: Weights parameter dtype of the projections. `A_log`, `dt_bias`, the conv
        kernels and the `o_norm` scale are always float32 (as stored in the released checkpoint).
      kernel_init: Initializer for linear projection weights.
      shard_mode: Sharding mode (AUTO or EXPLICIT).
      matmul_precision: Matrix multiplication precision string.
      mesh: Device mesh; with `kda_kernel='tokamax'` the kernel runs under a `shard_map` over the
        batch and head axes of this mesh (None runs it unsharded).
      rngs: Flax NNX random number generators.
    """
    self.config = config
    self.mesh = mesh
    # tokamax KDA kernel options (config-only; see `kda_kernel` in configs/types.py).
    self.kda_kernel = getattr(config, "kda_kernel", "jax")
    self.kda_tokamax_implementation = getattr(config, "kda_tokamax_implementation", "auto")
    self.kda_max_num_segments = getattr(config, "kda_max_num_segments", 0)
    self.kda_tokamax_remat_safe = getattr(config, "kda_tokamax_remat_safe", True)
    if config is not None:
      self.hidden_size = config.emb_dim
      self.num_heads = config.num_query_heads
      self.head_dim = config.head_dim
      self.conv_size = config.short_conv_kernel_size
      self.chunk_size = config.kda_chunk_size
      self.rms_norm_eps = config.normalization_layer_epsilon
      self.gate_lower_bound = config.kda_gate_lower_bound
      self.compute_dtype = jnp.dtype(config.kda_compute_dtype)
      self.dtype = config.dtype
      self.weight_dtype = config.weight_dtype
      self.shard_mode = config.shard_mode
      self.matmul_precision = config.matmul_precision
    else:
      self.hidden_size = hidden_size
      self.num_heads = num_heads
      self.head_dim = head_dim
      self.conv_size = conv_size
      self.chunk_size = chunk_size
      self.rms_norm_eps = rms_norm_eps
      self.gate_lower_bound = gate_lower_bound
      self.compute_dtype = jnp.dtype(compute_dtype)
      self.dtype = dtype
      self.weight_dtype = weight_dtype
      self.shard_mode = shard_mode
      self.matmul_precision = matmul_precision

    self.projection_size = self.num_heads * self.head_dim
    self.rngs = rngs

    # Q, K, V Linear Projections
    self.q_proj = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=self.projection_size,
        axis=-1,
        kernel_init=kernel_init,
        kernel_axes=("embed", "heads"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        rngs=rngs,
    )
    self.k_proj = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=self.projection_size,
        axis=-1,
        kernel_init=kernel_init,
        kernel_axes=("embed", "heads"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        rngs=rngs,
    )
    self.v_proj = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=self.projection_size,
        axis=-1,
        kernel_init=kernel_init,
        kernel_axes=("embed", "heads"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        rngs=rngs,
    )

    # 1D Causal Short Convolutions
    self.q_conv1d = ShortConvolution(
        hidden_size=self.projection_size,
        kernel_size=self.conv_size,
        activation="silu",
        dtype=self.dtype,
        weight_dtype=jnp.float32,
        kernel_axes=(None, None, "heads"),
        rngs=rngs,
    )
    self.k_conv1d = ShortConvolution(
        hidden_size=self.projection_size,
        kernel_size=self.conv_size,
        activation="silu",
        dtype=self.dtype,
        weight_dtype=jnp.float32,
        kernel_axes=(None, None, "heads"),
        rngs=rngs,
    )
    self.v_conv1d = ShortConvolution(
        hidden_size=self.projection_size,
        kernel_size=self.conv_size,
        activation="silu",
        dtype=self.dtype,
        weight_dtype=jnp.float32,
        kernel_axes=(None, None, "heads"),
        rngs=rngs,
    )

    # Channel Decay Projections and Parameters
    self.f_a_proj = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=self.head_dim,
        axis=-1,
        kernel_init=kernel_init,
        kernel_axes=("embed", None),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        rngs=rngs,
    )
    self.f_b_proj = DenseGeneral(
        in_features_shape=self.head_dim,
        out_features_shape=self.projection_size,
        axis=-1,
        kernel_init=kernel_init,
        kernel_axes=(None, "heads"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        rngs=rngs,
    )

    # Learnable Log Decay (A_log) and Bias (dt_bias); float32 like the released checkpoint (F32).
    a_log_val = jnp.log(jax.random.uniform(rngs.params(), (self.num_heads,), minval=1.0, maxval=16.0, dtype=jnp.float32))
    dt_bias_val = jax.random.uniform(rngs.params(), (self.projection_size,), minval=-1.0, maxval=1.0, dtype=jnp.float32)

    self.A_log = nnx.Param(a_log_val, out_sharding=("heads",))
    self.dt_bias = nnx.Param(dt_bias_val, out_sharding=("heads",))

    # Step Size (Beta) Projection: hidden_size -> num_heads
    self.b_proj = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=self.num_heads,
        axis=-1,
        kernel_init=kernel_init,
        kernel_axes=("embed", "heads"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        rngs=rngs,
    )

    # Output Gate Projection: hidden_size -> projection_size
    self.g_proj = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=self.projection_size,
        axis=-1,
        kernel_init=kernel_init,
        kernel_axes=("embed", "heads"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        rngs=rngs,
    )

    # Output Normalization (Head-wise RMSNorm) & Output Linear Projection
    # Like fla's FusedRMSNormGated, the norm, scale and sigmoid gate are applied in float32 (with a
    # float32 scale, as released) and cast to `dtype` once, in `__call__`.
    self.o_norm = RMSNorm(
        num_features=self.head_dim,
        epsilon=self.rms_norm_eps,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        shard_mode=self.shard_mode,
        rngs=rngs,
    )
    self.out = DenseGeneral(
        in_features_shape=self.projection_size,
        out_features_shape=self.hidden_size,
        axis=-1,
        kernel_init=kernel_init,
        kernel_axes=("heads", "embed"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        shard_mode=self.shard_mode,
        matmul_precision=self.matmul_precision,
        rngs=rngs,
    )

  def _tokamax_core(
      self,
      q: Array,
      k: Array,
      v: Array,
      g_raw: Array,
      beta: Array,
      *,
      segment_ids: Optional[Array],
      initial_state: Optional[Array],
      output_final_state: bool,
  ) -> Tuple[Array, Optional[Array]]:
    """Runs `tokamax_kimi_delta_rule`, under a batch x head `shard_map` when a mesh is set.

    The Mosaic backend is a Pallas kernel, which GSPMD cannot partition, and the varlen path
    loops over the (local) batch, so the kernel always sees per-device shards. KDA heads are
    independent, so no collectives are needed; the sequence axis must not be sharded.
    """
    a_log = self.A_log.get_value()
    dt_bias = self.dt_bias.get_value().reshape(self.num_heads, self.head_dim)
    max_num_segments = self.kda_max_num_segments if segment_ids is not None else None

    def core(q, k, v, g_raw, beta, a_log, dt_bias, segment_ids, initial_state):
      return tokamax_kimi_delta_rule(
          q,
          k,
          v,
          g_raw,
          beta,
          a_log,
          dt_bias.reshape(-1),
          lower_bound=self.gate_lower_bound,
          implementation=self.kda_tokamax_implementation,
          segment_ids=segment_ids,
          max_num_segments=max_num_segments,
          initial_state=initial_state,
          output_final_state=output_final_state,
          disable_input_checks=self.kda_tokamax_remat_safe,
      )

    if self.mesh is None:
      return core(q, k, v, g_raw, beta, a_log, dt_bias, segment_ids, initial_state)

    rules = get_logical_axis_rules()

    def spec(names, shape, dims):
      pspec = logical_to_mesh_axes(names, mesh=self.mesh, rules=rules)
      return remove_incompatible_mesh_axes_from_partition_spec(pspec, shape, self.mesh, dims=dims, allow_remove_axes=True)

    act_spec = spec(("activation_batch", None, "activation_heads", None), q.shape, (0, 2))
    batch_ax, head_ax = act_spec[0], act_spec[2]
    beta_spec = jax.sharding.PartitionSpec(batch_ax, None, head_ax)
    head_spec = jax.sharding.PartitionSpec(head_ax)
    head_ch_spec = jax.sharding.PartitionSpec(head_ax, None)
    seg_spec = jax.sharding.PartitionSpec(batch_ax, None)
    state_spec = jax.sharding.PartitionSpec(batch_ax, head_ax, None, None)

    operands = (q, k, v, g_raw, beta, a_log, dt_bias, segment_ids, initial_state)
    in_specs = (act_spec, act_spec, act_spec, act_spec, beta_spec, head_spec, head_ch_spec, seg_spec, state_spec)
    # shard_map takes no specs for absent (None) operands.
    present = [x is not None for x in operands]
    out_specs = (act_spec, state_spec if output_final_state else None)

    if self.shard_mode == ShardMode.EXPLICIT:
      operands = tuple(jax.sharding.reshard(x, s) if x is not None else None for x, s in zip(operands, in_specs))

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=tuple(s for s, p in zip(in_specs, present) if p),
        out_specs=out_specs,
        check_vma=False,
    )
    def sharded_core(*args):
      it = iter(args)
      full = [next(it) if p else None for p in present]
      return core(*full)

    return sharded_core(*(x for x in operands if x is not None))

  def __call__(
      self,
      hidden_states: Array,
      conv_state: Optional[Tuple[Array, Array, Array]] = None,
      recurrent_state: Optional[Array] = None,
      model_mode: str = MODEL_MODE_TRAIN,
      output_final_state: bool = False,
      *,
      decoder_segment_ids: Optional[Array] = None,
  ) -> Tuple[Array, Optional[Tuple[Array, Array, Array]], Optional[Array]]:
    """Forward pass for KDA Linear Attention.

    Args:
      hidden_states: Input activations [batch_size, seq_len, hidden_size].
      conv_state: Optional tuple of (conv_state_q, conv_state_k, conv_state_v), each
        [batch_size, conv_size - 1, num_heads * head_dim].
      recurrent_state: Optional fp32 recurrent state [batch_size, num_heads, head_dim (K), head_dim (V)].
      model_mode: Operational mode ('train', 'prefill', or 'autoregressive').
      output_final_state: Whether to return updated cache and recurrent state.
      decoder_segment_ids: Optional [batch_size, seq_len] ids (0 = padding). On both kernel paths,
        id-0 positions leave the conv cache and recurrent state untouched (their inputs are zeroed and
        their decay `g` and step size `beta` are 0); padding must be trailing and non-zero ids are
        not separated. The tokamax kernel additionally resets state per packed document in
        training when `kda_max_num_segments > 0`.

    Returns:
      Tuple of (layer_output, next_conv_state, next_recurrent_state).
    """
    b, seq_len, _ = hidden_states.shape
    valid_mask = None if decoder_segment_ids is None else decoder_segment_ids != 0  # [B, T]

    # 1. Linear Projections
    q_proj_states = self.q_proj(hidden_states)
    k_proj_states = self.k_proj(hidden_states)
    v_proj_states = self.v_proj(hidden_states)

    # 2. 1D Causal Short Convolutions
    conv_q, conv_k, conv_v = (None, None, None)
    if conv_state is not None:
      conv_q, conv_k, conv_v = conv_state

    q_conv, next_conv_q = self.q_conv1d(
        q_proj_states, cache=conv_q, output_final_state=output_final_state, valid_mask=valid_mask
    )
    k_conv, next_conv_k = self.k_conv1d(
        k_proj_states, cache=conv_k, output_final_state=output_final_state, valid_mask=valid_mask
    )
    v_conv, next_conv_v = self.v_conv1d(
        v_proj_states, cache=conv_v, output_final_state=output_final_state, valid_mask=valid_mask
    )

    next_conv_state = None
    if output_final_state:
      next_conv_state = (next_conv_q, next_conv_k, next_conv_v)

    # 3. Data-dependent Channel Decay Calculation
    g_raw = self.f_b_proj(self.f_a_proj(hidden_states))
    g_raw = g_raw.reshape(b, seq_len, self.num_heads, self.head_dim)

    # 4. Step Size Beta (fp32 sigmoid, as fla computes it in-kernel)
    beta = jax.nn.sigmoid(self.b_proj(hidden_states).astype(jnp.float32))
    if valid_mask is not None:
      # beta = 0 (no delta update) at padding; g is also forced to 0 (no decay) below on both kernel
      # paths, which makes padding an identity step on the state.
      beta = jnp.where(valid_mask[:, :, None], beta, 0.0)

    # 5. Reshape Q, K, V to Head Layout
    q = q_conv.reshape(b, seq_len, self.num_heads, self.head_dim)
    k = k_conv.reshape(b, seq_len, self.num_heads, self.head_dim)
    v = v_conv.reshape(b, seq_len, self.num_heads, self.head_dim)

    is_ar_decode = model_mode == MODEL_MODE_AUTOREGRESSIVE and seq_len == 1
    if self.kda_kernel == "tokamax" and not is_ar_decode:
      # 6a. tokamax KDA kernel: the gate activation and the q/k L2-norm (+ 1/sqrt(D) query scale)
      # run in-kernel, matching the explicit steps of the JAX path below.
      segment_ids = None
      if model_mode == MODEL_MODE_TRAIN and self.kda_max_num_segments > 0 and decoder_segment_ids is not None:
        segment_ids = decoder_segment_ids.astype(jnp.int32)
      g_raw_f32 = g_raw.astype(jnp.float32)
      if valid_mask is not None:
        # The gate is activated in-kernel, so g cannot be zeroed after the fact as on the JAX path.
        # A very negative g_raw makes sigmoid(exp(A_log) * (g_raw + dt_bias)) underflow to exactly 0,
        # i.e. g = 0 (no decay): padding stays an identity step on the state (with beta = 0 above).
        g_raw_f32 = jnp.where(valid_mask[:, :, None, None], g_raw_f32, -1e30)
      o, next_rec_state = self._tokamax_core(
          q.astype(self.compute_dtype),
          k.astype(self.compute_dtype),
          v.astype(self.compute_dtype),
          g_raw_f32,
          beta,
          segment_ids=segment_ids,
          initial_state=recurrent_state,
          output_final_state=output_final_state,
      )
    else:
      g = kda_gate(g_raw, self.A_log.get_value(), self.dt_bias.get_value(), self.gate_lower_bound)
      if valid_mask is not None:
        g = jnp.where(valid_mask[:, :, None, None], g, 0.0)

      # L2-Norm along head_dim, scaled by 1/sqrt(head_dim) on Q. Like fla's l2norm, the norm is
      # computed in float32; q/k then enter the core in `compute_dtype`.
      scale = 1.0 / math.sqrt(self.head_dim)
      q = (l2norm(q.astype(jnp.float32), dim=-1, eps=1e-6) * scale).astype(self.compute_dtype)
      k = l2norm(k.astype(jnp.float32), dim=-1, eps=1e-6).astype(self.compute_dtype)

      # 6b. Core KDA Execution (Chunked vs Autoregressive Recurrent)
      # q/k/v enter the core in `compute_dtype`; the decay cumsum, WY solve and recurrent state are
      # always fp32 (as in fla's kernels). The output is returned in the activation dtype.
      if is_ar_decode:
        if recurrent_state is None:
          recurrent_state = jnp.zeros((b, self.num_heads, self.head_dim, self.head_dim), dtype=jnp.float32)
        o, next_rec_state = jax_ar_kimi_delta_rule(
            query=q,
            key=k,
            value=v,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            compute_dtype=self.compute_dtype,
        )
      else:
        o, next_rec_state = jax_chunk_kimi_delta_rule(
            query=q,
            key=k,
            value=v,
            g=g,
            beta=beta,
            chunk_size=self.chunk_size,
            initial_state=recurrent_state,
            compute_dtype=self.compute_dtype,
        )
    o = o.astype(v.dtype)

    # 7. Output Gated RMSNorm & Projection
    g_out = self.g_proj(hidden_states).reshape(b, seq_len, self.num_heads, self.head_dim)
    o_normed = self.o_norm(o)  # float32
    o_gated = (o_normed * jax.nn.sigmoid(g_out.astype(jnp.float32))).astype(self.dtype)

    # Flatten heads and project to hidden_size
    o_flat = o_gated.reshape(b, seq_len, self.projection_size)
    output = self.out(o_flat)

    next_recurrent_state = next_rec_state if output_final_state else None
    return output, next_conv_state, next_recurrent_state
