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

"""Token sequential JAX reference implementation of the Muir recurrence.

Implements the exact token by token recurrence from "Muir: Linear Attention
with Sensitivity-Allocated Gating and Matched-Filter Readout"
(https://arxiv.org/abs/2611.08376) in float32 (or float64 when JAX x64 mode is
enabled):

- State update:
  ``S_t = (I - k_t^T (b_t * k_t)) Diag(alpha_t) S_{t-1} + k_t^T (w_t * v_t)``
- Matched-filter readout:
  ``o_t = (gamma_t * q_t) S_t``

Serves both as the numerical ground truth oracle for chunkwise and dedicated
accelerator kernels and as the portable ``"jax_sequential"`` backend.
"""

import jax
import jax.numpy as jnp

Array = jax.Array


def l2_normalize(x: Array, eps: float = 1e-6) -> Array:
  """L2 normalizes ``x`` along its trailing channel axis in float32.

  Args:
    x: Input array of shape ``[..., dim]``.
    eps: Small positive constant added inside the reciprocal square root for
      numerical stability near zero vectors.

  Returns:
    Normalized ``float32`` array with the same shape as ``x``.
  """
  # Normalize in float32 before casting to lower precision so squared norms do
  # not underflow or overflow bfloat16 dynamic range.
  x_f32 = x.astype(jnp.float32)
  inv_norm = jax.lax.rsqrt(jnp.sum(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
  return x_f32 * inv_norm


def apply_output_epilogue(
    out: Array,
    *,
    rms_scale: Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: Array | None = None,
    head_major: bool = True,
) -> Array:
  """Applies optional per-head RMSNorm and SiLU output gating to readout ``o``.

  Args:
    out: Recurrence readout of shape ``[B, H, T, V]`` when ``head_major`` is
      ``True`` (default) or ``[B, T, H, V]`` when ``head_major`` is ``False``.
    rms_scale: Optional RMSNorm scale of shape ``[V]`` or ``[H, V]``.
    rms_eps: Epsilon added inside RMSNorm reciprocal square root.
    out_gate: Optional pre-SiLU output gate ``z_g`` matching ``out.shape``.
    head_major: Whether ``out`` and ``out_gate`` use ``[B, H, T, V]`` layout
      (default ``True``).

  Returns:
    Post-processed output tensor with the same shape and dtype as ``out``.
  """
  if rms_scale is None and out_gate is None:
    return out
  orig_dtype = out.dtype
  y_f32 = out.astype(jnp.float32)
  if rms_scale is not None:
    # Prescale rows exceeding 2**50 by an exact power of two (2**-70) so
    # jnp.square never overflows float32 when |out| > sqrt(float32_max).
    row_has_huge = jnp.any(jnp.abs(y_f32) > (2.0**50), axis=-1, keepdims=True)
    pre_scale = jnp.where(row_has_huge, 2.0**-70, 1.0)
    eps_scaled = jnp.where(row_has_huge, 0.0, rms_eps)
    y_scaled = y_f32 * pre_scale
    rstd_scaled = jax.lax.rsqrt(jnp.mean(jnp.square(y_scaled), axis=-1, keepdims=True) + eps_scaled)
    w_f32 = rms_scale.astype(jnp.float32)
    if w_f32.ndim == 2:
      # Broadcast [H, V] across batch and sequence axes for either 4D layout.
      w_f32 = w_f32[None, :, None, :] if head_major else w_f32[None, None, :, :]
    y_f32 = (y_scaled * rstd_scaled) * w_f32
  if out_gate is not None:
    y_f32 = y_f32 * jax.nn.silu(out_gate.astype(jnp.float32))
  return y_f32.astype(orig_dtype)


def muir_jax_sequential_premerged(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    v_hat: Array,
    log_alpha: Array,
    *,
    init_state: Array | None = None,
    output_final_state: bool = False,
    accum_dtype: jax.typing.DTypeLike = jnp.float32,
    rms_scale: Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: Array | None = None,
    head_major: bool = True,
    **unused_kwargs,
) -> tuple[Array, Array | None]:
  """Evaluates the exact token sequential Muir recurrence on premerged inputs.

  Args:
    q_hat: Gain modulated queries ``gamma_t * q_t`` of shape ``[B, H, T, K]``
      (or ``[B, T, H, K]`` when ``head_major=False``).
    k: L2 normalized keys matching ``q_hat.shape``.
    k_hat: Erase gated keys ``b_t * k_t`` matching ``q_hat.shape``.
    v_hat: Write gated values ``w_t * v_t`` of shape ``[B, H, T, V]`` (or ``[B,
      T, H, V]`` when ``head_major=False``).
    log_alpha: Non positive per channel log retention gates matching ``q_hat``.
    init_state: Optional initial recurrent state ``[B, H, K, V]``. Passing
      ``None`` initializes the recurrence from an all zero state.
    output_final_state: When ``True``, returns the final recurrent state in
      ``accum_dtype``; when ``False``, returns ``None`` as the second element.
    accum_dtype: Floating point dtype used for state storage and inner product
      accumulation (defaults to ``jnp.float32``).
    rms_scale: Optional per-head RMSNorm weight ``[V]`` or ``[H, V]``.
    rms_eps: Epsilon for optional per-head RMSNorm (default ``1e-5``).
    out_gate: Optional pre-SiLU output gate matching ``v_hat.shape``.
    head_major: When ``True`` (default), sequence tensors use ``[B, H, T, D]``
      head-major layout; when ``False``, ``[B, T, H, D]`` token-major layout.
    **unused_kwargs: Ignored chunkwise keyword arguments (such as ``chunk_size``
      or ``high_prec``) accepted for drop-in ``kernel_fn`` compatibility.

  Returns:
    Pair ``(out, s_final)`` where ``out`` matches ``v_hat.shape`` and dtype
    ``v_hat.dtype``, and ``s_final`` has shape ``[B, H, K, V]`` in
    ``accum_dtype`` when ``output_final_state`` is ``True``, or ``None``
    otherwise.
  """
  del unused_kwargs
  if q_hat.ndim != 4:
    raise ValueError(f"Expected 4D sequence inputs, got q_hat.shape={q_hat.shape}.")
  if head_major:
    batch, num_heads, seq_len, d_k = q_hat.shape
  else:
    batch, seq_len, num_heads, d_k = q_hat.shape
  d_v = v_hat.shape[-1]
  out_dtype = v_hat.dtype

  if init_state is None:
    s_init = jnp.zeros((batch, num_heads, d_k, d_v), dtype=accum_dtype)
  else:
    s_init = init_state.astype(accum_dtype)

  if seq_len == 0:
    empty_shape = (batch, num_heads, 0, d_v) if head_major else (batch, 0, num_heads, d_v)
    empty_out = jnp.zeros(empty_shape, dtype=out_dtype)
    return empty_out, (s_init if output_final_state else None)

  # Transpose to time-major [T, B, H, D] so jax.lax.scan slices contiguous
  # leading-axis token frames.
  perm_in = (2, 0, 1, 3) if head_major else (1, 0, 2, 3)

  def _to_time_major(x: Array) -> Array:
    return jnp.transpose(x.astype(accum_dtype), perm_in)

  xs = (
      _to_time_major(q_hat),
      _to_time_major(k),
      _to_time_major(k_hat),
      _to_time_major(v_hat),
      _to_time_major(log_alpha),
  )

  def _step(s_prev: Array, token_inputs: tuple[Array, ...]) -> tuple[Array, Array]:
    qh_t, k_t, kh_t, vh_t, log_a_t = token_inputs
    # Clamp log_alpha <= 0 via jnp.where so the left-sided derivative at 0 is
    # 1.0 (matching chunkwise masks, unlike jnp.minimum's 0.5 tie-break).
    zero = jnp.asarray(0.0, dtype=accum_dtype)
    alpha_t = jnp.exp(jnp.where(log_a_t <= zero, log_a_t, zero))
    # Apply diagonal channel decay Diag(alpha_t) S_{t-1} by row scaling.
    s_dec = alpha_t[..., :, None] * s_prev

    # Evaluate rank-one delta update S_dec + k_t^T (v_hat_t - k_hat_t S_dec) in
    # O(d_k d_v) work without materializing the dense d_k x d_k transition.
    proj = jnp.einsum(
        "bhk,bhkv->bhv",
        kh_t,
        s_dec,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=accum_dtype,
    )
    v_tilde_t = vh_t - proj
    s_next = s_dec + k_t[..., :, None] * v_tilde_t[..., None, :]

    # Matched-filter linear readout o_t = q_hat_t S_t.
    out_t = jnp.einsum(
        "bhk,bhkv->bhv",
        qh_t,
        s_next,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=accum_dtype,
    )
    return s_next, out_t

  s_final, out_tm = jax.lax.scan(_step, s_init, xs)
  perm_out = (1, 2, 0, 3) if head_major else (1, 0, 2, 3)
  out = jnp.transpose(out_tm, perm_out).astype(out_dtype)
  out = apply_output_epilogue(
      out,
      rms_scale=rms_scale,
      rms_eps=rms_eps,
      out_gate=out_gate,
      head_major=head_major,
  )
  return out, (s_final if output_final_state else None)


def muir_jax_sequential(
    q: Array,
    k: Array,
    v: Array,
    log_alpha: Array,
    beta: Array,
    write_gate: Array | None = None,
    gamma: Array | None = None,
    *,
    use_qk_l2norm: bool = True,
    init_state: Array | None = None,
    output_final_state: bool = False,
    accum_dtype: jax.typing.DTypeLike = jnp.float32,
    rms_scale: Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: Array | None = None,
    head_major: bool = True,
) -> tuple[Array, Array | None]:
  """Evaluates the Muir recurrence sequentially from raw queries, keys, & gates.

  Scalar ``d_k ** -0.5`` query scaling is omitted because ``q`` is L2
  normalized to unit norm and any positive scalar factor on linear state
  readout is absorbed by downstream per head RMSNorm.

  Args:
    q: Queries of shape ``[B, H, T, K]`` (or ``[B, T, H, K]`` if
      ``head_major=False``).
    k: Keys matching ``q.shape``.
    v: Values of shape ``[B, H, T, V]`` (or ``[B, T, H, V]`` if
      ``head_major=False``).
    log_alpha: Per channel non positive log retention matching ``q.shape``.
    beta: Per channel erase gate ``b_t`` broadcastable to ``q.shape``.
    write_gate: Optional per channel write gate ``w_t`` broadcastable to
      ``v.shape``. Passing ``None`` uses unit write weight ``1.0``.
    gamma: Optional matched filter query readout gain broadcastable to
      ``q.shape``. Passing ``None`` uses unit gain ``1.0``.
    use_qk_l2norm: Whether to L2 normalize ``q`` and ``k`` in float32 prior to
      applying ``gamma`` and ``beta``.
    init_state: Optional initial recurrent state ``[B, H, K, V]``. Passing
      ``None`` starts from zeros.
    output_final_state: Whether to return the final recurrent state. Passing
      ``False`` returns ``None`` as the second tuple element.
    accum_dtype: Accumulation dtype for the sequential scan.
    rms_scale: Optional per-head RMSNorm weight ``[V]`` or ``[H, V]``.
    rms_eps: Epsilon for optional per-head RMSNorm (default ``1e-5``).
    out_gate: Optional pre-SiLU output gate matching ``v.shape``.
    head_major: When ``True``, sequence tensors use ``[B, H, T, D]`` layout.

  Returns:
    Pair ``(out, s_final)`` matching ``muir_jax_sequential_premerged``.
  """
  q_work = l2_normalize(q) if use_qk_l2norm else q.astype(jnp.float32)
  k_work = l2_normalize(k) if use_qk_l2norm else k.astype(jnp.float32)

  # Fold matched-filter readout gain, erase gate, and write gate into premerged
  # operands (q_hat, k_norm, k_hat, v_hat).
  if gamma is not None:
    q_work = q_work * gamma.astype(jnp.float32)
  q_hat = q_work.astype(v.dtype)
  k_norm = k_work.astype(v.dtype)
  k_hat = (k_work * beta.astype(jnp.float32)).astype(v.dtype)
  if write_gate is None:
    v_hat = v
  else:
    v_hat = (v.astype(jnp.float32) * write_gate.astype(jnp.float32)).astype(v.dtype)

  return muir_jax_sequential_premerged(
      q_hat,
      k_norm,
      k_hat,
      v_hat,
      log_alpha,
      init_state=init_state,
      output_final_state=output_final_state,
      accum_dtype=accum_dtype,
      rms_scale=rms_scale,
      rms_eps=rms_eps,
      out_gate=out_gate,
      head_major=head_major,
  )
