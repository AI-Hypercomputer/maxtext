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

"""Pure JAX chunkwise parallel solver for the Muir recurrence.

Implements the portable JAX chunkwise parallel formulation of "Muir: Linear
Attention with Sensitivity-Allocated Gating and Matched-Filter Readout"
(https://arxiv.org/abs/2611.08376):

- **Division-free boundary pivoting**: Because per-channel retention
  ``Diag(alpha_t)`` does not commute with rank-1 erasure ``I - k_t^T k_hat_t``,
  dividing by cumulative retention products ``pi_s`` overflows or divides by
  zero whenever fast scratchpad channels decay inside a chunk. Partitioning
  each chunk of length ``C`` into a binary tree rooted at ``8 x 8`` leaves and
  factoring off-diagonal retention through the split boundary ``p`` as
  ``exp(lam_t - lam_p) * exp(lam_p - lam_s)`` keeps every exponent ``<= 0`` and
  every factor in ``(0, 1]``.
- **Recursive 2x2 block-triangular inversion**: Inverts the unit lower
  triangular chunk system ``T = I + L_strict`` on ``8 x 8`` leaves via 3 exact
  nilpotent Neumann steps and merges inverses hierarchically via
  ``X_21 = -T_R^{-1} L_cross T_L^{-1}``, solving ``T Z = [V_hat, K_hat_pi]``
  for ``Z = [U, Y]`` without large-power binomial blowup.
- **Hardware motivations for dedicated VMEM kernels**: While XLA parallelizes
  the within-chunk tree solve across chunks, sub-128-lane block reshapes
  (``8..64``) cause VREG padding and ``concatenate`` relayouts, precomputing
  chunk propagators before ``jax.lax.scan`` requires explicit ``M @ Y`` and
  ``K_tilde^T @ Y`` GEMMs plus HBM materialization, and ``scan`` spills the
  recurrent state ``S`` to HBM at every chunk boundary.
"""

import functools

import jax
import jax.numpy as jnp
from maxtext.kernels.muir import jax_sequential

Array = jax.Array


def _mxu(
    lhs: Array,
    rhs: Array,
    *,
    lhs_t: bool = False,
    rhs_t: bool = False,
    high_prec: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.float32,
) -> Array:
  """Executes batched matrix multiplication with float32 accumulation."""
  ca = (lhs.ndim - 2,) if lhs_t else (lhs.ndim - 1,)
  cb = (rhs.ndim - 1,) if rhs_t else (rhs.ndim - 2,)
  b_dims = tuple(range(lhs.ndim - 2))
  if high_prec:
    in_dt = jnp.float32
    prec = jax.lax.Precision.HIGHEST
  else:
    in_dt = jnp.bfloat16
    prec = jax.lax.Precision.DEFAULT
  return jax.lax.dot_general(
      lhs.astype(in_dt),
      rhs.astype(in_dt),
      ((ca, cb), (b_dims, b_dims)),
      precision=prec,
      preferred_element_type=jnp.float32,
  ).astype(out_dtype)


def _leaf_blocks(
    q_b: Array,
    k_b: Array,
    kh_b: Array,
    lam_b: Array,
    orig_dtype: jax.typing.DTypeLike,
) -> tuple[Array, Array]:
  """Evaluates causal readout M_leaf and strict lower L_leaf on leaves."""
  leaf_size = q_b.shape[-2]
  stril = jnp.tri(leaf_size, leaf_size, k=-1, dtype=jnp.bool_)
  tril = jnp.tri(leaf_size, leaf_size, k=0, dtype=jnp.bool_)
  # Within small 8x8 leaves, evaluate pairwise relative log-retention
  # lam_t - lam_s directly in float32; causal positions have d_raw <= 0.
  d_raw = jnp.minimum(lam_b[..., :, None, :] - lam_b[..., None, :, :], 0.0)
  k_dec = k_b[..., None, :, :].astype(jnp.float32) * jnp.exp(jnp.where(tril[..., None], d_raw, 0.0))
  l_blk = jnp.where(
      stril,
      jnp.sum(kh_b[..., :, None, :].astype(jnp.float32) * k_dec, axis=-1),
      0.0,
  )
  m_blk = jnp.where(
      tril,
      jnp.sum(q_b[..., :, None, :].astype(jnp.float32) * k_dec, axis=-1),
      0.0,
  )
  return m_blk.astype(orig_dtype), l_blk


def _neumann_inv(l_mat: Array) -> Array:
  """Computes exact nilpotent Neumann inverse (I + L)^{-1} on leaf blocks."""
  n0 = l_mat.shape[-1]
  eye = jnp.eye(n0, dtype=jnp.float32)
  # Because L is strictly lower triangular of size n0 <= 8, L^n0 == 0 and
  # (I - L)(I + L^2)(I + L^4) gives the exact inverse in log2(n0) steps.
  t_inv = eye - l_mat
  l_pow = l_mat
  step = 2
  while step < n0:
    l_pow = jnp.tril(_mxu(l_pow, l_pow, high_prec=True), k=-step)
    t_inv = jnp.tril(t_inv + _mxu(t_inv, l_pow, high_prec=True), k=-1) + eye
    step *= 2
  return t_inv


def _build_and_solve_impl(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    lam: Array,
    rhs: Array,
    leaf_size: int,
    orig_dtype: jax.typing.DTypeLike,
    high_prec: bool,
) -> tuple[Array, Array, Array]:
  """Builds M and T^{-1} via boundary-pivoted merges and solves T Z = rhs."""
  prefix = q_hat.shape[:-2]
  chunk_size, d_k = q_hat.shape[-2:]
  leaf_shape = (*prefix, chunk_size // leaf_size, leaf_size, d_k)
  q_b, k_b, kh_b, lam_b = [t.reshape(leaf_shape) for t in (q_hat, k, k_hat, lam)]

  def _tril_2x2(a00: Array, a10: Array, a11: Array) -> Array:
    z01 = jnp.zeros((*a00.shape[:-2], a00.shape[-2], a11.shape[-1]), dtype=a00.dtype)
    return jnp.concatenate(
        [
            jnp.concatenate([a00, z01], axis=-1),
            jnp.concatenate([a10, a11], axis=-1),
        ],
        axis=-2,
    )

  m_blk, l_blk = _leaf_blocks(q_b, k_b, kh_b, lam_b, orig_dtype)
  t_inv_blk = _neumann_inv(l_blk).astype(orig_dtype)

  # Bottom-up binary tree merge from leaf_size (8) up to chunk_size (256).
  n = leaf_size
  while n < chunk_size:
    p_shape = (*prefix, chunk_size // (2 * n), 2 * n, d_k)
    q_p, k_p, kh_p, lam_p = [t.reshape(p_shape) for t in (q_hat, k, k_hat, lam)]
    k_l, lam_l = k_p[..., :n, :], lam_p[..., :n, :]
    q_r, kh_r, lam_r = q_p[..., n:, :], kh_p[..., n:, :], lam_p[..., n:, :]

    # Pivot at the last row of the left half: for s <= piv < t, both
    # (lam_r - lam_piv) <= 0 and (lam_piv - lam_l) <= 0, avoiding division.
    lam_piv = lam_l[..., -1:, :]
    pi_r = jnp.exp(jnp.minimum(lam_r - lam_piv, 0.0))
    pi_l = jnp.exp(jnp.minimum(lam_piv - lam_l, 0.0))

    # Pack [k_hat_r * pi_r; q_hat_r * pi_r] so L_cross and M_cross share one
    # batched GEMM against (k_l * pi_l)^T.
    lhs_r = jnp.concatenate(
        [kh_r.astype(jnp.float32) * pi_r, q_r.astype(jnp.float32) * pi_r],
        axis=-2,
    ).astype(orig_dtype)
    rhs_l = (k_l.astype(jnp.float32) * pi_l).astype(orig_dtype)
    tm_cross = _mxu(lhs_r, rhs_l, rhs_t=True, high_prec=high_prec, out_dtype=orig_dtype)
    t_cross, m_cross = tm_cross[..., :n, :], tm_cross[..., n:, :]

    # Merge 2x2 block-triangular inverses: X_21 = -T_R^{-1} (T_cross T_L^{-1}).
    t_inv_l = t_inv_blk[..., 0::2, :, :]
    t_inv_r = t_inv_blk[..., 1::2, :, :]
    tc_tl = _mxu(t_cross, t_inv_l, high_prec=high_prec, out_dtype=orig_dtype)
    x_21 = -_mxu(t_inv_r, tc_tl, high_prec=high_prec, out_dtype=orig_dtype)
    t_inv_blk = _tril_2x2(t_inv_l, x_21, t_inv_r)
    m_blk = _tril_2x2(m_blk[..., 0::2, :, :], m_cross, m_blk[..., 1::2, :, :])
    n *= 2

  m_mat = m_blk[..., 0, :, :]
  t_inv = t_inv_blk[..., 0, :, :]
  z_sol = _mxu(t_inv, rhs, high_prec=high_prec, out_dtype=orig_dtype)
  return m_mat, z_sol, t_inv


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7))
def _build_and_solve(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    lam: Array,
    rhs: Array,
    leaf_size: int,
    orig_dtype: jax.typing.DTypeLike,
    high_prec: bool,
) -> tuple[Array, Array]:
  """Builds causal readout ``M`` and solves ``T Z = rhs`` with custom VJP."""
  return _build_and_solve_impl(q_hat, k, k_hat, lam, rhs, leaf_size, orig_dtype, high_prec)[:2]


def _build_and_solve_fwd(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    lam: Array,
    rhs: Array,
    leaf_size: int,
    orig_dtype: jax.typing.DTypeLike,
    high_prec: bool,
):
  """Forward pass of ``_build_and_solve`` saving ``(T^{-1}, Z)`` residuals."""
  m_mat, z_sol, t_inv = _build_and_solve_impl(q_hat, k, k_hat, lam, rhs, leaf_size, orig_dtype, high_prec)
  return (m_mat, z_sol), (q_hat, k, k_hat, lam, t_inv, z_sol)


def _build_and_solve_bwd(
    leaf_size: int,
    orig_dtype: jax.typing.DTypeLike,
    high_prec: bool,
    res: tuple[Array, ...],
    cotangents: tuple[Array, Array],
):
  """Evaluates custom VJP by recomputing bounded boundary-pivot decays."""
  q_hat, k, k_hat, lam, t_inv, z_sol = res
  dm, dz = cotangents
  prefix = q_hat.shape[:-2]
  chunk_size, d_k = q_hat.shape[-2:]

  def _diag_blocks(mat: Array, blk: int) -> Array:
    nb = mat.shape[-1] // blk
    diag = jnp.diagonal(mat.reshape(*mat.shape[:-2], nb, blk, nb, blk), axis1=-4, axis2=-2)
    return jnp.moveaxis(diag, -1, -3)

  # Adjoint of Z = T^{-1} rhs: drhs = T^{-T} dz and dL = -stril(drhs Z^T).
  # Use high_prec=True on drhs @ Z^T to prevent cancellation in gate gradients.
  drhs = _mxu(t_inv, dz, lhs_t=True, high_prec=high_prec, out_dtype=jnp.float32)
  dl = -jnp.tril(
      _mxu(drhs, z_sol, rhs_t=True, high_prec=True, out_dtype=jnp.float32),
      k=-1,
  )

  # Differentiate 8x8 diagonal leaves directly via JAX autodiff.
  leaf_shape = (*prefix, chunk_size // leaf_size, leaf_size, d_k)
  leaf_inputs = [t.reshape(leaf_shape) for t in (q_hat, k, k_hat, lam)]
  _, leaf_vjp = jax.vjp(functools.partial(_leaf_blocks, orig_dtype=orig_dtype), *leaf_inputs)
  d_leaves = (
      _diag_blocks(dm.astype(orig_dtype), leaf_size),
      _diag_blocks(dl, leaf_size),
  )
  dq, dk, dkh, dlam = [g.astype(jnp.float32).reshape(q_hat.shape) for g in leaf_vjp(d_leaves)]

  # Differentiate off-diagonal cross blocks across merge levels n = 8..C/2.
  n = leaf_size
  while n < chunk_size:
    p_shape = (*prefix, chunk_size // (2 * n), 2 * n, d_k)
    q_p, k_p, kh_p, lam_p = [t.reshape(p_shape).astype(jnp.float32) for t in (q_hat, k, k_hat, lam)]
    k_l, lam_l = k_p[..., :n, :], lam_p[..., :n, :]
    q_r, kh_r, lam_r = q_p[..., n:, :], kh_p[..., n:, :], lam_p[..., n:, :]

    lam_piv = lam_l[..., -1:, :]
    pi_r = jnp.exp(jnp.minimum(lam_r - lam_piv, 0.0))
    pi_l = jnp.exp(jnp.minimum(lam_piv - lam_l, 0.0))

    dtm = jnp.concatenate(
        [
            _diag_blocks(dl, 2 * n)[..., n:, :n].astype(orig_dtype),
            _diag_blocks(dm.astype(orig_dtype), 2 * n)[..., n:, :n],
        ],
        axis=-2,
    )
    lhs_r = jnp.concatenate([kh_r * pi_r, q_r * pi_r], axis=-2).astype(orig_dtype)
    dkh_q_r = _mxu(
        dtm,
        (k_l * pi_l).astype(orig_dtype),
        high_prec=high_prec,
        out_dtype=jnp.float32,
    )
    dkh_r_pi, dq_r_pi = dkh_q_r[..., :n, :], dkh_q_r[..., n:, :]
    dk_l_pi = _mxu(dtm, lhs_r, lhs_t=True, high_prec=high_prec, out_dtype=jnp.float32)

    # Boundary-pivot flux conservation: differentiating (lam_r - lam_piv) and
    # (lam_piv - lam_l) routes the net cross-boundary flux (flux_l - flux_r)
    # onto the pivot row lam_l[..., -1:, :].
    flux_r = jnp.where(lam_r <= lam_piv, (dkh_r_pi * kh_r + dq_r_pi * q_r) * pi_r, 0.0)
    flux_l = jnp.where(lam_piv <= lam_l, (dk_l_pi * k_l) * pi_l, 0.0)
    dlam_l = (-flux_l).at[..., -1:, :].add(jnp.sum(flux_l - flux_r, axis=-2, keepdims=True))

    zeros = jnp.zeros_like(k_l)
    dq += jnp.concatenate([zeros, dq_r_pi * pi_r], axis=-2).reshape(q_hat.shape)
    dkh += jnp.concatenate([zeros, dkh_r_pi * pi_r], axis=-2).reshape(k_hat.shape)
    dk += jnp.concatenate([dk_l_pi * pi_l, zeros], axis=-2).reshape(k.shape)
    dlam += jnp.concatenate([dlam_l, flux_r], axis=-2).reshape(lam.shape)
    n *= 2

  return (
      dq.astype(q_hat.dtype),
      dk.astype(k.dtype),
      dkh.astype(k_hat.dtype),
      dlam.astype(lam.dtype),
      drhs.astype(orig_dtype),
  )


_build_and_solve.defvjp(_build_and_solve_fwd, _build_and_solve_bwd)


def muir_jax_chunkwise(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    v_hat: Array,
    log_alpha: Array,
    *,
    init_state: Array | None = None,
    output_final_state: bool = False,
    chunk_size: int = 256,
    leaf_size: int = 8,
    high_prec: bool | None = None,
    rms_scale: Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: Array | None = None,
    head_major: bool = True,
) -> tuple[Array, Array | None]:
  """Evaluates the Muir recurrence chunkwise in pure JAX.

  Args:
    q_hat: Gain modulated queries ``[B, H, T, K]`` (or ``[B, T, H, K]`` when
      ``head_major=False``).
    k: L2 normalized keys matching ``q_hat.shape``.
    k_hat: Erase gated keys ``b * k`` matching ``q_hat.shape``.
    v_hat: Write gated values ``w * v`` of shape ``[B, H, T, V]`` (or ``[B, T,
      H, V]`` when ``head_major=False``).
    log_alpha: Per channel non positive log retention matching ``q_hat.shape``.
    init_state: Optional initial recurrent state ``[B, H, K, V]``. Passing
      ``None`` starts from an all zero float32 state.
    output_final_state: When ``True``, returns the final recurrent state in
      ``float32``; when ``False``, returns ``None`` as the second element.
    chunk_size: Power of two chunk length ``C`` (default ``256``).
    leaf_size: Power of two leaf block size ``n0 <= 8`` (default ``8``).
    high_prec: Optional MXU precision override. Passing ``None`` selects
      ``True`` for ``float32`` inputs and ``False`` (single pass ``bfloat16``
      MXU with ``float32`` accumulation) for ``bfloat16`` inputs.
    rms_scale: Optional per-head RMSNorm weight ``[V]`` or ``[H, V]``.
    rms_eps: Epsilon for optional per-head RMSNorm (default ``1e-5``).
    out_gate: Optional pre-SiLU output gate matching ``v_hat.shape``.
    head_major: When ``True`` (default), sequence tensors use ``[B, H, T, D]``
      head-major layout; when ``False``, token-major ``[B, T, H, D]`` layout.

  Returns:
    Pair ``(out, s_final)`` where ``out`` matches ``v_hat.shape`` and
    dtype ``v_hat.dtype``, and ``s_final`` has shape ``[B, H, K, V]`` in
    ``float32`` when ``output_final_state`` is ``True``, or ``None`` otherwise.
  """
  if chunk_size < leaf_size or (chunk_size & (chunk_size - 1)) != 0:
    raise ValueError(f"chunk_size={chunk_size} must be a power of two >= {leaf_size}.")
  if leaf_size < 1 or leaf_size > 8 or (leaf_size & (leaf_size - 1)) != 0:
    raise ValueError(f"leaf_size={leaf_size} must be a power of two in [1, 8].")

  if head_major:
    batch, num_heads, seq_len, d_k = q_hat.shape
  else:
    batch, seq_len, num_heads, d_k = q_hat.shape
  d_v = v_hat.shape[-1]
  orig_dtype = v_hat.dtype
  use_high_prec = (orig_dtype == jnp.float32) if high_prec is None else high_prec

  s_init = (
      jnp.zeros((batch, num_heads, d_k, d_v), dtype=jnp.float32) if init_state is None else init_state.astype(jnp.float32)
  )
  if seq_len == 0:
    empty_shape = (batch, num_heads, 0, d_v) if head_major else (batch, 0, num_heads, d_v)
    empty_out = jnp.zeros(empty_shape, dtype=orig_dtype)
    return empty_out, (s_init if output_final_state else None)

  # Right-pad to a multiple of chunk_size: zero log_alpha (alpha = 1) with zero
  # keys/values leaves S unchanged, acting as an exact identity map on s_final.
  rem = seq_len % chunk_size
  pad_t = 0 if rem == 0 else (chunk_size - rem)
  if pad_t > 0:
    pad_spec = ((0, 0), (0, 0), (0, pad_t), (0, 0)) if head_major else ((0, 0), (0, pad_t), (0, 0), (0, 0))
    q_hat = jnp.pad(q_hat, pad_spec)
    k = jnp.pad(k, pad_spec)
    k_hat = jnp.pad(k_hat, pad_spec)
    v_hat = jnp.pad(v_hat, pad_spec)
    log_alpha = jnp.pad(log_alpha, pad_spec)

  padded_len = seq_len + pad_t
  num_chunks = padded_len // chunk_size

  def _to_chunk_major(t: Array) -> Array:
    if head_major:
      reshaped = t.reshape(batch, num_heads, num_chunks, chunk_size, t.shape[-1])
      return jnp.moveaxis(reshaped, 2, 0)
    reshaped = t.reshape(batch, num_chunks, chunk_size, num_heads, t.shape[-1])
    return jnp.transpose(reshaped, (1, 0, 3, 2, 4))

  qh_c = _to_chunk_major(q_hat)
  k_c = _to_chunk_major(k)
  kh_c = _to_chunk_major(k_hat)
  vh_c = _to_chunk_major(v_hat)
  loga_c = _to_chunk_major(log_alpha).astype(jnp.float32)

  # Compute cumulative within-chunk log-retention lam = tril(1) @ log_alpha on
  # the MXU at HIGHEST precision to preserve 24-bit float32 prefix sums.
  ones_tril = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=jnp.float32))
  lam = _mxu(
      jnp.broadcast_to(ones_tril, (*loga_c.shape[:-2], chunk_size, chunk_size)),
      loga_c,
      high_prec=True,
      out_dtype=jnp.float32,
  )
  pi = jnp.exp(jnp.minimum(lam, 0.0))
  rhs = jnp.concatenate(
      [
          vh_c.astype(orig_dtype),
          (kh_c.astype(jnp.float32) * pi).astype(orig_dtype),
      ],
      axis=-1,
  )
  m_mat, z_sol = _build_and_solve(qh_c, k_c, kh_c, lam, rhs, leaf_size, orig_dtype, use_high_prec)

  q_hat_pi = qh_c.astype(jnp.float32) * pi
  pi_end = pi[..., -1, :]
  # End-of-chunk decayed keys k_tilde[s] = exp(lam_C - lam_s) * k[s].
  k_tilde = (k_c.astype(jnp.float32) * jnp.exp(jnp.minimum(lam[..., -1:, :] - lam, 0.0))).astype(orig_dtype)

  # Because jax.lax.scan requires chunk affine operators ahead of the state
  # loop, materialize [M; K_tilde^T] @ [U, Y] across all chunks in parallel.
  prop = _mxu(
      jnp.concatenate([m_mat, jnp.swapaxes(k_tilde, -1, -2)], axis=-2),
      z_sol,
      high_prec=use_high_prec,
      out_dtype=jnp.float32,
  )
  mu = prop[..., :chunk_size, :d_v]
  k_tilde_u = prop[..., chunk_size:, :d_v]
  my = prop[..., :chunk_size, d_v:]
  k_tilde_y = prop[..., chunk_size:, d_v:]

  a_state = pi_end[..., None] * jnp.eye(d_k, dtype=jnp.float32) - k_tilde_y
  p_read = jnp.concatenate([(q_hat_pi - my).astype(orig_dtype), a_state.astype(orig_dtype)], axis=-2)
  p_bias = jnp.concatenate([mu, k_tilde_u], axis=-2)

  # Cross-chunk state scan: evaluates both chunk output and next state in one
  # packed [C + d_k, d_k] @ [d_k, d_v] GEMM per chunk.
  def _scan_step(state: Array, xs: tuple[Array, Array]) -> tuple[Array, Array]:
    packed = _mxu(xs[0], state, high_prec=use_high_prec, out_dtype=jnp.float32) + xs[1]
    next_state = packed[..., chunk_size:, :]
    chunk_out = packed[..., :chunk_size, :].astype(orig_dtype)
    return next_state, chunk_out

  s_final, out_c = jax.lax.scan(_scan_step, s_init, (p_read, p_bias))
  if head_major:
    out = jnp.moveaxis(out_c, 0, 2).reshape(batch, num_heads, padded_len, d_v)[:, :, :seq_len, :]
  else:
    out = jnp.transpose(out_c, (1, 0, 3, 2, 4)).reshape(batch, padded_len, num_heads, d_v)[:, :seq_len, :, :]
  out = jax_sequential.apply_output_epilogue(
      out,
      rms_scale=rms_scale,
      rms_eps=rms_eps,
      out_gate=out_gate,
      head_major=head_major,
  )
  return out, (s_final if output_final_state else None)
