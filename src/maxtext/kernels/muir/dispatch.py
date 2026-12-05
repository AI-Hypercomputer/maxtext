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

"""Unified operator dispatch for Muir linear attention kernels."""

from collections.abc import Callable
from typing import Literal, TypeAlias

import jax
import jax.numpy as jnp
from maxtext.kernels.muir import jax_chunkwise
from maxtext.kernels.muir import jax_sequential
from maxtext.kernels.muir import pl_chunkwise

Array = jax.Array
Implementation: TypeAlias = Literal["pl_chunkwise", "jax_chunkwise", "jax_sequential"]
RecurrenceFn: TypeAlias = Callable[..., tuple[Array, Array | None]]


def _resolve_implementation(
    implementation: Implementation | None,
) -> Implementation:
  """Selects the default implementation for the active JAX backend."""
  if implementation is not None:
    return implementation
  if jax.default_backend() == "tpu":
    return "pl_chunkwise"
  return "jax_chunkwise"


def muir_chunkwise(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    v_hat: Array,
    log_alpha: Array,
    *,
    init_state: Array | None = None,
    output_final_state: bool = False,
    chunk_size: int = 256,
    high_prec: bool | None = None,
    rms_scale: Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: Array | None = None,
    head_major: bool = True,
    implementation: Implementation | None = None,
    kernel_fn: RecurrenceFn | None = None,
    interpret: bool | None = None,
    rematerialize: bool = False,
) -> tuple[Array, Array | None]:
  """Evaluates Muir recurrence on premerged query, key, value, and gate inputs.

  Dispatches between the fused VMEM Pallas kernel (``"pl_chunkwise"``), the pure
  JAX boundary-pivoted chunkwise solver (``"jax_chunkwise"``), and the token
  sequential JAX oracle (``"jax_sequential"``), or delegates to an explicit
  custom ``kernel_fn`` callable when provided.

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
    chunk_size: Chunk length ``C`` (default ``256``).
    high_prec: Optional MXU precision override. Passing ``None`` selects
      ``True`` for ``float32`` inputs and ``False`` for ``bfloat16`` inputs.
    rms_scale: Optional per-head RMSNorm weight ``[V]`` or ``[H, V]``.
    rms_eps: Epsilon for optional per-head RMSNorm (default ``1e-5``).
    out_gate: Optional pre-SiLU output gate matching ``v_hat.shape``.
    head_major: When ``True`` (default), sequence inputs and returned ``out``
      use hardware-optimal ``[B, H, T, D]`` head-major layout; when ``False``,
      token-major ``[B, T, H, D]`` layout.
    implementation: Backend implementation name. Passing ``None`` selects
      ``"pl_chunkwise"`` on TPU devices and ``"jax_chunkwise"`` on CPU/GPU.
    kernel_fn: Optional custom kernel callable accepting ``(q_hat, k, k_hat,
      v_hat, log_alpha)`` and keyword arguments ``init_state``,
      ``output_final_state``, ``chunk_size``, ``high_prec``, ``rms_scale``,
      ``rms_eps``, ``out_gate``, and ``head_major``. Passing ``None`` uses
      ``implementation`` dispatch.
    interpret: Optional Pallas interpret override when running
      ``"pl_chunkwise"``. Passing ``None`` selects ``True`` on CPU and ``False``
      on TPU.
    rematerialize: When ``True`` under ``"pl_chunkwise"``, recomputes
      intra-chunk inverse blocks and carries in backward instead of saving
      forward HBM residuals (default ``False``).

  Returns:
    Pair ``(out, s_final)`` where ``out`` matches ``v_hat.shape`` and
    dtype ``v_hat.dtype``, and ``s_final`` has shape ``[B, H, K, V]`` in
    ``float32`` when ``output_final_state`` is ``True``, or ``None`` otherwise.
  """
  if kernel_fn is not None:
    return kernel_fn(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        init_state=init_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        high_prec=high_prec,
        rms_scale=rms_scale,
        rms_eps=rms_eps,
        out_gate=out_gate,
        head_major=head_major,
    )

  impl = _resolve_implementation(implementation)
  if impl == "pl_chunkwise":
    return pl_chunkwise.muir_pl_chunkwise(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        init_state=init_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        high_prec=high_prec,
        interpret=interpret,
        rematerialize=rematerialize,
        rms_scale=rms_scale,
        rms_eps=rms_eps,
        out_gate=out_gate,
        head_major=head_major,
    )
  if impl == "jax_chunkwise":
    return jax_chunkwise.muir_jax_chunkwise(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        init_state=init_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        high_prec=high_prec,
        rms_scale=rms_scale,
        rms_eps=rms_eps,
        out_gate=out_gate,
        head_major=head_major,
    )
  if impl == "jax_sequential":
    return jax_sequential.muir_jax_sequential_premerged(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        init_state=init_state,
        output_final_state=output_final_state,
        rms_scale=rms_scale,
        rms_eps=rms_eps,
        out_gate=out_gate,
        head_major=head_major,
    )
  raise ValueError(
      f"Unknown implementation {implementation!r}; expected 'pl_chunkwise', " "'jax_chunkwise', or 'jax_sequential'."
  )


def muir_attention(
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
    chunk_size: int = 256,
    high_prec: bool | None = None,
    rms_scale: Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: Array | None = None,
    head_major: bool = True,
    implementation: Implementation | None = None,
    kernel_fn: RecurrenceFn | None = None,
    interpret: bool | None = None,
    rematerialize: bool = False,
) -> tuple[Array, Array | None]:
  """Evaluates Muir linear attention from raw queries, keys, values, and gates.

  Applies optional float32 L2 normalization to ``q`` and ``k``, folds the
  matched filter gain ``gamma``, erase gate ``beta``, and write gate
  ``write_gate`` into ``(q_hat, k_norm, k_hat, v_hat)``, and delegates to
  ``muir_chunkwise``. Scalar ``d_k ** -0.5`` query scaling is omitted because
  L2 normalized queries already have unit norm and downstream per head RMSNorm
  is invariant to positive scalar rescaling of the readout.

  Args:
    q: Queries of shape ``[B, H, T, K]`` (or ``[B, T, H, K]`` if
      ``head_major=False``).
    k: Keys matching ``q.shape``.
    v: Values of shape ``[B, H, T, V]`` (or ``[B, T, H, V]`` if
      ``head_major=False``).
    log_alpha: Per channel non positive log retention matching ``q.shape``.
    beta: Per channel erase gate ``b_t`` in ``(0, 2)`` broadcastable to
      ``q.shape``.
    write_gate: Optional per channel write gate ``w_t`` in ``(0, 1)``
      broadcastable to ``v.shape``. Passing ``None`` uses unit write weight.
    gamma: Optional matched filter query gain broadcastable to ``q.shape``.
      Passing ``None`` uses unit gain ``1.0``.
    use_qk_l2norm: Whether to L2 normalize ``q`` and ``k`` in float32.
    init_state: Optional initial recurrent state ``[B, H, K, V]``. Passing
      ``None`` starts from zeros.
    output_final_state: Whether to return the final recurrent state. Passing
      ``False`` returns ``None`` as the second tuple element.
    chunk_size: Chunk size ``C`` (default ``256``).
    high_prec: Optional MXU precision override. Passing ``None`` defaults to
      ``True`` for ``float32`` and ``False`` for ``bfloat16``.
    rms_scale: Optional per-head RMSNorm weight ``[V]`` or ``[H, V]``.
    rms_eps: Epsilon for optional per-head RMSNorm (default ``1e-5``).
    out_gate: Optional pre-SiLU output gate matching ``v.shape``.
    head_major: When ``True``, sequence tensors use ``[B, H, T, D]`` layout.
    implementation: Backend implementation name, or ``None`` for auto dispatch.
    kernel_fn: Optional custom kernel callable overriding ``implementation``.
      Passing ``None`` uses ``implementation``.
    interpret: Optional Pallas interpret override. Passing ``None`` selects
      ``True`` on CPU and ``False`` on TPU.
    rematerialize: When ``True`` under ``"pl_chunkwise"``, recomputes
      intra-chunk inverse blocks and carries in backward instead of saving
      forward HBM residuals (default ``False``).

  Returns:
    Pair ``(out, s_final)`` matching ``muir_chunkwise``.
  """
  q_work = jax_sequential.l2_normalize(q) if use_qk_l2norm else q.astype(jnp.float32)
  k_work = jax_sequential.l2_normalize(k) if use_qk_l2norm else k.astype(jnp.float32)

  if gamma is not None:
    q_work = q_work * gamma.astype(jnp.float32)
  q_hat = q_work.astype(v.dtype)
  k_norm = k_work.astype(v.dtype)
  k_hat = (k_work * beta.astype(jnp.float32)).astype(v.dtype)
  if write_gate is None:
    v_hat = v
  else:
    v_hat = (v.astype(jnp.float32) * write_gate.astype(jnp.float32)).astype(v.dtype)

  return muir_chunkwise(
      q_hat,
      k_norm,
      k_hat,
      v_hat,
      log_alpha,
      init_state=init_state,
      output_final_state=output_final_state,
      chunk_size=chunk_size,
      high_prec=high_prec,
      rms_scale=rms_scale,
      rms_eps=rms_eps,
      out_gate=out_gate,
      head_major=head_major,
      implementation=implementation,
      kernel_fn=kernel_fn,
      interpret=interpret,
      rematerialize=rematerialize,
  )
