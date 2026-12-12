# Copyright 2026 Google LLC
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

"""Adapts local, expert-sorted MaxText buffers to JAX-AITER grouped GEMMs."""

import jax
from jax import numpy as jnp

_TILE = 256
_SCALE_BLOCK = 32


def _ops():
  try:
    import jax_aiter.ops.moe_mxfp4 as mx_ops  # pylint: disable=import-outside-toplevel
  except ModuleNotFoundError as exc:
    if exc.name not in ("jax_aiter", "jax_aiter.ops", "jax_aiter.ops.moe_mxfp4"):
      raise
    raise ImportError("Install a ROCm JAX-AITER build with MXFP4 MoE support to use the MXFP4 expert backend.") from exc
  return mx_ops


def _round_up(size):
  return (size + _TILE - 1) // _TILE * _TILE


def _row_indices(group_sizes, rows):
  """Maps compact rows to groups aligned for the weight-gradient kernel and back."""
  experts = group_sizes.shape[0]
  # Match ragged-dot semantics: only rows present in the input buffer participate.
  compact = jnp.minimum(jnp.cumsum(group_sizes, dtype=jnp.int32), rows)
  compact = jnp.concatenate((jnp.zeros(1, jnp.int32), compact))
  sizes = jnp.diff(compact)
  bounds = jnp.concatenate((jnp.zeros(1, jnp.int32), jnp.cumsum(_round_up(sizes), dtype=jnp.int32)))
  capacity = _round_up(rows + (_TILE - 1) * experts)

  def map_rows(count, starts, dst, dst_size):
    indices = jnp.arange(count, dtype=jnp.int32)
    expert = jnp.searchsorted(starts[1:], indices, side="right")
    safe_expert = jnp.minimum(expert, experts - 1)
    offset = indices - starts[safe_expert]
    valid = (expert < experts) & (offset < sizes[safe_expert])
    return jnp.where(valid, dst[safe_expert] + offset, dst_size)

  # The out-of-bounds index makes jnp.take fill with zero, including in its transpose.
  return bounds, map_rows(capacity, bounds, compact, rows), map_rows(rows, compact, bounds, capacity)


def _matmul(lhs, rhs, bounds):
  """lhs[M, K] @ rhs[E, K, N] for already padded operands."""
  ops = _ops()
  lhs_data, lhs_scales = ops.quantize_mxfp4_dim0(lhs)
  experts, k, n = rhs.shape
  rhs_data, rhs_scales = ops.quantize_mxfp4_dim0(rhs.swapaxes(1, 2).reshape(experts * n, k))
  return ops.grouped_mxfp4_fwd_da_wholeloop(
      lhs_data,
      rhs_data.reshape(experts, n, k // 2),
      lhs_scales,
      rhs_scales.reshape(experts, n, k // _SCALE_BLOCK),
      bounds,
  )


@jax.custom_vjp
def _matmul_with_grad(lhs, rhs, bounds):
  return _matmul(lhs, rhs, bounds)


def _matmul_fwd(lhs, rhs, bounds):
  return _matmul(lhs, rhs, bounds), (lhs, rhs, bounds)


def _matmul_bwd(residuals, dy):
  lhs, rhs, bounds = residuals
  dx = _matmul(dy, rhs.swapaxes(1, 2), bounds)
  ops = _ops()
  dy_data, dy_scales = ops.quantize_mxfp4_dim1(dy)
  lhs_data, lhs_scales = ops.quantize_mxfp4_dim1(lhs)
  dw = ops.grouped_mxfp4_dw_wholeloop(dy_data, dy_scales, lhs_data, lhs_scales, bounds)
  return dx, dw.swapaxes(1, 2), None


_matmul_with_grad.defvjp(_matmul_fwd, _matmul_bwd)


def grouped_gemm(lhs, rhs, group_sizes):
  """Differentiable MXFP4 grouped GEMM; returns compact rows with the unused tail zeroed.

  The operands are BF16 [rows, K] and [experts, K, N]. `group_sizes` contains
  the nonnegative number of consecutive input rows for each local expert.
  JAX-AITER expects aligned features, and its weight-gradient kernel also
  needs each expert's row range aligned. Both are zero padded locally.
  """
  if lhs.ndim != 2 or rhs.ndim != 3 or lhs.shape[1] != rhs.shape[1]:
    raise ValueError(f"Expected matching lhs[rows, K] and rhs[experts, K, N], got {lhs.shape} and {rhs.shape}")
  experts, k, n = rhs.shape
  if not (experts and k and n) or group_sizes.shape != (experts,):
    raise ValueError("MXFP4 grouped GEMM needs nonempty expert weights and one group size per expert.")
  if lhs.dtype != jnp.bfloat16 or rhs.dtype != jnp.bfloat16:
    raise TypeError("MXFP4 grouped GEMM requires BF16 operands.")
  if lhs.shape[0] == 0:
    return jnp.zeros((0, n), dtype=lhs.dtype)

  bounds, to_padded, to_compact = _row_indices(group_sizes, lhs.shape[0])
  lhs = jnp.take(lhs, to_padded, axis=0, mode="fill", fill_value=0)
  lhs = jnp.pad(lhs, ((0, 0), (0, -k % _TILE)))
  rhs = jnp.pad(rhs, ((0, 0), (0, -k % _TILE), (0, -n % _TILE)))
  output = _matmul_with_grad(lhs, rhs, bounds)[:, :n]
  return jnp.take(output, to_compact, axis=0, mode="fill", fill_value=0)
