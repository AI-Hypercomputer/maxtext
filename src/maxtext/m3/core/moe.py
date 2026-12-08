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

"""Shared routed-expert execution, load-balancing statistics, and overlap hooks.

Model modules own router score computation (softmax, sigmoid, group-limited
top-k, routing bias, shared experts) and pass selected `(weights, indices)` to
a frozen `MoEExecutor` resolved from `(config, sharding)` at construction:

    self.executor = moe.moe_from_config(config, self.sharding)
    ...
    out = self.executor(x, weights, indices, wi_0, wi_1, wo)
    # or for fused (E, D, 2*M) / (E, D, 2, M) gate_up projections:
    out = self.executor.fused(x, weights, indices, gate_up_proj, down_proj)
    # or for non-gated (E, D, M) / (E, M, D) experts (`jax.Array` or MXFP4 `qwix.QArray`):
    out = self.executor.ungated(x, weights, indices, up_proj, down_proj, post_expert_norm_weight=norm_w)

Resolving `PartitionSpec` axes from `Sharding` at construction avoids reading
`jax.typeof(x).sharding` at trace time, which reports replicated `P(None, ...)`
on `Auto` mesh axes inside `jax.jit` and `ScannedLayers`. Because `MoEExecutor`
is a frozen dataclass of hashable primitives, Flax NNX treats it as a static
attribute across `nnx.split`, `nnx.merge`, `jax.jit`, and layer scan transforms.
"""

from collections.abc import Callable
import contextlib
import dataclasses
import functools
import math
from typing import Any, Literal

# pylint: disable=too-many-positional-arguments

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from maxtext.m3.core import kernels
from maxtext.m3.core.sharding import DefaultSharding, MeshAxes, Sharding, TensorType

ExecutorKind = Literal["dense", "ragged_dot", "gmm_v2", "tokamax"]
SHARDED_EXECUTOR_KINDS: tuple[str, ...] = ("gmm_v2", "tokamax")

_COMBINE_DTYPE = jnp.float32
_TOKAMAX_M_ALIGN = 256
_TOKAMAX_KN_ALIGN = 128
_MXFP4_BLOCK_SIZE = 32
_MXFP4_SCALE_DTYPES: tuple[Any, ...] = (jnp.float8_e8m0fnu, jnp.bfloat16, jnp.float32)
_VALID_MXFP4_QTYPES: tuple[Any, ...] = (None, jnp.float4_e2m1fn, jnp.dtype(jnp.float4_e2m1fn), "mxfp4")
_W4A16_BWD_ERROR = "W4A16 MXFP4 grouped matmul is forward-only on TPU; use BF16 weights for training."


def _relu2(z: jax.Array) -> jax.Array:
  """Squared ReLU expert activation."""
  return jnp.square(jax.nn.relu(z))


def _align_up(value: int, multiple: int) -> int:
  """Rounds `value` up to a positive multiple of `multiple`."""
  return max(multiple, ((int(value) + multiple - 1) // multiple) * multiple)


def _validate_dropless_buffer_factor(value: Any, *, field_name: str = "dropless_buffer_factor") -> float:
  """Validates a dropless receive-buffer factor (`-1.0` auto, `0.0` unbounded, or `> 0.0`)."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"{field_name} must be a float (-1.0, 0.0, or > 0.0); got {value!r}.")
  val = float(value)
  if not math.isfinite(val) or (val < 0.0 and val != -1.0):
    raise ValueError(
        f"{field_name} must be -1.0 (auto: 2.0 when ep_size >= 8, unbounded when ep_size < 8), "
        f"0.0 (unbounded), or > 0.0; got {value!r}."
    )
  return val


# ==============================================================================
# Permutation & grouped-matmul primitives
# ==============================================================================


@jax.custom_vjp
def _permute_rows(inputs: jax.Array, perm: jax.Array) -> jax.Array:
  """Permutes axis 0 by bijection `perm` with gather-only inverse VJP."""
  return inputs[perm]


def _permute_rows_fwd(inputs: jax.Array, perm: jax.Array) -> tuple[jax.Array, jax.Array]:
  return inputs[perm], perm


def _permute_rows_bwd(perm: jax.Array, grad: jax.Array) -> tuple[jax.Array, None]:
  return grad[jnp.argsort(perm)], None


_permute_rows.defvjp(_permute_rows_fwd, _permute_rows_bwd)


# ==============================================================================
# W4A16 MXFP4 expert weights (`qwix.QArray`, block-32 scales)
# ==============================================================================


def _is_qarray(w: Any) -> bool:
  """Returns True when `w` is a `qwix.QArray`; imports `qwix` only for non-`jax.Array` inputs."""
  if isinstance(w, jax.Array):
    return False
  import qwix  # pylint: disable=import-outside-toplevel

  return isinstance(w, qwix.QArray)


def _expert_weight_shape(w: Any) -> tuple[int, ...]:
  """Returns the logical shape of a `jax.Array` or `qwix.QArray` expert weight."""
  return tuple(w.qvalue.shape) if _is_qarray(w) else tuple(w.shape)


def _validate_mxfp4_weight(w: Any, name: str) -> None:
  """Validates an `(E, K, N)` `float4_e2m1fn` `QArray` with `(E, K // 32, N)` block scales."""
  if w.zero_point is not None:
    raise ValueError(f"{name}: MXFP4 QArray must have zero_point=None.")
  if w.qtype not in _VALID_MXFP4_QTYPES:
    raise ValueError(f"{name}: MXFP4 qtype must be None, float4_e2m1fn, or 'mxfp4'; got {w.qtype!r}.")
  if w.qvalue.dtype != jnp.float4_e2m1fn:
    raise ValueError(f"{name}: MXFP4 qvalue dtype must be float4_e2m1fn; got {w.qvalue.dtype}.")
  if w.scale.dtype not in _MXFP4_SCALE_DTYPES:
    raise ValueError(f"{name}: MXFP4 scale dtype must be float8_e8m0fnu, bfloat16, or float32; got {w.scale.dtype}.")
  if w.qvalue.ndim != 3:
    raise ValueError(f"{name}: MXFP4 qvalue must be 3D (E, K, N); got {w.qvalue.shape}.")
  e, k, n = w.qvalue.shape
  if k % _MXFP4_BLOCK_SIZE != 0:
    raise ValueError(f"{name}: contraction dim K={k} must be divisible by block_size={_MXFP4_BLOCK_SIZE}.")
  if w.scale.shape != (e, k // _MXFP4_BLOCK_SIZE, n):
    raise ValueError(f"{name}: MXFP4 scale shape must be {(e, k // _MXFP4_BLOCK_SIZE, n)}; got {w.scale.shape}.")


def _dequantize_mxfp4(qvalue: jax.Array, scale: jax.Array, out_dtype: Any) -> jax.Array:
  """Dequantizes `(E, K, N)` MXFP4 weights with `(E, K // 32, N)` block scales."""
  e, k, n = qvalue.shape
  num_blocks = scale.shape[1]
  blocks = qvalue.astype(jnp.float32).reshape(e, num_blocks, k // num_blocks, n)
  return (blocks * scale.astype(jnp.float32)[:, :, None, :]).reshape(e, k, n).astype(out_dtype)


def _w4a16_bwd(*_: Any) -> None:
  raise NotImplementedError(_W4A16_BWD_ERROR)


def _forward_only_w4a16(fn: Callable[..., jax.Array], *args: Any) -> jax.Array:
  """Calls `fn(*args)` and raises `NotImplementedError` if differentiated.

  The TPU kernel has no backward, so CPU fallbacks are equally forward-only.
  """
  fwd_only = jax.custom_vjp(fn)
  fwd_only.defvjp(lambda *a: (fn(*a), None), _w4a16_bwd)
  return fwd_only(*args)


def _normalize_mxfp4_weight(w: Any) -> Any:
  """Normalizes valid MXFP4 `QArray.qtype` values to `jnp.float4_e2m1fn` for Tokamax."""
  if w.qtype is not jnp.float4_e2m1fn:
    return dataclasses.replace(w, qtype=jnp.float4_e2m1fn)
  return w


def _mxfp4_tpu_ragged_dot(
    lhs: jax.Array,
    rhs: Any,
    group_sizes: jax.Array,
    *,
    out_dtype: Any,
    precision: jax.lax.Precision | None = None,
) -> jax.Array:
  """TPU W4A16 grouped matmul via Tokamax `gmm_v2` (block-32 VMEM dequant to `lhs.dtype`)."""
  import tokamax  # pylint: disable=import-outside-toplevel

  eff_prec = _matmul_precision(lhs.dtype) if precision is None else precision
  rhs_norm = _normalize_mxfp4_weight(rhs)
  with _pallas_matmul_precision_context(lhs.dtype, force_fp32=eff_prec == jax.lax.Precision.HIGHEST):
    return tokamax.ragged_dot(
        lhs,
        rhs_norm,
        group_sizes,
        precision=eff_prec,
        preferred_element_type=out_dtype,
        implementation="mosaic_tpu_v2",
    )


def _matmul_precision(dtype: Any) -> jax.lax.Precision:
  """Returns single-pass MXU `DEFAULT` for `bfloat16` and `HIGHEST` otherwise."""
  if jnp.dtype(dtype) == jnp.dtype(jnp.bfloat16):
    return jax.lax.Precision.DEFAULT
  return jax.lax.Precision.HIGHEST


def _pallas_matmul_precision_context(dtype: Any, *, force_fp32: bool = False) -> contextlib.AbstractContextManager[Any]:
  """Enables `float32` MXU passes inside Pallas `gmm_v2`/`tgmm_v2` on `float32` inputs or `HIGHEST` precision."""
  if force_fp32 or jnp.dtype(dtype) == jnp.dtype(jnp.float32):
    return jax.default_matmul_precision("float32")
  return contextlib.nullcontext()


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def _pallas_grouped_matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    backend_kind: str,
    is_tpu: bool,
    out_dtype: Any,
    precision: jax.lax.Precision | None = None,
) -> jax.Array:
  """Runs grouped matmul `lhs @ rhs[g]` on the TPU `gmm_v2` backend."""
  eff_prec = _matmul_precision(lhs.dtype) if precision is None else precision
  group_sizes_i32 = group_sizes.astype(jnp.int32)
  valid_count = jnp.sum(group_sizes_i32)
  valid_rows = (jnp.arange(lhs.shape[0], dtype=jnp.int32) < valid_count)[:, None]
  lhs_safe = jnp.where(valid_rows, lhs, jnp.zeros((), dtype=lhs.dtype))

  if backend_kind == "gmm_v2":
    if not is_tpu:
      out = jax.lax.ragged_dot(
          lhs_safe,
          rhs,
          group_sizes_i32,
          precision=eff_prec,
          preferred_element_type=jnp.float32,
      ).astype(out_dtype)
      return jnp.where(valid_rows, out, jnp.zeros((), dtype=out_dtype))

    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as gmm_v2  # pylint: disable=import-outside-toplevel

    m, k = lhs.shape
    _, _, n = rhs.shape
    m_pad = _align_up(m, _TOKAMAX_M_ALIGN)
    k_pad = _align_up(k, _TOKAMAX_KN_ALIGN)
    n_pad = _align_up(n, _TOKAMAX_KN_ALIGN)
    lhs_pad = jnp.pad(lhs_safe, ((0, m_pad - m), (0, k_pad - k)))
    rhs_pad = jnp.pad(rhs, ((0, 0), (0, k_pad - k), (0, n_pad - n)))
    with _pallas_matmul_precision_context(lhs.dtype, force_fp32=eff_prec == jax.lax.Precision.HIGHEST):
      out_pad = gmm_v2.gmm_v2(
          lhs=lhs_pad,
          rhs=rhs_pad,
          group_sizes=group_sizes_i32,
          rhs_scale=None,
          tile_info=gmm_v2.calculate_tiling,
          preferred_element_type=out_dtype,
          maybe_quantize_lhs=False,
      )
    out = out_pad[:m, :n].astype(out_dtype)
    return jnp.where(valid_rows, out, jnp.zeros((), dtype=out_dtype))

  raise ValueError(f"Unsupported Pallas grouped matmul backend {backend_kind!r}.")


def _pallas_grouped_matmul_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    backend_kind: str,
    is_tpu: bool,
    out_dtype: Any,
    precision: jax.lax.Precision | None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
  """Forward pass for `_pallas_grouped_matmul` custom VJP."""
  out = _pallas_grouped_matmul(lhs, rhs, group_sizes, backend_kind, is_tpu, out_dtype, precision)
  return out, (lhs, rhs, group_sizes.astype(jnp.int32))


def _pallas_grouped_matmul_bwd(
    backend_kind: str,
    is_tpu: bool,
    out_dtype: Any,
    precision: jax.lax.Precision | None,
    residuals: tuple[jax.Array, jax.Array, jax.Array],
    grad: jax.Array,
) -> tuple[jax.Array, jax.Array, None]:
  """Backward pass for the TPU `gmm_v2` / `tgmm_v2` grouped matmuls."""
  lhs, rhs, group_sizes = residuals
  eff_prec = _matmul_precision(lhs.dtype) if precision is None else precision
  m, k = lhs.shape
  num_groups, _, n = rhs.shape
  valid_count = jnp.sum(group_sizes)
  valid_rows = (jnp.arange(m, dtype=jnp.int32) < valid_count)[:, None]
  lhs_safe = jnp.where(valid_rows, lhs, jnp.zeros((), dtype=lhs.dtype))

  if backend_kind == "gmm_v2":
    if not is_tpu:
      prec = eff_prec
      _, vjp_fn = jax.vjp(
          lambda l, r: jax.lax.ragged_dot(
              l,
              r,
              group_sizes,
              precision=prec,
              preferred_element_type=jnp.float32,
          ).astype(out_dtype),
          lhs_safe,
          rhs,
      )
      grad_safe = jnp.where(valid_rows, grad.astype(out_dtype), jnp.zeros((), dtype=out_dtype))
      dlhs, drhs = vjp_fn(grad_safe)
      dlhs = jnp.where(valid_rows, dlhs, jnp.zeros((), dtype=lhs.dtype))
      return dlhs, drhs, None

    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as gmm_v2  # pylint: disable=import-outside-toplevel
    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as tgmm_v2  # pylint: disable=import-outside-toplevel

    m_pad = _align_up(m, _TOKAMAX_M_ALIGN)
    k_pad = _align_up(k, _TOKAMAX_KN_ALIGN)
    n_pad = _align_up(n, _TOKAMAX_KN_ALIGN)
    lhs_pad = jnp.pad(lhs_safe, ((0, m_pad - m), (0, k_pad - k)))
    rhs_pad = jnp.pad(rhs, ((0, 0), (0, k_pad - k), (0, n_pad - n)))
    grad_safe = jnp.where(valid_rows, grad.astype(lhs.dtype), jnp.zeros((), dtype=lhs.dtype))
    grad_pad = jnp.pad(grad_safe, ((0, m_pad - m), (0, n_pad - n)))
    kernel_transpose_rhs = jax.dtypes.itemsize_bits(rhs_pad.dtype) >= 8
    dlhs_rhs = rhs_pad if kernel_transpose_rhs else rhs_pad.swapaxes(1, 2)
    with _pallas_matmul_precision_context(lhs.dtype, force_fp32=eff_prec == jax.lax.Precision.HIGHEST):
      dlhs_pad = gmm_v2.gmm_v2(
          lhs=grad_pad,
          rhs=dlhs_rhs,
          group_sizes=group_sizes,
          rhs_scale=None,
          tile_info=gmm_v2.calculate_tiling,
          preferred_element_type=lhs_pad.dtype,
          maybe_quantize_lhs=False,
          transpose_rhs=kernel_transpose_rhs,
      )
      drhs_pad = tgmm_v2.tgmm_v2(
          lhs=lhs_pad,
          rhs=grad_pad,
          group_sizes=group_sizes,
          num_actual_groups=num_groups,
          rhs_scale=None,
          precision=eff_prec,
          preferred_element_type=rhs_pad.dtype,
          tile_info=tgmm_v2.calculate_tgmm_tiling,
      )
    dlhs = jnp.where(valid_rows, dlhs_pad[:m, :k].astype(lhs.dtype), jnp.zeros((), dtype=lhs.dtype))
    return dlhs, drhs_pad[:, :k, :n].astype(rhs.dtype), None

  raise ValueError(f"Unsupported Pallas grouped matmul backend {backend_kind!r}.")


_pallas_grouped_matmul.defvjp(_pallas_grouped_matmul_fwd, _pallas_grouped_matmul_bwd)


def _tokamax_ragged_dot_call(
    lhs_pad: jax.Array,
    rhs_pad: jax.Array,
    group_sizes: Any,
    out_dtype: Any,
    precision: jax.lax.Precision,
) -> jax.Array:
  import tokamax  # pylint: disable=import-outside-toplevel

  return tokamax.ragged_dot(
      lhs=lhs_pad,
      rhs=rhs_pad,
      group_sizes=group_sizes,
      preferred_element_type=out_dtype,
      precision=precision,
      implementation="mosaic",
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _tokamax_ragged_dot(
    lhs_pad: jax.Array,
    rhs_pad: jax.Array,
    group_sizes: jax.Array,
    m_pad: int,
    out_dtype: Any,
    precision: jax.lax.Precision,
) -> jax.Array:
  """Calls `tokamax.ragged_dot` and enforces operand tangent dtypes in backward."""
  import tokamax  # pylint: disable=import-outside-toplevel

  return _tokamax_ragged_dot_call(lhs_pad, rhs_pad, tokamax.RaggedDotGroupSizes(group_sizes, m_pad), out_dtype, precision)


def _tokamax_ragged_dot_fwd(
    lhs_pad: jax.Array,
    rhs_pad: jax.Array,
    group_sizes: jax.Array,
    m_pad: int,
    out_dtype: Any,
    precision: jax.lax.Precision,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
  """Forward rule for `_tokamax_ragged_dot` preserving `(lhs_pad, rhs_pad, group_sizes)`."""
  import tokamax  # pylint: disable=import-outside-toplevel

  out = _tokamax_ragged_dot_call(lhs_pad, rhs_pad, tokamax.RaggedDotGroupSizes(group_sizes, m_pad), out_dtype, precision)
  return out, (lhs_pad, rhs_pad, group_sizes)


def _tokamax_ragged_dot_bwd(
    m_pad: int,
    out_dtype: Any,
    precision: jax.lax.Precision,
    residuals: tuple[jax.Array, jax.Array, jax.Array],
    grad: jax.Array,
) -> tuple[jax.Array, jax.Array, None]:
  """Backward rule for `_tokamax_ragged_dot` casting operand tangents to input dtypes."""
  # Tokamax's Mosaic VJP can return `drhs` in `preferred_element_type` (e.g., f32) instead of
  # `rhs.dtype` (bf16), which fails `jax.lax.cond` cotangent dtype matching in overflow rounds.
  # Pass plain `group_sizes` (not `RaggedDotGroupSizes`, whose tree_unflatten rejects `object()`
  # sentinels under `jax.lax.cond` + `jax.checkpoint`) into `jax.vjp`.
  del m_pad
  lhs_pad, rhs_pad, group_sizes = residuals
  _, vjp_fn = jax.vjp(
      lambda l, r: _tokamax_ragged_dot_call(l, r, group_sizes, out_dtype, precision),
      lhs_pad,
      rhs_pad,
  )
  dlhs, drhs = vjp_fn(grad)
  return dlhs.astype(lhs_pad.dtype), drhs.astype(rhs_pad.dtype), None


_tokamax_ragged_dot.defvjp(_tokamax_ragged_dot_fwd, _tokamax_ragged_dot_bwd)


def grouped_matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    backend: str = "ragged_dot",
    is_tpu: bool = False,
    preferred_element_type: Any = None,
    precision: jax.lax.Precision | None = None,
    cast_tangent_dtypes: bool = False,
) -> jax.Array:
  """Grouped matmul dispatcher across `ragged_dot`, `gmm_v2`, and `tokamax`.

  `rhs` may be an MXFP4 `qwix.QArray` (forward-only): TPU `gmm_v2`/`tokamax`
  run Tokamax `mosaic_tpu_v2`; other backends dequantize to `lhs.dtype`.
  """
  if backend not in ("ragged_dot", "gmm_v2", "tokamax"):
    raise ValueError(f"Unknown grouped matmul backend {backend!r}; expected 'ragged_dot', 'gmm_v2', or 'tokamax'.")

  eff_prec = _matmul_precision(lhs.dtype) if precision is None else precision
  out_dtype = jnp.dtype(lhs.dtype if preferred_element_type is None else preferred_element_type)
  group_sizes_i32 = group_sizes.astype(jnp.int32)
  valid_rows = (jnp.arange(lhs.shape[0], dtype=jnp.int32) < jnp.sum(group_sizes_i32))[:, None]
  lhs_safe = jnp.where(valid_rows, lhs, jnp.zeros((), dtype=lhs.dtype))

  if _is_qarray(rhs):
    if backend != "ragged_dot" and is_tpu:
      matmul = functools.partial(_mxfp4_tpu_ragged_dot, out_dtype=out_dtype, precision=eff_prec)
    else:

      def matmul(lhs_in: jax.Array, rhs_in: Any, sizes: jax.Array) -> jax.Array:
        rhs_deq = _dequantize_mxfp4(rhs_in.qvalue, rhs_in.scale, lhs_in.dtype)
        out = jax.lax.ragged_dot(lhs_in, rhs_deq, sizes, precision=eff_prec, preferred_element_type=jnp.float32)
        return out.astype(out_dtype)

    out = _forward_only_w4a16(matmul, lhs_safe, rhs, group_sizes_i32)
    return jnp.where(valid_rows, out, jnp.zeros((), dtype=out_dtype))

  if backend == "ragged_dot" or not is_tpu:
    out = jax.lax.ragged_dot(
        lhs_safe,
        rhs,
        group_sizes_i32,
        precision=eff_prec,
        preferred_element_type=jnp.float32,
    ).astype(out_dtype)
    return jnp.where(valid_rows, out, jnp.zeros((), dtype=out_dtype))

  if backend == "tokamax":
    import tokamax  # pylint: disable=import-outside-toplevel

    m, k = lhs.shape
    _, _, n = rhs.shape
    m_pad = _align_up(m, _TOKAMAX_M_ALIGN)
    k_pad = _align_up(k, _TOKAMAX_KN_ALIGN)
    n_pad = _align_up(n, _TOKAMAX_KN_ALIGN)
    lhs_pad = jnp.pad(lhs_safe, ((0, m_pad - m), (0, k_pad - k)))
    rhs_pad = jnp.pad(rhs, ((0, 0), (0, k_pad - k), (0, n_pad - n)))
    if cast_tangent_dtypes and (out_dtype != lhs_pad.dtype or out_dtype != rhs_pad.dtype):
      out_pad = _tokamax_ragged_dot(
          lhs_pad,
          rhs_pad,
          group_sizes_i32,
          m_pad,
          out_dtype,
          eff_prec,
      )
    else:
      out_pad = _tokamax_ragged_dot_call(
          lhs_pad,
          rhs_pad,
          tokamax.RaggedDotGroupSizes(group_sizes_i32, m_pad),
          out_dtype,
          eff_prec,
      )
    out = out_pad[:m, :n].astype(out_dtype)
    return jnp.where(valid_rows, out, jnp.zeros((), dtype=out_dtype))

  return _pallas_grouped_matmul(lhs, rhs, group_sizes_i32, backend, is_tpu, out_dtype, eff_prec)


# ==============================================================================
# Executor descriptor & config resolution
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class MoEExecutor:
  """Static routed-expert execution descriptor resolved from `(config, sharding)`."""

  kind: ExecutorKind = "dense"
  batch: MeshAxes = None
  experts: MeshAxes = None
  mlp: MeshAxes = None
  capacity_factor: float = -1.0
  ragged_buffer_factor: float = -1.0
  dropless_buffer_factor: float = -1.0
  use_ragged_sort: bool = False
  length: MeshAxes = None

  def __post_init__(self) -> None:
    _validate_dropless_buffer_factor(self.dropless_buffer_factor)
    if self.ragged_buffer_factor > 0.0 and self.dropless_buffer_factor > 0.0:
      raise ValueError("ragged_buffer_factor > 0 and dropless_buffer_factor > 0 cannot both be set.")
    if self.capacity_factor > 0.0 and self.dropless_buffer_factor > 0.0:
      raise ValueError("capacity_factor > 0 and dropless_buffer_factor > 0 cannot both be set.")

  def __call__(
      self,
      x: jax.Array,
      weights: jax.Array,
      indices: jax.Array,
      wi_0: jax.Array,
      wi_1: jax.Array,
      wo: jax.Array,
      *,
      activation: Callable[[jax.Array], jax.Array] = jax.nn.silu,
      swiglu_limit: float | None = None,
  ) -> jax.Array:
    """Executes routed experts with separate `(wi_0, wi_1, wo)` projections."""
    return routed_experts(
        x,
        weights,
        indices,
        wi_0,
        wi_1,
        wo,
        executor=self,
        activation=activation,
        swiglu_limit=swiglu_limit,
    )

  def fused(
      self,
      x: jax.Array,
      weights: jax.Array,
      indices: jax.Array,
      gate_up_proj: jax.Array,
      down_proj: jax.Array,
      *,
      activation: Callable[[jax.Array], jax.Array] = jax.nn.silu,
      swiglu_limit: float | None = None,
  ) -> jax.Array:
    """Executes routed experts with 3D `(E, D, 2*M)` or 4D `(E, D, 2, M)` `gate_up_proj`."""
    return routed_experts_fused(
        x,
        weights,
        indices,
        gate_up_proj,
        down_proj,
        executor=self,
        activation=activation,
        swiglu_limit=swiglu_limit,
    )

  def ungated(
      self,
      x: jax.Array,
      weights: jax.Array,
      indices: jax.Array,
      up_proj: Any,
      down_proj: Any,
      *,
      activation: Callable[[jax.Array], jax.Array] = _relu2,
      post_expert_norm_weight: jax.Array | None = None,
      post_expert_norm_eps: float = 1e-12,
  ) -> jax.Array:
    """Executes non-gated `(E, D, M)` / `(E, M, D)` experts with optional pre-combine per-expert RMSNorm."""
    return routed_experts_ungated(
        x,
        weights,
        indices,
        up_proj,
        down_proj,
        executor=self,
        activation=activation,
        post_expert_norm_weight=post_expert_norm_weight,
        post_expert_norm_eps=post_expert_norm_eps,
    )


DENSE = MoEExecutor("dense")
RAGGED_DOT = MoEExecutor("ragged_dot")


_EP_PARALLELISM_ATTRS: tuple[str, ...] = ("ici_expert_parallelism", "dcn_expert_parallelism")
_TP_PARALLELISM_ATTRS: tuple[str, ...] = (
    "ici_tensor_parallelism",
    "dcn_tensor_parallelism",
    "ici_tensor_sequence_parallelism",
    "dcn_tensor_sequence_parallelism",
)

_UNSUPPORTED_BOOL_OFF_MOE_FIELDS: tuple[str, ...] = (
    "use_random_routing",
    "use_te_grouped_gemm",
    "te_moe_block",
    "te_moe_disable_cudnn_gmm_fusion",
    "te_moe_quantize_before_fsdp_all_gather",
    "fp8_moe",
    "fp8_moe_fake_quant",
    "moe_flat_fsdp_weights",
    "shard_exp_on_fsdp",
    "shard_embed_moe_on_fsdp",
    "use_2d_fsdp_sharding",
    "moe_fsdp_use_two_stage_all_gather",
    "moe_wo_fsdp_on_mlp",
    "moe_use_fused_gmm3d",
    "moe_dispatch_no_expert_sharding",
    "moe_use_megatron_seq_aux_loss",
    "moe_exclude_padding_from_routing",
    "float32_gate_logits",
    "merge_gating_gmm",
    "moe_pin_sparse_core_all_gathers",
    "moe_pin_sparse_core_ep_all_gathers",
    "moe_pin_sparse_core_fsdp_all_gathers",
    "moe_pin_sparse_core_fsdp_all_gathers_fwd_only",
    "moe_quantize_token_all_gather",
    "moe_accumulate_chunk_wgrad",
    "moe_accumulate_wi_dlhs",
    "moe_gmm_v2_dlhs_transpose_rhs",
    "moe_gmm_v2_tail_chunks",
    "moe_bwd_prequant_before_unsort",
    "moe_combine_bwd_direct_qarray",
    "moe_3d_dlhs_partial_sum",
    "moe_chunk_barrier",
    "moe_log_max_load_ratio",
    "log_required_ragged_buffer_factor",
    "router_topk_matmul_vjp",
    "moe_topk_before_ep_all_gather",
    "moe_tc_ragged_sort",
    "moe_tc_ragged_weights_on_activation",
    "moe_tc_ragged_3d_gmm",
    "moe_tc_ragged_3d_dispatch",
    "moe_tc_window_routing",
    "moe_use_direct_token_gather",
    "moe_packed_routing_sort",
    "moe_tc_routing_offload_free",
    "moe_unsliced_prefused_wi",
    "prefuse_moe_weights",
    "moe_tc_combine",
    "moe_tc_permute",
    "use_gather_mosaic_kernel",
    "ragged_sort_use_single_sparsecore",
    "ragged_unsort_spread_masked_indices",
    "ragged_gather_fallback",
    "ragged_gather_reduce_fallback",
    "use_gmm_v2_heuristic_tiling",
    "defer_small_all_reduces",
    "use_batch_split_schedule",
    "use_manual_quantization",
    "moe_fused_gmm3d_prequant_dy",
    "moe_fused_gmm3d_early_dwo_rs",
    "moe_fused_gmm3d_sc_routed_gather",
    "moe_fused_gmm3d_exact_topk_combine",
    "moe_fused_gmm3d_exact_topk_out_2d",
    "moe_fused_gmm3d_inv_perm_combine",
    "moe_fused_gmm3d_relayout_x_2d_to_3d",
    "moe_fused_gmm3d_fused_quant_relayout",
    "moe_fused_gmm3d_overlap_dcoeffs_scatter",
)

_UNSUPPORTED_BOOL_ON_MOE_FIELDS: tuple[str, ...] = (
    "float32_weight_sum",
    "use_custom_sort_vjp",
    "moe_tc_ragged_mask_padding",
    "moe_fused_gmm3d_gmm_combine",
    "moe_fused_gmm3d_split_gate_bwd",
    "moe_fused_gmm3d_split_dw_gate",
)

_UNSUPPORTED_EMPTY_STR_MOE_FIELDS: tuple[str, ...] = (
    "te_gmm_quantization",
    "moe_quantize_combine_bwd_method",
    "moe_quantize_dispatch_fwd_method",
    "moe_quantize_combine_fwd_method",
    "moe_quantize_dispatch_bwd_method",
)

_UNSUPPORTED_ENUM_STR_MOE_FIELDS: dict[str, str] = {
    "moe_weight_quantization_granularity": "per_channel",
    "moe_routing_index_math": "sort",
}

_UNSUPPORTED_FLOAT_MOE_FIELDS: dict[str, float] = {
    "eval_ragged_buffer_factor": -1.0,
    "first_phase_ragged_buffer_factor": 0.0,
}

_UNSUPPORTED_INT_MOE_FIELDS: dict[str, int] = {
    "te_ep_overflow_check_every_n_steps": 20,
    "num_moe_token_chunks": 1,
    "num_moe_emb_chunks": 0,
    "expert_replicas_per_device": 0,
    "expert_replica_max_send": 4,
    "retry_dropless_first_steps": 0,
    "batch_split_factor": 1,
    "moe_wi_ag_latency_ns": 0,
    "moe_fsdp_all_gather_sparse_core_id": 0,
    "moe_ep_all_gather_sparse_core_id": 1,
    "moe_tc_ragged_gather_block_size": 1024,
    "moe_tc_ragged_reduce_block_size": 896,
    "moe_tc_ragged_flatten_block_size": 0,
    "moe_tc_combine_block_tokens": 256,
    "moe_tc_combine_expert_chunks": 1,
    "moe_tc_combine_col_chunks": 1,
    "moe_tc_permute_block_tokens": 512,
    "moe_tc_permute_expert_chunks": 1,
    "moe_tc_permute_col_chunks": 1,
    "moe_fused_gmm3d_gate_tile_m": 768,
    "moe_fused_gmm3d_gate_tile_k": 1024,
    "moe_fused_gmm3d_dgrad_tile_rows": 256,
    "moe_fused_gmm3d_dgrad_bucket_rows": 128,
    "moe_fused_gmm3d_dgrad_tile_n": 512,
    "moe_fused_gmm3d_dx_tile_m": 512,
    "moe_fused_gmm3d_dx_tile_k": 3072,
    "moe_fused_gmm3d_dx_tile_n": 2048,
    "moe_fused_gmm3d_dw_tile_k": 1024,
    "moe_fused_gmm3d_dgrad_tile_k": 1024,
    "moe_fused_gmm3d_wgrad_schedule_mode": 0,
    "ragged_gather_cost_estimate_flops": -1,
    "ragged_gather_reduce_cost_estimate_flops": -1,
    "ragged_gather_cost_estimate_bytes_accessed": -1,
    "ragged_gather_reduce_cost_estimate_bytes_accessed": -1,
    "wi_tile_fwd_batch_seq": 512,
    "wi_tile_fwd_embed_dim": 1024,
    "wi_tile_fwd_mlp_dim": 1024,
    "eval_wi_tile_fwd_batch_seq": 512,
    "eval_wi_tile_fwd_embed_dim": 1024,
    "eval_wi_tile_fwd_mlp_dim": 1024,
    "wi_tile_dlhs_batch_seq": 512,
    "wi_tile_dlhs_embed_dim": 1024,
    "wi_tile_dlhs_mlp_dim": 1024,
    "wi_tile_drhs_batch_seq": 512,
    "wi_tile_drhs_embed_dim": 1024,
    "wi_tile_drhs_mlp_dim": 1024,
    "wo_tile_fwd_batch_seq": 512,
    "wo_tile_fwd_embed_dim": 1024,
    "wo_tile_fwd_mlp_dim": 1024,
    "eval_wo_tile_fwd_batch_seq": 512,
    "eval_wo_tile_fwd_embed_dim": 1024,
    "eval_wo_tile_fwd_mlp_dim": 1024,
    "wo_tile_dlhs_batch_seq": 512,
    "wo_tile_dlhs_embed_dim": 1024,
    "wo_tile_dlhs_mlp_dim": 1024,
    "wo_tile_drhs_batch_seq": 512,
    "wo_tile_drhs_embed_dim": 1024,
    "wo_tile_drhs_mlp_dim": 1024,
}


def _parallelism_product(config: Any, *attrs: str) -> int:
  """Returns the product of positive (> 1) parallelism attributes on `config`."""
  size = 1
  for attr in attrs:
    val = int(getattr(config, attr, 1) or 1)
    if val > 1:
      size *= val
  return size


def _has_auto_parallelism(config: Any, *attrs: str) -> bool:
  """Returns whether any parallelism attribute in `attrs` uses a negative auto-fill sentinel (`-1`)."""
  for attr in attrs:
    raw = getattr(config, attr, 1)
    if raw is not None and int(raw) < 0:
      return True
  return False


def _active_mesh_or_none(mesh: Any = None) -> Any | None:
  """Returns `mesh` if provided and non-empty, else the active abstract or concrete JAX mesh."""
  if mesh is not None and not getattr(mesh, "empty", False):
    return mesh
  abstract_mesh = jax.sharding.get_abstract_mesh()
  if not abstract_mesh.empty:
    return abstract_mesh
  try:
    concrete_mesh = jax.sharding.get_mesh()
  except ValueError:
    concrete_mesh = None
  if concrete_mesh is not None and not getattr(concrete_mesh, "empty", False):
    return concrete_mesh
  return None


def _is_moe_dropless_fallback_set(val: Any) -> bool:
  """Returns whether `moe_dropless_fallback` is set to a non-default active mode."""
  if val is None:
    return False
  if isinstance(val, str):
    return val.strip().lower() not in ("", "none")
  return True


def unsupported_moe_settings(config: Any) -> dict[str, Any]:
  """Returns legacy MoE knobs set to non-default values on `config` that m3 does not implement."""
  unsupported: dict[str, Any] = {}
  for field in _UNSUPPORTED_BOOL_OFF_MOE_FIELDS:
    if bool(getattr(config, field, False)):
      unsupported[field] = getattr(config, field)
  for field in _UNSUPPORTED_BOOL_ON_MOE_FIELDS:
    val = getattr(config, field, True)
    if val is not None and not bool(val):
      unsupported[field] = val
  for field in _UNSUPPORTED_EMPTY_STR_MOE_FIELDS:
    val = getattr(config, field, "")
    if _is_moe_dropless_fallback_set(val):
      unsupported[field] = val
  for field, default_str in _UNSUPPORTED_ENUM_STR_MOE_FIELDS.items():
    val = getattr(config, field, default_str)
    if val is not None and (not isinstance(val, str) or val.strip().lower() != default_str):
      unsupported[field] = val
  for field, default_flt in _UNSUPPORTED_FLOAT_MOE_FIELDS.items():
    val = getattr(config, field, default_flt)
    if val is not None and (isinstance(val, bool) or float(val) != default_flt):
      unsupported[field] = val
  for field, default_int in _UNSUPPORTED_INT_MOE_FIELDS.items():
    val = getattr(config, field, default_int)
    if val is not None and (isinstance(val, bool) or val != default_int):
      unsupported[field] = val
  fallback = getattr(config, "moe_dropless_fallback", None)
  if _is_moe_dropless_fallback_set(fallback):
    unsupported["moe_dropless_fallback"] = fallback
  return unsupported


def _resolve_executor_kind(config: Any) -> ExecutorKind:
  """Resolves `MoEExecutor.kind` following legacy MoE backend flag precedence."""
  # Legacy precedence (`layers/moe.py:3098-3189`, `megablox/ops.py:320-346`, `configs/types.py:7956`):
  # `sparse_matmul=False` runs dense einsum; `use_gmm_v2` requires `use_tokamax_gmm`; `use_tokamax_gmm=True`
  # selects `"gmm_v2"` when `use_gmm_v2=True` else `"tokamax"` (even if `megablox=True`); `megablox=True` without
  # `use_tokamax_gmm` selects the legacy Megablox kernel, which m3 refuses rather than remapping to `gmm_v2`.
  sparse_matmul = bool(getattr(config, "sparse_matmul", True))
  use_tokamax_gmm = bool(getattr(config, "use_tokamax_gmm", False))
  use_gmm_v2 = bool(getattr(config, "use_gmm_v2", False))
  megablox = bool(getattr(config, "megablox", False))

  if use_gmm_v2 and not use_tokamax_gmm:
    raise ValueError("use_gmm_v2=True requires use_tokamax_gmm=True.")
  if not sparse_matmul:
    return "dense"
  if use_tokamax_gmm and use_gmm_v2:
    return "gmm_v2"
  if use_tokamax_gmm:
    return "tokamax"
  if megablox:
    raise ValueError(
        "m3 MoE does not implement the legacy Megablox kernel (megablox=True with use_tokamax_gmm=False). "
        "Set use_tokamax_gmm=True and use_gmm_v2=True for Tokamax GMM v2 (sharded EP/TP on TPU), "
        "use_tokamax_gmm=True and use_gmm_v2=False for Tokamax v1 ragged_dot, or "
        "megablox=False for jax.lax.ragged_dot (EP=1, TP=1)."
    )
  return "ragged_dot"


def _require_sharded_gmm_for_ep_or_tp(
    config: Any,
    *,
    mesh: Any = None,
    sharding: Sharding | None = None,
) -> None:
  """Rejects unsharded `ragged_dot` when EP or TP exceeds 1, uses `-1` auto-fill, or shards in the active mesh."""
  ep_cfg = _parallelism_product(config, *_EP_PARALLELISM_ATTRS)
  tp_cfg = _parallelism_product(config, *_TP_PARALLELISM_ATTRS)
  ep_auto = _has_auto_parallelism(config, *_EP_PARALLELISM_ATTRS)
  tp_auto = _has_auto_parallelism(config, *_TP_PARALLELISM_ATTRS)

  mesh_ep = 1
  mesh_tp = 1
  active_mesh = _active_mesh_or_none(mesh)
  if active_mesh is not None:
    shape = getattr(active_mesh, "shape", {})
    mesh_ep = max(mesh_ep, int(shape.get("expert", 1) or 1))
    mesh_tp = max(
        mesh_tp,
        int(shape.get("tensor", 1) or 1) * int(shape.get("tensor_sequence", 1) or 1),
    )
    if sharding is not None:
      wi_spec = sharding("wi_0", ("experts", "expert_embed", "expert_mlp"), TensorType.WEIGHT)
      mesh_ep = max(mesh_ep, kernels.mesh_axis_size(active_mesh, wi_spec[0]))
      mesh_tp = max(mesh_tp, kernels.mesh_axis_size(active_mesh, wi_spec[2]))

  if ep_cfg > 1 or tp_cfg > 1 or ep_auto or tp_auto or mesh_ep > 1 or mesh_tp > 1:
    raise ValueError(
        "Expert parallelism (expert > 1 or -1 auto-fill) or tensor parallelism (tensor > 1 or -1 auto-fill) "
        "with sparse_matmul=True requires a sharded GMM backend (gmm_v2 or tokamax) so tokens dispatch via "
        "shard_map without all-gathering expert weights."
    )


def _validate_executor_backend_config(
    config: Any,
    *,
    mesh: Any = None,
    allow_sharded_ragged_dot: bool = False,
) -> ExecutorKind:
  """Validates resolved MoE backend flags against `use_ragged_sort` and EP/TP."""
  use_ragged_sort = bool(getattr(config, "use_ragged_sort", False))
  kind = _resolve_executor_kind(config)
  if use_ragged_sort and kind not in SHARDED_EXECUTOR_KINDS:
    raise ValueError("use_ragged_sort=True requires sparse_matmul=True with a sharded GMM backend (gmm_v2 or tokamax).")
  if kind == "ragged_dot" and not allow_sharded_ragged_dot:
    _require_sharded_gmm_for_ep_or_tp(config, mesh=mesh)
  return kind


def resolve_dropless_buffer_factor(
    dropless_buffer_factor: float,
    ep_size: int,
    *,
    capacity_factor: float = -1.0,
    ragged_buffer_factor: float = -1.0,
) -> float:
  """Resolves effective dropless receive-buffer factor (`0.0` when unbounded/disabled)."""
  dropless_buffer_factor = _validate_dropless_buffer_factor(dropless_buffer_factor)
  if dropless_buffer_factor == 0.0 or ep_size <= 1:
    return 0.0
  if dropless_buffer_factor == -1.0:
    if ep_size >= 8 and capacity_factor <= 0.0 and ragged_buffer_factor <= 0.0:
      return 2.0
    return 0.0
  if dropless_buffer_factor >= float(ep_size):
    return 0.0
  return float(dropless_buffer_factor)


def _extract_dropless_buffer_factor(config: Any) -> float:
  """Extracts and validates `moe_dropless_buffer_factor` from `config`."""
  raw_dbf = getattr(config, "moe_dropless_buffer_factor", -1.0)
  if raw_dbf is None:
    return -1.0
  return _validate_dropless_buffer_factor(raw_dbf, field_name="moe_dropless_buffer_factor")


def validate_moe_config(
    config: Any,
    *,
    check_executor_backend: bool = True,
    require_moe: bool = False,
    mesh: Any = None,
    allow_sharded_ragged_dot: bool = False,
) -> None:
  """Validates m3 MoE configuration fields, failing closed on unsupported modes."""
  num_experts = int(getattr(config, "num_experts", 1) or 1)
  capacity_factor = float(getattr(config, "capacity_factor", -1.0))
  ragged_buffer_factor = float(getattr(config, "ragged_buffer_factor", -1.0))
  dropless_buffer_factor = _extract_dropless_buffer_factor(config)
  use_ragged_sort = bool(getattr(config, "use_ragged_sort", False))
  use_ring_of_experts = bool(getattr(config, "use_ring_of_experts", False))

  if capacity_factor == 0.0:
    raise ValueError("capacity_factor cannot be 0.0; set < 0 for dropless routing or > 0 for capacity dropping.")
  if ragged_buffer_factor == 0.0:
    raise ValueError("ragged_buffer_factor cannot be 0.0; set < 0 for worst-case buffer or > 0 to bound buffer size.")
  if ragged_buffer_factor > 0.0 and dropless_buffer_factor > 0.0:
    raise ValueError("ragged_buffer_factor > 0 and moe_dropless_buffer_factor > 0 cannot both be set.")
  if capacity_factor > 0.0 and dropless_buffer_factor > 0.0:
    raise ValueError("capacity_factor > 0 and moe_dropless_buffer_factor > 0 cannot both be set.")

  unsupported = unsupported_moe_settings(config)
  if unsupported:
    raise ValueError(f"m3 MoE does not support {unsupported} (see m3/README.md).")

  if bool(getattr(config, "use_gmm_v2", False)) and not bool(getattr(config, "use_tokamax_gmm", False)):
    raise ValueError("use_gmm_v2=True requires use_tokamax_gmm=True.")

  if not require_moe and num_experts <= 1 and not use_ragged_sort and not use_ring_of_experts:
    return

  if use_ring_of_experts:
    raise NotImplementedError(
        "m3 MoE uses ragged_all_to_all expert parallelism; use_ring_of_experts=True is not supported."
    )
  if not check_executor_backend:
    unwired = {
        field: getattr(config, field)
        for field in ("use_tokamax_gmm", "use_gmm_v2", "use_ragged_sort")
        if bool(getattr(config, field, False))
    }
    if dropless_buffer_factor != -1.0:
      unwired["moe_dropless_buffer_factor"] = dropless_buffer_factor
    if unwired:
      raise ValueError(
          f"Model {getattr(config, 'model_name', '<unknown>')!r} does not use MoEExecutor yet; "
          f"m3 cannot apply {unwired}."
      )
    return

  _validate_executor_backend_config(config, mesh=mesh, allow_sharded_ragged_dot=allow_sharded_ragged_dot)


def moe_from_config(
    config: Any,
    sharding: Sharding | None = None,
    *,
    allow_sharded_ragged_dot: bool = False,
) -> MoEExecutor:
  """Resolves a static `MoEExecutor` from `config` and `sharding`."""
  active_mesh = _active_mesh_or_none()
  validate_moe_config(config, require_moe=True, mesh=active_mesh, allow_sharded_ragged_dot=allow_sharded_ragged_dot)
  sharding = sharding or DefaultSharding()

  capacity_factor = float(getattr(config, "capacity_factor", -1.0))
  ragged_buffer_factor = float(getattr(config, "ragged_buffer_factor", -1.0))
  dbf = _extract_dropless_buffer_factor(config)
  use_ragged_sort = bool(getattr(config, "use_ragged_sort", False))

  cap = capacity_factor if capacity_factor > 0.0 else -1.0
  rbf = ragged_buffer_factor if ragged_buffer_factor > 0.0 else -1.0

  kind = _resolve_executor_kind(config)
  if kind == "dense":
    return MoEExecutor(
        kind="dense",
        capacity_factor=cap,
        ragged_buffer_factor=rbf,
        dropless_buffer_factor=dbf,
    )

  if kind == "ragged_dot":
    if not allow_sharded_ragged_dot:
      _require_sharded_gmm_for_ep_or_tp(config, mesh=active_mesh, sharding=sharding)
    return MoEExecutor(
        kind="ragged_dot",
        capacity_factor=cap,
        ragged_buffer_factor=rbf,
        dropless_buffer_factor=dbf,
    )

  tokens_spec = sharding("moe_tokens", ("batch", "length", "embed"), TensorType.ACTIVATION)
  wi_spec = sharding("wi_0", ("experts", "expert_embed", "expert_mlp"), TensorType.WEIGHT)
  return MoEExecutor(
      kind=kind,
      batch=tokens_spec[0],
      experts=wi_spec[0],
      mlp=wi_spec[2],
      capacity_factor=cap,
      ragged_buffer_factor=rbf,
      dropless_buffer_factor=dbf,
      use_ragged_sort=use_ragged_sort,
      length=tokens_spec[1],
  )


def compute_ep_overflow_stats(  # public-api
    indices: jax.Array,
    num_experts: int,
    ep_size: int,
    dropless_buffer_factor: float = -1.0,
    *,
    num_ep_groups: int = 1,
    dtype: jax.typing.DTypeLike = jnp.float32,
) -> dict[str, Any]:
  """Computes per-EP-rank receive counts and overflow-round trigger statistics.

  Args:
    indices: Routing expert indices as 3D `(B, S, K)` partitioned across
      `num_ep_groups * ep_size` token shards (a single EP group slice when
      `num_ep_groups == 1`), 4D `(ep_size, B_loc, S, K)` for one EP group, or
      5D `(num_ep_groups, ep_size, B_loc, S, K)`.
    num_experts: Total number of routed experts (`E`).
    ep_size: Expert-parallel group size (`EP`).
    dropless_buffer_factor: Configured `moe_dropless_buffer_factor` (`-1.0` for auto).
    num_ep_groups: Number of independent EP groups across `data * fsdp` (`>= 1`).
  """
  if isinstance(num_ep_groups, bool) or num_ep_groups < 1:
    raise ValueError(f"num_ep_groups must be >= 1; got {num_ep_groups!r}.")
  if ep_size < 1 or num_experts % ep_size != 0:
    raise ValueError(f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size}).")
  eff_dbf = resolve_dropless_buffer_factor(dropless_buffer_factor, ep_size)
  e_loc = num_experts // ep_size
  idx = jnp.asarray(indices, dtype=jnp.int32)
  if idx.ndim == 3:
    total_shards = num_ep_groups * ep_size
    if idx.shape[0] % total_shards != 0:
      raise ValueError(
          f"Batch ({idx.shape[0]}) must be divisible by num_ep_groups * ep_size "
          f"({num_ep_groups} * {ep_size} = {total_shards})."
      )
    idx = jnp.reshape(idx, (num_ep_groups, ep_size, idx.shape[0] // total_shards, idx.shape[1], idx.shape[2]))
  elif idx.ndim == 4 and idx.shape[0] == ep_size:
    if num_ep_groups != 1:
      raise ValueError(f"4D (ep_size, B_loc, S, K) indices represent 1 EP group; got num_ep_groups={num_ep_groups}.")
    idx = idx[None, ...]
  elif idx.ndim == 5 and idx.shape[1] == ep_size:
    if num_ep_groups not in (1, idx.shape[0]):
      raise ValueError(f"5D indices leading axis ({idx.shape[0]}) must match num_ep_groups ({num_ep_groups}).")
  else:
    raise ValueError(
        f"Expected 3D (B, S, K), 4D (ep_size, B_loc, S, K), or 5D (G, ep_size, B_loc, S, K) indices; got {idx.shape}."
    )
  num_slots = int(idx.shape[2] * idx.shape[3] * idx.shape[4])
  row_align = max(1, 32 // jax.dtypes.itemsize_bits(jnp.dtype(dtype)))
  if eff_dbf > 0.0:
    dbf_cap = _align_up(max(1, int(math.ceil(num_slots * eff_dbf))), row_align)
    recv_buf_len = min(ep_size * num_slots, dbf_cap)
  else:
    recv_buf_len = ep_size * num_slots

  def _group_dst_counts(group_idx: jax.Array) -> jax.Array:
    flat = jnp.reshape(group_idx, (-1,))
    valid = (flat >= 0) & (flat < num_experts)
    safe = jnp.where(valid, flat, 0)
    exp_counts = jnp.bincount(safe, weights=valid.astype(jnp.int32), length=num_experts)
    return jnp.sum(jnp.reshape(exp_counts, (ep_size, e_loc)), axis=1)

  group_dst = jax.vmap(_group_dst_counts)(idx)
  dst_counts = group_dst[0] if group_dst.shape[0] == 1 else group_dst
  max_dst = int(jnp.max(group_dst))
  overflow_rounds = max(0, int(math.ceil(max_dst / recv_buf_len)) - 1) if max_dst > 0 else 0
  return {
      "effective_buffer_factor": eff_dbf,
      "num_slots_per_rank": num_slots,
      "recv_buf_len": recv_buf_len,
      "dst_counts": dst_counts,
      "max_dst_tokens": max_dst,
      "max_load_factor": float(max_dst) / float(max(num_slots, 1)),
      "overflow_triggered": bool(max_dst > recv_buf_len),
      "overflow_rounds": overflow_rounds,
      "tokens_dropped": 0,
  }


# ==============================================================================
# Load-balancing loss & dense combine helpers
# ==============================================================================


def combine_weights(weights: jax.Array, indices: jax.Array, num_experts: int) -> jax.Array:
  """Projects per-token top-k weights into a dense `(batch, length, num_experts)` table."""
  valid = (indices >= 0) & (indices < num_experts)
  safe_indices = jnp.where(valid, indices, 0)
  safe_weights = jnp.where(valid, weights, jnp.zeros_like(weights))
  return jnp.sum(jax.nn.one_hot(safe_indices, num_experts, dtype=weights.dtype) * safe_weights[..., None], axis=-2)


def load_balance_loss(
    indices: jax.Array,
    probs: jax.Array,
    *,
    weight: float = 1.0,
    mask: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
) -> jax.Array:
  """Switch-Transformer load-balance loss masking padding and binarizing `segment_ids`."""
  if probs.ndim != 3 or indices.ndim != 3 or probs.shape[:2] != indices.shape[:2]:
    raise ValueError(
        f"Expected 3D indices (B, S, K) and probs (B, S, E) with matching (B, S); "
        f"got indices={indices.shape}, probs={probs.shape}."
    )
  batch, length, num_experts = probs.shape
  top_k = indices.shape[-1]
  probs_f32 = probs.astype(jnp.float32)

  valid_slots = (indices >= 0) & (indices < num_experts)
  safe_indices = jnp.where(valid_slots, indices, 0)
  expert_mask = jax.nn.one_hot(safe_indices, num_experts, dtype=jnp.float32) * valid_slots[..., None].astype(jnp.float32)

  token_valid: jax.Array | None = None
  if mask is not None:
    if mask.shape != (batch, length):
      raise ValueError(f"mask shape {mask.shape} must match (batch, length)=({batch}, {length}).")
    token_valid = mask != 0
  if segment_ids is not None:
    if segment_ids.shape != (batch, length):
      raise ValueError(f"segment_ids shape {segment_ids.shape} must match (batch, length)=({batch}, {length}).")
    seg_valid = segment_ids != 0
    token_valid = seg_valid if token_valid is None else (token_valid & seg_valid)

  if token_valid is None:
    density = jnp.mean(jnp.sum(expert_mask, axis=2), axis=1) / top_k
    density_prob = jnp.mean(probs_f32, axis=1)
    return (jnp.mean(density * density_prob) * (num_experts**2) * float(weight)).astype(jnp.float32)

  m = token_valid.astype(jnp.float32)
  seq_counts = jnp.sum(m, axis=1, keepdims=True)
  safe_counts = jnp.maximum(seq_counts, 1.0)
  seq_active = (seq_counts[:, 0] > 0).astype(jnp.float32)

  masked_expert_mask = expert_mask * m[:, :, None, None]
  density = jnp.sum(masked_expert_mask, axis=(1, 2)) / (safe_counts * top_k)
  density_prob = jnp.sum(probs_f32 * m[:, :, None], axis=1) / safe_counts
  per_seq = jnp.mean(density * density_prob, axis=-1)
  active_denom = jnp.maximum(jnp.sum(seq_active), 1.0)
  return ((jnp.sum(per_seq * seq_active) / active_denom) * (num_experts**2) * float(weight)).astype(jnp.float32)


# ==============================================================================
# Expert MLP & EP dispatch/combine execution
# ==============================================================================


def _apply_gated_activation(
    gate: jax.Array,
    up: jax.Array,
    *,
    activation: Callable[[jax.Array], jax.Array],
    swiglu_limit: float | None,
    out_dtype: Any,
) -> jax.Array:
  """Computes `activation(gate) * up` with optional symmetric/upper SwiGLU clipping."""
  if swiglu_limit is not None and swiglu_limit > 0:
    limit = jnp.asarray(swiglu_limit, dtype=gate.dtype)
    gate = jnp.minimum(gate, limit)
    up = jnp.clip(up, -limit, limit)
  return (activation(gate) * up).astype(out_dtype)


def _truncate_slots_by_capacity(
    safe_idx: jax.Array,
    slot_valid: jax.Array,
    *,
    num_experts: int,
    expert_cap: int,
    prior_expert_counts: jax.Array | None = None,
) -> jax.Array:
  """Drops slots whose per-expert token-major rank exceeds `expert_cap` in O(M) memory."""
  num_slots = safe_idx.shape[0]
  sort_key = jnp.where(slot_valid, safe_idx, num_experts)
  order = jnp.argsort(sort_key, stable=True)
  counts = jnp.bincount(safe_idx, weights=slot_valid.astype(jnp.int32), length=num_experts).astype(jnp.int32)
  starts = jnp.cumsum(counts) - counts
  sorted_exp = safe_idx[order]
  rank_in_exp = jnp.arange(num_slots, dtype=jnp.int32) - starts[sorted_exp]
  if prior_expert_counts is not None:
    rank_in_exp = rank_in_exp + prior_expert_counts[sorted_exp]
  keep_sorted = slot_valid[order] & (rank_in_exp < int(expert_cap))
  return keep_sorted[jnp.argsort(order)]


def _truncate_slots_by_buffer(
    safe_idx: jax.Array,
    slot_valid: jax.Array,
    *,
    num_experts: int,
    buf_cap: int,
) -> jax.Array:
  """Keeps at most `buf_cap` valid slots in expert-sorted order."""
  num_slots = safe_idx.shape[0]
  if buf_cap >= num_slots:
    return slot_valid
  sort_key = jnp.where(slot_valid, safe_idx, num_experts)
  order = jnp.argsort(sort_key, stable=True)
  keep_sorted = slot_valid[order] & (jnp.arange(num_slots, dtype=jnp.int32) < int(buf_cap))
  return keep_sorted[jnp.argsort(order)]


truncate_slots_by_capacity = _truncate_slots_by_capacity  # public-api
truncate_slots_by_buffer = _truncate_slots_by_buffer  # public-api


def _ep_ragged_exchange(
    operand: jax.Array,
    out_len: int,
    counts_matrix: jax.Array,
    ep_id: jax.Array,
    ep_axis: str,
    *,
    is_tpu: bool,
) -> jax.Array:
  """Exchanges variable-length token slices across `ep_axis`.

  `counts_matrix[src, dst]` gives the number of rows sent from `src` to `dst`.
  On TPU, dispatches directly to `jax.lax.ragged_all_to_all` using sender-side
  destination offsets. On CPU (where XLA's CPU thunk emitter lacks
  `ragged-all-to-all`), computes the bit-identical `[out_len, d_dim]` buffer via
  token-only `jax.lax.all_to_all`.
  """
  ep_size = counts_matrix.shape[0]
  d_dim = operand.shape[1]
  send_sz = counts_matrix[ep_id]
  in_off = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(send_sz)[:-1]], axis=0)
  out_off_all = jnp.cumsum(
      jnp.concatenate([jnp.zeros((1, ep_size), dtype=jnp.int32), counts_matrix], axis=0),
      axis=0,
  )[:-1]
  out_off = out_off_all[ep_id]
  recv_sz = counts_matrix[:, ep_id]

  if is_tpu:
    out_buf = jnp.zeros((out_len, d_dim), dtype=operand.dtype)
    return jax.lax.ragged_all_to_all(
        operand,
        out_buf,
        in_off,
        send_sz,
        out_off,
        recv_sz,
        axis_name=ep_axis,
    )

  in_len = operand.shape[0]
  cap = max(1, min(int(in_len), int(out_len)))
  col = jnp.arange(cap, dtype=jnp.int32)[None, :]
  gather_idx = in_off[:, None] + col
  valid_send = col < send_sz[:, None]
  safe_gather = jnp.clip(gather_idx, 0, max(int(in_len) - 1, 0))
  staged = jnp.where(valid_send[:, :, None], operand[safe_gather], jnp.zeros((), dtype=operand.dtype))
  recvd = jax.lax.all_to_all(staged, ep_axis, split_axis=0, concat_axis=0)

  recv_ends = jnp.cumsum(recv_sz)
  recv_starts = recv_ends - recv_sz
  row_idx = jnp.arange(out_len, dtype=jnp.int32)
  src_idx = jnp.searchsorted(recv_ends, row_idx, side="right")
  valid_row = row_idx < recv_ends[-1]
  safe_src = jnp.minimum(src_idx, ep_size - 1)
  pos_in_src = jnp.clip(row_idx - recv_starts[safe_src], 0, cap - 1)
  return jnp.where(valid_row[:, None], recvd[safe_src, pos_in_src], jnp.zeros((), dtype=operand.dtype))


def _dense_effective_routing(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    *,
    num_experts: int,
    capacity_factor: float,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(weights, indices)` with capacity-dropped slots zeroed and marked `-1`."""
  if capacity_factor <= 0.0:
    return weights, indices
  batch, length, _ = x.shape
  top_k = indices.shape[-1]
  num_tokens = batch * length
  flat_idx = jnp.reshape(indices, (-1,)).astype(jnp.int32)
  slot_valid = (flat_idx >= 0) & (flat_idx < num_experts)
  safe_idx = jnp.where(slot_valid, flat_idx, 0)
  cap = max(1, int(math.ceil((num_tokens * top_k / num_experts) * capacity_factor)))
  slot_valid = _truncate_slots_by_capacity(safe_idx, slot_valid, num_experts=num_experts, expert_cap=cap)
  eff_indices = jnp.reshape(jnp.where(slot_valid, safe_idx, -1), indices.shape)
  eff_weights = jnp.reshape(jnp.where(slot_valid, jnp.reshape(weights, (-1,)), 0), weights.shape)
  return eff_weights, eff_indices


def _post_expert_rms_norm(y: jax.Array, scale: jax.Array, eps: float, out_dtype: Any) -> jax.Array:
  """FP32 RMSNorm over the last axis with direct `scale` (no `+1` offset) on `y` rounded to `out_dtype`."""
  y_f32 = y.astype(out_dtype).astype(jnp.float32)
  normed = y_f32 * jax.lax.rsqrt(jnp.mean(jnp.square(y_f32), axis=-1, keepdims=True) + eps)
  return (normed * scale.astype(jnp.float32)).astype(out_dtype)


def _apply_local_post_expert_norm(
    expert_out: jax.Array,
    group_sizes: jax.Array,
    norm_weight: jax.Array,
    *,
    eps: float,
    tp_axes: tuple[str, ...],
    out_dtype: Any,
) -> jax.Array:
  """Applies per-expert RMSNorm to expert-sorted rows, zeroing rows past `sum(group_sizes)`.

  `expert_out` is a row-parallel partial sum when `tp_axes` is non-empty, so it
  is reduced across `tp_axes` before the non-linear norm.
  """
  if tp_axes:
    expert_out = jax.lax.psum(expert_out, tp_axes)
  group_ends = jnp.cumsum(group_sizes.astype(jnp.int32))
  row_idx = jnp.arange(expert_out.shape[0], dtype=jnp.int32)
  row_expert = jnp.minimum(jnp.searchsorted(group_ends, row_idx, side="right"), group_sizes.shape[0] - 1)
  normed = _post_expert_rms_norm(expert_out, norm_weight[row_expert], eps, out_dtype)
  return jnp.where((row_idx < group_ends[-1])[:, None], normed, jnp.zeros((), dtype=out_dtype))


def _dense_separate(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    wi_0: jax.Array,
    wi_1: jax.Array,
    wo: jax.Array,
    *,
    num_experts: int,
    activation: Callable[[jax.Array], jax.Array],
    swiglu_limit: float | None,
    capacity_factor: float,
) -> jax.Array:
  """Runs every expert on every token and combines selected expert outputs."""
  eff_weights, eff_indices = _dense_effective_routing(
      x, weights, indices, num_experts=num_experts, capacity_factor=capacity_factor
  )
  table = combine_weights(eff_weights, eff_indices, num_experts)
  prec = _matmul_precision(x.dtype)
  gate = jnp.einsum("bse,neh->bsnh", x, wi_0, precision=prec)
  up = jnp.einsum("bse,neh->bsnh", x, wi_1, precision=prec)
  hidden = _apply_gated_activation(gate, up, activation=activation, swiglu_limit=swiglu_limit, out_dtype=x.dtype)
  weighted_hidden = (hidden.astype(_COMBINE_DTYPE) * table[..., None].astype(_COMBINE_DTYPE)).astype(wo.dtype)
  return jnp.einsum("bsnh,nhe->bse", weighted_hidden, wo, precision=prec, preferred_element_type=_COMBINE_DTYPE)


def _dense_fused(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    gate_up_proj: jax.Array,
    down_proj: jax.Array,
    *,
    num_experts: int,
    activation: Callable[[jax.Array], jax.Array],
    swiglu_limit: float | None,
    capacity_factor: float,
) -> jax.Array:
  """Dense reference execution for 3D `(E, D, 2*M)` or 4D `(E, D, 2, M)` `gate_up_proj`."""
  if gate_up_proj.ndim == 4:
    eff_weights, eff_indices = _dense_effective_routing(
        x, weights, indices, num_experts=num_experts, capacity_factor=capacity_factor
    )
    table = combine_weights(eff_weights, eff_indices, num_experts)
    prec = _matmul_precision(x.dtype)
    gu = jnp.einsum("bse,negh->bsngh", x, gate_up_proj, precision=prec)
    hidden = _apply_gated_activation(
        gu[..., 0, :], gu[..., 1, :], activation=activation, swiglu_limit=swiglu_limit, out_dtype=x.dtype
    )
    weighted_hidden = (hidden.astype(_COMBINE_DTYPE) * table[..., None].astype(_COMBINE_DTYPE)).astype(down_proj.dtype)
    return jnp.einsum("bsnh,nhe->bse", weighted_hidden, down_proj, precision=prec, preferred_element_type=_COMBINE_DTYPE)
  wi_0, wi_1 = jnp.split(gate_up_proj, 2, axis=-1)
  return _dense_separate(
      x,
      weights,
      indices,
      wi_0,
      wi_1,
      down_proj,
      num_experts=num_experts,
      activation=activation,
      swiglu_limit=swiglu_limit,
      capacity_factor=capacity_factor,
  )


def _dense_ungated(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    up_proj: Any,
    down_proj: Any,
    *,
    num_experts: int,
    activation: Callable[[jax.Array], jax.Array],
    capacity_factor: float,
    post_norm_weight: jax.Array | None = None,
    post_norm_eps: float = 1e-12,
) -> jax.Array:
  """Dense reference execution for non-gated `(E, D, M)` / `(E, M, D)` experts."""
  eff_weights, eff_indices = _dense_effective_routing(
      x, weights, indices, num_experts=num_experts, capacity_factor=capacity_factor
  )
  table = combine_weights(eff_weights, eff_indices, num_experts).astype(_COMBINE_DTYPE)
  prec = _matmul_precision(x.dtype)

  def _einsum(subscripts: str, lhs: jax.Array, rhs: Any, *, per_expert: bool = False, **kwargs: Any) -> jax.Array:
    def _dot(a: jax.Array, w: jax.Array) -> jax.Array:
      if per_expert:
        # vmap avoids XLA CPU DotThunk batched BF16xBF16->F32 UNIMPLEMENTED while matching RAGGED_DOT f32 combine.
        return jax.vmap(
            lambda hi, wi: jnp.einsum("bsh,he->bse", hi, wi, precision=prec, **kwargs), in_axes=(2, 0), out_axes=2
        )(a, w)
      return jnp.einsum(subscripts, a, w, precision=prec, **kwargs)

    if _is_qarray(rhs):
      return _forward_only_w4a16(lambda a, w: _dot(a, _dequantize_mxfp4(w.qvalue, w.scale, x.dtype)), lhs, rhs)
    return _dot(lhs, rhs)

  hidden = activation(_einsum("bse,neh->bsnh", x, up_proj)).astype(x.dtype)
  if post_norm_weight is None and not _is_qarray(down_proj):
    weighted_hidden = (hidden.astype(_COMBINE_DTYPE) * table[..., None]).astype(down_proj.dtype)
    return _einsum("bsnh,nhe->bse", weighted_hidden, down_proj, preferred_element_type=_COMBINE_DTYPE)
  if post_norm_weight is None:
    expert_out = _einsum("bsnh,nhe->bsne", hidden, down_proj, per_expert=True, preferred_element_type=_COMBINE_DTYPE)
    return jnp.sum(expert_out * table[..., None], axis=2)
  # The per-expert norm is non-linear, so router weights apply only after it.
  expert_out = _einsum("bsnh,nhe->bsne", hidden, down_proj)
  normed = _post_expert_rms_norm(expert_out, post_norm_weight, post_norm_eps, x.dtype)
  return jnp.sum(normed.astype(_COMBINE_DTYPE) * table[..., None], axis=2)


def _run_local_expert_mlp(
    sorted_x: jax.Array,
    projections: tuple[jax.Array, ...],
    group_sizes: jax.Array,
    *,
    fused: bool,
    matmul_fn: Callable[..., jax.Array],
    activation: Callable[[jax.Array], jax.Array],
    swiglu_limit: float | None,
    out_dtype: Any = None,
    gated: bool = True,
) -> jax.Array:
  """Runs gate/up (or non-gated up) + activation + down grouped matmuls on sorted rows."""
  if not gated:
    w_up, w_dn = projections
    hidden = activation(matmul_fn(sorted_x, w_up, group_sizes)).astype(sorted_x.dtype)
    return matmul_fn(hidden, w_dn, group_sizes, preferred_element_type=out_dtype)

  if fused:
    w_gu, w_dn = projections
    gate_up = matmul_fn(sorted_x, w_gu, group_sizes)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    hidden = _apply_gated_activation(
        gate,
        up,
        activation=activation,
        swiglu_limit=swiglu_limit,
        out_dtype=sorted_x.dtype,
    )
    return matmul_fn(hidden, w_dn, group_sizes, preferred_element_type=out_dtype)

  wi_0, wi_1, wo = projections
  gate = matmul_fn(sorted_x, wi_0, group_sizes)
  up = matmul_fn(sorted_x, wi_1, group_sizes)
  hidden = _apply_gated_activation(
      gate,
      up,
      activation=activation,
      swiglu_limit=swiglu_limit,
      out_dtype=sorted_x.dtype,
  )
  return matmul_fn(hidden, wo, group_sizes, preferred_element_type=out_dtype)


def _grouped_unsharded(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    projections: tuple[jax.Array, ...],
    *,
    fused: bool,
    num_experts: int,
    activation: Callable[[jax.Array], jax.Array],
    swiglu_limit: float | None,
    executor: MoEExecutor,
    backend: str = "ragged_dot",
    is_tpu: bool = False,
    gated: bool = True,
    post_norm_weight: jax.Array | None = None,
    post_norm_eps: float = 1e-12,
) -> jax.Array:
  """Portable `ragged_dot` grouped execution without `shard_map`."""
  if fused and projections[0].ndim == 4:
    w_gu_4d, w_dn = projections
    projections = (
        jnp.reshape(w_gu_4d, (w_gu_4d.shape[0], w_gu_4d.shape[1], 2 * w_gu_4d.shape[3])),
        w_dn,
    )

  batch, length, embed = x.shape
  top_k = indices.shape[-1]
  num_tokens = batch * length
  num_slots = num_tokens * top_k

  flat_idx = jnp.reshape(indices, (num_slots,)).astype(jnp.int32)
  flat_w = jnp.reshape(weights, (num_slots,))
  slot_valid = (flat_idx >= 0) & (flat_idx < num_experts)
  safe_idx = jnp.where(slot_valid, flat_idx, 0)

  if executor.capacity_factor > 0.0:
    cap = max(1, int(math.ceil((num_slots / num_experts) * executor.capacity_factor)))
    slot_valid = _truncate_slots_by_capacity(safe_idx, slot_valid, num_experts=num_experts, expert_cap=cap)
  if executor.ragged_buffer_factor > 0.0:
    buf_cap = max(1, int(math.ceil(num_slots * executor.ragged_buffer_factor)))
    slot_valid = _truncate_slots_by_buffer(safe_idx, slot_valid, num_experts=num_experts, buf_cap=buf_cap)

  sort_key = jnp.where(slot_valid, safe_idx, num_experts)
  perm = jnp.argsort(sort_key, stable=True)
  inv_perm = jnp.argsort(perm)
  group_sizes = jnp.bincount(safe_idx, weights=slot_valid.astype(jnp.int32), length=num_experts).astype(jnp.int32)
  valid_count = jnp.sum(group_sizes)

  slot_token_ids = jnp.repeat(jnp.arange(num_tokens, dtype=jnp.int32), top_k)
  slot_rows = jnp.reshape(x, (num_tokens, embed))[slot_token_ids]
  sorted_x = permute_ragged_rows(slot_rows, perm, valid_count, use_ragged_sort=executor.use_ragged_sort, is_tpu=is_tpu)
  sorted_x = jnp.where((jnp.arange(num_slots, dtype=jnp.int32) < valid_count)[:, None], sorted_x, 0)

  matmul_fn = functools.partial(
      grouped_matmul, backend=backend, is_tpu=is_tpu, cast_tangent_dtypes=post_norm_weight is not None
  )
  expert_out = _run_local_expert_mlp(
      sorted_x,
      projections,
      group_sizes,
      fused=fused,
      matmul_fn=matmul_fn,
      activation=activation,
      swiglu_limit=swiglu_limit,
      out_dtype=_COMBINE_DTYPE,
      gated=gated,
  )
  if post_norm_weight is not None:
    expert_out = _apply_local_post_expert_norm(
        expert_out, group_sizes, post_norm_weight, eps=post_norm_eps, tp_axes=(), out_dtype=x.dtype
    )
  unsorted_out = unpermute_ragged_rows(
      expert_out, inv_perm, num_slots, use_ragged_sort=executor.use_ragged_sort, is_tpu=is_tpu
  )
  eff_w = jnp.where(slot_valid, flat_w.astype(_COMBINE_DTYPE), 0.0)
  safe_out = jnp.where(slot_valid[:, None], unsorted_out.astype(_COMBINE_DTYPE), 0.0)
  weighted = safe_out * eff_w[:, None]
  combined = jnp.sum(jnp.reshape(weighted, (num_tokens, top_k, embed)), axis=1)
  return jnp.reshape(combined, (batch, length, embed))


def _can_use_sparsecore_ragged_sort(num_rows: int, hidden_size: int, dtype: Any) -> bool:
  """Returns True when SparseCore `ragged_sort` kernels support `(num_rows, hidden_size, dtype)` on the active TPU."""
  dt = jnp.dtype(dtype)
  if dt not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)):
    return False
  if num_rows <= 0 or hidden_size <= 0:
    return False
  if (num_rows * jax.dtypes.itemsize_bits(dt)) % 32 != 0:
    return False
  from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

  if not pltpu.is_tpu_device():
    return False
  try:
    tpu_info = pltpu.get_tpu_info()
  except ValueError:
    return False
  sc_info = tpu_info.sparse_core
  if sc_info is None:
    return False
  num_lanes = int(tpu_info.num_lanes)
  if hidden_size % num_lanes != 0:
    return False
  num_cores = int(sc_info.num_cores) * int(sc_info.num_subcores)
  num_simd_lanes = int(sc_info.num_lanes)
  preferred_num_stages = 4
  num_col_parts = 1
  while num_cores // num_col_parts > num_simd_lanes:
    next_col_parts = num_col_parts * 2
    if num_cores % next_col_parts != 0:
      break
    if hidden_size % (num_lanes * next_col_parts) != 0:
      break
    if hidden_size // (num_lanes * next_col_parts) < preferred_num_stages:
      break
    num_col_parts = next_col_parts
  return (num_cores // num_col_parts) <= num_simd_lanes


def permute_ragged_rows(  # public-api
    rows: jax.Array,
    perm: jax.Array,
    valid_count: jax.Array | int,
    *,
    use_ragged_sort: bool = False,
    is_tpu: bool = False,
) -> jax.Array:
  """Permutes `[num_rows, dim]` by `perm`, dispatching to SparseCore `a2a_ragged_sort` when eligible."""
  num_rows, d_dim = rows.shape
  if use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(num_rows, d_dim, rows.dtype):
    from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

    return ragged_sort.a2a_ragged_sort(rows, perm, valid_count)
  return _permute_rows(rows, perm)


def unpermute_ragged_rows(  # public-api
    rows: jax.Array,
    inv_perm: jax.Array,
    valid_end: jax.Array | int,
    *,
    use_ragged_sort: bool = False,
    is_tpu: bool = False,
) -> jax.Array:
  """Unpermutes `[num_rows, dim]` by `inv_perm`, dispatching to SparseCore `a2a_ragged_unsort` when eligible."""
  num_rows, d_dim = rows.shape
  if use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(num_rows, d_dim, rows.dtype):
    from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

    return ragged_sort.a2a_ragged_unsort(rows, inv_perm, valid_end)
  return _permute_rows(rows, inv_perm)


def _sharded_grouped(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    projections: tuple[jax.Array, ...],
    *,
    fused: bool,
    num_experts: int,
    activation: Callable[[jax.Array], jax.Array],
    swiglu_limit: float | None,
    executor: MoEExecutor,
    gated: bool = True,
    post_norm_weight: jax.Array | None = None,
    post_norm_eps: float = 1e-12,
) -> jax.Array:
  """Distributed `shard_map` execution supporting `EP >= 1`, `TP >= 1`, and `FSDP >= 1`."""
  mesh = kernels.mesh_in_scope()
  is_tpu = kernels.is_tpu_mesh(mesh)

  batch_ax = kernels.resolve_mesh_axes(mesh, executor.batch)
  experts_ax = kernels.resolve_mesh_axes(mesh, executor.experts)
  mlp_ax = kernels.resolve_mesh_axes(mesh, executor.mlp)

  batch_shards = kernels.mesh_axis_size(mesh, batch_ax)
  ep_size = kernels.mesh_axis_size(mesh, experts_ax)
  tp_size = kernels.mesh_axis_size(mesh, mlp_ax)
  ep_axes = kernels.mesh_axis_names(experts_ax)
  tp_axes = kernels.mesh_axis_names(mlp_ax)

  if len(ep_axes) > 1:
    raise NotImplementedError(f"Expert sharding supports at most one mesh axis; got {ep_axes}.")
  if x.shape[0] % batch_shards != 0:
    raise ValueError(f"Batch {x.shape[0]} does not divide over the {batch_shards} token shards of {batch_ax!r}.")
  if num_experts % ep_size != 0:
    raise ValueError(
        f"num_experts ({num_experts}) must be divisible by expert parallelism size ({ep_size}) on {experts_ax!r}."
    )

  if not gated:
    up_global, dn_global = projections
    is_4d_fused = False
    mlp_dim = _expert_weight_shape(up_global)[2]
    proj_specs: tuple[P, ...] = (P(experts_ax, None, mlp_ax), P(experts_ax, mlp_ax, None))
    if _is_qarray(dn_global) and mlp_dim % tp_size == 0 and (mlp_dim // tp_size) % _MXFP4_BLOCK_SIZE != 0:
      raise ValueError(
          f"MXFP4 down_proj per-TP-rank MLP dim ({mlp_dim // tp_size}) must be divisible by "
          f"block_size={_MXFP4_BLOCK_SIZE} so scale blocks do not straddle tensor-parallel shards."
      )
  elif fused:
    w_gu_global, w_dn_global = projections
    is_4d_fused = w_gu_global.ndim == 4
    if is_4d_fused:
      mlp_dim = w_gu_global.shape[3]
      proj_specs = (P(experts_ax, None, None, mlp_ax), P(experts_ax, mlp_ax, None))
    else:
      if tp_size > 1:
        raise ValueError(
            "3D fused gate_up_proj cannot be tensor-parallel sharded across tp_size > 1 without replicating expert weights; "
            "store gate_up_proj as 4D (num_experts, emb_dim, 2, moe_mlp_dim)."
        )
      mlp_dim = w_gu_global.shape[2] // 2
      proj_specs = (P(experts_ax, None, None), P(experts_ax, mlp_ax, None))
    if w_dn_global.shape[1] != mlp_dim:
      raise ValueError(f"down_proj MLP dim ({w_dn_global.shape[1]}) must match gate_up MLP dim ({mlp_dim}).")
  else:
    wi_0_global, wi_1_global, wo_global = projections
    is_4d_fused = False
    mlp_dim = wi_0_global.shape[2]
    if wi_1_global.shape != wi_0_global.shape or wo_global.shape[1] != mlp_dim:
      raise ValueError(
          f"Mismatched expert weight shapes: wi_0={wi_0_global.shape}, wi_1={wi_1_global.shape}, wo={wo_global.shape}."
      )
    proj_specs = (P(experts_ax, None, mlp_ax), P(experts_ax, None, mlp_ax), P(experts_ax, mlp_ax, None))

  if mlp_dim % tp_size != 0:
    raise ValueError(f"Expert MLP dim ({mlp_dim}) must be divisible by tensor parallelism size ({tp_size}).")

  has_norm = post_norm_weight is not None
  if fused and has_norm:
    raise NotImplementedError("post_norm_weight is not supported for fused gated experts.")
  if has_norm:
    # Per-expert norm weights stay on each expert's home EP rank.
    projections = (*projections, post_norm_weight)
    proj_specs = (*proj_specs, P(experts_ax, None))

  raw_length_ax = kernels.resolve_mesh_axes(mesh, executor.length)
  claimed_axes = set(kernels.mesh_axis_names(batch_ax)) | set(ep_axes) | set(tp_axes)
  cand_length_axes = [
      ax for ax in kernels.mesh_axis_names(raw_length_ax) if ax not in claimed_axes and int(mesh.shape[ax]) > 1
  ]
  cand_length_ax: MeshAxes = (
      cand_length_axes[0] if len(cand_length_axes) == 1 else (tuple(cand_length_axes) if cand_length_axes else None)
  )
  length_shards = kernels.mesh_axis_size(mesh, cand_length_ax)
  length_ax = cand_length_ax if (length_shards > 1 and x.shape[1] > 1 and x.shape[1] % length_shards == 0) else None
  tokens_spec = P(batch_ax, length_ax, None)
  matmul_fn = functools.partial(
      grouped_matmul,
      backend=executor.kind,
      is_tpu=is_tpu,
      cast_tangent_dtypes=has_norm,
  )
  e_loc = num_experts // ep_size
  m_tp = mlp_dim // tp_size

  def _slice_local_projections(proj_local: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    if not fused:
      return proj_local
    w_gu, w_dn = proj_local
    if is_4d_fused:
      return (jnp.reshape(w_gu, (e_loc, w_gu.shape[1], 2 * m_tp)), w_dn)
    return (w_gu, w_dn)

  def _local_expert_forward(
      sorted_rows: jax.Array,
      projs: tuple[jax.Array, ...],
      group_sizes: jax.Array,
      out_dtype: Any,
  ) -> jax.Array:
    mlp_projs = projs[:-1] if has_norm else projs
    expert_out = _run_local_expert_mlp(
        sorted_rows,
        mlp_projs,
        group_sizes,
        fused=fused,
        matmul_fn=matmul_fn,
        activation=activation,
        swiglu_limit=swiglu_limit,
        out_dtype=_COMBINE_DTYPE if has_norm else out_dtype,
        gated=gated,
    )
    if not has_norm:
      return expert_out
    return _apply_local_post_expert_norm(
        expert_out, group_sizes, projs[-1], eps=post_norm_eps, tp_axes=tp_axes, out_dtype=sorted_rows.dtype
    )

  def per_device(x_sh: jax.Array, weights_sh: jax.Array, indices_sh: jax.Array, *proj_sh: jax.Array) -> jax.Array:
    proj_tuple: tuple[jax.Array, ...] = tuple(proj_sh)
    local_projs = _slice_local_projections(proj_tuple)

    b_loc, seq_len, d_dim = x_sh.shape
    top_k = indices_sh.shape[-1]
    num_tokens = b_loc * seq_len
    num_slots = num_tokens * top_k

    flat_x = jnp.reshape(x_sh, (num_tokens, d_dim))
    flat_idx = jnp.reshape(indices_sh, (num_slots,)).astype(jnp.int32)
    flat_w = jnp.reshape(weights_sh, (num_slots,))
    slot_token_ids = jnp.repeat(jnp.arange(num_tokens, dtype=jnp.int32), top_k)
    slot_rows = flat_x[slot_token_ids]

    slot_valid = (flat_idx >= 0) & (flat_idx < num_experts)
    safe_idx = jnp.where(slot_valid, flat_idx, 0)

    if executor.capacity_factor > 0.0:
      expert_cap = max(1, int(math.ceil((num_slots / e_loc) * executor.capacity_factor)))
      prior_exp = None
      if ep_size > 1:
        local_counts_pre = jnp.bincount(safe_idx, weights=slot_valid.astype(jnp.int32), length=num_experts).astype(
            jnp.int32
        )
        all_counts_pre = jax.lax.all_gather(local_counts_pre, ep_axes[0], axis=0, tiled=False)
        ep_id_pre = jax.lax.axis_index(ep_axes[0])
        prior_exp = (jnp.cumsum(all_counts_pre, axis=0) - all_counts_pre)[ep_id_pre]
      slot_valid = _truncate_slots_by_capacity(
          safe_idx,
          slot_valid,
          num_experts=num_experts,
          expert_cap=expert_cap,
          prior_expert_counts=prior_exp,
      )

    if ep_size == 1:
      if executor.ragged_buffer_factor > 0.0:
        buf_cap = max(1, int(math.ceil(num_slots * executor.ragged_buffer_factor)))
        slot_valid = _truncate_slots_by_buffer(safe_idx, slot_valid, num_experts=num_experts, buf_cap=buf_cap)

      sort_key = jnp.where(slot_valid, safe_idx, num_experts)
      perm = jnp.argsort(sort_key, stable=True)
      inv_perm = jnp.argsort(perm)
      group_sizes = jnp.bincount(safe_idx, weights=slot_valid.astype(jnp.int32), length=num_experts).astype(jnp.int32)
      valid_count = jnp.sum(group_sizes)

      if executor.use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(num_slots, d_dim, slot_rows.dtype):
        from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

        sorted_x = ragged_sort.a2a_ragged_sort(slot_rows, perm, valid_count)
      else:
        sorted_x = _permute_rows(slot_rows, perm)
        sorted_x = jnp.where((jnp.arange(num_slots, dtype=jnp.int32) < valid_count)[:, None], sorted_x, 0)

      expert_out = _local_expert_forward(sorted_x, local_projs, group_sizes, _COMBINE_DTYPE)

      if executor.use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(num_slots, d_dim, expert_out.dtype):
        from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

        unsorted_out = ragged_sort.a2a_ragged_unsort(expert_out, inv_perm, num_slots)
      else:
        unsorted_out = _permute_rows(expert_out, inv_perm)

      eff_w = jnp.where(slot_valid, flat_w.astype(_COMBINE_DTYPE), 0.0)
      safe_out = jnp.where(slot_valid[:, None], unsorted_out.astype(_COMBINE_DTYPE), 0.0)
      weighted = safe_out * eff_w[:, None]
      combined = jnp.sum(jnp.reshape(weighted, (num_tokens, top_k, d_dim)), axis=1)
      if tp_axes and not has_norm:
        combined = jax.lax.psum(combined, tp_axes)
      return jnp.reshape(combined, (b_loc, seq_len, d_dim))

    # Multi-device Expert Parallelism (EP > 1) via ragged_all_to_all.
    ep_axis = ep_axes[0]
    ep_id = jax.lax.axis_index(ep_axis)

    def _ep_dispatch_round(
        s_rows: jax.Array,
        s_idx: jax.Array,
        r_valid: jax.Array,
        buf_len: int,
        projs_in: tuple[jax.Array, ...],
        *,
        clamp_to_buf: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      n_slots_in = s_rows.shape[0]
      local_exp_counts = jnp.bincount(s_idx, weights=r_valid.astype(jnp.int32), length=num_experts).astype(jnp.int32)
      all_exp_counts = jax.lax.all_gather(local_exp_counts, ep_axis, axis=0, tiled=False)

      if clamp_to_buf:
        by_dst = jnp.transpose(jnp.reshape(all_exp_counts, (ep_size, ep_size, e_loc)), (1, 0, 2))
        flat_by_dst = jnp.reshape(by_dst, (ep_size, ep_size * e_loc))
        cum_end = jnp.cumsum(flat_by_dst, axis=1)
        cum_start = cum_end - flat_by_dst
        clamped_flat = jnp.clip(buf_len - cum_start, 0, flat_by_dst)
        round_exp_counts = jnp.reshape(
            jnp.transpose(jnp.reshape(clamped_flat, (ep_size, ep_size, e_loc)), (1, 0, 2)),
            (ep_size, num_experts),
        )
        allowed_local = round_exp_counts[ep_id]
        pre_key = jnp.where(r_valid, s_idx, num_experts)
        pre_order = jnp.argsort(pre_key, stable=True)
        pre_starts = jnp.cumsum(local_exp_counts) - local_exp_counts
        pre_exp = s_idx[pre_order]
        pre_rank = jnp.arange(n_slots_in, dtype=jnp.int32) - pre_starts[pre_exp]
        keep_pre = r_valid[pre_order] & (pre_rank < allowed_local[pre_exp])
        round_valid = keep_pre[jnp.argsort(pre_order)]
        leftover_valid = r_valid & ~round_valid
        any_overflow = jnp.any(cum_end[:, -1] > buf_len)
      else:
        round_exp_counts = all_exp_counts
        round_valid = r_valid
        leftover_valid = jnp.zeros_like(r_valid)
        any_overflow = jnp.bool_(False)

      send_key = jnp.where(round_valid, s_idx, num_experts)
      send_perm = jnp.argsort(send_key, stable=True)
      inv_send_perm = jnp.argsort(send_perm)
      send_x = _permute_rows(s_rows, send_perm)

      counts_matrix = jnp.sum(jnp.reshape(round_exp_counts, (ep_size, ep_size, e_loc)), axis=2)
      recv_x = _ep_ragged_exchange(send_x, buf_len, counts_matrix, ep_id, ep_axis, is_tpu=is_tpu)

      recv_exp_by_src = jax.lax.dynamic_slice_in_dim(round_exp_counts, ep_id * e_loc, e_loc, axis=1)
      local_group_sizes = jnp.sum(recv_exp_by_src, axis=0)
      chunk_sizes = jnp.reshape(recv_exp_by_src, (ep_size * e_loc,))
      chunk_ends = jnp.cumsum(chunk_sizes)
      recv_valid_end = chunk_ends[-1]
      row_idx = jnp.arange(buf_len, dtype=jnp.int32)
      chunk_idx = jnp.searchsorted(chunk_ends, row_idx, side="right")
      recv_local_exp = jnp.where(row_idx < recv_valid_end, chunk_idx % e_loc, e_loc)

      local_perm = jnp.argsort(recv_local_exp, stable=True)
      inv_local_perm = jnp.argsort(local_perm)

      if executor.use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(buf_len, d_dim, recv_x.dtype):
        from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

        sorted_recv_x = ragged_sort.a2a_ragged_sort(recv_x, local_perm, recv_valid_end)
      else:
        sorted_recv_x = _permute_rows(recv_x, local_perm)
        sorted_recv_x = jnp.where((row_idx < recv_valid_end)[:, None], sorted_recv_x, 0)

      expert_out = _local_expert_forward(sorted_recv_x, projs_in, local_group_sizes, None)

      if executor.use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(buf_len, d_dim, expert_out.dtype):
        from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

        recv_unsorted = ragged_sort.a2a_ragged_unsort(expert_out, inv_local_perm, recv_valid_end)
      else:
        recv_unsorted = _permute_rows(expert_out, inv_local_perm)
        recv_unsorted = jnp.where((row_idx < recv_valid_end)[:, None], recv_unsorted, 0)

      returned_sorted_slots = _ep_ragged_exchange(
          recv_unsorted, n_slots_in, counts_matrix.T, ep_id, ep_axis, is_tpu=is_tpu
      )
      unsorted_slots = _permute_rows(returned_sorted_slots, inv_send_perm)
      safe_slots = jnp.where(round_valid[:, None], unsorted_slots.astype(_COMBINE_DTYPE), 0.0)
      return safe_slots, leftover_valid, any_overflow

    eff_dbf = resolve_dropless_buffer_factor(
        executor.dropless_buffer_factor,
        ep_size,
        capacity_factor=executor.capacity_factor,
        ragged_buffer_factor=executor.ragged_buffer_factor,
    )
    # Align fractional buffer bounds to 32-bit packing so bfloat16 SparseCore ragged_sort stays valid.
    row_align = max(1, 32 // jax.dtypes.itemsize_bits(x_sh.dtype))
    recv_buf_len = ep_size * num_slots
    if executor.capacity_factor > 0.0:
      expert_cap = max(1, int(math.ceil((num_slots / e_loc) * executor.capacity_factor)))
      recv_buf_len = min(recv_buf_len, e_loc * expert_cap)
    if executor.ragged_buffer_factor > 0.0:
      rbf_cap = _align_up(max(1, int(math.ceil(num_slots * executor.ragged_buffer_factor))), row_align)
      recv_buf_len = min(recv_buf_len, rbf_cap)
    if eff_dbf > 0.0:
      dbf_cap = _align_up(max(1, int(math.ceil(num_slots * eff_dbf))), row_align)
      recv_buf_len = min(recv_buf_len, dbf_cap)

    safe_slots, rem_valid, any_overflow = _ep_dispatch_round(
        slot_rows,
        safe_idx,
        slot_valid,
        recv_buf_len,
        local_projs,
        clamp_to_buf=(recv_buf_len < ep_size * num_slots),
    )

    # Bounded receive buffer + conditional overflow round(s) with zero dropped tokens.
    if eff_dbf > 0.0 and recv_buf_len < ep_size * num_slots:
      max_overflow_rounds = max(1, int(math.ceil((ep_size * num_slots) / recv_buf_len)) - 1)

      @functools.partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)
      def _maybe_run_overflow_rounds(
          acc_slots: jax.Array,
          s_rows: jax.Array,
          s_idx: jax.Array,
          r_valid_init: jax.Array,
          ov_init: jax.Array,
          *projs_in: jax.Array,
      ) -> jax.Array:
        projs_tup = tuple(projs_in)

        def _do_round(
            op: tuple[jax.Array, jax.Array],
            round_projs: tuple[jax.Array, ...],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
          cur_acc, cur_valid = op
          extra_slots, next_valid, next_ov = _ep_dispatch_round(
              s_rows, s_idx, cur_valid, recv_buf_len, round_projs, clamp_to_buf=True
          )
          return cur_acc + extra_slots, next_valid, next_ov

        def _skip_round(op: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
          cur_acc, cur_valid = op
          return cur_acc, cur_valid, jnp.bool_(False)

        if max_overflow_rounds == 1:
          out_acc, _, _ = jax.lax.cond(
              ov_init,
              lambda op: _do_round(op, projs_tup),
              _skip_round,
              (acc_slots, r_valid_init),
          )
          return out_acc

        @functools.partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)
        def _ov_step(
            c_acc: jax.Array,
            c_valid: jax.Array,
            c_ov: jax.Array,
            *step_projs: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
          return jax.lax.cond(
              c_ov,
              lambda op: _do_round(op, tuple(step_projs)),
              _skip_round,
              (c_acc, c_valid),
          )

        def _run_multi_overflow(op: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
          init_acc, init_valid = op

          def _ov_scan_body(state, _):
            c_acc, c_valid, c_ov = state
            next_state = _ov_step(c_acc, c_valid, c_ov, *projs_tup)
            return next_state, None

          final_state, _ = jax.lax.scan(
              _ov_scan_body,
              (init_acc, init_valid, jnp.bool_(True)),
              None,
              length=max_overflow_rounds,
          )
          return final_state

        out_acc, _, _ = jax.lax.cond(ov_init, _run_multi_overflow, _skip_round, (acc_slots, r_valid_init))
        return out_acc

      safe_slots = _maybe_run_overflow_rounds(safe_slots, slot_rows, safe_idx, rem_valid, any_overflow, *local_projs)

    eff_w = jnp.where(slot_valid, flat_w.astype(_COMBINE_DTYPE), 0.0)
    weighted = safe_slots * eff_w[:, None]
    combined = jnp.sum(jnp.reshape(weighted, (num_tokens, top_k, d_dim)), axis=1)
    if tp_axes and not has_norm:
      combined = jax.lax.psum(combined, tp_axes)
    return jnp.reshape(combined, (b_loc, seq_len, d_dim))

  sharded_fn = jax.shard_map(
      per_device,
      mesh=mesh,
      in_specs=(tokens_spec, tokens_spec, tokens_spec, *proj_specs),
      out_specs=tokens_spec,
      check_vma=False,
  )
  x_in = kernels.ensure_explicit_spec(x, tokens_spec, mesh)
  weights_in = kernels.ensure_explicit_spec(weights, tokens_spec, mesh)
  indices_in = kernels.ensure_explicit_spec(indices, tokens_spec, mesh)
  proj_in = tuple(
      jax.tree.map(lambda leaf, s=spec: kernels.ensure_explicit_spec(leaf, s, mesh), p)
      for p, spec in zip(projections, proj_specs)
  )
  return sharded_fn(x_in, weights_in, indices_in, *proj_in)


# ==============================================================================
# Public entrypoints
# ==============================================================================


def _validate_routed_inputs(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    num_experts: int,
) -> None:
  """Validates 3D token, routing weight, and routing index tensor shapes."""
  if x.ndim != 3 or weights.ndim != 3 or indices.ndim != 3:
    raise ValueError(
        f"Expected 3D x (B, S, D), weights (B, S, K), and indices (B, S, K); "
        f"got x={x.shape}, weights={weights.shape}, indices={indices.shape}."
    )
  if x.shape[:2] != weights.shape[:2] or weights.shape != indices.shape:
    raise ValueError(
        f"Mismatched batch/length/top_k shapes: x={x.shape}, weights={weights.shape}, indices={indices.shape}."
    )
  if num_experts < 1:
    raise ValueError(f"num_experts must be >= 1; got {num_experts}.")


def routed_experts(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    wi_0: jax.Array,
    wi_1: jax.Array,
    wo: jax.Array,
    *,
    executor: MoEExecutor = DENSE,
    activation: Callable[[jax.Array], jax.Array] = jax.nn.silu,
    swiglu_limit: float | None = None,
) -> jax.Array:
  """Executes selected experts with separate `(wi_0, wi_1, wo)` projections."""
  if wi_0.ndim != 3 or wi_1.ndim != 3 or wo.ndim != 3:
    raise ValueError(f"Expected 3D wi_0, wi_1, wo; got {wi_0.shape}, {wi_1.shape}, {wo.shape}.")
  num_experts = wi_0.shape[0]
  _validate_routed_inputs(x, weights, indices, num_experts)
  if wi_0.shape[1] != x.shape[2] or wo.shape[0] != num_experts or wo.shape[2] != x.shape[2]:
    raise ValueError(f"Incompatible expert weight shapes for x={x.shape}: wi_0={wi_0.shape}, wo={wo.shape}.")

  projections = (wi_0.astype(x.dtype), wi_1.astype(x.dtype), wo.astype(x.dtype))
  match executor.kind:
    case "dense":
      out = _dense_separate(
          x,
          weights,
          indices,
          *projections,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          capacity_factor=executor.capacity_factor,
      )
    case "ragged_dot":
      out = _grouped_unsharded(
          x,
          weights,
          indices,
          projections,
          fused=False,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          executor=executor,
      )
    case "gmm_v2" | "tokamax":
      out = _sharded_grouped(
          x,
          weights,
          indices,
          projections,
          fused=False,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          executor=executor,
      )
    case other:
      raise ValueError(f"Unknown MoE executor kind {other!r}; expected 'dense', 'ragged_dot', 'gmm_v2', or 'tokamax'.")
  return checkpoint_name(out.astype(x.dtype), "moe_routed_output")


def _device_is_tpu(dev: Any) -> bool:
  """Returns True when `dev` is a TPU device."""
  return getattr(dev, "platform", None) == "tpu"


def grouped_unsharded_fused(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    gate_up_proj: jax.Array,
    down_proj: jax.Array,
    *,
    executor: MoEExecutor = RAGGED_DOT,
    activation: Callable[[jax.Array], jax.Array] = jax.nn.silu,
    swiglu_limit: float | None = None,
    is_tpu: bool = False,
) -> jax.Array:
  """Executes fused routed experts on a single device when no `Mesh` is in scope."""
  if gate_up_proj.ndim not in (3, 4) or down_proj.ndim != 3:
    raise ValueError(
        f"Expected 3D or 4D gate_up_proj and 3D down_proj; got gate_up_proj={gate_up_proj.shape}, "
        f"down_proj={down_proj.shape}."
    )
  if gate_up_proj.ndim == 3 and gate_up_proj.shape[2] % 2 != 0:
    raise ValueError(f"3D gate_up_proj last dim must be even (2 * mlp_dim); got {gate_up_proj.shape}.")
  if gate_up_proj.ndim == 4 and gate_up_proj.shape[2] != 2:
    raise ValueError(f"4D gate_up_proj axis 2 must have size 2 (gate, up); got {gate_up_proj.shape}.")
  mlp_dim = gate_up_proj.shape[2] // 2 if gate_up_proj.ndim == 3 else gate_up_proj.shape[3]
  num_experts = gate_up_proj.shape[0]
  _validate_routed_inputs(x, weights, indices, num_experts)
  if gate_up_proj.shape[1] != x.shape[2] or down_proj.shape != (num_experts, mlp_dim, x.shape[2]):
    raise ValueError(
        f"Incompatible fused expert weight shapes for x={x.shape}: "
        f"gate_up_proj={gate_up_proj.shape}, down_proj={down_proj.shape}."
    )
  eff_weights = weights.astype(_COMBINE_DTYPE)
  projections = (gate_up_proj.astype(x.dtype), down_proj.astype(x.dtype))
  if executor.kind == "dense":
    out = _dense_fused(
        x,
        eff_weights,
        indices,
        *projections,
        num_experts=num_experts,
        activation=activation,
        swiglu_limit=swiglu_limit,
        capacity_factor=executor.capacity_factor,
    )
    return jax.ad_checkpoint.checkpoint_name(out.astype(x.dtype), "moe_routed_output")

  devs_1d: list[Any] = []
  for arr in (x, gate_up_proj):
    arr_shd = jax.typeof(arr).sharding
    if isinstance(arr_shd, jax.sharding.SingleDeviceSharding):
      devs_1d = list(arr_shd.device_set)[:1]
      break
    if (
        isinstance(arr_shd, jax.sharding.NamedSharding)
        and isinstance(arr_shd.mesh, jax.sharding.Mesh)
        and not arr_shd.mesh.empty
    ):
      devs_1d = list(arr_shd.mesh.devices.flat)[:1]
      break
  if not devs_1d:
    devs_1d = list(jax.local_devices()[:1] or jax.devices()[:1])
  tpu_1d = bool(is_tpu and devs_1d and _device_is_tpu(devs_1d[0]))
  if tpu_1d and executor.kind in SHARDED_EXECUTOR_KINDS:
    mesh_1d = jax.sharding.Mesh(devs_1d, ("_moe_1d",))
    out = jax.shard_map(
        lambda x_l, w_l, idx_l, gu_l, dn_l: _grouped_unsharded(
            x_l,
            w_l,
            idx_l,
            (gu_l, dn_l),
            fused=True,
            num_experts=num_experts,
            activation=activation,
            swiglu_limit=swiglu_limit,
            executor=executor,
            backend=executor.kind,
            is_tpu=True,
        ).astype(x_l.dtype),
        mesh=mesh_1d,
        in_specs=(P(), P(), P(), P(), P()),
        out_specs=P(),
        check_vma=False,
    )(x, eff_weights, indices, projections[0], projections[1])
    return jax.ad_checkpoint.checkpoint_name(out.astype(x.dtype), "moe_routed_output")

  backend = "ragged_dot"
  out = _grouped_unsharded(
      x,
      eff_weights,
      indices,
      projections,
      fused=True,
      num_experts=num_experts,
      activation=activation,
      swiglu_limit=swiglu_limit,
      executor=executor,
      backend=backend,
      is_tpu=tpu_1d,
  )
  return jax.ad_checkpoint.checkpoint_name(out.astype(x.dtype), "moe_routed_output")


def routed_experts_fused(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    gate_up_proj: jax.Array,
    down_proj: jax.Array,
    *,
    executor: MoEExecutor = DENSE,
    activation: Callable[[jax.Array], jax.Array] = jax.nn.silu,
    swiglu_limit: float | None = None,
) -> jax.Array:
  """Executes selected experts with fused 3D `(E, D, 2*M)` or 4D `(E, D, 2, M)` `gate_up_proj`."""
  if gate_up_proj.ndim not in (3, 4) or down_proj.ndim != 3:
    raise ValueError(
        f"Expected 3D or 4D gate_up_proj and 3D down_proj; got gate_up_proj={gate_up_proj.shape}, "
        f"down_proj={down_proj.shape}."
    )
  if gate_up_proj.ndim == 3 and gate_up_proj.shape[2] % 2 != 0:
    raise ValueError(f"3D gate_up_proj last dim must be even (2 * mlp_dim); got {gate_up_proj.shape}.")
  if gate_up_proj.ndim == 4 and gate_up_proj.shape[2] != 2:
    raise ValueError(f"4D gate_up_proj axis 2 must have size 2 (gate, up); got {gate_up_proj.shape}.")

  num_experts = gate_up_proj.shape[0]
  _validate_routed_inputs(x, weights, indices, num_experts)
  if gate_up_proj.shape[1] != x.shape[2] or down_proj.shape[0] != num_experts or down_proj.shape[2] != x.shape[2]:
    raise ValueError(
        f"Incompatible fused expert weight shapes for x={x.shape}: "
        f"gate_up_proj={gate_up_proj.shape}, down_proj={down_proj.shape}."
    )

  projections = (gate_up_proj.astype(x.dtype), down_proj.astype(x.dtype))
  match executor.kind:
    case "dense":
      out = _dense_fused(
          x,
          weights,
          indices,
          *projections,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          capacity_factor=executor.capacity_factor,
      )
    case "ragged_dot":
      out = _grouped_unsharded(
          x,
          weights,
          indices,
          projections,
          fused=True,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          executor=executor,
      )
    case "gmm_v2" | "tokamax":
      out = _sharded_grouped(
          x,
          weights,
          indices,
          projections,
          fused=True,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          executor=executor,
      )
    case other:
      raise ValueError(f"Unknown MoE executor kind {other!r}; expected 'dense', 'ragged_dot', 'gmm_v2', or 'tokamax'.")
  return checkpoint_name(out.astype(x.dtype), "moe_routed_output")


def routed_experts_ungated(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array,
    up_proj: Any,
    down_proj: Any,
    *,
    executor: MoEExecutor = DENSE,
    activation: Callable[[jax.Array], jax.Array] = _relu2,
    post_expert_norm_weight: jax.Array | None = None,
    post_expert_norm_eps: float = 1e-12,
) -> jax.Array:
  """Executes selected non-gated experts `down(activation(x @ up))`.

  Args:
    x: `(B, S, D)` tokens.
    weights: `(B, S, K)` router weights.
    indices: `(B, S, K)` selected expert ids.
    up_proj: `(E, D, M)` `jax.Array`, or forward-only W4A16 MXFP4 `qwix.QArray`
      (`float4_e2m1fn` qvalue, `(E, D // 32, M)` scale).
    down_proj: `(E, M, D)` `jax.Array` or MXFP4 `qwix.QArray` (`(E, M // 32, D)` scale).
    executor: Routed-expert execution descriptor.
    activation: Elementwise expert activation (default `relu(z) ** 2`).
    post_expert_norm_weight: Optional `(E, D)` per-expert RMSNorm scale applied to
      each expert output before router weighting and the top-k combine.
    post_expert_norm_eps: RMSNorm epsilon.

  Returns:
    `(B, S, D)` combined expert outputs in `x.dtype`.
  """
  up_shape = _expert_weight_shape(up_proj)
  dn_shape = _expert_weight_shape(down_proj)
  if len(up_shape) != 3 or len(dn_shape) != 3:
    raise ValueError(f"Expected 3D up_proj and down_proj; got up_proj={up_shape}, down_proj={dn_shape}.")
  num_experts, embed, mlp_dim = up_shape
  _validate_routed_inputs(x, weights, indices, num_experts)
  if embed != x.shape[2] or dn_shape != (num_experts, mlp_dim, embed):
    raise ValueError(
        f"Incompatible non-gated expert weight shapes for x={x.shape}: up_proj={up_shape}, down_proj={dn_shape}."
    )
  if post_expert_norm_weight is not None:
    if post_expert_norm_weight.shape != (num_experts, embed):
      raise ValueError(
          f"post_expert_norm_weight must have shape {(num_experts, embed)}; got {post_expert_norm_weight.shape}."
      )
    if not math.isfinite(post_expert_norm_eps) or post_expert_norm_eps <= 0.0:
      raise ValueError(f"post_expert_norm_eps must be > 0; got {post_expert_norm_eps}.")

  def _prepare(w: Any, name: str) -> Any:
    # Casting a `QArray` would also cast its block scales, so quantized weights pass through unchanged.
    if not _is_qarray(w):
      return w.astype(x.dtype)
    _validate_mxfp4_weight(w, name)
    return _normalize_mxfp4_weight(w)

  projections = (_prepare(up_proj, "up_proj"), _prepare(down_proj, "down_proj"))
  match executor.kind:
    case "dense":
      out = _dense_ungated(
          x,
          weights,
          indices,
          projections[0],
          projections[1],
          num_experts=num_experts,
          activation=activation,
          capacity_factor=executor.capacity_factor,
          post_norm_weight=post_expert_norm_weight,
          post_norm_eps=post_expert_norm_eps,
      )
    case "ragged_dot":
      out = _grouped_unsharded(
          x,
          weights,
          indices,
          projections,
          fused=False,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=None,
          executor=executor,
          gated=False,
          post_norm_weight=post_expert_norm_weight,
          post_norm_eps=post_expert_norm_eps,
      )
    case "gmm_v2" | "tokamax":
      out = _sharded_grouped(
          x,
          weights,
          indices,
          projections,
          fused=False,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=None,
          executor=executor,
          gated=False,
          post_norm_weight=post_expert_norm_weight,
          post_norm_eps=post_expert_norm_eps,
      )
    case other:
      raise ValueError(f"Unknown MoE executor kind {other!r}; expected 'dense', 'ragged_dot', 'gmm_v2', or 'tokamax'.")
  return checkpoint_name(out.astype(x.dtype), "moe_routed_output")
