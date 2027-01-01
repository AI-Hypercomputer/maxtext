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

"""Quantization library."""

import dataclasses
import functools
import inspect
import json
import math
import qwix.pallas as qpl
import re
import warnings
from typing import Any, ClassVar, Tuple, Sequence, Callable
from dataclasses import dataclass, replace

from aqt.jax.v2 import config as aqt_config
from aqt.jax.v2 import aqt_tensor
from aqt.jax.v2.flax import aqt_flax
from aqt.jax.v2 import tiled_dot_general
from aqt.jax.v2 import calibration

import qwix
from qwix._src.core import numerics
from qwix._src.core import dot_general_qt
from qwix._src.core import qarray
from qwix._src.core import sparsity
from qwix._src import interception as qwix_interception

import jax
import jax.numpy as jnp
from jax.tree_util import tree_flatten_with_path, tree_unflatten
from jax.sharding import NamedSharding

from flax.linen import fp8_ops
import flax.linen as nn
from flax import nnx
from flax.nnx import variablelib

# Support different packaging structures across environments even within
# the same Qwix version identifier (imports from _src.utils vs _src).
try:
  from qwix._src.utils import flax_util
except ImportError:
  from qwix._src import flax_util  # pytype: disable=import-error

try:
  _orig_find_param = flax_util.find_param

  def _safe_find_param(x, ptq_array_type=None):
    try:
      return _orig_find_param(x, ptq_array_type)
    except AttributeError as e:
      if "shape" in str(e):
        return None
      raise

  flax_util.find_param = _safe_find_param
except (NameError, AttributeError):
  pass
from maxtext.layers import nnx_wrappers

from maxtext.configs.types import DecoderBlockType, JAX_MX_QUANTIZATIONS, TeCommGemmOverlapPolicy
from maxtext.common.common_types import Array, DType, Config, ShardMode, is_fp8_dtype, get_weight_dtype
from maxtext.inference.kvcache import KVQuant
from maxtext.m3.core import interfaces as m3_interfaces
from maxtext.utils import max_logging
from maxtext.utils import sparsity_utils

# Params used to define mixed precision quantization configs
DEFAULT = "__default__"  # default config
_W_BITS = "w_bits"  # Number of bits used to represent weights
_A_BITS = "a_bits"  # Number of bits used to represent activations
_W_SCALE = "w_scale"  # Clipping scale for weights
_A_SCALE = "a_scale"  # Clipping scale for activations
_TILE_SIZE = "tile_size"  # Tile size for subchannel


@dataclass(frozen=True)
class WeightQuantConfig:
  """Configuration for weight-only quantization and dynamic dequantization."""

  quant_type: str = "none"
  weight_dtype: DType = jnp.float8_e4m3fn
  scale_dtype: DType = jnp.float32
  block_size: int | tuple[int, ...] | None = None


def get_weight_quant_config(config: Config, module_name: str) -> WeightQuantConfig | None:
  """Constructs a WeightQuantConfig for module_name if quantized, else returns None."""
  if not is_fp8_dtype(config.weight_dtype):
    return None
  resolved_weight_dtype = get_weight_dtype(config, module_name)
  if not is_fp8_dtype(resolved_weight_dtype):
    return None
  return WeightQuantConfig(
      quant_type="fp8",
      weight_dtype=resolved_weight_dtype,
      scale_dtype=jnp.float32,
      block_size=getattr(config, "weight_block_size", None),
  )


def dequantize_weight(
    w: Array,
    scale: Array | None,
    compute_dtype: DType = jnp.bfloat16,
) -> Array:
  """Dequantizes weight tensor `w` dynamically to `compute_dtype` using `scale`.

  Supports:
    1. No scale (scale is None): casts w to compute_dtype.
    2. Per-tensor scalar scale: scalar broadcast multiplication.
    3. Block-wise scale: 2D/3D block broadcast multiplication.
    4. General broadcastable scale: standard JAX broadcasting.
  """
  if scale is None:
    return w.astype(compute_dtype)

  w_c = w.astype(compute_dtype)
  scale_c = jnp.asarray(scale, compute_dtype)

  # Per-tensor scalar scale or matching shape
  if scale_c.ndim == 0 or scale_c.shape == w.shape or scale_c.size == 1:
    return w_c * scale_c.reshape(()) if scale_c.size == 1 else w_c * scale_c

  # Block-wise scale (e.g. 2D for Dense, 3D for MoE)
  if scale_c.ndim == w.ndim and any(s > 1 and s != d for s, d in zip(scale_c.shape, w.shape)):
    if not all(d % s == 0 for d, s in zip(w.shape, scale_c.shape)):
      raise ValueError(
          f"Block scaling requires weight dimensions {w.shape} to be divisible by scale dimensions {scale_c.shape}."
      )
    interleaved_shape = tuple(dim for s, w_d in zip(scale_c.shape, w.shape) for dim in (s, w_d // s))
    scale_shape = tuple(dim for s in scale_c.shape for dim in (s, 1))
    return (w_c.reshape(interleaved_shape) * scale_c.reshape(scale_shape)).reshape(w.shape)

  # Leading-dimension scale (e.g. per-expert (num_experts,) on (num_experts, in_dim, out_dim))
  if scale_c.ndim < w.ndim and w.ndim >= 3 and w.shape[: scale_c.ndim] == scale_c.shape:
    scale_c = scale_c.reshape(scale_c.shape + (1,) * (w.ndim - scale_c.ndim))

  # Standard JAX broadcasting handles per-channel or broadcastable shapes
  return w_c * scale_c


def _is_4bit_dtype(dtype: DType) -> bool:
  """Whether `dtype` is a 4-bit (FP4 or INT4) weight dtype."""
  d = jnp.dtype(dtype)
  return (jnp.iinfo(d) if jnp.issubdtype(d, jnp.integer) else jnp.finfo(d)).bits == 4


def quantize_weight_per_channel(
    w: Any,
    channel_axis: int = 2,
    weight_dtype: DType = jnp.float8_e4m3fn,
    block_size: int | None = None,
    absmax: Array | None = None,
) -> Tuple[Any, Any]:
  """Per-channel (or K-block) absmax quantization of an (num_experts, in_dim, out_dim) MoE expert weight.

  Keeps one absmax scale per expert (axis 0) and channel (`channel_axis`), reducing over the other
  axes, so the scale has w's rank with the reduced axes set to 1. The fused MoE kernel applies such
  per-output-channel scales after its matmul. With `block_size` (3D weight, channel_axis=2), the
  contracting axis 1 is instead tiled into `in_dim // block_size` blocks with one scale each, giving
  an `(E, in_dim // block_size, out_dim)` scale. Accepts a jax.ShapeDtypeStruct for shape inference.

  `absmax`, if given (requires `block_size is None`), must be `jnp.max(jnp.abs(w), reduce_axes, keepdims=True)`
  computed elsewhere: the `fp8_fake_quant_hoist` path computes it once for a whole scanned layer stack
  (`stacked_per_channel_absmax`). A max is exact in any order and over any sharding, so the scale and codes
  are bit-identical to computing the absmax here; every op from the absmax on is the same code.

  `weight_dtype` is float8_e4m3fn (moe_quant_dtype='fp8'), float4_e2m1fn ('fp4'), or an integer dtype (rounded).
  Float and 4-bit dtypes compute in the float32-upcast weight; int8 keeps the weight's own dtype.

  The float dtypes follow vllm-torchtpu's on-load requantization exactly, for byte parity between the
  trainer's fake quantization, MaxText's rollout conversion and a vLLM rollout that requantizes the
  same bf16 weights itself. Both use a float32 absmax scale that is 0 for an all-zero channel or block (and
  for one whose scale would be subnormal, as on TPU, which flushes it), multiply the values by the reciprocal
  scale (0 when the scale is 0), clip to the dtype's range and cast:
  - float4_e2m1fn: `quantize_to_native_fp4_kmajor`, scale = absmax / 6.
  - float8 (e4m3fn): `quantize_tensor`, scale = absmax * float32(1 / 448), a multiply by the
    float32 reciprocal rather than a division.
  Integer dtypes keep dividing by a scale floored at 1e-12, then round.

  Returns:
    (quantized weight in `weight_dtype`, float32 scale).
  """
  dtype = jnp.dtype(weight_dtype)
  if not isinstance(w, jax.ShapeDtypeStruct):
    # Callers often cast the weight down (e.g. f32 params -> bf16) right before quantizing. On TPU, XLA may
    # treat such a cast as excess precision and fold it into the float32 math below, so the weight would be
    # quantized from the raw f32 values instead of the bf16 values the caller passed. Values on a rounding
    # midpoint then land on a different code (and absmax scales change). The barrier keeps the input exactly
    # as given.
    w = jax.lax.optimization_barrier(w)
  if block_size:
    if absmax is not None:
      raise ValueError("Precomputed absmax is only supported with per-channel quantization (block_size=None).")
    if w.ndim != 3 or channel_axis != 2:
      raise ValueError(f"K-block quantization needs a 3D (E, in, out) weight with channel_axis=2, got {w.shape}.")
    num_experts, in_dim, out_dim = w.shape
    if in_dim % block_size != 0:
      raise ValueError(f"MoE contracting dim {in_dim} must be divisible by moe_weight_block_size {block_size}.")
    work_shape = (num_experts, in_dim // block_size, block_size, out_dim)
    reduce_axes = (2,)
    scale_shape = (num_experts, in_dim // block_size, out_dim)
  else:
    work_shape = w.shape
    reduce_axes = tuple(d for d in range(w.ndim) if d not in (0, channel_axis))
    scale_shape = tuple(1 if d in reduce_axes else size for d, size in enumerate(w.shape))
  if isinstance(w, jax.ShapeDtypeStruct):
    return jax.ShapeDtypeStruct(w.shape, dtype), jax.ShapeDtypeStruct(scale_shape, jnp.float32)

  max_val = None
  if absmax is not None:
    calc_dtype = _absmax_calc_dtype(w.dtype, dtype)
    if tuple(absmax.shape) != scale_shape or absmax.dtype not in (w.dtype, calc_dtype):
      expected_dtypes = f"{calc_dtype}" if w.dtype == calc_dtype else f"{w.dtype} or {calc_dtype}"
      raise ValueError(
          f"absmax must be the per-channel abs-max of w: shape {scale_shape} dtype {expected_dtypes}, "
          f"got {tuple(absmax.shape)} {absmax.dtype}."
      )
    max_val = absmax.astype(calc_dtype)
  q_w, scale = _absmax_quantize(w.reshape(work_shape), reduce_axes, dtype, max_val=max_val)
  return q_w.reshape(w.shape), scale.reshape(scale_shape)


def _absmax_calc_dtype(w_dtype: DType, dtype: DType) -> jnp.dtype:
  """The dtype `_absmax_quantize` computes in: float32 for float and 4-bit targets, else the weight's own dtype."""
  is_int = jnp.issubdtype(dtype, jnp.integer)
  return jnp.dtype(jnp.float32) if _is_4bit_dtype(dtype) or not is_int else jnp.dtype(w_dtype)


def _absmax_quantize(
    w: Array, reduce_axes: Tuple[int, ...], dtype: jnp.dtype, max_val: Array | None = None
) -> Tuple[Array, Array]:
  """Absmax-quantizes `w` to `dtype` with one float32 scale per slice over `reduce_axes` (kept as size-1 axes).

  The shared arithmetic of `quantize_weight_per_channel` and `quantize_weight_for_scale`, so the trainer's
  fake quantization and the rollout weight conversion stay byte-identical (see `quantize_weight_per_channel`).
  `max_val` is a precomputed abs-max in the compute dtype (see `quantize_weight_per_channel`'s `absmax`).
  """
  is_int = jnp.issubdtype(dtype, jnp.integer)
  qmax = float(jnp.iinfo(dtype).max if is_int else jnp.finfo(dtype).max)
  w_c = w.astype(_absmax_calc_dtype(w.dtype, dtype))
  if max_val is None:
    max_val = jnp.max(jnp.abs(w_c), axis=reduce_axes, keepdims=True)
  if not is_int:
    # vLLM-torchtpu parity (see docstring): no floor, reciprocal multiply, zero scale for zero blocks.
    if dtype == jnp.dtype(jnp.float4_e2m1fn):
      scale = (max_val / qmax).astype(jnp.float32)
    else:
      scale = max_val * jnp.float32(1.0 / qmax)
    # A tiny channel (0 < absmax < qmax * FLT_MIN) gets a subnormal scale. TPU XLA flushes it to 0, as in
    # vllm-torchtpu; backends that keep float32 subnormals would overflow 1 / scale to inf (0 * inf = NaN), so
    # treat such a scale as 0 everywhere. This is the same as `scale == 0` wherever subnormals are flushed.
    is_zero = scale < jnp.finfo(jnp.float32).tiny
    scale = jnp.where(is_zero, 0.0, scale)
    scale_inv = jnp.where(is_zero, 0.0, 1.0 / jnp.where(is_zero, 1.0, scale))
    return jnp.clip(w_c * scale_inv, -qmax, qmax).astype(dtype), scale
  scale = jnp.maximum(max_val / qmax, 1e-12).astype(jnp.float32)
  return jnp.clip(jnp.round(w_c / scale), -qmax, qmax).astype(dtype), scale


@functools.partial(jax.jit, static_argnames=("scale_shape", "weight_dtype", "scale_dtype"))
def _quantize_weight_for_scale(w, scale_shape, weight_dtype, scale_dtype):
  """Jitted body of `quantize_weight_for_scale` (static shapes and dtypes)."""
  if len(scale_shape) > w.ndim:
    raise ValueError(f"Scale shape {scale_shape} has a higher rank than weight shape {w.shape}.")
  num_missing = w.ndim - len(scale_shape)
  if num_missing and w.ndim >= 3 and w.shape[: len(scale_shape)] == scale_shape:
    expanded = scale_shape + (1,) * num_missing  # Leading-dimension (e.g. per-expert) scale.
  else:
    expanded = (1,) * num_missing + scale_shape  # Per-tensor, block-wise or trailing per-channel scale.
  if any(s <= 0 or d % s for d, s in zip(w.shape, expanded)):
    raise ValueError(f"Weight shape {w.shape} is not divisible by scale shape {scale_shape}.")
  # The arithmetic of `quantize_weight_per_channel`, so a per-channel scale here is bit-identical to the trainer's
  # FP8 (fake) quantization.
  blocks = w.reshape(tuple(n for d, s in zip(w.shape, expanded) for n in (s, d // s)))
  q_w, scale = _absmax_quantize(blocks, tuple(range(1, 2 * w.ndim, 2)), weight_dtype)
  return q_w.reshape(w.shape), scale.astype(scale_dtype).reshape(scale_shape)


def quantize_weight_for_scale(
    w: Any,
    scale_shape: Sequence[int],
    weight_dtype: DType = jnp.float8_e4m3fn,
    scale_dtype: DType = jnp.float32,
) -> Tuple[Any, Any]:
  """Absmax-quantizes `w` to `weight_dtype` with a scale of exactly `scale_shape`: the inverse of `dequantize_weight`.

  Covers the scale layouts `dequantize_weight` broadcasts: per-tensor `()`, block-wise or per-channel scales of
  `w`'s rank (e.g. a `DenseGeneral` `weight_block_size` grid or a `(E, 1, N)` MoE scale), leading-dimension
  (per-expert `(E,)`) and trailing (`(N,)`) scales. Shares `quantize_weight_per_channel`'s arithmetic (float32
  scale, 0 for an all-zero block, reciprocal multiply), so `(1, N)` on an `(K, N)` weight matches it bit for bit.
  Accepts a jax.ShapeDtypeStruct for shape inference.

  Returns:
    (quantized weight in `weight_dtype`, scale in `scale_dtype`).
  """
  scale_shape = tuple(int(d) for d in scale_shape)
  weight_dtype, scale_dtype = jnp.dtype(weight_dtype), jnp.dtype(scale_dtype)
  if isinstance(w, jax.ShapeDtypeStruct):
    return jax.ShapeDtypeStruct(w.shape, weight_dtype), jax.ShapeDtypeStruct(scale_shape, scale_dtype)
  # As in `quantize_weight_per_channel`: on TPU, XLA may fold a caller's f32 -> bf16 cast into the float32 math of
  # the quantization, quantizing the raw f32 values instead of the bf16 ones. The barrier keeps the input as given.
  w = jax.lax.optimization_barrier(w)
  return _quantize_weight_for_scale(w, scale_shape, weight_dtype, scale_dtype)


def stacked_per_channel_absmax(w_stacked: Array, layer_axis: int, channel_axis: int = 2) -> Array:
  """The absmax `quantize_weight_per_channel` computes, for every layer of a scanned weight stack at once.

  `w_stacked` is a per-layer (num_experts, in_dim, out_dim) weight stacked along one or more contiguous scan axes
  starting at `layer_axis` (the config's `param_scan_axis`; 1 scan axis for flat layer scans, 2 for hierarchical
  nested scans such as Qwen3.5/Gemma4 scannable blocks). Returns `jnp.max(jnp.abs(w_l), reduce_axes, keepdims=True)`
  for every layer `w_l`, with the scan axes moved to the leading dimensions in outer-to-inner order so each nested
  `jax.lax.scan` slices its leading axis. When the reduced axis is FSDP-sharded this is one max all-reduce for the
  whole stack instead of one per layer and per pass.
  """
  num_scan_axes = w_stacked.ndim - 3
  if num_scan_axes < 1:
    raise ValueError(f"stacked_per_channel_absmax expects ndim >= 4, got shape {w_stacked.shape}.")
  if not 0 <= layer_axis <= 3:
    raise ValueError(f"stacked_per_channel_absmax expects 0 <= layer_axis <= 3, got {layer_axis}.")
  if channel_axis < 0:
    channel_axis += 3
  if channel_axis not in (1, 2):
    raise ValueError(f"stacked_per_channel_absmax expects channel_axis in (1, 2), got {channel_axis}.")
  per_layer_reduce = tuple(d for d in range(3) if d not in (0, channel_axis))
  stacked_reduce = tuple(d if d < layer_axis else d + num_scan_axes for d in per_layer_reduce)
  absmax = jnp.max(jnp.abs(w_stacked), axis=stacked_reduce, keepdims=True)
  scan_axes = tuple(range(layer_axis, layer_axis + num_scan_axes))
  return jnp.moveaxis(absmax, scan_axes, tuple(range(num_scan_axes)))


def fake_quantize_weight_per_channel(
    w: Array,
    channel_axis: int = 2,
    weight_dtype: DType = jnp.float8_e4m3fn,
    block_size: int | None = None,
    absmax: Array | None = None,
) -> Array:
  """Rounds `w` to the grid of `quantize_weight_per_channel(w, ...)`, with a straight-through gradient.

  The forward value is the dequantized weight in `w.dtype`, i.e. the weight a quantized (rollout_moe_dtype
  'fp8' / 'fp4') rollout holding `quantize_weight_per_channel(w, ...)` computes with. The backward pass
  treats the rounding as the identity, so gradients reach the high-precision `w`.
  """
  q, scale = quantize_weight_per_channel(w, channel_axis, weight_dtype=weight_dtype, block_size=block_size, absmax=absmax)
  # Under jit, XLA folds the f32 -> fp8 -> f32 convert pair into a no-op, dropping the rounding.
  q = jax.lax.optimization_barrier(q)
  # FP8 dequantizes in float32 then casts; 4-bit dequantizes directly in w.dtype, as the FP4 rollout does.
  w_q = (
      dequantize_weight(q, scale, compute_dtype=w.dtype)
      if _is_4bit_dtype(weight_dtype)
      else dequantize_weight(q, scale, compute_dtype=jnp.float32).astype(w.dtype)
  )
  w_q = jax.lax.stop_gradient(w_q)
  # w - stop_gradient(w) is exactly zero, so the forward value is exactly w_q.
  return w_q + (w - jax.lax.stop_gradient(w))


# Bit pattern of -0.0 in float8_e4m3fn (sign bit only).
_FP8_E4M3FN_NEG_ZERO_BITS = 0x80


def quantize_weight_codes_per_channel(
    w: Array,
    channel_axis: int = 2,
    absmax: Array | None = None,
) -> Tuple[Array, Array]:
  """The float8_e4m3fn codes of `quantize_weight_per_channel(w)`, with -0.0 stored as +0.0, and the float32 scale.

  For an FSDP-sharded `w`, all-gathering these codes and calling `dequantize_weight_codes_ste` after the gather
  gives bit-for-bit the forward value of all-gathering `fake_quantize_weight_per_channel(w)`, while the all-gather
  moves 1 byte per element instead of 2 (`moe_fp8_fake_quant_hoist='gather8'`).
  - The dequantization is elementwise with a per-channel scale, so it commutes with the gather exactly.
  - -0.0 codes are stored as +0.0: `fake_quantize_weight_per_channel` returns `w_q + (w - w)`, and that +0.0
    addend turns every -0.0 of `w_q` into +0.0 (for finite w). Dequantizing a +0.0 code gives +0.0.
  - The codes stay float8_e4m3fn for the gather: on TPU v7x the SparseCore all-gather offload takes 8-bit floats
    (and int8) like bf16, but not uint8, uint16 or int16, which fall back to the TensorCore.
  """
  q, scale = quantize_weight_per_channel(w, channel_axis, absmax=absmax)
  bits = jax.lax.bitcast_convert_type(q, jnp.uint8)
  bits = jnp.where(bits == _FP8_E4M3FN_NEG_ZERO_BITS, jnp.zeros_like(bits), bits)
  q = jax.lax.bitcast_convert_type(bits, jnp.float8_e4m3fn)
  # As in fake_quantize_weight_per_channel: keep XLA from folding the f32 -> fp8 -> f32 round trip.
  q = jax.lax.optimization_barrier(q)
  return q, scale


@dataclass
class _Fp8SteCarrier:
  """FP8 `codes` with a float32 `scale`, plus a zero `ste` anchor that carries the straight-through cotangent.

  `dtype` is the dequantized dtype. It is a pytree meta field, so it survives `without_ste()` in custom-VJP residuals.
  """

  ste: Any
  codes: Any
  scale: Any
  dtype: Any = jnp.dtype(jnp.bfloat16)

  @property
  def shape(self):
    return self.codes.shape

  @property
  def ndim(self):
    return self.codes.ndim

  def astype(self, dtype):
    dtype = jnp.dtype(dtype)
    return dataclasses.replace(self, ste=None if self.ste is None else self.ste.astype(dtype), dtype=dtype)

  def without_ste(self):
    """Drops the anchor, which no forward reads (e.g. from custom-VJP residuals)."""
    return dataclasses.replace(self, ste=None)

  def cotangent(self, g):
    """The cotangent of this carrier with straight-through gradient `g` (symbolic zeros for codes and scale)."""
    return dataclasses.replace(self, ste=g, codes=None, scale=None)

  def dequantize(self):
    """`(codes * scale).astype(dtype)` in float32, the expression the VMEM dequantization uses."""
    return (self.codes.astype(jnp.float32) * self.scale).astype(self.dtype)


def pspec3(pspec):
  """`pspec` padded with None to 3 dims."""
  return jax.sharding.PartitionSpec(*pspec, *(None,) * (3 - len(pspec)))


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["ste", "codes", "scale"],
    meta_fields=["dtype", "native", "vmem_dlhs", "lhs_quant_block_size", "lhs_f32_scale", "acc_dtype"],
)
@dataclass
class Fp8SteWeight(_Fp8SteCarrier):
  """Gathered routed-expert weight codes `[G, K, N]` with a per-channel `[G, 1, N]` scale.

  The Tokamax GMMs read the codes in VMEM dequant mode or native FP8 mode (`moe_fp8_fake_quant_hoist` /
  `moe_fp8_native_fwd`).
  """

  native: bool = False
  vmem_dlhs: bool = True
  lhs_quant_block_size: int = 0
  lhs_f32_scale: bool = True
  acc_dtype: Any = jnp.dtype(jnp.float32)

  @classmethod
  def pspec(
      cls,
      weight_pspec,
      *,
      dtype=jnp.dtype(jnp.bfloat16),
      native: bool = False,
      vmem_dlhs: bool = True,
      lhs_quant_block_size: int = 0,
      lhs_f32_scale: bool = True,
      acc_dtype=jnp.dtype(jnp.float32),
  ):
    """Returns the `shard_map` in_spec for an `Fp8SteWeight` whose codes are sharded as `weight_pspec`."""
    if weight_pspec is None:
      return None
    spec = pspec3(weight_pspec)
    return cls(
        spec,
        spec,
        jax.sharding.PartitionSpec(spec[0], None, spec[2]),
        dtype=jnp.dtype(dtype),
        native=native,
        vmem_dlhs=vmem_dlhs,
        lhs_quant_block_size=int(lhs_quant_block_size),
        lhs_f32_scale=bool(lhs_f32_scale),
        acc_dtype=jnp.dtype(acc_dtype),
    )

  @classmethod
  def concat_last(cls, first, second):
    """Concatenates `[first | second]` along the output channel axis for prefused `wi`."""
    return dataclasses.replace(
        first, **{f: jnp.concatenate([getattr(first, f), getattr(second, f)], axis=-1) for f in ("ste", "codes", "scale")}
    )


@functools.partial(jax.tree_util.register_dataclass, data_fields=["ste", "codes", "scale"], meta_fields=["dtype"])
@dataclass
class Fp8SteTokens(_Fp8SteCarrier):
  """Pre-quantized FP8 tokens `[..., K]` with per-row f32 scale `[..., 1]` and zero `ste` cotangent anchor."""


def dequantize_weight_codes_ste(
    w: Array,
    codes: Array,
    scale: Array,
    grad_transform: Callable[[Array], Array] | None = None,
    *,
    in_vmem: bool = False,
    native: bool = False,
    vmem_dlhs: bool = True,
    lhs_quant_block_size: int = 0,
    lhs_f32_scale: bool = True,
    acc_dtype: DType = jnp.float32,
) -> Any:
  """Dequantizes `quantize_weight_codes_per_channel` codes, with a straight-through gradient into `w`.

  Forward: `(codes.astype(float32) * scale).astype(w.dtype)`, the expression `fake_quantize_weight_per_channel`
  uses; `w` itself is not read. With `in_vmem=True` or `native=True`, returns an `Fp8SteWeight` carrier instead.
  Backward: the output cotangent goes to `w` unchanged (after `grad_transform`, e.g. the sharding constraint
  that the transpose of a gather would apply), like the straight-through `w_q + (w - stop_gradient(w))`; the
  codes and the scale get no gradient. `codes` and `scale` may be all-gathered copies of the ones computed from
  the shard `w`.
  """
  dtype = w.dtype

  @jax.custom_vjp
  def _dequant(w, codes, scale):
    del w
    if in_vmem or native:
      # zeros_like keeps the codes' sharding, which explicit-mode meshes check at the shard_map boundary.
      return Fp8SteWeight(
          jnp.zeros_like(codes, dtype=dtype),
          codes,
          scale,
          dtype=jnp.dtype(dtype),
          native=native,
          vmem_dlhs=vmem_dlhs,
          lhs_quant_block_size=int(lhs_quant_block_size),
          lhs_f32_scale=bool(lhs_f32_scale),
          acc_dtype=jnp.dtype(acc_dtype),
      )
    return (codes.astype(jnp.float32) * scale).astype(dtype)

  def _dequant_fwd(w, codes, scale):
    return _dequant(w.value, codes.value, scale.value), None

  def _dequant_bwd(_, g):
    g = g.ste if isinstance(g, Fp8SteWeight) else g
    if isinstance(g, jax.custom_derivatives.SymbolicZero):
      return None, None, None
    return (g if grad_transform is None else grad_transform(g)), None, None

  _dequant.defvjp(_dequant_fwd, _dequant_bwd, symbolic_zeros=True)
  return _dequant(w, codes, scale)


@dataclass
class Quantization:
  """Base class for quantization configurations"""

  # Whether this backend's dot_general draws RNGs at apply time, as AQT and NVFP4
  # stochastic rounding do. False lets the Linen->NNX bridge drop its forked Rngs after
  # init; the default makes opting out deliberate.
  needs_apply_rngs: ClassVar[bool] = True

  def dot_general_cls(self, mesh_axes: Tuple[str, ...] = ()):
    """Placeholder for dot_general implementation in subclasses."""

  def einsum(self, dtype: DType = jnp.float32):
    """Placeholder for einsum implementation in subclasses."""


class JaxBlockScaledDotGeneral(nnx.Module):
  """Stateless OCP MX dot_general: `jax.nn.scaled_dot_general` with one config for both operands and one for the gradient.

  `mode` and `gradient_mode` are `jax.nn.get_scaled_dot_general_config` names, "mxfp8" or "mxfp4" (mxfp4 needs
  jax>=0.12.0); the matching MaxText `quantization` value is the same name with a `jax_` prefix.
  """

  def __init__(self, mode: str, gradient_mode: str | None = None):
    gradient_mode = gradient_mode or mode
    # Reject a mode this JAX lacks here, not at trace time.
    for name in (mode, gradient_mode):
      try:
        jax.nn.get_scaled_dot_general_config(name)
      except (AttributeError, ValueError) as e:
        raise ValueError(
            f"quantization=jax_{mode} needs a JAX with scaled_dot_general mode '{name}' (mxfp4: jax>=0.12.0)"
        ) from e
    self.mode = mode
    self.gradient_mode = gradient_mode

  def __call__(
      self,
      lhs: jax.Array,
      rhs: jax.Array,
      dimension_numbers: jax.lax.DotDimensionNumbers,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
  ) -> jax.Array:
    # jax.nn.scaled_dot_general takes no precision argument.
    del precision
    output_dtype = jnp.result_type(lhs, rhs) if preferred_element_type is None else preferred_element_type
    config = jax.nn.get_scaled_dot_general_config(self.mode)
    gradient_config = jax.nn.get_scaled_dot_general_config(self.gradient_mode)
    self._check_contracting_dims(lhs, rhs, dimension_numbers, config.block_size)
    return jax.nn.scaled_dot_general(
        lhs, rhs, dimension_numbers, preferred_element_type=output_dtype, configs=[config, config, gradient_config]
    )

  def _check_contracting_dims(
      self, lhs: jax.Array, rhs: jax.Array, dimension_numbers: jax.lax.DotDimensionNumbers, block: int
  ) -> None:
    """Checks that the contracting dims are a whole number of blocks.

    Three GEMMs are checked here:
    - forward, y = x @ W
    - backward, dx = g @ W^T
    - backward, dW = x^T @ g
    """
    (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers
    lhs_free = [d for d in range(lhs.ndim) if d not in lhs_contract and d not in lhs_batch]
    rhs_free = [d for d in range(rhs.ndim) if d not in rhs_contract and d not in rhs_batch]
    contracting_sizes = {
        "forward (y = x @ W)": math.prod(lhs.shape[d] for d in lhs_contract),
        "input gradient (dx = g @ W^T)": math.prod(rhs.shape[d] for d in rhs_free),
        "weight gradient (dW = x^T @ g)": math.prod(lhs.shape[d] for d in lhs_free),
    }
    for gemm, k in contracting_sizes.items():
      if k < block or k % block != 0:
        raise ValueError(
            f"quantization=jax_{self.mode}: the {gemm} GEMM contracts over {k} elements, which must be at least"
            f" {block} and a multiple of {block}; lhs {lhs.shape}, rhs {rhs.shape}, dimension_numbers"
            f" {dimension_numbers}."
        )


@dataclass
class JaxBlockScaledQuantization(Quantization):
  """Configures OCP MX quantization through `jax.nn.scaled_dot_general`."""

  # MX scales are the per-block amax of the data; no RNG is used at apply time.
  needs_apply_rngs: ClassVar[bool] = False

  quant_mode = "train"
  mode: str
  gradient_mode: str | None = None

  def dot_general_cls(self, mesh_axes: Tuple[str, ...] = ()):
    del mesh_axes
    return functools.partial(JaxBlockScaledDotGeneral, mode=self.mode, gradient_mode=self.gradient_mode)

  def einsum(self, *args, **kwargs):
    del args, kwargs
    raise ValueError(f"quantization='jax_{self.mode}' does not support einsum.")


def infer_scale_granularity(scale_shape: Tuple[int, ...]) -> Tuple[str, int | None]:
  """Infers quantization scheme ('per_tensor', 'per_channel', or 'block_wise') from scale shape."""
  nontrivial_axes = [i for i, s in enumerate(scale_shape) if s > 1]
  if not nontrivial_axes:
    return "per_tensor", None
  if len(nontrivial_axes) == 1:
    return "per_channel", nontrivial_axes[0]
  return "block_wise", None


def resolve_fp8_scale_scheme(
    kernel_shape: Tuple[int, ...],
    scale_shape: Tuple[int, ...],
    rhs_axis: int,
) -> str:
  """Resolves the FP8 weight scale scheme ('per_tensor', 'per_channel', or 'block_wise').

  Unlike `infer_scale_granularity`, this accounts for multi-axis output kernels
  (e.g. 3D `(embed, heads, head_dim)`) where a per-output-channel scale has shape
  `(1, heads, head_dim)`: because the contracted axis `rhs_axis` has scale dimension 1,
  there is no subchannel tiling along the contracted axis and the scheme is `'per_channel'`.
  """
  norm_rhs_axis = rhs_axis if rhs_axis >= 0 else len(kernel_shape) + rhs_axis
  if math.prod(scale_shape) == 1:
    return "per_tensor"
  if len(scale_shape) == len(kernel_shape):
    if scale_shape[norm_rhs_axis] == 1:
      return "per_channel"
    return "block_wise"
  return "per_channel"


def quantize_fp8_activations(
    inputs: jnp.ndarray,
    lhs_axis: int,
    scheme: str,
    rhs_block_size: int | None = None,
    compute_dtype: DType = jnp.bfloat16,
    act_calibration_method: str = "absmax",
) -> qwix.QArray:
  """Quantizes activations to FP8 `qwix.QArray` for `native_fp8_dot_general`."""
  norm_lhs_axis = lhs_axis if lhs_axis >= 0 else inputs.ndim + lhs_axis
  channelwise_axes = [d for d in range(inputs.ndim) if d != norm_lhs_axis]
  if scheme in ("per_tensor", "per_channel"):
    tiled_axes = {}
  else:
    tiled_axes = {norm_lhs_axis: rhs_block_size}
  if is_static_calibration(act_calibration_method):
    channelwise_axes = []
    tiled_axes = {}
  return qwix.quantize(
      jnp.asarray(inputs, compute_dtype),
      jnp.float8_e4m3fn,
      channelwise_axes=channelwise_axes,
      tiled_axes=tiled_axes,
      calibration_method=act_calibration_method,
  )


def quantize_dense_weight_per_channel(
    w: jnp.ndarray,
    contract_axis: int = 0,
    weight_dtype: DType = jnp.float8_e4m3fn,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Per-output-channel absmax quantization of a `DenseGeneral` kernel with one contracted axis.

  Reuses `quantize_weight_per_channel` (the MoE / WeightConverter helper) on a `(1, in, out)` view, so dense
  and MoE weights share one rounding, clipping and zero-channel rule.

  Returns:
    (quantized kernel with `w`'s shape, float32 scale with `w`'s rank and `contract_axis` set to 1).
  """
  contract_axis = contract_axis % w.ndim
  moved = jnp.moveaxis(w, contract_axis, 0)
  out_shape = moved.shape[1:]
  q_w, scale = quantize_weight_per_channel(
      moved.reshape(1, moved.shape[0], math.prod(out_shape)), channel_axis=2, weight_dtype=weight_dtype
  )
  q_w = jnp.moveaxis(q_w.reshape(moved.shape), 0, contract_axis)
  return q_w, jnp.expand_dims(scale.reshape(out_shape), contract_axis)


def requantize_blockwise_fp8_to_per_channel(
    kernel: jnp.ndarray,
    kernel_scale: jnp.ndarray,
    contract_axis: int = 0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Converts a block-wise quantized FP8 weight and scale to per-output-channel FP8.

  Collapses the contracted axis (`contract_axis`) of `kernel_scale` to 1 and computes
  one scale per output channel across all non-contracted axes. This eliminates
  subchannel block tiling along the contracted axis in `native_fp8_dot_general`.
  """
  w_deq = dequantize_weight(kernel, kernel_scale, compute_dtype=jnp.float32)
  q_kernel, per_channel_scale = quantize_dense_weight_per_channel(w_deq, contract_axis, weight_dtype=kernel.dtype)
  return q_kernel, per_channel_scale.astype(kernel_scale.dtype)


def native_fp8_dot_general(
    inputs: jnp.ndarray | qwix.QArray,
    quantized_kernel: jnp.ndarray,
    kernel_scale: jnp.ndarray,
    scale_block_size: int | Tuple[int, ...] | None,
    axis: Tuple[int, ...],
    contract_ind: Tuple[int, ...],
    compute_dtype: DType = jnp.bfloat16,
    precision: jax.lax.PrecisionLike = None,
    out_sharding: NamedSharding | None = None,
    act_calibration_method: str = "absmax",
) -> jnp.ndarray:
  """Computes dot_general with pre-quantized FP8 weights without dequantization."""
  if len(axis) != 1 or len(contract_ind) != 1:
    raise NotImplementedError(
        "native_fp8_dot_general only supports a single contracted axis per "
        f"operand, got axis={axis}, contract_ind={contract_ind}."
    )
  lhs_axis = axis[0]
  rhs_axis = contract_ind[0]
  norm_rhs_axis = rhs_axis if rhs_axis >= 0 else quantized_kernel.ndim + rhs_axis

  # Qwix requires scale.ndim == qvalue.ndim. Determine scheme before reshaping minimal-rank scales.
  scheme = resolve_fp8_scale_scheme(quantized_kernel.shape, kernel_scale.shape, norm_rhs_axis)
  if kernel_scale.ndim != quantized_kernel.ndim:
    if scheme == "per_tensor":
      kernel_scale = kernel_scale.reshape((1,) * quantized_kernel.ndim)
    else:
      # Reshape flattened per-channel scale over output axes.
      out_axes_shape = tuple(d for i, d in enumerate(quantized_kernel.shape) if i != norm_rhs_axis)
      if kernel_scale.size != math.prod(out_axes_shape):
        raise ValueError(
            f"kernel_scale with shape {kernel_scale.shape} does not match the "
            f"kernel's non-contracted output shape {out_axes_shape} (kernel "
            f"shape {quantized_kernel.shape}, contracted axis {rhs_axis})."
        )
      kernel_scale = jnp.expand_dims(kernel_scale.reshape(out_axes_shape), axis=norm_rhs_axis)

  rhs = qwix.QArray(qvalue=quantized_kernel, scale=kernel_scale)
  if isinstance(inputs, qwix.QArray):
    lhs = inputs
  elif is_no_act_quantization(act_calibration_method):
    if scheme == "block_wise":
      # W8A16 keeps the activations unquantized, which only maps to a native MXU matmul with per-tensor or
      # per-channel weight scales; a block-wise scale would need the activations tiled along K.
      raise ValueError(
          f"act_quantization_calibration_method={act_calibration_method!r} (W8A16) needs per-tensor or per-channel "
          f"FP8 weight scales, got block-wise scales of shape {kernel_scale.shape} for kernel {quantized_kernel.shape}. "
          "Set fp8_dense_per_channel=true to requantize block-wise FP8 checkpoints to per-channel after loading."
      )
    lhs = jnp.asarray(inputs, compute_dtype)
  else:
    rhs_block_size = scale_block_size[norm_rhs_axis] if isinstance(scale_block_size, (list, tuple)) else scale_block_size
    if rhs_block_size is None and scheme == "block_wise":
      rhs_block_size = quantized_kernel.shape[norm_rhs_axis] // kernel_scale.shape[norm_rhs_axis]
    lhs = quantize_fp8_activations(
        inputs,
        lhs_axis=lhs_axis,
        scheme=scheme,
        rhs_block_size=rhs_block_size,
        compute_dtype=compute_dtype,
        act_calibration_method=act_calibration_method,
    )
  dimension_numbers = (((lhs_axis,), (rhs_axis,)), ((), ()))
  out = qwix.dot_general(lhs, rhs, dimension_numbers, precision=precision, preferred_element_type=jnp.float32)
  out = out.astype(compute_dtype)
  if out_sharding is not None:
    out = jax.lax.with_sharding_constraint(out, out_sharding)
  return out


@dataclass
class ServeFp8WeightQuantization(Quantization):
  """Marks a layer as using native FP8 compute without weight dequantization.

  Weights are FP8 with static scales loaded from the checkpoint. Activations (matmul
  inputs) are quantized to FP8 according to `act_calibration_method`:

    - "absmax" (default): dynamic scale computed from the activation at runtime.
    - "fixed,-A,A" or "fixed,A": static per-tensor scale A / 448, no runtime reduction.

  The setting applies to the dense layers (`native_fp8_dot_general`) and to the routed
  experts on the tpu-inference fused MoE path (`static_act_scale`).
  """

  quant_mode = None
  act_calibration_method: str = "absmax"
  # Train-mode straight-through FP8 fake quantization of unquantized DenseGeneral kernels (fp8_dense_fake_quant).
  fake_quant: bool = False
  # FP8 DenseGeneral layers without a weight_block_size use per-output-channel scales (fp8_dense_per_channel).
  dense_per_channel: bool = False

  def __post_init__(self):
    if is_static_calibration(self.act_calibration_method):
      # Fail at config time on e.g. an asymmetric range instead of at trace time.
      get_static_scale(jnp.float8_e4m3fn, self.act_calibration_method)

  def static_act_scale(self) -> jax.Array | None:
    """Returns the static per-tensor activation scale as a float32 [1, 1] array.

    Returns None when activations use dynamic scaling.
    """
    if not is_static_calibration(self.act_calibration_method):
      return None
    scale = get_static_scale(jnp.float8_e4m3fn, self.act_calibration_method)
    return jnp.full((1, 1), scale, dtype=jnp.float32)


def is_static_calibration(calibration_method: str | None) -> bool:
  """Whether `calibration_method` is a fixed-range (static scale) calibration."""
  return bool(calibration_method) and calibration_method.lower().startswith("fixed")


def is_no_act_quantization(calibration_method: str | None) -> bool:
  """Whether activation quantization is disabled (native W8A16 MXU dot_general)."""
  return bool(calibration_method) and calibration_method.lower() in ("none", "w8a16", "bf16")


def prepare_fused_gmm_scale(scale: jnp.ndarray, kernel_shape: Tuple[int, ...]) -> jnp.ndarray:
  """Expands a per-expert weight scale to gmm_v2's rhs_scale
  layout: (num_experts, num_k_blocks, 1, n_dim). This kernel needs a scale per
  output (N) channel, unlike gmm v2 elsewhere -- N-axis groups that
  shared one value in the checkpoint are expanded by repeating it (lossless).
  """
  num_experts, k_dim, n_dim = kernel_shape
  if scale.ndim == 1:
    scale = scale.reshape(num_experts, 1, 1)
  if scale.ndim != 3 or scale.shape[0] != num_experts:
    raise ValueError(f"Unexpected weight scale shape {scale.shape} for kernel shape {kernel_shape}.")
  _, k_blocks, n_blocks = scale.shape
  if k_dim % k_blocks != 0 or n_dim % n_blocks != 0:
    raise ValueError(f"Weight scale shape {scale.shape} does not evenly divide kernel shape {kernel_shape}.")
  n_repeat = n_dim // n_blocks
  scale = jnp.repeat(scale.astype(jnp.float32), n_repeat, axis=2)  # (E, k_blocks, n_dim)
  return jnp.expand_dims(scale, axis=2)  # (E, k_blocks, 1, n_dim)


def _tiling_fn(lhs, rhs, dimension_numbers, tile_size):
  """apply tiling function"""
  del lhs, rhs

  (lhs_ca, rhs_ca), _ = dimension_numbers
  ret = tiled_dot_general.Cfg(
      lhs=tiled_dot_general.TensorTiling(contraction_axes=[], remaining_axes=[]),
      rhs=tiled_dot_general.TensorTiling(contraction_axes=[], remaining_axes=[]),
  )

  for lhs_idx, rhs_idx in zip(lhs_ca, rhs_ca):
    ret.lhs.contraction_axes.append(tiled_dot_general.AxisTiling(axis=lhs_idx, tile_size=tile_size, tile_count=None))
    ret.rhs.contraction_axes.append(tiled_dot_general.AxisTiling(axis=rhs_idx, tile_size=tile_size, tile_count=None))

  return ret


def _rhs_axis_metadata_wrapper(
    x: jnp.ndarray,
    tile_map,
    no_sharding_axis: Sequence[int],
    mesh_axes: Tuple[str, ...],
    is_tiled: bool,
    replicate_scale: bool = False,
):
  """right-hand-side axis metadata wrapper"""
  if replicate_scale:
    # Temporarily using the shape to identify the scale.
    # TODO: remove the replication once the 2d sharding quantization
    # works as expected.
    if len(x.shape) == 1:
      return nn.with_logical_partitioning((lambda: x), tuple(None for _ in mesh_axes))()

  mesh_axes = list(mesh_axes)  # pyrefly: ignore[bad-assignment]
  if is_tiled:
    # tile_map is a mapping between original rank and a list of new, tiled rank.
    if len(mesh_axes) < len(tile_map):
      mesh_axes = [None] * (len(tile_map) - len(mesh_axes)) + mesh_axes  # pyrefly: ignore[unsupported-operation]
    new_mesh_axes = [None] * len(x.shape)
    for orig_rank, new_rank in tile_map.items():
      assert new_rank
      assert len(new_rank) <= 2
      new_mesh_axes[new_rank[-1]] = mesh_axes[orig_rank]
    mesh_axes = new_mesh_axes  # pyrefly: ignore[bad-assignment]

  if mesh_axes is not None and len(mesh_axes) > 0:
    for no_shard_idx in no_sharding_axis:
      if no_shard_idx < len(mesh_axes):
        mesh_axes[no_shard_idx] = None  # pyrefly: ignore[unsupported-operation]

  return nn.with_logical_partitioning((lambda: x), mesh_axes)()


@dataclass
class AqtQuantization:
  """Configures AQT quantization github.com/google/aqt."""

  # Declared, not inherited: this class sits outside the Quantization hierarchy. AQT
  # sets rng_type="jax.uniform" and stochastic rounding draws at apply time.
  needs_apply_rngs: ClassVar[bool] = True

  quant_dg: aqt_config.DotGeneral
  quant_mode: aqt_flax.QuantMode = aqt_flax.QuantMode.TRAIN
  replicate_scale: bool = False

  def _get_mixed_precision_cfg(self):
    """get configuration for mixed precision"""
    quant_dg = None
    is_tiled = False
    tiling_fn = None
    # pylint: disable=protected-access
    module_path = "/".join(nn.module._context.module_stack[-1].path)  # pyrefly: ignore[missing-attribute]
    tile_size = -1
    for layer_name_re, layer_quant_dg in self.quant_dg.items():  # pyrefly: ignore[missing-attribute]
      if re.fullmatch(layer_name_re, module_path):
        quant_dg, tile_size = layer_quant_dg
    if quant_dg is None:
      quant_dg, tile_size = self.quant_dg[DEFAULT]  # pyrefly: ignore[bad-index]
    if tile_size != -1:
      is_tiled = True
      tiling_fn = functools.partial(_tiling_fn, tile_size=tile_size)
    return quant_dg, is_tiled, tiling_fn

  def _get_rhs_axis_metadata_wrapper(
      self, mesh_axes: Tuple[str, ...] = (), is_tiled: bool = False, replicate_scale: bool = False
  ):
    if self.quant_mode == aqt_flax.QuantMode.CONVERT:
      return None
    return functools.partial(
        _rhs_axis_metadata_wrapper, mesh_axes=mesh_axes, is_tiled=is_tiled, replicate_scale=replicate_scale
    )

  def dot_general_cls(self, mesh_axes: Tuple[str, ...] = ()):
    """Returns dot_general configured with aqt params."""
    if isinstance(self.quant_dg, dict):
      quant_dg, is_tiled, tiling_fn = self._get_mixed_precision_cfg()
    else:
      quant_dg, is_tiled, tiling_fn = self.quant_dg, False, None
    rhs_axis_metadata_wrapper = self._get_rhs_axis_metadata_wrapper(
        mesh_axes, is_tiled, replicate_scale=self.replicate_scale
    )
    # module_path = "/".join(nn.module._context.module_stack[-1].path)
    # print(f"quant_dg: {quant_dg}, is_tiled: {is_tiled}, module_path: {module_path}")
    aqt_dg_cls = functools.partial(
        aqt_flax.AqtDotGeneral,
        quant_dg,
        rhs_quant_mode=self.quant_mode,
        lhs_freeze_mode=aqt_flax.FreezerMode.NONE,
        rhs_freeze_mode=aqt_flax.FreezerMode.CALIBRATION_AND_VALUE,
        rhs_axis_metadata_wrapper=rhs_axis_metadata_wrapper,
        use_legacy_freezer=False,
        tiling_fn=tiling_fn,
    )
    return aqt_dg_cls

  def einsum(self, mesh_axes: Tuple[str, ...] = ()):
    """Returns einsum configured with aqt params."""
    if isinstance(self.quant_dg, dict):
      quant_dg, is_tiled, tiling_fn = self._get_mixed_precision_cfg()
    else:
      quant_dg, is_tiled, tiling_fn = self.quant_dg, False, None

    rhs_axis_metadata_wrapper = self._get_rhs_axis_metadata_wrapper(
        mesh_axes, is_tiled, replicate_scale=self.replicate_scale
    )
    aqt_einsum = functools.partial(
        aqt_flax.AqtEinsum(
            cfg=quant_dg,
            rhs_quant_mode=self.quant_mode,
            lhs_freeze_mode=aqt_flax.FreezerMode.NONE,
            rhs_freeze_mode=aqt_flax.FreezerMode.CALIBRATION_AND_VALUE,
            rhs_axis_metadata_wrapper=rhs_axis_metadata_wrapper,
            use_legacy_freezer=False,
            tiling_fn=tiling_fn,
        )
    )
    return aqt_einsum


@dataclass
class QwixQuantization:
  """Configures Qwix quantization github.com/google/qwix, for training only."""

  # Declared, not inherited: this class sits outside the Quantization hierarchy.
  needs_apply_rngs: ClassVar[bool] = True

  quant_mode = "train"  # needed by external call
  act_calibration_method: str = "absmax"
  weight_calibration_method: str = "absmax"
  bwd_calibration_method: str = "absmax"

  def _get_fp8_full_qwix_config(self) -> dot_general_qt.DotGeneralQtConfig:
    """Returns Qwix dot_general config for fp8_full quantization."""
    return dot_general_qt.DotGeneralQtConfig(
        lhs_qtype=jnp.float8_e4m3fn,  # activation
        rhs_qtype=jnp.float8_e4m3fn,  # weight
        dlhs_grad_qtype=jnp.float8_e5m2,  # activation gradient
        drhs_grad_qtype=jnp.float8_e5m2,  # weight gradient
        lhs_calibration_method=self.act_calibration_method,
        rhs_calibration_method=self.weight_calibration_method,
        dlhs_grad_calibration_method=self.bwd_calibration_method,
        drhs_grad_calibration_method=self.bwd_calibration_method,
        tile_size=None,
    )

  def dot_general_cls(self, mesh_axes: Tuple[str, ...] = ()):
    """Returns Qwix dot_general."""
    return functools.partial(QwixDotGeneral, config=self._get_fp8_full_qwix_config())

  def einsum(self, mesh_axes: Tuple[str, ...] = ()):
    """Returns Qwix einsum."""
    return QwixEinsum(config=self._get_fp8_full_qwix_config())


class QwixDotGeneral(nnx.Module):
  """A callable class for Qwix dot_general."""

  def __init__(self, config: dot_general_qt.DotGeneralQtConfig):
    self.config = config

  def __call__(
      self,
      lhs: jax.Array,
      rhs: jax.Array,
      dimension_numbers: jax.lax.DotDimensionNumbers,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      *,
      out_sharding=None,
  ) -> jax.Array:
    return dot_general_qt.dot_general_qt(lhs, rhs, dimension_numbers, self.config)


class QwixEinsum(nnx.Module):
  """A callable class for Qwix einsum."""

  def __init__(self, config: dot_general_qt.DotGeneralQtConfig):
    self.config = config

  def __call__(
      self,
      einsum_str: str,
      *operands: jax.Array,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      _dot_general: Callable[..., jax.Array] | None = None,
      out_sharding=None,
  ) -> jax.Array:
    def custom_dot_general(*args, **kwargs):
      return dot_general_qt.dot_general_qt(*args[:3], self.config)  # pyrefly: ignore[bad-argument-count]

    with jax.disable_jit():
      return jnp.einsum(
          einsum_str,
          *operands,
          precision=precision,
          preferred_element_type=preferred_element_type,
          _dot_general=custom_dot_general,
          out_sharding=out_sharding,
      )


@dataclass
class Fp8Quantization(Quantization):
  """Configures Fp8 quantization for NVIDIA GPUs"""

  # Flax's fp8 ops scale from amax history, never from make_rng at apply time.
  needs_apply_rngs: ClassVar[bool] = False

  quant_mode = "train"
  # The forward dtype, for callers that quantize an operand themselves rather than through
  # `dot_general_cls` or `einsum`, such as the grouped matmul in MoE.
  quantize_dtype = jnp.float8_e4m3fn

  def dot_general_cls(self, mesh_axes: Tuple[str, ...] = ()):
    """Returns dot_general configured with aqt params."""
    return Fp8DirectDotGeneralOp

  def einsum(self, dtype: DType = jnp.float32):
    return _Fp8EinsumWrapper(dtype=dtype)


_OVERWRITE_WITH_GRADIENT = variablelib.variable_type_from_name("_overwrite_with_gradient", allow_register=True)


def _fp8_dot_inputs(*args, **kwargs):
  """Splits dot_general arguments the way Flax's fp8 ops do: the kernel's dtype is the computation dtype."""
  del kwargs
  assert len(args) == 3
  x, k, dimension_numbers = args
  return jnp.asarray(x, k.dtype), k, dimension_numbers, k.dtype


class _Fp8Stats(nnx.Module):
  """The scales and amax histories of an fp8 op, kept the way Flax's `Fp8DotGeneralBase` keeps them.

  They are `_overwrite_with_gradient` variables: the fp8 ops return their new values as gradients,
  and the train step writes those back instead of applying the optimizer.
  """

  def __init__(self, amax_history_length: int = 1024):
    self.input_amax_history = _OVERWRITE_WITH_GRADIENT(jnp.zeros((amax_history_length,), jnp.float32))
    self.kernel_amax_history = _OVERWRITE_WITH_GRADIENT(jnp.zeros((amax_history_length,), jnp.float32))
    self.output_grad_amax_history = _OVERWRITE_WITH_GRADIENT(jnp.zeros((amax_history_length,), jnp.float32))
    self.input_scale = _OVERWRITE_WITH_GRADIENT(jnp.ones((1,), jnp.float32))
    self.kernel_scale = _OVERWRITE_WITH_GRADIENT(jnp.ones((1,), jnp.float32))
    self.output_grad_scale = _OVERWRITE_WITH_GRADIENT(jnp.ones((1,), jnp.float32))

  def scaled_dot_general(self, compute_dtype: DType):
    """Flax's `fp8_scaled_dot_general` bound to these scales and amax histories."""
    return functools.partial(
        fp8_ops.fp8_scaled_dot_general,
        lhs_scale=self.input_scale[...],
        rhs_scale=self.kernel_scale[...],
        grad_scale=self.output_grad_scale[...],
        lhs_amax_history=self.input_amax_history[...],
        rhs_amax_history=self.kernel_amax_history[...],
        grad_amax_history=self.output_grad_amax_history[...],
        quantize_compute_type=compute_dtype,
    )

  def quantize_inputs(self, compute_dtype: DType, e4m3_dtype: DType, x, k):
    x_qdq = fp8_ops.in_qdq(compute_dtype, e4m3_dtype, x, self.input_scale[...], self.input_amax_history[...])
    k_qdq = fp8_ops.in_qdq(compute_dtype, e4m3_dtype, k, self.kernel_scale[...], self.kernel_amax_history[...])
    return x_qdq, k_qdq

  def quantize_output_grad(self, compute_dtype: DType, e5m2_dtype: DType, y):
    return fp8_ops.out_qdq(compute_dtype, e5m2_dtype, y, self.output_grad_scale[...], self.output_grad_amax_history[...])


class Fp8DirectDotGeneralOp(_Fp8Stats):
  """Flax's `Fp8DirectDotGeneralOp` as an NNX module.

  It keeps Flax's class name: layers store it as "<class name>_0", and checkpoints use that path.
  """

  def __call__(self, *args, **kwargs):
    x, k, dimension_numbers, compute_dtype = _fp8_dot_inputs(*args, **kwargs)
    return self.scaled_dot_general(compute_dtype)(x, k, dimension_numbers, precision=None, preferred_element_type=x.dtype)


class NANOOFp8DotGeneralOp(_Fp8Stats):
  """Flax's `NANOOFp8DotGeneralOp` as an NNX module, using the fnuz fp8 formats of AMD MI300/MI325."""

  def __call__(self, *args, **kwargs):
    x, k, dimension_numbers, compute_dtype = _fp8_dot_inputs(*args, **kwargs)
    x_qdq, k_qdq = self.quantize_inputs(compute_dtype, jnp.float8_e4m3fnuz, x, k)
    y_qdq = fp8_ops.dot_general_with_precision(x_qdq, k_qdq, dimension_numbers)
    return self.quantize_output_grad(compute_dtype, jnp.float8_e5m2fnuz, y_qdq)


class Fp8DirectEinsum(_Fp8Stats):
  """Flax's `Fp8Einsum` as an NNX module. The rhs is the weight and sets the computation dtype."""

  def __call__(self, eqn, lhs, rhs, precision=None, preferred_element_type=None):
    compute_dtype = rhs.dtype
    return jnp.einsum(
        eqn,
        lhs.astype(compute_dtype),
        rhs,
        precision=precision,
        preferred_element_type=preferred_element_type,
        _dot_general=self.scaled_dot_general(compute_dtype),
    )


class _Fp8EinsumWrapper(nnx.Module):
  """Runs `Fp8DirectEinsum` in a given computation dtype."""

  def __init__(self, dtype: DType):
    self.dtype = dtype
    self.fp8_einsum = Fp8DirectEinsum()

  def __call__(self, eqn, lhs, rhs, **kwargs):
    # The fp8 einsum takes its computation dtype from rhs and casts lhs to it.
    return self.fp8_einsum(eqn, lhs, rhs.astype(self.dtype), **kwargs)


class Fp8Einsum(_Fp8Stats):
  """An fp8 einsum op."""

  def __init__(
      self,
      amax_history_length: int = 1024,
      e4m3_dtype: DType = jnp.float8_e4m3fn,
      e5m2_dtype: DType = jnp.float8_e5m2,
      dtype: DType = jnp.float32,
  ):
    super().__init__(amax_history_length)
    self.e4m3_dtype = e4m3_dtype
    self.e5m2_dtype = e5m2_dtype
    self.dtype = dtype

  def __call__(self, eqn, *args, **kwargs):
    assert len(args) == 2
    comp_dtype = self.dtype
    x = jnp.asarray(args[0], comp_dtype)
    k = jnp.asarray(args[1], comp_dtype)
    x_qdq, k_qdq = self.quantize_inputs(comp_dtype, self.e4m3_dtype, x, k)
    y_qdq = jnp.einsum(eqn, x_qdq, k_qdq, _dot_general=fp8_ops.dot_general_with_precision)
    return self.quantize_output_grad(comp_dtype, self.e5m2_dtype, y_qdq)


@dataclass
class NANOOFp8Quantization(Quantization):
  """Configures NANOO Fp8 quantization for AMD MI300/MI325 GPUs"""

  # Same as Fp8Quantization: the NANOO fp8 op never draws at apply time.
  needs_apply_rngs: ClassVar[bool] = False

  quant_mode = "train"
  quantize_dtype = jnp.float8_e4m3fnuz

  def dot_general_cls(self, mesh_axes: Tuple[str, ...] = ()):
    """Returns dot_general configured with aqt params."""
    return NANOOFp8DotGeneralOp

  def einsum(self, dtype: DType = jnp.float32):
    """Returns an einsum using the NANOO (fnuz) fp8 formats of AMD MI300/MI325."""
    return Fp8Einsum(dtype=dtype, e4m3_dtype=jnp.float8_e4m3fnuz, e5m2_dtype=jnp.float8_e5m2fnuz)


def _get_int8_quant_config(config):
  """Get int8 quantization configuration."""
  drhs_bits = None
  drhs_accumulator_dtype = None
  drhs_local_aqt = None
  if config.quantization_local_shard_count != 0:
    drhs_bits = 8
    drhs_accumulator_dtype = jnp.int32
    drhs_local_aqt = aqt_config.LocalAqt(
        contraction_axis_shard_count=config.quantization_local_shard_count  # pyrefly: ignore[unexpected-keyword]
    )  # pyrefly: ignore[unexpected-keyword]
  return aqt_config.config_v3(
      fwd_bits=8,
      dlhs_bits=8,
      drhs_bits=drhs_bits,
      rng_type="jax.uniform",
      dlhs_local_aqt=None,
      drhs_local_aqt=drhs_local_aqt,
      fwd_accumulator_dtype=jnp.int32,
      dlhs_accumulator_dtype=jnp.int32,
      drhs_accumulator_dtype=drhs_accumulator_dtype,
  )


@dataclass(frozen=True)
class ConstantBoundConfig:
  fwd_lhs_bound: float | None = None
  fwd_rhs_bound: float | None = None
  dlhs_lhs_bound: float | None = None
  dlhs_rhs_bound: float | None = None
  drhs_lhs_bound: float | None = None
  drhs_rhs_bound: float | None = None


def _build_const_scale_config(
    aqt_dg: aqt_config.DotGeneral,
    cst_bound_config: ConstantBoundConfig,
) -> aqt_config.DotGeneral:
  """Build a constant scale config for AQT dot general.

  Args:
    aqt_dg: The AQT dot general config.
    cst_bound_config: The constant bound config.

  Returns:
    The AQT dot general config with constant scale config.
  """
  if cst_bound_config.fwd_lhs_bound is not None:
    aqt_dg.fwd.dg_quantizer.lhs.calibration = functools.partial(  # pyrefly: ignore[missing-attribute]
        calibration.ConstantCalibration, bound=cst_bound_config.fwd_lhs_bound
    )
  if cst_bound_config.fwd_rhs_bound is not None:
    aqt_dg.fwd.dg_quantizer.rhs.calibration = functools.partial(  # pyrefly: ignore[missing-attribute]
        calibration.ConstantCalibration, bound=cst_bound_config.fwd_rhs_bound
    )
  if cst_bound_config.dlhs_lhs_bound:
    aqt_dg.dlhs.dg_quantizer.lhs.calibration = functools.partial(  # pyrefly: ignore[missing-attribute]
        calibration.ConstantCalibration, bound=cst_bound_config.dlhs_lhs_bound
    )

  if cst_bound_config.dlhs_rhs_bound is not None:
    aqt_dg.dlhs.dg_quantizer.rhs.calibration = functools.partial(  # pyrefly: ignore[missing-attribute]
        calibration.ConstantCalibration, bound=cst_bound_config.dlhs_rhs_bound
    )

  if cst_bound_config.drhs_lhs_bound is not None:
    aqt_dg.drhs.dg_quantizer.lhs.calibration = functools.partial(  # pyrefly: ignore[missing-attribute]
        calibration.ConstantCalibration, bound=cst_bound_config.drhs_lhs_bound
    )

  if cst_bound_config.drhs_rhs_bound is not None:
    aqt_dg.drhs.dg_quantizer.rhs.calibration = functools.partial(  # pyrefly: ignore[missing-attribute]
        calibration.ConstantCalibration, bound=cst_bound_config.drhs_rhs_bound
    )

  return aqt_dg


@dataclass
class PerTensorScales:
  fwd_lhs: bool = False
  fwd_rhs: bool = False
  dlhs_lhs: bool = False
  dlhs_rhs: bool = False
  drhs_lhs: bool = False
  drhs_rhs: bool = False


def _build_per_tensor_config(
    aqt_dg: aqt_config.DotGeneral,
    per_tensor_scales: PerTensorScales,
) -> aqt_config.DotGeneral:
  """Build a per tensor config for AQT dot general.

  Args:
    aqt_dg: The AQT dot general config.
    per_tensor_scales: The per tensor scales config.

  Returns:
    The AQT dot general config with per tensor config.
  """
  if per_tensor_scales.fwd_lhs:
    aqt_dg.fwd.dg_quantizer.lhs.calib_shared_axes = "per_tensor"  # pyrefly: ignore[missing-attribute]
  if per_tensor_scales.fwd_rhs:
    aqt_dg.fwd.dg_quantizer.rhs.calib_shared_axes = "per_tensor"  # pyrefly: ignore[missing-attribute]
  if per_tensor_scales.dlhs_lhs:
    aqt_dg.dlhs.dg_quantizer.lhs.calib_shared_axes = "per_tensor"  # pyrefly: ignore[missing-attribute]
  if per_tensor_scales.dlhs_rhs:
    aqt_dg.dlhs.dg_quantizer.rhs.calib_shared_axes = "per_tensor"  # pyrefly: ignore[missing-attribute]
  if per_tensor_scales.drhs_lhs:
    aqt_dg.drhs.dg_quantizer.lhs.calib_shared_axes = "per_tensor"  # pyrefly: ignore[missing-attribute]
  if per_tensor_scales.drhs_rhs:
    aqt_dg.drhs.dg_quantizer.rhs.calib_shared_axes = "per_tensor"  # pyrefly: ignore[missing-attribute]
  return aqt_dg


# fp8 training recipe of dynamic scaling with configurable constant_bound_config for static scaling option
def _get_aqt_fp8_default_config(config):
  """Get aqt for 8-bit floating point quantization configuration."""
  aqt_dg = aqt_config.config_v4(
      fwd_bits="e4m3",
      dlhs_bits="e5m2",
      drhs_bits="e5m2",
      use_dummy_static_bound=False,
      fwd_accumulator_dtype=jnp.bfloat16,
      dlhs_accumulator_dtype=jnp.bfloat16,
      drhs_accumulator_dtype=jnp.bfloat16,
      dlhs_use_fwd_quant=False,
      drhs_use_fwd_quant=False,
  )
  constant_bound_config = None

  if len(config.constant_bound_config) == 6:
    (
        fwd_lhs_bound,
        fwd_rhs_bound,
        dlhs_lhs_bound,
        dlhs_rhs_bound,
        drhs_lhs_bound,
        drhs_rhs_bound,
    ) = config.constant_bound_config
    constant_bound_config = ConstantBoundConfig(
        fwd_lhs_bound=fwd_lhs_bound,
        fwd_rhs_bound=fwd_rhs_bound,
        dlhs_lhs_bound=dlhs_lhs_bound,
        dlhs_rhs_bound=dlhs_rhs_bound,
        drhs_lhs_bound=drhs_lhs_bound,
        drhs_rhs_bound=drhs_rhs_bound,
    )
    aqt_dg = _build_const_scale_config(aqt_dg, constant_bound_config)

  aqt_config.set_stochastic_rounding(
      aqt_dg,
      vjp_lhs_stochastic_rounding=False,
      vjp_rhs_stochastic_rounding=False,
      implementation="jax.uniform",
  )

  per_tensor_scales = PerTensorScales(
      fwd_lhs=True,
      fwd_rhs=True,
      dlhs_lhs=True,
      dlhs_rhs=True,
      drhs_lhs=True,
      drhs_rhs=True,
  )
  return _build_per_tensor_config(aqt_dg, per_tensor_scales)


def _get_aqt_fp8_quant_config(config):
  """get aqt for 8-bit floating point quantization configuration"""
  cfg = aqt_config.config_v4(fwd_bits="e4m3", dlhs_bits=None, drhs_bits=None, fwd_accumulator_dtype=jnp.bfloat16)
  return cfg


def _dot_general_make(quant_cfg):
  """Create quantization configs for input matrices to a matmul"""
  lhs_bits = quant_cfg[_A_BITS]
  lhs_scale = quant_cfg[_A_SCALE]
  rhs_bits = quant_cfg[_W_BITS]
  rhs_scale = quant_cfg[_W_SCALE]
  aqt_dg = aqt_config.dot_general_make(lhs_bits=lhs_bits, rhs_bits=rhs_bits)
  if lhs_scale < 1.0:
    aqt_dg.fwd.dg_quantizer.lhs.calibration = functools.partial(  # pyrefly: ignore[missing-attribute]
        calibration.AbsMaxCalibration, scale=lhs_scale
    )  # pyrefly: ignore[missing-attribute]
  if rhs_scale < 1.0:
    aqt_dg.fwd.dg_quantizer.rhs.calibration = functools.partial(  # pyrefly: ignore[missing-attribute]
        calibration.AbsMaxCalibration, scale=rhs_scale
    )  # pyrefly: ignore[missing-attribute]
  return aqt_dg


def _get_default_mp_config(default=None):
  default_config = {_W_BITS: None, _A_BITS: None, _W_SCALE: 1.0, _A_SCALE: 1.0, _TILE_SIZE: -1}
  if default:
    default_config.update(default)
  return default_config


def _get_mixed_precision_quant_config(mixed_precision_config):
  """Set quantization params based on user configuration."""
  ret_config = {}
  default_mp_config = _get_default_mp_config(default=mixed_precision_config.get(DEFAULT, None))
  for layer_name_re, layer_quantization_config in mixed_precision_config.items():
    # Make a copy of default_mp_config to avoid updating original dict
    quant_config = default_mp_config.copy()
    # print(f"Mixed precision config: processing
    # {layer_name_re} - {layer_quantization_config}, default config - {quant_config}")
    if layer_name_re != DEFAULT:
      for k in quant_config:
        quant_config[k] = layer_quantization_config.get(k, default_mp_config[k])
    ret_config[layer_name_re] = [_dot_general_make(quant_config), quant_config["tile_size"]]
  return ret_config


def _get_quant_config(config):
  """Set quantization params based on user configuration."""
  if not config.quantization or config.quantization == "":
    return None
  if config.quantization in JAX_MX_QUANTIZATIONS:
    return config.quantization
  if config.quantization == "int8":
    return _get_int8_quant_config(config)
  if config.quantization == "intmp":
    assert config.quant_cfg_path, "Must specify quant_cfg for mixed precision quantization"
    with open(config.quant_cfg_path, "rt", encoding="utf8") as config_file:
      mixed_precision_config = json.load(config_file)
    return _get_mixed_precision_quant_config(mixed_precision_config)
  if config.quantization == "fp8":
    return "fp8"
  if config.quantization == "nanoo_fp8":
    return "nanoo_fp8"
  if config.quantization == "aqt_fp8":
    return _get_aqt_fp8_quant_config(config)
  if config.quantization == "aqt_fp8_full":
    return _get_aqt_fp8_default_config(config)
  if config.quantization.startswith("te_"):
    return config.quantization

  raise ValueError(f"Invalid value configured for quantization {config.quantization}.")


def in_convert_mode(quant):
  return quant and (quant.quant_mode == aqt_flax.QuantMode.CONVERT)


def in_serve_mode(quant):
  return quant and (quant.quant_mode == aqt_flax.QuantMode.SERVE)


def get_quant_mode(quant_mode_str: str = "train"):
  """Set quant mode."""
  if quant_mode_str == "train":
    return aqt_flax.QuantMode.TRAIN
  elif quant_mode_str == "serve":
    return aqt_flax.QuantMode.SERVE
  elif quant_mode_str == "convert":
    return aqt_flax.QuantMode.CONVERT
  raise ValueError(f"Invalid quantization mode {quant_mode_str}.")


def configure_quantization(config: Config, quant_mode_str: str = "train"):
  """Configure quantization based on user config and quant mode."""
  if config.fp8_dense_fake_quant:
    if config.quantization:
      raise ValueError(f"fp8_dense_fake_quant=True cannot be combined with quantization={config.quantization!r}.")
    # Train-mode only: inference and serving callers keep the unquantized bf16/f32 trainer weights.
    if quant_mode_str != "train":
      return None
    return ServeFp8WeightQuantization(act_calibration_method=config.act_quantization_calibration_method, fake_quant=True)
  if config.quantization == "serve_fp8_weight":
    return ServeFp8WeightQuantization(
        act_calibration_method=config.act_quantization_calibration_method,
        dense_per_channel=config.fp8_dense_per_channel,
    )

  if getattr(config, "use_batch_split_schedule", False) and config.quantization:
    # The older version of batch-split that fully uses qwix quantization.
    if config.quantization == "fp8_full" and not config.use_manual_quantization:
      return QwixQuantization(
          weight_calibration_method=config.weight_quantization_calibration_method,
          act_calibration_method=config.act_quantization_calibration_method,
          bwd_calibration_method=config.bwd_quantization_calibration_method,
      )
    # The pure JAX version of batch-split that uses manual quantization for dot general.
    return None

  if config.quantization and config.use_qwix_quantization:
    return None
  quant_cfg = _get_quant_config(config)
  if quant_cfg:
    if quant_cfg in JAX_MX_QUANTIZATIONS:
      mode = quant_cfg.removeprefix("jax_")
      if quant_mode_str != "train":
        raise ValueError(f"quantization='jax_{mode}' supports quant_mode 'train' only, got '{quant_mode_str}'.")
      return JaxBlockScaledQuantization(mode=mode, gradient_mode=config.jax_mx_gradient_mode or None)
    elif quant_cfg == "fp8":
      return Fp8Quantization()
    elif quant_cfg == "nanoo_fp8":
      return NANOOFp8Quantization()
    elif isinstance(quant_cfg, str) and quant_cfg.startswith("te_"):
      return TransformerEngineQuantization(config)
    quant_mode = get_quant_mode(quant_mode_str)
    replicate_scale = config.replicate_quant_scale if config.replicate_quant_scale else False
    return AqtQuantization(quant_dg=quant_cfg, quant_mode=quant_mode, replicate_scale=replicate_scale)
  return None


def match_aqt_and_unquantized_param(aqt_params, params):
  """match aqt and unquantized params"""
  aqt_param_flat, aqt_tree_def = jax.tree_util.tree_flatten_with_path(
      aqt_params, is_leaf=lambda x: isinstance(x, aqt_tensor.QTensor)
  )
  param_tree_flat, _ = jax.tree_util.tree_flatten_with_path(params)
  aqt_paths = []
  # Original path of quantized AQT param path.
  param_paths = []

  for aqt_k, _ in aqt_param_flat:
    index = None
    for index, (k, _) in enumerate(param_tree_flat):
      path_depth = len(k)
      # every quantized parameter has AQT.. as the leaf node
      # AqtDotGeneral and AqtEinsum replace leaf node.
      # Therefore, leaf node should be ignored for path matching
      # Note: Aqt only operates on kernels so don't pop bias parameters.
      # Ref: https://github.com/AI-Hypercomputer/maxtext/compare/main...quantize_r1
      if k[: path_depth - 1] == aqt_k[: path_depth - 1] and k[-1].key != "bias":
        aqt_paths.append(aqt_k)
        param_paths.append(k)
        break
    assert index is not None
    # since the parameter is already added, we can delete it.
    param_tree_flat.pop(index)
  return jax.tree_util.tree_unflatten(aqt_tree_def, param_paths)


def _get_aqt_key_paths(aqt_vars, params):
  """Generate a list of paths which have aqt state"""
  aqt_to_unquantized_key_path = match_aqt_and_unquantized_param(aqt_vars, params)
  aqt_key_paths, _ = jax.tree_util.tree_flatten(aqt_to_unquantized_key_path, is_leaf=lambda x: isinstance(x, tuple))
  return list(aqt_key_paths)


def remove_quantized_params(params, aqt_vars):
  """Remove param values with aqt tensors to Null to optimize memory."""
  quantized_param_paths = _get_aqt_key_paths(aqt_vars, params)
  tree_flat, tree_struct = tree_flatten_with_path(params)
  for i, (k, v) in enumerate(tree_flat):
    if k in quantized_param_paths:
      v = {}
    tree_flat[i] = v
  return tree_unflatten(tree_struct, tree_flat)


def configure_kv_quant(config):
  return None if not config.quantize_kvcache else KVQuant(config)


def _apply_fp8_op_in_nnx(op_cls, op_id, *args, **kwargs):
  """Applies an fp8 op for a Qwix provider, keeping its state on the NNX module Qwix intercepts."""
  try:
    parent = flax_util.get_current_module()
  except ValueError:
    parent = None
  if not isinstance(parent, nnx.Module):
    raise ValueError(f"The fp8 op {op_id} needs an NNX module to hold its scales; got {type(parent).__name__}.")
  attr_name = f"_qwix_fp8_gpu_{op_id}"
  if not hasattr(parent, attr_name):
    # Fork the parent's rngs as the bridge did, so its later draws (e.g. dropout) stay the same.
    rngs = getattr(parent, "qwix_rngs", None)
    if rngs is None:
      rngs = getattr(parent, "rngs", None)
    if hasattr(rngs, "fork"):
      rngs.fork()
    setattr(parent, attr_name, op_cls())
  return getattr(parent, attr_name)(*args, **kwargs)


def create_fp8_einsum(quant: Quantization, dtype: DType, rngs: nnx.Rngs) -> nnx.Module:
  """Creates the fp8 einsum an MoE layer registers in `quant_einsums`.

  Its scales and amax histories live in the einsum, so it is built with the layer rather than
  on the first call, which would grow the module graph inside the scanned layer loop.

  Args:
    quant: The fp8 quantization providing the einsum.
    dtype: The computation dtype of the einsum.
    rngs: The `nnx.Rngs` of the parent module, forked as in `make_dot_general`.
  """
  rngs.fork()
  return quant.einsum(dtype=dtype)  # pytype: disable=attribute-error


def make_dot_general(quant, kernel_axes: Tuple[str, ...], rngs: nnx.Rngs) -> tuple[str, nnx.Module]:
  """Builds the quantized dot_general of an NNX layer and the attribute name the layer stores it under.

  The name follows the quantizer's class, e.g. "Fp8DirectDotGeneralOp_0", and checkpoints use it.
  Linen quantizers (AQT, Transformer Engine) are bridged into NNX and create their state on the
  first call; the others are NNX modules and are used as they are.
  """
  dot_general = quant.dot_general_cls(mesh_axes=kernel_axes)()
  name = f"{type(dot_general).__name__}_0"
  if isinstance(dot_general, nn.Module):
    dot_general = nnx_wrappers.ToNNX(dot_general, rngs=rngs)
  else:
    # The bridge forks rngs; do the same so the weights created after this one draw the same values.
    rngs.fork()
  return name, dot_general


def init_einsum_in_nnx(parent: nnx.Module, op_id: str, einsum, *args, quant: Any = None) -> None:
  """Pre-initializes a bridged Linen einsum on `parent` without running apply.

  Mirrors `DenseGeneral.__init__` and `create_fp8_einsum`: registering
  `quant_einsum_<op_id>` during module construction keeps the `GraphDef` fixed
  before scanned/remat decoder loops (`nnx.update`) and provisions the
  `qrhs.frozen` variable shape needed by `from_pretrained(quant_mode_str="serve")`.
  """
  linen_einsum = einsum.func if isinstance(einsum, functools.partial) else einsum
  if not isinstance(linen_einsum, nn.Module):
    return

  # The name must not start with an underscore: NNX treats such attributes as static,
  # which cannot hold the bridged module's variables.
  attr_name = f"quant_einsum_{op_id}"
  if getattr(parent, attr_name, None) is None:
    wrapper = nnx_wrappers.ToNNX(linen_einsum, rngs=parent.rngs)
    wrapper.lazy_init(*args)
    resolved_quant = quant if quant is not None else getattr(parent, "quant", None)
    if not getattr(resolved_quant, "needs_apply_rngs", True):
      wrapper.release_rngs()
    setattr(parent, attr_name, wrapper)


def apply_einsum_in_nnx(parent: nnx.Module, op_id: str, einsum, mutable: Sequence[str], *args, quant: Any = None):
  """Applies a quantized Linen einsum from within an NNX parent module.

  A Linen module cannot be called unbound, which is all an `nnx.Module` can offer it, so the
  einsum is bridged into NNX on first use and the bridged instance is reused afterwards.
  `op_id` must be unique per call site: two call sites sharing an id would also share
  quantization state. Bridging here rather than while building the parent needs the operands,
  so it only suits einsums whose state is shaped after them, such as AQT.

  Args:
    parent: The NNX module hosting the einsum; it must carry an `rngs` attribute.
    op_id: Stable identifier for the call site.
    einsum: The einsum returned by a `Quantization`, either a Linen module or a callable.
    mutable: Variable collections the einsum writes to.
    *args: Arguments forwarded to the einsum.
    quant: Optional quantization config providing `needs_apply_rngs`.
  """
  linen_einsum = einsum.func if isinstance(einsum, functools.partial) else einsum
  if not isinstance(linen_einsum, nn.Module):
    return einsum(*args)

  attr_name = f"quant_einsum_{op_id}"
  if getattr(parent, attr_name, None) is None:
    init_einsum_in_nnx(parent, op_id, einsum, *args, quant=quant)
  return getattr(parent, attr_name)(*args, mutable=list(mutable))


class NvidaFp8Provider(qwix.QtProvider):
  """Runs the fp8 ops of NVIDIA GPUs through Qwix's provider interface."""

  def dot_general(self, *args, **kwargs):
    # Here we only check if the rule is None or not.
    rule, op_id = self._get_current_rule_and_op_id("dot_general")
    if rule is None:
      return jax.lax.dot_general(*args, **kwargs)
    return _apply_fp8_op_in_nnx(Fp8DirectDotGeneralOp, op_id, *args, **kwargs)

  def einsum(self, *args, **kwargs):
    rule, op_id = self._get_current_rule_and_op_id("einsum")
    if rule is None:
      return jnp.einsum(*args, **kwargs)
    return _apply_fp8_op_in_nnx(Fp8DirectEinsum, op_id, *args, **kwargs)


class NANOOFp8Provider(qwix.QtProvider):

  def dot_general(self, *args, **kwargs):
    # Here we only check if the rule is None or not.
    rule, op_id = self._get_current_rule_and_op_id("dot_general")
    if rule is None:
      return jax.lax.dot_general(*args, **kwargs)
    return _apply_fp8_op_in_nnx(NANOOFp8DotGeneralOp, op_id, *args, **kwargs)


_QWIX_MULTIPASS_MODE_KEYS = ("multipass_mode", "dlhs_multipass_mode", "drhs_multipass_mode")


class MultipassQtProvider(qwix.QtProvider):
  """`qwix.QtProvider` for `quantization=multipass`.

  A multi-pass rule sets no `weight_qtype`: the mode in `additional_qt_config`
  picks the pass dtypes and consumes unquantized operands. Upstream `QtProvider`
  skips such rules, so `dot_general` also dispatches on the multi-pass modes
  here, and `einsum` only quantizes weight contractions (see its docstring).

  TODO(b/582860484): Remove the `dot_general` override once the Qwix releases
  MaxText supports run multi-pass rules themselves.
  """

  @staticmethod
  def _has_multipass_mode(rule: qwix.QtRule) -> bool:
    modes = rule.additional_qt_config or {}
    return any(modes.get(k) for k in _QWIX_MULTIPASS_MODE_KEYS)

  def _is_passthrough(self, rule: qwix.QtRule | None) -> bool:
    return rule is None or (rule.weight_qtype is None and not self._has_multipass_mode(rule))

  def dot_general(
      self,
      lhs: jax.Array,
      rhs: jax.Array,
      dimension_numbers: jax.lax.DotDimensionNumbers,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      *,
      out_sharding=None,
      **kwargs,
  ) -> jax.Array:
    """Routes weight-contraction multi-pass rules to `dot_general_qt`; else matches `QtProvider`.

    Extra keyword arguments from newer JAX versions (e.g. `reduction_order`) are
    forwarded on the unquantized path.
    """
    rule, op_id = self._get_current_rule_and_op_id("dot_general")
    (lhs_contracting, _), _ = dimension_numbers
    # Some blocks (e.g. linear attention) call `dot_general` on activation-only
    # states inside a matched module; only multi-pass weight contractions.
    if (
        self._is_passthrough(rule)
        or not lhs_contracting
        or (flax_util.find_param(lhs) is not None) == (flax_util.find_param(rhs) is not None)
    ):
      return jax.lax.dot_general(
          lhs,
          rhs,
          dimension_numbers,
          precision=precision,
          preferred_element_type=preferred_element_type,
          out_sharding=out_sharding,
          **kwargs,
      )
    config = self._create_dot_general_qt_config(rule, op_id, lhs, rhs)
    return dot_general_qt.dot_general_qt(lhs, rhs, dimension_numbers, config)

  def einsum(
      self,
      einsum_str: str,
      *operands: jax.Array,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      _dot_general: Callable[..., jax.Array] = jax.lax.dot_general,  # pylint: disable=invalid-name
      out_sharding=None,
  ) -> jax.Array:
    """Multi-passes an einsum only when contracting a parameter and activation.

    MaxText also writes activation-only products (attention scores, MoE
    dispatch/combine, routing-weight sums) and the contraction-free RMSNorm
    scaling as `jnp.einsum`. A module-path rule cannot tell them from the expert
    weight einsums of the dense MoE path, and `QtProvider.einsum` would quantize
    them all.
    """
    rule, op_id = self._get_current_rule_and_op_id("einsum")
    if self._is_passthrough(rule) or len(operands) != 2:
      return jnp.einsum(
          einsum_str,
          *operands,
          precision=precision,
          preferred_element_type=preferred_element_type,
          _dot_general=_dot_general,
          out_sharding=out_sharding,
      )

    def custom_dot_general(lhs, rhs, dimension_numbers, precision, preferred_element_type, **kwargs):
      (lhs_contracting, _), _ = dimension_numbers
      # einsum may swap lhs and rhs, so look the parameter up here.
      operands_are_params = (flax_util.find_param(lhs) is not None, flax_util.find_param(rhs) is not None)
      if not lhs_contracting or operands_are_params.count(True) != 1:
        return jax.lax.dot_general(
            lhs, rhs, dimension_numbers, precision=precision, preferred_element_type=preferred_element_type, **kwargs
        )
      # Same as QtProvider.einsum: dot_general_qt takes neither precision nor
      # preferred_element_type.
      config = self._create_dot_general_qt_config(rule, op_id, lhs, rhs)
      return dot_general_qt.dot_general_qt(lhs, rhs, dimension_numbers, config)

    with jax.disable_jit():
      return jnp.einsum(
          einsum_str,
          *operands,
          precision=precision,
          preferred_element_type=preferred_element_type,
          _dot_general=custom_dot_general,
          out_sharding=out_sharding,
      )


# Matches decoder layer stacks: legacy (`decoder/.*layers.*`), m3 unscanned
# (`decoder/layers_<i>/...` or `decoder/layers/<i>/...`), and m3 cycle-stacked decoders
# (`decoder/first_cycle/.*` and `decoder/cycles/.*`). `MultipassQtProvider` skips
# activation-only `dot_general` calls inside matched modules. `model.mtp` is not matched.
_DECODER_LAYER_MODULE_PATH = r"decoder/(.*layers.*|first_cycle/.*|cycles/.*)"
# Canonical regex for MoE routers and shared-expert gate projections kept unquantized/dense.
_ROUTER_PROJ_MODULE_PATH = r".*/(gate(/linear)?|shared_expert_gate|router)$"


FP8_QAT_ROUNDING_MODES = ("emulated", "barrier", "convert")


def round_to_e4m3fn(y: Array) -> Array:
  """Rounds float32 `y` (already clipped to [-448, 448]) to the nearest float8_e4m3fn value, in float32.

  Bit-exact emulation of `y.astype(float8_e4m3fn).astype(float32)` built from ops XLA neither folds
  nor refuses to fuse: normal values (|y| >= 2**-6) keep 3 mantissa bits with round-to-nearest-even
  (`reduce_precision` with a 5-bit exponent, wide enough for the e4m3fn normal range), and subnormal
  values snap to the 2**-9 grid with round-half-to-even.
  """
  normal = jax.lax.reduce_precision(y, exponent_bits=5, mantissa_bits=3)
  subnormal = jnp.round(y * 512.0) / 512.0
  return jnp.where(jnp.abs(y) < 2.0**-6, subnormal, normal)


def fp8_e4m3_ste(x: Array, reduce_axes: Sequence[int], round_scale_bf16: bool, rounding: str = "emulated") -> Array:
  """Fake-quantizes `x` to float8_e4m3fn with absmax scales and a straight-through gradient.

  Matches FP8_DYNAMIC (compressed-tensors W8A8) inference: one scale per slice reduced over
  `reduce_axes` (the contracting axes, i.e. per output channel for weights and per token for
  activations), `scale = max(amax / 448, 1e-12)`, `q = clip(x / scale, -448, 448)` cast to FP8.
  With `round_scale_bf16=True` (weights) the scale is rounded to bf16 and the division runs in
  bf16, as in llm-compressor / vLLM weight PTQ; otherwise (dynamic activations) in float32.

  Args:
    x: The array to fake-quantize.
    reduce_axes: Axes reduced into one scale. An empty sequence returns `x` unchanged.
    round_scale_bf16: Whether to round the scale to bf16 and divide in bf16.
    rounding: How the FP8 rounding is implemented:
      "emulated" (default for this helper) rounds with `round_to_e4m3fn`, which XLA can fuse and
      never folds; "barrier" casts to float8_e4m3fn behind an `optimization_barrier`; "convert"
      casts to float8_e4m3fn and back with no barrier (the `weight_sparsity_fp8_qat_rounding`
      config default). Under jit on TPU XLA may fold the "convert" pair (dropping part of the
      rounding), and "emulated" and "barrier" are not guaranteed to be numerically identical
      either, so keep one mode fixed per training run.

  Returns:
    The dequantized array in `x.dtype`; gradients pass through to `x` unchanged.
  """
  if rounding not in FP8_QAT_ROUNDING_MODES:
    raise ValueError(f"Unknown FP8 QAT rounding {rounding!r}; expected one of {FP8_QAT_ROUNDING_MODES}.")
  reduce_axes = tuple(int(a) % x.ndim for a in reduce_axes)
  if not reduce_axes:
    return x
  x_bf16 = x.astype(jnp.bfloat16)
  amax = jnp.max(jnp.abs(x_bf16.astype(jnp.float32)), axis=reduce_axes, keepdims=True)
  scale = jnp.maximum(amax / 448.0, 1e-12)
  scale = scale.astype(jnp.bfloat16) if round_scale_bf16 else scale.astype(jnp.float32)
  y = jnp.clip(x_bf16.astype(scale.dtype) / scale, -448.0, 448.0)
  if rounding == "emulated":
    q32 = round_to_e4m3fn(y.astype(jnp.float32))
  else:
    q = y.astype(jnp.float8_e4m3fn)
    if rounding == "barrier":
      # Under jit, XLA may fold the -> fp8 -> f32 convert pair into a no-op, dropping the rounding.
      q = jax.lax.optimization_barrier(q)
    q32 = q.astype(jnp.float32)
  dq = jax.lax.stop_gradient((q32 * scale.astype(jnp.float32)).astype(x.dtype))
  # x - stop_gradient(x) is exactly zero, so the forward value is exactly dq.
  return dq + (x - jax.lax.stop_gradient(x))


def _fp8_qat_operands(
    lhs: Array,
    rhs: Array,
    dimension_numbers: jax.lax.DotDimensionNumbers,
    sparsity_rule: sparsity_utils.NMSparsityRule | None,
    rounding: str = "emulated",
) -> tuple[Array, Array]:
  """Applies static N:M sparsity (weights only) and then W8A8 FP8 fake quantization to a dot_general.

  The weight operand is the one `flax_util.find_param` resolves to an nnx.Param; it must be checked
  on the raw operands before any jnp op. The weight is masked first and then quantized per output
  channel (bf16 scale), mirroring PTQ of the pruned checkpoint; the activation is quantized per
  token (float32 scale). Dots without exactly one weight operand are returned unchanged.
  """
  lhs_is_w = flax_util.find_param(lhs) is not None
  rhs_is_w = flax_util.find_param(rhs) is not None
  if lhs_is_w == rhs_is_w:
    return lhs, rhs
  (lhs_ca, rhs_ca), (lhs_ba, rhs_ba) = dimension_numbers
  # Batch-only products with a parameter (e.g. per-expert scales) and 1-D params (e.g. RMSNorm scales) are not
  # linear layers: leave them as is (never masked or quantized).
  w = rhs if rhs_is_w else lhs
  if (rhs_is_w and not rhs_ca) or (not rhs_is_w and not lhs_ca) or w.ndim < 2:
    return lhs, rhs
  if rhs_is_w:
    if sparsity_rule is not None:
      rhs = sparsity_utils.sparsify(rhs, sparsity_rule, dimension_numbers)
    return (
        fp8_e4m3_ste(lhs, lhs_ca, round_scale_bf16=False, rounding=rounding),
        fp8_e4m3_ste(rhs, rhs_ca, round_scale_bf16=True, rounding=rounding),
    )
  if sparsity_rule is not None:
    lhs = sparsity_utils.sparsify(lhs, sparsity_rule, ((rhs_ca, lhs_ca), (rhs_ba, lhs_ba)))
  return (
      fp8_e4m3_ste(lhs, lhs_ca, round_scale_bf16=True, rounding=rounding),
      fp8_e4m3_ste(rhs, rhs_ca, round_scale_bf16=False, rounding=rounding),
  )


@dataclass(frozen=True, kw_only=True)
class WeightSparsityRule(qwix.QtRule):
  """Qwix rule carrying an N:M weight sparsity rule for `WeightSparsityProvider`.

  With `fp8_qat=True`, matched dot_general/einsum (and, in `moe.py`, gmm) weights are masked by
  `rhs_sparsity_rule` (if any) and then fake-quantized to FP8 together with their activations.
  """

  rhs_sparsity_rule: sparsity_utils.NMSparsityRule | None = None
  fp8_qat: bool = False
  fp8_qat_rounding: str = "convert"


def _apply_weight_sparsity_to_dot_operands(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: jax.lax.DotDimensionNumbers,
    sparsity_rule: sparsity_utils.NMSparsityRule,
) -> tuple[jax.Array, jax.Array]:
  """Masks whichever dot operand is a model parameter along its contracting axis."""
  (lhs_contracting, _), _ = dimension_numbers
  lhs_is_param = flax_util.find_param(lhs) is not None
  rhs_is_param = flax_util.find_param(rhs) is not None
  if rhs_is_param and not lhs_is_param:
    rhs = sparsity_utils.sparsify(rhs, sparsity_rule, dimension_numbers)
  elif lhs_is_param and not rhs_is_param and lhs_contracting:
    lhs_axis = max(dim % lhs.ndim for dim in lhs_contracting)
    lhs = sparsity_utils.sparsify(lhs, sparsity_rule, axis=lhs_axis)
  return lhs, rhs


class WeightSparsityProvider(qwix.QtProvider):
  """Qwix provider that masks weights with N:M sparsity along their contracting axis."""

  def _init_rule(self, rule: qwix.QuantizationRule) -> WeightSparsityRule:
    rule = super()._init_rule(rule)
    if not isinstance(rule, WeightSparsityRule):
      rule = WeightSparsityRule(**dataclasses.asdict(rule))
    return rule

  def dot_general(
      self,
      lhs: jax.Array,
      rhs: jax.Array,
      dimension_numbers: jax.lax.DotDimensionNumbers,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      *,
      out_sharding=None,
      **kwargs: Any,
  ) -> jax.Array:
    """Applies N:M sparsity to the weight operand before delegating to `jax.lax.dot_general`."""
    rule, _ = self._get_current_rule_and_op_id("dot_general")
    sparsity_rule = getattr(rule, "rhs_sparsity_rule", None)
    if getattr(rule, "fp8_qat", False):
      lhs, rhs = _fp8_qat_operands(
          lhs, rhs, dimension_numbers, sparsity_rule, getattr(rule, "fp8_qat_rounding", "convert")
      )
    elif sparsity_rule is not None:
      lhs, rhs = _apply_weight_sparsity_to_dot_operands(lhs, rhs, dimension_numbers, sparsity_rule)
    return jax.lax.dot_general(
        lhs,
        rhs,
        dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        out_sharding=out_sharding,
        **kwargs,
    )

  def einsum(
      self,
      einsum_str: str,
      *operands: jax.Array,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      _dot_general: Callable[..., jax.Array] = jax.lax.dot_general,  # pylint: disable=invalid-name
      out_sharding=None,
      **kwargs: Any,
  ) -> jax.Array:
    """Applies N:M sparsity to the weight operand of a two-operand `jnp.einsum`.

    Overrides `qwix.QtProvider.einsum` so rules opting into `op_names=("einsum",)`
    mask model-parameter operands without invoking quantized dot-general kernels.
    """
    rule, _ = self._get_current_rule_and_op_id("einsum")
    sparsity_rule = getattr(rule, "rhs_sparsity_rule", None)
    fp8_qat = bool(getattr(rule, "fp8_qat", False))
    if sparsity_rule is None and not fp8_qat:
      return jnp.einsum(
          einsum_str,
          *operands,
          precision=precision,
          preferred_element_type=preferred_element_type,
          _dot_general=_dot_general,
          out_sharding=out_sharding,
          **kwargs,
      )
    if len(operands) != 2:
      raise ValueError(f"Unsupported einsum format: {einsum_str=} {operands=}")

    def custom_dot_general(
        lhs,
        rhs,
        dimension_numbers,
        precision=None,
        preferred_element_type=None,
        **dot_kwargs,
    ):
      """Applies FP8 QAT and/or masks whichever operand is a model parameter along its contracting axis."""
      if fp8_qat:
        lhs, rhs = _fp8_qat_operands(
            lhs, rhs, dimension_numbers, sparsity_rule, getattr(rule, "fp8_qat_rounding", "convert")
        )
      elif sparsity_rule is not None:
        lhs, rhs = _apply_weight_sparsity_to_dot_operands(lhs, rhs, dimension_numbers, sparsity_rule)
      return _dot_general(
          lhs,
          rhs,
          dimension_numbers,
          precision=precision,
          preferred_element_type=preferred_element_type,
          **dot_kwargs,
      )

    with jax.disable_jit():
      return jnp.einsum(
          einsum_str,
          *operands,
          precision=precision,
          preferred_element_type=preferred_element_type,
          _dot_general=custom_dot_general,
          out_sharding=out_sharding,
          **kwargs,
      )


def _get_router_proj_unquantized_rule() -> qwix.QtRule:
  """Returns a Qwix rule that keeps MoE router and shared-expert gate projections unquantized.

  Setting all qtypes to None bypasses quantization, falling back to standard
  unquantized jax.lax.dot_general for both forward and backward passes. Covers
  legacy `.../gate`, wrapped m3 routers (`.../gate/linear`), `.../router`, and
  `.../shared_expert_gate`.

  Note: Because Qwix rules are evaluated in a first-match way, this rule must be
  placed before broader layer catch-all rules (e.g., `_DECODER_LAYER_MODULE_PATH`).
  """
  return qwix.QtRule(
      module_path=_ROUTER_PROJ_MODULE_PATH,
      weight_qtype=None,
      act_qtype=None,
      bwd_qtype=None,
      op_names=("dot_general",),
  )


def _get_model_skip_submodules_rule(model: Any) -> qwix.QtRule | None:
  """Builds an unquantized Qwix rule for model-declared `_m3_quantization_skip_submodules`."""
  skip = tuple(sorted(getattr(model, "_m3_quantization_skip_submodules", ()))) if model is not None else ()
  if not skip:
    return None
  joined = "|".join(re.escape(name) for name in skip)
  return qwix.QtRule(
      module_path=rf".*/({joined})(/.*)?$",
      weight_qtype=None,
      act_qtype=None,
      bwd_qtype=None,
      op_names=("dot_general", "einsum", "gmm", "ragged_dot"),
  )


def _drhs_grad_calibration_override(config: Config) -> dict:
  """Qwix DotGeneralQtConfig override for the weight-gradient arm's cotangent calibration (see types.py)."""
  m = getattr(config, "drhs_grad_quantization_calibration_method", None)
  return {"drhs_grad_calibration_method": m} if m else {}


_MLP_SUBMODULE_NAMES = (
    "mlp",
    "mlp_local",
    "mlp_global",
    "moe_block",
    "MoeBlock_0",
    "DeepSeekMoeBlock_0",
    "Llama4MoEBlock_0",
    "GptOssMlp",
)
_ATTN_SUBMODULE_NAMES = (
    "self_attention",
    "self_attention_local",
    "self_attention_global",
    "attention",
    "GptOssAttention",
    "kda",
    "self_attn",
    "linear_attn",
)
_MLP_SUBMODULE_SET = frozenset(_MLP_SUBMODULE_NAMES)
_ATTN_SUBMODULE_SET = frozenset(_ATTN_SUBMODULE_NAMES)


def _matches_submodule_selection(
    sub_parts: set[str],
    layer_idx: int,
    mlp_set: set[int] | None,
    attn_set: set[int] | None,
) -> bool:
  """Returns whether a decoder-layer subpath is selected by hybrid MLP/attention layer sets."""
  if sub_parts & _MLP_SUBMODULE_SET:
    return mlp_set is not None and layer_idx in mlp_set
  if sub_parts & _ATTN_SUBMODULE_SET:
    return attn_set is not None and layer_idx in attn_set
  return False


_SPLIT_DENSE_MOE_DECODER_BLOCKS = (DecoderBlockType.DEEPSEEK, DecoderBlockType.GLM5)


def _uses_split_dense_moe_layers(config: Config) -> bool:
  """Returns whether unscanned decoder layers are split across `dense_layers_<i>` and `moe_layers_<j>`."""
  return (
      not bool(getattr(config, "use_m3_model", False))
      and getattr(config, "decoder_block", None) in _SPLIT_DENSE_MOE_DECODER_BLOCKS
  )


def _decoder_layer_indices_module_path(
    config: Config,
    layer_indices: Sequence[int],
    suffix: str = "/.*",
) -> str:
  """Returns the Qwix module path regex matching the given global decoder layer indices.

  Maps global indices onto `dense_layers_{i}` and
  `moe_layers_{i - first_num_dense_layers}` for unscanned legacy DeepSeek/GLM-5
  decoders, and onto `layers_{i}`, `layers/{i}`, or `layers/layers/{i}` (used by
  `m3` `nnx.Sequential` stacks) for all other decoder blocks.
  """
  if _uses_split_dense_moe_layers(config):
    first_dense = int(getattr(config, "first_num_dense_layers", 0))
    dense_indices = [i for i in layer_indices if i < first_dense]
    moe_indices = [i - first_dense for i in layer_indices if i >= first_dense]
    branches = []
    if dense_indices:
      branches.append(f"dense_layers_({'|'.join(str(i) for i in dense_indices)})")
    if moe_indices:
      branches.append(f"moe_layers_({'|'.join(str(i) for i in moe_indices)})")
    layer_pattern = branches[0] if len(branches) == 1 else f"({'|'.join(branches)})"
    return f"decoder/{layer_pattern}{suffix}"
  return f"decoder/layers(?:_|/(?:layers/)?)({'|'.join(str(i) for i in layer_indices)}){suffix}"


def _extract_decoder_layer_index(module_path: str, config: Config) -> tuple[int, int] | None:
  """Returns `(global_layer_idx, subpath_start)` for a decoder layer module path, or None."""
  if _uses_split_dense_moe_layers(config):
    match = re.search(r"(^|/)decoder/(dense_layers|moe_layers)_(\d+)(/|$)", module_path)
    if match is None:
      return None
    offset = 0 if match.group(2) == "dense_layers" else int(getattr(config, "first_num_dense_layers", 0))
    return offset + int(match.group(3)), match.end()
  match = re.search(r"(^|/)decoder/layers(?:_|/(?:layers/)?)(\d+)(/|$)", module_path)
  if match is None:
    return None
  return int(match.group(2)), match.end()


def _decoder_layers_module_path(config: Config) -> str:
  """Returns the Qwix module path regex for the decoder layers selected by `weight_sparsity_layers`.

  Covers legacy unscanned layers (`decoder/layers_<i>/...`), m3 unscanned
  layers (`decoder/layers/<i>/...` and `nnx.Sequential`
  `decoder/layers/layers/<i>/...`), and unscanned legacy DeepSeek/GLM-5 layers
  (`decoder/dense_layers_<i>/...` and `decoder/moe_layers_<j>/...`). When
  `weight_sparsity_layers` is empty, matches decoder layer stacks while
  excluding top-level `decoder/ple/...`.
  """
  sparse_indices = sparsity_utils.get_sparse_layer_indices(config)
  if sparse_indices is None:
    return "decoder/.*layers.*"
  return _decoder_layer_indices_module_path(config, sparse_indices)


def _get_weight_only_sparsity_rules(config: Config) -> list[WeightSparsityRule]:
  """Returns Qwix rules for weight-only N:M sparsity without quantization.

  Weights of the selected decoder layers are masked along their contracting
  axis on every forward pass (see `WeightSparsityRule.rhs_sparsity_rule`); the
  step schedule fields (`weight_sparsity_start_step` and
  `weight_sparsity_update_step`) only apply to the fp8_full SparsityModule path.
  MoE expert kernels ("gmm") are masked in `moe.py`. The router and Per-Layer
  Embedding (PLE) projections are never sparsified.

  With `weight_sparsity_fp8_qat`, every decoder-layer `mlp`/`self_attention`
  matmul (sparse layers after masking, other layers dense) is additionally
  fake-quantized to W8A8 FP8 (see `fp8_e4m3_ste`), so training sees the
  FP8_DYNAMIC numerics used at inference. The router and PLE projections stay
  unquantized, like in FP8_DYNAMIC checkpoints.
  """
  sparsity_rule = sparsity_utils.NMSparsityRule(
      n=config.weight_sparsity_n,
      m=config.weight_sparsity_m,
  )
  fp8_qat = config.weight_sparsity_fp8_qat
  fp8_qat_rounding = config.weight_sparsity_fp8_qat_rounding
  # DenseGeneral uses `dot_general` and MoE experts are masked via the `gmm` rule in
  # `moe.py`; without FP8 QAT, `einsum` is omitted so activation-only einsums in
  # attention/MoE are not intercepted under `jax.disable_jit()`.
  if config.weight_sparsity_experts_only:
    op_names = ("gmm",)
  elif fp8_qat:
    op_names = ("dot_general", "einsum", "gmm")
  else:
    op_names = ("dot_general", "gmm")
  attn_op_names = ("dot_general", "einsum") if fp8_qat else ("dot_general",)
  router_rule = _get_router_proj_unquantized_rule()
  if fp8_qat:
    router_rule = dataclasses.replace(router_rule, op_names=("dot_general", "einsum"))
  rules = [WeightSparsityRule(**dataclasses.asdict(router_rule))]
  if config.hidden_size_per_layer_input > 0:
    rules.append(
        WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
            module_path=r"decoder/.*per_layer_(input_gate|projection).*",
            weight_qtype=None,
            act_qtype=None,
            bwd_qtype=None,
            rhs_sparsity_rule=None,
        )
    )
  if sparsity_utils.has_submodule_sparse_layers(config):
    mlp_indices, attn_indices = sparsity_utils.get_sparse_submodule_layer_indices(config)
    if mlp_indices:
      mlp_pattern = "|".join(_MLP_SUBMODULE_NAMES)
      rules.append(
          WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
              module_path=_decoder_layer_indices_module_path(config, mlp_indices, suffix=f"/({mlp_pattern})(/.*)?"),
              weight_qtype=None,
              act_qtype=None,
              bwd_qtype=None,
              rhs_sparsity_rule=sparsity_rule,
              fp8_qat=fp8_qat,
              fp8_qat_rounding=fp8_qat_rounding,
              op_names=op_names,
          )
      )
    if attn_indices and not config.weight_sparsity_experts_only:
      attn_pattern = "|".join(_ATTN_SUBMODULE_NAMES)
      rules.append(
          WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
              module_path=_decoder_layer_indices_module_path(config, attn_indices, suffix=f"/({attn_pattern})/.*"),
              weight_qtype=None,
              act_qtype=None,
              bwd_qtype=None,
              rhs_sparsity_rule=sparsity_rule,
              fp8_qat=fp8_qat,
              fp8_qat_rounding=fp8_qat_rounding,
              op_names=attn_op_names,
          )
      )
  elif experts_only_indices := sparsity_utils.get_sparse_experts_only_layer_indices(config):
    whole_indices = sparsity_utils.get_sparse_layer_indices(config) or []
    whole_op_names = ("dot_general", "einsum", "gmm") if fp8_qat else ("dot_general", "gmm")
    if whole_indices:
      rules.append(
          WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
              module_path=_decoder_layer_indices_module_path(config, whole_indices),
              weight_qtype=None,
              act_qtype=None,
              bwd_qtype=None,
              rhs_sparsity_rule=sparsity_rule,
              fp8_qat=fp8_qat,
              fp8_qat_rounding=fp8_qat_rounding,
              op_names=whole_op_names,
          )
      )
    rules.append(
        WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
            module_path=_decoder_layer_indices_module_path(config, experts_only_indices),
            weight_qtype=None,
            act_qtype=None,
            bwd_qtype=None,
            rhs_sparsity_rule=sparsity_rule,
            fp8_qat=fp8_qat,
            fp8_qat_rounding=fp8_qat_rounding,
            op_names=("gmm",),
        )
    )
  else:
    rules.append(
        WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
            module_path=_decoder_layers_module_path(config),
            weight_qtype=None,
            act_qtype=None,
            bwd_qtype=None,
            rhs_sparsity_rule=sparsity_rule,
            fp8_qat=fp8_qat,
            fp8_qat_rounding=fp8_qat_rounding,
            op_names=op_names,
        )
    )
  if fp8_qat:
    # Dense (unpruned) decoder linears are FP8_DYNAMIC-quantized at inference as well.
    submodules = "|".join(_MLP_SUBMODULE_NAMES + _ATTN_SUBMODULE_NAMES)
    rules.append(
        WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
            module_path=rf"decoder/(?:.*layers.*|scanned_blocks(?:/[^/]+)?|cycles(?:/[^/]+)*)/(?:{submodules})(/.*)?",
            weight_qtype=None,
            act_qtype=None,
            bwd_qtype=None,
            rhs_sparsity_rule=None,
            fp8_qat=True,
            fp8_qat_rounding=fp8_qat_rounding,
            op_names=("dot_general", "einsum", "gmm"),
        )
    )
  return rules


@functools.lru_cache(maxsize=64)
def _get_cached_sparsify_jit(
    rule: sparsity_utils.NMSparsityRule,
    axis: int,
    out_sharding: jax.sharding.Sharding | None,
) -> Callable[[jax.Array], jax.Array]:
  """Returns a cached jitted N:M sparsifier keyed by `(rule, axis, out_sharding)`."""
  fn = functools.partial(sparsity_utils.sparsify, how=rule, axis=axis)
  if out_sharding is None:
    return jax.jit(fn)
  return jax.jit(fn, out_shardings=out_sharding)


def apply_initial_weight_sparsity(model: nnx.Module, config: Config) -> int:
  """Zeroes pruned weights of an unscanned model in place with N:M sparsity.

  Applies the same masks as weight-only sparsity training
  (`_get_weight_only_sparsity_rules`): dense kernels of the selected decoder
  layers are masked along their innermost contracting axis, 3D MoE expert
  kernels ([E, in, out]) along axis 1, and routers/shared-expert gates and PLE
  adapters are skipped. For layers in `weight_sparsity_experts_only_layers`,
  only MoE routed expert kernels are masked while `shared_experts` and
  `self_attention` stay dense. Starting from pruned weights keeps the masks
  stable early in training. Only call this for the model being trained (e.g.
  the distillation student), never for a frozen teacher.

  Args:
    model: The model whose weights are sparsified in place.
    config: The model's config.

  Returns:
    The number of sparsified kernels.
  """
  if config.quantization or not (config.weight_sparsity_n and config.weight_sparsity_m):
    return 0
  if config.scan_layers:
    max_logging.log(
        "Skipping initial weight sparsification for scanned layers; weights are still masked in every forward pass."
    )
    return 0
  use_submodule = sparsity_utils.has_submodule_sparse_layers(config)
  if use_submodule:
    mlp_indices, attn_indices = sparsity_utils.get_sparse_submodule_layer_indices(config)
    mlp_set = set(mlp_indices) if mlp_indices is not None else None
    attn_set = set(attn_indices) if attn_indices is not None else None
    sparse_indices = None
  else:
    sparse_indices = sparsity_utils.get_sparse_layer_indices(config)
    mlp_set = attn_set = None
  eo_indices = sparsity_utils.get_sparse_experts_only_layer_indices(config)
  eo_set = set(eo_indices) if eo_indices else set()
  whole_set = set() if sparse_indices is None else set(sparse_indices)
  active_eo_layers = whole_set | eo_set
  rule = sparsity_utils.NMSparsityRule(n=config.weight_sparsity_n, m=config.weight_sparsity_m)
  router_re = re.compile(_ROUTER_PROJ_MODULE_PATH)

  def _sparsify_param(param: nnx.Param, axis: int) -> None:
    value = param.get_value()
    raw_sharding = getattr(value, "sharding", None)
    sharding = raw_sharding if isinstance(raw_sharding, jax.sharding.Sharding) else None
    sparsified = _get_cached_sparsify_jit(rule, axis, sharding)(value)
    param.set_value(sparsified)

  count = 0
  for path, module in nnx.iter_graph(model):
    path_parts = [str(p) for p in path]
    module_path = "/".join(path_parts)
    extracted = _extract_decoder_layer_index(module_path, config)
    if extracted is None:
      continue
    layer_idx, subpath_start = extracted
    if router_re.search(module_path):
      continue
    if "per_layer_input_gate" in path_parts or "per_layer_projection" in path_parts:
      continue
    if use_submodule:
      sub_parts = set(module_path[subpath_start:].split("/"))
      if not _matches_submodule_selection(sub_parts, layer_idx, mlp_set, attn_set):
        continue
    elif eo_set:
      if layer_idx not in active_eo_layers:
        continue
    elif sparse_indices is not None and layer_idx not in sparse_indices:
      continue
    layer_is_eo = config.weight_sparsity_experts_only or (
        layer_idx in eo_set and (sparse_indices is None or layer_idx not in whole_set)
    )
    expert_params = [getattr(module, name, None) for name in ("wi_0", "wi_1", "wo")]
    prefused_expert_params = [getattr(module, name, None) for name in ("wi", "wo")]
    if all(isinstance(p, nnx.Param) for p in expert_params):
      for param in expert_params:
        if param.get_value().ndim != 3:
          raise ValueError(
              f"Expected 3D [E, in, out] expert kernel at {module_path}, got shape {param.get_value().shape}."
          )
        _sparsify_param(param, axis=1)
        count += 1
    elif all(isinstance(p, nnx.Param) for p in prefused_expert_params):
      for param in prefused_expert_params:
        if param.get_value().ndim != 3:
          raise ValueError(
              f"Expected 3D [E, in, out] expert kernel at {module_path}, got shape {param.get_value().shape}."
          )
        _sparsify_param(param, axis=1)
        count += 1
    elif not layer_is_eo and isinstance(getattr(module, "kernel", None), nnx.Param):
      contracting_axes = getattr(module, "axis", None)
      if contracting_axes is None:
        if not isinstance(module, nnx.Linear):
          continue
        axis = 0
      else:
        axis = (len(contracting_axes) if isinstance(contracting_axes, (tuple, list)) else 1) - 1
      _sparsify_param(module.kernel, axis=axis)
      count += 1
  if count == 0:
    warnings.warn(
        f"apply_initial_weight_sparsity matched 0 kernels for "
        f"weight_sparsity_layers={config.weight_sparsity_layers!r}, "
        f"weight_sparsity_experts_only={config.weight_sparsity_experts_only}.",
        stacklevel=2,
    )
  max_logging.log(
      f"Applied initial {config.weight_sparsity_n}:{config.weight_sparsity_m} weight sparsity to {count} kernels."
  )
  return count


def get_fp8_full_qwix_rule_w_sparsity(config: Config, model: Any = None):
  """Returns Qwix quantization rules for fp8_full with optional weight sparsity."""
  sparsity_rule = None
  if config.weight_sparsity_n and config.weight_sparsity_m:
    sparsity_rule = sparsity.SparsityRule(
        weight_sparsity_n=config.weight_sparsity_n,
        weight_sparsity_m=config.weight_sparsity_m,
        weight_sparsity_update_step=config.weight_sparsity_update_step,
        weight_sparsity_start_step=config.weight_sparsity_start_step,
    )

  rules = []
  skip_rule = _get_model_skip_submodules_rule(model)
  if skip_rule is not None:
    rules.append(skip_rule)
  if not config.quantize_router_proj:
    rules.append(_get_router_proj_unquantized_rule())

  if config.quantize_logits_proj:
    logits_calib = config.logits_proj_quant_calibration_method or None
    logits_bwd_calib = config.logits_proj_bwd_quant_calibration_method or None
    # A logits-specific bwd calibration applies to both gradient arms and takes precedence over the
    # global drhs_grad_quantization_calibration_method.
    if logits_bwd_calib:
      logits_drhs_override = {"drhs_grad_calibration_method": logits_bwd_calib}
    else:
      logits_drhs_override = _drhs_grad_calibration_override(config)
    rules.append(
        qwix.QtRule(
            module_path="decoder/logits_dense.*",
            weight_qtype=jnp.float8_e4m3fn,
            act_qtype=jnp.float8_e4m3fn,
            bwd_qtype=jnp.float8_e5m2,
            weight_calibration_method=logits_calib or config.weight_quantization_calibration_method,
            act_calibration_method=logits_calib or config.act_quantization_calibration_method,
            bwd_calibration_method=logits_bwd_calib or config.bwd_quantization_calibration_method,
            additional_qt_config=logits_drhs_override or None,
            op_names=("dot_general",),
        )
    )

  paths = [_DECODER_LAYER_MODULE_PATH]  # Main transformer layers
  if config.quantize_mtp:
    paths.append("mtp_block/.*")  # Multi-token prediction block
  # Disjunct regex paths, e.g. "(path1|path2|...)"
  module_path = f"({'|'.join(paths)})" if len(paths) > 1 else paths[0]

  if config.sa_qproj_bwd_bf16:
    rules.append(
        qwix.QtRule(
            module_path=(rf"{module_path}/(self_)?attention\w*/(query|wq_a|wq_b)"),
            weight_qtype=jnp.float8_e4m3fn,
            act_qtype=jnp.float8_e4m3fn,
            bwd_qtype=None,
            weight_calibration_method=config.weight_quantization_calibration_method,
            act_calibration_method=config.act_quantization_calibration_method,
            bwd_calibration_method=config.bwd_quantization_calibration_method,
            disable_channelwise_axes=False,
            additional_qt_config={"sparsity_rule": sparsity_rule},
            op_names=("dot_general",),
        )
    )

  base_rule_kwargs = {
      "module_path": module_path,
      "weight_qtype": jnp.float8_e4m3fn,
      "act_qtype": jnp.float8_e4m3fn,
      "bwd_qtype": jnp.float8_e5m2,
      "weight_calibration_method": config.weight_quantization_calibration_method,
      "act_calibration_method": config.act_quantization_calibration_method,
      "bwd_calibration_method": config.bwd_quantization_calibration_method,
      "additional_qt_config": {"sparsity_rule": sparsity_rule, **_drhs_grad_calibration_override(config)},
  }
  if bool(getattr(config, "qwix_disable_channelwise_axes", False)):
    rules.append(qwix.QtRule(**base_rule_kwargs, disable_channelwise_axes=False, op_names=("dot_general", "ragged_dot")))
    rules.append(qwix.QtRule(**base_rule_kwargs, disable_channelwise_axes=True, op_names=("gmm",)))
  else:
    rules.append(
        qwix.QtRule(**base_rule_kwargs, disable_channelwise_axes=False, op_names=("dot_general", "gmm", "ragged_dot"))
    )
  return rules


def get_quantization_rule(config: Config, model: Any = None):
  """Returns a list of qwix.QtRule from `dtype`."""

  def make_qt_rule(dtype, tile_size=None, additional_qt_config=None, op_names=("dot_general",)) -> list[qwix.QtRule]:
    rules = []
    skip_rule = _get_model_skip_submodules_rule(model)
    if skip_rule is not None:
      rules.append(skip_rule)
    if not config.quantize_router_proj:
      rules.append(_get_router_proj_unquantized_rule())
    rules.append(
        qwix.QtRule(
            module_path=_DECODER_LAYER_MODULE_PATH,
            weight_qtype=dtype,
            act_qtype=dtype,
            bwd_qtype=dtype,
            tile_size=tile_size,
            bwd_weight_grad_tile_size=(
                1 / config.qwix_bwd_weight_grad_tile_count if config.qwix_bwd_weight_grad_tile_count > 1 else None
            ),
            disable_channelwise_axes=False,
            additional_qt_config=additional_qt_config,
            op_names=op_names,
        )
    )
    return rules

  match config.quantization:
    case "int4":
      return make_qt_rule(jnp.int4)

    case "int8":
      return make_qt_rule(jnp.int8)

    case "fp4" | "fp4_e2m1":
      return make_qt_rule(jnp.float4_e2m1fn)

    case "fp8_e5m2":
      return make_qt_rule(jnp.float8_e5m2)

    case "fp8" | "fp8_e4m3" | "fp8_gpu" | "fp8_nanoo":
      return make_qt_rule(jnp.float8_e4m3fn)

    case "fp8_full":
      return get_fp8_full_qwix_rule_w_sparsity(config, model=model)
    case "fp8_gpu":
      return make_qt_rule(jnp.float8_e4m3fn)

    case "multipass":
      # The mode quantizes inside qwix's multipass_dot, so the rule sets no
      # qtype; an unset mode leaves that matmul in full precision. Covers the
      # decoder-layer dot_general projections and weight einsums (MoE experts on
      # the dense sparse_matmul=False path). Grouped matmuls (gmm/ragged_dot)
      # stay unquantized: qwix has no multi-pass kernel.
      modes = {
          "multipass_mode": config.qwix_multipass_mode,
          "dlhs_multipass_mode": config.qwix_dlhs_multipass_mode,
          "drhs_multipass_mode": config.qwix_drhs_multipass_mode,
      }
      return make_qt_rule(
          None,
          tile_size=config.qwix_multipass_tile_size,
          additional_qt_config={k: v for k, v in modes.items() if v},
          op_names=("dot_general", "einsum"),
      )

    case "":
      if getattr(config, "weight_sparsity_n", None) and getattr(config, "weight_sparsity_m", None):
        return _get_weight_only_sparsity_rules(config)
      return None


def get_qt_provider(config, model: Any = None):
  """Get quantization rules based on the config."""
  match config.quantization:
    case "int4" | "int8" | "fp4" | "fp4_e2m1" | "fp8" | "fp8_e5m2" | "fp8_e4m3" | "fp8_full":
      return qwix.QtProvider(get_quantization_rule(config, model=model))
    case "multipass":
      return MultipassQtProvider(get_quantization_rule(config, model=model))
    case "fp8_gpu":
      return NvidaFp8Provider(get_quantization_rule(config, model=model))
    case "fp8_nanoo":
      return NANOOFp8Provider(get_quantization_rule(config, model=model))
    case "":
      if getattr(config, "weight_sparsity_n", None) and getattr(config, "weight_sparsity_m", None):
        return WeightSparsityProvider(get_quantization_rule(config))
  return None


_STATELESS_QT_RULE_FIELDS = frozenset(
    {
        "module_path",
        "op_names",
        "weight_qtype",
        "act_qtype",
        "tile_size",
        "act_static_scale",
        "weight_calibration_method",
        "act_calibration_method",
        "act_batch_axes",
        "bwd_qtype",
        "bwd_calibration_method",
        "bwd_weight_grad_tile_size",
        "disable_channelwise_axes",
        "bwd_stochastic_rounding",
        "channelwise_noise_axes",
        "additional_qt_config",
    }
)


def _can_skip_nnx_init(quantization_provider: Any) -> bool:
  """Returns whether `quantization_provider` creates no NNX variables during Qwix init.

  Only exact `qwix.QtProvider` instances whose rules are exact `qwix.QtRule`
  objects with dynamic activation scaling, no stochastic rounding, and no
  `additional_qt_config` overrides (such as `fp8_full` or multi-pass modes) can
  safely skip Qwix's eager forward init pass. Stateful subclasses and custom
  providers return False.
  """
  # Exact type check excludes stateful subclasses (fp8_gpu, fp8_nanoo, multipass, sparsity, custom providers).
  if type(quantization_provider) is not qwix.QtProvider:  # pylint: disable=unidiomatic-typecheck
    return False
  rules = getattr(quantization_provider, "_rules", None)
  if not isinstance(rules, Sequence):
    return False
  for rule in rules:
    if type(rule) is not qwix.QtRule:  # pylint: disable=unidiomatic-typecheck
      return False
    if rule.act_static_scale or rule.bwd_stochastic_rounding is not None or rule.additional_qt_config:
      return False
    for field in dataclasses.fields(rule):
      if field.name not in _STATELESS_QT_RULE_FIELDS and getattr(rule, field.name) not in (None, False):
        return False
  return True


def _non_intermediate_variable_paths(model: nnx.Module) -> set[tuple[Any, ...]]:
  """Returns all non-Intermediate NNX variable paths on `model`."""
  return {path for path, var in nnx.to_flat_state(nnx.state(model)) if not isinstance(var, nnx.Intermediate)}


def maybe_quantize_model(model, config):
  """Quantize the model if quantization is enabled."""
  # Batch split is not using Qwix's interception feature but manual plumbing
  has_sparsity = bool(getattr(config, "weight_sparsity_n", None) and getattr(config, "weight_sparsity_m", None))
  if (config.quantization or has_sparsity) and config.use_qwix_quantization and not config.use_batch_split_schedule:
    quantization_provider = get_qt_provider(config, model=model)
    if quantization_provider:
      if isinstance(model, nnx.Module) and _can_skip_nnx_init(quantization_provider):
        before = _non_intermediate_variable_paths(model)
        model = qwix.quantize_model(model, quantization_provider, skip_nnx_init=True)
        after = _non_intermediate_variable_paths(model)
        if before != after:
          diff = sorted(before ^ after, key=lambda p: tuple(map(str, p)))
          raise RuntimeError(f"qwix changed the variable tree under skip_nnx_init=True: {diff[:5]}")
      else:
        input_shape = (config.micro_batch_size_to_train_on, config.max_target_length)
        dummy_tokens = jnp.ones(input_shape, dtype=jnp.int32)
        dummy_positions = jnp.ones(input_shape, dtype=jnp.int32)
        dummy_segment_ids = jnp.ones(input_shape, dtype=jnp.int32)
        # The MTP block reads the decoder targets, so the qwix forward pass needs them.
        # TODO(m3): Remove this CausalLM bridge once use_m3_model=true routes quantization exclusively
        # through `m3/infra/quantization.py` instead of legacy `layers/quantizations.py`.
        if isinstance(model, m3_interfaces.CausalLM):
          extra_kwargs = (
              {"targets": jnp.ones(input_shape, dtype=jnp.int32), "weights": jnp.ones(input_shape, dtype=jnp.float32)}
              if config.mtp_num_layers > 0
              else {}
          )
        else:
          extra_kwargs = {"enable_dropout": False}
          if config.mtp_num_layers > 0:
            extra_kwargs["decoder_target_tokens"] = jnp.ones(input_shape, dtype=jnp.int32)
            extra_kwargs["decoder_target_mask"] = jnp.ones(input_shape, dtype=jnp.int32)
        model = qwix.quantize_model(
            model,
            quantization_provider,
            dummy_tokens,
            dummy_positions,
            dummy_segment_ids,
            **extra_kwargs,
        )
      # Qwix quantization runs a forward pass during tracing when skip_nnx_init=False, which sows transient
      # nnx.Intermediate variables (e.g. max_logits from QK-Clip, MTP losses) into the model. Popping them here
      # prevents structural mismatches between the initial setup GraphDef/state_mesh_shardings and the stripped
      # states during train steps.
      nnx.pop(model, nnx.Intermediate)
      for _, val in nnx.graph.iter_graph(model):
        if hasattr(val, "__dict__") and "qwix_rngs" in val.__dict__:
          del val.qwix_rngs
  return model


# Quantized weight dtypes that tpu-inference's fused MoE kernel (gmm_v2) takes with
# per-block scales and dequantizes in-kernel. Any other qtype keeps the expert weights
# unquantized on the fused path.
FUSED_MOE_KERNEL_WEIGHT_QTYPES = (
    jnp.dtype(jnp.float8_e4m3fn),
    jnp.dtype(jnp.int8),
    jnp.dtype(jnp.float4_e2m1fn),
    jnp.dtype(jnp.int4),
)


def get_fused_moe_rule() -> qwix.QuantizationRule | None:
  """Returns the qwix rule that governs the fused MoE grouped matmul, if any.

  The fused kernel is the same grouped matmul that MaxText's own megablox / ragged_dot
  paths implement, so it takes its rule from the "gmm" op exactly like they do. Rules
  that only list "dot_general" (the plain fp8 / int8 recipes) leave the experts
  unquantized on every MoE path, including this one.
  """
  return qpl.get_current_rule("gmm")


def quantize_weight_for_fused_moe(
    kernel: jax.Array, rule: qwix.QuantizationRule | None
) -> tuple[jax.Array, jax.Array | None]:
  """Quantizes an [E, K, N] expert weight for tpu-inference's fused MoE kernel.

  The kernel contracts over K, dequantizes after the matmul with scales laid out as
  [E, num_blocks, 1, N] (blocks along K), and quantizes the activations itself with a
  32-bit accumulator. Scale granularity follows the qwix rule: channelwise over (E, N),
  plus blockwise along K when the rule sets tile_size.

  Returns the (possibly unchanged) weight and its scale, or None when the rule does not
  ask for a weight dtype the kernel supports.
  """

  weight_qtype = getattr(rule, "weight_qtype", None) if rule is not None else None
  if weight_qtype is None:
    return kernel, None
  qtype = jnp.dtype(weight_qtype)
  if qtype not in FUSED_MOE_KERNEL_WEIGHT_QTYPES:
    max_logging.log(f"fused MoE kernel does not take {qtype} weights; keeping expert weights in {kernel.dtype}.")
    return kernel, None
  if kernel.ndim != 3:
    raise ValueError(f"fused MoE expert weights must be [E, K, N], got {kernel.shape}")

  tile_size = getattr(rule, "tile_size", None)
  tiled_axes = {1: tile_size} if tile_size else {}
  cal_method = getattr(rule, "weight_calibration_method", None)
  quant_kwargs = {"calibration_method": cal_method} if cal_method is not None else {}

  quantized = qpl.quantize(
      kernel,
      qtype,
      channelwise_axes=(0, 2),
      tiled_axes=tiled_axes,
      scale_dtype=jnp.float32,
      **quant_kwargs,
  )
  scale = jnp.expand_dims(quantized.scale, axis=2)
  return quantized.qvalue, scale


def without_qwix_interception(fn: Callable) -> Callable:
  """Returns `fn` wrapped so that qwix's op interception is off while it runs.

  For ops that do their own quantization (tpu-inference's fused MoE), the qwix rule is
  applied once up front to their inputs and the op itself is opaque to qwix: neither
  the routing math around the kernel nor anything traced inside it gets rewritten.
  """
  return qwix_interception.disable_interceptions(fn)


def _cast_reduced_from(arr, reduced_arr):
  """Casts `arr` to be reduced along the same mesh axes as `reduced_arr`.

  Inside shard_map this uses `pcast(..., to="reduced")`; outside it reshards to
  `reduced_arr`'s sharding. Axes `arr` is already reduced along are skipped, as
  `pcast` rejects a reduced -> reduced cast.
  """
  aval = jax.typeof(reduced_arr)
  # In shard map
  if aval.sharding.mesh.axis_types[0] == jax.sharding.AxisType.Manual:
    # With JAX's unreduced (HiJAX) lowering, `jnp.full_like(reduced_arr, ...)`
    # already carries the reduced axes.
    already_reduced = jax.typeof(arr).mat.reduced
    for axis in aval.mat.reduced:
      if axis not in already_reduced:
        arr = jax.lax.pcast(arr, axis, to="reduced")
    return arr
  # Outside shard map
  return jax.reshard(arr, aval.sharding)


def _make_scale_tensor(scale, arr):
  scale_tensor = jnp.full_like(arr, scale, dtype=jnp.bfloat16)
  return _cast_reduced_from(scale_tensor, arr)


def get_static_scale(qtype: jax.typing.DTypeLike, calibration_method: str) -> float:
  """Extracts the static scale.
  Currently, only symmetric fixed range calibration is supported.
  For symmetric calibration, the calibration_method must be in the format 'fixed,-max,max' or 'fixed,max'.

  Args:
    qtype: The dtype to quantize to.
    calibration_method: A string specifying the calibration method.

  Returns:
    The extracted static scale value.
  """
  if calibration_method is None or not calibration_method.lower().startswith("fixed"):
    raise ValueError(f"Only static scale quantization is supported, got {calibration_method}")

  args = [float(a) for a in calibration_method.split(",")[1:]]
  if len(args) == 1:
    args = [-args[0], args[0]]

  if len(args) != 2 or args[0] + args[1] != 0 or args[1] <= 0:
    raise ValueError(f"Expected format: 'fixed,max' or 'fixed,-max,max'. Got: {calibration_method}")

  qmax = numerics.get_symmetric_bound(qtype)
  scale_val = args[1] / qmax

  # Replace zero or subnormal scales with 1.0, like qwix's replace_subnormal_scale.
  if scale_val < float(jnp.finfo(jnp.float32).tiny):
    scale_val = 1.0

  return scale_val


def manual_quantize(tensor: jax.Array, dtype: jax.typing.DTypeLike, calibration_method: str) -> qwix.QArray:
  """Manually quantizes a tensor based on per-tensor scaling with symmetric fixed range calibration.

  Args:
    tensor: The tensor to quantize.
    dtype: The logical type of the quantized value, e.g. jnp.float8_e4m3fn
    calibration_method: A string specifying the calibration method. Currently only support
    symmetric fixed range calibration: Expected format is "fixed,{-max_val},{max_val}".

  Returns:
    A qwix.QArray containing the quantized value and the scale.

  Raises:
    ValueError: If calibration_method is None or has an unexpected format.
  """
  scale = get_static_scale(dtype, calibration_method)
  dtype_max = numerics.get_symmetric_bound(dtype)
  dtype_min = -dtype_max
  # scale must be converted to a tensor because grad has reduced axes.
  scale_tensor = _make_scale_tensor(scale, tensor)
  min_bound = _make_scale_tensor(dtype_min, tensor)
  max_bound = _make_scale_tensor(dtype_max, tensor)
  q_tensor = jnp.clip(tensor / scale_tensor, min_bound, max_bound).astype(dtype)

  # get scale for QArray.
  # per-tensor scaling: same scale for each axis
  scale_shape = [1] * tensor.ndim
  # It must stay fully replicated for the backward pass and Pallas.
  scale_tensor_qpl = jnp.full(scale_shape, scale, dtype=tensor.dtype)
  # wrap in QArray
  return qpl.QArray(qvalue=q_tensor, scale=scale_tensor_qpl)


def is_dynamic_qwag_calibration(calibration_method: str | None) -> bool:
  """Whether `calibration_method` is dynamic (exactly absmax) QWAG weight calibration."""
  return bool(calibration_method) and calibration_method.lower() == "absmax"


def qwag_amax_reduce_axes(granularity: str, ndim: int) -> tuple[int, ...]:
  """Axes of an [E, K, N] (flat: [E * K, N]) weight that the QWAG amax reduces for `granularity`."""
  if granularity == "per_tensor":
    return tuple(range(ndim))
  if granularity == "per_channel":
    return tuple(range(ndim - 1))
  if granularity == "per_expert_channel":
    if ndim != 3:
      raise ValueError(f"per_expert_channel QWAG weight scales need a 3D [E, K, N] weight, got rank {ndim}.")
    return (1,)
  raise ValueError(f"Unknown moe_weight_quantization_granularity: {granularity!r}.")


def qwag_amax_kept_axes(granularity: str, ndim: int) -> tuple[int, ...]:
  """Axes of an [E, K, N] (flat: [E*K, N]) weight that the QWAG amax keeps for `granularity`."""
  reduced = qwag_amax_reduce_axes(granularity, ndim)
  return tuple(a for a in range(ndim) if a not in reduced)


def qwag_weight_amax(
    weights: Sequence[jax.Array],
    dtype: DType,
    granularity: str,
    layer_axis: int | tuple[int, ...] | None = None,
) -> tuple[jax.Array, ...]:
  """Per-`granularity` amax of each weight (keepdims, no grad); `layer_axis` holds kept scan axis/axes.

  Taken before the cast to `dtype`: same result (rounding is monotonic), no cast copy.
  """
  if layer_axis is None:
    raw_layer_axes: tuple[int, ...] = ()
  elif isinstance(layer_axis, int):
    raw_layer_axes = (layer_axis,)
  else:
    raw_layer_axes = tuple(layer_axis)

  amaxes = []
  for w in weights:
    if w.ndim < len(raw_layer_axes):
      raise ValueError(f"Weight rank {w.ndim} is smaller than layer_axis count {len(raw_layer_axes)} ({layer_axis!r}).")
    norm_axes = []
    for axis in raw_layer_axes:
      if not -w.ndim <= axis < w.ndim:
        raise ValueError(f"layer_axis {axis} out of range for weight rank {w.ndim}.")
      norm_axes.append(axis % w.ndim)
    layer_set = set(norm_axes)
    if len(layer_set) != len(norm_axes):
      raise ValueError(f"Duplicate entries in layer_axis={layer_axis!r} for weight rank {w.ndim}.")
    non_layer_axes = tuple(i for i in range(w.ndim) if i not in layer_set)
    base_axes = qwag_amax_reduce_axes(granularity, len(non_layer_axes))
    axes = tuple(non_layer_axes[a] for a in base_axes)
    amax = jnp.max(jnp.abs(w), axis=axes, keepdims=True).astype(dtype)
    amaxes.append(jax.lax.stop_gradient(amax))
  return tuple(amaxes)


def quantize_with_amax(tensor: jax.Array, qtype: jax.typing.DTypeLike, amax: jax.Array) -> qpl.QArray:
  """Symmetric quantization with a given broadcastable amax, matching qwix absmax calibration.

  So quantizing each shard with its slice of the whole-weight amax and gathering equals quantizing after the gather.
  """
  amax = jnp.asarray(amax, tensor.dtype)
  amax = jnp.reshape(amax, (1,) * (tensor.ndim - amax.ndim) + amax.shape)
  # Reuse qwix's scale math and guard so this always matches qpl.quantize for the installed qwix.
  scale, zero_point = qarray.compute_scale_zero_point({"absmax": amax}, qtype)
  return qarray.quantize_with_scale_zero_point(tensor, qtype, scale, zero_point)


class TransformerEngineQuantization(Quantization):
  """Class for TransformerEngine quantization recipes."""

  def __init__(self, config):
    """Initialize TransformerEngine quantization."""

    self.quant_mode = "train"

    if not config.quantization.startswith("te_"):
      raise ValueError(f"Invalid TransformerEngine quantization config: {config.quantization}")

    self._recipe = TransformerEngineQuantization._get_recipe(config.quantization)

    self._te_comm_gemm_overlap_policy = config.te_comm_gemm_overlap
    # Quantize and all-gather each dense kernel once (`te_fp8_dense`), so calls sharing it (batch-split
    # microbatches) also share its FP8 all-gather and weight-gradient reduce-scatter. Auto sharding only.
    self._fp8_prefetch_dense = bool(getattr(config, "te_fp8_prefetch_dense", False)) and (
        getattr(config, "shard_mode", ShardMode.AUTO) == ShardMode.AUTO
    )

  def __hash__(self):
    return hash((self.quant_mode, self._recipe, self._fp8_prefetch_dense))

  def __eq__(self, other):
    if not isinstance(other, TransformerEngineQuantization):
      return False
    return (self.quant_mode, self._recipe, self._fp8_prefetch_dense) == (
        other.quant_mode,
        other._recipe,
        other._fp8_prefetch_dense,
    )

  @staticmethod
  def _get_recipe(recipe_name: str):
    """Get the TransformerEngine recipe based on the name."""
    from transformer_engine.common import recipe  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

    RECIPES = {
        "te_no_quant": lambda: None,
        "te_fp8_delayedscaling": recipe.DelayedScaling,
        "te_fp8_currentscaling": recipe.Float8CurrentScaling,
        "te_mxfp8": recipe.MXFP8BlockScaling,
        "te_nvfp4": recipe.NVFP4BlockScaling,  # pytype: disable=module-attr
        "te_nvfp4_no_rht": functools.partial(recipe.NVFP4BlockScaling, disable_rht=True),  # pytype: disable=module-attr
    }
    if recipe_name not in RECIPES:
      raise ValueError(f"Invalid TransformerEngine recipe: {recipe_name}")
    return RECIPES[recipe_name]()

  @property
  def needs_apply_rngs(self) -> bool:
    """Whether this recipe draws RNGs at apply time.

    Only NVFP4 does, and only while stochastic rounding is on: TE draws ``sr_rng`` for
    the DGRAD quantizer. The other recipes take their scales from the tensors.
    """
    from transformer_engine.common import recipe  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

    if not isinstance(self._recipe, recipe.NVFP4BlockScaling):  # pytype: disable=module-attr
      return False
    return not self._recipe.disable_stochastic_rounding

  def get_block_size(self):
    """Get the block size for quantization for recipes that require blocks.

    If there is no block requirement for the current recipe, returns 1.
    """
    from transformer_engine.common import recipe  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

    if isinstance(self._recipe, recipe.MXFP8BlockScaling):
      return 32
    if isinstance(self._recipe, recipe.NVFP4BlockScaling):  # pytype: disable=module-attr
      return 128  # TODO(set this to 16 when unfused RHT is supported)
    return 1

  def _wrap(self, f, name=None):
    """Wraps the given function `f` to support TransformerEngine quantization.

    This method does a couple things:


    1. Wraps the given function in a context that specifies MaxText's physical mesh axes to
    TransformerEngine. This ensures our collective operations in TransformerEngine are using
    the correct axes.

    2. Wraps the given function in a Flax linen module. This module does not store any Flax
    parameters but can store Flax variables for quantizers if required by the recipe.

    3. When the wrapper is called, it provides two additional arguments to the given function `f`,
    'generate_quantizer_set' as the first argument and 'generate_collective_op_set' as the second argument.
    'generate_quantizer_set' is a function that can be called to generate a TransformerEngine/JAX quantizer
    set object used in TransformerEngine/JAX APIs based on the recipe of this TransformerEngineQuantizer
    object. Similarly, 'generate_collective_op_set' is a function that can be called to generate a
    TransformerEngine/JAX collective operation set object used in TransformerEngine/JAX APIs based
    the kernel's mesh axes.

    Args:
      f: The function to wrap. The first argument must be 'generate_quantizer_set'.
      name: The name of this wrapped operation. If unspecified, will use `f.__name__`.

    Returns:
      A Flax linen module that wraps the given function.
    """

    import transformer_engine.jax  # pylint: disable=import-outside-toplevel # pytype: disable=import-error
    import transformer_engine.jax.cpp_extensions as tex  # pylint: disable=import-outside-toplevel # pytype: disable=import-error
    from transformer_engine.common import recipe  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

    default_recipe = self._recipe
    overlap_policy = self._te_comm_gemm_overlap_policy

    class TEWrapper(transformer_engine.jax.flax.module.TransformerEngineBase):
      """Wrapper module for TransformerEngine quantization."""

      def generate_quantizer_set(
          self,
          postfix: str = "",
          variable_collection: str | None = None,
          quantization_checkpoint_name: str | None = None,
          fp8_recipe: recipe.Recipe | None = default_recipe,
          n_groups: int | None = None,
      ):
        """Route quantizer-set generation through the OVERWRITE_WITH_GRADIENT collection."""
        OVERWRITE_WITH_GRADIENT = "_overwrite_with_gradient"
        return super().generate_quantizer_set(  # pytype: disable=wrong-keyword-args
            postfix=postfix,
            variable_collection=OVERWRITE_WITH_GRADIENT,
            quantization_checkpoint_name="te_quantized_operands",
            fp8_recipe=fp8_recipe,
            n_groups=n_groups,  # pyrefly: ignore[bad-argument-type]
        )

      def generate_collective_op_set(self, mesh_axes: Tuple[str, ...] = ()):
        """Inspect the kernel's mesh axes to determine the type of collective operation to use for collective GEMM."""
        if overlap_policy == TeCommGemmOverlapPolicy.DISABLED:
          return tex.noop_collective_op_set

        if len(mesh_axes) >= 1:
          # CGEMM in MLP layer (up projection, down projection)
          if mesh_axes[0] == "embed" and mesh_axes[-1] == "mlp":
            return tex.CollectiveOpSet.create(tex.CollectiveOp.ALL_GATHER)
          elif mesh_axes[0] == "mlp" and mesh_axes[-1] in ("embed", "embed_attn"):
            # 'embed_attn' covers the flattened attention output projection of Qwen3 hybrid models.
            return tex.CollectiveOpSet.create(tex.CollectiveOp.REDUCE_SCATTER)
          elif overlap_policy == TeCommGemmOverlapPolicy.FULL:
            # CGEMM also in Attention layer (QKV projection, output projection)
            if mesh_axes[0] == "embed_attn" and mesh_axes[-1].startswith("kv"):
              return tex.CollectiveOpSet.create(tex.CollectiveOp.ALL_GATHER)
            elif mesh_axes[0] == "heads" and mesh_axes[-1] == "embed_attn":
              return tex.CollectiveOpSet.create(tex.CollectiveOp.REDUCE_SCATTER)

        return tex.noop_collective_op_set

      @nn.compact
      def __call__(self, *args, **kwargs):
        return f(self.generate_quantizer_set, self.generate_collective_op_set, *args, **kwargs)

    TEWrapper.__name__ = f"TEWrapper_{name if name else f.__name__}"

    return TEWrapper

  def dot_general_cls(self, mesh_axes: Tuple[str, ...] = ()):
    """Placeholder for dot_general implementation in subclasses."""
    import transformer_engine.jax  # pylint: disable=import-outside-toplevel # pytype: disable=import-error
    import transformer_engine.jax.cpp_extensions as tex  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

    def te_dot_general(generate_quantizer_set, generate_collective_op_set, x, kernel, dims, **kwargs):
      contracting_dims, batch_dims = dims
      assert batch_dims == ((), ()), "Batch dimensions must be empty for TransformerEngine dot."

      quantizer_set = generate_quantizer_set()
      # `getattr`: instances built without `__init__` (e.g. via `object.__new__`) keep TE's own dense.
      if getattr(self, "_fp8_prefetch_dense", False) and (
          self._te_comm_gemm_overlap_policy == TeCommGemmOverlapPolicy.DISABLED
      ):
        from maxtext.layers import te_fp8_dense  # pylint: disable=import-outside-toplevel

        out = te_fp8_dense.maybe_te_fp8_prefetched_dense(x, kernel, contracting_dims, mesh_axes, quantizer_set)
        if out is not None:
          return out
      collective_op_set = (
          generate_collective_op_set(mesh_axes)
          if self._te_comm_gemm_overlap_policy != TeCommGemmOverlapPolicy.DISABLED
          else tex.noop_collective_op_set
      )
      dense_kwargs = {}
      if "mesh_resource" in inspect.signature(transformer_engine.jax.dense.dense).parameters:
        from transformer_engine.jax.sharding import global_mesh_resource, is_mesh_available  # pylint: disable=import-outside-toplevel

        if is_mesh_available():
          mesh_resource = global_mesh_resource()
          # Dense weights use expert parallelism as an additional FSDP axis.
          fsdp_axes = []
          for res in (mesh_resource.ep_resource, mesh_resource.fsdp_resource):
            if isinstance(res, str):
              fsdp_axes.append(res)
            elif res is not None:
              fsdp_axes.extend(res)
          dense_kwargs["mesh_resource"] = replace(mesh_resource, ep_resource=None, fsdp_resource=tuple(fsdp_axes) or None)
      return transformer_engine.jax.dense.dense(
          x,
          kernel,
          contracting_dims=contracting_dims,
          quantizer_set=quantizer_set,
          collective_op_set=collective_op_set,
          **dense_kwargs,
      )

    wrapper_cls = self._wrap(te_dot_general, "dot_general")
    wrapper_cls._requires_explicit_auto_axes = True  # pylint: disable=protected-access
    return wrapper_cls

  def einsum(self, *args, **kwargs):
    """Placeholder for einsum implementation in subclasses."""
    # quant.einsum is only required for MoE or for inference with KVCache.
    raise ValueError("Einsum is not yet supported for TransformerEngine quantization.")

  @staticmethod
  def get_moe_block_quantizer_set(
      te_gmm_quantization_recipe_name: str,
      n_token_groups: int,
      n_expert_groups: int,
  ):
    """Create a TransformerEngine quantizer set for TE MoEBlock grouped GEMMs."""
    from transformer_engine.jax.quantize import (  # pylint: disable=import-outside-toplevel
        QuantizerFactory,
        QuantizerSet,
        ScalingMode,
    )

    if te_gmm_quantization_recipe_name == "te_no_quant":
      return QuantizerFactory.create_set(scaling_mode=ScalingMode.NO_SCALING, is_2x2x=False)
    if te_gmm_quantization_recipe_name != "te_mxfp8":
      raise ValueError(f"Invalid TransformerEngine GMM quantization recipe name: {te_gmm_quantization_recipe_name}")
    if n_token_groups <= 0 or n_expert_groups <= 0:
      raise ValueError(
          "TE MoEBlock quantizer group counts must be positive, got "
          f"n_token_groups={n_token_groups}, n_expert_groups={n_expert_groups}."
      )

    token_quantizer_set = QuantizerFactory.create_set(
        scaling_mode=ScalingMode.MXFP8_1D_SCALING,
        fwd_dtype=jnp.float8_e4m3fn,
        bwd_dtype=jnp.float8_e4m3fn,
        is_2x2x=True,
        n_groups=n_token_groups,
    )
    expert_quantizer_set = QuantizerFactory.create_set(
        scaling_mode=ScalingMode.MXFP8_1D_SCALING,
        fwd_dtype=jnp.float8_e4m3fn,
        bwd_dtype=jnp.float8_e4m3fn,
        is_2x2x=True,
        n_groups=n_expert_groups,
    )
    return QuantizerSet(
        x=token_quantizer_set.x,
        kernel=expert_quantizer_set.kernel,
        dgrad=token_quantizer_set.dgrad,
    )

  @staticmethod
  def get_moe_block_quantizer_sets(
      te_gmm_quantization_recipe_name: str,
      n_token_groups: int,
      n_expert_groups: int,
  ):
    """Create independent FC1 and FC2 quantizer sets for TE's MoE custom VJP."""
    return tuple(
        TransformerEngineQuantization.get_moe_block_quantizer_set(
            te_gmm_quantization_recipe_name,
            n_token_groups=n_token_groups,
            n_expert_groups=n_expert_groups,
        )
        for _ in range(2)
    )
