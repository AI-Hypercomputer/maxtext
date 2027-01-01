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

"""Linear Layers."""

import functools
import math
import operator
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import jax
import jax.numpy as jnp

from jax import lax
from jax.sharding import NamedSharding, Mesh, PartitionSpec
from jax.ad_checkpoint import checkpoint_name

from flax import nnx

from maxtext.common.common_types import DecoderBlockType, ShardMode, DType, Array, Config, Shape, is_fp8_dtype
from maxtext.common.common_types import MODEL_MODE_PREFILL, get_quant, get_weight_dtype, is_module_unquantized
from maxtext.layers import nnx_wrappers, quantizations
from maxtext.layers import normalizations
from maxtext.layers.initializers import NdInitializer, nd_dense_init, default_bias_init, Initializer
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils.sharding import create_sharding
from maxtext.utils.sharding import maybe_shard_with_logical
from maxtext.utils.sharding import maybe_shard_with_name
from maxtext.utils.sharding import maybe_shard_with_pspec
from maxtext.utils.sharding import get_physical_spec_without_axes
from maxtext.utils.sharding import FSDP_MESH_AXES
from maxtext.utils.sharding import truncate_out_sharding
from maxtext.utils.sharding import get_logical_axis_rules
from maxtext.utils.sharding import logical_to_mesh_axes
from maxtext.utils.sharding import mesh_axes_for_dim

# SiTU betas used by Kimi-K3; they come from the HF config keys `activation_situ_beta`
# and `activation_situ_linear_beta` (HF `SituAndMul`) and are not configurable here.
# They are the explicit Kimi-K3 preset used as defaults below and by the registered
# `"situ_gate"` / `"situ_linear"` activation names (HF `KimiLinearConfig` itself defaults
# to `beta=1.0, linear_beta=None`, which is not what Kimi-K3 ships with).
KIMI_K3_SITU_BETA = 4.0
KIMI_K3_SITU_LINEAR_BETA = 25.0


def _check_situ_beta(name: str, beta: float) -> None:
  """Rejects non-positive SiTU betas (`beta=0` would otherwise produce `0 / 0 = NaN`)."""
  if not beta > 0:
    raise ValueError(f"SiTU {name} must be > 0, got {beta}.")


def situ_gate(x: Array, beta: float = KIMI_K3_SITU_BETA) -> Array:
  """SiTU gate activation: beta * tanh(x / beta) * sigmoid(x), computed in fp32."""
  _check_situ_beta("beta", beta)
  x32 = x.astype(jnp.float32)
  return (beta * jnp.tanh(x32 / beta) * jax.nn.sigmoid(x32)).astype(x.dtype)


def situ_linear(x: Array, beta: float = KIMI_K3_SITU_LINEAR_BETA) -> Array:
  """SiTU soft-capped linear (up-branch) activation: beta * tanh(x / beta), computed in fp32."""
  _check_situ_beta("linear_beta", beta)
  x32 = x.astype(jnp.float32)
  return (beta * jnp.tanh(x32 / beta)).astype(x.dtype)


def situ_and_mul(
    gate: Array,
    up: Array,
    *,
    gate_beta: float = KIMI_K3_SITU_BETA,
    linear_beta: float | None = KIMI_K3_SITU_LINEAR_BETA,
    dtype: DType | None = None,
) -> Array:
  """Fused SiTU GLU: situ_gate(gate) * situ_linear(up), matching HF `SituAndMul`.

  Both branches and their product are computed in fp32 and cast to `dtype` (default:
  `gate.dtype`) once at the end, so bf16 callers round once instead of three times.
  `linear_beta=None` leaves `up` untransformed, as in HF.
  """
  _check_situ_beta("beta", gate_beta)
  g32 = gate.astype(jnp.float32)
  u32 = up.astype(jnp.float32)
  situ_a = gate_beta * jnp.tanh(g32 / gate_beta) * jax.nn.sigmoid(g32)
  if linear_beta is not None:
    _check_situ_beta("linear_beta", linear_beta)
    u32 = linear_beta * jnp.tanh(u32 / linear_beta)
  return (situ_a * u32).astype(gate.dtype if dtype is None else dtype)


def _convert_to_activation_function(fn_or_string: str | Callable[..., Any]) -> Callable[..., Any]:
  """Convert a string to an activation function."""
  if fn_or_string == "linear":
    return lambda x: x
  elif fn_or_string == "sqrtsoftplus":
    # Custom activation function used by DeepSeek V4 Top-K MoE router
    return lambda x: jnp.sqrt(jax.nn.softplus(x))
  # SiTU activations used by the Kimi-K3 MLP/experts (gate and up branches)
  elif fn_or_string == "situ_gate":
    return situ_gate
  elif fn_or_string == "situ_linear":
    return situ_linear
  elif isinstance(fn_or_string, str):
    return getattr(jax.nn, fn_or_string)
  elif callable(fn_or_string):
    return fn_or_string
  else:
    raise ValueError(
        f"""Don't know how to convert {fn_or_string}
                         to an activation function"""
    )


def normalize_axes(axes: Iterable[int], ndim: int) -> tuple[int, ...]:
  # A tuple by convention. len(axes_tuple) then also gives the rank efficiently.
  return tuple(ax if ax >= 0 else ndim + ax for ax in axes)


def canonicalize_tuple(x):
  if isinstance(x, Iterable):
    return tuple(x)
  else:
    return (x,)


# Re-export dequantize_weight and WeightQuantConfig from quantizations for backward compatibility.
dequantize_weight = quantizations.dequantize_weight
WeightQuantConfig = quantizations.WeightQuantConfig


def _carries_reduction_tag(x) -> bool:
  """Whether `x`'s type marks it `reduced` or `unreduced` over any mesh axis."""
  spec = jax.typeof(x).sharding.spec
  return bool(spec.reduced or spec.unreduced)


def _explicit_axes_from_sharding(out_sharding) -> tuple[str, ...]:
  mesh = getattr(out_sharding, "mesh", None)
  if mesh is None:
    return ()
  axis_types = getattr(mesh, "axis_types", ())
  if not axis_types:
    return ()
  return tuple(name for name, ax_type in zip(mesh.axis_names, axis_types) if ax_type == jax.sharding.AxisType.Explicit)


def _requires_explicit_auto_axes(quant_dot_general) -> bool:
  """Returns True when `quant_dot_general` returns plain ShapedArrays under EXPLICIT."""
  if getattr(quant_dot_general, "_requires_explicit_auto_axes", False):
    return True
  inner = getattr(quant_dot_general, "to_nnx__module", None)
  return bool(getattr(inner, "_requires_explicit_auto_axes", False))


def _dot_general_in_auto_axes(inputs, kernel, dimension_numbers, precision, out_sharding):
  """`lax.dot_general` traced inside an auto-sharding region.

  Under `shard_mode: explicit` JAX wraps every primitive result in a `Sharding`
  custom-call, and XLA's algebraic simplifier will not fold
  `transpose(dot(A, B))` back into one dot across it. The transpose autodiff
  leaves on the weight gradient therefore survives to codegen, and the gradient
  has to be relaid out before it can be written back to the parameter --
  worth +0.4% to +4.9% of step time depending on the model
  (docs/guides/optimization/shard_mode_performance.md section 4.8).

  `jax.sharding.auto_axes` removes the barrier for the length of the dot:
  inside the region the operands' shardings leave the type system and Shardy
  re-propagates them, which is exactly what `shard_mode: auto` does, so XLA
  folds the transpose back into the gradient dot and the gradient comes out in
  the kernel's stored order. The rest of the model keeps its shardings in its
  types. No arithmetic changes, so the gradients are bit-identical to the
  default rule.

  An operand typed `reduced` or `unreduced` gets the plain dot instead. The
  training engine's deferred data-parallel all-reduce tags the parameters it
  differentiates `reduced`, so that their cotangents come out `unreduced` and
  accumulate replica-local. Inside the region Shardy does not carry that tag
  back onto the weight-gradient dot -- it is left unannotated in front of an
  `unreduced` transpose -- and XLA segfaults compiling the result. The plain
  dot is exactly what the layer runs with the flag off, so stepping aside only
  gives back the transpose, and only on that path.
  """
  dot = functools.partial(lax.dot_general, dimension_numbers=dimension_numbers, precision=precision)
  if _carries_reduction_tag(inputs) or _carries_reduction_tag(kernel):
    return dot(inputs, kernel, out_sharding=out_sharding)
  if out_sharding is None:
    # `auto_axes` has to be told what the region produces. Ask JAX for the
    # sharding the same dot would have carried without the region -- outside a
    # mesh that is `None`, and there is no barrier to remove in the first place.
    out_sharding = jax.eval_shape(dot, inputs, kernel).sharding
    if out_sharding is None:
      return dot(inputs, kernel)
  # pylint: disable-next=too-many-function-args  (pylint reads the decorator overload of `auto_axes`)
  return jax.sharding.auto_axes(dot, out_sharding=out_sharding)(inputs, kernel)


def _align_bias_with_output(bias: Array, output: Array, shard_mode: ShardMode, debug_sharding: bool = False) -> Array:
  """Reshards a bias onto the sharding of the trailing output axes it is added to.

  Under explicit sharding the bias keeps its `kernel_axes` parameter layout
  (`embed_attn` -> `fsdp`) while `output` carries the activation layout
  (`activation_embed` -> `tensor`) on that axis, so adding them directly would map one
  mesh axis onto two axes of the result. A no-op when the two already agree.
  """
  if shard_mode != ShardMode.EXPLICIT:
    return bias
  out_sharding = jax.typeof(output).sharding
  bias_spec = PartitionSpec(*out_sharding.spec.partitions[output.ndim - bias.ndim :])
  if jax.typeof(bias).sharding.spec == bias_spec:
    return bias
  return maybe_shard_with_pspec(
      bias, bias_spec, out_sharding.mesh, shard_mode, debug_sharding=debug_sharding, extra_stack_level=1
  )


# Logical axis a custom rule set maps to every mesh axis the tokens are sharded over when it keeps the dense weights
# off some of them (cp-as-ep-dense-no-cp, cp-as-ep-dense-fsdp); see `route_dense_weight_grad`.
DENSE_GRAD_AXIS = "embed_grad"
_DENSE_EMBED_AXES = ("embed", "embed_attn", "q_lora", "kv_lora", "o_lora_up_proj")


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _reshard_cotangent(x, via, to):
  """Identity whose cotangent is constrained to the PartitionSpec `via` and then to `to`."""
  del via, to
  return x


def _reshard_cotangent_fwd(x, via, to):
  del via, to
  return x, None


def _reshard_cotangent_bwd(via, to, _, cotangent):
  # Without the barrier, XLA folds the reduce-scatter into `via` and the all-gather into `to` back into the
  # unrouted reduction (which XLA:TPU further combines into a full-weight all-reduce across all token axes).
  cotangent = jax.lax.optimization_barrier(jax.lax.with_sharding_constraint(cotangent, via))
  return (jax.lax.with_sharding_constraint(cotangent, to),)


_reshard_cotangent.defvjp(_reshard_cotangent_fwd, _reshard_cotangent_bwd)


def _spec_divides_shape(spec: PartitionSpec | None, shape: tuple[int, ...], mesh) -> bool:
  """True when `spec` fits `shape` and every sharded dimension is divisible by its mesh shard count."""
  if spec is None or len(spec) > len(shape):
    return False
  for dim_len, entry in zip(shape, spec):
    shards = math.prod(mesh.shape.get(ax, 1) for ax in mesh_axes_for_dim(entry))
    if dim_len % shards != 0:
      return False
  return True


def route_dense_weight_grad(kernel: Array, kernel_axes: tuple[None | str, ...]) -> Array:
  """Reduce-scatters a dense weight's gradient over every token axis before resharding it to the weight's sharding.

  A weight's gradient is a partial sum over every mesh axis the tokens are sharded on. When the weight is sharded
  over only some of them (cp-as-ep-dense-no-cp and cp-as-ep-dense-fsdp replicate the dense weights over context),
  GSPMD partitions the unrouted gradient as a reduction+slice over the weight's sharded axes plus an all-reduce of
  the shard over the replicated token axes, which XLA:TPU backend passes fold into a combined full-weight all-reduce
  across all token axes followed by a local slice. Under a rule set that maps `embed_grad` to the token axes, the
  backward of every kernel with an `embed`, `embed_attn`, `q_lora`, `kv_lora`, or `o_lora_up_proj` dimension instead
  constrains the gradient to the kernel's axes with that dimension on `embed_grad` (one reduce-scatter over all of the
  token axes' devices), and then, across an optimization barrier, to the kernel's own sharding (an all-gather of that
  shard over the axes the weight is replicated on). When no abstract mesh is active (e.g. `with mesh:` in MaxEngine or
  vLLM), under rules that do not map `embed_grad`, or when the tensor dimension is not divisible by the `embed_grad`
  shard count, the kernel is returned unchanged.

  Args:
    kernel: The kernel, as the dot product consumes it.
    kernel_axes: Its logical axes.

  Returns:
    The kernel.
  """
  if not isinstance(kernel, jax.Array) or not jnp.issubdtype(kernel.dtype, jnp.floating):
    return kernel
  if len(kernel_axes) != kernel.ndim:
    return kernel
  rules = get_logical_axis_rules()
  if not rules or not any(rule and rule[0] == DENSE_GRAD_AXIS for rule in rules):
    return kernel
  if not any(isinstance(axis, str) and axis in _DENSE_EMBED_AXES for axis in kernel_axes):
    return kernel
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or any(t == jax.sharding.AxisType.Explicit for t in getattr(mesh, "axis_types", ())):
    return kernel
  str_axes = [a for a in kernel_axes if isinstance(a, str)]
  if len(set(str_axes)) != len(str_axes):
    return kernel
  to = logical_to_mesh_axes(tuple(kernel_axes), mesh, rules=rules)
  if to is None:
    return kernel
  routed_dims = [
      i for i, a in enumerate(kernel_axes) if isinstance(a, str) and a in _DENSE_EMBED_AXES and mesh_axes_for_dim(to[i])
  ]
  if len(routed_dims) != 1:
    return kernel
  sharded_idx = routed_dims[0]
  via_axes = tuple(
      DENSE_GRAD_AXIS if i == sharded_idx else (None if not mesh_axes_for_dim(to[i]) else a)
      for i, a in enumerate(kernel_axes)
  )
  via = logical_to_mesh_axes(via_axes, mesh, rules=rules)
  if via == to or not _spec_divides_shape(via, kernel.shape, mesh) or not _spec_divides_shape(to, kernel.shape, mesh):
    return kernel
  return _reshard_cotangent(kernel, via, to)


def _fp8_fake_quant_forward(
    inputs, kernel, axis, contract_ind, compute_dtype, precision, out_sharding, act_calibration_method
):
  """The rollout's native FP8 matmul: per-output-channel FP8 kernel, FP8 activations per `act_calibration_method`."""
  # `kernel` is already in compute dtype (DenseGeneral casts unquantized kernels), which is what the
  # WeightConverter quantizes for the rollout.
  q_kernel, w_scale = quantizations.quantize_dense_weight_per_channel(kernel, contract_axis=contract_ind[0])
  return quantizations.native_fp8_dot_general(
      inputs,
      q_kernel,
      w_scale,
      None,
      axis,
      contract_ind,
      compute_dtype=compute_dtype,
      precision=precision,
      out_sharding=out_sharding,
      act_calibration_method=act_calibration_method,
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6, 7))
def _fp8_fake_quant_dot_general(
    inputs, kernel, axis, contract_ind, compute_dtype, precision, out_sharding, act_calibration_method
):
  """Straight-through FP8 fake quantization of an unquantized kernel (`fp8_dense_fake_quant`).

  The forward pass is the rollout's native FP8 matmul, so trainer logprobs match an FP8 rollout. The backward
  pass is the transpose of the unquantized `dot_general` (straight-through). The custom VJP keeps the forward
  pass at one GEMM, instead of also running the unquantized GEMM only to take its gradient.
  """
  return _fp8_fake_quant_forward(
      inputs, kernel, axis, contract_ind, compute_dtype, precision, out_sharding, act_calibration_method
  )


def _fp8_fake_quant_dot_fwd(
    inputs, kernel, axis, contract_ind, compute_dtype, precision, out_sharding, act_calibration_method
):
  """Forward rule of `_fp8_fake_quant_dot_general`: the FP8 matmul, keeping the unquantized operands."""
  out = _fp8_fake_quant_forward(
      inputs, kernel, axis, contract_ind, compute_dtype, precision, out_sharding, act_calibration_method
  )
  return out, (inputs, kernel)


def _fp8_fake_quant_dot_bwd(
    axis, contract_ind, compute_dtype, precision, out_sharding, act_calibration_method, residuals, out_grad
):
  """Backward rule of `_fp8_fake_quant_dot_general`: the transpose of the unquantized dot_general."""
  del compute_dtype, out_sharding, act_calibration_method
  inputs, kernel = residuals
  dimension_numbers = ((axis, contract_ind), ((), ()))

  def dot(lhs, rhs):
    return lax.dot_general(lhs, rhs, dimension_numbers, precision=precision)

  # Cotangent in the unquantized dot's output dtype; the transposes compute only the two gradient GEMMs.
  out_grad = out_grad.astype(jnp.result_type(inputs, kernel))
  (inputs_grad,) = jax.linear_transpose(lambda lhs: dot(lhs, kernel), inputs)(out_grad)
  (kernel_grad,) = jax.linear_transpose(lambda rhs: dot(inputs, rhs), kernel)(out_grad)
  return inputs_grad, kernel_grad


_fp8_fake_quant_dot_general.defvjp(_fp8_fake_quant_dot_fwd, _fp8_fake_quant_dot_bwd)


def _fake_quantize_dense_kernel(kernel, num_contract_axes: int):
  """Per-output-channel FP8 fake quantization of a kernel whose leading `num_contract_axes` axes are contracted.

  The forward value is the dequantized FP8 weight (one scale per output channel over all contracted axes, as
  `fp8_dense_per_channel` stores it on the rollout); the gradient passes through to `kernel`.
  """
  shape = kernel.shape
  q_kernel, scale = quantizations.quantize_dense_weight_per_channel(
      kernel.reshape(math.prod(shape[:num_contract_axes]), -1), contract_axis=0
  )
  # The barrier keeps XLA from folding the dtype -> fp8 -> dtype converts into a no-op.
  q_kernel = jax.lax.optimization_barrier(q_kernel)
  w_q = dequantize_weight(q_kernel, scale, compute_dtype=kernel.dtype).reshape(shape)
  return jax.lax.stop_gradient(w_q) + (kernel - jax.lax.stop_gradient(kernel))


def _compute_dot_general_nnx(
    inputs,
    kernel,
    axis,
    contract_ind,
    matmul_precision,
    quant_dot_general: nnx.Module | None,
    initializing: bool,
    out_sharding: NamedSharding | None = None,
    kernel_scale: Array | None = None,
    compute_dtype: DType | None = None,
    native_fp8_compute: bool = False,
    scale_block_size: int | tuple[int, ...] | None = None,
    act_calibration_method: str = "absmax",
    weight_grad_in_kernel_order: bool = False,
    fp8_fake_quant: bool = False,
):
  """Computes a dot_general operation that may be quantized."""
  dot_general = lax.dot_general
  matmul_precision = lax.Precision(matmul_precision)
  # `inputs` may be a pre-quantized `qwix.QArray` (maybe_quantize_shared_fp8_activations).
  inputs_ndim = inputs.qvalue.ndim if isinstance(inputs, quantizations.qwix.QArray) else inputs.ndim
  if out_sharding is not None:
    out_ndim = (inputs_ndim - len(axis)) + (kernel.ndim - len(contract_ind))
    out_sharding = truncate_out_sharding(out_sharding, out_ndim)

  if quant_dot_general is not None:
    dimension_numbers = ((axis, contract_ind), ((), ()))
    is_to_nnx = isinstance(quant_dot_general, nnx_wrappers.ToNNX)
    if is_to_nnx and initializing:
      quant_dot_general.lazy_init(inputs, kernel, dimension_numbers, precision=None)
      return quant_dot_general(inputs, kernel, dimension_numbers, precision=None, mutable=["aqt"])
    explicit_axes = _explicit_axes_from_sharding(out_sharding) if (not initializing and out_sharding is not None) else ()
    can_use_auto_axes = (
        bool(explicit_axes)
        and _requires_explicit_auto_axes(quant_dot_general)
        and (not is_to_nnx or not jax.tree_util.tree_leaves(nnx.state(quant_dot_general)))
    )
    if can_use_auto_axes:

      def _call_quant_dot(x, k):
        return quant_dot_general(x, k, dimension_numbers, precision=None)

      # pylint: disable-next=too-many-function-args
      return jax.sharding.auto_axes(_call_quant_dot, out_sharding=out_sharding, axes=explicit_axes)(inputs, kernel)
    if not is_to_nnx:
      return quant_dot_general(inputs, kernel, dimension_numbers, precision=None)
    return quant_dot_general(inputs, kernel, dimension_numbers, precision=None, mutable=["aqt"])

  if compute_dtype is None:
    compute_dtype = inputs.qvalue.dtype if isinstance(inputs, quantizations.qwix.QArray) else inputs.dtype

  if (
      native_fp8_compute
      and is_fp8_dtype(kernel.dtype)
      and kernel_scale is not None
      and len(axis) == 1
      and len(contract_ind) == 1
  ):
    # Native FP8 supports single contracted axis; multi-axis contractions fall back to dequantize.
    return quantizations.native_fp8_dot_general(
        inputs,
        kernel,
        kernel_scale,
        scale_block_size,
        axis,
        contract_ind,
        compute_dtype=compute_dtype,
        precision=matmul_precision,
        out_sharding=out_sharding,
        act_calibration_method=act_calibration_method,
    )

  if fp8_fake_quant and not is_fp8_dtype(kernel.dtype) and kernel_scale is None:
    if len(axis) == 1 and len(contract_ind) == 1:
      return _fp8_fake_quant_dot_general(
          inputs,
          kernel,
          tuple(axis),
          tuple(contract_ind),
          compute_dtype,
          matmul_precision,
          out_sharding,
          act_calibration_method,
      )
    # Multi-axis contraction (e.g. `Attention.out` over (heads, head_dim)): native_fp8_dot_general takes one
    # contracted axis, so the FP8 rollout dequantizes such weights and runs an unquantized matmul. Match it by
    # fake-quantizing only the weight (straight-through), then fall through to the regular dot_general.
    kernel = _fake_quantize_dense_kernel(kernel, len(contract_ind))

  if kernel_scale is not None or is_fp8_dtype(getattr(kernel, "dtype", None)):
    kernel = dequantize_weight(kernel, kernel_scale, compute_dtype=compute_dtype)

  # Must stay below the dequantize: the auto-axes region takes over the dot, so a
  # kernel handed to it still carrying its 8-bit encoding would never get scaled.
  # `DenseGeneral.__call__` also refuses the flag on a quantized layer; this
  # ordering keeps the function correct for any other caller.
  if weight_grad_in_kernel_order:
    return _dot_general_in_auto_axes(inputs, kernel, ((axis, contract_ind), ((), ())), matmul_precision, out_sharding)

  return dot_general(
      inputs, kernel, ((axis, contract_ind), ((), ())), precision=matmul_precision, out_sharding=out_sharding
  )


def _gathered_kernel_dot_fwd(inputs, kernel, dimension_numbers, precision, gathered_sharding):
  """Gathers `kernel` to `gathered_sharding`, contracts it with `inputs` and keeps the gathered kernel."""
  gathered_kernel = jax.lax.with_sharding_constraint(kernel, gathered_sharding)
  out = lax.dot_general(inputs, gathered_kernel, dimension_numbers, precision=precision)
  return out, (inputs, gathered_kernel)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _dot_general_reusing_gathered_kernel(inputs, kernel, dimension_numbers, precision, gathered_sharding):
  """`lax.dot_general(inputs, kernel)` whose input gradient reuses the forward's gathered kernel.

  The forward gathers the kernel with one explicit sharding constraint and keeps the gathered value as the
  residual; the backward computes the input gradient from that residual instead of letting the partitioner insert
  a second all-gather of the same kernel. Under remat the residual is recomputed in the backward together with the
  rest of the replayed forward, so the replay's gathered kernel is the one the input gradient uses: one all-gather
  per backward instead of two. The kernel gradient is the stock dot_general transpose with no sharding constraint,
  so it is reduce-scattered to the kernel's sharding exactly as before (transposing a sharding constraint would
  instead constrain the kernel gradient to the gathered sharding, i.e. all-reduce it).

  Args:
    inputs: the left-hand side.
    kernel: the right-hand side.
    dimension_numbers: `lax.dot_general` dimension numbers without batch dimensions.
    precision: `lax.dot_general` precision.
    gathered_sharding: the sharding the kernel is gathered to: its own with the gathered mesh axes removed.

  Returns:
    The dot_general output.
  """
  return _gathered_kernel_dot_fwd(inputs, kernel, dimension_numbers, precision, gathered_sharding)[0]


def _gathered_kernel_dot_bwd(dimension_numbers, precision, gathered_sharding, residuals, out_grad):
  del gathered_sharding
  inputs, gathered_kernel = residuals

  def dot(lhs, rhs):
    return lax.dot_general(lhs, rhs, dimension_numbers, precision=precision)

  (inputs_grad,) = jax.linear_transpose(lambda lhs: dot(lhs, gathered_kernel), inputs)(out_grad)
  (kernel_grad,) = jax.linear_transpose(lambda rhs: dot(inputs, rhs), gathered_kernel)(out_grad)
  return inputs_grad, kernel_grad


_dot_general_reusing_gathered_kernel.defvjp(_gathered_kernel_dot_fwd, _gathered_kernel_dot_bwd)


class DenseGeneral(nnx.Module):
  """A linear transformation with flexible axes."""

  def __init__(
      self,
      in_features_shape: Iterable[int] | int,
      out_features_shape: Iterable[int] | int,
      axis: Iterable[int] | int = -1,
      weight_dtype: DType = jnp.float32,
      dtype: DType = jnp.float32,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes: tuple[None | str, ...] = (),
      quant: None | Quant = None,
      use_bias: bool = False,
      shard_mode: ShardMode = ShardMode.AUTO,
      matmul_precision: str = "default",
      parameter_memory_host_offload: bool = False,
      mesh: Mesh | None = None,
      use_two_stage_all_gather: bool = False,
      debug_sharding: bool = False,
      has_scale: bool | None = None,
      kernel_scale_init: Initializer | None = None,
      scale_shape: Shape | None = None,
      scale_axes: tuple[None | str, ...] | None = None,
      scale_dtype: DType = jnp.float32,
      block_size: int | tuple[int, ...] | None = None,
      weight_quant: quantizations.WeightQuantConfig | None = None,
      weight_grad_in_kernel_order: bool = False,
      *,  # Following arguments are keyword-only
      gathered_kernel_axes: tuple[None | str, ...] | None = None,
      rngs: nnx.Rngs = None,
  ):
    """Initializes the DenseGeneral module.

    Args:
      in_features_shape: tuple with numbers of input features for axes specified in
        'axis'.
      out_features_shape: tuple with numbers of output features.
      axis: tuple with axes to apply the transformation on.
      weight_dtype: the dtype of the weights (default: float32).
      dtype: the dtype of the computation (default: float32).
      kernel_init: initializer function for the weight matrix.
      kernel_axes: logical axes for partitioning the kernel.
      quant: quantization config, defaults to None implying no quantization.
      use_bias: whether to add bias in linear transformation.
      shard_mode: auto or explicit shard mode.
      matmul_precision: Precision for matrix multiplication.
      parameter_memory_host_offload: Determines whether to offload params to host
      mesh: Mesh of devices and physical axes, needed for two-stage all-gather.
      use_two_stage_all_gather: when the kernel is sharded on both the fsdp and
        fsdp_transpose axes, gather the two axes with two separate all-gather
        calls (separated by an optimization barrier) to avoid the relayout
        transpose XLA emits for a single combined 2-axis all-gather.
      debug_sharding: when True, log the logical/physical sharding of the
        two-stage all-gather constraints to the sharding dump files.
      has_scale: whether to initialize a separate scale parameter (kernel_scale).
      kernel_scale_init: initializer function for kernel_scale.
      scale_shape: explicit shape for kernel_scale.
      scale_axes: logical axes for partitioning kernel_scale.
      scale_dtype: dtype of kernel_scale (default: float32).
      block_size: block size for block-wise quantization scales.
      weight_quant: optional WeightQuantConfig decoupling weight quantization settings.
      weight_grad_in_kernel_order: trace the dot inside a `jax.sharding.auto_axes`
        region so that XLA folds `transpose(dot(...))` back into the gradient dot
        and the weight gradient comes out in the kernel's stored axis order. See
        docs/guides/optimization/shard_mode_performance.md section 4.1 for why
        that fold does not happen under `shard_mode: explicit` otherwise. The
        stored kernel, its initialization and the arithmetic are all untouched,
        so gradients are bit-identical to the default rule. Only takes effect
        under `shard_mode: explicit`; ignored when the layer is quantized.
      gathered_kernel_axes: if set, the logical axes of the kernel as the dot reads it
        (the kernel's axes with the gathered ones replaced by None). The kernel is
        gathered to them by one explicit sharding constraint and the backward
        computes the input gradient from that gathered kernel instead of gathering
        the kernel a second time; under remat the backward's replay gathers it
        once (see `_dot_general_reusing_gathered_kernel`). The kernel gradient is
        unchanged. Needs `mesh`; unquantized kernels in auto shard mode only.
      rngs: RNG state for initialization in nnx.
    """
    if weight_quant is not None:
      weight_dtype = weight_quant.weight_dtype
      scale_dtype = weight_quant.scale_dtype
      if block_size is None:
        block_size = weight_quant.block_size
    if (
        isinstance(quant, quantizations.ServeFp8WeightQuantization)
        and not is_fp8_dtype(weight_dtype)
        and not quant.fake_quant
    ):
      quant = None

    self.in_features_shape = canonicalize_tuple(in_features_shape)
    self.out_features_shape = canonicalize_tuple(out_features_shape)
    self.axis = canonicalize_tuple(axis)
    self.weight_dtype = weight_dtype
    self.dtype = dtype
    self.kernel_init = kernel_init
    self.kernel_axes = kernel_axes
    self.quant = quant
    self.use_bias = use_bias
    self.shard_mode = shard_mode
    self.matmul_precision = matmul_precision
    self.parameter_memory_host_offload = parameter_memory_host_offload
    self.mesh = mesh
    self.use_two_stage_all_gather = use_two_stage_all_gather
    self.debug_sharding = debug_sharding
    self.has_scale = has_scale
    self.scale_dtype = scale_dtype
    self.block_size = block_size
    self.weight_quant = weight_quant
    self.weight_grad_in_kernel_order = weight_grad_in_kernel_order
    self.gathered_kernel_axes = gathered_kernel_axes

    # Parameter initialization
    kernel_shape = self.in_features_shape + self.out_features_shape
    kernel_in_axis = np.arange(len(self.axis))
    kernel_out_axis = np.arange(len(self.axis), len(self.axis) + len(self.out_features_shape))

    if not quantizations.in_serve_mode(self.quant):
      init_dtype = jnp.float32 if is_fp8_dtype(self.weight_dtype) else self.weight_dtype
      kernel_val = self.kernel_init(
          rngs.params(),
          kernel_shape,
          init_dtype,
          kernel_in_axis,
          kernel_out_axis,
      ).astype(self.weight_dtype)

      self.kernel = nnx.Param(
          kernel_val,
          sharding=self.kernel_axes,
      )

    if self.use_bias:
      bias_axes = self.kernel_axes[-len(self.out_features_shape) :]
      bias_shape = kernel_shape[-len(self.out_features_shape) :]
      bias_val = default_bias_init(rngs.params(), bias_shape, self.weight_dtype)
      self.bias = nnx.Param(
          bias_val,
          sharding=bias_axes,
      )
    else:
      self.bias = None

    should_have_scale = is_fp8_dtype(self.weight_dtype) if has_scale is None else has_scale
    if should_have_scale and not quantizations.in_serve_mode(self.quant):
      # Phase 1: Resolve scale shape based on quantization granularity
      # - Explicit scale_shape: user or caller override.
      # - Block scaling (e.g. block_size=128): scales are partitioned into a grid
      #   of size (K // 128, N // 128). Dimensions smaller than block_size (e.g. head_dim < 128)
      #   are preserved as-is.
      # - Per-tensor scaling: a single scalar float32 scale with empty shape ().
      if scale_shape is not None:
        resolved_scale_shape = canonicalize_tuple(scale_shape)
      elif block_size is not None:
        if isinstance(block_size, int):
          block_sizes = (block_size,) * len(kernel_shape)
        elif len(block_size) == len(kernel_shape):
          block_sizes = tuple(block_size)
        else:
          block_sizes = (block_size[0],) * len(kernel_shape)
        resolved_scale_shape = tuple(d if d < b else d // b for d, b in zip(kernel_shape, block_sizes))
      elif isinstance(self.quant, quantizations.ServeFp8WeightQuantization) and self.quant.dense_per_channel:
        resolved_scale_shape = (1,) * len(self.in_features_shape) + self.out_features_shape
      else:
        resolved_scale_shape = ()

      # Phase 2: Resolve scale sharding axes to match the weight tensor's mesh partitioning
      # - Scalar scale (): cannot be sharded across mesh devices, so sharding is empty ().
      # - Block scale grid (matching kernel rank): inherits kernel_axes for any dimension
      #   spanning multiple blocks (> 1), ensuring the scale grid partitions synchronously
      #   with the weight matrix under FSDP, TP, or expert parallelism.
      # - Unpartitioned dimension (dimension size == 1): does not require sharding (None).
      if scale_axes is not None:
        resolved_scale_axes = scale_axes
      elif len(resolved_scale_shape) == 0:
        resolved_scale_axes = ()
      elif len(resolved_scale_shape) == len(kernel_shape):
        padded_kernel_axes = self.kernel_axes + (None,) * (len(kernel_shape) - len(self.kernel_axes))
        resolved_scale_axes = tuple(
            ax if s_dim > 1 else None for ax, s_dim in zip(padded_kernel_axes, resolved_scale_shape)
        )
      else:
        resolved_scale_axes = tuple(None for _ in resolved_scale_shape)

      actual_scale_init = kernel_scale_init if kernel_scale_init is not None else jax.nn.initializers.ones
      self.scale_axes = resolved_scale_axes
      self.kernel_scale = nnx.Param(
          actual_scale_init(
              rngs.params(),
              resolved_scale_shape,
              self.scale_dtype,
          ),
          sharding=resolved_scale_axes,
      )
    else:
      self.scale_axes = None
      self.kernel_scale = None

    if quant and not isinstance(quant, quantizations.ServeFp8WeightQuantization):
      # Native FP8 compute runs in _compute_dot_general_nnx; no Linen quantizer needed.
      self._quant_dot_general_name, quant_dot_general = quantizations.make_dot_general(quant, kernel_axes, rngs)
      setattr(self, self._quant_dot_general_name, quant_dot_general)
      if isinstance(quant_dot_general, nnx_wrappers.ToNNX):
        # A bridged Linen quantizer creates its state on the first call.
        block_size = getattr(quant, "get_block_size", lambda: 1)()  # needed for TE MXFP8
        dummy_inputs = jnp.zeros((block_size, *self.in_features_shape), dtype=self.dtype)
        self(dummy_inputs, _initializing=True)
        # Backends that never draw at apply time leave dead RNG state in the model.
        if not quant.needs_apply_rngs:
          quant_dot_general.release_rngs()
    else:
      self._quant_dot_general_name = None

  @property
  def quant_dot_general(self) -> nnx.Module | None:
    if self._quant_dot_general_name is None:
      return None
    return getattr(self, self._quant_dot_general_name)

  def _maybe_two_stage_all_gather(self, kernel):
    """Gather a 2D-FSDP-sharded MLP kernel with two single-axis all-gathers.

    When the kernel is sharded on both the `fsdp` and `fsdp_transpose` mesh axes,
    a single combined 2-axis all-gather forces XLA to materialize an interleave
    transpose to fix the layout. Splitting into two single-axis gathers separated
    by an `optimization_barrier` makes each stage produce a contiguous layout, so
    no transpose is emitted. Mirrors `moe_fsdp_use_two_stage_all_gather`.
    """
    if (
        not self.use_two_stage_all_gather
        or self.mesh is None
        or self.mesh.shape.get("fsdp", 1) <= 1
        or self.mesh.shape.get("fsdp_transpose", 1) <= 1
    ):
      return kernel

    # kernel_axes is a plain tuple of logical names; wrap it so the logical-to-physical
    # lookup treats it as a single spec rather than a pytree of strings.
    full_logical = PartitionSpec(*self.kernel_axes)
    # Stage 1 gathers fsdp_transpose, stage 2 gathers the remaining fsdp.
    stage1 = get_physical_spec_without_axes(full_logical, self.mesh, ("fsdp_transpose",))
    stage2 = get_physical_spec_without_axes(full_logical, self.mesh, FSDP_MESH_AXES)
    if stage1.spec == stage2.spec:
      # Not sharded on both FSDP axes, so a single all-gather is already optimal.
      return kernel

    shard = functools.partial(maybe_shard_with_name, shard_mode=self.shard_mode, debug_sharding=self.debug_sharding)
    kernel = shard(kernel, stage1)
    kernel = jax.lax.optimization_barrier(kernel)
    kernel = shard(kernel, stage2)
    return kernel

  def _dot_general_gathering_kernel_once(self, inputs, kernel, kernel_scale, norm_axis, contract_ind, slice_bounds):
    """The dot_general of `gathered_kernel_axes` (see `_dot_general_reusing_gathered_kernel`)."""
    if (
        self.quant is not None
        or kernel_scale is not None
        or is_fp8_dtype(getattr(kernel, "dtype", None))
        or slice_bounds is not None
        or self.use_two_stage_all_gather
        or self.shard_mode == ShardMode.EXPLICIT
        or self.mesh is None
    ):
      raise ValueError(
          "gathered_kernel_axes supports only an unquantized, unsliced kernel in auto shard mode without the"
          " two-stage all-gather, and needs the mesh."
      )
    gathered_sharding = create_sharding(self.mesh, self.gathered_kernel_axes)
    dimension_numbers = ((norm_axis, contract_ind), ((), ()))
    return _dot_general_reusing_gathered_kernel(
        inputs,
        kernel,
        dimension_numbers,
        lax.Precision(self.matmul_precision),
        gathered_sharding,
    )

  def __call__(
      self,
      inputs: Array,
      _initializing: bool = False,
      out_sharding: NamedSharding | None = None,
      slice_bounds: tuple[int, int] | None = None,
      kernel_all_gather_fn: Callable[[Array], Array] | None = None,
      *,
      use_gathered_kernel: bool = True,
  ) -> Array:
    """Applies a linear transformation to the inputs along multiple dimensions.

    Args:
      inputs: The nd-array to be transformed.
      _initializing: Whether the module is initializing.
      out_sharding: Optional sharding for the output.
      slice_bounds: Optional tuple (begin, end) to slice the kernel and bias on
        the last (output-feature) axis before contraction. Unquantized only.
      kernel_all_gather_fn: Optional callable applied to `kernel` before contraction.
        Used by `fsdp_prefetch` (`explicit_fsdp_weight`) on `logits_dense` (which sits
        outside the scanned decoder loop) so its backward weight gradient uses an
        explicit SparseCore `reduce-scatter`.
      use_gathered_kernel: Whether to use `gathered_kernel_axes` on this call when
        configured. Callers pass `False` on forward-only inference/prefill calls so
        a train-initialized module falls back to the standard projection path.

    Returns:
      The transformed input.
    """
    if isinstance(inputs, quantizations.qwix.QArray):
      inputs_shape = inputs.qvalue.shape
      inputs_ndim = inputs.qvalue.ndim
    else:
      inputs = jnp.asarray(inputs, self.dtype)
      inputs_shape = inputs.shape
      inputs_ndim = inputs.ndim
    norm_axis = normalize_axes(self.axis, inputs_ndim)

    for i, ax in enumerate(norm_axis):
      if inputs_shape[ax] != self.in_features_shape[i]:
        raise ValueError(
            f"Input dimension {inputs_shape[ax]} at axis {ax} "
            f"does not match expected input feature size {self.in_features_shape[i]}"
        )

    if quantizations.in_serve_mode(self.quant):
      kernel_shape = self.in_features_shape + self.out_features_shape
      kernel = jnp.zeros(kernel_shape, dtype=self.dtype)
      kernel_scale = None
    else:
      if hasattr(self.kernel, "get_value"):
        kernel = self.kernel.get_value()
      elif isinstance(self.kernel, (dict, nnx.State)) and "value" in self.kernel:
        kernel = self.kernel["value"]
      else:
        kernel = getattr(self.kernel, "value", self.kernel)
      if hasattr(kernel, "value"):
        kernel = kernel.value
      # Move logit_dense kernel to device if parameter offloading is enabled
      if self.parameter_memory_host_offload:
        max_logging.log("linear.py: Moving parameter logits_dense kernel to device")
        kernel = jax.device_put(kernel, max_utils.device_space())
      if self.kernel_scale is not None:
        kernel_scale = self.kernel_scale[...]
        if self.parameter_memory_host_offload:
          kernel_scale = jax.device_put(kernel_scale, max_utils.device_space())
      else:
        kernel_scale = None

      # Cast non-quantized weights to the compute dtype here, before slicing, the
      # two-stage all-gather and the dot_general dispatch. This matches the
      # unquantized baseline: AQT asserts that both operands share a dtype, and
      # the all-gather should move compute-precision (not weight-precision) bytes.
      # FP8 weights deliberately stay quantized until the fused dequantization in
      # _compute_dot_general_nnx, so that the all-gather moves 8-bit values.
      is_fp8_weight = kernel_scale is not None or is_fp8_dtype(getattr(kernel, "dtype", None))
      if not is_fp8_weight:
        kernel = jnp.asarray(kernel, self.dtype)

    if slice_bounds is not None:
      if self.quant is not None:
        raise ValueError("sliced contraction is only supported when quant is None")
      if is_fp8_dtype(getattr(kernel, "dtype", None)) or kernel_scale is not None:
        kernel = dequantize_weight(kernel, kernel_scale, compute_dtype=self.dtype)
        kernel_scale = None
      begin, end = slice_bounds
      if not 0 <= begin < end <= kernel.shape[-1]:
        raise ValueError(f"slice_bounds {slice_bounds} must be valid and within [0, {kernel.shape[-1]}]")
      kernel = kernel[..., begin:end]

    kernel = self._maybe_two_stage_all_gather(kernel)
    if kernel_all_gather_fn is not None:
      kernel = kernel_all_gather_fn(kernel)
    elif not _initializing and self.shard_mode != ShardMode.EXPLICIT:
      kernel = route_dense_weight_grad(kernel, self.kernel_axes)

    # out_sharding should be None for auto mesh axis
    if self.shard_mode != ShardMode.EXPLICIT:
      out_sharding = None

    contract_ind = tuple(range(0, len(self.axis)))
    native_fp8_compute = isinstance(self.quant, quantizations.ServeFp8WeightQuantization)
    if self.gathered_kernel_axes is not None and use_gathered_kernel:
      output = self._dot_general_gathering_kernel_once(
          inputs, kernel, kernel_scale, norm_axis, contract_ind, slice_bounds
      )
    else:
      quant_dot_general = self.quant_dot_general if slice_bounds is None else None
      # The auto-axes region only buys anything where XLA refuses to fold the
      # transpose away, and it has to own the whole dot to do it -- so it is off
      # under auto sharding and under any quantized path. `self.quant` only covers
      # AQT; weight-only fp8 leaves it None and is identified by the scale instead.
      weight_grad_in_kernel_order = (
          self.weight_grad_in_kernel_order
          and self.shard_mode == ShardMode.EXPLICIT
          and self.quant is None
          and quant_dot_general is None
          and kernel_scale is None
          and not is_fp8_dtype(getattr(kernel, "dtype", None))
      )
      output = _compute_dot_general_nnx(
          inputs,
          kernel,
          norm_axis,
          contract_ind,
          self.matmul_precision,
          quant_dot_general,
          _initializing,
          out_sharding,
          kernel_scale=kernel_scale,
          compute_dtype=self.dtype,
          native_fp8_compute=native_fp8_compute,
          scale_block_size=self.block_size,
          act_calibration_method=self.quant.act_calibration_method if native_fp8_compute else "absmax",
          weight_grad_in_kernel_order=weight_grad_in_kernel_order,
          fp8_fake_quant=native_fp8_compute and self.quant.fake_quant,
      )

    if self.bias is not None:
      bias = jnp.asarray(self.bias[...], self.dtype)
      if slice_bounds is not None:
        begin, end = slice_bounds
        bias = bias[..., begin:end]
      bias = _align_bias_with_output(bias, output, self.shard_mode, self.debug_sharding)
      output += bias
    return output

  def requantize_blockwise_to_per_channel(self) -> bool:
    """Converts a block-wise FP8 kernel and scale in-place to per-output-channel FP8."""
    # Only layers that run native_fp8_dot_general (ServeFp8WeightQuantization) benefit; dequantize-only FP8 layers
    # (quant=None) keep their block-wise precision.
    if (
        self.kernel_scale is None
        or not isinstance(self.quant, quantizations.ServeFp8WeightQuantization)
        or quantizations.in_serve_mode(self.quant)
        or len(self.axis) != 1
    ):
      return False
    kernel = _extract_param_value(self.kernel)
    kernel_scale = _extract_param_value(self.kernel_scale)
    if not is_fp8_dtype(getattr(kernel, "dtype", None)):
      return False
    # A scanned (stacked) kernel has an extra leading layer axis; the contraction axis 0 would then be wrong.
    if kernel.ndim != len(self.in_features_shape) + len(self.out_features_shape):
      return False
    if quantizations.resolve_fp8_scale_scheme(kernel.shape, kernel_scale.shape, 0) != "block_wise":
      return False
    q_kernel, per_channel_scale = quantizations.requantize_blockwise_fp8_to_per_channel(
        kernel, kernel_scale, contract_axis=0
    )
    padded_kernel_axes = self.kernel_axes + (None,) * (len(kernel.shape) - len(self.kernel_axes))
    resolved_scale_axes = tuple(
        ax if s_dim > 1 else None for ax, s_dim in zip(padded_kernel_axes, per_channel_scale.shape)
    )
    # The new `nnx.Param` sharding below is only metadata: also place the arrays. Keep the kernel's
    # sharding, and shard every non-contracted scale axis like the matching kernel axis (the old
    # block-wise scale may have been sharded along the contracted axis, which is now 1).
    kernel_sharding = getattr(kernel, "sharding", None)
    if isinstance(kernel_sharding, NamedSharding):
      kernel_spec = tuple(kernel_sharding.spec) + (None,) * (kernel.ndim - len(kernel_sharding.spec))
      scale_spec = PartitionSpec(*(p if s_dim > 1 else None for p, s_dim in zip(kernel_spec, per_channel_scale.shape)))
      q_kernel = jax.device_put(q_kernel, kernel_sharding)
      per_channel_scale = jax.device_put(per_channel_scale, NamedSharding(kernel_sharding.mesh, scale_spec))
    self.kernel[...] = q_kernel
    self.scale_axes = resolved_scale_axes
    self.kernel_scale = nnx.Param(per_channel_scale, sharding=resolved_scale_axes)
    self.block_size = None
    return True


def _extract_param_value(param):
  """Extracts the underlying array value from an nnx.Param or State wrapper."""
  if hasattr(param, "get_value"):
    val = param.get_value()
  elif isinstance(param, (dict, nnx.State)) and "value" in param:
    val = param["value"]
  else:
    val = getattr(param, "value", param)
  if hasattr(val, "value"):
    val = val.value
  return val


def maybe_quantize_shared_fp8_activations(inputs: Any, modules: Sequence[Any]):
  """Pre-quantizes `inputs` once into a `qwix.QArray` if all sibling `DenseGeneral`
  modules use `ServeFp8WeightQuantization` with identical activation quantization settings.
  """
  if len(modules) < 2 or isinstance(inputs, quantizations.qwix.QArray):
    return inputs

  shared_config = None
  for m in modules:
    if (
        not isinstance(m, DenseGeneral)
        or not isinstance(m.quant, quantizations.ServeFp8WeightQuantization)
        or quantizations.in_serve_mode(m.quant)
        or m.kernel_scale is None
        or len(m.axis) != 1
    ):
      return inputs
    kernel = _extract_param_value(m.kernel)
    kernel_scale = _extract_param_value(m.kernel_scale)
    if not is_fp8_dtype(getattr(kernel, "dtype", None)):
      return inputs
    norm_axis = normalize_axes(m.axis, inputs.ndim)
    lhs_axis = norm_axis[0]
    rhs_axis = 0
    scheme = quantizations.resolve_fp8_scale_scheme(kernel.shape, kernel_scale.shape, rhs_axis)
    calib = m.quant.act_calibration_method
    if quantizations.is_no_act_quantization(calib):
      # W8A16: nothing to pre-quantize (block-wise scales are rejected in native_fp8_dot_general).
      return inputs
    if quantizations.is_static_calibration(calib) or scheme in ("per_tensor", "per_channel"):
      eff_scheme = "per_channel"
      rhs_block_size = None
    else:
      eff_scheme = "block_wise"
      rhs_block_size = m.block_size[rhs_axis] if isinstance(m.block_size, (list, tuple)) else m.block_size
      if rhs_block_size is None:
        rhs_block_size = kernel.shape[rhs_axis] // kernel_scale.shape[rhs_axis]
    cfg_key = (lhs_axis, eff_scheme, rhs_block_size, m.dtype, calib)
    if shared_config is None:
      shared_config = cfg_key
    elif shared_config != cfg_key:
      return inputs

  lhs_axis, eff_scheme, rhs_block_size, compute_dtype, calib = shared_config
  return quantizations.quantize_fp8_activations(
      inputs,
      lhs_axis=lhs_axis,
      scheme=eff_scheme,
      rhs_block_size=rhs_block_size,
      compute_dtype=compute_dtype,
      act_calibration_method=calib,
  )


def requantize_model_dense_fp8_to_per_channel(model: nnx.Module) -> int:
  """Converts all block-wise FP8 `DenseGeneral` layers in `model` to per-channel FP8."""
  count = 0
  for _, node in nnx.iter_graph(model):
    if isinstance(node, DenseGeneral) and node.requantize_blockwise_to_per_channel():
      count += 1
  return count


class Dropout(nnx.Dropout):
  """Forked nnx.Dropout that is easier to use with bridge"""

  def __init__(  # pylint: disable=super-init-not-called
      self,
      rate: float,
      *,
      broadcast_dims: Sequence[int] = (),
      deterministic: bool = False,
      rng_collection: str = "dropout",
      rngs: nnx.Rngs | None = None,
  ):
    self.rate = rate
    self.broadcast_dims = broadcast_dims
    self.deterministic = deterministic
    self.rng_collection = rng_collection

    if not isinstance(rngs, nnx.Rngs):
      raise TypeError(f"rngs must be a Rngs, RngStream or None, but got {type(rngs)}.")

    # fork() advances the caller's streams, so fork even at rate 0: skipping it would
    # shift every later draw and change parameter initialization.
    forked = rngs.fork() if hasattr(type(rngs), "fork") else rngs

    # nnx.Dropout returns its input before touching self.rngs at rate 0, so keeping the
    # fork would only add dead RNG state to the model.
    self.rngs = forked if rate > 0.0 else nnx.data(None)


class MlpBlock(nnx.Module):
  """Transformer MLP / feed-forward block."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      in_features: int,
      intermediate_dim: int = 2048,
      activations: Sequence[str | Callable[..., Any]] = ("relu",),
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "truncated_normal"),
      intermediate_dropout_rate: float = 0.1,
      dtype: Any = jnp.float32,
      weight_dtype: Any = jnp.float32,
      use_bias: bool = False,
      use_pre_norm: bool = False,
      quant: None | Quant = None,
      model_mode: None | str = None,
      *,
      rngs: nnx.Rngs,
      activations_limit: float | None = None,
      act_quant_fn: Callable[[Array], Array] | None = None,
  ) -> None:
    """A MlpBlock module.

    Args:
      config: Config object containing model parameters.
      mesh: Mesh object of device and physical axes information
      in_features: Number of input features.
      intermediate_dim: Shared dimension of hidden layers.
      activations: Type of activations for each layer.  Each element is either
        'linear', a string function name in flax.linen, or a function.
      kernel_init: Kernel function, passed to the dense layers.
      deterministic: Whether the dropout layers should be deterministic.
      intermediate_dropout_rate: Dropout rate used after the intermediate layers.
      dtype: computation data type for the dense layer.
      weight_dtype: weight data type for the dense layer.
      use_bias: whether to add bias in all feedforward layers.
      use_pre_norm: whether to add pre layer norm in mlp layers.
      quant: Optional quantization config, no quantization if None.
      out_sharding: Named sharding of outputs
      activations_limit: If set, DeepSeek SwiGLU clamp on the pre-activations of a 2-activation GLU:
        the gate (index 0) is clipped above at the limit, the linear branch (index 1) to [-limit, limit].
      act_quant_fn: If set, applied to the inputs of the up projections and of the down projection (activation
        quantize -> dequantize round trip of a quantized-GEMM model).
    """
    if activations_limit is not None and len(activations) != 2:
      raise ValueError(f"activations_limit requires a 2-activation GLU, got activations={activations}.")
    self.activations_limit = activations_limit
    self.act_quant_fn = act_quant_fn
    if is_module_unquantized(config, "mlp"):
      weight_dtype = get_weight_dtype(config, "mlp")
      quant = get_quant(config, "mlp", quant)
    self.config = config
    self.mesh = mesh
    self.in_features = in_features
    self.intermediate_dim = intermediate_dim
    self.activations = activations
    self.kernel_init = kernel_init
    self.intermediate_dropout_rate = intermediate_dropout_rate
    self.dtype = dtype
    self.weight_dtype = weight_dtype
    self.use_bias = use_bias
    self.use_pre_norm = use_pre_norm
    self.quant = quant
    self.model_mode = model_mode

    if self.use_pre_norm:
      self.mlp_layer_norm = self.get_norm_layer(num_features=in_features)(
          dtype=config.dtype,
          weight_dtype=config.weight_dtype,
          kernel_axes=("norm",),
          epsilon=config.normalization_layer_epsilon,
          rngs=rngs,
      )
    else:
      self.mlp_layer_norm = None

    if self.model_mode == MODEL_MODE_PREFILL:
      self.intermediate_logical = ("activation_batch", "prefill_activation_length", "activation_mlp")
    else:
      self.intermediate_logical = ("activation_batch", "activation_length", "activation_mlp")

    # The caller resolves `weight_dtype` for its own module name (e.g. "shared_expert"); an unquantized MLP must not
    # get the "mlp" FP8 weight config back, which would re-enable FP8 kernels and `kernel_scale` leaves.
    weight_quant = quantizations.get_weight_quant_config(config, "mlp") if is_fp8_dtype(weight_dtype) else None
    block_size = weight_quant.block_size if weight_quant is not None else getattr(config, "weight_block_size", None)
    self._use_fused_wi = bool(config.fused_mlp)

    if self._use_fused_wi:
      self.wi = DenseGeneral(
          in_features_shape=in_features,
          out_features_shape=(len(self.activations), self.intermediate_dim),
          dtype=self.dtype,
          weight_dtype=self.weight_dtype,
          kernel_init=self.kernel_init,
          kernel_axes=("embed", None, "mlp"),
          quant=self.quant,
          use_bias=self.use_bias,
          shard_mode=self.config.shard_mode,
          weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
          matmul_precision=self.config.matmul_precision,
          mesh=self.mesh,
          use_two_stage_all_gather=self.config.dense_fsdp_use_two_stage_all_gather,
          debug_sharding=self.config.debug_sharding,
          block_size=block_size,
          weight_quant=weight_quant,
          rngs=rngs,
      )
    else:
      for idx in range(len(self.activations)):
        dense_name = "wi" if len(self.activations) == 1 else f"wi_{idx}"
        module = DenseGeneral(
            in_features_shape=in_features,
            out_features_shape=self.intermediate_dim,
            dtype=self.dtype,
            weight_dtype=self.weight_dtype,
            kernel_init=self.kernel_init,
            kernel_axes=("embed", "mlp"),
            quant=self.quant,
            use_bias=self.use_bias,
            shard_mode=self.config.shard_mode,
            weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
            matmul_precision=self.config.matmul_precision,
            mesh=self.mesh,
            use_two_stage_all_gather=self.config.dense_fsdp_use_two_stage_all_gather,
            debug_sharding=self.config.debug_sharding,
            block_size=block_size,
            weight_quant=weight_quant,
            rngs=rngs,
        )
        setattr(self, dense_name, module)
    self.dropout = Dropout(rate=self.intermediate_dropout_rate, broadcast_dims=(-2,), rngs=rngs)
    self.wo = DenseGeneral(
        in_features_shape=self.intermediate_dim,
        out_features_shape=in_features,
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        kernel_init=self.kernel_init,
        kernel_axes=("mlp", "embed"),
        quant=self.quant,
        use_bias=self.use_bias,
        shard_mode=self.config.shard_mode,
        weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
        matmul_precision=self.config.matmul_precision,
        mesh=self.mesh,
        use_two_stage_all_gather=self.config.dense_fsdp_use_two_stage_all_gather,
        debug_sharding=self.config.debug_sharding,
        block_size=block_size,
        weight_quant=weight_quant,
        rngs=rngs,
    )

    self._maybe_shard_with_logical = functools.partial(
        maybe_shard_with_logical,
        mesh=mesh,
        shard_mode=config.shard_mode,
        debug_sharding=config.debug_sharding,
    )

  def get_norm_layer(self, num_features: int):
    """get normalization layer."""
    if self.config.decoder_block in (
        DecoderBlockType.DEFAULT,
        DecoderBlockType.LLAMA2,
        DecoderBlockType.MISTRAL,
        DecoderBlockType.MIXTRAL,
        DecoderBlockType.GEMMA,
        DecoderBlockType.GEMMA2,
        DecoderBlockType.GEMMA3,
        DecoderBlockType.QWEN3,
        DecoderBlockType.DEEPSEEK,
        DecoderBlockType.GLM5,
        DecoderBlockType.LLAMA4,
        DecoderBlockType.OLMO3,
        DecoderBlockType.ENVY,
        DecoderBlockType.MUIR,
    ):
      return functools.partial(normalizations.RMSNorm, num_features=num_features)
    elif self.config.decoder_block == DecoderBlockType.GPT3:
      from maxtext.models import gpt3  # pylint: disable=import-outside-toplevel

      return functools.partial(
          gpt3.Gpt3LayerNorm, num_features=num_features, reductions_in_fp32=False, use_bias=self.use_bias
      )
    else:
      raise ValueError(f"Incorrect decoder_block name {self.config.decoder_block.value=}")

  def _clip_glu_input(self, idx: int, x: Array) -> Array:
    if self.activations_limit is None:
      return x
    if idx == 0:
      return jnp.clip(x, max=self.activations_limit)
    return jnp.clip(x, min=-self.activations_limit, max=self.activations_limit)

  def __call__(
      self,
      inputs,
      decode: bool = False,
      deterministic: bool = False,
      intermediate_sharding: NamedSharding | None = None,
      out_sharding: NamedSharding | None = None,
  ):
    """Applies Transformer MlpBlock module."""
    cfg = self.config

    if self.mlp_layer_norm is not None:
      inputs = self.mlp_layer_norm(inputs)
    if self.act_quant_fn is not None:
      inputs = self.act_quant_fn(inputs)

    # Iterate over specified MLP input activation functions.
    # e.g. ('relu',) or ('gelu', 'linear') for gated-gelu.
    activations = []
    is_situ_glu = tuple(self.activations) == ("situ_gate", "situ_linear")
    # Batch split constrains the intermediate activations to the caller's (per-microbatch) pspec.
    use_caller_pspec = intermediate_sharding is not None and getattr(cfg, "enable_batch_split", False)
    if self._use_fused_wi:
      wi_out_sharding = intermediate_sharding
      if wi_out_sharding is not None and len(wi_out_sharding.spec) == len(self.intermediate_logical):
        spec = tuple(wi_out_sharding.spec)
        fused_spec = PartitionSpec(*(spec[:2] + (None,) + spec[2:]))
        wi_out_sharding = NamedSharding(wi_out_sharding.mesh, fused_spec, memory_kind=wi_out_sharding.memory_kind)
      x = self.wi(inputs, out_sharding=wi_out_sharding)

      # Enforce fused activations don't shard on num_activations axis
      if use_caller_pspec:
        ispec = tuple(intermediate_sharding.spec)
        fused_pspec = PartitionSpec(*(ispec[:2] + (None,) + ispec[2:]))
        x = maybe_shard_with_pspec(x, fused_pspec, self.mesh, cfg.shard_mode, debug_sharding=cfg.debug_sharding)
      else:
        fused_intermediate_logical = self.intermediate_logical[:2] + (None,) + self.intermediate_logical[2:]
        x = self._maybe_shard_with_logical(x, fused_intermediate_logical)

      x = checkpoint_name(x, "mlpwi")
      for idx, act_fn in enumerate(self.activations):
        y = x[:, :, idx, ...]
        if cfg.activations_in_float32:
          y = y.astype(jnp.float32)
        y = self._clip_glu_input(idx, y)
        activations.append(y if is_situ_glu else _convert_to_activation_function(act_fn)(y))
    else:
      dense_modules = [
          getattr(self, "wi" if len(self.activations) == 1 else f"wi_{idx}") for idx in range(len(self.activations))
      ]
      shared_inputs = maybe_quantize_shared_fp8_activations(inputs, dense_modules)
      for idx, (act_fn, module) in enumerate(zip(self.activations, dense_modules)):
        dense_name = "wi" if len(self.activations) == 1 else f"wi_{idx}"
        x = module(shared_inputs, out_sharding=intermediate_sharding)
        x = checkpoint_name(x, "mlp" + dense_name)
        if cfg.activations_in_float32:
          x = x.astype(jnp.float32)
        x = self._clip_glu_input(idx, x)
        activations.append(x if is_situ_glu else _convert_to_activation_function(act_fn)(x))

    if is_situ_glu:
      # SiTU GLU: compute gate * up in fp32 and round once, matching HF `SituAndMul`.
      x = situ_and_mul(activations[0], activations[1], dtype=self.dtype)
    else:
      # Take elementwise product of above intermediate activations.
      x = functools.reduce(operator.mul, activations).astype(self.dtype)
    # Apply dropout and final dense output projection.
    x = self.dropout(x, deterministic=deterministic)  # Broadcast along length.
    if use_caller_pspec:
      x = maybe_shard_with_pspec(
          x, intermediate_sharding.spec, self.mesh, cfg.shard_mode, debug_sharding=cfg.debug_sharding
      )
    else:
      x = self._maybe_shard_with_logical(x, self.intermediate_logical)
    if self.act_quant_fn is not None:
      x = self.act_quant_fn(x)
    output = self.wo(x, out_sharding=out_sharding)

    output = checkpoint_name(output, "mlpwo")
    return output

  @property
  def uses_fused_wi(self) -> bool:
    """Whether this block runs one fused `wi` (built with `fused_mlp`, or fused in place by `fuse_wi_weights`).

    Use this rather than `config.fused_mlp`, which stays False after an in-place fusion removed `wi_0`/`wi_1`.
    """
    return self._use_fused_wi

  def fuse_wi_weights(self) -> bool:
    """Fuses separate `wi_0`, `wi_1`, ... `DenseGeneral` layers in-place into `self.wi`.

    Leaves the module unchanged (returns False) unless every branch is an unscanned 2D kernel without a stateful
    quantizer (AQT / Qwix train or convert state) and all branches have the same `kernel_scale` and `bias` layout.
    """
    if self._use_fused_wi or len(self.activations) <= 1:
      return False
    modules = [getattr(self, f"wi_{idx}", None) for idx in range(len(self.activations))]
    if any(m is None or quantizations.in_serve_mode(m.quant) or m.quant_dot_general is not None for m in modules):
      return False
    kernels = [_extract_param_value(m.kernel) for m in modules]
    # A scanned (stacked) kernel has an extra layer axis, so the branch axis would land in the wrong place.
    if any(k.ndim != 2 for k in kernels) or len({k.shape for k in kernels}) != 1:
      return False
    scales = [None if m.kernel_scale is None else _extract_param_value(m.kernel_scale) for m in modules]
    biases = [None if m.bias is None else _extract_param_value(m.bias) for m in modules]
    for leaves in (scales, biases):
      if any(x is None for x in leaves):
        if not all(x is None for x in leaves):
          return False
      elif len({x.shape for x in leaves}) != 1:
        return False

    fused_kernel = stack_mlp_wi_leaves(kernels, is_scale=False)
    fused_scale = None if scales[0] is None else stack_mlp_wi_leaves(scales, is_scale=True)
    fused_bias = None if biases[0] is None else stack_mlp_wi_leaves(biases, is_scale=False)

    # Rebuild `wi` from the branches' own settings, without `weight_quant`: it would reset the dtype and a
    # `block_size` that was cleared after loading (e.g. by `requantize_model_dense_fp8_to_per_channel`).
    block_size = modules[0].block_size
    self.wi = DenseGeneral(
        in_features_shape=self.in_features,
        out_features_shape=(len(self.activations), self.intermediate_dim),
        dtype=self.dtype,
        weight_dtype=modules[0].weight_dtype,
        kernel_init=lambda *args, **kwargs: fused_kernel,
        kernel_axes=("embed", None, "mlp"),
        quant=modules[0].quant,
        use_bias=fused_bias is not None,
        shard_mode=self.config.shard_mode,
        weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
        matmul_precision=self.config.matmul_precision,
        mesh=self.mesh,
        use_two_stage_all_gather=self.config.dense_fsdp_use_two_stage_all_gather,
        debug_sharding=self.config.debug_sharding,
        has_scale=fused_scale is not None,
        scale_dtype=fused_scale.dtype if fused_scale is not None else jnp.float32,
        block_size=block_size,
        scale_shape=fused_scale.shape if fused_scale is not None else None,
        kernel_scale_init=(lambda *args, **kwargs: fused_scale) if fused_scale is not None else None,
        rngs=nnx.Rngs(params=0),
    )
    self.wi.kernel = nnx.Param(fused_kernel, sharding=self.wi.kernel_axes)
    if fused_scale is not None:
      padded_kernel_axes = self.wi.kernel_axes + (None,) * (len(fused_kernel.shape) - len(self.wi.kernel_axes))
      resolved_scale_axes = tuple(ax if s_dim > 1 else None for ax, s_dim in zip(padded_kernel_axes, fused_scale.shape))
      self.wi.scale_axes = resolved_scale_axes
      self.wi.kernel_scale = nnx.Param(fused_scale, sharding=resolved_scale_axes)
    if fused_bias is not None:
      bias_axes = self.wi.kernel_axes[-len(self.wi.out_features_shape) :]
      self.wi.bias = nnx.Param(fused_bias, sharding=bias_axes)

    for idx in range(len(self.activations)):
      delattr(self, f"wi_{idx}")
    self._use_fused_wi = True
    return True


def stack_mlp_wi_leaves(leaves: Sequence[Any], is_scale: bool) -> Any:
  """Stacks the per-branch leaves of an unscanned `MlpBlock`'s `wi_0`, `wi_1`, ... into its fused `wi` layout.

  Kernels `(K, N)` -> `(K, B, N)`, biases `(N,)` -> `(B, N)` and block-wise scales `(K/b, N/b)` -> `(K/b, B, N/b)`
  stack on axis -2. A per-tensor `()` scale becomes `(1, B, 1)` and a 1D `(N,)` scale `(1, B, N)`, so each branch
  keeps its own scale (one shared scalar would rescale the branch with the smaller scale). Shared by
  `MlpBlock.fuse_wi_weights` and the WeightConverter's `fuse_mlp` ops so both emit the same shapes.
  """
  num_branches = len(leaves)
  if is_scale and leaves[0].ndim == 0:
    return jnp.stack(leaves).reshape(1, num_branches, 1)
  if is_scale and leaves[0].ndim == 1:
    return jnp.stack(leaves)[None]
  return jnp.stack(leaves, axis=-2)


def fuse_model_mlp_wi(model: nnx.Module) -> int:
  """Fuses separate `wi_0`/`wi_1` projections into `wi` across all `MlpBlock`s in `model`."""
  count = 0
  for _, node in nnx.iter_graph(model):
    if isinstance(node, MlpBlock) and node.fuse_wi_weights():
      count += 1
  return count


class DeepSeekV4GroupedLinear(nnx.Module):
  """Block-diagonal grouped linear used by the grouped output projection in DeepSeek-V4.

  The core attention's stacked output is `num_attention_heads * head_dim`-dim,
  which is extremely large. A direct projection would dominate the per-token cost.
  This module splits the heads into `g` groups, projecting each independently
  to a smaller intermediate dimension, which are later mixed.
  """

  def __init__(
      self,
      in_features_per_group: int,
      out_features: int,
      n_groups: int,
      weight_dtype: DType = jnp.float32,
      dtype: DType = jnp.float32,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes: tuple[None | str, ...] = ("groups", "embed", "mlp"),
      matmul_precision: str = "default",
      parameter_memory_host_offload: bool = False,
      *,
      rngs: nnx.Rngs,
  ):
    """Initializes the DeepSeekV4GroupedLinear module.

    Args:
      in_features_per_group: The size of the input dimension for each group.
      out_features: The total output dimension across all groups. Must be divisible by n_groups.
      n_groups: The number of independent groups to split the projection into.
      weight_dtype: the dtype of the weights (default: float32).
      dtype: the dtype of the computation (default: float32).
      kernel_init: initializer function for the weight matrix.
      kernel_axes: logical axes for partitioning the kernel.
      matmul_precision: Precision for matrix multiplication.
      parameter_memory_host_offload: Determines whether to offload params to host
      rngs: RNG state for initialization in nnx.
    """
    if out_features % n_groups != 0:
      raise ValueError(f"out_features ({out_features}) must be divisible by n_groups ({n_groups})")

    self.in_features_per_group = in_features_per_group
    self.out_features = out_features
    self.n_groups = n_groups
    self.out_features_per_group = out_features // n_groups

    self.weight_dtype = weight_dtype
    self.dtype = dtype
    self.kernel_init = kernel_init
    self.kernel_axes = kernel_axes
    self.matmul_precision = matmul_precision
    self.parameter_memory_host_offload = parameter_memory_host_offload

    # Kernel shape splits the projection up into a batched representation
    kernel_shape = (self.n_groups, self.in_features_per_group, self.out_features_per_group)

    # NdInitializer takes tuple positions to calculate fan_in / fan_out.
    # Axis 1 represents the inner contracting dimension (fan_in).
    # Axis 2 represents the output features dimension (fan_out).
    kernel_in_axis = (1,)
    kernel_out_axis = (2,)

    self.kernel = nnx.Param(
        self.kernel_init(
            rngs.params(),
            kernel_shape,
            self.weight_dtype,
            kernel_in_axis,
            kernel_out_axis,
        ),
        sharding=self.kernel_axes,
    )

  def __call__(self, inputs: Array) -> Array:
    """Applies a batched grouped linear transformation to the inputs.

    Args:
      inputs: The nd-array to be transformed. Expected shape is `[..., n_groups, in_features_per_group]`.

    Returns:
      The transformed input of shape `[..., n_groups, out_features_per_group]`.
      When later flattened across the last two dims, this results in `out_features`.
    """
    inputs = jnp.asarray(inputs, self.dtype)

    kernel = self.kernel[...]
    if self.parameter_memory_host_offload:
      max_logging.log("linear.py: Moving parameter grouped_linear kernel to device")
      kernel = jax.device_put(kernel, max_utils.device_space())
    kernel = jnp.asarray(kernel, self.dtype)
    kernel = route_dense_weight_grad(kernel, self.kernel_axes)

    # Perform a batched matrix multiplication using einsum with explicit precision.
    # We use jnp.einsum instead of explicitly flattening and using lax.dot_general
    # to make the group-wise broadcast highly readable and natively batched.
    #
    # Notation breakdown:
    #   ... : Any leading batch/sequence dimensions (e.g., [Batch, SeqLen]).
    #   g   : The n_groups dimension.
    #   i   : The in_features_per_group dimension (the contracting dimension).
    #   o   : The out_features_per_group dimension.
    #
    # Input shape:  [..., g, i]
    # Kernel shape: [g, i, o]
    # Output shape: [..., g, o]
    output = jnp.einsum("...gi,gio->...go", inputs, kernel, precision=lax.Precision(self.matmul_precision))

    return output
