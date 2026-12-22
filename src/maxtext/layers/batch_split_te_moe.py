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

"""TransformerEngine 3.1 NCCL-EP MoE backend for batch-split pipelining.

Implements the six batch-split MoE stages (`route`, `dispatch`, `experts`,
`combine`, `combine_bwd`, `dispatch_bwd`) on top of public TransformerEngine
JAX APIs (`tex.ep_prepare_and_dispatch_fwd`, `tex.ep_combine_{fwd,bwd}`,
`tex.ep_dispatch_bwd`, `te.jax.router.fused_topk_with_score_function`,
`tex.grouped_quantize`, `tex.grouped_requantize`, `tex.grouped_gemm`, and
optional cuDNN `tex.grouped_gemm_{glu,dglu}`) so `enable_batch_split=True`
overlaps NCCL-EP communication with MLA attention, shared experts, and
grouped FFN compute across microbatches.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import math
import os
from typing import Any
import warnings

import jax
from jax import ad_checkpoint as adc
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from maxtext.common import common_types as ctypes
from maxtext.common.common_types import ShardMode
from maxtext.layers import quantizations
from maxtext.utils import max_utils
from maxtext.utils import sharding as max_sharding

_ALIGN_SIZE = 128
_CUDNN_JAX_ALIGN_SIZE = 256
_REQUIRED_TEX_ATTRS = (
    "EpLayerConfig",
    "ep_prepare_and_dispatch_fwd",
    "ep_combine_fwd",
    "ep_combine_bwd",
    "ep_dispatch_bwd",
    "grouped_quantize",
    "grouped_gemm",
)
_NONDETERMINISTIC_REMAT_WARNED = False


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TeRouteIn:
  """Output of `route` consumed by `dispatch` and `dispatch_bwd`.

  `topk_weights` is the sole inexact leaf so `_split_inexact` separates
  differentiable router weights from integer indices and counts cleanly.
  """

  topk_weights: jax.Array
  topk_idx: jax.Array
  expert_counts: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TeRouteRes:
  """Compact per-microbatch routing residual stored across forward->backward."""

  recv_topk_weights: jax.Array
  token_counts: jax.Array
  handle_mem: Any


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TeRouteAg:
  """Dispatched routing state carried across batch-split microbatch boundaries.

  `recv_topk_weights` is the sole inexact leaf so `_split_inexact` passes only
  `d_recv_topk_weights` into `dispatch_bwd`.
  """

  recv_topk_weights: jax.Array
  token_counts: jax.Array
  handle_mem: Any
  total_recv_tokens: jax.Array
  recv_capacity: jax.Array
  expert_counts: jax.Array | None = None


def check_te_moe_batch_split_supported() -> str | None:
  """Returns None if required public TE 3.1 EP/MoE APIs exist, else a reason."""
  try:
    from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel
    from transformer_engine.jax import moe as te_moe  # pylint: disable=import-outside-toplevel
    from transformer_engine.jax import quantize as te_quantize  # pylint: disable=import-outside-toplevel
    from transformer_engine.jax import router as te_router  # pylint: disable=import-outside-toplevel
    from transformer_engine.jax import sharding as te_sharding  # pylint: disable=import-outside-toplevel
  except ImportError as exc:
    return f"TransformerEngine JAX EP/MoE support is not installed ({exc})"

  missing = [name for name in _REQUIRED_TEX_ATTRS if not hasattr(tex, name)]
  if not hasattr(te_router, "fused_topk_with_score_function"):
    missing.append("router.fused_topk_with_score_function")
  if not hasattr(te_moe, "get_moe_recv_capacity_per_rank"):
    missing.append("moe.get_moe_recv_capacity_per_rank")
  for name in ("MeshResource", "global_shard_guard"):
    if not hasattr(te_sharding, name):
      missing.append(f"sharding.{name}")
  for name in ("QuantizerFactory", "ScalingMode", "TensorUsage"):
    if not hasattr(te_quantize, name):
      missing.append(f"quantize.{name}")
  if missing:
    return "TransformerEngine lacks required batch-split TE MoE symbols: " + ", ".join(missing)
  return None


def extract_route_residual(route_ag: TeRouteAg) -> TeRouteRes:
  """Extracts the minimal routing residual carried into backward."""
  return TeRouteRes(
      recv_topk_weights=route_ag.recv_topk_weights,
      token_counts=route_ag.token_counts,
      handle_mem=route_ag.handle_mem,
  )


def rebuild_route_ag(route_in: TeRouteIn, route_res: TeRouteRes) -> TeRouteAg:
  """Reconstructs `TeRouteAg` in backward with matching treedef/avals/shardings."""
  # Slicing token_counts[:, :1] preserves exact leading sharding under EXPLICIT.
  total_recv_placeholder = jnp.zeros_like(route_res.token_counts[:, :1], dtype=jnp.int32)
  recv_cap_placeholder = jnp.zeros((), dtype=jnp.int32)
  return TeRouteAg(
      recv_topk_weights=route_res.recv_topk_weights,
      token_counts=route_res.token_counts,
      handle_mem=route_res.handle_mem,
      total_recv_tokens=total_recv_placeholder,
      recv_capacity=recv_cap_placeholder,
      expert_counts=route_in.expert_counts,
  )


# =============================================================================
# Mesh / Sharding / Explicit-mode helpers
# =============================================================================


def _normalize_axes(axis: str | tuple[str, ...] | None) -> tuple[str, ...]:
  if axis is None:
    return ()
  if isinstance(axis, str):
    return (axis,)
  return tuple(a for a in axis if a is not None)


def _explicit_mesh_axes(mesh: Mesh) -> tuple[str, ...]:
  axis_types = getattr(mesh, "axis_types", ())
  if not axis_types:
    return ()
  return tuple(name for name, ax_type in zip(mesh.axis_names, axis_types) if ax_type == AxisType.Explicit)


def _ep_layout(m):
  """Resolves physical EP/DP/FSDP axes and compound batch PartitionSpecs."""
  from transformer_engine.jax.sharding import MeshResource  # pylint: disable=import-outside-toplevel

  mesh = m.mesh
  ep_axis = m._expert_parallelism_name  # pylint: disable=protected-access
  ep_axes = _normalize_axes(ep_axis)
  if not ep_axes or any(ax not in mesh.shape for ax in ep_axes):
    raise ValueError(f"TE MoE expert axis {ep_axis!r} is missing from mesh {mesh.shape}.")

  dp_resource = "data" if ("data" in mesh.shape and "data" not in ep_axes) else None
  fsdp_resource = "fsdp" if ("fsdp" in mesh.shape and "fsdp" not in ep_axes) else None
  outer_axes = tuple(ax for ax in (dp_resource, fsdp_resource) if ax is not None)
  # Keep EP innermost in the compound leading axis so NCCL EP comms stay within
  # each data/FSDP replica, dropping size-1 axes to match logical_to_mesh_axes
  # under ShardMode.EXPLICIT (and JAX's PartitionSpec canonicalization).
  active_batch_axes = tuple(ax for ax in (*outer_axes, *ep_axes) if mesh.shape.get(ax, 1) > 1)
  if len(active_batch_axes) > 1:
    batch_pspec_axis: Any = active_batch_axes
  elif len(active_batch_axes) == 1:
    batch_pspec_axis = active_batch_axes[0]
  else:
    batch_pspec_axis = None
  active_ep_axes = tuple(ax for ax in ep_axes if mesh.shape.get(ax, 1) > 1)
  if len(active_ep_axes) > 1:
    ep_spec_axis: Any = active_ep_axes
  elif len(active_ep_axes) == 1:
    ep_spec_axis = active_ep_axes[0]
  else:
    ep_spec_axis = None
  ep_size = math.prod(mesh.shape[ax] for ax in ep_axes)
  dp_size = math.prod(mesh.shape[ax] for ax in outer_axes) if outer_axes else 1
  fsdp_size = mesh.shape[fsdp_resource] if fsdp_resource is not None else 1
  data_size = mesh.shape[dp_resource] if dp_resource is not None else 1
  mesh_resource = MeshResource(
      dp_resource=dp_resource,
      fsdp_resource=fsdp_resource,
      ep_resource=ep_axis,
  )
  return {
      "mesh": mesh,
      "ep_axis": ep_axis,
      "ep_axes": ep_axes,
      "ep_spec_axis": ep_spec_axis,
      "dp_resource": dp_resource,
      "fsdp_resource": fsdp_resource,
      "outer_axes": outer_axes,
      "batch_pspec_axis": batch_pspec_axis,
      "ep_size": ep_size,
      "dp_size": dp_size,
      "fsdp_size": fsdp_size,
      "data_size": data_size,
      "ep3_spec": P(batch_pspec_axis, None, None),
      "ep2_spec": P(batch_pspec_axis, None),
      "out_partition_spec": (batch_pspec_axis, None, None),
      "mesh_resource": mesh_resource,
  }


def _pin_sharding(x: jax.Array, mesh: Mesh, spec: P, shard_mode: ShardMode) -> jax.Array:
  target = NamedSharding(mesh, spec)
  if shard_mode == ShardMode.EXPLICIT and _explicit_mesh_axes(mesh):
    return jax.sharding.reshard(x, target)
  return jax.lax.with_sharding_constraint(x, target)


def _match_sharding(x: jax.Array, ref: jax.Array, mesh: Mesh, shard_mode: ShardMode) -> jax.Array:
  """Aligns `x` to `ref`'s explicit sharding when running under EXPLICIT mode."""
  if shard_mode == ShardMode.EXPLICIT and _explicit_mesh_axes(mesh):
    ref_sharding = getattr(jax.typeof(ref), "sharding", None)
    if ref_sharding is not None:
      return jax.sharding.reshard(x, ref_sharding)
  return x


def _call_in_auto_axes(fn, args: tuple[Any, ...], *, mesh: Mesh, out_sharding: Any):
  """Runs a plain-ShapedArray TE primitive inside `auto_axes` under EXPLICIT."""
  explicit_axes = _explicit_mesh_axes(mesh)
  if not explicit_axes:
    return fn(*args)

  def _wrapped(*call_args):
    res = fn(*call_args)
    if isinstance(out_sharding, tuple) and isinstance(res, list) and len(res) == len(out_sharding):
      return tuple(res)
    return res

  # pylint: disable-next=too-many-function-args
  return jax.sharding.auto_axes(_wrapped, out_sharding=out_sharding, axes=explicit_axes)(*args)


def _find_axis_in_spec(spec: P | None, axis_name: str | None) -> int | None:
  """Returns the dimension index where `axis_name` appears in `spec`, or None."""
  if spec is None or axis_name is None:
    return None
  partitions = getattr(spec, "partitions", spec)
  for idx, entry in enumerate(partitions):
    if entry is None:
      continue
    axes = (entry,) if isinstance(entry, str) else tuple(entry)
    if axis_name in axes:
      return idx
  return None


def _is_fsdp_inner_on_axis0(spec: P | None, mesh: Mesh, fsdp_axis: str | None) -> bool:
  """Returns True if axis 0 can be directly tiled all-gathered/psum-scattered on `fsdp_axis`."""
  if spec is None or fsdp_axis is None:
    return False
  partitions = getattr(spec, "partitions", spec)
  if not partitions or partitions[0] is None:
    return False
  ax0 = (partitions[0],) if isinstance(partitions[0], str) else tuple(partitions[0])
  if fsdp_axis not in ax0:
    return False
  idx = ax0.index(fsdp_axis)
  return all(mesh.shape.get(ax, 1) == 1 for ax in ax0[idx + 1 :])


def _resolve_logical_kernel_spec(
    kernel_axes: tuple[str | None, ...], mesh: Mesh, ep_axis: Any, fsdp_axis: str | None
) -> P:
  if max_sharding.get_logical_axis_rules():
    return max_sharding.logical_to_mesh_axes(kernel_axes, mesh)
  del fsdp_axis
  return P(ep_axis, None, None)


# =============================================================================
# Activation & cuDNN GLU selection helpers (public TE APIs only)
# =============================================================================


def _activation_fn(activation_type: str):
  """Returns the JAX activation function for `activation_type`."""
  name = str(activation_type).lower()
  if name in ("silu", "swish"):
    return jax.nn.silu
  if name == "gelu":
    return jax.nn.gelu
  if name == "gelu_approx":
    return functools.partial(jax.nn.gelu, approximate=True)
  if name == "relu":
    return jax.nn.relu
  if name == "relu2":
    return lambda x: jnp.square(jax.nn.relu(x))
  raise ValueError(f"Unsupported activation_type={activation_type!r} for batch-split TE MoE.")


def _get_min_device_compute_capability() -> int | None:
  try:
    import transformer_engine_jax  # pylint: disable=import-outside-toplevel

    return int(transformer_engine_jax.get_device_compute_capability(0))
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def _native_fc1_layout(m) -> bool:
  """Whether the FC1 weight is stored in cuDNN's native [E, 2N, K] layout (`te_moe_cudnn_native_weight_layout`)."""
  return bool(getattr(m.config, "te_moe_cudnn_native_weight_layout", False))


def _fc1_param(m):
  """The FC1 parameter: `wi` ([E, K, 2N], gate|up) or `wi_cudnn_native` ([E, 2N, K], gate/up in 32-row blocks)."""
  return m.wi_cudnn_native if _native_fc1_layout(m) else m.wi


def _should_use_cudnn_glu_fusion(
    m,
    *,
    hidden: int,
    wi_shape: tuple[int, ...],
    compute_dtype,
    num_local_experts: int,
    has_fc1_bias: bool,
    quantizer_sets: tuple[Any, Any],
) -> bool:
  """Selects cuDNN CuTeDSL grouped GEMM+GLU/dGLU when all requirements hold."""
  if getattr(m.config, "te_moe_disable_cudnn_gmm_fusion", False):
    return False
  activation_type = str(m.config.mlp_activations[0]).lower()
  if activation_type not in ("silu", "situglu"):
    return False
  if has_fc1_bias:
    return False
  native = _native_fc1_layout(m)
  k_axis, gated_axis = (2, 1) if native else (1, 2)
  if len(wi_shape) != 3 or wi_shape[k_axis] != hidden or wi_shape[gated_axis] % 64 != 0:
    return False
  if jnp.dtype(compute_dtype) not in (jnp.bfloat16, jnp.float16):
    return False
  if num_local_experts > 1024:
    return False

  from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.quantize import GroupedQuantizer, ScalingMode  # pylint: disable=import-outside-toplevel

  if not all(
      hasattr(tex, attr)
      for attr in (
          "grouped_gemm_glu",
          "grouped_gemm_dglu",
          "grouped_gemm_glu_dependencies_available",
          "pack_gated_activation_pair",
          "unpack_gated_activation_pair",
      )
  ):
    return False

  fc1_qs, fc2_qs = quantizer_sets
  qs = (fc1_qs.x, fc1_qs.kernel, fc1_qs.dgrad, fc2_qs.x, fc2_qs.kernel, fc2_qs.dgrad)
  for q in qs:
    if not isinstance(q, GroupedQuantizer):
      return False
    if q.scaling_mode != ScalingMode.MXFP8_1D_SCALING:
      return False
    if not q.q_layout.is_rowwise_colwise:
      return False
    if q.q_dtype not in (jnp.float8_e4m3fn, jnp.float8_e5m2):
      return False
  if fc1_qs.x.q_dtype != fc1_qs.kernel.q_dtype:
    return False
  if fc1_qs.dgrad.q_dtype != jnp.float8_e4m3fn:
    return False
  if fc2_qs.dgrad.q_dtype != fc2_qs.kernel.q_dtype:
    return False

  cap = _get_min_device_compute_capability()
  if cap is None or cap < 100:
    return False

  available, _ = tex.grouped_gemm_glu_dependencies_available(act_func="swiglu")
  return bool(available)


# =============================================================================
# Pure-JAX MXFP8 grouped scale swizzle & quantized FSDP weight gather helpers
# =============================================================================


def _unswizzle_mxfp8_scale(scale_inv_flat: jax.Array, padded_shape: tuple[int, int], is_colwise: bool) -> jax.Array:
  """Inverse of Blackwell 128x4 MXFP8 GEMM scale swizzle."""
  if is_colwise:
    cols, rows = padded_shape
    reshaped = scale_inv_flat.reshape(rows // 128, cols // 4, 32, 4, 4)
    unswizzled = jnp.transpose(reshaped, (0, 3, 2, 1, 4))
    return jnp.transpose(unswizzled.reshape(rows, cols))
  rows, cols = padded_shape
  reshaped = scale_inv_flat.reshape(rows // 128, cols // 4, 32, 4, 4)
  unswizzled = jnp.transpose(reshaped, (0, 3, 2, 1, 4))
  return unswizzled.reshape(rows, cols)


def _swizzle_mxfp8_scale(plain: jax.Array, padded_shape: tuple[int, int], is_colwise: bool) -> jax.Array:
  """Pads and applies Blackwell 128x4 MXFP8 GEMM scale swizzle."""
  padded = jnp.pad(plain, ((0, padded_shape[0] - plain.shape[0]), (0, padded_shape[1] - plain.shape[1])))
  if is_colwise:
    padded = jnp.transpose(padded)
    rows, cols = padded.shape
  else:
    rows, cols = padded.shape
  reshaped = padded.reshape(rows // 128, 4, 32, cols // 4, 4)
  return jnp.transpose(reshaped, (0, 3, 2, 1, 4)).reshape(-1)


def _weight_scale_shapes(tensor, matrix_shape: tuple[int, int]):
  kwargs = {
      "data_layout": tensor.data_layout,
      "is_colwise": tensor.is_colwise,
      "flatten_axis": tensor.flatten_axis - 1,
  }
  return (
      tensor.scaling_mode.get_scale_shape(matrix_shape, is_padded=True, **kwargs),
      tensor.scaling_mode.get_scale_shape(matrix_shape, is_padded=False, **kwargs),
  )


def _read_all_expert_scales(tensor, num_experts: int, padded_shape: tuple[int, int], plain_shape: tuple[int, int]):
  """Unswizzles every expert's padded scale block at once into `[E, *plain_shape]`."""
  scale_size = math.prod(padded_shape)
  blocks = tensor.scale_inv[: num_experts * scale_size].reshape(num_experts, scale_size)
  plain = jax.vmap(lambda b: _unswizzle_mxfp8_scale(b, padded_shape, tensor.is_colwise))(blocks)
  return plain[:, : plain_shape[0], : plain_shape[1]]


def _swizzle_all_expert_scales(plain: jax.Array, padded_shape: tuple[int, int], is_colwise: bool) -> jax.Array:
  """Pads and swizzles `[E, rows, cols]` per-expert scales into one flat grouped buffer."""
  return jax.vmap(lambda p: _swizzle_mxfp8_scale(p, padded_shape, is_colwise))(plain).reshape(-1)


def _rebuild_grouped_weight(tensor, data: jax.Array, scale_inv: jax.Array, original_shape: tuple[int, ...]):
  from transformer_engine.jax.quantize import GroupedScaledTensor1x  # pylint: disable=import-outside-toplevel

  return GroupedScaledTensor1x(
      data=data,
      scale_inv=scale_inv,
      amax=tensor.amax,
      first_dims=None,
      last_dims=None,
      scaling_mode=tensor.scaling_mode,
      dq_dtype=tensor.dq_dtype,
      _dq_func=tensor._dq_func,  # pylint: disable=protected-access
      is_colwise=tensor.is_colwise,
      data_layout=tensor.data_layout,
      flatten_axis=tensor.flatten_axis,
      original_shape=original_shape,
      pre_swizzled=True,
  )


def _gather_quantized_weight(tensor, fsdp_axis: str, fsdp_size: int, sharded_axis: int):
  """All-gathers an MXFP8 grouped weight across `fsdp_axis` without BF16 gather."""
  from transformer_engine.jax.quantize import GroupedScaledTensor1x, ScaledTensor2x  # pylint: disable=import-outside-toplevel

  if isinstance(tensor, ScaledTensor2x):
    return ScaledTensor2x(
        _gather_quantized_weight(tensor.rowwise_tensor, fsdp_axis, fsdp_size, sharded_axis),
        _gather_quantized_weight(tensor.colwise_tensor, fsdp_axis, fsdp_size, sharded_axis),
    )
  if not isinstance(tensor, GroupedScaledTensor1x):
    raise TypeError("Quantized FSDP gather requires grouped MXFP8 weight tensors.")

  local_shape = tensor.original_shape
  num_experts = local_shape[0]
  data_axis = 3 - sharded_axis if (tensor.data_layout == "T" and sharded_axis != 0) else sharded_axis
  global_shape = list(local_shape)
  global_shape[data_axis] *= fsdp_size
  global_shape_t = tuple(global_shape)
  data = jax.lax.all_gather(tensor.data.reshape(local_shape), fsdp_axis, axis=data_axis, tiled=True).reshape(-1)

  local_padded, local_plain_shape = _weight_scale_shapes(tensor, local_shape[1:])
  if sharded_axis == 0:
    local_scale_size = math.prod(local_padded)
    scale_inv = jax.lax.all_gather(tensor.scale_inv[: num_experts * local_scale_size], fsdp_axis, axis=0, tiled=True)
  else:
    global_padded, global_plain_shape = _weight_scale_shapes(tensor, global_shape_t[1:])
    scale_axis = data_axis - 1
    # One unswizzle / all-gather / swizzle over all local experts (bit-identical to a per-expert loop).
    local_plain = _read_all_expert_scales(tensor, num_experts, local_padded, local_plain_shape)
    full_plain = jax.lax.all_gather(local_plain, fsdp_axis, axis=1 + scale_axis, tiled=True)
    if full_plain.shape[1:] != tuple(global_plain_shape):
      raise ValueError(f"Gathered scale shape {full_plain.shape[1:]} != expected {global_plain_shape}.")
    scale_inv = _swizzle_all_expert_scales(full_plain, global_padded, tensor.is_colwise)

  expected_scale_size = tensor.scaling_mode.get_grouped_scale_shape(
      global_shape_t,
      global_shape_t[0],
      tensor.is_colwise,
      is_padded=True,
      flatten_axis=tensor.flatten_axis,
  )[0]
  scale_inv = jnp.pad(scale_inv, (0, expected_scale_size - scale_inv.size))
  return _rebuild_grouped_weight(tensor, data, scale_inv, global_shape_t)


def _reorder_quantized_swiglu_weight(tensor):
  """Interleaves gathered [E, K, 2N] MXFP8 columns into 32-col gate/up pairs."""
  from transformer_engine.jax.quantize import GroupedScaledTensor1x, ScaledTensor2x  # pylint: disable=import-outside-toplevel

  if isinstance(tensor, ScaledTensor2x):
    return ScaledTensor2x(
        _reorder_quantized_swiglu_weight(tensor.rowwise_tensor),
        _reorder_quantized_swiglu_weight(tensor.colwise_tensor),
    )
  if not isinstance(tensor, GroupedScaledTensor1x):
    raise TypeError("SwiGLU weight reordering requires grouped MXFP8 tensors.")

  shape = tensor.original_shape
  data_axis = 1 if tensor.data_layout == "T" else 2
  width = shape[data_axis]
  if width % 64 != 0:
    raise ValueError(f"Gated dimension {width} must be divisible by 64 for cuDNN GLU.")
  blocks = jnp.arange(width // 32).reshape(2, -1).T.reshape(-1)
  col_indices = (blocks[:, None] * 32 + jnp.arange(32)[None, :]).reshape(-1)
  data = jnp.take(tensor.data.reshape(shape), col_indices, axis=data_axis).reshape(-1)

  padded_shape, plain_shape = _weight_scale_shapes(tensor, shape[1:])
  scale_axis = data_axis - 1
  scale_indices = blocks if plain_shape[scale_axis] == width // 32 else col_indices
  plain = _read_all_expert_scales(tensor, shape[0], padded_shape, plain_shape)
  reordered = jnp.take(plain, scale_indices, axis=1 + scale_axis)
  scale_inv = _swizzle_all_expert_scales(reordered, padded_shape, tensor.is_colwise)
  scale_inv = jnp.pad(scale_inv, (0, tensor.scale_inv.size - scale_inv.size))
  return _rebuild_grouped_weight(tensor, data, scale_inv, shape)


def _prepare_fc1_weight(
    wi: jax.Array,
    quantizer,
    *,
    use_cudnn_fusion: bool,
    native_layout: bool,
    quant_before_fsdp_ag: bool,
    fsdp_axis: str | None,
    fsdp_size: int,
    sharded_axis: int | None,
):
  """Quantizes FC1 weights and runs optional MXFP8 FSDP AG.

  Standard [E, K, 2N] (gate|up) storage is packed into 32-col gate/up pairs for the fused cuDNN GLU. Native
  [E, 2N, K] storage is already the fused kernel's operand (it is only used with the fused GLU).
  """
  from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel

  convert_after_gather = use_cudnn_fusion and not native_layout and quant_before_fsdp_ag and sharded_axis == 2
  if use_cudnn_fusion and not native_layout and not convert_after_gather:
    gate, up = jnp.split(wi, 2, axis=-1)
    wi = tex.pack_gated_activation_pair(gate, up)

  casted = tex.grouped_quantize(wi, quantizer, flatten_axis=-1)
  if quant_before_fsdp_ag and sharded_axis is not None and fsdp_axis is not None:
    casted = _gather_quantized_weight(casted, fsdp_axis, fsdp_size, sharded_axis)
  if convert_after_gather:
    casted = _reorder_quantized_swiglu_weight(casted)
  return casted


def _warn_if_nondeterministic_remat() -> None:
  global _NONDETERMINISTIC_REMAT_WARNED  # pylint: disable=global-statement
  if _NONDETERMINISTIC_REMAT_WARNED:
    return
  env = os.environ.get("NCCL_EP_DETERMINISTIC")
  if env is not None and env.strip().lower() in ("0", "off", "false"):
    _NONDETERMINISTIC_REMAT_WARNED = True
    warnings.warn(
        "NCCL_EP_DETERMINISTIC=0 with batch-split dispatch rematerialization can cause "
        "recomputed dispatch rows to mismatch saved handle_mem/FFN residuals. "
        "Keep NCCL_EP_DETERMINISTIC=1 (default) or set te_moe_dispatch_remat_location='device'.",
        UserWarning,
        stacklevel=3,
    )


# =============================================================================
# Stage 1: Route
# =============================================================================


def route(
    m,
    inputs: jax.Array,
    *,
    gate_inputs: jax.Array | None = None,
    input_ids: jax.Array | None = None,
    token_mask: jax.Array | None = None,
) -> tuple[jax.Array, TeRouteIn, jax.Array | None]:
  """Runs TE fused router gate + top-k on one batch-split microbatch."""
  del token_mask
  from transformer_engine.jax import router as te_router  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.sharding import global_shard_guard  # pylint: disable=import-outside-toplevel

  layout = _ep_layout(m)
  mesh = layout["mesh"]
  shard_mode = m.config.shard_mode
  ep3_spec = layout["ep3_spec"]
  ep2_spec = layout["ep2_spec"]
  K = m.num_experts_per_tok
  E = m.num_experts

  x = _pin_sharding(inputs.astype(m.dtype), mesh, ep3_spec, shard_mode)
  routing_src = x if gate_inputs is None else _pin_sharding(gate_inputs.astype(m.dtype), mesh, ep3_spec, shard_mode)
  B_mb, S, _ = x.shape

  with global_shard_guard(layout["mesh_resource"]):
    if getattr(m.config, "use_random_routing", False):
      gate_dtype = jnp.float32 if m.config.float32_gate_logits else m.config.dtype
      gate_logits, pre_bias_logits = m.gate(routing_src.astype(gate_dtype), routing_key=m.fixed_routing_key[...])
      routing_weights, selected_experts = m.get_topk(gate_logits, pre_bias_logits)
      topk_idx_3d = selected_experts.reshape(B_mb, S, K).astype(jnp.int32)
      topk_w_3d = routing_weights.reshape(B_mb, S, K).astype(jnp.float32)
      seq_lb = None
      if m.should_update_load_balance():
        expert_counts = jnp.sum(jax.nn.one_hot(topk_idx_3d, E, dtype=jnp.int32), axis=(0, 1, 2))
        expert_counts = _pin_sharding(expert_counts, mesh, P(), shard_mode)
      else:
        expert_counts = None
    elif getattr(m, "is_hash_routing", False):
      gate_dtype = jnp.float32 if m.config.float32_gate_logits else m.config.dtype
      gate_logits, pre_bias_logits = m.gate(routing_src.astype(gate_dtype))
      routing_weights, selected_experts = m.get_topk(
          gate_logits,
          pre_bias_logits,
          m.rngs,
          input_ids=input_ids,
      )
      topk_idx_3d = selected_experts.reshape(B_mb, S, K).astype(jnp.int32)
      topk_w_3d = routing_weights.reshape(B_mb, S, K).astype(jnp.float32)
      seq_lb = None
      expert_counts = None
    else:
      gate_kernel = jnp.asarray(m.gate.kernel[...], x.dtype)
      if shard_mode == ShardMode.EXPLICIT and _explicit_mesh_axes(mesh):
        gk_spec = jax.typeof(gate_kernel).sharding.spec
        if not gk_spec.reduced and any(p is not None for p in getattr(gk_spec, "partitions", gk_spec)):
          gate_kernel = jax.sharding.reshard(gate_kernel, NamedSharding(mesh, P(None, None)))
      gate_logits = jnp.einsum("bsh,he->bse", routing_src, gate_kernel)
      logits_2d = gate_logits.reshape(-1, E).astype(jnp.float32)
      logits_2d = _pin_sharding(logits_2d, mesh, ep2_spec, shard_mode)

      score_func = m.config.routed_score_func or "softmax"
      expert_bias = jnp.asarray(m.gate.bias[...], jnp.float32) if m.use_gate_bias else None
      if expert_bias is not None and shard_mode == ShardMode.EXPLICIT and _explicit_mesh_axes(mesh):
        eb_spec = jax.typeof(expert_bias).sharding.spec
        if not eb_spec.reduced and any(p is not None for p in getattr(eb_spec, "partitions", eb_spec)):
          expert_bias = jax.sharding.reshard(expert_bias, NamedSharding(mesh, P(None)))
      num_groups = -1 if m.config.n_routing_groups <= 0 else int(m.config.n_routing_groups)
      group_topk = -1 if m.config.topk_routing_group <= 0 else int(m.config.topk_routing_group)
      scaling_factor = float(m.config.routed_scaling_factor)

      sh2 = NamedSharding(mesh, ep2_spec)

      def _run_topk(l_in, eb_in):
        return te_router.fused_topk_with_score_function(
            l_in,
            topk=K,
            use_pre_softmax=False,
            num_groups=num_groups,
            group_topk=group_topk,
            scaling_factor=scaling_factor,
            score_function=score_func,
            expert_bias=eb_in,
            compute_aux_scores=False,
        )

      sparse_probs, routing_map = _call_in_auto_axes(
          _run_topk, (logits_2d, expert_bias), mesh=mesh, out_sharding=(sh2, sh2)
      )
      selected_experts = jax.lax.stop_gradient(jnp.argsort(routing_map, axis=-1)[..., -K:])
      routing_weights = jnp.take_along_axis(sparse_probs, selected_experts, axis=-1)
      topk_idx_3d = selected_experts.reshape(B_mb, S, K).astype(jnp.int32)
      topk_w_3d = routing_weights.reshape(B_mb, S, K).astype(jnp.float32)

      if m.config.load_balance_loss_weight > 0.0:
        aux_tokens_per_expert = jnp.sum(routing_map.astype(jnp.int32), axis=0)

        def _run_aux_topk(l_in):
          return te_router.fused_topk_with_score_function(
              l_in,
              topk=K,
              score_function=score_func,
              compute_aux_scores=True,
          )

        aux_probs, _ = _call_in_auto_axes(_run_aux_topk, (logits_2d,), mesh=mesh, out_sharding=(sh2, sh2))
        aux_probs_per_expert = jnp.sum(aux_probs.astype(jnp.float32), axis=0)
        t_mb = logits_2d.shape[0]
        coeff = (E * float(m.config.load_balance_loss_weight)) / (K * t_mb * t_mb)
        seq_lb = (coeff * jnp.sum(aux_probs_per_expert * aux_tokens_per_expert.astype(jnp.float32))).astype(m.dtype)
      else:
        seq_lb = None

      if m.should_update_load_balance():
        expert_counts = jnp.sum(routing_map.astype(jnp.int32), axis=0)
        expert_counts = _pin_sharding(expert_counts, mesh, P(), shard_mode)
      else:
        expert_counts = None

  x_out = _match_sharding(x, inputs, mesh, shard_mode)
  topk_idx_3d = _pin_sharding(topk_idx_3d, mesh, ep3_spec, shard_mode)
  topk_w_3d = _pin_sharding(topk_w_3d, mesh, ep3_spec, shard_mode)
  return x_out, TeRouteIn(topk_weights=topk_w_3d, topk_idx=topk_idx_3d, expert_counts=expert_counts), seq_lb


# =============================================================================
# Stage 2: Dispatch (and deterministic remat replay)
# =============================================================================


def _resolve_dispatch_recv_capacity(m, *, layout, b_mb: int, seq_len: int, use_cudnn_fusion: bool) -> int:
  """Resolves receive capacity per rank (bootstrap exact match at EP>1; local bound at EP=1)."""
  from transformer_engine.jax import moe as te_moe  # pylint: disable=import-outside-toplevel

  if layout["ep_size"] > 1:
    return int(max_utils.get_te_moe_recv_capacity_per_rank())
  try:
    return int(max_utils.get_te_moe_recv_capacity_per_rank())
  except RuntimeError:
    max_tokens_per_rank = (b_mb // (layout["dp_size"] * layout["ep_size"])) * seq_len
    cap_kwargs: dict[str, Any] = {
        "num_experts": m.num_experts,
        "num_experts_per_tok": m.num_experts_per_tok,
        "max_tokens_per_rank": max_tokens_per_rank,
        "ep_size": 1,
    }
    if "use_cudnn_fusion" in inspect.signature(te_moe.get_moe_recv_capacity_per_rank).parameters:
      cap_kwargs["use_cudnn_fusion"] = use_cudnn_fusion
    return int(te_moe.get_moe_recv_capacity_per_rank(**cap_kwargs))


def _make_ep_layer_config(tex, top_k: int, alignment: int):
  return tex.EpLayerConfig(top_k=int(top_k), dispatch_output_per_expert_alignment=int(alignment))


def _te_ep_compile_only(layout: dict[str, Any]) -> bool:
  """True when tracing NCCL-EP stages for compile-only AoT, where no live EP group exists.

  TE sizes the EP handle buffer from the live NCCL EP group at trace time, so after
  `max_utils.maybe_bootstrap_te_moe(..., compile_only=True)` the four EP stages are traced with
  shape-identical placeholders instead. At EP=1 the compile-only bootstrap still sets TE's local EP
  config, so TE's local path is traced as in live runs.
  """
  return layout["ep_size"] > 1 and max_utils.is_te_moe_compile_only()


def _analytical_handle_mem_bytes(
    *, ep_size: int, num_local_experts: int, top_k: int, max_tokens_per_rank: int, recv_capacity_per_rank: int
) -> int:
  """Conservative upper bound of the NCCL EP high-throughput handle buffer for compile-only AoT.

  Variable term of the public NCCL EP high-throughput handle layout, `flat_recv * (68 + E_local) +
  T * (2K + 1)` with `flat_recv = min(ep * T, recv_capacity)`, plus a generous fixed-header allowance.
  The legacy (non pull-push) layout is smaller.
  """
  flat_recv = min(ep_size * max_tokens_per_rank, recv_capacity_per_rank)
  header = max(64 * 1024, 2048 * ep_size)
  size = header + flat_recv * (68 + num_local_experts) + max_tokens_per_rank * (2 * top_k + 1)
  return -(-size // 256) * 256


def _compile_only_ep_output(shape: tuple[int, ...], dtype, *deps) -> jax.Array:
  """Materialized zero buffer standing in for an NCCL EP output, ordered after `deps` (compile-only AoT)."""
  out, _ = jax.lax.optimization_barrier((jnp.zeros(shape, dtype), deps))
  return out


def dispatch(
    m,
    moe_in: jax.Array,
    route_in: TeRouteIn,
    *,
    route_res: TeRouteRes | None = None,
) -> tuple[jax.Array, jax.Array | None, TeRouteAg]:
  """Dispatches microbatch tokens via TE NCCL-EP (MXFP8 wire when eligible)."""
  from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.quantize import QuantizeLayout, QuantizerFactory, ScalingMode  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.sharding import global_shard_guard  # pylint: disable=import-outside-toplevel

  if route_res is not None:
    _warn_if_nondeterministic_remat()

  layout = _ep_layout(m)
  mesh = layout["mesh"]
  shard_mode = m.config.shard_mode
  ep3_spec = layout["ep3_spec"]
  ep2_spec = layout["ep2_spec"]

  moe_in = _pin_sharding(moe_in.astype(m.dtype), mesh, ep3_spec, shard_mode)
  topk_idx = _pin_sharding(route_in.topk_idx.astype(jnp.int32), mesh, ep3_spec, shard_mode)
  topk_weights = _pin_sharding(route_in.topk_weights.astype(jnp.float32), mesh, ep3_spec, shard_mode)

  b_mb, seq_len, hidden = moe_in.shape
  use_cudnn_fusion = not bool(getattr(m.config, "te_moe_disable_cudnn_gmm_fusion", False))
  alignment = _CUDNN_JAX_ALIGN_SIZE if use_cudnn_fusion else _ALIGN_SIZE
  cfg = _make_ep_layer_config(tex, m.num_experts_per_tok, alignment)
  recv_pr = _resolve_dispatch_recv_capacity(
      m, layout=layout, b_mb=b_mb, seq_len=seq_len, use_cudnn_fusion=use_cudnn_fusion
  )
  use_mxfp8_dispatch = (
      m.config.te_gmm_quantization == "te_mxfp8" and hidden % 512 == 0 and hasattr(tex, "grouped_requantize")
  )
  compile_only = _te_ep_compile_only(layout)
  num_procs = layout["dp_size"] * layout["ep_size"]
  num_local_experts = m.num_experts // layout["ep_size"]

  def _compile_only_dispatch(x_in, idx_in, w_in):
    hm_bytes = _analytical_handle_mem_bytes(
        ep_size=layout["ep_size"],
        num_local_experts=num_local_experts,
        top_k=m.num_experts_per_tok,
        max_tokens_per_rank=int(max_utils.get_te_moe_max_tokens_per_rank()),
        recv_capacity_per_rank=recv_pr,
    )
    deps = (x_in, idx_in, w_in)
    tok_dtype = jnp.float8_e4m3fn if use_mxfp8_dispatch else x_in.dtype
    return (
        _compile_only_ep_output((num_procs, recv_pr, hidden), tok_dtype, *deps),
        (
            _compile_only_ep_output((num_procs, recv_pr, hidden // 32), jnp.float8_e8m0fnu, *deps)
            if use_mxfp8_dispatch
            else None
        ),
        _compile_only_ep_output((num_procs, recv_pr), jnp.float32, *deps),
        _compile_only_ep_output((num_procs, num_local_experts), jnp.int32, *deps),
        _compile_only_ep_output((num_procs, 1), jnp.int32, *deps),
        _compile_only_ep_output((num_procs, hm_bytes), jnp.uint8, *deps),
    )

  def _dispatch_body(x_in, idx_in, w_in):
    if compile_only:
      return _compile_only_dispatch(x_in, idx_in, w_in)
    if use_mxfp8_dispatch:
      dq = QuantizerFactory.create(
          scaling_mode=ScalingMode.MXFP8_1D_SCALING,
          q_dtype=jnp.float8_e4m3fn,
          q_layout=QuantizeLayout.ROWWISE,
      )
      disp_x = tex.quantize(x_in, dq)
    else:
      disp_x = x_in
    recv_t, recv_w, tok_cnts, tot_recv, h_mem = tex.ep_prepare_and_dispatch_fwd(cfg, idx_in, disp_x, w_in, recv_pr)
    if use_mxfp8_dispatch:
      return recv_t.data, recv_t.scale_inv, recv_w, tok_cnts, tot_recv, h_mem
    return recv_t, None, recv_w, tok_cnts, tot_recv, h_mem

  with global_shard_guard(layout["mesh_resource"]):
    if _explicit_mesh_axes(mesh):
      sh3 = NamedSharding(mesh, ep3_spec)
      sh2 = NamedSharding(mesh, ep2_spec)
      if layout["ep_size"] > 1:
        out_sh = (sh3, sh3 if use_mxfp8_dispatch else None, sh2, sh2, sh2, sh2)
        recv_tokens, recv_scale_inv, recv_topk_weights, token_counts, total_recv_tokens, handle_mem = _call_in_auto_axes(
            _dispatch_body, (moe_in, topk_idx, topk_weights), mesh=mesh, out_sharding=out_sh
        )
      else:
        # At ep_size == 1, TE's _ep1_local_dispatch returns a 3-array NamedTuple
        # (sorted_indices[G,T*K], selected_experts[G,T,K], padded_positions[G,T*K]).
        # Unpack into flat array leaves so auto_axes never needs private TE types.
        ep1_handle_cls: list[Any] = []

        def _dispatch_ep1_flat(x_in, idx_in, w_in):
          r_t, r_s, r_w, t_c, tot, h_m = _dispatch_body(x_in, idx_in, w_in)
          ep1_handle_cls.append(type(h_m))
          return r_t, r_s, r_w, t_c, tot, h_m[0], h_m[1], h_m[2]

        out_sh_ep1 = (sh3, sh3 if use_mxfp8_dispatch else None, sh2, sh2, sh2, sh2, sh3, sh2)
        recv_tokens, recv_scale_inv, recv_topk_weights, token_counts, total_recv_tokens, h0, h1, h2 = _call_in_auto_axes(
            _dispatch_ep1_flat, (moe_in, topk_idx, topk_weights), mesh=mesh, out_sharding=out_sh_ep1
        )
        if not ep1_handle_cls:
          raise RuntimeError("TE EP=1 dispatch did not produce a handle.")
        handle_mem = ep1_handle_cls[0](h0, h1, h2)
    else:
      recv_tokens, recv_scale_inv, recv_topk_weights, token_counts, total_recv_tokens, handle_mem = _dispatch_body(
          moe_in, topk_idx, topk_weights
      )

  recv_tokens = _pin_sharding(recv_tokens, mesh, ep3_spec, shard_mode)
  if recv_scale_inv is not None:
    recv_scale_inv = _pin_sharding(recv_scale_inv, mesh, ep3_spec, shard_mode)

  if route_res is not None:
    # Backward dispatch remat: reuse saved forward handle_mem, token_counts, and
    # recv_topk_weights so downstream experts_bwd/dispatch_bwd stay consistent.
    return recv_tokens, recv_scale_inv, rebuild_route_ag(route_in, route_res)

  recv_topk_weights = _pin_sharding(recv_topk_weights.astype(jnp.float32), mesh, ep2_spec, shard_mode)
  token_counts = _pin_sharding(token_counts.astype(jnp.int32), mesh, ep2_spec, shard_mode)
  total_recv_tokens = _pin_sharding(total_recv_tokens.astype(jnp.int32), mesh, ep2_spec, shard_mode)
  if layout["ep_size"] > 1 and isinstance(handle_mem, jax.Array):
    handle_mem = _pin_sharding(handle_mem, mesh, ep2_spec, shard_mode)
  elif layout["ep_size"] == 1 and isinstance(handle_mem, tuple) and len(handle_mem) == 3:
    h0, h1, h2 = handle_mem
    handle_mem = type(handle_mem)(
        _pin_sharding(h0, mesh, ep2_spec, shard_mode),
        _pin_sharding(h1, mesh, ep3_spec, shard_mode),
        _pin_sharding(h2, mesh, ep2_spec, shard_mode),
    )

  recv_capacity_arr = jnp.asarray(recv_tokens.shape[-2], dtype=jnp.int32)
  route_ag = TeRouteAg(
      recv_topk_weights=recv_topk_weights,
      token_counts=token_counts,
      handle_mem=handle_mem,
      total_recv_tokens=total_recv_tokens,
      recv_capacity=recv_capacity_arr,
      expert_counts=route_in.expert_counts,
  )
  return recv_tokens, recv_scale_inv, route_ag


# =============================================================================
# Stage 3: Experts FFN (custom_vjp over per-shard grouped GEMM / cuDNN GLU)
# =============================================================================


def _ffn_fwd_per_shard(
    recv_tokens_local: jax.Array,
    recv_scale_inv_local: jax.Array | None,
    recv_topk_weights_local: jax.Array,
    token_counts_local: jax.Array,
    wi: jax.Array,
    wo: jax.Array,
    wi_0_bias: jax.Array | None,
    wi_1_bias: jax.Array | None,
    wo_bias: jax.Array | None,
    *,
    quantizer_sets: tuple[Any, Any],
    compute_dtype,
    num_local_experts: int,
    activation_type: str,
    use_cudnn_jax_fusion: bool,
    native_layout: bool,
    quant_before_fsdp_ag: bool,
    fsdp_axis: str | None,
    fsdp_size: int,
    wi_gather_axis: int | None,
    wo_gather_axis: int | None,
):
  """Single-shard grouped FFN forward using public TE APIs."""
  from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.quantize import ScaledTensorFactory, TensorUsage  # pylint: disable=import-outside-toplevel

  hidden = recv_tokens_local.shape[-1]
  sorted_x = recv_tokens_local.reshape(-1, hidden)
  recv_w_flat = recv_topk_weights_local.reshape(-1)
  group_sizes = token_counts_local.reshape(-1).astype(jnp.int32)

  wi = wi.astype(compute_dtype)
  wo = wo.astype(compute_dtype)
  wi_combined_bias = jnp.concatenate([wi_0_bias, wi_1_bias], axis=-1) if wi_0_bias is not None else None

  fc1_qs, fc2_qs = quantizer_sets
  if recv_scale_inv_local is None:
    casted_sorted_x = tex.grouped_quantize(sorted_x, fc1_qs.x, group_sizes, flatten_axis=-1)
  else:
    casted_sorted_x = tex.grouped_requantize(
        sorted_x,
        recv_scale_inv_local.reshape(sorted_x.shape[0], -1),
        group_sizes,
        fc1_qs.x,
        compute_dtype,
    )

  casted_wi = _prepare_fc1_weight(
      wi,
      fc1_qs.kernel,
      use_cudnn_fusion=use_cudnn_jax_fusion,
      native_layout=native_layout,
      quant_before_fsdp_ag=quant_before_fsdp_ag,
      fsdp_axis=fsdp_axis,
      fsdp_size=fsdp_size,
      sharded_axis=wi_gather_axis,
  )

  if use_cudnn_jax_fusion:
    casted_x_lhs = casted_sorted_x.get_tensor(usage=TensorUsage.LHS)
    # Native storage quantized along K is already the kernel's [E, 2N, K] operand (rowwise, the LHS form).
    casted_wi_rhs = casted_wi.get_tensor(usage=TensorUsage.LHS if native_layout else TensorUsage.RHS)
    combined = casted_wi_rhs.data.size // (num_local_experts * hidden)
    padded_offsets = jnp.cumsum(group_sizes, dtype=jnp.int32)
    prob = recv_w_flat[:, None, None]
    (
        combined_out_3d,
        intermediate_row,
        intermediate_col,
        intermediate_scale_row,
        intermediate_scale_col,
    ) = tex.grouped_gemm_glu(
        casted_x_lhs.data.reshape(sorted_x.shape[0], hidden, 1),
        (
            casted_wi_rhs.data.reshape(num_local_experts, combined, hidden)
            if native_layout
            else casted_wi_rhs.data.reshape(num_local_experts, hidden, combined).transpose(0, 2, 1)
        ),
        casted_x_lhs.scale_inv,
        casted_wi_rhs.scale_inv,
        padded_offsets,
        prob,
        compute_dtype=compute_dtype,
        output_dtype=fc2_qs.x.q_dtype,
        act_func="swiglu",
    )
    combined_out = combined_out_3d.reshape(sorted_x.shape[0], combined)
    combined_out = adc.checkpoint_name(combined_out, "moe_mlpwi_0")
    combined_out = adc.checkpoint_name(combined_out, "moe_mlpwi_1")
    gate_proj_out = up_proj_out = combined_out

    intermediate_shape = (sorted_x.shape[0], combined // 2)
    scaling_mode = fc2_qs.x.scaling_mode
    row_scale_size = scaling_mode.get_grouped_scale_shape(
        intermediate_shape, num_local_experts, False, is_padded=True, flatten_axis=1
    )[0]
    col_scale_size = scaling_mode.get_grouped_scale_shape(
        intermediate_shape, num_local_experts, True, is_padded=True, flatten_axis=1
    )[0]
    intermediate_scale_row = jnp.pad(intermediate_scale_row, (0, row_scale_size - intermediate_scale_row.size))
    intermediate_scale_col = jnp.pad(intermediate_scale_col, (0, col_scale_size - intermediate_scale_col.size))
    for label in ("moe_mlpwi_0", "moe_mlpwi_1"):
      intermediate_row = adc.checkpoint_name(intermediate_row, label)
      intermediate_col = adc.checkpoint_name(intermediate_col, label)
      intermediate_scale_row = adc.checkpoint_name(intermediate_scale_row, label)
      intermediate_scale_col = adc.checkpoint_name(intermediate_scale_col, label)
    casted_intermediate = ScaledTensorFactory.create(
        data=intermediate_row.reshape(-1),
        scale_inv=intermediate_scale_row,
        colwise_data=intermediate_col.reshape(-1),
        colwise_scale_inv=intermediate_scale_col,
        scaling_mode=scaling_mode,
        dq_dtype=compute_dtype,
        data_layout=fc2_qs.x.data_layout,
        q_layout=fc2_qs.x.q_layout,
        flatten_axis=1,
        first_dims=group_sizes,
        original_shape=intermediate_shape,
        pre_swizzled=True,
    )
  else:
    combined_out = tex.grouped_gemm(
        casted_sorted_x.get_tensor(usage=TensorUsage.LHS),
        casted_wi.get_tensor(usage=TensorUsage.RHS),
        contracting_dims=((1,), (1,)),
        bias=wi_combined_bias,
    )
    gate_proj_out, up_proj_out = jnp.split(combined_out, 2, axis=-1)
    gate_proj_out = adc.checkpoint_name(gate_proj_out, "moe_mlpwi_0")
    up_proj_out = adc.checkpoint_name(up_proj_out, "moe_mlpwi_1")
    act_fn = _activation_fn(activation_type)
    intermediate = act_fn(gate_proj_out) * up_proj_out
    intermediate = intermediate * recv_w_flat[:, None].astype(intermediate.dtype)
    casted_intermediate = tex.grouped_quantize(intermediate, fc2_qs.x, group_sizes, flatten_axis=-1)

  casted_wo = tex.grouped_quantize(wo, fc2_qs.kernel, flatten_axis=-1)
  if quant_before_fsdp_ag and wo_gather_axis is not None and fsdp_axis is not None:
    casted_wo = _gather_quantized_weight(casted_wo, fsdp_axis, fsdp_size, wo_gather_axis)

  expert_outputs = tex.grouped_gemm(
      casted_intermediate.get_tensor(usage=TensorUsage.LHS),
      casted_wo.get_tensor(usage=TensorUsage.RHS),
      contracting_dims=((1,), (1,)),
      bias=wo_bias,
  )
  expert_outputs = adc.checkpoint_name(expert_outputs, "moe_mlpwo")
  expert_outputs_3d = expert_outputs.reshape(1, expert_outputs.shape[0], expert_outputs.shape[1])
  group_sizes_2d = group_sizes.reshape(1, num_local_experts)

  residuals = (
      casted_sorted_x.get_tensor(usage=TensorUsage.LHS_TRANS).checkpoint(fc1_qs.x),
      casted_wi.get_tensor(usage=TensorUsage.RHS if native_layout else TensorUsage.RHS_TRANS).checkpoint(fc1_qs.kernel),
      combined_out if use_cudnn_jax_fusion else gate_proj_out,
      up_proj_out,
      casted_intermediate.get_tensor(usage=TensorUsage.LHS_TRANS).checkpoint(fc2_qs.x),
      casted_wo.get_tensor(usage=TensorUsage.RHS_TRANS).checkpoint(fc2_qs.kernel),
      group_sizes_2d,
  )
  return expert_outputs_3d, residuals


def _ffn_bwd_per_shard(
    d_expert_outputs_local: jax.Array,
    casted_sorted_x_lhs_trans,
    casted_wi_rhs_trans,
    gate_proj_out: jax.Array,
    up_proj_out: jax.Array,
    casted_intermediate_lhs_trans,
    casted_wo_rhs_trans,
    local_group_sizes: jax.Array,
    recv_topk_weights_local: jax.Array,
    *,
    quantizer_sets: tuple[Any, Any],
    activation_type: str,
    has_bias: bool,
    use_cudnn_jax_fusion: bool,
    native_layout: bool,
):
  """Single-shard grouped FFN backward mirror of `_ffn_fwd_per_shard`."""
  from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.quantize import ScaledTensorFactory, TensorUsage  # pylint: disable=import-outside-toplevel

  group_sizes = local_group_sizes.reshape(-1).astype(jnp.int32)
  d_eo_2d = d_expert_outputs_local.reshape(-1, d_expert_outputs_local.shape[-1])
  recv_w_flat = recv_topk_weights_local.reshape(-1)
  fc1_qs, fc2_qs = quantizer_sets

  casted_d_eo = tex.grouped_quantize(d_eo_2d, fc2_qs.dgrad, group_sizes, flatten_axis=-1)
  d_eo_lhs = casted_d_eo.get_tensor(usage=TensorUsage.LHS)
  d_eo_rhs = casted_d_eo.get_tensor(usage=TensorUsage.RHS)
  d_wo = tex.grouped_gemm(casted_intermediate_lhs_trans, d_eo_rhs, contracting_dims=((0,), (0,)))
  d_wo_bias = tex.grouped_dbias(d_eo_2d, group_sizes) if has_bias else None

  if use_cudnn_jax_fusion:
    combined_out = gate_proj_out
    rows, combined = combined_out.shape
    intermediate = combined // 2
    hidden = d_eo_2d.shape[-1]
    num_local_experts = group_sizes.size
    padded_offsets = jnp.cumsum(group_sizes, dtype=jnp.int32)
    (
        d_combined_row,
        d_combined_col,
        dprob,
        d_combined_scale_row,
        d_combined_scale_col,
    ) = tex.grouped_gemm_dglu(
        d_eo_lhs.data.reshape(rows, hidden),
        casted_wo_rhs_trans.data.reshape(num_local_experts, intermediate, hidden),
        combined_out,
        d_eo_lhs.scale_inv,
        casted_wo_rhs_trans.scale_inv,
        padded_offsets,
        recv_w_flat,
        output_dtype=fc1_qs.dgrad.q_dtype,
        act_func="dswiglu",
    )
    d_recv_w = dprob.astype(recv_w_flat.dtype)

    combined_shape = (rows, combined)
    scaling_mode = fc1_qs.dgrad.scaling_mode
    row_scale_size = scaling_mode.get_grouped_scale_shape(
        combined_shape, num_local_experts, False, is_padded=True, flatten_axis=1
    )[0]
    col_scale_size = scaling_mode.get_grouped_scale_shape(
        combined_shape, num_local_experts, True, is_padded=True, flatten_axis=1
    )[0]
    d_combined_scale_row = jnp.pad(d_combined_scale_row, (0, row_scale_size - d_combined_scale_row.size))
    d_combined_scale_col = jnp.pad(d_combined_scale_col, (0, col_scale_size - d_combined_scale_col.size))
    casted_d_combined = ScaledTensorFactory.create(
        data=d_combined_row.reshape(-1),
        scale_inv=d_combined_scale_row,
        colwise_data=d_combined_col.reshape(-1),
        colwise_scale_inv=d_combined_scale_col,
        scaling_mode=scaling_mode,
        dq_dtype=d_eo_2d.dtype,
        data_layout=fc1_qs.dgrad.data_layout,
        q_layout=fc1_qs.dgrad.q_layout,
        flatten_axis=1,
        first_dims=group_sizes,
        original_shape=combined_shape,
        pre_swizzled=True,
    )
    d_combined_for_bias = None
  else:
    d_intermediate = tex.grouped_gemm(d_eo_lhs, casted_wo_rhs_trans, contracting_dims=((1,), (2,)))
    act_fn = _activation_fn(activation_type)
    intermediate_unweighted = act_fn(gate_proj_out) * up_proj_out
    d_recv_w = jnp.sum(d_intermediate * intermediate_unweighted, axis=-1).astype(recv_w_flat.dtype)
    d_intermediate = d_intermediate * recv_w_flat[:, None].astype(d_intermediate.dtype)
    act_gp, dact_pullback = jax.vjp(act_fn, gate_proj_out)
    d_up = d_intermediate * act_gp
    (d_gate,) = dact_pullback(d_intermediate * up_proj_out)
    d_combined_for_bias = jnp.concatenate([d_gate, d_up], axis=-1)
    casted_d_combined = tex.grouped_quantize(d_combined_for_bias, fc1_qs.dgrad, group_sizes, flatten_axis=-1)

  d_sorted_x = tex.grouped_gemm(
      casted_d_combined.get_tensor(usage=TensorUsage.LHS),
      casted_wi_rhs_trans,
      contracting_dims=((1,), (1 if native_layout else 2,)),
  )
  if native_layout:
    # dY^T @ X directly produces the native [E, 2N, K] gradient, without a transpose or repack.
    d_wi = tex.grouped_gemm(
        casted_d_combined.get_tensor(usage=TensorUsage.LHS_TRANS),
        casted_sorted_x_lhs_trans,
        contracting_dims=((0,), (0,)),
    )
  else:
    d_wi = tex.grouped_gemm(
        casted_sorted_x_lhs_trans,
        casted_d_combined.get_tensor(usage=TensorUsage.RHS),
        contracting_dims=((0,), (0,)),
    )
  if use_cudnn_jax_fusion and not native_layout:
    d_wi_gate, d_wi_up = tex.unpack_gated_activation_pair(d_wi)
    d_wi = jnp.concatenate([d_wi_gate, d_wi_up], axis=-1)

  if has_bias:
    d_wi_combined_bias = tex.grouped_dbias(d_combined_for_bias, group_sizes)
    d_wi_0_bias, d_wi_1_bias = jnp.split(d_wi_combined_bias, 2, axis=-1)
  else:
    d_wi_0_bias = None
    d_wi_1_bias = None

  return (
      d_sorted_x.reshape(1, d_sorted_x.shape[0], d_sorted_x.shape[1]),
      d_recv_w.reshape(1, -1),
      d_wi,
      d_wo,
      d_wi_0_bias,
      d_wi_1_bias,
      d_wo_bias,
  )


def _spec_with_unreduced(spec: P, unreduced_axes: frozenset[str]) -> P:
  parts = getattr(spec, "partitions", spec)
  return P(*parts, unreduced=unreduced_axes) if unreduced_axes else P(*parts)


def _weight_plan_for_ffn(
    weight: jax.Array,
    *,
    kernel_axes: tuple[str | None, ...],
    layout: dict[str, Any],
    shard_mode: ShardMode,
    quant_before_fsdp_ag: bool,
    already_gathered: bool,
) -> dict[str, Any]:
  """Computes fwd/bwd `shard_map` specs & data/FSDP reduction plan for `wi` or `wo`."""
  mesh = layout["mesh"]
  ep_spec_axis = layout["ep_spec_axis"]
  fsdp_axis = layout["fsdp_resource"] if layout["fsdp_size"] > 1 else None
  fsdp_size = layout["fsdp_size"]
  data_axis = layout["dp_resource"] if layout["data_size"] > 1 else None
  kernel_ep_spec = P(ep_spec_axis, None, None)

  is_explicit = shard_mode == ShardMode.EXPLICIT and bool(_explicit_mesh_axes(mesh))
  actual_spec = jax.typeof(weight).sharding.spec if is_explicit else None
  reduced_axes = frozenset(actual_spec.reduced) if (actual_spec is not None and actual_spec.reduced) else frozenset()
  has_reduced_fsdp = fsdp_axis is not None and fsdp_axis in reduced_axes
  reduce_data = data_axis is not None and data_axis not in reduced_axes

  orig_spec = _resolve_logical_kernel_spec(kernel_axes, mesh, ep_spec_axis, fsdp_axis)
  orig_fsdp_axis = _find_axis_in_spec(orig_spec, fsdp_axis) if fsdp_axis is not None else None
  actual_fsdp_axis = _find_axis_in_spec(actual_spec, fsdp_axis) if (is_explicit and fsdp_axis is not None) else None
  can_tile_orig = orig_fsdp_axis is not None and (
      orig_fsdp_axis != 0 or _is_fsdp_inner_on_axis0(orig_spec, mesh, fsdp_axis)
  )
  can_tile_actual = actual_fsdp_axis is not None and (
      actual_fsdp_axis != 0 or _is_fsdp_inner_on_axis0(actual_spec, mesh, fsdp_axis)
  )

  # Under EXPLICIT, if the tensor is already free of fsdp sharding, it is gathered.
  eff_gathered = already_gathered or has_reduced_fsdp or (is_explicit and actual_fsdp_axis is None)
  expected_grad_spec = _spec_with_unreduced(actual_spec, reduced_axes) if is_explicit else None

  if (
      quant_before_fsdp_ag
      and not eff_gathered
      and not has_reduced_fsdp
      and (can_tile_actual if is_explicit else can_tile_orig)
  ):
    sharded_spec = actual_spec if is_explicit else orig_spec
    scatter_ax = actual_fsdp_axis if is_explicit else orig_fsdp_axis
    # Validate MXFP8 32-element block divisibility on non-expert FSDP shards.
    if scatter_ax != 0 and weight.shape[scatter_ax] % (fsdp_size * 32) != 0:
      raise ValueError("FSDP weight shards must be divisible by the MXFP8 block size 32.")
    bwd_out_spec = expected_grad_spec if is_explicit else orig_spec
    return {
        "in_spec": sharded_spec,
        "gather_axis": scatter_ax,
        "reshard_before_shmap": False,
        "bwd_mode": "psum_scatter",
        "bwd_scatter_axis": scatter_ax,
        "reduce_data": reduce_data,
        "bwd_out_spec": bwd_out_spec,
        "bwd_reshard_spec": None,
    }

  in_spec = P(ep_spec_axis, None, None, reduced=reduced_axes) if reduced_axes else kernel_ep_spec
  kernel_bwd_spec = P(ep_spec_axis, None, None, unreduced=reduced_axes) if reduced_axes else kernel_ep_spec
  reshard_before = is_explicit and actual_spec != in_spec
  bwd_reshard_spec = None
  if fsdp_axis is None or has_reduced_fsdp:
    bwd_mode = "none"
    bwd_scatter_axis = None
    bwd_out_spec = kernel_bwd_spec
  elif is_explicit:
    if can_tile_actual:
      bwd_mode = "psum_scatter"
      bwd_scatter_axis = actual_fsdp_axis
      bwd_out_spec = expected_grad_spec
    else:
      bwd_mode = "psum"
      bwd_scatter_axis = None
      bwd_out_spec = kernel_bwd_spec
  elif can_tile_orig:
    bwd_mode = "psum_scatter"
    bwd_scatter_axis = orig_fsdp_axis
    bwd_out_spec = orig_spec
  else:
    bwd_mode = "psum"
    bwd_scatter_axis = None
    bwd_out_spec = kernel_bwd_spec
  if is_explicit and bwd_out_spec != expected_grad_spec:
    bwd_reshard_spec = expected_grad_spec

  return {
      "in_spec": in_spec,
      "gather_axis": None,
      "reshard_before_shmap": reshard_before,
      "bwd_mode": bwd_mode,
      "bwd_scatter_axis": bwd_scatter_axis,
      "reduce_data": reduce_data,
      "bwd_out_spec": bwd_out_spec,
      "bwd_reshard_spec": bwd_reshard_spec,
  }


def _bias_plan_for_ffn(
    bias: jax.Array,
    *,
    layout: dict[str, Any],
    shard_mode: ShardMode,
) -> dict[str, Any]:
  """Computes per-bias fwd/bwd `shard_map` specs & data/FSDP reduction plan."""
  mesh = layout["mesh"]
  ep_spec_axis = layout["ep_spec_axis"]
  fsdp_axis = layout["fsdp_resource"] if layout["fsdp_size"] > 1 else None
  data_axis = layout["dp_resource"] if layout["data_size"] > 1 else None
  bias_ep_spec = P(ep_spec_axis, None)

  is_explicit = shard_mode == ShardMode.EXPLICIT and bool(_explicit_mesh_axes(mesh))
  actual_spec = jax.typeof(bias).sharding.spec if is_explicit else None
  reduced_axes = frozenset(actual_spec.reduced) if (actual_spec is not None and actual_spec.reduced) else frozenset()
  has_reduced_fsdp = fsdp_axis is not None and fsdp_axis in reduced_axes
  reduce_data = data_axis is not None and data_axis not in reduced_axes
  actual_fsdp_axis = _find_axis_in_spec(actual_spec, fsdp_axis) if (is_explicit and fsdp_axis is not None) else None
  can_tile_actual = actual_fsdp_axis is not None and (
      actual_fsdp_axis != 0 or _is_fsdp_inner_on_axis0(actual_spec, mesh, fsdp_axis)
  )

  in_spec = P(ep_spec_axis, None, reduced=reduced_axes) if reduced_axes else bias_ep_spec
  bias_bwd_spec = P(ep_spec_axis, None, unreduced=reduced_axes) if reduced_axes else bias_ep_spec
  expected_grad_spec = _spec_with_unreduced(actual_spec, reduced_axes) if is_explicit else None
  reshard_before = is_explicit and actual_spec != in_spec
  bwd_reshard_spec = None
  if fsdp_axis is None or has_reduced_fsdp:
    bwd_mode = "none"
    bwd_scatter_axis = None
    bwd_out_spec = bias_bwd_spec
  elif is_explicit and can_tile_actual:
    bwd_mode = "psum_scatter"
    bwd_scatter_axis = actual_fsdp_axis
    bwd_out_spec = expected_grad_spec
  else:
    bwd_mode = "psum"
    bwd_scatter_axis = None
    bwd_out_spec = bias_bwd_spec
  if is_explicit and bwd_out_spec != expected_grad_spec:
    bwd_reshard_spec = expected_grad_spec

  return {
      "in_spec": in_spec,
      "reshard_before_shmap": reshard_before,
      "bwd_mode": bwd_mode,
      "bwd_scatter_axis": bwd_scatter_axis,
      "reduce_data": reduce_data,
      "bwd_out_spec": bwd_out_spec,
      "bwd_reshard_spec": bwd_reshard_spec,
  }


def _reduce_weight_grad(
    grad: jax.Array,
    *,
    bwd_mode: str,
    bwd_scatter_axis: int | None,
    fsdp_axis: str | None,
    data_axis: str | None,
    reduce_data: bool = True,
) -> jax.Array:
  """Reduces local MoE weight gradients across data and FSDP axes."""
  if reduce_data and data_axis is not None:
    grad = jax.lax.psum(grad, axis_name=data_axis)
  if fsdp_axis is not None:
    if bwd_mode == "psum_scatter":
      grad = jax.lax.psum_scatter(grad, fsdp_axis, scatter_dimension=bwd_scatter_axis, tiled=True)
    elif bwd_mode == "psum":
      grad = jax.lax.psum(grad, axis_name=fsdp_axis)
  return grad


def _wgrad_partial_layout(layout: dict[str, Any], plan: dict[str, Any], weight_shape, dtype) -> dict[str, Any] | None:
  """Layout of a per-rank unreduced expert weight-grad partial, or None if the grad needs no reduction.

  The partial stacks every reducing rank's full local (EP-sharded, FSDP-gathered) weight gradient on a
  leading `(data, fsdp)` axis: global `[R, E, ...]` with `P(red_axes, ep, None, ...)`, so each device holds
  `[1, E / ep, ...]`. Two microbatch partials add locally and one `_reduce_weight_grad` then reduces both.
  """
  if plan["bwd_reshard_spec"] is not None or plan["bwd_mode"] == "unreduced":
    return None
  red_axes = []
  if plan["reduce_data"] and layout["data_size"] > 1:
    red_axes.append(layout["dp_resource"])
  if plan["bwd_mode"] in ("psum_scatter", "psum") and layout["fsdp_size"] > 1:
    red_axes.append(layout["fsdp_resource"])
  if not red_axes:
    return None
  red_size = math.prod(layout["mesh"].shape[ax] for ax in red_axes)
  red_entry = red_axes[0] if len(red_axes) == 1 else tuple(red_axes)
  spec = P(red_entry, layout["ep_spec_axis"], *([None] * (len(weight_shape) - 1)))
  return {"shape": (red_size, *weight_shape), "dtype": jnp.dtype(dtype), "spec": spec}


def _expert_weight_plans(
    m,
    layout: dict[str, Any],
    *,
    fsdp_weights_prefetched: bool,
    wi_already_gathered: bool,
    wo_already_gathered: bool,
) -> dict[str, Any]:
  """Resolves the expert weights (with `per_expert_scale` folded into `wo`) and their FFN shard plans."""
  mesh = layout["mesh"]
  shard_mode = m.config.shard_mode
  wi_param = _fc1_param(m)[...]
  wo_param = m.wo[...]
  if m.per_expert_scale is not None:
    scale = jnp.asarray(m.per_expert_scale[...], wo_param.dtype)
    if shard_mode == ShardMode.EXPLICIT and _explicit_mesh_axes(mesh):
      wo_spec = jax.typeof(wo_param).sharding.spec
      wo_reduced = frozenset(wo_spec.reduced) if wo_spec.reduced else frozenset()
      scale = jax.sharding.reshard(scale, NamedSharding(mesh, P(None, reduced=wo_reduced)))
    wo_param = wo_param * scale[:, None, None]

  quantizer_sets = quantizations.TransformerEngineQuantization.get_moe_block_quantizer_sets(
      m.config.te_gmm_quantization,
      n_token_groups=layout["dp_size"] * m.num_experts,
      n_expert_groups=m.num_experts,
  )
  quant_before_fsdp_ag = bool(getattr(m.config, "te_moe_quantize_before_fsdp_all_gather", False))
  if quant_before_fsdp_ag and any(qs.kernel is None for qs in quantizer_sets):
    quant_before_fsdp_ag = False

  wi_plan = _weight_plan_for_ffn(
      wi_param,
      kernel_axes=m.wi_kernel_axes,
      layout=layout,
      shard_mode=shard_mode,
      quant_before_fsdp_ag=quant_before_fsdp_ag,
      already_gathered=bool(fsdp_weights_prefetched or wi_already_gathered),
  )
  wo_plan = _weight_plan_for_ffn(
      wo_param,
      kernel_axes=m.wo_kernel_axes,
      layout=layout,
      shard_mode=shard_mode,
      quant_before_fsdp_ag=quant_before_fsdp_ag,
      already_gathered=bool(fsdp_weights_prefetched or wo_already_gathered),
  )
  wgrad_parts = None
  if not m.config.mlp_bias:
    wi_part = _wgrad_partial_layout(layout, wi_plan, wi_param.shape, m.dtype)
    wo_part = _wgrad_partial_layout(layout, wo_plan, wo_param.shape, m.dtype)
    if wi_part is not None and wo_part is not None:
      wgrad_parts = (wi_part, wo_part)
  return {
      "wi_param": wi_param,
      "wo_param": wo_param,
      "quantizer_sets": quantizer_sets,
      "quant_before_fsdp_ag": quant_before_fsdp_ag,
      "wi_plan": wi_plan,
      "wo_plan": wo_plan,
      "wgrad_parts": wgrad_parts,
  }


def wgrad_partial_sds(
    m,
    *,
    fsdp_weights_prefetched: bool = False,
    wi_already_gathered: bool = False,
    wo_already_gathered: bool = False,
) -> tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct] | None:
  """`(wi, wo)` unreduced weight-grad partial specs for single-reduction MB0+MB1 accumulation.

  Returns None when the expert weight grads need no cross-rank reduction inside `experts` (FSDP=1 and
  data=1, FSDP-prefetched `reduced` weights that already emit `unreduced` grads, or `mlp_bias=True`).
  """
  layout = _ep_layout(m)
  plans = _expert_weight_plans(
      m,
      layout,
      fsdp_weights_prefetched=fsdp_weights_prefetched,
      wi_already_gathered=wi_already_gathered,
      wo_already_gathered=wo_already_gathered,
  )
  if plans["wgrad_parts"] is None:
    return None
  return tuple(
      jax.ShapeDtypeStruct(p["shape"], p["dtype"], sharding=NamedSharding(layout["mesh"], p["spec"]))
      for p in plans["wgrad_parts"]
  )


def zero_wgrad_partials(m, **plan_kwargs) -> tuple[jax.Array, jax.Array] | None:
  """Zero `(wi, wo)` partials for `experts(..., wgrad_partial_sinks=...)`, or None (see `wgrad_partial_sds`)."""
  sds = wgrad_partial_sds(m, **plan_kwargs)
  if sds is None:
    return None
  return tuple(
      _pin_sharding(jnp.zeros(s.shape, s.dtype), s.sharding.mesh, s.sharding.spec, m.config.shard_mode) for s in sds
  )


def experts(
    m,
    moe_in_ref: jax.Array,
    x_val_ag: jax.Array,
    x_scale_ag: jax.Array | None,
    route_ag: TeRouteAg,
    *,
    input_ids: jax.Array | None = None,
    fsdp_weights_prefetched: bool = False,
    wi_already_gathered: bool = False,
    wo_already_gathered: bool = False,
    return_wgrad_hooks: bool = False,
    wgrad_partial_sinks: tuple[jax.Array, jax.Array] | None = None,
):
  """Runs per-shard TE grouped FFN (MXFP8 cuDNN GLU or BF16/MXFP8 grouped GEMM).

  Single-reduction expert wgrad accumulation across microbatches (FSDP and/or data > 1, see
  `wgrad_partial_sds`):
    * `wgrad_partial_sinks=(sink_wi, sink_wo)` (zero partials from `zero_wgrad_partials`): the backward
      skips the cross-rank weight-grad reduction, returns this microbatch's unreduced `(wi, wo)` partials as
      the sinks' cotangents, and returns zero cotangents for `wi` / `wo`.
    * `return_wgrad_hooks=True`: also returns `hooks = ((wi, carrier_wi), (wo, carrier_wo))`, where each
      zero-valued carrier has the partial's spec; its incoming cotangent (the other microbatch's partial) is
      added to this microbatch's local weight grad before the single `psum(data)` / `psum_scatter(fsdp)`.
      `hooks` is `()` when the layout needs no cross-rank weight-grad reduction.
  """
  del input_ids
  from maxtext.layers import moe as moe_mod  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.sharding import global_shard_guard  # pylint: disable=import-outside-toplevel

  if not m.config.te_gmm_quantization:
    raise ValueError("te_moe_block=True requires te_gmm_quantization (te_no_quant or te_mxfp8).")
  if m.wi_scale is not None or m.wo_scale is not None:
    raise ValueError("te_moe_block=True does not support separate FP8 weight scales (wi_scale/wo_scale).")

  layout = _ep_layout(m)
  mesh = layout["mesh"]
  shard_mode = m.config.shard_mode
  ep_axis = layout["ep_axis"]
  ep_size = layout["ep_size"]
  fsdp_axis = layout["fsdp_resource"] if layout["fsdp_size"] > 1 else None
  data_axis = layout["dp_resource"] if layout["data_size"] > 1 else None
  ep3_spec = layout["ep3_spec"]
  ep2_spec = layout["ep2_spec"]
  batch_pspec_axis = layout["batch_pspec_axis"]

  if m.config.custom_mesh_and_rule == ctypes.CustomRule.EXPERT_ON_FSDP_EP:
    if ep_axis != "expert":
      raise ValueError("TE expert FSDP sharding currently requires the standard expert mesh axis.")
    if m.num_experts % (ep_size * layout["fsdp_size"]) != 0:
      raise ValueError(f"num_experts={m.num_experts} must be divisible by EP x FSDP={ep_size * layout['fsdp_size']}.")
  if m.num_experts % ep_size != 0:
    raise ValueError(f"num_experts={m.num_experts} must be divisible by EP size={ep_size}.")
  num_local_experts = m.num_experts // ep_size

  compute_dtype = moe_in_ref.dtype
  hidden = moe_in_ref.shape[-1]
  plans = _expert_weight_plans(
      m,
      layout,
      fsdp_weights_prefetched=fsdp_weights_prefetched,
      wi_already_gathered=wi_already_gathered,
      wo_already_gathered=wo_already_gathered,
  )
  wi_param = plans["wi_param"]
  wo_param = plans["wo_param"]
  quantizer_sets = plans["quantizer_sets"]
  quant_before_fsdp_ag = plans["quant_before_fsdp_ag"]
  wi_plan = plans["wi_plan"]
  wo_plan = plans["wo_plan"]
  wgrad_parts = plans["wgrad_parts"]
  use_carriers = bool(return_wgrad_hooks) and wgrad_parts is not None
  use_sinks = wgrad_partial_sinks is not None
  if use_sinks and wgrad_parts is None:
    raise ValueError("wgrad_partial_sinks requires a TE MoE layout whose expert weight grads reduce across ranks.")

  has_bias = bool(m.config.mlp_bias)
  wi_0_bias = jnp.asarray(m.wi_0_bias[...], compute_dtype) if has_bias else None
  wi_1_bias = jnp.asarray(m.wi_1_bias[...], compute_dtype) if has_bias else None
  wo_bias = jnp.asarray(m.wo_bias[...], compute_dtype) if has_bias else None

  native_layout = _native_fc1_layout(m)
  use_cudnn_jax_fusion = _should_use_cudnn_glu_fusion(
      m,
      hidden=hidden,
      wi_shape=wi_param.shape,
      compute_dtype=compute_dtype,
      num_local_experts=num_local_experts,
      has_fc1_bias=has_bias,
      quantizer_sets=quantizer_sets,
  )
  if native_layout and not use_cudnn_jax_fusion:
    raise ValueError(
        "te_moe_cudnn_native_weight_layout=True requires the fused cuDNN GLU, which is unavailable here (it needs"
        " SiLU/SiTU, MXFP8 grouped quantizers, a BF16/FP16 compute dtype, SM100 or newer and a cuDNN Frontend with"
        " the JAX grouped GLU)."
    )

  # Checkpoint dispatched activations before the custom_vjp so `batch_split`'s
  # `preserve_named_inputs={"te_moe_dispatch_remat_location"}` enables
  # `skip_dispatch_remat=True` under `device`/`offload` while rematerializing
  # under `remat`.
  x_val_ag = adc.checkpoint_name(x_val_ag, "te_moe_dispatch_remat_location")
  if x_scale_ag is not None:
    x_scale_ag = adc.checkpoint_name(x_scale_ag, "te_moe_dispatch_remat_location")

  wi_dtype = wi_param.dtype
  wo_dtype = wo_param.dtype
  activation_type = m.config.mlp_activations[0]
  ep_spec_axis = layout["ep_spec_axis"]
  w0b_plan = _bias_plan_for_ffn(wi_0_bias, layout=layout, shard_mode=shard_mode) if has_bias else None
  w1b_plan = _bias_plan_for_ffn(wi_1_bias, layout=layout, shard_mode=shard_mode) if has_bias else None
  wob_plan = _bias_plan_for_ffn(wo_bias, layout=layout, shard_mode=shard_mode) if has_bias else None
  token_buffer_spec = P(batch_pspec_axis)
  token_matrix_spec = P(batch_pspec_axis, None)
  expert_buffer_spec = P(ep_spec_axis)
  residuals_spec = (
      token_buffer_spec,
      expert_buffer_spec,
      token_matrix_spec,
      token_matrix_spec,
      token_buffer_spec,
      expert_buffer_spec,
      ep2_spec,
  )

  def _run_fwd(xv, xs, rw, tc, wi, wo, w0b, w1b, wob):
    wi_in = jax.sharding.reshard(wi, NamedSharding(mesh, wi_plan["in_spec"])) if wi_plan["reshard_before_shmap"] else wi
    wo_in = jax.sharding.reshard(wo, NamedSharding(mesh, wo_plan["in_spec"])) if wo_plan["reshard_before_shmap"] else wo

    in_specs = [ep3_spec, ep2_spec, ep2_spec, wi_plan["in_spec"], wo_plan["in_spec"]]
    in_args = [xv, rw, tc, wi_in, wo_in]
    has_scale = xs is not None
    if has_scale:
      in_specs.append(ep3_spec)
      in_args.append(xs)
    if has_bias:
      w0b_in = (
          jax.sharding.reshard(w0b, NamedSharding(mesh, w0b_plan["in_spec"])) if w0b_plan["reshard_before_shmap"] else w0b
      )
      w1b_in = (
          jax.sharding.reshard(w1b, NamedSharding(mesh, w1b_plan["in_spec"])) if w1b_plan["reshard_before_shmap"] else w1b
      )
      wob_in = (
          jax.sharding.reshard(wob, NamedSharding(mesh, wob_plan["in_spec"])) if wob_plan["reshard_before_shmap"] else wob
      )
      in_specs.extend([w0b_plan["in_spec"], w1b_plan["in_spec"], wob_plan["in_spec"]])
      in_args.extend([w0b_in, w1b_in, wob_in])

    def _body(*args):
      r_tok, r_w, t_cnt, l_wi, l_wo, *rest = args
      r_scale = rest.pop(0) if has_scale else None
      l_w0b, l_w1b, l_wob = rest if has_bias else (None, None, None)
      return _ffn_fwd_per_shard(
          r_tok,
          r_scale,
          r_w,
          t_cnt,
          l_wi,
          l_wo,
          l_w0b,
          l_w1b,
          l_wob,
          quantizer_sets=quantizer_sets,
          compute_dtype=compute_dtype,
          num_local_experts=num_local_experts,
          activation_type=activation_type,
          use_cudnn_jax_fusion=use_cudnn_jax_fusion,
          native_layout=native_layout,
          quant_before_fsdp_ag=quant_before_fsdp_ag,
          fsdp_axis=fsdp_axis,
          fsdp_size=layout["fsdp_size"],
          wi_gather_axis=wi_plan["gather_axis"],
          wo_gather_axis=wo_plan["gather_axis"],
      )

    return jax.shard_map(
        _body,
        mesh=mesh,
        in_specs=tuple(in_specs),
        out_specs=(ep3_spec, residuals_spec),
        check_vma=False,
    )(*in_args)

  def _zero_carriers():
    if not use_carriers:
      return ()
    return tuple(_pin_sharding(jnp.zeros(p["shape"], p["dtype"]), mesh, p["spec"], shard_mode) for p in wgrad_parts)

  @jax.custom_vjp
  def _te_ffn_vjp(xv, xs, rw, tc, wi, wo, w0b, w1b, wob, sinks):
    del sinks
    eo, _ = _run_fwd(xv, xs, rw, tc, wi, wo, w0b, w1b, wob)
    return eo, _zero_carriers()

  def _te_ffn_fwd(xv, xs, rw, tc, wi, wo, w0b, w1b, wob, sinks):
    del sinks
    eo, ffn_res = _run_fwd(xv, xs, rw, tc, wi, wo, w0b, w1b, wob)
    return (eo, _zero_carriers()), (ffn_res, rw)

  def _te_ffn_bwd(res, g):
    g_eo, g_carriers = g
    ffn_res, rw = res
    g_eo = _pin_sharding(g_eo.astype(compute_dtype), mesh, ep3_spec, shard_mode)

    acc_specs = tuple(p["spec"] for p in wgrad_parts) if use_carriers else ()
    acc_args = (
        tuple(_pin_sharding(c.astype(p["dtype"]), mesh, p["spec"], shard_mode) for c, p in zip(g_carriers, wgrad_parts))
        if use_carriers
        else ()
    )
    base_specs = (ep3_spec, *residuals_spec, ep2_spec)
    bwd_in_specs = (*base_specs, *acc_specs)
    bwd_in_args = (g_eo, *ffn_res, rw, *acc_args)
    bwd_out_specs = (
        ep3_spec,
        ep2_spec,
        wgrad_parts[0]["spec"] if use_sinks else wi_plan["bwd_out_spec"],
        wgrad_parts[1]["spec"] if use_sinks else wo_plan["bwd_out_spec"],
        w0b_plan["bwd_out_spec"] if has_bias else None,
        w1b_plan["bwd_out_spec"] if has_bias else None,
        wob_plan["bwd_out_spec"] if has_bias else None,
    )

    def _bwd_body(*args):
      base_args, acc_local = args[: len(base_specs)], args[len(base_specs) :]
      # pylint: disable-next=no-value-for-parameter
      d_sx, d_rw, d_wi, d_wo, d_w0b, d_w1b, d_wob = _ffn_bwd_per_shard(
          *base_args,
          quantizer_sets=quantizer_sets,
          activation_type=activation_type,
          has_bias=has_bias,
          use_cudnn_jax_fusion=use_cudnn_jax_fusion,
          native_layout=native_layout,
      )
      if use_carriers:
        # Fold the other microbatch's unreduced partial in before the single reduction.
        d_wi = (d_wi.astype(jnp.float32) + acc_local[0][0].astype(jnp.float32)).astype(d_wi.dtype)
        d_wo = (d_wo.astype(jnp.float32) + acc_local[1][0].astype(jnp.float32)).astype(d_wo.dtype)
      if use_sinks:
        d_wi = d_wi[None].astype(wgrad_parts[0]["dtype"])
        d_wo = d_wo[None].astype(wgrad_parts[1]["dtype"])
      else:
        d_wi = _reduce_weight_grad(
            d_wi,
            bwd_mode=wi_plan["bwd_mode"],
            bwd_scatter_axis=wi_plan["bwd_scatter_axis"],
            fsdp_axis=fsdp_axis,
            data_axis=data_axis,
            reduce_data=wi_plan["reduce_data"],
        ).astype(wi_dtype)
        d_wo = _reduce_weight_grad(
            d_wo,
            bwd_mode=wo_plan["bwd_mode"],
            bwd_scatter_axis=wo_plan["bwd_scatter_axis"],
            fsdp_axis=fsdp_axis,
            data_axis=data_axis,
            reduce_data=wo_plan["reduce_data"],
        ).astype(wo_dtype)
      if has_bias:
        d_w0b = _reduce_weight_grad(
            d_w0b,
            bwd_mode=w0b_plan["bwd_mode"],
            bwd_scatter_axis=w0b_plan["bwd_scatter_axis"],
            fsdp_axis=fsdp_axis,
            data_axis=data_axis,
            reduce_data=w0b_plan["reduce_data"],
        ).astype(compute_dtype)
        d_w1b = _reduce_weight_grad(
            d_w1b,
            bwd_mode=w1b_plan["bwd_mode"],
            bwd_scatter_axis=w1b_plan["bwd_scatter_axis"],
            fsdp_axis=fsdp_axis,
            data_axis=data_axis,
            reduce_data=w1b_plan["reduce_data"],
        ).astype(compute_dtype)
        d_wob = _reduce_weight_grad(
            d_wob,
            bwd_mode=wob_plan["bwd_mode"],
            bwd_scatter_axis=wob_plan["bwd_scatter_axis"],
            fsdp_axis=fsdp_axis,
            data_axis=data_axis,
            reduce_data=wob_plan["reduce_data"],
        ).astype(compute_dtype)
      return d_sx.astype(compute_dtype), d_rw.astype(jnp.float32), d_wi, d_wo, d_w0b, d_w1b, d_wob

    d_sx, d_rw, d_wi, d_wo, d_w0b, d_w1b, d_wob = jax.shard_map(
        _bwd_body,
        mesh=mesh,
        in_specs=bwd_in_specs,
        out_specs=bwd_out_specs,
        check_vma=False,
    )(*bwd_in_args)
    if use_sinks:
      # The unreduced partials leave through the sinks; `wi` / `wo` get zero cotangents here.
      return d_sx, None, d_rw, None, None, None, None, None, None, (d_wi, d_wo)
    if wi_plan["bwd_reshard_spec"] is not None:
      d_wi = jax.sharding.reshard(d_wi, NamedSharding(mesh, wi_plan["bwd_reshard_spec"]))
    if wo_plan["bwd_reshard_spec"] is not None:
      d_wo = jax.sharding.reshard(d_wo, NamedSharding(mesh, wo_plan["bwd_reshard_spec"]))
    if has_bias:
      if w0b_plan["bwd_reshard_spec"] is not None:
        d_w0b = jax.sharding.reshard(d_w0b, NamedSharding(mesh, w0b_plan["bwd_reshard_spec"]))
      if w1b_plan["bwd_reshard_spec"] is not None:
        d_w1b = jax.sharding.reshard(d_w1b, NamedSharding(mesh, w1b_plan["bwd_reshard_spec"]))
      if wob_plan["bwd_reshard_spec"] is not None:
        d_wob = jax.sharding.reshard(d_wob, NamedSharding(mesh, wob_plan["bwd_reshard_spec"]))
    # Returning bfloat16 d_sx for float8_e4m3fn x_val_ag and None for float8_e8m0fnu
    # x_scale_ag (and int32 token_counts) passes JAX custom_vjp cleanly.
    return d_sx, None, d_rw, None, d_wi, d_wo, d_w0b, d_w1b, d_wob, None

  _te_ffn_vjp.defvjp(_te_ffn_fwd, _te_ffn_bwd)

  with global_shard_guard(layout["mesh_resource"]):
    expert_outputs, carriers = _te_ffn_vjp(
        x_val_ag,
        x_scale_ag,
        route_ag.recv_topk_weights,
        route_ag.token_counts,
        wi_param,
        wo_param,
        wi_0_bias,
        wi_1_bias,
        wo_bias,
        None if wgrad_partial_sinks is None else tuple(wgrad_partial_sinks),
    )

  expert_outputs = _pin_sharding(expert_outputs, mesh, ep3_spec, shard_mode)
  aux = moe_mod.BatchSplitExpertsAux(
      counts=route_ag.expert_counts,
      has_overflow=None,
      te_total_recv_tokens=route_ag.total_recv_tokens,
      te_recv_capacity=route_ag.recv_capacity,
  )
  if return_wgrad_hooks:
    hooks = ((_fc1_param(m)[...], carriers[0]), (m.wo[...], carriers[1])) if use_carriers else ()
    return expert_outputs, None, aux, hooks
  return expert_outputs, None, aux


# =============================================================================
# Stage 4, 5, 6: Combine, Combine BWD, Dispatch BWD
# =============================================================================


def combine(
    m,
    y_partial: jax.Array,
    moe_in_ref: jax.Array,
    *,
    route_ag: TeRouteAg,
    out_sharding: NamedSharding | None = None,
) -> jax.Array:
  """Unweighted TE NCCL-EP combine (top-k weights were applied inside experts)."""
  from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.sharding import global_shard_guard  # pylint: disable=import-outside-toplevel

  layout = _ep_layout(m)
  mesh = layout["mesh"]
  shard_mode = m.config.shard_mode
  ep3_spec = layout["ep3_spec"]
  b_mb, seq_len = moe_in_ref.shape[:2]
  use_cudnn_fusion = not bool(getattr(m.config, "te_moe_disable_cudnn_gmm_fusion", False))
  alignment = _CUDNN_JAX_ALIGN_SIZE if use_cudnn_fusion else _ALIGN_SIZE
  cfg = _make_ep_layer_config(tex, m.num_experts_per_tok, alignment)
  out_pspec = layout["out_partition_spec"]

  y_partial = _pin_sharding(y_partial.astype(m.dtype), mesh, ep3_spec, shard_mode)

  def _combine_body(h_mem, y_p):
    if _te_ep_compile_only(layout):
      return _compile_only_ep_output((b_mb, seq_len, y_p.shape[-1]), y_p.dtype, h_mem, y_p)
    return tex.ep_combine_fwd(cfg, h_mem, y_p, num_local_tokens=(b_mb, seq_len), out_partition_spec=out_pspec)

  with global_shard_guard(layout["mesh_resource"]):
    output = _call_in_auto_axes(
        _combine_body,
        (route_ag.handle_mem, y_partial),
        mesh=mesh,
        out_sharding=NamedSharding(mesh, ep3_spec),
    )

  output = output.astype(m.dtype)
  if out_sharding is not None:
    if shard_mode == ShardMode.EXPLICIT and _explicit_mesh_axes(mesh):
      output = jax.sharding.reshard(output, out_sharding)
    else:
      output = jax.lax.with_sharding_constraint(output, out_sharding)
  else:
    output = _pin_sharding(output, mesh, ep3_spec, shard_mode)
    output = _match_sharding(output, moe_in_ref, mesh, shard_mode)
  return output


def combine_bwd(
    m,
    g_out: jax.Array,
    moe_in_ref: jax.Array,
    *,
    route_ag: TeRouteAg,
) -> jax.Array:
  """Backward of TE NCCL-EP combine using saved `handle_mem` (no dispatch_remat wait)."""
  del moe_in_ref
  from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.sharding import global_shard_guard  # pylint: disable=import-outside-toplevel

  layout = _ep_layout(m)
  mesh = layout["mesh"]
  shard_mode = m.config.shard_mode
  ep3_spec = layout["ep3_spec"]
  use_cudnn_fusion = not bool(getattr(m.config, "te_moe_disable_cudnn_gmm_fusion", False))
  alignment = _CUDNN_JAX_ALIGN_SIZE if use_cudnn_fusion else _ALIGN_SIZE
  cfg = _make_ep_layer_config(tex, m.num_experts_per_tok, alignment)
  # Matches recv_tokens.shape[-2] for both EP>1 (bootstrap cap) and EP=1 (local bound).
  recv_pr = int(route_ag.recv_topk_weights.shape[-1])

  g_out = _pin_sharding(g_out.astype(m.dtype), mesh, ep3_spec, shard_mode)

  def _combine_bwd_body(h_mem, g_o):
    if _te_ep_compile_only(layout):
      num_procs = layout["dp_size"] * layout["ep_size"]
      return _compile_only_ep_output((num_procs, recv_pr, g_o.shape[-1]), g_o.dtype, h_mem, g_o)
    return tex.ep_combine_bwd(cfg, h_mem, g_o, recv_pr)

  with global_shard_guard(layout["mesh_resource"]):
    g_expert = _call_in_auto_axes(
        _combine_bwd_body,
        (route_ag.handle_mem, g_out),
        mesh=mesh,
        out_sharding=NamedSharding(mesh, ep3_spec),
    )

  return _pin_sharding(g_expert.astype(m.dtype), mesh, ep3_spec, shard_mode)


def dispatch_bwd(
    m,
    moe_in: jax.Array,
    route_in: TeRouteIn,
    g_x_val_ag: jax.Array,
    g_route_ag_diff: tuple[jax.Array, ...],
    *,
    route_ag: TeRouteAg,
) -> tuple[jax.Array, tuple[jax.Array]]:
  """Backward of TE NCCL-EP dispatch returning `(d_moe_in, (d_topk_weights,))`."""
  from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel
  from transformer_engine.jax.sharding import global_shard_guard  # pylint: disable=import-outside-toplevel

  layout = _ep_layout(m)
  mesh = layout["mesh"]
  shard_mode = m.config.shard_mode
  ep3_spec = layout["ep3_spec"]
  ep2_spec = layout["ep2_spec"]
  b_mb, seq_len = moe_in.shape[:2]
  use_cudnn_fusion = not bool(getattr(m.config, "te_moe_disable_cudnn_gmm_fusion", False))
  alignment = _CUDNN_JAX_ALIGN_SIZE if use_cudnn_fusion else _ALIGN_SIZE
  cfg = _make_ep_layer_config(tex, m.num_experts_per_tok, alignment)
  out_pspec = layout["out_partition_spec"]

  (d_recv_w,) = g_route_ag_diff
  g_x_val_ag = _pin_sharding(g_x_val_ag.astype(m.dtype), mesh, ep3_spec, shard_mode)
  d_recv_w = _pin_sharding(d_recv_w.astype(jnp.float32), mesh, ep2_spec, shard_mode)

  def _dispatch_bwd_body(h_mem, g_x, g_rw):
    if _te_ep_compile_only(layout):
      return (
          _compile_only_ep_output((b_mb, seq_len, g_x.shape[-1]), g_x.dtype, h_mem, g_x, g_rw),
          _compile_only_ep_output((b_mb, seq_len, m.num_experts_per_tok), jnp.float32, h_mem, g_x, g_rw),
      )
    return tuple(
        tex.ep_dispatch_bwd(cfg, h_mem, g_x, g_rw, num_local_tokens=(b_mb, seq_len), out_partition_spec=out_pspec)
    )

  with global_shard_guard(layout["mesh_resource"]):
    sh3 = NamedSharding(mesh, ep3_spec)
    d_x, d_topk_w = _call_in_auto_axes(
        _dispatch_bwd_body,
        (route_ag.handle_mem, g_x_val_ag, d_recv_w),
        mesh=mesh,
        out_sharding=(sh3, sh3),
    )

  d_x = _pin_sharding(d_x.astype(moe_in.dtype), mesh, ep3_spec, shard_mode)
  d_topk_w = _pin_sharding(d_topk_w.astype(route_in.topk_weights.dtype), mesh, ep3_spec, shard_mode)
  d_x = _match_sharding(d_x, moe_in, mesh, shard_mode)
  d_topk_w = _match_sharding(d_topk_w, route_in.topk_weights, mesh, shard_mode)
  return d_x, (d_topk_w,)
