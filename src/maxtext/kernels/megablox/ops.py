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

"""Grouped matrix multiplication operations with custom VJPs."""

# pylint: disable=too-many-positional-arguments

from collections.abc import Callable
import dataclasses
import functools
import inspect
from typing import Any, List, Literal, NamedTuple, Tuple
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from maxtext.kernels.megablox import backend
from maxtext.kernels.megablox import pallas_fused_quant
from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as gmm_v2
from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as tgmm_v2
from maxtext.kernels.ragged import ragged_sort_tc
from maxtext.layers import quantizations
import qwix
import qwix.pallas as qpl
import tokamax

# Upstream routes activate only on tokamax >= 0.0.18 (first release with gmm_fuser / op_fusion);
# older versions (e.g. decoupled-requirements.txt pinning tokamax==0.0.12) fall back to the fork.
try:
  from tokamax._src.ops.gmm_v2 import gmm_fuser  # pylint: disable=g-import-not-at-top
  from tokamax._src.ops.gmm_v2 import gmm_v2 as tokamax_gmm_v2  # pylint: disable=g-import-not-at-top
  from tokamax._src.ops.gmm_v2 import tgmm_v2 as tokamax_tgmm_v2  # pylint: disable=g-import-not-at-top
  from tokamax.ops import op_fusion  # pylint: disable=g-import-not-at-top
except ImportError:
  gmm_fuser, tokamax_gmm_v2, tokamax_tgmm_v2, op_fusion = None, None, None, None


DLHS_RAGGED_DOT_DIM_NUMS = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(([1], [2]), ([], [])),
    lhs_ragged_dimensions=[0],
    rhs_group_dimensions=[0],
)

DRHS_RAGGED_DOT_DIM_NUMS = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(([0], [0]), ([], [])),
    lhs_ragged_dimensions=[0],
    rhs_group_dimensions=[],
)


class TcUnsortCfg(NamedTuple):
  """Static config to fuse the TC unsort-reduce (and optionally the EP combine) into the GMM custom VJP.

  The forward reduces the GMM's expert-slot rows back to token order; the backward quantizes the smaller
  token-order cotangent first and gathers it into expert slots afterwards.
  """

  unpadded_cap: int  # GMM output rows that hold expert slots; the rest is tile padding.
  num_out_tokens: int
  topk: int
  blocks: tuple  # ragged_sort_tc blocks: (gather_block_size, flatten_block_size, keep_3d, tokens_3d).
  mask_padding: bool
  combine_rs_cfg: tuple[str, int] | None = None  # (ep_axis_name, seq_len): also fuse the EP psum_scatter.


def gmm(
    lhs: jnp.ndarray,
    rhs: jnp.ndarray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    preferred_element_type: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    tiling: tuple[int, int, int, int, int, int, int, int, int] = (
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
    ),
    group_offset: jnp.ndarray | None = None,
    existing_out: jnp.ndarray | None = None,
    *,
    interpret: bool | None = None,
    lhs_quantize_dtype: Literal[jnp.int4, jnp.int8] | None = None,  # pyrefly: ignore[invalid-literal]
    rhs_quantize_dtype: Literal[jnp.int4, jnp.int8] | None = None,  # pyrefly: ignore[invalid-literal]
    use_qwix_quantization: bool = False,
    use_tokamax_backend: bool = False,
    weight_gather_axes: List[Tuple[str, int]] | None = None,
    lhs_vma_axes: tuple = tuple(),
    rhs_vma_axes: tuple = tuple(),
    # TODO: get rid of the qwix_rule in favor of Qwix's interception feature
    qwix_rule: qwix.QtRule | None = None,
    use_manual_quantization: bool = False,  # used in batchsplit
    use_gmm_v2: bool = False,
    use_gmm_v2_heuristic_tiling: bool = False,
    partial_sum: jnp.ndarray | None = None,
    return_rhs: bool = False,
    return_lhs: bool = False,
    fuse_dlhs_scale: bool = False,
    use_dlhs_transpose_rhs: bool = False,
    flat_fsdp_shard: tuple[int, int, int] | None = None,
    out_is_3d: bool = False,
    fuse_3d_dlhs_ps: bool = False,
    tc_routing: object = None,
    tc_unsort_cfg: TcUnsortCfg | None = None,
    rhs_amax: jnp.ndarray | None = None,
    rhs_scale_kept_axes: tuple[int, ...] = (),
    gmm_v2_tail_chunks: bool = False,
    fwd_rhs_buffer_count: int | None = None,
    rhs_transposed_anchor: jnp.ndarray | None = None,
    use_fused_bwd_quant: bool = False,
):
  """Grouped matrix multiplication operation.

  A 3D lhs ([m, k // 128, 128], e.g. tokens from the TensorCore ragged sort) is
  detected from its rank; `out_is_3d` writes the output as [m, n // 128, 128].
  Both are only supported by the tokamax gmm_v2 backend; the backward pass then
  consumes / produces the matching 3D cotangents without relayout copies. With
  `out_is_3d`, a forward `partial_sum` must also be 3D; with `return_lhs`, the
  cotangent of the returned (3D) lhs is accumulated into the 3D dlhs in place.

  `rhs_amax`: this shard's slice of the whole-weight amax for dynamic QWAG ([1, 1, 1], [1, 1, N] or [E, 1, N]).
  `rhs_scale_kept_axes`: the rhs axes that amax kept; the weight all-gather gathers the scale only along these.
  `gmm_v2_tail_chunks` passes tail_chunks to the gmm_v2 forward and DLHS
  kernels (see pallas_mosaic_tpu_v2_gmm_kernel.gmm_v2).
  `fwd_rhs_buffer_count`: optional VMEM pipeline buffer count (>= 2) for RHS weights in the
  upstream Tokamax gmm_v2 forward kernel (`TileSizes.rhs_buffer_count`).
  `rhs_transposed_anchor`: optional zero-cost `[G, N, K]` anchor that receives `dW^T` directly from
  upstream Tokamax `tgmm_v2(..., transpose_out=True)` in backward while `rhs` receives zero cotangent.
  """
  lhs_ndim = (lhs.qvalue if isinstance(lhs, qpl.QArray) else lhs).ndim
  if (lhs_ndim == 3 or out_is_3d) and not (use_tokamax_backend and use_gmm_v2):
    raise NotImplementedError("3D lhs / out requires use_tokamax_backend=True and use_gmm_v2=True.")
  if fwd_rhs_buffer_count is not None:
    if isinstance(fwd_rhs_buffer_count, bool) or not isinstance(fwd_rhs_buffer_count, int) or fwd_rhs_buffer_count < 2:
      raise ValueError(f"fwd_rhs_buffer_count must be an int >= 2 or None, got {fwd_rhs_buffer_count!r}.")
    if not (use_tokamax_backend and use_gmm_v2):
      raise NotImplementedError("fwd_rhs_buffer_count requires use_tokamax_backend=True and use_gmm_v2=True.")
    if use_gmm_v2_heuristic_tiling:
      raise NotImplementedError("fwd_rhs_buffer_count is not supported with use_gmm_v2_heuristic_tiling=True.")
    if gmm_v2_tail_chunks:
      raise NotImplementedError("fwd_rhs_buffer_count is not supported with gmm_v2_tail_chunks=True.")
  if interpret is None:
    # Default to native (TPU) lowering. `jax.devices()[0]` is NOT the compile TARGET:
    # during train_compile the local backend is CPU (JAX_PLATFORMS=cpu) while the mesh
    # targets tpu7x, and interpret-mode there breaks check_vma (exposes the kernel's
    # internal dynamic_slice VMA) and balloons HBM temporaries. Callers that genuinely
    # run off-TPU (e.g. equiv_chunk_test) pass interpret based on their target mesh.
    interpret = False
  quantization_rule = None
  if use_qwix_quantization:
    # 1. for non-batchsplit, retrieve rule ("gmm") via qwix interception
    #   get_current_rule has to be called outside of the _gmm_fwd function.
    # 2. for batchsplit, explicitly pass the rule
    quantization_rule = qwix_rule if qwix_rule else qpl.get_current_rule("gmm")
    # Only "fp8_full" defines a Qwix rule for GMM.
    # quantization_rule is None when:
    # 1. Quantization scheme does not target GMM (e.g., "fp8", "int8").
    # 2. Module is excluded from quantization (e.g., MTP when quantize_mtp=False).
    if quantization_rule and not isinstance(quantization_rule, qwix.QtRule):
      raise ValueError("Expect a QtRule for quantized training.")
  else:
    # Handcraft a rule that matches the AQT's behavior.
    if lhs_quantize_dtype or rhs_quantize_dtype:
      quantization_rule = qwix.QtRule(
          weight_qtype=rhs_quantize_dtype,
          weight_calibration_method="absmax",
          act_qtype=lhs_quantize_dtype,
          act_calibration_method="absmax",
      )

  if return_rhs and not (use_tokamax_backend and use_gmm_v2):
    # The cotangent of the returned rhs is accumulated into drhs via tgmm_v2 partial_sum,
    # which other backends do not support; they would silently drop it.
    raise ValueError("return_rhs=True requires use_tokamax_backend=True and use_gmm_v2=True.")

  if return_lhs and not (use_tokamax_backend and use_gmm_v2):
    # The cotangent of the returned lhs is accumulated into dlhs via gmm_v2 partial_sum,
    # which other backends do not support; they would silently drop it.
    raise ValueError("return_lhs=True requires use_tokamax_backend=True and use_gmm_v2=True.")

  lhs_dtype = preferred_element_type if isinstance(lhs, qpl.QArray) else lhs.dtype
  rhs_dtype = preferred_element_type if isinstance(rhs, qpl.QArray) else rhs.dtype
  transpose_drhs = rhs_transposed_anchor is not None
  if transpose_drhs:
    if not (use_tokamax_backend and use_gmm_v2):
      raise NotImplementedError("rhs_transposed_anchor requires use_tokamax_backend=True and use_gmm_v2=True.")
    if use_gmm_v2_heuristic_tiling:
      raise NotImplementedError("rhs_transposed_anchor is not supported with use_gmm_v2_heuristic_tiling=True.")
    if weight_gather_axes or flat_fsdp_shard is not None:
      raise NotImplementedError("rhs_transposed_anchor is not supported with weight_gather_axes or flat_fsdp_shard.")
    if return_rhs:
      raise NotImplementedError("rhs_transposed_anchor is not supported with return_rhs=True.")
    if isinstance(rhs, qpl.QArray) or rhs.ndim != 3:
      raise NotImplementedError("rhs_transposed_anchor requires an unquantized 3D rhs array.")
    expected_anchor_shape = (rhs.shape[0], rhs.shape[2], rhs.shape[1])
    if rhs_transposed_anchor.shape != expected_anchor_shape:
      raise ValueError(
          f"rhs_transposed_anchor shape {rhs_transposed_anchor.shape} must match transposed rhs shape"
          f" {expected_anchor_shape}."
      )
    if jnp.dtype(rhs_transposed_anchor.dtype) != jnp.dtype(rhs_dtype):
      raise ValueError(f"rhs_transposed_anchor dtype {rhs_transposed_anchor.dtype} must match rhs dtype {rhs_dtype}.")
    qt_rule = quantization_rule if isinstance(quantization_rule, qwix.QtRule) else None
    if (qt_rule is not None and (qt_rule.act_qtype is not None or qt_rule.bwd_qtype is not None)) or isinstance(
        lhs, qpl.QArray
    ):
      drhs_lhs_dtype = jnp.dtype(
          lhs.qvalue.dtype
          if isinstance(lhs, qpl.QArray)
          else (qt_rule.act_qtype if qt_rule and qt_rule.act_qtype else lhs.dtype)
      )
      drhs_rhs_dtype = jnp.dtype(qt_rule.bwd_qtype if qt_rule and qt_rule.bwd_qtype else preferred_element_type)
      drhs_lhs_bits = jax.dtypes.itemsize_bits(drhs_lhs_dtype)
      drhs_rhs_bits = jax.dtypes.itemsize_bits(drhs_rhs_dtype)
      if drhs_lhs_bits != drhs_rhs_bits or (
          drhs_lhs_bits <= 8
          and jnp.issubdtype(drhs_lhs_dtype, jnp.floating) != jnp.issubdtype(drhs_rhs_dtype, jnp.floating)
      ):
        raise NotImplementedError(
            "rhs_transposed_anchor requires matching bit-widths (and matching int/float kind for <=8-bit) between"
            f" backward drhs lhs ({drhs_lhs_dtype}) and dout ({drhs_rhs_dtype}); non-Qwix quantization leaves"
            " bwd_qtype=None."
        )
  gmm_fwd_bwd = lambda *args: _gmm_fwd(*args)[0]  # pylint: disable=C3001
  gmm_fwd_bwd = jax.custom_vjp(
      gmm_fwd_bwd,
      nondiff_argnums=(3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 25, 27, 28, 29, 31),
  )
  gmm_fwd_bwd.defvjp(
      _gmm_fwd,
      functools.partial(_gmm_bwd, lhs_dtype, rhs_dtype, use_fused_bwd_quant=use_fused_bwd_quant),
  )
  out, lhs_out, rhs_out = gmm_fwd_bwd(
      lhs,
      rhs,
      group_sizes,
      preferred_element_type,
      tiling,
      group_offset,
      existing_out,
      interpret,
      quantization_rule,
      use_tokamax_backend,
      weight_gather_axes,
      use_manual_quantization,
      lhs_vma_axes,
      rhs_vma_axes,
      use_gmm_v2,
      use_gmm_v2_heuristic_tiling,
      partial_sum,
      return_rhs,
      return_lhs,
      fuse_dlhs_scale,
      use_dlhs_transpose_rhs,
      flat_fsdp_shard,
      out_is_3d,
      fuse_3d_dlhs_ps,
      tc_routing,
      tc_unsort_cfg,
      rhs_amax,
      rhs_scale_kept_axes,
      gmm_v2_tail_chunks,
      fwd_rhs_buffer_count,
      rhs_transposed_anchor,
      transpose_drhs,
  )
  if return_lhs and return_rhs:
    return out, lhs_out, rhs_out
  if return_lhs:
    return out, lhs_out
  if return_rhs:
    return out, rhs_out
  return out


def _scale_like(scale: jnp.ndarray, x: jnp.ndarray, dtype) -> jnp.ndarray:
  """Per-tensor scale -> scalar; per-row scale [m, 1, ...] -> [m, 1, ..., 1] broadcastable to x."""
  if scale.size == 1:
    return scale.reshape(()).astype(dtype)
  if x.ndim == 3 or (scale.ndim != x.ndim and scale.size == scale.shape[0]):
    # Per-row scale whose rank may differ from x (3D [m, 1, 1] vs 2D [m, k] or vice versa).
    return scale.reshape(scale.shape[0], *([1] * (x.ndim - 1))).astype(dtype)
  return scale.astype(dtype)


# ==============================================================================
# Forward: FWD GMM
# ==============================================================================


def _gmm_fwd(
    lhs: jnp.ndarray,
    rhs: jnp.ndarray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    preferred_element_type: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    tiling: tuple[int, int, int, int, int, int, int, int, int] = (
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
    ),
    group_offset: jnp.ndarray | None = None,
    existing_out: jnp.ndarray | None = None,
    interpret: bool = False,
    quantization_rule: qwix.QtRule | None = None,
    use_tokamax_backend: bool = False,
    weight_gather_axes: List[Tuple[str, int]] | None = None,
    use_manual_quantization: bool = False,
    lhs_vma_axes: tuple = tuple(),
    rhs_vma_axes: tuple = tuple(),
    use_gmm_v2: bool = False,
    use_gmm_v2_heuristic_tiling: bool = False,
    partial_sum: jnp.ndarray | None = None,
    return_rhs: bool = False,
    return_lhs: bool = False,
    fuse_dlhs_scale: bool = False,
    use_dlhs_transpose_rhs: bool = False,
    flat_fsdp_shard: tuple[int, int, int] | None = None,
    out_is_3d: bool = False,
    fuse_3d_dlhs_ps: bool = False,
    tc_routing: object = None,
    tc_unsort_cfg: TcUnsortCfg | None = None,
    rhs_amax: jnp.ndarray | None = None,
    rhs_scale_kept_axes: tuple[int, ...] = (),
    gmm_v2_tail_chunks: bool = False,
    fwd_rhs_buffer_count: int | None = None,
    rhs_transposed_anchor: jnp.ndarray | None = None,
    transpose_drhs: bool = False,
) -> tuple[
    tuple[jnp.ndarray, jnp.ndarray | qpl.QArray, jnp.ndarray | qpl.QArray | quantizations.Fp8SteWeight],
    tuple[
        jnp.ndarray | qpl.QArray,
        jnp.ndarray | qpl.QArray | quantizations.Fp8SteWeight,
        jnp.ndarray,
        jnp.ndarray | None,
        jnp.ndarray | None,
        bool,
        bool,
        object,
    ],
]:
  """Forward function for GMM VJP.

  - lhs: [m, k] (or [m, k // 128, 128])
  - rhs: [g, k, n]
  - out: [m, n], or [m, n // 128, 128] if out_is_3d

  Always returns (out, lhs, rhs) so the output structure does not depend on return_lhs/return_rhs;
  gmm() drops lhs unless return_lhs=True and rhs unless return_rhs=True.
  """

  del use_dlhs_transpose_rhs, rhs_transposed_anchor, transpose_drhs  # Only affect the custom backward pass.

  # Track whether operands arrived as QArray (e.g. from token all-gather quantization
  # or gathered weights) to return matching cotangent containers in backward pass.
  lhs_is_qarray = isinstance(lhs, qpl.QArray)
  rhs_is_qarray = isinstance(rhs, qpl.QArray)
  if rhs_amax is not None and quantization_rule is not None and quantization_rule.disable_channelwise_axes:
    raise ValueError("rhs_amax (dynamic QWAG) is not supported with disable_channelwise_axes.")
  # Dynamic QWAG: every shard must be quantized with the whole-weight amax.
  if (
      rhs_amax is None
      and not rhs_is_qarray
      and weight_gather_axes
      and use_tokamax_backend
      and quantization_rule
      and quantization_rule.bwd_qtype
      and quantization_rule.weight_qtype
      and quantizations.is_dynamic_qwag_calibration(quantization_rule.weight_calibration_method)
  ):
    raise ValueError("Dynamic (absmax) QWAG needs rhs_amax.")
  qag_weight_calibration_ok = quantization_rule is not None and (
      quantizations.is_static_calibration(quantization_rule.weight_calibration_method) or rhs_amax is not None
  )
  if flat_fsdp_shard is not None:
    if rhs_is_qarray or rhs.ndim != 2 or not weight_gather_axes:
      raise NotImplementedError("flat_fsdp_shard needs a plain 2D rhs block and weight_gather_axes.")
    if any(axis_idx != 0 for _, axis_idx in weight_gather_axes):
      raise ValueError("flat_fsdp_shard: the flat rhs is gathered on dim 0 only.")
    if not (use_tokamax_backend and quantization_rule and quantization_rule.bwd_qtype and qag_weight_calibration_ok):
      raise NotImplementedError(
          "flat_fsdp_shard requires the tokamax QAG path (fixed or dynamic absmax weight calibration, bwd_qtype)."
      )

  # Quantize activation and weight
  if quantization_rule:
    if isinstance(rhs, quantizations.Fp8SteWeight):
      raise NotImplementedError("Fp8SteWeight rhs is not supported with quantization_rule.")
    # pyrefly: ignore[bad-assignment]
    lhs, rhs = _fwd_quantize_activation_and_weight(
        lhs,
        rhs,
        quantization_rule,
        use_gmm_v2,
        use_manual_quantization,
        rhs_is_flat2d=flat_fsdp_shard is not None,
        rhs_amax=rhs_amax,
    )

  # Quantization All-Gather (QAG) for weight: only supported for following conditions
  if (
      use_tokamax_backend
      and quantization_rule
      and quantization_rule.bwd_qtype
      and qag_weight_calibration_ok
      and isinstance(rhs, qpl.QArray)
      and weight_gather_axes
  ):
    # pyrefly: ignore[bad-assignment]
    rhs = _fwd_gather_weight(rhs, weight_gather_axes, gathered_shape=flat_fsdp_shard, scale_kept_axes=rhs_scale_kept_axes)

  # Backend Execution Routing
  if use_tokamax_backend and use_gmm_v2:
    out = _fwd_run_tokamax_v2(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type,
        tiling,
        use_gmm_v2_heuristic_tiling,
        group_offset,
        partial_sum,
        quantization_rule,
        out_is_3d=out_is_3d,
        tail_chunks=gmm_v2_tail_chunks,
        rhs_buffer_count=fwd_rhs_buffer_count,
    )
  else:
    if isinstance(rhs, quantizations.Fp8SteWeight):
      raise NotImplementedError("Fp8SteWeight rhs requires use_tokamax_backend=True and use_gmm_v2=True.")
    if use_tokamax_backend:
      out = _fwd_run_tokamax_v1(lhs, rhs, group_sizes, preferred_element_type, use_manual_quantization)
    else:
      out = _fwd_run_megablox(
          lhs,
          rhs,
          group_sizes,
          preferred_element_type,
          tiling,
          group_offset,
          existing_out,
          interpret,
          lhs_vma_axes,
      )

  if tc_unsort_cfg is not None:
    cfg = tc_unsort_cfg
    out = ragged_sort_tc._gather_reduce(  # pylint: disable=protected-access
        out[: cfg.unpadded_cap], tc_routing, cfg.num_out_tokens, cfg.topk, cfg.blocks
    )
    if cfg.combine_rs_cfg is not None:
      # Reduce-scatter the [tokens, D // 128, 128] combine over EP into the local [batch, seq, D].
      ep_axis_name, seq_len = cfg.combine_rs_cfg
      out = out.reshape(-1, seq_len, *out.shape[1:]).astype(preferred_element_type)
      out = jax.lax.psum_scatter(out, ep_axis_name, scatter_dimension=0, tiled=True)
      out = out.reshape(*out.shape[:2], -1)

  del return_rhs, return_lhs, fuse_dlhs_scale, fuse_3d_dlhs_ps  # Only used by gmm() and _gmm_bwd.
  rhs_res = rhs.without_ste() if isinstance(rhs, quantizations.Fp8SteWeight) else rhs
  return (out, lhs, rhs), (
      lhs,
      rhs_res,
      group_sizes,
      group_offset,
      partial_sum,
      lhs_is_qarray,
      rhs_is_qarray,
      tc_routing,
  )


def _fwd_quantize_activation_and_weight(
    lhs: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray | qpl.QArray,
    quantization_rule: qwix.QtRule,
    use_gmm_v2: bool,
    use_manual_quantization: bool,
    rhs_is_flat2d: bool = False,
    rhs_amax: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray | qpl.QArray, jnp.ndarray | qpl.QArray]:
  """Handles act and weight quantization for GMM forward inputs."""
  if quantization_rule.act_qtype and not isinstance(lhs, qpl.QArray) and not use_gmm_v2:
    lhs = qpl.quantize(
        lhs,
        quantization_rule.act_qtype,
        channelwise_axes=[] if quantization_rule.disable_channelwise_axes else [0],
        # pyrefly: ignore[bad-argument-type]
        calibration_method=quantization_rule.act_calibration_method,
    )

  if quantization_rule.weight_qtype and not isinstance(rhs, qpl.QArray):
    if rhs_amax is not None:
      # Dynamic QWAG: same scale on every shard.
      rhs = quantizations.quantize_with_amax(rhs, quantization_rule.weight_qtype, rhs_amax)
    elif not use_manual_quantization:
      rhs = qpl.quantize(
          rhs,
          quantization_rule.weight_qtype,
          # If only considering the fwd pass, we could also enable channelwise
          # axes for the group axis, i.e., [0, 1 or 2]. However, this makes the
          # bwd pass unable to reuse the scale easily.
          channelwise_axes=(
              []
              if quantization_rule.disable_channelwise_axes
              else ([1] if rhs_is_flat2d else [2])  # flat 2D [rows, cols]: cols is the N axis
          ),
          calibration_method=quantization_rule.weight_calibration_method,
      )
    else:
      rhs = quantizations.manual_quantize(
          rhs,
          quantization_rule.weight_qtype,
          calibration_method=quantization_rule.weight_calibration_method,
      )
  return lhs, rhs


def _fwd_gather_weight(
    rhs: qpl.QArray,
    weight_gather_axes: List[Tuple[str, int]],
    gathered_shape: tuple[int, ...] | None = None,
    scale_kept_axes: tuple[int, ...] = (),
) -> qpl.QArray:
  """Applies QAG (Quantization All-Gather) to RHS weights during forward pass.

  The scale (and zero_point) is gathered too along the gathered axes in `scale_kept_axes` (the axes a dynamic-QWAG
  amax kept); by default it is per-tensor and not gathered.

  With `gathered_shape` (moe_flat_fsdp_weights) the gathered 2D [G * rows, cols]
  qvalue is bitcast to (G, rows, cols) and a per-channel [1, cols] scale to [1, 1, cols].
  """

  def _gather_scale(s, axis_name, axis_idx):
    if s is None or axis_idx not in scale_kept_axes:
      return s
    return jax.lax.all_gather(s, axis_name, axis=axis_idx, tiled=True)

  qvalue, scale, zero_point = rhs.qvalue, rhs.scale, rhs.zero_point
  for axis_name, axis_idx in weight_gather_axes:
    scale = _gather_scale(scale, axis_name, axis_idx)
    zero_point = _gather_scale(zero_point, axis_name, axis_idx)
    qvalue = jax.lax.all_gather(qvalue, axis_name, axis=axis_idx, tiled=True)
  if gathered_shape is None:
    return dataclasses.replace(rhs, qvalue=qvalue, scale=scale, zero_point=zero_point)

  qvalue = qvalue.reshape(gathered_shape)

  def _expand(s):
    if s is None or s.ndim == 0 or s.ndim == len(gathered_shape):
      return s
    return s.reshape((1,) * (len(gathered_shape) - s.ndim) + tuple(s.shape))

  return dataclasses.replace(rhs, qvalue=qvalue, scale=_expand(scale), zero_point=_expand(zero_point))


def _fwd_run_tokamax_v1(
    lhs: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray | qpl.QArray,
    group_sizes: jnp.ndarray,
    preferred_element_type: jnp.dtype,
    use_manual_quantization: bool,
) -> jnp.ndarray:
  """Executes the standard Tokamax GMM V1 for forward pass."""
  # manual_axis_type is for gmm with shard_map check_vma=True, needs tokamax > 0.0.12
  out_kwargs = {}
  if use_manual_quantization:
    # used in batchsplit
    out_kwargs["manual_axis_type"] = jax.sharding.ManualAxisType(varying=frozenset(["data", "fsdp", "expert"]))

  return tokamax.ragged_dot(
      lhs=lhs,
      rhs=rhs,
      group_sizes=group_sizes,
      precision=jax.lax.Precision.DEFAULT,
      preferred_element_type=preferred_element_type,
      # `group_offset` is not yet supported
      group_offset=None,
      implementation="mosaic",
      **out_kwargs,
  )


def _fwd_prepare_rhs_scale(rhs: qpl.QArray) -> jnp.ndarray:
  """Formats and broadcasts rhs scale for the V2 GMM forward kernel."""
  # Target shape: (size_group, num_quant_blocks, 1, size_n)
  G, _, N = rhs.qvalue.shape
  scale = rhs.scale

  if scale.ndim == 2:  # Per-Channel quantization
    rhs_scale = jnp.expand_dims(scale, axis=(1, 2))
  elif scale.ndim == 3:  # Block-wise quantization
    rhs_scale = jnp.expand_dims(scale, axis=2)
  else:  # Per-tensor quantization, (1, 1, 1, 1)
    rhs_scale = scale

  num_quant_blocks = rhs_scale.shape[1] if rhs_scale.ndim > 1 else 1
  return jnp.broadcast_to(rhs_scale, (G, num_quant_blocks, 1, N))


def _fwd_prepare_lhs_scale(quantization_rule: qwix.QtRule | None) -> jax.Array | None:
  """Extracts the static LHS (activation) scale for the GMM v2 forward pass.

  If a static scale is used, GMM v2 requires it to be from a symmetric fixed-range
  calibration (e.g., 'fixed,-max,max' or 'fixed,max'). If no static scale is
  provided, the kernel will compute a dynamic scale on the fly.

  Enforces a default (1, 1) shape for per-tensor quantization kernels.

  Args:
    quantization_rule: The Qwix quantization rule from which to extract the scale.

  Returns:
    The extracted static scale array, or None if not using purely fixed calibration.
  """
  if quantization_rule is None:
    return None

  method = quantization_rule.act_calibration_method
  qtype = quantization_rule.act_qtype

  # Use dynamic quantization, gmm_v2 calculates dynamic scale internally
  if method is None or qtype is None or not method.lower().startswith("fixed"):
    return None

  scale_val = quantizations.get_static_scale(qtype, method)

  return jnp.full((1, 1), scale_val, jnp.float32)


def _to_2d(x: jnp.ndarray) -> jnp.ndarray:
  return x.reshape(x.shape[0], -1) if x.ndim == 3 else x


def _group_offset_1d(group_offset: jnp.ndarray | None) -> jnp.ndarray | None:
  return jnp.atleast_1d(jnp.asarray(group_offset, dtype=jnp.int32)) if group_offset is not None else None


def _tpu_vmem_limit_bytes() -> int | None:
  try:
    # Exceeds Tokamax's 0.90 default: upstream gmm_v2 triple-buffers rhs (~59 MiB total for
    # FP8 512x7168x2048 vs 57.6 MiB at 0.90 on 64 MiB TPU7x).
    return int(0.96 * pltpu.get_tpu_info().vmem_capacity_bytes)
  except ValueError:
    # CPU unit tests without an abstract TPU mesh cannot query TPU VMEM capacity.
    return None


def _is_fuser_aligned_tile(tile_size: int, full_dim: int | None = None, num_lanes: int = 128) -> bool:
  """Returns whether Mosaic accepts fused 3D HBM slices on (M, D0, 128) for `tile_size`."""
  if tile_size <= 0 or (full_dim is not None and full_dim <= 0):
    return False
  return tile_size == full_dim or (tile_size % (8 * num_lanes) == 0 and (full_dim is None or full_dim % tile_size == 0))


def _fn_accepts_kwarg(fn: Any, kwarg: str) -> bool:
  """Returns whether `fn` accepts keyword argument `kwarg` (or arbitrary `**kwargs`)."""
  if fn is None:
    return False
  try:
    params = inspect.signature(fn).parameters
  except (TypeError, ValueError):
    return False
  return kwarg in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _upstream_gmm_supports_rhs_buffer_count(up_gmm: Any) -> bool:
  """Returns whether upstream Tokamax `gmm_v2.TileSizes` accepts `rhs_buffer_count`."""
  tile_sizes_cls = getattr(up_gmm, "TileSizes", None)
  if tile_sizes_cls is None:
    return False
  if dataclasses.is_dataclass(tile_sizes_cls):
    return any(f.name == "rhs_buffer_count" for f in dataclasses.fields(tile_sizes_cls))
  return _fn_accepts_kwarg(tile_sizes_cls, "rhs_buffer_count")


def _upstream_tgmm_supports_transpose_out(up_tgmm: Any, fuser: Any = None) -> bool:
  """Returns whether upstream Tokamax `tgmm_v2` (and optional `gmm_fuser.tgmm_v2_fusible`) accepts `transpose_out`."""
  if not _fn_accepts_kwarg(getattr(up_tgmm, "tgmm_v2", None), "transpose_out"):
    return False
  if fuser is not None and not _fn_accepts_kwarg(getattr(fuser, "tgmm_v2_fusible", None), "transpose_out"):
    return False
  return True


def align_to(x: int, a: int) -> int:
  """Rounds `x` up to the nearest multiple of `a`."""
  return ((x + a - 1) // a) * a


def make_gmm_v2_tile_sizes(tile_m: int, tile_k: int, tile_n: int):
  """Constructs upstream Tokamax `TileSizes` when available, else forked `TileSizes`."""
  if tokamax_gmm_v2 is not None:
    return tokamax_gmm_v2.TileSizes(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=tile_m)
  return gmm_v2.TileSizes(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n)


def _require_upstream_kwargs(names, *fns: Any) -> None:
  """Raises NotImplementedError unless every upstream Tokamax function in `fns` accepts all keyword `names`."""
  if missing := sorted({name for fn in fns for name in names if not _fn_accepts_kwarg(fn, name)}):
    raise NotImplementedError(f"Upstream Tokamax gmm_v2 / gmm_fuser lacks {missing} (requires tokamax > 0.0.18).")


def _require_native_fp8_matmul_support(op_name: str, *, k_dim: int | None = None) -> None:
  """Fails fast if the active TPU target does not support native `float8_e4m3fn x float8_e4m3fn` matmuls."""
  try:
    tpu_info = pltpu.get_tpu_info()
  except ValueError:
    return  # CPU unit tests without an abstract TPU mesh do not expose TPU info.
  if not tpu_info.is_matmul_supported(jnp.float8_e4m3fn, jnp.float8_e4m3fn):
    raise NotImplementedError(
        f"{op_name} requires TPU hardware with native float8_e4m3fn x float8_e4m3fn matmul support (e.g. TPU7x), "
        f"but target TPU {getattr(tpu_info, 'chip_version', tpu_info)!r} does not support it."
    )
  mxu_cols = getattr(tpu_info, "mxu_column_size", None)
  if k_dim is not None and mxu_cols is not None and k_dim < mxu_cols:
    raise ValueError(
        f"{op_name} native FP8 forward requires contracting dim K >= {mxu_cols} (TPU MXU column size), got {k_dim}."
    )


def _upstream_supports_row_lhs_scale(up_gmm: Any, fuser: Any = None) -> bool:
  """Returns whether upstream Tokamax `gmm_v2` (and optional `gmm_fuser`) supports per-row `lhs_scale`."""
  input_cfgs_cls = getattr(up_gmm, "InputConfigs", None)
  has_row_scale = (
      isinstance(input_cfgs_cls, type)
      and dataclasses.is_dataclass(input_cfgs_cls)
      and any(f.name == "is_row_scale" for f in dataclasses.fields(input_cfgs_cls))
  )
  if not has_row_scale:
    return False
  return fuser is None or _fn_accepts_kwarg(getattr(fuser, "gmm_v2_fusible", None), "lhs_scale")


def _is_row_scale(scale: jnp.ndarray, size_m: int) -> bool:
  """Returns whether `scale` is a per-row scale matching `size_m` (`(M,)`, `(M, 1)`, or `(M, 1, ...)`)."""
  return size_m > 0 and scale.ndim >= 1 and scale.shape == (size_m,) + (1,) * (scale.ndim - 1)


def _require_upstream_row_lhs_scale(up_gmm: Any, fuser: Any) -> None:
  """Raises NotImplementedError unless upstream Tokamax `gmm_v2` / `gmm_fuser` supports per-row `lhs_scale`."""
  if fuser is None or not _upstream_supports_row_lhs_scale(up_gmm, fuser):
    raise NotImplementedError(
        "Pre-quantized Fp8SteTokens in gmm_silu requires upstream Tokamax `gmm_v2` and `gmm_fuser` with "
        "per-row `lhs_scale` (`InputConfigs.is_row_scale`, tokamax > 0.0.18)."
    )


def _fp8_rhs_scale(rhs: quantizations.Fp8SteWeight) -> jnp.ndarray:
  """The `[G, 1, N]` scale of an `Fp8SteWeight` as Tokamax `gmm_v2`'s `[G, 1, 1, N]` float32 `rhs_scale`."""
  return rhs.scale[:, :, None, :].astype(jnp.float32)


def _fp8_rhs_kwargs(
    rhs: quantizations.Fp8SteWeight,
    *,
    op_name: str = "gmm",
    tile_k: int | None = None,
) -> dict[str, Any]:
  """Static upstream Tokamax `gmm_v2` kwargs (incl. `maybe_quantize_lhs`) for an `Fp8SteWeight` rhs."""
  if rhs.native:
    k_dim, block_size = int(rhs.shape[1]), int(rhs.lhs_quant_block_size)
    _require_native_fp8_matmul_support(op_name, k_dim=k_dim)
    if block_size > 0 and tile_k is not None and tile_k < k_dim and tile_k % block_size != 0:
      raise ValueError(
          f"{op_name} requires tile_k ({tile_k}) == K ({k_dim}) or divisible by lhs_quant_block_size ({block_size})."
      )
    return {
        "maybe_quantize_lhs": True,
        "lhs_quant_block_size": block_size,
        "lhs_f32_scale": bool(rhs.lhs_f32_scale),
        "acc_dtype": jnp.dtype(rhs.acc_dtype),
    }
  return {"maybe_quantize_lhs": False, "dequant_rhs_in_vmem": True, "rhs_dequant_dtype": jnp.dtype(rhs.dtype)}


def _can_use_rhs_contract_scale(
    dlhs_transpose: bool,
    heuristic: bool,
    tiling: tuple[int, ...],
    rhs_shape: tuple[int, ...],
) -> bool:
  """Returns whether upstream Tokamax `rhs_contract_scale` can dequantize `[G, N, K]` codes in VMEM during DLHS."""
  if not dlhs_transpose or heuristic:
    return False
  tile_k, tile_n = int(tiling[4]), int(tiling[5])
  size_n, size_k = int(rhs_shape[1]), int(rhs_shape[2])
  return (
      tile_n > 0
      and tile_k > 0
      and tile_n % 32 == 0
      and tile_k % 128 == 0
      and size_n % tile_n == 0
      and size_k % tile_k == 0
  )


def _upstream_tiles(
    tile_info: Any,
    up_gmm: Any,
    rhs_buffer_count: int | None = None,
):
  """Converts MaxText TileSizes into upstream Tokamax `gmm_v2.TileSizes`."""
  kwargs: dict[str, Any] = {
      "tile_m": tile_info.tile_m,
      "tile_k": tile_info.tile_k,
      "tile_n": tile_info.tile_n,
      "bucket_base": getattr(tile_info, "bucket_base", tile_info.tile_m),
  }
  if rhs_buffer_count is not None:
    if isinstance(rhs_buffer_count, bool) or not isinstance(rhs_buffer_count, int) or rhs_buffer_count < 2:
      raise ValueError(f"rhs_buffer_count must be an int >= 2 or None, got {rhs_buffer_count!r}.")
    if not _upstream_gmm_supports_rhs_buffer_count(up_gmm):
      raise NotImplementedError(
          "rhs_buffer_count requires an upstream Tokamax whose gmm_v2.TileSizes supports `rhs_buffer_count`"
          " (tokamax > 0.0.18)."
      )
    kwargs["rhs_buffer_count"] = rhs_buffer_count
  return up_gmm.TileSizes(**kwargs)


def _fork_tiles(tile_info: Any) -> gmm_v2.TileSizes:
  """Converts upstream or forked `TileSizes` into forked `gmm_v2.TileSizes`."""
  if isinstance(tile_info, gmm_v2.TileSizes):
    return tile_info
  return gmm_v2.TileSizes(
      tile_m=tile_info.tile_m,
      tile_k=tile_info.tile_k,
      tile_n=tile_info.tile_n,
  )


def _gmm_route(
    lhs_ndim: int,
    out_is_3d: bool,
    has_partial_sum: bool,
    tile_info: gmm_v2.TileSizes | Callable[..., gmm_v2.TileSizes],
    tail_chunks: bool,
    *,
    k_dim: int | None = None,
    in_fwd: bool = False,
    rhs_buffer_count: int | None = None,
    upstream_feature: str = "",
) -> Literal["fuser", "upstream", "fork"]:
  """Selects the GMM v2 execution backend route.

  | Condition                                                        | Route      |
  |------------------------------------------------------------------|------------|
  | upstream-only feature + 3D lhs, not ps, aligned                  | "fuser"    |
  | upstream-only feature + other explicit tile_info (non-fwd ps)    | "upstream" |
  | tail_chunks=True or forward partial_sum                          | "fork"     |
  | 3D lhs, not partial_sum, explicit full_dim or aligned divisor    | "fuser"    |
  | Heuristic tile_info, 2D, 3D out/bwd ps, or unaligned tile_k      | "upstream" |
  """
  del out_is_3d  # Only tail_chunks, forward partial_sum, heuristic tiling, and fuser eligibility affect the route.
  if rhs_buffer_count is not None or upstream_feature:
    feature_name = upstream_feature or "rhs_buffer_count"
    if tail_chunks or callable(tile_info):
      raise NotImplementedError(
          f"{feature_name} requires explicit tiling and tail_chunks=False on upstream Tokamax gmm_v2."
      )
    if has_partial_sum and in_fwd:
      raise NotImplementedError(f"{feature_name} is not supported with forward partial_sum on upstream Tokamax gmm_v2.")
    if lhs_ndim == 3 and not has_partial_sum and _is_fuser_aligned_tile(tile_info.tile_k, k_dim):
      return "fuser"
    return "upstream"
  if tail_chunks or (has_partial_sum and in_fwd):
    # Forward partial_sum (embedding chunking under jax.checkpoint) stays on the fork until
    # upstream tokamax gmm_v2's jax.new_ref/pl.kernel/jax.freeze path works under JAX remat.
    return "fork"
  if (
      not callable(tile_info)
      and lhs_ndim == 3
      and not has_partial_sum
      and _is_fuser_aligned_tile(tile_info.tile_k, k_dim)
  ):
    return "fuser"
  return "upstream"


@functools.lru_cache(maxsize=64)
def _jitted_fused_gmm(
    module_ids: tuple[int, int, int],
    tile_m: int,
    tile_k: int,
    tile_n: int,
    vmem_limit_bytes: int | None,
    out_dtype: jnp.dtype,
    maybe_quantize_lhs: bool,
    zero_initialize: bool,
    transpose_rhs: bool,
    rhs_buffer_count: int | None = None,
    extra_static: tuple[tuple[str, Any], ...] = (),
    has_rhs_contract_scale: bool = False,
):
  """Returns a cached jax.jit-wrapped fused GMM callable so eager calls reuse the JIT cache."""
  del module_ids
  assert gmm_fuser is not None and tokamax_gmm_v2 is not None and op_fusion is not None
  fuser_tiles = _upstream_tiles(
      gmm_v2.TileSizes(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n),
      tokamax_gmm_v2,
      rhs_buffer_count=rhs_buffer_count,
  )
  extra_kwargs = dict(extra_static)

  if has_rhs_contract_scale:

    def _fused_gmm_contract(lhs_arr, rhs_arr, gs, r_scale, g_offset, l_scale, r_contract_scale):
      assert gmm_fuser is not None
      return gmm_fuser.gmm_v2_fusible(
          lhs=lhs_arr.reshape(lhs_arr.shape[0], -1),
          rhs=rhs_arr,
          group_sizes=gs,
          rhs_scale=r_scale,
          group_offset=g_offset,
          lhs_scale=l_scale,
          tile_info=fuser_tiles,
          vmem_limit_bytes=vmem_limit_bytes,
          preferred_element_type=out_dtype,
          maybe_quantize_lhs=maybe_quantize_lhs,
          zero_initialize=zero_initialize,
          transpose_rhs=transpose_rhs,
          rhs_contract_scale=r_contract_scale,
          **extra_kwargs,
      )

    return jax.jit(op_fusion.fuse(_fused_gmm_contract))

  def _fused_gmm(lhs_arr, rhs_arr, gs, r_scale, g_offset, l_scale):
    assert gmm_fuser is not None
    return gmm_fuser.gmm_v2_fusible(
        lhs=lhs_arr.reshape(lhs_arr.shape[0], -1),
        rhs=rhs_arr,
        group_sizes=gs,
        rhs_scale=r_scale,
        group_offset=g_offset,
        lhs_scale=l_scale,
        tile_info=fuser_tiles,
        vmem_limit_bytes=vmem_limit_bytes,
        preferred_element_type=out_dtype,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=zero_initialize,
        transpose_rhs=transpose_rhs,
        **extra_kwargs,
    )

  return jax.jit(op_fusion.fuse(_fused_gmm))


@quantizations.without_qwix_interception
def _call_gmm_v2(
    *,
    lhs: jnp.ndarray,
    rhs: Any,
    group_sizes: jnp.ndarray,
    rhs_scale: jnp.ndarray | None = None,
    group_offset: jnp.ndarray | None = None,
    lhs_scale: jnp.ndarray | None = None,
    partial_sum: jnp.ndarray | None = None,
    tile_info: Any = None,
    use_gmm_v2_heuristic_tiling: bool = False,
    preferred_element_type: jax.typing.DTypeLike,
    maybe_quantize_lhs: bool = True,
    zero_initialize: bool = True,
    transpose_rhs: bool = False,
    out_is_3d: bool = False,
    tail_chunks: bool = False,
    in_fwd: bool = False,
    rhs_buffer_count: int | None = None,
    upstream_kwargs: dict[str, Any] | None = None,
    rhs_contract_scale: jnp.ndarray | None = None,
) -> jnp.ndarray:
  """Routes GMM v2 paths (incl. `rhs_buffer_count` and upstream-only kwargs) through upstream Tokamax."""
  if use_gmm_v2_heuristic_tiling and tile_info is not None:
    raise ValueError("Cannot set both `use_gmm_v2_heuristic_tiling=True` and a non-None `tile_info`.")
  effective_tile_info = gmm_v2.calculate_tiling if tile_info is None else tile_info
  static_kwargs = dict(upstream_kwargs or {})
  has_rhs_contract_scale = rhs_contract_scale is not None
  upstream_names = [*sorted(static_kwargs), *(["rhs_contract_scale"] if has_rhs_contract_scale else [])]
  if (fuser := gmm_fuser) is not None and (up_gmm := tokamax_gmm_v2) is not None and (fusion := op_fusion) is not None:
    route = _gmm_route(
        lhs.ndim,
        out_is_3d,
        partial_sum is not None,
        effective_tile_info,
        tail_chunks,
        k_dim=lhs.shape[1] * lhs.shape[2] if lhs.ndim == 3 else None,
        in_fwd=in_fwd,
        rhs_buffer_count=rhs_buffer_count,
        upstream_feature=", ".join(upstream_names),
    )
    if route == "fuser":
      _require_upstream_kwargs(upstream_names, getattr(up_gmm, "gmm_v2", None), getattr(fuser, "gmm_v2_fusible", None))
      assert not callable(effective_tile_info)
      fn = _jitted_fused_gmm(
          (id(fuser), id(up_gmm), id(fusion)),
          int(effective_tile_info.tile_m),
          int(effective_tile_info.tile_k),
          int(effective_tile_info.tile_n),
          _tpu_vmem_limit_bytes(),
          jnp.dtype(preferred_element_type),
          bool(maybe_quantize_lhs),
          bool(zero_initialize),
          bool(transpose_rhs),
          rhs_buffer_count,
          tuple(sorted(static_kwargs.items())),
          has_rhs_contract_scale,
      )
      if has_rhs_contract_scale:
        out = fn(lhs, rhs, group_sizes, rhs_scale, _group_offset_1d(group_offset), lhs_scale, rhs_contract_scale)
      else:
        out = fn(lhs, rhs, group_sizes, rhs_scale, _group_offset_1d(group_offset), lhs_scale)
      return out.reshape(out.shape[0], out.shape[1] // 128, 128) if out_is_3d else out
    if route == "upstream":
      _require_upstream_kwargs(upstream_names, getattr(up_gmm, "gmm_v2", None))
      if upstream_names:
        assert not callable(tile_info)
      ps_2d = _to_2d(partial_sum) if partial_sum is not None else None
      tile_kwargs = (
          {}
          if callable(effective_tile_info)
          else {"tile_info": _upstream_tiles(effective_tile_info, up_gmm, rhs_buffer_count=rhs_buffer_count)}
      )
      if has_rhs_contract_scale:
        static_kwargs["rhs_contract_scale"] = rhs_contract_scale
      out = up_gmm.gmm_v2(
          lhs=_to_2d(lhs),
          rhs=rhs,
          group_sizes=group_sizes,
          rhs_scale=rhs_scale,
          partial_sum=ps_2d,
          vmem_limit_bytes=_tpu_vmem_limit_bytes(),
          preferred_element_type=jnp.dtype(preferred_element_type),
          group_offset=_group_offset_1d(group_offset),
          lhs_scale=lhs_scale,
          maybe_quantize_lhs=maybe_quantize_lhs,
          zero_initialize=zero_initialize,
          transpose_rhs=transpose_rhs,
          **tile_kwargs,
          **static_kwargs,
      )
      return out.reshape(out.shape[0], out.shape[1] // 128, 128) if out_is_3d else out
  elif rhs_buffer_count is not None or upstream_names:
    feature_name = ", ".join(upstream_names) or "rhs_buffer_count"
    raise NotImplementedError(f"{feature_name} requires upstream Tokamax gmm_v2 (tokamax > 0.0.18).")

  fallback_tiles = gmm_v2.calculate_tiling if callable(effective_tile_info) else _fork_tiles(effective_tile_info)
  return gmm_v2.gmm_v2(
      lhs=lhs,
      rhs=rhs,
      group_sizes=group_sizes,
      rhs_scale=rhs_scale,
      partial_sum=partial_sum,
      tile_info=fallback_tiles,  # pyrefly: ignore[bad-argument-type]
      preferred_element_type=preferred_element_type,  # pyrefly: ignore[bad-argument-type]
      group_offset=group_offset,
      lhs_scale=lhs_scale,
      maybe_quantize_lhs=maybe_quantize_lhs,
      zero_initialize=zero_initialize,
      transpose_rhs=transpose_rhs,
      out_is_3d=out_is_3d,
      tail_chunks=tail_chunks,
  )


def call_gmm_v2(
    *,
    lhs: jnp.ndarray,
    rhs: Any,
    group_sizes: jnp.ndarray,
    rhs_scale: jnp.ndarray | None = None,
    group_offset: jnp.ndarray | None = None,
    lhs_scale: jnp.ndarray | None = None,
    partial_sum: jnp.ndarray | None = None,
    tile_info: Any = None,
    use_gmm_v2_heuristic_tiling: bool = False,
    preferred_element_type: jax.typing.DTypeLike,
    maybe_quantize_lhs: bool = True,
    zero_initialize: bool = True,
    transpose_rhs: bool = False,
    out_is_3d: bool = False,
    tail_chunks: bool = False,
    in_fwd: bool = False,
    rhs_buffer_count: int | None = None,
) -> jnp.ndarray:
  """Public entrypoint for upstream-Tokamax-routed GMM v2 calls with tokamax==0.0.12 fallback."""
  return _call_gmm_v2(
      lhs=lhs,
      rhs=rhs,
      group_sizes=group_sizes,
      rhs_scale=rhs_scale,
      group_offset=group_offset,
      lhs_scale=lhs_scale,
      partial_sum=partial_sum,
      tile_info=tile_info,
      use_gmm_v2_heuristic_tiling=use_gmm_v2_heuristic_tiling,
      preferred_element_type=preferred_element_type,
      maybe_quantize_lhs=maybe_quantize_lhs,
      zero_initialize=zero_initialize,
      transpose_rhs=transpose_rhs,
      out_is_3d=out_is_3d,
      tail_chunks=tail_chunks,
      in_fwd=in_fwd,
      rhs_buffer_count=rhs_buffer_count,
  )


def _fwd_run_tokamax_v2(
    lhs: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray | qpl.QArray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    preferred_element_type: jnp.dtype,
    tiling: tuple,
    use_gmm_v2_heuristic_tiling: bool,
    group_offset: jnp.ndarray | None,
    partial_sum: jnp.ndarray | None,
    quantization_rule: qwix.QtRule | None = None,
    out_is_3d: bool = False,
    tail_chunks: bool = False,
    rhs_buffer_count: int | None = None,
) -> jnp.ndarray:
  """Executes the Tokamax GMM V2 backend for forward pass OUT = LHS @ RHS."""
  rhs_operand = rhs
  rhs_scale = None
  fp8_kwargs: dict[str, Any] = {}

  if isinstance(rhs, quantizations.Fp8SteWeight):
    rhs_operand, rhs_scale = rhs.codes, _fp8_rhs_scale(rhs)
    fp8_kwargs = _fp8_rhs_kwargs(rhs, op_name="gmm", tile_k=None if use_gmm_v2_heuristic_tiling else int(tiling[1]))
    if rhs.native and isinstance(lhs, qpl.QArray):
      raise NotImplementedError("Native FP8 rhs cannot be paired with a pre-quantized QArray lhs.")
  elif isinstance(rhs, qpl.QArray):
    rhs_operand = rhs.qvalue
    rhs_scale = _fwd_prepare_rhs_scale(rhs)

  # When lhs is already a QArray (e.g. from quantized token all-gather), extract raw
  # qvalue buffer and skip redundant internal quantization inside gmm_v2.
  fp8_maybe_quantize_lhs = fp8_kwargs.pop("maybe_quantize_lhs", True)
  if isinstance(lhs, qpl.QArray):
    if partial_sum is not None:
      raise NotImplementedError(
          "partial_sum is not supported with pre-quantized lhs QArray because"
          " scaling output by lhs.scale would erroneously rescale partial_sum."
      )
    lhs_operand = lhs.qvalue
    lhs_scale = None
    maybe_quantize_lhs = False
  else:
    lhs_operand = lhs
    lhs_scale = _fwd_prepare_lhs_scale(quantization_rule)
    maybe_quantize_lhs = fp8_maybe_quantize_lhs

  if use_gmm_v2_heuristic_tiling:
    fwd_tiling = gmm_v2.calculate_tiling
  else:
    fwd_tiling = gmm_v2.TileSizes(tile_m=tiling[0], tile_k=tiling[1], tile_n=tiling[2])

  out = _call_gmm_v2(
      lhs=lhs_operand,
      rhs=rhs_operand,
      group_sizes=group_sizes,
      rhs_scale=rhs_scale,
      tile_info=fwd_tiling,
      preferred_element_type=preferred_element_type,
      partial_sum=partial_sum,
      group_offset=group_offset,
      lhs_scale=lhs_scale,
      maybe_quantize_lhs=maybe_quantize_lhs,
      out_is_3d=out_is_3d,
      tail_chunks=tail_chunks,
      in_fwd=True,
      rhs_buffer_count=rhs_buffer_count,
      upstream_kwargs=fp8_kwargs,
  )

  # gmm_v2 only rescales output when it quantizes lhs internally; for pre-quantized QArray
  # inputs, apply lhs.scale to the accumulated output here.
  if isinstance(lhs, qpl.QArray):
    out = out * _scale_like(lhs.scale, out, out.dtype)

  return out


def _fwd_run_megablox(
    lhs: jnp.ndarray,
    rhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    preferred_element_type: jnp.dtype,
    tiling: tuple,
    group_offset: jnp.ndarray | None,
    existing_out: jnp.ndarray | None,
    interpret: bool,
    lhs_vma_axes: tuple,
) -> jnp.ndarray:
  """Executes the Megablox backend fallback for forward pass."""
  out = backend.gmm(
      lhs,
      rhs,
      group_sizes,
      preferred_element_type,
      tiling[:3],
      group_offset,
      existing_out,
      interpret=interpret,
  )
  for axis in lhs_vma_axes:
    out = jax.lax.pcast(out, axis_name=axis, to="varying")
  return out


# ==============================================================================
# Backward: BWD DLHS GMM + BWD DRHS TGMM
# ==============================================================================


def _gmm_bwd(
    lhs_dtype: jax.typing.DTypeLike,
    rhs_dtype: jax.typing.DTypeLike,
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, int, int, int, int, int, int, int, int],
    interpret: bool,
    quantization_rule: qwix.QtRule | None,
    use_tokamax_backend: bool,
    weight_gather_axes: List[Tuple[str, int]] | None,
    use_manual_quantization: bool,
    lhs_vma_axes: tuple,
    rhs_vma_axes: tuple,
    use_gmm_v2: bool,
    use_gmm_v2_heuristic_tiling: bool,
    return_rhs: bool,
    return_lhs: bool,
    fuse_dlhs_scale: bool,
    use_dlhs_transpose_rhs: bool,
    flat_fsdp_shard: tuple[int, int, int] | None,
    out_is_3d: bool,
    fuse_3d_dlhs_ps: bool,
    tc_unsort_cfg: TcUnsortCfg | None,
    rhs_scale_kept_axes: tuple[int, ...],
    gmm_v2_tail_chunks: bool,
    fwd_rhs_buffer_count: int | None,
    transpose_drhs: bool,
    residual: tuple[
        jnp.ndarray | qpl.QArray,
        jnp.ndarray | qpl.QArray | quantizations.Fp8SteWeight,
        jnp.ndarray,
        jnp.ndarray | None,
        jnp.ndarray | None,
        bool,
        bool,
        object,
    ],
    grad: jnp.ndarray,
    *,
    use_fused_bwd_quant: bool = False,
) -> tuple[
    jnp.ndarray | qpl.QArray,
    jnp.ndarray | qpl.QArray | quantizations.Fp8SteWeight | None,
    None,
    None,
    jnp.ndarray | None,
    jnp.ndarray | None,
    None,
    None,
    jnp.ndarray | qpl.QArray | quantizations.Fp8SteWeight | None,
]:
  """Backward function for throughput GMM VJP."""
  del rhs_scale_kept_axes, fwd_rhs_buffer_count  # Only used by the forward pass.
  (
      residual_lhs,
      residual_rhs,
      group_sizes,
      group_offset,
      partial_sum_fwd,
      lhs_is_qarray,
      rhs_is_qarray,
      tc_routing,
  ) = residual
  num_actual_groups = residual_rhs.shape[0]
  grad, dlhs_partial_sum, drhs_partial_sum = grad
  # With return_lhs, the cotangent of the returned lhs is the input gradient already computed by its
  # other consumers (e.g. the MoE wi_1 GMM). The DLHS GMM adds this dlhs onto it in place.
  if not return_lhs:
    dlhs_partial_sum = None
  elif isinstance(dlhs_partial_sum, qpl.QArray):
    dlhs_partial_sum = dlhs_partial_sum.qvalue
  # With return_rhs, the cotangent of the returned rhs is the weight gradient already accumulated
  # by its downstream consumers (e.g. later MoE token chunks). tgmm adds this drhs onto it in place.
  if not return_rhs:
    drhs_partial_sum = None
  elif isinstance(drhs_partial_sum, qpl.QArray):
    drhs_partial_sum = drhs_partial_sum.qvalue
  # 3D layouts: the incoming grad matches the (possibly 3D) forward output and dlhs is
  # produced in the layout of the forward lhs.
  lhs_is_3d = (residual_lhs.qvalue if isinstance(residual_lhs, qpl.QArray) else residual_lhs).ndim == 3
  if tc_unsort_cfg is not None:
    _check_tc_unsort_bwd_supported(residual_lhs, residual_rhs, quantization_rule, tc_unsort_cfg)
    if tc_unsort_cfg.combine_rs_cfg is not None:
      # The fused forward returned the local [batch, seq, D] combine; go back to the TC token layout.
      grad = grad.reshape(-1, grad.shape[-1] // 128, 128)
  del out_is_3d  # grad.ndim carries it.

  # Jargon used here:
  #  - lhs: input activation in forward pass, possibly quantized.
  #  - rhs: weight in forward pass, possibly quantized.
  #  - dout (or grad): the incoming gradient in the backward pass.
  #  - dlhs: gradient of the lhs in the backward pass, what we want to compute.
  #  - drhs: gradient of the rhs in the backward pass, what we want to compute.
  #  - dlhs_dout: the incoming gradient used to calculate dlhs.
  #  - drhs_dout: the incoming gradient used to calculate drhs.

  # 1. Scale Application & QArray Unwrapping + 2. Backward Pass Quantization
  lhs_for_bwd = residual_lhs
  if (
      use_fused_bwd_quant
      and use_tokamax_backend
      and use_gmm_v2
      and tc_unsort_cfg is None
      and quantization_rule is not None
      and quantization_rule.act_qtype
      and isinstance(residual_rhs, qpl.QArray)
      and not isinstance(lhs_for_bwd, qpl.QArray)
  ):
    # Under use_gmm_v2=True, plain bf16 lhs (e.g. down_proj act_prescaled) is quantized in-kernel
    # during forward and saved unquantized; quantize it here so fused_bwd_prepare_and_quantize fires.
    lhs_for_bwd = qpl.quantize(
        lhs_for_bwd,
        quantization_rule.act_qtype,
        channelwise_axes=[] if quantization_rule.disable_channelwise_axes else [0],
        # pyrefly: ignore[bad-argument-type]
        calibration_method=quantization_rule.act_calibration_method,
    )
  if use_fused_bwd_quant and pallas_fused_quant.can_fuse_bwd_prepare_and_quantize(
      grad,
      lhs_for_bwd,
      residual_rhs,
      quantization_rule,
      use_tokamax_backend=use_tokamax_backend,
      use_gmm_v2=use_gmm_v2,
      tc_unsort_cfg=tc_unsort_cfg,
  ):
    assert isinstance(lhs_for_bwd, qpl.QArray) and isinstance(residual_rhs, qpl.QArray)
    dlhs_dout, drhs_dout, lhs, rhs = pallas_fused_quant.fused_bwd_prepare_and_quantize(
        grad,
        lhs_for_bwd,
        residual_rhs,
        group_sizes,
        interpret=interpret,
    )
  else:
    dlhs_dout, drhs_dout, lhs, rhs = _bwd_prepare_inputs(
        grad,
        lhs_for_bwd,
        residual_rhs,
        group_sizes,
        use_gmm_v2,
        quantization_rule,
    )
    if quantization_rule:
      dlhs_dout, drhs_dout = _bwd_quantize_gradient(dlhs_dout, drhs_dout, quantization_rule)

  # 2b. Fused TC unsort: gather the (already scaled / quantized) token-order cotangent into expert slots.
  if tc_unsort_cfg is not None:
    cfg = tc_unsort_cfg
    padded_cap = (residual_lhs.qvalue if isinstance(residual_lhs, qpl.QArray) else residual_lhs).shape[0]

    def _unsort_gather_arr(arr):
      if cfg.combine_rs_cfg is not None:
        arr = jax.lax.all_gather(arr, cfg.combine_rs_cfg[0], axis=0, tiled=True)
      arr = ragged_sort_tc._gather(arr, tc_routing, cfg.unpadded_cap, cfg.blocks, cfg.mask_padding)  # pylint: disable=protected-access
      return jnp.pad(arr, [(0, padded_cap - arr.shape[0])] + [(0, 0)] * (arr.ndim - 1))

    def _unsort_gather_maybe_qa(x):
      if isinstance(x, qpl.QArray):
        return dataclasses.replace(x, qvalue=_unsort_gather_arr(x.qvalue))
      return _unsort_gather_arr(x)

    same_dout = dlhs_dout is drhs_dout
    dlhs_dout = _unsort_gather_maybe_qa(dlhs_dout)
    drhs_dout = dlhs_dout if same_dout else _unsort_gather_maybe_qa(drhs_dout)

  lhs_scale_for_dlhs = None
  if lhs_is_qarray and isinstance(residual_lhs, qpl.QArray):
    lhs_scale_for_dlhs = residual_lhs.scale

  # 3. DLHS Gradient Execution
  dlhs, lhs_scale_applied = _compute_dlhs(
      dlhs_dout,
      rhs,
      group_sizes,
      group_offset,
      lhs_dtype,
      tiling,
      use_tokamax_backend,
      use_gmm_v2,
      use_manual_quantization,
      interpret,
      lhs_vma_axes,
      use_gmm_v2_heuristic_tiling,
      partial_sum=dlhs_partial_sum,
      lhs_scale=lhs_scale_for_dlhs,
      fuse_dlhs_scale=fuse_dlhs_scale,
      use_dlhs_transpose_rhs=use_dlhs_transpose_rhs,
      dlhs_is_3d=lhs_is_3d,
      fuse_3d_dlhs_ps=fuse_3d_dlhs_ps,
      tail_chunks=gmm_v2_tail_chunks,
  )

  # 4. DRHS Gradient Execution
  drhs = _compute_drhs(
      drhs_dout,
      lhs,
      group_sizes,
      group_offset,
      num_actual_groups,
      rhs_dtype,
      tiling,
      use_tokamax_backend,
      use_gmm_v2,
      use_manual_quantization,
      weight_gather_axes,
      interpret,
      rhs_vma_axes,
      quantization_rule,
      use_gmm_v2_heuristic_tiling,
      partial_sum=drhs_partial_sum,
      flat_rhs_shard=flat_fsdp_shard is not None,
      transpose_out=transpose_drhs,
  )

  # 5. Output Formatting
  dpartial_sum = grad if partial_sum_fwd is not None else None
  d_existing_out = None if use_tokamax_backend else grad

  # If forward inputs were QArray, wrap cotangents in QArray to match JAX pytree container
  # structure expected by autodiff.
  if lhs_is_qarray and isinstance(residual_lhs, qpl.QArray):
    if not lhs_scale_applied:
      # Scale dlhs by lhs_scale to propagate chain rule through pre-quantized QArray input.
      dlhs = dlhs * _scale_like(residual_lhs.scale, dlhs, dlhs.dtype)
    dlhs = qpl.QArray(
        qvalue=dlhs,
        scale=jnp.zeros_like(residual_lhs.scale),
        zero_point=jnp.zeros_like(residual_lhs.zero_point) if residual_lhs.zero_point is not None else None,
        qtype=residual_lhs.qtype,
    )
  if rhs_is_qarray and isinstance(residual_rhs, qpl.QArray):
    # Keep drhs.qvalue in full-precision float for accurate optimizer updates (do not cast
    # or quantize weight gradients to the quantized dtype, e.g. FP8). Scale gradient is zero.
    drhs = qpl.QArray(
        qvalue=drhs,
        scale=jnp.zeros_like(residual_rhs.scale),
        zero_point=jnp.zeros_like(residual_rhs.zero_point) if residual_rhs.zero_point is not None else None,
        qtype=residual_rhs.qtype,
    )
  elif isinstance(residual_rhs, quantizations.Fp8SteWeight) and not transpose_drhs:
    drhs = residual_rhs.cotangent(drhs)

  if transpose_drhs:
    return dlhs, None, None, None, d_existing_out, dpartial_sum, None, None, drhs
  return dlhs, drhs, None, None, d_existing_out, dpartial_sum, None, None, None


def _check_tc_unsort_bwd_supported(
    lhs: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray | qpl.QArray | quantizations.Fp8SteWeight,
    quantization_rule: qwix.QtRule | None,
    tc_unsort_cfg: TcUnsortCfg,
):
  """The fused TC unsort scales and quantizes the cotangent in token order, before the gather into expert slots."""
  # Per-row lhs and per-expert rhs scales are laid out by expert slot, so they can't be applied in token order.
  for name, x in (("lhs", lhs), ("rhs", rhs)):
    if isinstance(x, qpl.QArray) and x.scale.size != 1:
      raise NotImplementedError(f"tc_unsort_cfg requires a per-tensor {name} scale, got shape {x.scale.shape}.")
  if quantization_rule is None:
    return
  if (
      quantization_rule.act_qtype
      and not isinstance(lhs, qpl.QArray)
      and not quantization_rule.disable_channelwise_axes
      and not quantizations.is_static_calibration(quantization_rule.act_calibration_method)
  ):
    raise NotImplementedError("tc_unsort_cfg requires a per-tensor act scale (fixed or disable_channelwise_axes).")
  if tc_unsort_cfg.combine_rs_cfg is not None:
    # Each EP shard applies the rhs / lhs scales to its local cotangent and quantizes it before the all-gather, so
    # every scale must be the same on all shards; a dynamic one is computed from the shard's own experts and rows.
    for name, qtype, method in (
        ("weight", quantization_rule.weight_qtype, quantization_rule.weight_calibration_method),
        ("act", quantization_rule.act_qtype, quantization_rule.act_calibration_method),
        ("bwd", quantization_rule.bwd_qtype, quantization_rule.bwd_calibration_method),
    ):
      if qtype and not quantizations.is_static_calibration(method):
        raise NotImplementedError(
            f"tc_unsort_cfg with combine_rs_cfg requires a fixed {name}_calibration_method, got {method!r}."
        )
  if not quantization_rule.bwd_qtype or quantizations.is_static_calibration(quantization_rule.bwd_calibration_method):
    return
  # A dynamic per-row cotangent scale would be in token order, so it can't be gathered like the qvalue.
  if not quantization_rule.disable_channelwise_axes:
    raise NotImplementedError("tc_unsort_cfg requires a per-tensor bwd scale (fixed or disable_channelwise_axes).")


def _lhs_rhs_share_fixed_scale(
    quantization_rule: qwix.QtRule | None,
    lhs: qpl.QArray,
    rhs: jnp.ndarray | qpl.QArray | quantizations.Fp8SteWeight,
) -> bool:
  """True when lhs and rhs carry the same fixed per-tensor scale, so grad * rhs.scale == grad * lhs.scale.

  Scale equality is inferred from the rule, not the (traced) arrays: qwix builds a fixed scale from the
  calibration bound in the quantized array's dtype, so the scales match only if both operands were quantized
  under this rule's calibration at the same dtype. A pre-quantized lhs (moe_quantize_token_all_gather) is
  checked to use the rule's act_calibration_method; a scale dtype mismatch falls back to applying lhs.scale.
  """
  return (
      isinstance(rhs, qpl.QArray)
      and quantization_rule is not None
      and quantization_rule.weight_qtype == quantization_rule.act_qtype
      and quantizations.is_static_calibration(quantization_rule.weight_calibration_method)
      and quantization_rule.weight_calibration_method == quantization_rule.act_calibration_method
      and lhs.scale.size == 1
      and rhs.scale.size == 1
      and lhs.scale.dtype == rhs.scale.dtype
  )


def _bwd_prepare_inputs(
    grad: jnp.ndarray,
    lhs: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray | qpl.QArray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    use_gmm_v2: bool,
    quantization_rule: qwix.QtRule | None,
) -> tuple[jnp.ndarray | qpl.QArray, jnp.ndarray | qpl.QArray, jnp.ndarray, jnp.ndarray | quantizations.Fp8SteWeight]:
  """Prepares backward operands."""

  # dlhs_dout and drhs_dout can be different when quantization is enabled.
  dlhs_dout = grad
  drhs_dout = grad
  orig_rhs = rhs

  # Apply rhs.scale to dlhs_dout, dlhs_dout[m, n] @ rhs_transpose[g, n, k] = dlhs[m, k]
  # Assume channelwise scale on rhs n.
  # Apply rhs.scale to dlhs_dout to avoid dequantizing or requantizing rhs.
  # We cannot apply the scale to dlhs because axis n will disappear there.
  if isinstance(rhs, qpl.QArray):
    # rhs - qvalue: [g, k, n] scale: [1, 1, n]
    if not use_gmm_v2:
      dlhs_dout *= rhs.scale.astype(grad.dtype).reshape(1, -1)
      rhs = rhs.qvalue
    else:
      # NOTE: rhs.scale is for the contracting dimension (N) in DLHS, but gmm_v2
      # only supports scaling the output dimension. Thus, we must scale dlhs_dout
      # beforehand.
      dlhs_dout = _dlhs_scale_grad_by_rhs_scale(dlhs_dout, rhs, group_sizes)
      rhs = rhs.qvalue

  # GMM2 FWD performs lhs quantization inside kernel, lhs is stored as unquantized dtype
  # in the residual tuple. In BWD, we explicitly quantize lhs.
  if quantization_rule and quantization_rule.act_qtype and not isinstance(lhs, qpl.QArray):
    lhs = qpl.quantize(
        lhs,
        quantization_rule.act_qtype,
        channelwise_axes=[] if quantization_rule.disable_channelwise_axes else [0],
        # pyrefly: ignore[bad-argument-type]
        calibration_method=quantization_rule.act_calibration_method,
    )

  # Assume channelwise scale on lhs m, lhs_transpose[k, m] @ drhs_out[m, n] = drhs[g, k, n]
  # Apply lhs.scale to drhs_dout, as axis m will disappear in drhs.
  if isinstance(lhs, qpl.QArray):
    # lhs - qvalue: [m, k] scale: [m, 1]
    if _lhs_rhs_share_fixed_scale(quantization_rule, lhs, orig_rhs):
      drhs_dout = dlhs_dout
    else:
      drhs_dout = drhs_dout * _scale_like(lhs.scale, drhs_dout, grad.dtype)
    lhs = lhs.qvalue

  return dlhs_dout, drhs_dout, lhs, rhs


def _bwd_quantize_gradient(
    dlhs_dout: jnp.ndarray | qpl.QArray,
    drhs_dout: jnp.ndarray | qpl.QArray,
    quantization_rule: qwix.QtRule,
) -> tuple[jnp.ndarray | qpl.QArray, jnp.ndarray | qpl.QArray]:
  """Applies backward quantization to incoming gradients."""
  if quantization_rule.bwd_qtype:
    bwd_cal = quantization_rule.bwd_calibration_method
    share_quantized_grad = dlhs_dout is drhs_dout and quantizations.is_static_calibration(bwd_cal)
    dlhs_dout = qpl.quantize(
        # pyrefly: ignore[bad-argument-type]
        dlhs_dout,
        quantization_rule.bwd_qtype,
        channelwise_axes=[] if quantization_rule.disable_channelwise_axes else [0],
        calibration_method=bwd_cal,
    )
    if share_quantized_grad:
      drhs_dout = dlhs_dout
    else:
      drhs_dout = qpl.quantize(
          # pyrefly: ignore[bad-argument-type]
          drhs_dout,
          quantization_rule.bwd_qtype,
          channelwise_axes=[] if quantization_rule.disable_channelwise_axes else list(range(1, drhs_dout.ndim)),
          calibration_method=bwd_cal,
      )
  return dlhs_dout, drhs_dout


# ==============================================================================
# BWD DLHS GMM
# ==============================================================================


def _compute_dlhs(
    dlhs_dout: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    group_offset: jnp.ndarray | None,
    lhs_dtype: jax.typing.DTypeLike,
    tiling: tuple,
    use_tokamax_backend: bool,
    use_gmm_v2: bool,
    use_manual_quantization: bool,
    interpret: bool,
    lhs_vma_axes: tuple,
    use_gmm_v2_heuristic_tiling: bool,
    partial_sum: jnp.ndarray | None = None,
    lhs_scale: jnp.ndarray | None = None,
    fuse_dlhs_scale: bool = False,
    use_dlhs_transpose_rhs: bool = False,
    dlhs_is_3d: bool = False,
    fuse_3d_dlhs_ps: bool = False,
    tail_chunks: bool = False,
) -> tuple[jnp.ndarray, bool]:
  """Routes execution of DLHS based on backend choices.

  Returns (dlhs, lhs_scale_applied). partial_sum (only set with return_lhs, i.e. tokamax gmm_v2) is
  added to dlhs; lhs_scale_applied tells the caller whether lhs_scale was already folded into dlhs.
  """
  if use_tokamax_backend and use_gmm_v2:
    return _dlhs_run_tokamax_v2(
        dlhs_dout,
        rhs,
        group_sizes,
        group_offset,
        lhs_dtype,
        tiling,
        use_gmm_v2_heuristic_tiling,
        partial_sum=partial_sum,
        lhs_scale=lhs_scale,
        fuse_dlhs_scale=fuse_dlhs_scale,
        use_dlhs_transpose_rhs=use_dlhs_transpose_rhs,
        out_is_3d=dlhs_is_3d,
        fuse_3d_dlhs_ps=fuse_3d_dlhs_ps,
        tail_chunks=tail_chunks,
    )
  rhs_arr = rhs.dequantize() if isinstance(rhs, quantizations.Fp8SteWeight) else rhs
  if use_tokamax_backend and not use_gmm_v2:
    dlhs = _dlhs_run_tokamax_v1(
        dlhs_dout,
        rhs_arr,
        group_sizes,
        lhs_dtype,
        use_manual_quantization,
    )
    return dlhs, False
  dlhs = _dlhs_run_megablox(dlhs_dout, rhs_arr, group_sizes, group_offset, lhs_dtype, tiling, interpret, lhs_vma_axes)
  return dlhs, False


def _dlhs_run_tokamax_v1(
    dlhs_dout: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    lhs_dtype: jax.typing.DTypeLike,
    use_manual_quantization: bool,
) -> jnp.ndarray:
  """Executes DLHS using GMM 1"""
  dlhs_kwargs = {}
  if use_manual_quantization:
    dlhs_kwargs["manual_axis_type"] = jax.sharding.ManualAxisType(varying=frozenset(["data", "fsdp", "expert"]))

  return tokamax.ragged_dot_general(
      lhs=dlhs_dout,
      rhs=rhs,
      group_sizes=group_sizes,
      ragged_dot_dimension_numbers=DLHS_RAGGED_DOT_DIM_NUMS,
      precision=jax.lax.Precision.DEFAULT,
      preferred_element_type=lhs_dtype,
      # `group_offset` is not yet supported
      group_offset=None,
      implementation="mosaic",
      **dlhs_kwargs,
  )


def _dlhs_scale_grad_by_rhs_scale(
    grad: jnp.ndarray,
    rhs: qpl.QArray,
    group_sizes: jnp.ndarray,
) -> jnp.ndarray:
  """Squeezes the rhs scale and multiplies it with the incoming gradient.

  Scaling is applied before the V2 GMM DLHS kernel.
  """
  rhs_scale = rhs.scale

  # 1. Squeeze the scale [g, 1, n] to 2D [g, n]
  if rhs_scale.ndim == 3 and rhs_scale.shape[1] == 1:
    rhs_scale = rhs_scale.squeeze(axis=1)

  # 2. Apply scale (handle shared vs per-expert scales)
  if rhs_scale.size == 1:
    return grad * rhs_scale.reshape(()).astype(grad.dtype)
  if rhs_scale.shape[0] == 1:
    scale = rhs_scale.astype(grad.dtype)
  else:
    scale = jnp.repeat(
        rhs_scale.astype(grad.dtype),
        group_sizes,
        axis=0,
        total_repeat_length=grad.shape[0],
    )
  if grad.ndim == 3:
    scale = scale.reshape(scale.shape[0], *grad.shape[1:])
  return grad * scale


def _dlhs_run_tokamax_v2(
    dlhs_dout: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    group_offset: jnp.ndarray | None,
    lhs_dtype: jax.typing.DTypeLike,
    tiling: tuple,
    use_gmm_v2_heuristic_tiling: bool,
    partial_sum: jnp.ndarray | None = None,
    lhs_scale: jnp.ndarray | None = None,
    fuse_dlhs_scale: bool = False,
    use_dlhs_transpose_rhs: bool = False,
    out_is_3d: bool = False,
    fuse_3d_dlhs_ps: bool = False,
    tail_chunks: bool = False,
) -> tuple[jnp.ndarray, bool]:
  """Executes Tokamax GMM V2 backend for DLHS = DLHS_dout @ RHS^T."""
  is_qarray_dout = isinstance(dlhs_dout, qpl.QArray)
  dlhs_lhs = dlhs_dout.qvalue if is_qarray_dout else dlhs_dout

  if use_gmm_v2_heuristic_tiling:
    dlhs_tiling = gmm_v2.calculate_tiling
  else:
    dlhs_tiling = gmm_v2.TileSizes(tile_m=tiling[3], tile_k=tiling[4], tile_n=tiling[5])

  can_use_vmem_dlhs = (
      isinstance(rhs, quantizations.Fp8SteWeight)
      and rhs.vmem_dlhs
      and not out_is_3d
      and dlhs_lhs.ndim == 2
      and not is_qarray_dout
      and not tail_chunks
      and _can_use_rhs_contract_scale(use_dlhs_transpose_rhs, use_gmm_v2_heuristic_tiling, tiling, rhs.codes.shape)
  )

  # The kernel adds partial_sum after applying its lhs_scale, so partial_sum can only go into the kernel
  # when every scale on dlhs (dlhs_dout.scale and, with partial_sum, the pre-quantized lhs scale) is
  # folded into that lhs_scale. Per-tensor scales always fold; per-row scales (e.g. from dynamic
  # absmax calibration) fold into upstream Tokamax gmm_v2 when supported (older Tokamax builds fall
  # back to external scaling and addition below).
  scales = [s for s in (dlhs_dout.scale if is_qarray_dout else None, lhs_scale) if s is not None]
  want_fuse_scale = fuse_dlhs_scale or partial_sum is not None
  all_scalar_scales = all(s.size == 1 for s in scales)
  size_m = dlhs_lhs.shape[0]
  can_fuse_row_scale = (
      want_fuse_scale
      and not all_scalar_scales
      and size_m > 0
      and not tail_chunks
      # Keep VMEM rhs_contract_scale for eligible Fp8SteWeight; upstream gmm_v2 rejects combining it with lhs_scale,
      # so fusing either scalar (including M == 1 per-row) or per-row lhs_scale would silently demote rhs to dense
      # rhs.dequantize(). Still allow partial_sum fusion below when scales is empty.
      and not can_use_vmem_dlhs
      and gmm_fuser is not None
      and tokamax_gmm_v2 is not None
      and op_fusion is not None
      and _upstream_supports_row_lhs_scale(tokamax_gmm_v2, gmm_fuser)
      and all(s.size == 1 or _is_row_scale(s, size_m) for s in scales)
  )
  can_fuse_scale = (want_fuse_scale and all_scalar_scales and not (can_use_vmem_dlhs and scales)) or can_fuse_row_scale
  kernel_lhs_scale = None
  kernel_partial_sum = None
  lhs_scale_applied = False
  if can_fuse_scale:
    for scale in scales:
      scale_f32 = scale.astype(jnp.float32)
      scale_f32 = scale_f32.reshape(1, 1) if scale.size == 1 else scale_f32.reshape(size_m, 1)
      kernel_lhs_scale = scale_f32 if kernel_lhs_scale is None else kernel_lhs_scale * scale_f32
    lhs_scale_applied = lhs_scale is not None
    kernel_partial_sum = partial_sum

  rhs_contract_scale = None
  if isinstance(rhs, quantizations.Fp8SteWeight) and can_use_vmem_dlhs and kernel_lhs_scale is None:
    # Upstream Tokamax dequantizes each [tile_n, tile_k] block of the [G, N, K] codes in VMEM.
    kernel_transpose_rhs, dlhs_rhs, rhs_contract_scale = True, rhs.codes, rhs.scale
  else:
    rhs_arr = rhs.dequantize() if isinstance(rhs, quantizations.Fp8SteWeight) else rhs
    # DLHS contracts rhs [g, k, n] over n: the kernel either reads it natively (use_dlhs_transpose_rhs) or takes an
    # explicit rhs^T [g, n, k]. Sub-byte rhs always takes rhs^T, since gmm_v2 rejects transpose_rhs for sub-byte dtypes.
    kernel_transpose_rhs = use_dlhs_transpose_rhs and jax.dtypes.itemsize_bits(rhs_arr.dtype) >= 8
    dlhs_rhs = rhs_arr if kernel_transpose_rhs else rhs_arr.swapaxes(1, 2)

  dlhs = _call_gmm_v2(
      lhs=dlhs_lhs,
      rhs=dlhs_rhs,
      group_sizes=group_sizes,
      # rhs scale is already applied to dlhs_lhs (or passed via rhs_contract_scale for Fp8SteWeight)
      rhs_scale=None,
      partial_sum=kernel_partial_sum,
      tile_info=dlhs_tiling,
      preferred_element_type=lhs_dtype,
      group_offset=group_offset,
      lhs_scale=kernel_lhs_scale,
      transpose_rhs=kernel_transpose_rhs,
      # Bypass internal quantization if incoming dlhs_dout is already a QArray, when lhs_scale is a
      # post-matmul scale rather than a quantization scale, or when dequantizing FP8 weights in VMEM.
      maybe_quantize_lhs=not is_qarray_dout and kernel_lhs_scale is None and rhs_contract_scale is None,
      zero_initialize=not (fuse_3d_dlhs_ps and out_is_3d and kernel_partial_sum is not None),
      out_is_3d=out_is_3d,
      tail_chunks=tail_chunks,
      rhs_contract_scale=rhs_contract_scale,
      upstream_kwargs=None if rhs_contract_scale is None else {"rhs_dequant_dtype": jnp.dtype(rhs.dtype)},
  )

  if not can_fuse_scale:
    # Rescale dlhs by dlhs_dout.scale when incoming gradient was pre-quantized QArray.
    if is_qarray_dout:
      dlhs = dlhs * _scale_like(dlhs_dout.scale, dlhs, dlhs.dtype)
    if partial_sum is not None:
      if lhs_scale is not None:
        dlhs = dlhs * _scale_like(lhs_scale, dlhs, dlhs.dtype)
        lhs_scale_applied = True
      dlhs = dlhs + partial_sum

  return dlhs, lhs_scale_applied


def _dlhs_run_megablox(
    dlhs_dout: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    group_offset: jnp.ndarray | None,
    lhs_dtype: jax.typing.DTypeLike,
    tiling: tuple,
    interpret: bool,
    lhs_vma_axes: tuple,
) -> jnp.ndarray:
  """Executes Megablox fallback for DLHS."""
  return backend.gmm(
      dlhs_dout,
      rhs,
      group_sizes,
      lhs_dtype,
      tiling[3:6],
      group_offset,
      transpose_rhs=True,
      interpret=interpret,
      varying_axes=lhs_vma_axes,
  )


# ==============================================================================
# BWD DRHS TGMM
# ==============================================================================


def _compute_drhs(
    drhs_dout: jnp.ndarray | qpl.QArray,
    lhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    group_offset: jnp.ndarray | None,
    num_actual_groups: int,
    rhs_dtype: jax.typing.DTypeLike,
    tiling: tuple,
    use_tokamax_backend: bool,
    use_gmm_v2: bool,
    use_manual_quantization: bool,
    weight_gather_axes: List[Tuple[str, int]] | None,
    interpret: bool,
    rhs_vma_axes: tuple,
    quantization_rule: qwix.QtRule | None,
    use_gmm_v2_heuristic_tiling: bool,
    partial_sum: jnp.ndarray | None = None,
    flat_rhs_shard: bool = False,
    transpose_out: bool = False,
) -> jnp.ndarray:
  """Routes execution of DRHS based on backend choices."""
  if use_tokamax_backend and not use_gmm_v2:
    if transpose_out:
      raise NotImplementedError("transpose_out=True requires use_tokamax_backend=True and use_gmm_v2=True.")
    drhs = _drhs_run_tokamax_v1(drhs_dout, lhs, group_sizes, rhs_dtype, use_manual_quantization)
  elif use_tokamax_backend and use_gmm_v2:
    drhs = _drhs_run_tokamax_v2(
        drhs_dout,
        lhs,
        group_sizes,
        group_offset,
        num_actual_groups,
        rhs_dtype,
        tiling,
        use_gmm_v2_heuristic_tiling,
        partial_sum=partial_sum,
        transpose_out=transpose_out,
    )
  else:
    if transpose_out:
      raise NotImplementedError("transpose_out=True requires use_tokamax_backend=True and use_gmm_v2=True.")
    drhs = _drhs_run_megablox(
        drhs_dout, lhs, group_sizes, group_offset, num_actual_groups, rhs_dtype, tiling, interpret, rhs_vma_axes
    )

  if use_tokamax_backend and quantization_rule and quantization_rule.bwd_qtype and weight_gather_axes:
    drhs = _drhs_scatter_weight(drhs, weight_gather_axes, flat_rhs_shard=flat_rhs_shard)

  return drhs


def _drhs_scatter_weight(
    drhs: jnp.ndarray,
    weight_gather_axes: List[Tuple[str, int]],
    flat_rhs_shard: bool = False,
) -> jnp.ndarray:
  """Scatters the DRHS output back in the reverse order of the forward gather.

  With `flat_rhs_shard` (moe_flat_fsdp_weights) the (G, rows, cols) grad is first
  bitcast to the flat [G * rows, cols] matrix so the reduce-scatter runs on the major dim.
  """
  if flat_rhs_shard:
    drhs = drhs.reshape(-1, drhs.shape[-1])
  for axis_name, axis_idx in reversed(weight_gather_axes):
    drhs = jax.lax.psum_scatter(drhs, axis_name, scatter_dimension=axis_idx, tiled=True)
  return drhs


def _drhs_run_tokamax_v1(
    drhs_dout: jnp.ndarray | qpl.QArray,
    lhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    rhs_dtype: jax.typing.DTypeLike,
    use_manual_quantization: bool,
) -> jnp.ndarray:
  """Executes standard Tokamax ragged_dot for DRHS."""
  drhs_kwargs = {}
  if use_manual_quantization:
    # The per-device result is a partial sum over the data/fsdp axes. Declare the kernel
    # output as varying and cast it to unreduced afterwards: declaring a `pallas_call`
    # output unreduced directly is not handled by JAX's HiJAX lowering (b/580985845).
    drhs_kwargs["manual_axis_type"] = jax.sharding.ManualAxisType(varying=frozenset(["data", "fsdp", "expert"]))
  drhs = tokamax.ragged_dot_general(
      lhs=lhs,
      rhs=drhs_dout,
      group_sizes=group_sizes,
      ragged_dot_dimension_numbers=DRHS_RAGGED_DOT_DIM_NUMS,
      precision=jax.lax.Precision.DEFAULT,
      preferred_element_type=rhs_dtype,
      # `group_offset` is not yet supported
      group_offset=None,
      implementation="mosaic",
      **drhs_kwargs,
  )
  if use_manual_quantization:
    drhs = jax.lax.pcast(drhs, ("data", "fsdp"), to="unreduced")
  return drhs


def _drhs_prepare_bwd_scale(drhs_dout: qpl.QArray) -> jnp.ndarray:
  """Formats and broadcasts drhs_dout scale to (1, 1, size_n) for V2 TGMM kernel."""
  scale = drhs_dout.scale
  size_n = drhs_dout.qvalue.size // drhs_dout.qvalue.shape[0]
  if drhs_dout.qvalue.ndim == 3 or scale.size == 1:
    # 3D grad [m, n // 128, 128]: scale is (1, 1, 1) per-tensor or (1, n // 128, 128) per-channel.
    return jnp.broadcast_to(scale.reshape(1, 1, -1), (1, 1, size_n))
  # per channel: (1, n) -> (1, 1, n)
  # per tensor: (1, 1) -> (1, 1, 1)
  rhs_scale = jnp.expand_dims(scale, axis=1)
  # per-tensor quantization: broadcast (1, 1, 1) to (1, 1, size_n)
  if rhs_scale.shape[2] == 1:
    rhs_scale = jnp.broadcast_to(rhs_scale, (1, 1, size_n))
  return rhs_scale


def _tgmm_route(
    lhs_ndim: int,
    rhs_ndim: int,
    has_partial_sum: bool,
    tile_info: gmm_v2.TileSizes | Callable[..., Any],
    *,
    k_dim: int | None = None,
    n_dim: int | None = None,
    transpose_out: bool = False,
) -> Literal["fuser", "upstream"]:
  """Selects the TGMM v2 execution backend route.

  | Condition                                                        | Route      |
  |------------------------------------------------------------------|------------|
  | transpose_out=True + 3D lhs/rhs, not ps, aligned                 | "fuser"    |
  | transpose_out=True + other explicit tile_info                    | "upstream" |
  | 3D lhs or rhs, not partial_sum, explicit aligned tiles           | "fuser"    |
  | Heuristic tile_info, 2D calls, 3D ps, or unaligned tiles         | "upstream" |
  """
  if transpose_out:
    if callable(tile_info):
      raise NotImplementedError("transpose_out=True requires explicit tiling on upstream Tokamax tgmm_v2.")
    if (lhs_ndim == 3 or rhs_ndim == 3) and not has_partial_sum:
      lhs_ok = lhs_ndim != 3 or _is_fuser_aligned_tile(tile_info.tile_k, k_dim)
      rhs_ok = rhs_ndim != 3 or _is_fuser_aligned_tile(tile_info.tile_n, n_dim)
      if lhs_ok and rhs_ok:
        return "fuser"
    return "upstream"
  if not callable(tile_info) and (lhs_ndim == 3 or rhs_ndim == 3) and not has_partial_sum:
    lhs_ok = lhs_ndim != 3 or _is_fuser_aligned_tile(tile_info.tile_k, k_dim)
    rhs_ok = rhs_ndim != 3 or _is_fuser_aligned_tile(tile_info.tile_n, n_dim)
    if lhs_ok and rhs_ok:
      return "fuser"
  return "upstream"


@functools.lru_cache(maxsize=64)
def _jitted_fused_tgmm(
    module_ids: tuple[int, int, int],
    num_actual_groups: int,
    tile_m: int,
    tile_k: int,
    tile_n: int,
    vmem_limit_bytes: int | None,
    out_dtype: jnp.dtype,
    transpose_out: bool = False,
):
  """Returns a cached jax.jit-wrapped fused TGMM callable so eager calls reuse the JIT cache."""
  del module_ids
  assert gmm_fuser is not None and tokamax_gmm_v2 is not None and op_fusion is not None
  fuser_tiles = tokamax_gmm_v2.TileSizes(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=tile_m)

  def _fused_tgmm(lhs_arr, rhs_arr, gs, r_scale, g_offset):
    assert gmm_fuser is not None
    extra_kwargs: dict[str, Any] = {"transpose_out": True} if transpose_out else {}
    return gmm_fuser.tgmm_v2_fusible(
        lhs=_to_2d(lhs_arr),
        rhs=_to_2d(rhs_arr),
        group_sizes=gs,
        num_actual_groups=num_actual_groups,
        rhs_scale=r_scale,
        group_offset=g_offset,
        tile_info=fuser_tiles,
        vmem_limit_bytes=vmem_limit_bytes,
        preferred_element_type=out_dtype,
        **extra_kwargs,
    )

  return jax.jit(op_fusion.fuse(_fused_tgmm))


@quantizations.without_qwix_interception
def _call_tgmm_v2(
    *,
    lhs: jnp.ndarray,
    rhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    num_actual_groups: int,
    rhs_scale: jnp.ndarray | None = None,
    group_offset: jnp.ndarray | None = None,
    partial_sum: jnp.ndarray | None = None,
    preferred_element_type: jax.typing.DTypeLike,
    tiling: tuple[int, ...] = (),
    use_gmm_v2_heuristic_tiling: bool = False,
    transpose_out: bool = False,
    tile_info: Any = None,
) -> jnp.ndarray:
  """Routes DRHS TGMM v2 paths (including `transpose_out=True`) through upstream Tokamax gmm_fuser / tgmm_v2."""
  if use_gmm_v2_heuristic_tiling and tile_info is not None:
    raise ValueError("Cannot set both `use_gmm_v2_heuristic_tiling=True` and a non-None `tile_info`.")
  if tile_info is not None:
    effective_tile_info = tile_info
    explicit_tiles = None if callable(tile_info) else tile_info
  elif use_gmm_v2_heuristic_tiling or not tiling:
    explicit_tiles = None
    effective_tile_info = tgmm_v2.calculate_tgmm_tiling
  else:
    if len(tiling) < 9:
      raise ValueError(f"Expected `tiling` to have at least 9 elements for TGMM, got {len(tiling)}: {tiling!r}.")
    explicit_tiles = gmm_v2.TileSizes(tile_m=tiling[6], tile_k=tiling[7], tile_n=tiling[8])
    effective_tile_info = explicit_tiles
  if (
      (fuser := gmm_fuser) is not None
      and (up_gmm := tokamax_gmm_v2) is not None
      and (up_tgmm := tokamax_tgmm_v2) is not None
      and (fusion := op_fusion) is not None
  ):
    route = _tgmm_route(
        lhs.ndim,
        rhs.ndim,
        partial_sum is not None,
        effective_tile_info,
        k_dim=lhs.shape[1] * lhs.shape[2] if lhs.ndim == 3 else None,
        n_dim=rhs.shape[1] * rhs.shape[2] if rhs.ndim == 3 else None,
        transpose_out=transpose_out,
    )
    if route == "fuser":
      assert explicit_tiles is not None
      if transpose_out and not _upstream_tgmm_supports_transpose_out(up_tgmm, fuser):
        raise NotImplementedError(
            "transpose_out=True requires an upstream Tokamax whose tgmm_v2 and gmm_fuser.tgmm_v2_fusible "
            "support `transpose_out` (tokamax > 0.0.18)."
        )
      fn = _jitted_fused_tgmm(
          (id(fuser), id(up_gmm), id(fusion)),
          int(num_actual_groups),
          int(explicit_tiles.tile_m),
          int(explicit_tiles.tile_k),
          int(explicit_tiles.tile_n),
          _tpu_vmem_limit_bytes(),
          jnp.dtype(preferred_element_type),
          bool(transpose_out),
      )
      return fn(lhs, rhs, group_sizes, rhs_scale, _group_offset_1d(group_offset))
    if route == "upstream":
      if transpose_out and not _upstream_tgmm_supports_transpose_out(up_tgmm):
        raise NotImplementedError(
            "transpose_out=True requires an upstream Tokamax whose tgmm_v2 supports `transpose_out` "
            "(tokamax > 0.0.18)."
        )
      tile_kwargs = {} if callable(effective_tile_info) else {"tile_info": _upstream_tiles(explicit_tiles, up_gmm)}
      extra_kwargs: dict[str, Any] = {"transpose_out": True} if transpose_out else {}
      return up_tgmm.tgmm_v2(
          lhs=_to_2d(lhs),
          rhs=_to_2d(rhs),
          group_sizes=group_sizes,
          num_actual_groups=num_actual_groups,
          rhs_scale=rhs_scale,
          partial_sum=partial_sum,
          preferred_element_type=jnp.dtype(preferred_element_type),
          group_offset=_group_offset_1d(group_offset),
          vmem_limit_bytes=_tpu_vmem_limit_bytes(),
          **tile_kwargs,
          **extra_kwargs,
      )
  elif transpose_out:
    raise NotImplementedError(
        "transpose_out=True requires upstream Tokamax tgmm_v2 with `transpose_out` support (tokamax > 0.0.18)."
    )

  fallback_tiles = tgmm_v2.calculate_tgmm_tiling if callable(effective_tile_info) else _fork_tiles(effective_tile_info)
  return tgmm_v2.tgmm_v2(
      lhs=lhs,
      rhs=rhs,
      group_sizes=group_sizes,
      num_actual_groups=num_actual_groups,
      rhs_scale=rhs_scale,
      partial_sum=partial_sum,
      precision=jax.lax.Precision.DEFAULT,
      preferred_element_type=preferred_element_type,  # pyrefly: ignore[bad-argument-type]
      group_offset=group_offset,
      tile_info=fallback_tiles,
  )


def call_tgmm_v2(
    *,
    lhs: jnp.ndarray,
    rhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    num_actual_groups: int,
    rhs_scale: jnp.ndarray | None = None,
    group_offset: jnp.ndarray | None = None,
    partial_sum: jnp.ndarray | None = None,
    preferred_element_type: jax.typing.DTypeLike,
    tiling: tuple[int, ...] = (),
    use_gmm_v2_heuristic_tiling: bool = False,
    transpose_out: bool = False,
    tile_info: Any = None,
) -> jnp.ndarray:
  """Public entrypoint for upstream-Tokamax-routed TGMM v2 calls with tokamax==0.0.12 fallback."""
  return _call_tgmm_v2(
      lhs=lhs,
      rhs=rhs,
      group_sizes=group_sizes,
      num_actual_groups=num_actual_groups,
      rhs_scale=rhs_scale,
      group_offset=group_offset,
      partial_sum=partial_sum,
      preferred_element_type=preferred_element_type,
      tiling=tiling,
      use_gmm_v2_heuristic_tiling=use_gmm_v2_heuristic_tiling,
      transpose_out=transpose_out,
      tile_info=tile_info,
  )


def _drhs_run_tokamax_v2(
    drhs_dout: jnp.ndarray | qpl.QArray,
    lhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    group_offset: jnp.ndarray | None,
    num_actual_groups: int,
    rhs_dtype: jax.typing.DTypeLike,
    tiling: tuple,
    use_gmm_v2_heuristic_tiling: bool,
    partial_sum: jnp.ndarray | None = None,
    transpose_out: bool = False,
) -> jnp.ndarray:
  """Executes Tokamax TGMM V2 backend for DRHS = LHS^T @ DRHS_dout."""
  drhs_rhs = drhs_dout.qvalue if isinstance(drhs_dout, qpl.QArray) else drhs_dout
  drhs_lhs = lhs

  rhs_scale = None
  if isinstance(drhs_dout, qpl.QArray):
    rhs_scale = _drhs_prepare_bwd_scale(drhs_dout)

  return _call_tgmm_v2(
      lhs=drhs_lhs,
      rhs=drhs_rhs,
      group_sizes=group_sizes,
      num_actual_groups=num_actual_groups,
      rhs_scale=rhs_scale,
      group_offset=group_offset,
      partial_sum=partial_sum,
      preferred_element_type=rhs_dtype,
      tiling=tiling,
      use_gmm_v2_heuristic_tiling=use_gmm_v2_heuristic_tiling,
      transpose_out=transpose_out,
  )


def _drhs_run_megablox(
    drhs_dout: jnp.ndarray | qpl.QArray,
    lhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    group_offset: jnp.ndarray | None,
    num_actual_groups: int,
    rhs_dtype: jax.typing.DTypeLike,
    tiling: tuple,
    interpret: bool,
    rhs_vma_axes: tuple,
) -> jnp.ndarray:
  """Executes Megablox fallback for DRHS."""
  return backend.tgmm(
      lhs.swapaxes(0, 1),
      drhs_dout,
      group_sizes,
      rhs_dtype,
      tiling[-3:],
      group_offset,
      num_actual_groups,
      interpret=interpret,
      varying_axes=rhs_vma_axes,
  )


# ==============================================================================
# Fused SwiGLU / dSwiGLU GMM V2 (upstream Tokamax multi-output gmm_fuser)
# ==============================================================================


def _require_upstream_multi_output_fuser() -> tuple[Any, Any, Any, Any]:
  """Returns `(gmm_fuser, tokamax_gmm_v2, tokamax_tgmm_v2, op_fusion)` or raises NotImplementedError."""
  if (
      gmm_fuser is None
      or tokamax_gmm_v2 is None
      or tokamax_tgmm_v2 is None
      or op_fusion is None
      or not hasattr(tokamax_gmm_v2, "FusedOutRefs")
      or not hasattr(gmm_fuser, "gmm_v2_fusible")
  ):
    raise NotImplementedError(
        "moe_gmm_fusion_mode requires an upstream Tokamax release with multi-output gmm_fuser support "
        "(`tokamax_gmm_v2.FusedOutRefs` and `gmm_fuser.gmm_v2_fusible`, tokamax > 0.0.18)."
    )
  return gmm_fuser, tokamax_gmm_v2, tokamax_tgmm_v2, op_fusion


def _validate_fused_m_alignment(fn_name: str, m: int, *dtypes: jax.typing.DTypeLike) -> None:
  """Validates row count `M` is divisible by TPU sublane packing alignment (16 for bf16/fp16, 8 for fp32)."""
  min_itemsize = min(jnp.dtype(dt).itemsize for dt in dtypes)
  sublane_align = 8 * max(1, 4 // min_itemsize)
  if m % sublane_align != 0:
    raise ValueError(
        f"{fn_name} requires row count M ({m}) divisible by {sublane_align} (TPU sublane packing alignment); "
        f"pad rows to a multiple of lcm(tile_m, {sublane_align}) (or sublane packing {sublane_align}) before calling."
    )


def _dswiglu_f32(
    d_act: jnp.ndarray,
    gate: jnp.ndarray,
    up: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Computes float32 SwiGLU gradients `(dgate, dup)` from `(d_act, gate, up)`."""
  g_f32 = gate.astype(jnp.float32)
  u_f32 = up.astype(jnp.float32)
  da_f32 = d_act.astype(jnp.float32)
  sig = jax.lax.logistic(g_f32)
  silu_g = g_f32 * sig
  dsilu = sig * (1.0 + g_f32 * (1.0 - sig))
  return da_f32 * u_f32 * dsilu, da_f32 * silu_g


@functools.lru_cache(maxsize=64)
def _jitted_fused_gmm_silu(
    module_ids: tuple[int, int, int],
    tile_m: int,
    tile_k: int,
    tile_n: int,
    rhs_buffer_count: int | None,
    vmem_limit_bytes: int | None,
    out_dtype: jnp.dtype,
    multi_output: bool,
    extra_static: tuple[tuple[str, Any], ...] | None = None,
):
  """Returns a cached JIT-fused `gmm_v2_fusible` emitting `act` or `(act, gate, up)`.

  `extra_static` (upstream gmm_v2 kwargs, see `_fp8_rhs_kwargs`) selects the scaled variant for FP8 operands.
  """
  del module_ids
  assert gmm_fuser is not None and tokamax_gmm_v2 is not None and op_fusion is not None
  fuser_tiles = _upstream_tiles(
      gmm_v2.TileSizes(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n),
      tokamax_gmm_v2,
      rhs_buffer_count=rhs_buffer_count,
  )

  def _swiglu_epilogue(h_f32):
    half_n = h_f32.shape[-1] // 2
    # NOMUTANTS(UOI): h_f32 is strictly 2D [M, 2*N], so axis=-1 and axis=1 are equivalent.
    gate_f32, up_f32 = jax.lax.split(h_f32, (half_n, half_n), axis=-1)
    # Use pure elemental logistic (avoid jax.nn.silu which wraps @jax.jit and fails
    # block_spec._call_jaxpr_eval_rule in jax <= 0.12.0).
    sig = jax.lax.logistic(gate_f32)
    act = (gate_f32 * sig * up_f32).astype(out_dtype)
    if multi_output:
      return act, gate_f32.astype(out_dtype), up_f32.astype(out_dtype)
    return act

  if extra_static is not None:

    def _fused_gmm_silu_scaled(lhs_arr, rhs_arr, gs, g_offset, rhs_scale, lhs_scale):
      assert gmm_fuser is not None
      h_f32 = gmm_fuser.gmm_v2_fusible(
          lhs=lhs_arr,
          rhs=rhs_arr,
          group_sizes=gs,
          rhs_scale=rhs_scale,
          lhs_scale=lhs_scale,
          group_offset=g_offset,
          tile_info=fuser_tiles,
          vmem_limit_bytes=vmem_limit_bytes,
          preferred_element_type=jnp.float32,
          **dict(extra_static),
      )
      return _swiglu_epilogue(h_f32)

    return jax.jit(op_fusion.fuse(_fused_gmm_silu_scaled))

  def _fused_gmm_silu(lhs_arr, rhs_arr, gs, g_offset):
    assert gmm_fuser is not None
    # Keep raw pre-activation in f32 inside VMEM so SwiGLU executes in f32 without an extra HBM trip.
    h_f32 = gmm_fuser.gmm_v2_fusible(
        lhs=lhs_arr,
        rhs=rhs_arr,
        group_sizes=gs,
        group_offset=g_offset,
        tile_info=fuser_tiles,
        vmem_limit_bytes=vmem_limit_bytes,
        preferred_element_type=jnp.float32,
    )
    return _swiglu_epilogue(h_f32)

  return jax.jit(op_fusion.fuse(_fused_gmm_silu))


@quantizations.without_qwix_interception
def _call_gmm_silu(
    *,
    lhs: jnp.ndarray | quantizations.Fp8SteTokens,
    rhs: jnp.ndarray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    group_offset: jnp.ndarray | None,
    preferred_element_type: jax.typing.DTypeLike,
    tiling: tuple[int, ...],
    fwd_rhs_buffer_count: int | None,
    multi_output: bool,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Calls upstream Tokamax multi-output `gmm_v2_fusible` for fused SwiGLU."""
  fuser, up_gmm, _, fusion = _require_upstream_multi_output_fuser()
  is_ste_lhs = isinstance(lhs, quantizations.Fp8SteTokens)
  extra_static = None
  if isinstance(rhs, quantizations.Fp8SteWeight):
    fp8_kwargs = _fp8_rhs_kwargs(rhs, op_name="gmm_silu", tile_k=None if is_ste_lhs else int(tiling[1]))
    if is_ste_lhs:
      if not rhs.native:
        raise NotImplementedError("gmm_silu with Fp8SteTokens lhs requires native FP8 rhs (Fp8SteWeight(native=True)).")
      _require_upstream_row_lhs_scale(up_gmm, fuser)
      fp8_kwargs = {"maybe_quantize_lhs": False, "acc_dtype": jnp.dtype(rhs.acc_dtype)}
    _require_upstream_kwargs(fp8_kwargs, getattr(up_gmm, "gmm_v2", None), getattr(fuser, "gmm_v2_fusible", None))
    extra_static = tuple(sorted(fp8_kwargs.items()))
  elif is_ste_lhs:
    raise NotImplementedError("gmm_silu with Fp8SteTokens lhs requires native FP8 rhs (Fp8SteWeight(native=True)).")
  fn = _jitted_fused_gmm_silu(
      (id(fuser), id(up_gmm), id(fusion)),
      int(tiling[0]),
      int(tiling[1]),
      int(rhs.shape[-1]),
      fwd_rhs_buffer_count,
      _tpu_vmem_limit_bytes(),
      jnp.dtype(preferred_element_type),
      bool(multi_output),
      extra_static,
  )
  if isinstance(rhs, quantizations.Fp8SteWeight):
    lhs_arr = lhs.codes if is_ste_lhs else lhs
    lhs_scale = lhs.scale if is_ste_lhs else None
    return fn(lhs_arr, rhs.codes, group_sizes, _group_offset_1d(group_offset), _fp8_rhs_scale(rhs), lhs_scale)
  return fn(lhs, rhs, group_sizes, _group_offset_1d(group_offset))


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7, 8))
def _gmm_silu_vjp(
    lhs: jnp.ndarray | quantizations.Fp8SteTokens,
    rhs: jnp.ndarray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    group_offset: jnp.ndarray | None,
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, ...],
    fwd_rhs_buffer_count: int | None,
    return_pre_act: bool,
    use_dlhs_transpose_rhs: bool,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Internal custom-VJP fused SwiGLU GMM."""
  del use_dlhs_transpose_rhs
  return _call_gmm_silu(
      lhs=lhs,
      rhs=rhs,
      group_sizes=group_sizes,
      group_offset=group_offset,
      preferred_element_type=preferred_element_type,
      tiling=tiling,
      fwd_rhs_buffer_count=fwd_rhs_buffer_count,
      multi_output=return_pre_act,
  )


def _unwrap_primal(x: Any) -> Any:
  """Unwraps `CustomVJPPrimal` values passed to `_fwd` under `symbolic_zeros=True`."""
  return jax.tree.map(lambda p: p.value if isinstance(p, jax.custom_derivatives.CustomVJPPrimal) else p, x)


def _gmm_silu_fwd(
    lhs: Any,
    rhs: Any,
    group_sizes: Any,
    group_offset: Any,
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, ...],
    fwd_rhs_buffer_count: int | None,
    return_pre_act: bool,
    use_dlhs_transpose_rhs: bool,
):
  """Forward pass for `_gmm_silu_vjp`: emits `(act, gate, up)` in one kernel."""
  del use_dlhs_transpose_rhs
  lhs, rhs, group_sizes, group_offset = _unwrap_primal((lhs, rhs, group_sizes, group_offset))
  res_out = _call_gmm_silu(
      lhs=lhs,
      rhs=rhs,
      group_sizes=group_sizes,
      group_offset=group_offset,
      preferred_element_type=preferred_element_type,
      tiling=tiling,
      fwd_rhs_buffer_count=fwd_rhs_buffer_count,
      multi_output=True,
  )
  assert isinstance(res_out, tuple)
  act, gate, up = res_out
  lhs_res = lhs.without_ste() if isinstance(lhs, quantizations.Fp8SteTokens) else lhs
  rhs_res = rhs.without_ste() if isinstance(rhs, quantizations.Fp8SteWeight) else rhs
  residual = (lhs_res, rhs_res, group_sizes, group_offset, gate, up)
  if return_pre_act:
    return (act, gate, up), residual
  return act, residual


def _gmm_silu_bwd(
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, ...],
    fwd_rhs_buffer_count: int | None,
    return_pre_act: bool,
    use_dlhs_transpose_rhs: bool,
    residual: tuple[
        jnp.ndarray | quantizations.Fp8SteTokens,
        jnp.ndarray | quantizations.Fp8SteWeight,
        jnp.ndarray,
        jnp.ndarray | None,
        jnp.ndarray,
        jnp.ndarray,
    ],
    grad: Any,
) -> tuple[jnp.ndarray | quantizations.Fp8SteTokens | None, jnp.ndarray | quantizations.Fp8SteWeight | None, None, None]:
  """Backward pass for `_gmm_silu_vjp` (supports `symbolic_zeros=True`)."""
  del fwd_rhs_buffer_count
  lhs, rhs, group_sizes, group_offset, gate, up = residual
  out_dtype = jnp.dtype(preferred_element_type)
  if return_pre_act:
    d_act, d_gate_in, d_up_in = grad
    dgate = None if isinstance(d_gate_in, jax.custom_derivatives.SymbolicZero) else d_gate_in
    dup = None if isinstance(d_up_in, jax.custom_derivatives.SymbolicZero) else d_up_in
    if not isinstance(d_act, jax.custom_derivatives.SymbolicZero):
      dgate_a, dup_a = _dswiglu_f32(d_act, gate, up)
      if dgate is None:
        dgate = dgate_a.astype(out_dtype)
      else:
        dgate = (dgate.astype(jnp.float32) + dgate_a).astype(out_dtype)
      if dup is None:
        dup = dup_a.astype(out_dtype)
      else:
        dup = (dup.astype(jnp.float32) + dup_a).astype(out_dtype)
    if dgate is None and dup is None:
      return None, None, None, None
    if dgate is None:
      dgate = jnp.zeros_like(gate, dtype=out_dtype)
    if dup is None:
      dup = jnp.zeros_like(up, dtype=out_dtype)
  else:
    if isinstance(grad, jax.custom_derivatives.SymbolicZero):
      return None, None, None, None
    dgate_f32, dup_f32 = _dswiglu_f32(grad, gate, up)
    dgate = dgate_f32.astype(out_dtype)
    dup = dup_f32.astype(out_dtype)

  is_ste_lhs = isinstance(lhs, quantizations.Fp8SteTokens)
  # tgmm_v2's lhs_scale is per-K (not per-row), so dequantize Fp8SteTokens for DRHS.
  lhs_val = lhs.dequantize() if is_ste_lhs else lhs
  d_gate_up = jnp.concatenate([dgate.astype(out_dtype), dup.astype(out_dtype)], axis=-1)
  dlhs, _ = _dlhs_run_tokamax_v2(
      d_gate_up,
      rhs,
      group_sizes,
      group_offset,
      lhs.dtype,
      tiling,
      use_gmm_v2_heuristic_tiling=False,
      use_dlhs_transpose_rhs=use_dlhs_transpose_rhs,
  )
  drhs = _drhs_run_tokamax_v2(
      d_gate_up,
      lhs_val,
      group_sizes,
      group_offset,
      rhs.shape[0],
      rhs.dtype,
      tiling,
      use_gmm_v2_heuristic_tiling=False,
  )
  if is_ste_lhs:
    dlhs = lhs.cotangent(dlhs)
  if isinstance(rhs, quantizations.Fp8SteWeight):
    drhs = rhs.cotangent(drhs)
  return dlhs, drhs, None, None


_gmm_silu_vjp.defvjp(_gmm_silu_fwd, _gmm_silu_bwd, symbolic_zeros=True)


def gmm_silu(
    lhs: jnp.ndarray | quantizations.Fp8SteTokens,
    rhs: jnp.ndarray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    preferred_element_type: jax.typing.DTypeLike = jnp.bfloat16,
    tiling: tuple[int, ...] = (128, 128, 128) * 3,
    group_offset: jnp.ndarray | None = None,
    fwd_rhs_buffer_count: int | None = None,
    return_pre_act: bool = False,
    use_dlhs_transpose_rhs: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Prefused `[gate | up]` up-projection GMM with fused SwiGLU epilogue via Tokamax `gmm_fuser`.

  Args:
    lhs: Routed token activations `[M, K]`.
    rhs: Contiguous prefused expert weights `[G, K, 2*N]` (`[gate | up]`) or an `Fp8SteWeight` carrier.
    group_sizes: Per-expert token counts `[num_total_groups]`.
    preferred_element_type: Output element dtype for `act` (and `gate`, `up`).
    tiling: 9-tuple `(fwd_m, fwd_k, fwd_n, dlhs_m, dlhs_k, dlhs_n, drhs_m, drhs_k, drhs_n)`.
      Requires `fwd_n >= 2 * N` so `jax.lax.split` spans the full width in one N-tile.
    group_offset: Optional starting group index for local experts.
    fwd_rhs_buffer_count: Optional RHS pipeline buffer count (`>= 2`) for the forward kernel.
    return_pre_act: If True, returns `(act, gate, up)` so a downstream `gmm_dswiglu` / `gmm_dswiglu_bwd`
      can fuse dSwiGLU into the down-projection DLHS kernel and send `(dgate, dup)` directly back.
    use_dlhs_transpose_rhs: Whether to use native `transpose_rhs=True` in the `wi` DLHS GMM.

  Returns:
    `act` `[M, N]` if `return_pre_act=False`, else `(act, gate, up)` each `[M, N]`.
  """
  _require_upstream_multi_output_fuser()
  if lhs.ndim != 2 or rhs.ndim != 3:
    raise ValueError(f"gmm_silu expects 2D lhs and 3D rhs, got lhs={lhs.shape}, rhs={rhs.shape}.")
  is_ste_lhs = isinstance(lhs, quantizations.Fp8SteTokens)
  if is_ste_lhs and not (isinstance(rhs, quantizations.Fp8SteWeight) and rhs.native):
    raise NotImplementedError("gmm_silu with Fp8SteTokens lhs requires native FP8 rhs (Fp8SteWeight(native=True)).")
  lhs_align_dtype = lhs.codes.dtype if is_ste_lhs else lhs.dtype
  _validate_fused_m_alignment("gmm_silu", lhs.shape[0], lhs_align_dtype, preferred_element_type)
  two_n = rhs.shape[-1]
  if two_n % 2 != 0 or (two_n // 2) % 128 != 0:
    raise ValueError(f"gmm_silu requires rhs.shape[-1] == 2*N with N % 128 == 0, got {rhs.shape}.")
  if len(tiling) < 9:
    raise ValueError(f"gmm_silu requires a 9-element tiling tuple, got length {len(tiling)}.")
  if tiling[2] < two_n:
    raise ValueError(f"gmm_silu requires fwd tile_n >= 2 * N ({two_n}), got {tiling[2]}.")
  if fwd_rhs_buffer_count is not None:
    if isinstance(fwd_rhs_buffer_count, bool) or not isinstance(fwd_rhs_buffer_count, int) or fwd_rhs_buffer_count < 2:
      raise ValueError(f"fwd_rhs_buffer_count must be an int >= 2 or None, got {fwd_rhs_buffer_count!r}.")
  return _gmm_silu_vjp(
      lhs,
      rhs,
      group_sizes,
      group_offset,
      jnp.dtype(preferred_element_type),
      tuple(int(x) for x in tiling[:9]),
      fwd_rhs_buffer_count,
      bool(return_pre_act),
      bool(use_dlhs_transpose_rhs),
  )


@functools.lru_cache(maxsize=64)
def _jitted_fused_gmm_dswiglu_dlhs(
    module_ids: tuple[int, int, int],
    tile_m: int,
    tile_k: int,
    tile_n: int,
    vmem_limit_bytes: int | None,
    out_dtype: jnp.dtype,
    transpose_rhs: bool,
    has_row_scale: bool,
    has_rhs_contract_scale: bool = False,
    rhs_dequant_dtype: jnp.dtype | None = None,
):
  """Returns a cached JIT-fused `gmm_v2_fusible` for `wo` DLHS + dSwiGLU (+ optional router dot)."""
  del module_ids
  assert gmm_fuser is not None and tokamax_gmm_v2 is not None and op_fusion is not None
  fuser_tiles = tokamax_gmm_v2.TileSizes(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=tile_m)

  def _epilogue_with_scale(u_f32, gate_arr, up_arr, rs_128_arr):
    g_f32 = gate_arr.astype(jnp.float32)
    up_f32 = up_arr.astype(jnp.float32)
    sig = jax.lax.logistic(g_f32)
    silu_g = g_f32 * sig
    # Match the quantized/rounded `act` used in forward while avoiding an HBM read of `act`.
    act_f32 = (silu_g * up_f32).astype(out_dtype).astype(jnp.float32)
    # Router-weight grad: dot[i] = <u[i], act[i]> = <dout[i], act[i] @ wo[g]>.
    # Emit as 128-lane-aligned [M, 128] f32 to satisfy gmm_fuser's lane constraint.
    dot_1d = jax.lax.reduce_sum(u_f32 * act_f32, (1,))
    dot_2d = jax.lax.broadcast_in_dim(dot_1d, (u_f32.shape[0], 128), (0,))
    # `rs_128_arr` holds `[row_scale, 0, ..., 0]` (128-lane aligned); sum over lanes is IEEE-754 bit-exact.
    rs_1d = jax.lax.reduce_sum(rs_128_arr, (1,))
    da_f32 = u_f32 * jax.lax.broadcast_in_dim(rs_1d, u_f32.shape, (0,))
    dsilu = sig * (1.0 + g_f32 * (1.0 - sig))
    dgate = (da_f32 * up_f32 * dsilu).astype(out_dtype)
    dup = (da_f32 * silu_g).astype(out_dtype)
    return dgate, dup, dot_2d

  def _epilogue_no_scale(u_f32, gate_arr, up_arr):
    g_f32 = gate_arr.astype(jnp.float32)
    up_f32 = up_arr.astype(jnp.float32)
    sig = jax.lax.logistic(g_f32)
    silu_g = g_f32 * sig
    dsilu = sig * (1.0 + g_f32 * (1.0 - sig))
    dgate = (u_f32 * up_f32 * dsilu).astype(out_dtype)
    dup = (u_f32 * silu_g).astype(out_dtype)
    return dgate, dup

  if has_rhs_contract_scale:
    if has_row_scale:

      def _fused_dlhs_contract_with_scale(dout_arr, wo_codes, wo_cscale, gate_arr, up_arr, rs_128_arr, gs, g_offset):
        assert gmm_fuser is not None
        u_f32 = gmm_fuser.gmm_v2_fusible(
            lhs=dout_arr,
            rhs=wo_codes,
            group_sizes=gs,
            group_offset=g_offset,
            tile_info=fuser_tiles,
            vmem_limit_bytes=vmem_limit_bytes,
            preferred_element_type=jnp.float32,
            maybe_quantize_lhs=False,
            transpose_rhs=transpose_rhs,
            rhs_contract_scale=wo_cscale,
            rhs_dequant_dtype=rhs_dequant_dtype,
        )
        return _epilogue_with_scale(u_f32, gate_arr, up_arr, rs_128_arr)

      return jax.jit(op_fusion.fuse(_fused_dlhs_contract_with_scale))

    def _fused_dlhs_contract(dout_arr, wo_codes, wo_cscale, gate_arr, up_arr, gs, g_offset):
      assert gmm_fuser is not None
      u_f32 = gmm_fuser.gmm_v2_fusible(
          lhs=dout_arr,
          rhs=wo_codes,
          group_sizes=gs,
          group_offset=g_offset,
          tile_info=fuser_tiles,
          vmem_limit_bytes=vmem_limit_bytes,
          preferred_element_type=jnp.float32,
          maybe_quantize_lhs=False,
          transpose_rhs=transpose_rhs,
          rhs_contract_scale=wo_cscale,
          rhs_dequant_dtype=rhs_dequant_dtype,
      )
      return _epilogue_no_scale(u_f32, gate_arr, up_arr)

    return jax.jit(op_fusion.fuse(_fused_dlhs_contract))

  if has_row_scale:

    def _fused_dlhs_with_scale(dout_arr, wo_arr, gate_arr, up_arr, rs_128_arr, gs, g_offset):
      assert gmm_fuser is not None
      u_f32 = gmm_fuser.gmm_v2_fusible(
          lhs=dout_arr,
          rhs=wo_arr,
          group_sizes=gs,
          group_offset=g_offset,
          tile_info=fuser_tiles,
          vmem_limit_bytes=vmem_limit_bytes,
          preferred_element_type=jnp.float32,
          transpose_rhs=transpose_rhs,
      )
      return _epilogue_with_scale(u_f32, gate_arr, up_arr, rs_128_arr)

    return jax.jit(op_fusion.fuse(_fused_dlhs_with_scale))

  def _fused_dlhs(dout_arr, wo_arr, gate_arr, up_arr, gs, g_offset):
    assert gmm_fuser is not None
    u_f32 = gmm_fuser.gmm_v2_fusible(
        lhs=dout_arr,
        rhs=wo_arr,
        group_sizes=gs,
        group_offset=g_offset,
        tile_info=fuser_tiles,
        vmem_limit_bytes=vmem_limit_bytes,
        preferred_element_type=jnp.float32,
        transpose_rhs=transpose_rhs,
    )
    return _epilogue_no_scale(u_f32, gate_arr, up_arr)

  return jax.jit(op_fusion.fuse(_fused_dlhs))


@quantizations.without_qwix_interception
def gmm_dswiglu_bwd(
    dout: jnp.ndarray,
    act: jnp.ndarray,
    gate: jnp.ndarray,
    up: jnp.ndarray,
    wo: jnp.ndarray | quantizations.Fp8SteWeight,
    group_sizes: jnp.ndarray,
    *,
    group_offset: jnp.ndarray | None = None,
    preferred_element_type: jax.typing.DTypeLike = jnp.bfloat16,
    tiling: tuple[int, ...] = (128, 128, 128) * 3,
    row_scale: jnp.ndarray | None = None,
    use_dlhs_transpose_rhs: bool = False,
    transpose_drhs: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray | None, jnp.ndarray | quantizations.Fp8SteWeight]:
  """Fused `wo` backward: DLHS + dSwiGLU (+ optional router-weight dot) + DRHS TGMM.

  Computes `u = dout @ wo^T` inside `gmm_v2_fusible` with a multi-output epilogue returning
  `(dgate, dup)` (and `dot[i] = <u[i], act[i]>` when `row_scale` is provided), plus `dwo` via
  upstream Tokamax `tgmm_v2` (transposed `[G, emb, mlp]` when `transpose_drhs=True`).
  """
  fuser, up_gmm, _, fusion = _require_upstream_multi_output_fuser()
  if dout.ndim != 2 or act.ndim != 2 or gate.ndim != 2 or up.ndim != 2 or wo.ndim != 3:
    raise ValueError(
        "gmm_dswiglu_bwd expects 2D (dout, act, gate, up) and 3D wo; "
        f"got dout={dout.shape}, act={act.shape}, gate={gate.shape}, up={up.shape}, wo={wo.shape}."
    )
  _validate_fused_m_alignment(
      "gmm_dswiglu_bwd", dout.shape[0], dout.dtype, act.dtype, gate.dtype, up.dtype, preferred_element_type
  )
  mlp_dim = wo.shape[1]
  if mlp_dim % 128 != 0:
    raise ValueError(f"gmm_dswiglu_bwd requires wo.shape[1] (mlp_dim) divisible by 128, got {mlp_dim}.")
  if len(tiling) < 9:
    raise ValueError(f"gmm_dswiglu_bwd requires a 9-element tiling tuple, got length {len(tiling)}.")
  if tiling[5] < mlp_dim:
    raise ValueError(f"gmm_dswiglu_bwd requires dlhs tile_n >= mlp_dim ({mlp_dim}), got {tiling[5]}.")

  out_dtype = jnp.dtype(preferred_element_type)
  rhs_contract_scale = None
  if (
      isinstance(wo, quantizations.Fp8SteWeight)
      and wo.vmem_dlhs
      and _can_use_rhs_contract_scale(use_dlhs_transpose_rhs, False, (*tiling[:5], mlp_dim, *tiling[6:]), wo.codes.shape)
  ):
    _require_upstream_kwargs(
        ("rhs_contract_scale", "rhs_dequant_dtype"),
        getattr(up_gmm, "gmm_v2", None),
        getattr(fuser, "gmm_v2_fusible", None),
    )
    kernel_transpose_rhs, dlhs_rhs, rhs_contract_scale = True, wo.codes, wo.scale
  else:
    wo_dense = wo.dequantize() if isinstance(wo, quantizations.Fp8SteWeight) else wo
    kernel_transpose_rhs = bool(use_dlhs_transpose_rhs) and jax.dtypes.itemsize_bits(wo_dense.dtype) >= 8
    dlhs_rhs = wo_dense if kernel_transpose_rhs else wo_dense.swapaxes(1, 2)
  go_1d = _group_offset_1d(group_offset)
  has_contract = rhs_contract_scale is not None
  fn = _jitted_fused_gmm_dswiglu_dlhs(
      (id(fuser), id(up_gmm), id(fusion)),
      int(tiling[3]),
      int(tiling[4]),
      int(mlp_dim),
      _tpu_vmem_limit_bytes(),
      out_dtype,
      kernel_transpose_rhs,
      row_scale is not None,
      has_contract,
      jnp.dtype(wo.dtype) if has_contract else None,
  )
  if row_scale is not None:
    rs_128 = jnp.pad(row_scale[:, None].astype(jnp.float32), ((0, 0), (0, 127)))
    if has_contract:
      dgate, dup, dot_2d = fn(dout, dlhs_rhs, rhs_contract_scale, gate, up, rs_128, group_sizes, go_1d)
    else:
      dgate, dup, dot_2d = fn(dout, dlhs_rhs, gate, up, rs_128, group_sizes, go_1d)
    dot: jnp.ndarray | None = dot_2d[:, 0]
    act_for_drhs = (act.astype(jnp.float32) * row_scale[:, None].astype(jnp.float32)).astype(act.dtype)
  else:
    if has_contract:
      dgate, dup = fn(dout, dlhs_rhs, rhs_contract_scale, gate, up, group_sizes, go_1d)
    else:
      dgate, dup = fn(dout, dlhs_rhs, gate, up, group_sizes, go_1d)
    dot = None
    act_for_drhs = act

  dwo: Any = _drhs_run_tokamax_v2(
      dout,
      act_for_drhs,
      group_sizes,
      group_offset,
      wo.shape[0],
      wo.dtype,
      tiling,
      use_gmm_v2_heuristic_tiling=False,
      transpose_out=transpose_drhs,
  )
  if isinstance(wo, quantizations.Fp8SteWeight) and not transpose_drhs:
    dwo = wo.cotangent(dwo)
  return dgate, dup, dot, dwo


@functools.partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10))
def _gmm_dswiglu_vjp(
    act: jnp.ndarray,
    wo: jnp.ndarray | quantizations.Fp8SteWeight,
    gate: jnp.ndarray,
    up: jnp.ndarray,
    group_sizes: jnp.ndarray,
    group_offset: jnp.ndarray | None,
    rhs_transposed_anchor: jnp.ndarray | None,
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, ...],
    use_dlhs_transpose_rhs: bool,
    transpose_drhs: bool,
) -> jnp.ndarray:
  """Internal custom-VJP down-projection GMM with fused dSwiGLU backward."""
  del gate, up, rhs_transposed_anchor, use_dlhs_transpose_rhs, transpose_drhs
  return _fwd_run_tokamax_v2(
      lhs=act,
      rhs=wo,
      group_sizes=group_sizes,
      preferred_element_type=preferred_element_type,
      tiling=tiling,
      use_gmm_v2_heuristic_tiling=False,
      group_offset=group_offset,
      partial_sum=None,
  )


def _gmm_dswiglu_fwd(
    act: Any,
    wo: Any,
    gate: Any,
    up: Any,
    group_sizes: Any,
    group_offset: Any,
    rhs_transposed_anchor: Any,
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, ...],
    use_dlhs_transpose_rhs: bool,
    transpose_drhs: bool,
):
  """Forward pass for `_gmm_dswiglu_vjp`: runs `act @ wo` and saves `(act, wo, gate, up)`."""
  act, wo, gate, up, group_sizes, group_offset, rhs_transposed_anchor = _unwrap_primal(
      (act, wo, gate, up, group_sizes, group_offset, rhs_transposed_anchor)
  )
  out = _gmm_dswiglu_vjp(
      act,
      wo,
      gate,
      up,
      group_sizes,
      group_offset,
      rhs_transposed_anchor,
      preferred_element_type,
      tiling,
      use_dlhs_transpose_rhs,
      transpose_drhs,
  )
  wo_res = wo.without_ste() if isinstance(wo, quantizations.Fp8SteWeight) else wo
  return out, (act, wo_res, gate, up, group_sizes, group_offset)


def _gmm_dswiglu_bwd(
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, ...],
    use_dlhs_transpose_rhs: bool,
    transpose_drhs: bool,
    residual: tuple[
        jnp.ndarray,
        jnp.ndarray | quantizations.Fp8SteWeight,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray | None,
    ],
    grad: Any,
) -> tuple[
    None,
    jnp.ndarray | quantizations.Fp8SteWeight | None,
    jnp.ndarray | None,
    jnp.ndarray | None,
    None,
    None,
    jnp.ndarray | None,
]:
  """Backward pass for `_gmm_dswiglu_vjp`: emits `(None, dwo, dgate, dup, None, None, dwo_t)`."""
  del preferred_element_type
  if isinstance(grad, jax.custom_derivatives.SymbolicZero):
    return None, None, None, None, None, None, None
  act, wo, gate, up, group_sizes, group_offset = residual
  dgate, dup, _, dwo = gmm_dswiglu_bwd(
      grad,
      act,
      gate,
      up,
      wo,
      group_sizes,
      group_offset=group_offset,
      preferred_element_type=act.dtype,
      tiling=tiling,
      row_scale=None,
      use_dlhs_transpose_rhs=use_dlhs_transpose_rhs,
      transpose_drhs=transpose_drhs,
  )
  if transpose_drhs:
    return None, None, dgate, dup, None, None, dwo
  return None, dwo, dgate, dup, None, None, None


_gmm_dswiglu_vjp.defvjp(_gmm_dswiglu_fwd, _gmm_dswiglu_bwd, symbolic_zeros=True)


def gmm_dswiglu(
    act: jnp.ndarray,
    wo: jnp.ndarray | quantizations.Fp8SteWeight,
    gate: jnp.ndarray,
    up: jnp.ndarray,
    group_sizes: jnp.ndarray,
    preferred_element_type: jax.typing.DTypeLike = jnp.bfloat16,
    tiling: tuple[int, ...] = (128, 128, 128) * 3,
    group_offset: jnp.ndarray | None = None,
    use_dlhs_transpose_rhs: bool = False,
    rhs_transposed_anchor: jnp.ndarray | None = None,
) -> jnp.ndarray:
  """Down-projection GMM (`act @ wo`) whose backward fuses dSwiGLU into `wo` DLHS.

  Returns `None` (symbolic zero) for `act`'s cotangent and routes `(dgate, dup)` directly to
  `(gate, up)` produced by `gmm_silu(..., return_pre_act=True)`. Composes with
  `rhs_transposed_anchor` (`moe_transpose_wo_drhs=True`).

  Args:
    act: Routed SwiGLU activations `[M, mlp]`.
    wo: Expert down-projection weights `[G, mlp, emb]` or an `Fp8SteWeight` carrier.
    gate: Pre-activation gate tensor `[M, mlp]` from `gmm_silu(..., return_pre_act=True)`.
    up: Pre-activation up tensor `[M, mlp]` from `gmm_silu(..., return_pre_act=True)`.
    group_sizes: Per-expert token counts `[num_total_groups]`.
    preferred_element_type: Output element dtype for the forward down-projection.
    tiling: 9-tuple `(fwd_m, fwd_k, fwd_n, dlhs_m, dlhs_k, dlhs_n, drhs_m, drhs_k, drhs_n)` with `dlhs_n >= mlp`.
    group_offset: Optional starting group index for local experts.
    use_dlhs_transpose_rhs: Whether to use native `transpose_rhs=True` in the `wo` DLHS GMM.
    rhs_transposed_anchor: Optional `[G, emb, mlp]` anchor routing transposed `dwo^T` (`moe_transpose_wo_drhs=True`).

  Returns:
    Down-projection output `[M, emb]` with dtype `preferred_element_type`.
  """
  _require_upstream_multi_output_fuser()
  if act.ndim != 2 or wo.ndim != 3 or gate.ndim != 2 or up.ndim != 2:
    raise ValueError(
        "gmm_dswiglu expects 2D (act, gate, up) and 3D wo; "
        f"got act={act.shape}, wo={wo.shape}, gate={gate.shape}, up={up.shape}."
    )
  _validate_fused_m_alignment("gmm_dswiglu", act.shape[0], act.dtype, gate.dtype, up.dtype, preferred_element_type)
  mlp_dim = wo.shape[1]
  if mlp_dim % 128 != 0:
    raise ValueError(f"gmm_dswiglu requires wo.shape[1] (mlp_dim) divisible by 128, got {mlp_dim}.")
  if len(tiling) < 9:
    raise ValueError(f"gmm_dswiglu requires a 9-element tiling tuple, got length {len(tiling)}.")
  if tiling[5] < mlp_dim:
    raise ValueError(f"gmm_dswiglu requires dlhs tile_n >= mlp_dim ({mlp_dim}), got {tiling[5]}.")
  transpose_drhs = rhs_transposed_anchor is not None
  if transpose_drhs:
    expected_anchor_shape = (wo.shape[0], wo.shape[2], wo.shape[1])
    if rhs_transposed_anchor.shape != expected_anchor_shape:
      raise ValueError(f"rhs_transposed_anchor shape {rhs_transposed_anchor.shape} must match {expected_anchor_shape}.")
    if jnp.dtype(rhs_transposed_anchor.dtype) != jnp.dtype(wo.dtype):
      raise ValueError(f"rhs_transposed_anchor dtype {rhs_transposed_anchor.dtype} must match wo dtype {wo.dtype}.")
  return _gmm_dswiglu_vjp(
      act,
      wo,
      gate,
      up,
      group_sizes,
      group_offset,
      rhs_transposed_anchor,
      jnp.dtype(preferred_element_type),
      tuple(int(x) for x in tiling[:9]),
      bool(use_dlhs_transpose_rhs),
      transpose_drhs,
  )
