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
    rhs: jnp.ndarray,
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
    # TODO(amandaliang): get rid of the qwix_rule in favor of Qwix's interception feature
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
  gmm_fwd_bwd.defvjp(_gmm_fwd, functools.partial(_gmm_bwd, lhs_dtype, rhs_dtype))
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
    rhs: jnp.ndarray,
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
    tuple[jnp.ndarray, jnp.ndarray | qpl.QArray, jnp.ndarray | qpl.QArray],
    tuple[
        jnp.ndarray | qpl.QArray,
        jnp.ndarray | qpl.QArray,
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
  if use_tokamax_backend and not use_gmm_v2:
    out = _fwd_run_tokamax_v1(lhs, rhs, group_sizes, preferred_element_type, use_manual_quantization)
  elif use_tokamax_backend and use_gmm_v2:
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
  return (out, lhs, rhs), (
      lhs,
      rhs,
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


def _upstream_tiles(
    tile_info: gmm_v2.TileSizes,
    up_gmm: Any,
    rhs_buffer_count: int | None = None,
):
  """Converts MaxText TileSizes into upstream Tokamax `gmm_v2.TileSizes`."""
  kwargs: dict[str, Any] = {
      "tile_m": tile_info.tile_m,
      "tile_k": tile_info.tile_k,
      "tile_n": tile_info.tile_n,
      "bucket_base": tile_info.tile_m,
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
) -> Literal["fuser", "upstream", "fork"]:
  """Selects the GMM v2 execution backend route.

  | Condition                                                        | Route      |
  |------------------------------------------------------------------|------------|
  | rhs_buffer_count set + 3D lhs, not ps, aligned                   | "fuser"    |
  | rhs_buffer_count set + other explicit tile_info (non-fwd ps)     | "upstream" |
  | tail_chunks=True, heuristic tile_info, or forward partial_sum    | "fork"     |
  | 3D lhs, not partial_sum, explicit full_dim or aligned divisor    | "fuser"    |
  | Explicit-tile 2D, 3D out/bwd partial_sum, or unaligned tile_k    | "upstream" |
  """
  del out_is_3d  # Only tail_chunks, heuristic tiling, forward partial_sum, and fuser eligibility affect the route.
  if rhs_buffer_count is not None:
    if tail_chunks or callable(tile_info):
      raise NotImplementedError(
          "rhs_buffer_count requires explicit tiling and tail_chunks=False on upstream Tokamax gmm_v2."
      )
    if has_partial_sum and in_fwd:
      raise NotImplementedError("rhs_buffer_count is not supported with forward partial_sum on upstream Tokamax gmm_v2.")
    if lhs_ndim == 3 and not has_partial_sum and _is_fuser_aligned_tile(tile_info.tile_k, k_dim):
      return "fuser"
    return "upstream"
  if tail_chunks or callable(tile_info) or (has_partial_sum and in_fwd):
    # Forward partial_sum (embedding chunking under jax.checkpoint) stays on the fork until
    # upstream tokamax gmm_v2's jax.new_ref/pl.kernel/jax.freeze path works under JAX remat.
    return "fork"
  if lhs_ndim == 3 and not has_partial_sum and _is_fuser_aligned_tile(tile_info.tile_k, k_dim):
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
):
  """Returns a cached jax.jit-wrapped fused GMM callable so eager calls reuse the JIT cache."""
  del module_ids
  assert gmm_fuser is not None and tokamax_gmm_v2 is not None and op_fusion is not None
  fuser_tiles = _upstream_tiles(
      gmm_v2.TileSizes(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n),
      tokamax_gmm_v2,
      rhs_buffer_count=rhs_buffer_count,
  )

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
    tile_info: gmm_v2.TileSizes | Callable[..., gmm_v2.TileSizes],
    preferred_element_type: jax.typing.DTypeLike,
    maybe_quantize_lhs: bool = True,
    zero_initialize: bool = True,
    transpose_rhs: bool = False,
    out_is_3d: bool = False,
    tail_chunks: bool = False,
    in_fwd: bool = False,
    rhs_buffer_count: int | None = None,
) -> jnp.ndarray:
  """Routes GMM v2 paths (including `rhs_buffer_count` overrides) through upstream Tokamax gmm_fuser / gmm_v2."""
  if (fuser := gmm_fuser) is not None and (up_gmm := tokamax_gmm_v2) is not None and (fusion := op_fusion) is not None:
    route = _gmm_route(
        lhs.ndim,
        out_is_3d,
        partial_sum is not None,
        tile_info,
        tail_chunks,
        k_dim=lhs.shape[1] * lhs.shape[2] if lhs.ndim == 3 else None,
        in_fwd=in_fwd,
        rhs_buffer_count=rhs_buffer_count,
    )
    if route == "fuser":
      assert not callable(tile_info)
      fn = _jitted_fused_gmm(
          (id(fuser), id(up_gmm), id(fusion)),
          int(tile_info.tile_m),
          int(tile_info.tile_k),
          int(tile_info.tile_n),
          _tpu_vmem_limit_bytes(),
          jnp.dtype(preferred_element_type),
          bool(maybe_quantize_lhs),
          bool(zero_initialize),
          bool(transpose_rhs),
          rhs_buffer_count,
      )
      out = fn(lhs, rhs, group_sizes, rhs_scale, _group_offset_1d(group_offset), lhs_scale)
      return out.reshape(out.shape[0], out.shape[1] // 128, 128) if out_is_3d else out
    if route == "upstream":
      assert not callable(tile_info)
      ps_2d = _to_2d(partial_sum) if partial_sum is not None else None
      out = up_gmm.gmm_v2(
          lhs=_to_2d(lhs),
          rhs=rhs,
          group_sizes=group_sizes,
          rhs_scale=rhs_scale,
          partial_sum=ps_2d,
          tile_info=_upstream_tiles(tile_info, up_gmm, rhs_buffer_count=rhs_buffer_count),
          vmem_limit_bytes=_tpu_vmem_limit_bytes(),
          preferred_element_type=jnp.dtype(preferred_element_type),
          group_offset=_group_offset_1d(group_offset),
          lhs_scale=lhs_scale,
          maybe_quantize_lhs=maybe_quantize_lhs,
          zero_initialize=zero_initialize,
          transpose_rhs=transpose_rhs,
      )
      return out.reshape(out.shape[0], out.shape[1] // 128, 128) if out_is_3d else out
  elif rhs_buffer_count is not None:
    raise NotImplementedError(
        "rhs_buffer_count requires upstream Tokamax gmm_v2 with TileSizes.rhs_buffer_count (tokamax > 0.0.18)."
    )

  fallback_tiles = gmm_v2.calculate_tiling if callable(tile_info) else tile_info
  return gmm_v2.gmm_v2(
      lhs=lhs,
      rhs=rhs,
      group_sizes=group_sizes,
      rhs_scale=rhs_scale,
      partial_sum=partial_sum,
      tile_info=fallback_tiles,
      preferred_element_type=preferred_element_type,
      group_offset=group_offset,
      lhs_scale=lhs_scale,
      maybe_quantize_lhs=maybe_quantize_lhs,
      zero_initialize=zero_initialize,
      transpose_rhs=transpose_rhs,
      out_is_3d=out_is_3d,
      tail_chunks=tail_chunks,
  )


def _fwd_run_tokamax_v2(
    lhs: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray | qpl.QArray,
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

  if isinstance(rhs, qpl.QArray):
    rhs_operand = rhs.qvalue
    rhs_scale = _fwd_prepare_rhs_scale(rhs)

  # When lhs is already a QArray (e.g. from quantized token all-gather), extract raw
  # qvalue buffer and skip redundant internal quantization inside gmm_v2.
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
    maybe_quantize_lhs = True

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
        jnp.ndarray | qpl.QArray,
        jnp.ndarray,
        jnp.ndarray | None,
        jnp.ndarray | None,
        bool,
        bool,
        object,
    ],
    grad: jnp.ndarray,
) -> tuple[
    jnp.ndarray | qpl.QArray,
    jnp.ndarray | qpl.QArray | None,
    None,
    None,
    jnp.ndarray | None,
    jnp.ndarray | None,
    None,
    None,
    jnp.ndarray | qpl.QArray | None,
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

  # 1. Scale Application & QArray Unwrapping
  dlhs_dout, drhs_dout, lhs, rhs = _bwd_prepare_inputs(
      grad,
      residual_lhs,
      residual_rhs,
      group_sizes,
      use_gmm_v2,
      quantization_rule,
  )

  # 2. Backward Pass Quantization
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

  if transpose_drhs:
    return dlhs, None, None, None, d_existing_out, dpartial_sum, None, None, drhs
  return dlhs, drhs, None, None, d_existing_out, dpartial_sum, None, None, None


def _check_tc_unsort_bwd_supported(
    lhs: jnp.ndarray | qpl.QArray,
    rhs: jnp.ndarray | qpl.QArray,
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
    rhs: jnp.ndarray | qpl.QArray,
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
    rhs: jnp.ndarray | qpl.QArray,
    group_sizes: jnp.ndarray,
    use_gmm_v2: bool,
    quantization_rule: qwix.QtRule | None,
) -> tuple[jnp.ndarray | qpl.QArray, jnp.ndarray | qpl.QArray, jnp.ndarray, jnp.ndarray]:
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
    rhs: jnp.ndarray,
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
  if use_tokamax_backend and not use_gmm_v2:
    dlhs = _dlhs_run_tokamax_v1(
        dlhs_dout,
        rhs,
        group_sizes,
        lhs_dtype,
        use_manual_quantization,
    )
    return dlhs, False
  elif use_tokamax_backend and use_gmm_v2:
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
  else:
    dlhs = _dlhs_run_megablox(dlhs_dout, rhs, group_sizes, group_offset, lhs_dtype, tiling, interpret, lhs_vma_axes)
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
    rhs: jnp.ndarray,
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

  # DLHS contracts rhs [g, k, n] over n: the kernel either reads it natively (use_dlhs_transpose_rhs) or takes an
  # explicit rhs^T [g, n, k]. Sub-byte rhs always takes rhs^T, since gmm_v2 rejects transpose_rhs for sub-byte dtypes.
  kernel_transpose_rhs = use_dlhs_transpose_rhs and jax.dtypes.itemsize_bits(rhs.dtype) >= 8
  dlhs_rhs = rhs if kernel_transpose_rhs else rhs.swapaxes(1, 2)

  # The kernel adds partial_sum after applying its lhs_scale, so partial_sum can only go into the kernel
  # when every scale on dlhs (dlhs_dout.scale and, with partial_sum, the pre-quantized lhs scale) is
  # folded into that per-tensor lhs_scale. Otherwise scale and accumulate after the kernel.
  scales = [s for s in (dlhs_dout.scale if is_qarray_dout else None, lhs_scale) if s is not None]
  can_fuse_scale = (fuse_dlhs_scale or partial_sum is not None) and all(s.size == 1 for s in scales)
  kernel_lhs_scale = None
  kernel_partial_sum = None
  lhs_scale_applied = False
  if can_fuse_scale:
    for scale in scales:
      scale = scale.astype(jnp.float32).reshape(1, 1)
      kernel_lhs_scale = scale if kernel_lhs_scale is None else kernel_lhs_scale * scale
    lhs_scale_applied = lhs_scale is not None
    kernel_partial_sum = partial_sum

  dlhs = _call_gmm_v2(
      lhs=dlhs_lhs,
      rhs=dlhs_rhs,
      group_sizes=group_sizes,
      # rhs scale is already applied to dlhs_lhs
      rhs_scale=None,
      partial_sum=kernel_partial_sum,
      tile_info=dlhs_tiling,
      preferred_element_type=lhs_dtype,
      group_offset=group_offset,
      lhs_scale=kernel_lhs_scale,
      transpose_rhs=kernel_transpose_rhs,
      # Bypass internal quantization if incoming dlhs_dout is already a QArray, or when lhs_scale is a
      # post-matmul scale rather than a quantization scale.
      maybe_quantize_lhs=not is_qarray_dout and kernel_lhs_scale is None,
      zero_initialize=not (fuse_3d_dlhs_ps and out_is_3d and kernel_partial_sum is not None),
      out_is_3d=out_is_3d,
      tail_chunks=tail_chunks,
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
) -> Literal["fuser", "upstream", "fork"]:
  """Selects the TGMM v2 execution backend route.

  | Condition                                                        | Route      |
  |------------------------------------------------------------------|------------|
  | transpose_out=True + 3D lhs/rhs, not ps, aligned                 | "fuser"    |
  | transpose_out=True + other explicit tile_info                    | "upstream" |
  | heuristic (callable) tile_info                                   | "fork"     |
  | 3D lhs or rhs, not partial_sum, explicit aligned tiles           | "fuser"    |
  | Explicit-tile 2D calls, 3D partial_sum, or unaligned tiles       | "upstream" |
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
  if callable(tile_info):
    # Heuristic tiling stays on the fork until the forked kernels are removed (b/589764835).
    return "fork"
  if (lhs_ndim == 3 or rhs_ndim == 3) and not has_partial_sum:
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
    rhs_scale: jnp.ndarray | None,
    group_offset: jnp.ndarray | None,
    partial_sum: jnp.ndarray | None,
    preferred_element_type: jax.typing.DTypeLike,
    tiling: tuple,
    use_gmm_v2_heuristic_tiling: bool,
    transpose_out: bool = False,
) -> jnp.ndarray:
  """Routes DRHS TGMM v2 paths (including `transpose_out=True`) through upstream Tokamax gmm_fuser / tgmm_v2."""
  explicit_tiles = gmm_v2.TileSizes(tile_m=tiling[6], tile_k=tiling[7], tile_n=tiling[8])
  tile_info = tgmm_v2.calculate_tgmm_tiling if use_gmm_v2_heuristic_tiling else explicit_tiles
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
        tile_info,
        k_dim=lhs.shape[1] * lhs.shape[2] if lhs.ndim == 3 else None,
        n_dim=rhs.shape[1] * rhs.shape[2] if rhs.ndim == 3 else None,
        transpose_out=transpose_out,
    )
    if route == "fuser":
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
          tile_info=_upstream_tiles(explicit_tiles, up_gmm),
          vmem_limit_bytes=_tpu_vmem_limit_bytes(),
          **extra_kwargs,
      )
  elif transpose_out:
    raise NotImplementedError(
        "transpose_out=True requires upstream Tokamax tgmm_v2 with `transpose_out` support (tokamax > 0.0.18)."
    )

  return tgmm_v2.tgmm_v2(
      lhs=lhs,
      rhs=rhs,
      group_sizes=group_sizes,
      num_actual_groups=num_actual_groups,
      rhs_scale=rhs_scale,
      partial_sum=partial_sum,
      precision=jax.lax.Precision.DEFAULT,
      preferred_element_type=preferred_element_type,
      group_offset=group_offset,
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
