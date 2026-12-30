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


"""MoE related Layers."""

from collections.abc import Callable, Sequence
import contextlib
import dataclasses
import enum
import functools
import inspect
import math
import random
from typing import Any, Iterable, Literal, NamedTuple, Optional, Tuple, Union

from aqt.jax.v2 import aqt_tensor as aqt
from flax import nnx
from flax import struct
import jax
from jax import ad_checkpoint as adc
from jax.experimental.compute_on import compute_on
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu
from jax.experimental import xla_metadata
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.common import common_types as ctypes
from maxtext.common.common_types import ShardMode
from maxtext.configs import types as maxtext_types
from maxtext.configs.types import (
    A2A_QUANT_FORMATS,
    A2A_QUANT_SUPPORTED,
    parse_a2a_quant_method,
    uses_deferred_fp8_token_dispatch,
)
from maxtext.kernels import megablox as mblx
from maxtext.kernels import moe_combine_tc
from maxtext.kernels import sort_activations
from maxtext.kernels.ragged import a2a_quant_pallas
from maxtext.kernels.ragged.ragged_gather import ragged_gather_1d
from maxtext.kernels.ragged.ragged_sort import a2a_ragged_sort
from maxtext.kernels.ragged.ragged_sort import a2a_ragged_unsort
from maxtext.kernels.ragged.ragged_sort import ring_ragged_sort
from maxtext.kernels.ragged.ragged_sort import ring_ragged_unsort
from maxtext.kernels.ragged.ragged_sort import ring_ragged_unsort_down_projection
from maxtext.kernels.ragged.ragged_sort_tc import local_ep_ragged_sort_tc
from maxtext.kernels.ragged.ragged_sort_tc import ring_ragged_sort_tc
from maxtext.kernels.ragged.ragged_sort_tc import ring_ragged_unsort_tc
from maxtext.kernels.ragged.ragged_sort_tc import tc_buffer_row_weights
from maxtext.kernels.ragged.ragged_sort_tc import tc_unsort_reduce
from maxtext.layers import deepseek41_quant, linears, nnx_wrappers, quantizations
from maxtext.layers import batch_split_auto
from maxtext.layers import batch_split_ragged
from maxtext.layers import batch_split_te_moe
from maxtext.layers import fsdp_prefetch
from maxtext.layers import moe_fused_gmm3d
from maxtext.layers import moe_replica_planner
from maxtext.layers import moe_replica_weights
from maxtext.layers.initializers import (
    BatchedNdInitializer,
    NdInitializer,
    call_nd_initializer,
    default_bias_init,
    nd_dense_init,
)
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import sparsity_utils
from maxtext.utils.sharding import (
    CompoundLogicalAxis,
    adjust_pspec_for_indivisible_shapes,
    create_sharding,
    fsdp_axes_for_dim,
    get_logical_axis_rules,
    logical_to_mesh_axes,
    logical_to_spec,
    maybe_shard_with_logical,
    maybe_shard_with_pspec,
    mesh_axes_for_dim,
    remove_expert_from_partition_spec,
    remove_fsdp_from_partition_spec,
    remove_incompatible_mesh_axes_from_partition_spec,
    remove_mesh_axes_from_partition_spec,
    remove_size_one_mesh_axis,
)
import numpy as np
import qwix
from qwix.contrib.sparsity import sparsity_module
import qwix.pallas as qpl
import tokamax

set_xla_metadata = xla_metadata.set_xla_metadata


DISPATCH = "dispatch"
COMBINE = "combine"
WI_0 = "wi_0"
WI_1 = "wi_1"
WO = "wo"

_TE_MOE_CHECKPOINT_NAMES = {
    "wi_0_checkpoint_name": "moe_mlpwi_0",
    "wi_1_checkpoint_name": "moe_mlpwi_1",
    "wo_checkpoint_name": "moe_mlpwo",
    "dispatch_checkpoint_name": "te_moe_dispatch_remat_location",
}


def _reduced_axes(w) -> frozenset:
  """Mesh axes a weight is typed `reduced` over (all-gathered by fsdp_prefetch); empty for non-JAX values.

  Expert kernels may be quantized containers (e.g. qwix QArrays) rather than arrays, which have no such type.
  """
  if not isinstance(w, jax.Array):  # Includes tracers.
    return frozenset()
  spec = getattr(getattr(jax.typeof(w), "sharding", None), "spec", None)
  return frozenset(spec.reduced) if spec is not None else frozenset()


def _fsdp_all_gather_to_reduced_kw(w: jax.Array, fsdp_axes: str | tuple[str, ...]) -> dict[str, str]:
  """Returns `{'to': 'reduced'}` when `w` carries `fsdp_axes` in its `check_vma` varying set."""
  axes = (fsdp_axes,) if isinstance(fsdp_axes, str) else tuple(fsdp_axes)
  mat = getattr(jax.typeof(w), "manual_axis_type", None)
  varying = getattr(mat, "varying", frozenset()) if mat is not None else frozenset()
  return {"to": "reduced"} if axes and set(axes).issubset(varying) else {}


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _fsdp_all_gather_major_rs(w: jax.Array, fsdp_axes: str | tuple[str, ...], dim: int) -> jax.Array:
  """All-gathers `w` on `dim` over `fsdp_axes` and pins `dim` major-most before backward `psum_scatter`.

  When `w_gathered.shape[dim] // gather_size` does not divide the TPU sublane/lane tile along `dim`
  (e.g. GPT-OSS 2880 / 8 = 360), XLA's `AllReduceFolder` cannot fold a `shard_map`-boundary `all-reduce` +
  `dynamic-slice` into a `reduce-scatter`, and SparseCore offloading rewrites a minor/sublane-dimension
  `reduce-scatter` back into `all-reduce` + `dynamic-slice`. Laying out the cotangent with `dim` major-most
  makes each FSDP shard a contiguous untiled slice so XLA emits a direct `reduce-scatter`.
  """
  return jax.lax.all_gather(w, fsdp_axes, axis=dim, tiled=True, **_fsdp_all_gather_to_reduced_kw(w, fsdp_axes))


def _fsdp_all_gather_major_rs_fwd(w: jax.Array, fsdp_axes: str | tuple[str, ...], dim: int):
  """Forward pass for `_fsdp_all_gather_major_rs`."""
  return jax.lax.all_gather(w, fsdp_axes, axis=dim, tiled=True, **_fsdp_all_gather_to_reduced_kw(w, fsdp_axes)), None


def _fsdp_all_gather_major_rs_bwd(fsdp_axes: str | tuple[str, ...], dim: int, _, g: jax.Array):
  """Backward pass for `_fsdp_all_gather_major_rs`: major-most layout constraint + `psum_scatter`."""
  dim = dim % g.ndim
  g = with_layout_constraint(g, Layout((dim,) + tuple(i for i in range(g.ndim) if i != dim)))
  return (jax.lax.psum_scatter(g, fsdp_axes, scatter_dimension=dim, tiled=True),)


_fsdp_all_gather_major_rs.defvjp(_fsdp_all_gather_major_rs_fwd, _fsdp_all_gather_major_rs_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _make_transposed_grad_anchor(
    w_param: jax.Array,
    anchor_pspec: P,
    transposed_param_pspec: P,
    mesh: Mesh,
    shard_mode: ShardMode,
) -> jax.Array:
  """Creates a zero-cost [E, N, K] anchor whose backward reduce-scatters dW^T before transposing.

  Forward broadcasts a scalar zero to `(E, N, K)` (elided by XLA) with `anchor_pspec`.
  Backward receives `dW^T` `[E, N, K]` directly from `tgmm_v2(..., transpose_out=True)`,
  constrains it to `transposed_param_pspec` so FSDP reduce-scatters along axis 1 without a
  full-size pre-scatter HBM transpose copy, fences with `optimization_barrier` so XLA does not
  commute the transpose ahead of the reduce-scatter, and swaps axes `(1, 2)` only on the
  1/FSDP-sized shard.
  """
  del transposed_param_pspec  # Only consumed in the backward pass.
  out = jax.lax.broadcast(
      jnp.zeros((), dtype=w_param.dtype),
      (w_param.shape[0], w_param.shape[2], w_param.shape[1]),
  )
  return maybe_shard_with_pspec(out, anchor_pspec, mesh=mesh, shard_mode=shard_mode)


def _make_transposed_grad_anchor_fwd(
    w_param: jax.Array,
    anchor_pspec: P,
    transposed_param_pspec: P,
    mesh: Mesh,
    shard_mode: ShardMode,
) -> tuple[jax.Array, None]:
  """Forward pass for `_make_transposed_grad_anchor` (no saved residuals)."""
  return _make_transposed_grad_anchor(w_param, anchor_pspec, transposed_param_pspec, mesh, shard_mode), None


def _make_transposed_grad_anchor_bwd(
    anchor_pspec: P,
    transposed_param_pspec: P,
    mesh: Mesh,
    shard_mode: ShardMode,
    _: None,
    g_t: jax.Array,
) -> tuple[jax.Array]:  # pylint: disable=g-one-element-tuple
  """Backward pass: reduce-scatter `dW^T` along axis 1, then transpose the local shard."""
  g_t = maybe_shard_with_pspec(g_t, anchor_pspec, mesh=mesh, shard_mode=shard_mode)
  g_t = maybe_shard_with_pspec(g_t, transposed_param_pspec, mesh=mesh, shard_mode=shard_mode)
  g_t = jax.lax.optimization_barrier(g_t)
  return (jnp.swapaxes(g_t, 1, 2),)


_make_transposed_grad_anchor.defvjp(_make_transposed_grad_anchor_fwd, _make_transposed_grad_anchor_bwd)


def _get_te_moe_checkpoint_kwargs(moe_fn) -> dict[str, str]:
  """Return supported TE MoE output remat names."""
  parameters = inspect.signature(moe_fn).parameters
  return {name: label for name, label in _TE_MOE_CHECKPOINT_NAMES.items() if name in parameters}


def _get_te_moe_cudnn_gmm_fusion_kwargs(disable_cudnn_gmm_fusion: bool) -> dict[str, bool]:
  """Disable cuDNN GMM fusion when explicitly requested, otherwise preserve TE's default."""
  return {"use_cudnn_fusion": False} if disable_cudnn_gmm_fusion else {}


def _get_te_moe_weight_layout_kwargs(moe_fn) -> dict[str, bool]:
  """Declare MaxText's standard [E, K, 2N] FC1 storage when TE accepts the layout flag.

  TE infers the layout from the FC1 shape, which is ambiguous when K == 2N (e.g. DeepSeek V4).
  """
  if "cudnn_native_weight_layout" in inspect.signature(moe_fn).parameters:
    return {"cudnn_native_weight_layout": False}
  return {}


@jax.custom_vjp
def _split_gate_up(out: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Split the fused [rows, 2N] gmm output into (gate, up) halves.

  Plain slicing makes XLA assemble the cotangent with two dynamic-update-slices
  (pad + add) in backward; the custom VJP concatenates the two half-gradients
  once, which fuses into the following tgmm/gmm input.
  """
  n = out.shape[-1] // 2
  return out[..., :n], out[..., n:]


def _split_gate_up_fwd(out: jax.Array) -> tuple[tuple[jax.Array, jax.Array], None]:
  return _split_gate_up(out), None


def _split_gate_up_bwd(_residuals: None, grads: tuple[jax.Array, jax.Array]) -> tuple[jax.Array]:
  grad_gate, grad_up = grads
  return (jnp.concatenate([grad_gate, grad_up], axis=-1),)


_split_gate_up.defvjp(_split_gate_up_fwd, _split_gate_up_bwd)


def _use_moe_tc_kernel(layer, flag: str, is_qarray: bool = False) -> bool:
  """Whether the `flag` (`moe_tc_permute` / `moe_tc_combine`) TensorCore kernel replaces the default op in this call.

  The kernels are for training shapes: with model_call_mode=inference (decode / rollout, a few tokens per shard)
  the default op is kept. Their custom VJPs are per shard, so they need expert parallelism = 1 and tensor
  parallelism = 1 (which would shard the activations over columns), and unquantized activations.
  """
  if not getattr(layer.config, flag, False) or layer.config.model_call_mode == "inference":
    return False
  num_ep, num_tp = layer.get_expert_parallelism_size(), layer.get_tensor_parallelism_size()
  if is_qarray or num_ep != 1 or num_tp != 1:
    raise ValueError(
        f"{flag}=True requires unquantized activations, expert parallelism = 1 and tensor parallelism = 1,"
        f" got is_qarray={is_qarray}, expert_parallelism={num_ep}, tensor_parallelism={num_tp}."
    )
  return True


@struct.dataclass
class RouteMetadata:
  """EP communication state needed to undo the forward all-to-all after expert computation."""

  # Index of this device's EP shard.
  expert_shard_id: int
  # Permutation of [tokens received by this expert shard], sorted by local expert ID.
  local_sorted_indices: Optional[jax.Array]
  # Shape [num_ep].  Aggregates group_sizes per EP shard; tracks how many local tokens are routed to each EP shard.
  reshaped_group_sizes: Optional[jax.Array]
  # Shape [num_ep, num_ep]. all_gather of reshaped_group_sizes across EP shards.
  # [i, j] = number of tokens from batch shard i sent to expert shard j.
  all_shards_group_sizes: Optional[jax.Array]
  # Optional online hot-expert replication plan produced by ra2a_and_route for _moe_body.
  replica_plan: Optional[Any] = None
  # Precomputed dispatch/combine (input_offsets, send_sizes, output_offsets, recv_sizes) tuples and
  # dispatch buffer row count so combine and backward reuse offsets without extra collectives.
  dispatch_a2a_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None
  combine_a2a_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None
  dispatch_buffer_size: int | None = None
  # TcRouting produced by local_permute_tc so unsort_output_and_ra2a reuses dispatch-side routing.
  local_tc_routing: Any = None


class BatchSplitExpertsAux(NamedTuple):
  """Non-differentiable per-microbatch outputs of `RoutedMoE.batch_split_experts`.

  Attributes:
    counts: Raw expert counts for the routed-bias update (None when unused).
    has_overflow: Per-device ragged-buffer overflow flags (like the `moe_has_overflow` sow of `sparse_matmul`).
    te_total_recv_tokens: Per-rank pre-drop padded receive counts from TE NCCL-EP (None outside TE MoE).
    te_recv_capacity: Scalar receive capacity per rank from TE NCCL-EP (None outside TE MoE).
  """

  counts: Any
  has_overflow: Any = None
  te_total_recv_tokens: Any = None
  te_recv_capacity: Any = None


@dataclasses.dataclass(frozen=True)
class _BatchSplitSparseMatmulAux:
  """Internal third-tuple payload returned by `sparse_matmul` for `batch_split_experts`."""

  counts: jax.Array | None
  has_overflow: jax.Array
  hooks: tuple[jax.Array, jax.Array, jax.Array] | None


@struct.dataclass
class RouteOutput:
  """Holds state of routing output"""

  # Shape [num experts], tracks number of local tokens routed to every expert.
  group_sizes: jax.Array
  # Indices of experts chosen for each token.
  selected_experts: jax.Array
  # Tokens sorted by experts they are routed to.
  sorted_selected_experts: jax.Array
  # Weights for each of the selected experts.
  weights: jax.Array
  # Auxiliary loss for token distribution among experts.
  lb_loss: Optional[jax.Array]
  # Dynamic bias updates for loss-free load balancing, used only for Deepseek models
  bias_updates: Optional[jax.Array]
  # Shape [local experts], tracks number of local tokens routed to every local expert.
  local_group_sizes: Optional[jax.Array] = None
  has_overflow: bool | jax.Array = False
  # log_required_ragged_buffer_factor probe: minimum ragged_buffer_factor that would have avoided drops, max over
  # the mesh (float32 scalar). None when the probe is off.
  required_rbf: Optional[jax.Array] = None
  # Scalar max over expert shards (and, after the mesh reduction, over EP groups) of the
  # tokens routed to a shard divided by the perfectly balanced load. Only set when
  # moe_log_max_load_ratio=True on sparse_matmul MoE (ring-of-experts ragged or ragged all-to-all).
  max_load_ratio: Optional[jax.Array] = None
  # Inverse of sorted_selected_experts on the ring-of-experts ragged path, so the unsort backward does not re-sort to
  # get it. Set when moe_routing_maps is not "remat", and always with moe_routing_index_math="count".
  topk_argsort_indices: Optional[jax.Array] = None
  # moe_tc_ragged_sort: TcRouting shared by the TensorCore ragged sort and unsort of this chunk.
  tc_routing: Optional[Any] = None
  # log_moe_dropped_frac probe: replicated [1] float32 fraction of routed tokens dropped by a capped
  # ragged buffer across the full batch. None when the probe is off.
  dropped_frac: Optional[jax.Array] = None
  # Optional [num_slots, 1] float32 routing weights already permuted by TensorCore sort.
  sorted_weights: Optional[jax.Array] = None


class SparseMatmulArgs(NamedTuple):
  """Positional schema for `RoutedMoE.sparse_matmul`'s `jax.shard_map` arguments and `in_specs`."""

  inputs: Any
  gate_logits: Any
  pre_bias_logits: Any
  w0: Any
  w1: Any
  wo: Any
  w0_bias: Any
  w1_bias: Any
  wo_bias: Any
  decoder_tokens: Any
  rngs: Any
  forced_routed_experts: Any
  per_expert_scale: Any
  token_mask: Any
  moe_qwag_weight_amax: Any
  wo_anchor: Any


# Checkpoint name (and remat-location config field) of the routing state saved by `moe_packed_routing_maps`.
MOE_PACKED_ROUTING_MAPS = moe_fused_gmm3d.MOE_PACKED_ROUTING_MAPS


def _save_packed_routing_maps(config) -> bool:
  """Whether `moe_packed_routing_maps` saves the routing state of the top-k router and the packed routing sort."""
  return getattr(config, "moe_packed_routing_maps", "remat") != "remat"


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _sort_packed_route_and_weights(packed_route: jax.Array, weights_1d: jax.Array, save_routing: bool = False):
  """Sorts `(packed_route, weights_1d)` on TensorCore so `sorted_coeffs` avoids a SparseCore gather."""
  return _sort_packed_route_and_weights_fwd(packed_route, weights_1d, save_routing)[0]


def _sort_packed_route_and_weights_fwd(packed_route: jax.Array, weights_1d: jax.Array, save_routing: bool):
  sorted_packed, sorted_w = jax.lax.sort((packed_route, weights_1d), dimension=0, num_keys=1, is_stable=False)
  sort_indices = (sorted_packed & jnp.uint32(0xFFFFF)).astype(jnp.int32)
  sorted_coeffs = sorted_w[:, None]
  if save_routing:
    sort_indices = adc.checkpoint_name(sort_indices, MOE_PACKED_ROUTING_MAPS)
    sorted_coeffs = adc.checkpoint_name(sorted_coeffs, MOE_PACKED_ROUTING_MAPS)
  return (sort_indices, sorted_coeffs), sort_indices


def _sort_packed_route_and_weights_bwd(save_routing: bool, sort_indices: jax.Array, g):
  del save_routing
  _, grad_sorted_coeffs = g
  grad_w = (
      jnp.zeros_like(grad_sorted_coeffs)
      .at[sort_indices]
      .add(grad_sorted_coeffs, mode="promise_in_bounds", unique_indices=True)[:, 0]
  )
  return None, grad_w


_sort_packed_route_and_weights.defvjp(_sort_packed_route_and_weights_fwd, _sort_packed_route_and_weights_bwd)


def _truncate_matrix(all_shards_group_sizes: jax.Array, buffer_size: int) -> jax.Array:
  """Truncates the traffic matrix to fit in buffer_size on receiver side.

  When ragged_buffer_factor > 0, the receiver buffer has a fixed capacity
  (buffer_size). Due to routing imbalance, some shards might receive more tokens
  than this capacity. We use a prefix sum to deterministically truncate the
  received tokens on all shards, ensuring we don't write out of bounds.
  """
  cumsum = jnp.cumsum(all_shards_group_sizes, axis=0)
  clamped_cumsum = jnp.minimum(cumsum, buffer_size)
  clamped_cumsum_extended = jnp.concatenate(
      [
          jnp.zeros((1, all_shards_group_sizes.shape[1]), dtype=clamped_cumsum.dtype),
          clamped_cumsum,
      ],
      axis=0,
  )
  return jnp.diff(clamped_cumsum_extended, axis=0)


def _sort_activations(
    inputs: jax.Array,
    sort_indices: jax.Array,
    use_custom_vjp: bool,
    inv_sort_indices: jax.Array | None = None,
) -> jax.Array:
  """Sort activations by `sort_indices`.

  If `use_custom_vjp=True`, then we use a custom backward pass that
  reverses the sort order. Specifically, this unsort operation is simply a sort
  with `jnp.argsort(sort_indices)` as the sort indices (or `inv_sort_indices`
  when precomputed). This is only needed in the case where the compiler
  generates a less efficient backward pass op.

  Note that `use_custom_vjp=True` assumes that `sort_indices` is a permutation
  of `jnp.arange(inputs.shape[0])`.

  Args:
    inputs: `(tokens, ...)`-shaped array of input activations to sort.
    sort_indices: `(tokens,)`-shaped array containing the sort order.
    use_custom_vjp: Whether to use the explicit backward pass.
    inv_sort_indices: Optional precomputed inverse permutation of `sort_indices`.

  Returns:
    `(tokens, ...)`-shaped array of input activations sorted by `sort_indices`.
  """
  assert inputs.shape[0] == sort_indices.shape[0]

  with jax.named_scope("sort_activations"):
    if use_custom_vjp:
      if inv_sort_indices is None:
        return _sort_activations_custom(inputs, sort_indices)
      return _sort_activations_custom_with_inv(inputs, sort_indices, inv_sort_indices)
    return inputs[sort_indices, ...]


def _invert_permutation(perm: jax.Array) -> jax.Array:
  """Inverse of a 1D permutation: `argsort` on TPU, O(n) unique-index scatter elsewhere."""
  return jnp.argsort(perm) if pltpu.is_tpu_device() else sort_activations.invert_permutation(perm)


def _route_activations(inputs: jax.Array, selected_experts: jax.Array) -> jax.Array:
  """Groups token activations by expert without materializing Top-K copies."""
  selected_experts = selected_experts.reshape((inputs.shape[0], -1))
  # When use_gather_mosaic_kernel=False, use the general JAX backward, which
  # gathers and sums gradients from all expert copies of each token. The
  # optimized Mosaic gather-reduce kernel currently requires exactly 8 selected
  # experts per token and is enabled only by the specialized batch-split path.
  return sort_activations.route(inputs, selected_experts, use_gather_mosaic_kernel=False)


@jax.custom_vjp
def _sort_activations_custom(inputs: jax.Array, sort_indices: jax.Array) -> jax.Array:
  """Sort functions with custom vjp."""
  return inputs[sort_indices, ...]


def _sort_activations_custom_fwd(inputs: jax.Array, sort_indices: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Forward pass of the custom vjp for `_sort_activations()`."""
  return _sort_activations_custom(inputs, sort_indices), sort_indices


def _sort_activations_custom_bwd(residuals: jax.Array, grads: jax.Array) -> tuple[jax.Array, None]:
  """Backward pass of the custom vjp for `_sort_activations()`."""
  sort_indices = residuals
  return _sort_activations_custom(grads, _invert_permutation(sort_indices)), None


_sort_activations_custom.defvjp(_sort_activations_custom_fwd, _sort_activations_custom_bwd)


@jax.custom_vjp
def _sort_activations_custom_with_inv(
    inputs: jax.Array, sort_indices: jax.Array, inv_sort_indices: jax.Array
) -> jax.Array:
  """`_sort_activations_custom` whose backward gathers by a caller-provided inverse instead of recomputing it."""
  del inv_sort_indices
  return inputs[sort_indices, ...]


def _sort_activations_custom_with_inv_fwd(
    inputs: jax.Array, sort_indices: jax.Array, inv_sort_indices: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  """Forward pass saving `(sort_indices, inv_sort_indices)` for the backward gather."""
  return inputs[sort_indices, ...], (sort_indices, inv_sort_indices)


def _sort_activations_custom_with_inv_bwd(
    residuals: tuple[jax.Array, jax.Array], grads: jax.Array
) -> tuple[jax.Array, None, None]:
  """Backward pass: unsort by the precomputed inverse (itself differentiable via `sort_indices`)."""
  sort_indices, inv_sort_indices = residuals
  return _sort_activations_custom_with_inv(grads, inv_sort_indices, sort_indices), None, None


_sort_activations_custom_with_inv.defvjp(_sort_activations_custom_with_inv_fwd, _sort_activations_custom_with_inv_bwd)


def _gather_repeat_activations(
    inputs: jax.Array,
    sort_indices: jax.Array,
    num_experts_per_tok: int,
    use_custom_vjp: bool,
) -> jax.Array:
  """Fuses `jnp.repeat(inputs, num_experts_per_tok, axis=0)[sort_indices]`.

  Avoids materializing the `(tokens * K, ...)` repeated activation tensor in HBM.
  """
  assert inputs.shape[0] * num_experts_per_tok == sort_indices.shape[0]
  if num_experts_per_tok == 1:
    return _sort_activations(inputs, sort_indices, use_custom_vjp)
  with jax.named_scope("sort_activations"):
    if use_custom_vjp:
      return _gather_repeat_activations_custom(inputs, sort_indices, num_experts_per_tok)
    return inputs[sort_indices // num_experts_per_tok, ...]


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _gather_repeat_activations_custom(
    inputs: jax.Array,
    sort_indices: jax.Array,
    num_experts_per_tok: int,
) -> jax.Array:
  """Forward gather for `_gather_repeat_activations`."""
  return inputs[sort_indices // num_experts_per_tok, ...]


def _gather_repeat_activations_custom_fwd(
    inputs: jax.Array,
    sort_indices: jax.Array,
    num_experts_per_tok: int,
) -> tuple[jax.Array, jax.Array]:
  """Forward pass of custom vjp for `_gather_repeat_activations`."""
  return _gather_repeat_activations_custom(inputs, sort_indices, num_experts_per_tok), sort_indices


def _gather_repeat_activations_custom_bwd(
    num_experts_per_tok: int,
    residuals: jax.Array,
    grads: jax.Array,
) -> tuple[jax.Array, None]:
  """Backward pass: unsort grads and sum across `num_experts_per_tok` (f32 accumulation for bf16)."""
  sort_indices = residuals
  num_tokens = sort_indices.shape[0] // num_experts_per_tok
  # Reshaping [tokens * k, emb] to [tokens, k, emb] splits TPU 8-sublane tiles
  # into a materialized HBM relayout when k % 8 != 0, whereas gathering in
  # [k, tokens, emb] order keeps `tokens` sublane-aligned as a zero-copy bitcast.
  tpu_sublane_size = 8
  if num_experts_per_tok % tpu_sublane_size != 0:
    revert_indices = jnp.reshape(_invert_permutation(sort_indices), (num_tokens, num_experts_per_tok)).T.reshape(-1)
    inv_revert_indices = (sort_indices % num_experts_per_tok) * num_tokens + (sort_indices // num_experts_per_tok)
    unsorted = _sort_activations_custom_with_inv(grads, revert_indices, inv_revert_indices)
    grad_inputs = jnp.sum(unsorted.reshape(num_experts_per_tok, num_tokens, *grads.shape[1:]), axis=0)
  else:
    unsorted = _sort_activations_custom_with_inv(grads, _invert_permutation(sort_indices), sort_indices)
    grad_inputs = jnp.sum(unsorted.reshape(num_tokens, num_experts_per_tok, *grads.shape[1:]), axis=1)
  return grad_inputs, None


_gather_repeat_activations_custom.defvjp(_gather_repeat_activations_custom_fwd, _gather_repeat_activations_custom_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def _ste_quantize_tokens(
    x: jax.Array,
    qtype: jax.typing.DTypeLike,
    channelwise_axes: Tuple[int, ...],
    calibration_method: str,
) -> qpl.QArray:
  """Quantizes token activations to QArray with Straight-Through Estimator (STE) backward.

  `qpl.quantize` computes `absmax` without `stop_gradient` and applies `jnp.clip` at the
  quantized type bounds. Because `ops.gmm` backward scales incoming `dlhs` cotangents by
  `residual_lhs.scale`, differentiating directly through `qpl.quantize` would differentiate
  `1 / scale` (distorting the per-token argmax element's gradient) and zero clipped elements.
  Dividing `g_qa.qvalue` by the forward `scale` (saved as the only residual) in float32 recovers
  the exact STE gradient. This assumes nothing is clipped, i.e. an absmax scale factor >= 1.
  """
  return qpl.quantize(
      x,
      qtype=qtype,
      channelwise_axes=channelwise_axes,
      calibration_method=calibration_method,
  )


def _ste_quantize_tokens_fwd(
    x: jax.Array,
    qtype: jax.typing.DTypeLike,
    channelwise_axes: Tuple[int, ...],
    calibration_method: str,
) -> Tuple[qpl.QArray, jax.Array]:
  """Forward pass of _ste_quantize_tokens; saves only the JAX scale array as residual."""
  qa = _ste_quantize_tokens(x, qtype, channelwise_axes, calibration_method)
  return qa, qa.scale


def _ste_quantize_tokens_bwd(
    qtype: jax.typing.DTypeLike,
    channelwise_axes: Tuple[int, ...],
    calibration_method: str,
    scale: jax.Array,
    g_qa: qpl.QArray,
) -> Tuple[jax.Array]:
  """Backward pass of _ste_quantize_tokens; unscales incoming qvalue cotangent in float32."""
  del qtype, channelwise_axes, calibration_method
  scale_f32 = scale.astype(jnp.float32)
  safe_scale = jnp.where(scale_f32 != 0.0, scale_f32, 1.0)
  g_x = jnp.where(scale_f32 != 0.0, g_qa.qvalue.astype(jnp.float32) / safe_scale, 0.0).astype(scale.dtype)
  return (g_x,)


_ste_quantize_tokens.defvjp(_ste_quantize_tokens_fwd, _ste_quantize_tokens_bwd)


def _window_token_scale(
    scale_1d: jax.Array,
    token_ids_sorted: jax.Array,
    count: jax.Array,
    cap: int,
    start: jax.Array | None = None,
    *,
    use_single_sparsecore: bool = False,
    enforce_fallback: bool = False,
) -> jax.Array:
  """Gathers per-token scales into a truncated ragged buffer of `cap` rows.

  Mirrors the buffer windowing of `ring_ragged_sort` / `ring_ragged_sort_tc`
  (kernels/ragged/ragged_sort.py): sorted rows [start, start + count) land in buffer rows
  [0, count), and the remaining rows get scale 0. Keep in sync with those kernels.

  Args:
    scale_1d: (num_tokens,) per-token scale.
    token_ids_sorted: token id of each sorted slot; already windowed to the buffer if `start` is None.
    count: number of valid rows in the buffer.
    cap: buffer size (rows).
    start: offset of this shard's window in `token_ids_sorted`, or None if already windowed.
    use_single_sparsecore: If True, launch `ragged_gather_1d` on a single SparseCore.
    enforce_fallback: If True, force the pure-JAX fallback in `ragged_gather_1d`.

  Returns:
    (cap,) scale per buffer row.
  """
  return ragged_gather_1d(
      scale_1d,
      token_ids_sorted,
      cap,
      valid_start=jnp.int32(0),
      valid_end=count,
      src_offset=start,
      fill_value=0.0,
      use_single_sparsecore=use_single_sparsecore,
      enforce_fallback=enforce_fallback,
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def take_along_last_axis_dense_vjp(x: jax.Array, indices: jax.Array, num_classes: int) -> jax.Array:
  """`jnp.take_along_axis(x, indices, axis=-1)` whose backward is dense rather than a scatter-add.

  The transpose of `take_along_axis` is a scatter-add of the `[..., k]` cotangent into `[..., num_classes]`. On the
  TPU, XLA sorts the flattened indices and then runs an element-serial scatter; for DeepSeek routing
  ([tokens, 8] into [tokens, 256]) that is the largest VPU-lane op in the step. Here the backward is
  `d x[..., e] = sum_k g[..., k] * (indices[..., k] == e)`, one fused compare-select-reduce.

  Requires `0 <= indices < num_classes` (true for `lax.top_k` output). When the indices along the last axis are
  distinct (top-k), each output element receives at most one nonzero term, so the gradient equals the scatter-add
  result exactly; with repeated indices it is the same sum in a different order.
  """
  del num_classes
  return jnp.take_along_axis(x, indices, axis=-1)


def _take_along_last_axis_dense_vjp_fwd(x, indices, num_classes):
  del num_classes
  return jnp.take_along_axis(x, indices, axis=-1), indices


def _take_along_last_axis_dense_vjp_bwd(num_classes, indices, g):
  iota = jax.lax.broadcasted_iota(indices.dtype, (1,) * indices.ndim + (num_classes,), indices.ndim)
  hit = indices[..., None] == iota  # [..., k, num_classes]
  return jnp.sum(jnp.where(hit, g[..., None], jnp.zeros((), g.dtype)), axis=-2), None


take_along_last_axis_dense_vjp.defvjp(_take_along_last_axis_dense_vjp_fwd, _take_along_last_axis_dense_vjp_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def top_k_dense_vjp(x: jax.Array, k: int, num_classes: int, save_routing: bool = False) -> tuple[jax.Array, jax.Array]:
  """`jax.lax.top_k(x, k)` with a dense compare-select-reduce VJP instead of TPU scatter-add."""
  return _top_k_dense_vjp_fwd(x, k, num_classes, save_routing)[0]


def _top_k_dense_vjp_fwd(x, k, num_classes, save_routing):
  """`top_k_dense_vjp` forward; `save_routing` tags the top-k values and indices with the routing checkpoint name."""
  if x.shape[-1] != num_classes:
    raise ValueError(f"top_k_dense_vjp: num_classes={num_classes} must equal x.shape[-1]={x.shape[-1]}.")
  vals, idx = jax.lax.top_k(x, k)
  if save_routing:
    vals = adc.checkpoint_name(vals, MOE_PACKED_ROUTING_MAPS)
    if num_classes <= 256:
      idx_u8 = adc.checkpoint_name(idx.astype(jnp.uint8), MOE_PACKED_ROUTING_MAPS)
      idx = idx_u8.astype(idx.dtype)
    else:
      idx = adc.checkpoint_name(idx, MOE_PACKED_ROUTING_MAPS)
  return (vals, idx), idx


def _top_k_dense_vjp_bwd(k, num_classes, save_routing, idx, g):
  del k, save_routing
  dx, _ = _take_along_last_axis_dense_vjp_bwd(num_classes, idx, g[0])
  return (dx,)


top_k_dense_vjp.defvjp(_top_k_dense_vjp_fwd, _top_k_dense_vjp_bwd)


@quantizations.without_qwix_interception
def _one_hot_bias_lookup(experts_index: jax.Array, *biases: jax.Array | None) -> tuple[jax.Array | None, ...]:
  """Returns `bias[experts_index]` for each bias as an unquantized one-hot matmul.

  Assumes `experts_index` holds valid expert indices in `[0, bias.shape[0])` and finite `bias` entries. On TPU the
  matmul runs on the MXU and avoids the `[num_routed_tokens, dim]` gather buffers in forward/remat and the
  high-collision scatter-add in backward that `bias[experts_index]` compiles to.
  """
  one_hot_cache = {}

  def _project(bias):
    if bias is None:
      return None
    num_experts = bias.shape[0]
    key = (num_experts, bias.dtype)
    one_hot = one_hot_cache.get(key)
    if one_hot is None:
      one_hot = jax.nn.one_hot(experts_index, num_experts, dtype=bias.dtype)
      one_hot_cache[key] = one_hot
    # On TPU, DEFAULT truncates float16/float32 operands to bf16 on the MXU; HIGHEST preserves full mantissa.
    precision = jax.lax.Precision.DEFAULT if bias.dtype == jnp.bfloat16 else jax.lax.Precision.HIGHEST
    return jax.lax.dot_general(
        one_hot,
        bias,
        (((one_hot.ndim - 1,), (0,)), ((), ())),
        precision=precision,
        preferred_element_type=bias.dtype,
    )

  return tuple(_project(bias) for bias in biases)


def get_batchsplit_init_kernel_axes():
  return (
      ("expert_only", "embed_moe", None),
      ("expert_only", None, "embed_moe"),
  )


def random_routing(rng_key, gate_logits, num_experts_per_tok):
  """Performs random routing of tokens to experts.

  Args:
    rng_key: A JAX PRNGKey for randomness.
    gate_logits: A JAX array of shape (batch_size, sequence_length, num_experts)
      representing the logits for each expert.
    num_experts_per_tok: The number of experts to select for each token.

  Returns:
    A tuple containing:
      - top_k_indices: JAX array of shape (batch_size, sequence_length,
      num_experts_per_tok)
                       representing the indices of the selected experts for each
                       token.
      - top_k_weights: JAX array of shape (batch_size, sequence_length,
      num_experts_per_tok)
                       representing the weights for the selected experts.
  """
  bs, seq_len, num_experts = gate_logits.shape
  selected_num = bs * seq_len * num_experts_per_tok
  # Directly generate random integers in the range [0, num_experts)
  top_k_indices = jax.random.randint(
      rng_key,
      shape=(selected_num,),
      minval=0,
      maxval=num_experts,
      dtype=jnp.int32,
  )
  top_k_indices = top_k_indices.reshape(bs, seq_len, num_experts_per_tok)
  top_k_weights = jnp.take_along_axis(gate_logits, top_k_indices, axis=-1)
  return top_k_weights, top_k_indices


def valid_expert_mask(indices, num_experts):
  """True where an expert id is real.

  Forced routing marks unused slots with -1, and any out-of-range id is treated
  the same way.
  """
  return (indices >= 0) & (indices < num_experts)


def _top_2_in_group_sum(scores_grouped: jax.Array) -> jax.Array:
  """Sums the two largest scores along the last axis, accumulating in float32.

  This is mathematically equivalent to:
    `jnp.sum(jax.lax.top_k(scores_grouped, k=2)[0].astype(jnp.float32), axis=-1)`
  but avoids invoking `jax.lax.top_k`.

  Motivation:
    On TPU, `jax.lax.top_k` requires a sort. When the sorted dimension is small
    (e.g., DeepSeek-V3 has 256 experts divided into 8 groups, or 32 experts per
    group), it falls outside XLA:TPU's `SortPrefixFusion` requirements (which
    expects a power-of-two dimension >= 256). Consequently, XLA falls back to
    `BitonicSortEmitter`, which pads 32 elements into 128-wide vector registers
    and executes multiple compare-and-exchange stages, adding noticeable
    overhead per MoE layer.
    Using two sequential `jnp.max` reductions (with the first maximum masked out)
    replaces the sort with lightweight, fusible elementwise reductions.

  Args:
    scores_grouped: Array of shape `(..., n_routing_groups, experts_per_group)`.

  Returns:
    float32 array of shape `(..., n_routing_groups)` containing the sum of the
    two largest scores in each routing group.
  """
  if scores_grouped.shape[-1] < 2:
    raise ValueError("Each routing group needs at least 2 experts, got" f" {scores_grouped.shape[-1]}.")

  # 1. Find the first maximum along the group axis.
  max_1 = jnp.max(scores_grouped, axis=-1)

  # 2. Mask out the element at the first maximum to find the second maximum.
  # Note: `jnp.argmax` selects the lowest index in case of ties. Masking only
  # that single index ensures that groups with tied top scores (e.g., [5.0, 5.0])
  # correctly retain the second 5.0 as max_2, yielding 2 * max (identical to
  # `top_k`). Comparing against `broadcasted_iota` keeps the mask fusible without
  # materializing intermediate arrays.
  argmax_1 = jnp.argmax(scores_grouped, axis=-1)[..., None]
  lane = jax.lax.broadcasted_iota(argmax_1.dtype, scores_grouped.shape, scores_grouped.ndim - 1)
  max_2 = jnp.max(jnp.where(lane == argmax_1, -jnp.inf, scores_grouped), axis=-1)

  # 3. Cast both values to float32 before summation.
  return max_1.astype(jnp.float32) + max_2.astype(jnp.float32)


def topk_indices_by_argmax(scores: jax.Array, k: int) -> jax.Array:
  """`jax.lax.top_k(scores, k)[1]` without a sort (moe_routing_index_math="count").

  k passes of argmax over the last axis, each masking its winner to -inf. argmax returns the first maximal index,
  so ties go to the lower index, in the order top_k returns them. Clamping the initial scores to at least
  `jnp.finfo(scores.dtype).min` ensures that masking with `-inf` strictly lowers the winner even when a row has
  fewer than k finite entries (or is all `-inf`), selecting distinct indices `0..k-1` just like `top_k`. With k
  small against the expert count (10 of 512 for Qwen3.5-397B) the k reductions are expected to cost less than the
  sort top_k lowers to; this was timed only as part of moe_routing_index_math="count", not on its own.
  """
  lane = jax.lax.broadcasted_iota(jnp.int32, scores.shape, scores.ndim - 1)
  masked = jnp.maximum(scores, jnp.finfo(scores.dtype).min)
  picks = []
  for _ in range(k):
    pick = jnp.argmax(masked, axis=-1).astype(jnp.int32)
    picks.append(pick)
    masked = jnp.where(lane == pick[..., None], jnp.array(-jnp.inf, scores.dtype), masked)
  return jnp.stack(picks, axis=-1)


def calculate_load_balance_updates(
    top_k_indices, num_experts, rate, axis_names=None, return_counts=False, token_mask=None
):
  """Computes a bias adjustment update based on expert load.

  Used in DeepSeek V3: https://arxiv.org/html/2412.19437v1.
  Implementation reference: https://arxiv.org/pdf/2408.15664.

  Args:
      top_k_indices: Shape (batch, sequence, top_k).
      num_experts: Total number of experts.
      rate: The update rate.
      axis_names: Optional mesh axis names to reduce expert counts across.
        Defaults to None for backward compatibility. When provided, expert token
        counts are collectively reduced (psum) across these axes before
        computing the load balance updates.
      return_counts: If True, return the (reduced) per-expert token counts instead of the update, so a caller that
        splits the batch into microbatches (pipeline parallelism) can sum them and take the sign of the whole-batch
        load, as the reference does. Convert with `rate * sign(mean(counts) - counts)`.

  Returns:
      update: The value to add to the expert bias (or the expert counts). Shape (num_experts,).
  """
  expert_counts = calculate_expert_counts(top_k_indices, num_experts, axis_names=axis_names, token_mask=token_mask)
  if return_counts:
    return expert_counts
  return load_balance_updates_from_counts(expert_counts, num_experts, rate)


def calculate_expert_counts(top_k_indices, num_experts, axis_names=None, token_mask=None):
  """Counts the token assignments routed to each expert.

  Args:
      top_k_indices: Integer expert ids of any shape, e.g. (batch, sequence, top_k).
      num_experts: Total number of experts.
      axis_names: Optional mesh axis names to psum the counts across.
      token_mask: Optional boolean mask over token dimensions ``top_k_indices.shape[:-1]``.

  Returns:
      int32 array of shape (num_experts,).
  """
  if token_mask is not None:
    mask = jnp.asarray(token_mask, dtype=jnp.bool_)
    if mask.shape != top_k_indices.shape[:-1]:
      raise ValueError(f"token_mask shape {mask.shape} must match top_k_indices token dims {top_k_indices.shape[:-1]}.")
    top_k_indices = jnp.where(mask[..., None], top_k_indices, -1)
  flat_indices = top_k_indices.ravel()
  # one_hot rather than bincount: bincount clips out-of-range values, so the -1
  # padding that forced routing uses would all be counted as expert 0.
  expert_counts = jnp.sum(jax.nn.one_hot(flat_indices, num_experts, dtype=jnp.int32), axis=0)
  if axis_names:
    expert_counts = jax.lax.psum(expert_counts, axis_names)
  return expert_counts


def load_balance_updates_from_counts(expert_counts, num_experts, rate):
  """Loss-free-balancing bias update, rate * sign(mean_load - load), from expert counts.

  Matches Megatron-LM `get_updated_expert_bias` when `expert_counts` covers the full global batch.
  Supports shape (..., num_experts), e.g. (num_experts,) or scanned (num_layers, num_experts).
  """
  total_tokens = jnp.sum(expert_counts, axis=-1, keepdims=True)
  average_load = total_tokens / num_experts
  direction = jnp.sign(average_load - expert_counts)
  return direction * rate


def resolve_vl_bias_update_rate(config) -> float:
  """Returns the effective update rate for multimodal `bias_vl` (`0.0` freezes `bias_vl` by default)."""
  raw_vl_rate = float(getattr(config, "ds41_routed_bias_vl_update_rate", 0.0))
  return float(config.routed_bias_update_rate) if raw_vl_rate < 0.0 else raw_vl_rate


def finalize_deferred_bias_signal(partial_counts, config, rate: Optional[float] = None):
  """Reduces the stacked partial expert counts of defer_small_all_reduces into the routed-bias signal.

  Under defer_small_all_reduces each ring-of-experts MoE layer emits its local (per-shard) expert counts, per token
  chunk, instead of all-reducing them inside the layer. The layer scan stacks them, so the value arrives here with
  shape (..., num_parts, num_chunks, num_experts), where num_parts is the product of the mesh axes the counts were
  summed over (the batch axes except EP) and the leading axes are the stacked layers, if any. The sum over num_parts
  is the one all-reduce that replaces the per-layer ones. The rest repeats what the layer does without deferral: the
  counts are summed over chunks, then either one rate * sign(mean - counts) per layer is taken
  (load_balance_updates_from_counts), or, under gradient accumulation, the summed integer counts are returned so
  gradient_accumulation_loss_and_grad sums them over microbatches before its single sign. Integer counts make the
  result identical to the non-deferred path.

  Returns:
      (..., num_experts): the float bias update, or the int32 counts when gradient_accumulation_steps > 1, as the
      layer emits it without deferral.
  """
  counts = jnp.sum(partial_counts, axis=(-3, -2))  # (..., num_experts)
  if getattr(config, "gradient_accumulation_steps", 1) > 1:
    return counts
  effective_rate = config.routed_bias_update_rate if rate is None else rate
  return load_balance_updates_from_counts(counts, counts.shape[-1], effective_rate)


def finalize_deferred_intermediates(intermediate_outputs, config):
  """Applies finalize_deferred_bias_signal to deferred MoE bias count leaves when defer_small_all_reduces is on.

  The "moe_has_overflow" leaves need no rewrite: the layers emit them unreduced (per-device local flags) with or
  without the flag, and loss_fn reduces them once with jnp.any.
  """
  if not getattr(config, "defer_small_all_reduces", False):
    return intermediate_outputs
  vl_rate = resolve_vl_bias_update_rate(config)

  def _fix(path, leaf):
    keys = [getattr(k, "key", getattr(k, "name", None)) for k in path]
    if leaf is not None and getattr(leaf, "ndim", 0) >= 3 and jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.integer):
      if "moe_bias_vl_updates" in keys:
        return finalize_deferred_bias_signal(leaf, config, rate=vl_rate)
      if "moe_bias_updates" in keys:
        return finalize_deferred_bias_signal(leaf, config, rate=config.routed_bias_update_rate)
    return leaf

  return jax.tree_util.tree_map_with_path(_fix, intermediate_outputs)


def routing_tag_fn(config):
  """Returns the checkpoint_name tagger for the routing arrays, or None under moe_routing_maps=remat.

  With moe_routing_maps=device (or offload) and remat_policy=custom, the tagged top-k expert ids and the ragged-sort
  permutations (and, on the TC path with moe_tc_window_routing, the group sizes) are saved across the remat boundary,
  so the backward re-runs neither top-k nor the sorts. Saving them instead of recomputing them does not change any value.
  """
  if getattr(config, "moe_routing_maps", "remat") == "remat":
    return None
  return lambda t: adc.checkpoint_name(t, "moe_routing_maps")


def uses_megatron_seq_aux_loss(config) -> bool:
  """Whether the MoE aux loss is Megatron-LM's sequence-wise seq_aux_loss (DeepSeek-V3 Eqs 17-20).

  When moe_use_megatron_seq_aux_loss=True, sigmoid routers (DeepSeek-V3 family) and Sqrt(Softplus)
  routers (DeepSeek-V4) use it: fp32 per-token normalized affinity scores, token fractions from an
  unbiased, ungrouped top-k, one loss per full sequence, summed over MoE layers. By default
  (moe_use_megatron_seq_aux_loss=False), and for other routers or te_moe_block (whose aux loss
  TransformerEngine computes), MaxText uses the per-layer Switch-style loss averaged over MoE layers.
  """
  return (
      getattr(config, "moe_use_megatron_seq_aux_loss", False)
      and getattr(config, "routed_score_func", "") in ("sigmoid", "sqrtsoftplus")
      and not getattr(config, "te_moe_block", False)
  )


def routing_token_mask(config: Any, decoder_segment_ids: jax.Array | None, model_mode: str) -> jax.Array | None:
  """The `token_mask` a decoder layer hands its MoE block to keep padding tokens out of routing, or None.

  `moe_exclude_padding_from_routing` turns the mask on for every training batch, for packed batches whose padding
  would otherwise be routed (such as Tunix RL micro-batches).

  Constant-global-batch-size elastic modes (`elastic_global_batch_size_mode` `constant_padded`,
  `constant_grad_accum`) set `logical_global_batch_size_to_train_on`, the same signal `synthetic_data_processing.py`
  and `gradient_accumulation.py` key on, so any future mode that pads the same way enables the mask automatically. The
  rows such a mode pads have `decoder_segment_ids == 0` everywhere (the CE loss masks them the same way), so the
  mask is `decoder_segment_ids != 0`.

  The mask is token-level, not row-level: whenever it is on (`moe_exclude_padding_from_routing`, or a logical batch
  size, including at 100% live slices before any resize) it drops every `segment_id == 0` token of a real row as
  well, e.g. the trailing pad tokens of unpacked (`packing=False`) or partially filled packed sequences. Those tokens
  then take no part in routing, expert capacity, the aux loss or the routed-bias update. With neither set, as in
  `proportional` and non-elastic runs by default, this returns None and such pad tokens keep being routed as before.

  Edge case of the sequence-chunked Switch loss: with `num_moe_token_chunks > 1` (the ring-of-experts chunk loop
  averages the per-chunk losses as `sum(lb_losses) / n_chunks`) or `moe_dropless_fallback='layer'` (the dropless
  branch takes `jnp.mean` over its chunks), a chunk in which no local sequence has a real token (e.g. all local
  sequences end within the first chunks) has an all-False `token_mask[:, chunk]`, so its loss is 0 and still counts
  as one of the chunks in the average. The Megatron seq aux loss is computed on whole sequences and is unaffected.

  Args:
    config: The model config; `moe_exclude_padding_from_routing` and `logical_global_batch_size_to_train_on` (missing
      counts as None) are read.
    decoder_segment_ids: (batch, sequence) segment ids of the decoder inputs, 0 for padding tokens, or None.
    model_mode: One of the `common_types.MODEL_MODE_*` values.

  Returns:
    A (batch, sequence) bool array, True for real tokens. None (routing unchanged) when any of these holds:
    `decoder_segment_ids` is None; `model_mode` is not `MODEL_MODE_TRAIN` (prefill/decode keep their numerics, and
    the fused inference MoE kernel takes no mask); or both `moe_exclude_padding_from_routing` is off and
    `logical_global_batch_size_to_train_on` is unset (sequence padding tokens of ordinary batches keep taking part in
    routing, capacity and the aux loss as before).
  """
  if model_mode != ctypes.MODEL_MODE_TRAIN:
    return None
  if decoder_segment_ids is None:
    if config.moe_exclude_padding_from_routing:
      # Not raised: model initialization runs in train mode without segment ids.
      max_logging.warning(
          "moe_exclude_padding_from_routing=True, but the MoE layer got no decoder_segment_ids, so its padding tokens"
          " are routed."
      )
    return None
  if config.moe_exclude_padding_from_routing:
    return decoder_segment_ids != 0
  if getattr(config, "logical_global_batch_size_to_train_on", None) is None:
    return None
  return decoder_segment_ids != 0


def _top_k_ids(scores: jax.Array, k: int) -> jax.Array:
  """Returns `jax.lax.top_k(scores, k)[1]` for `fallback_topk_indices_compacted`."""
  return jax.lax.top_k(scores, k)[1]


def fallback_topk_indices_compacted(scores: jax.Array, uses: jax.Array, k: int, capacity: int, topk_fn) -> jax.Array:
  """Computes the router's own top-k expert ids only on compacted fallback rows (`moe_fallback_topk_capacity > 0`).

  Under router replay (`forced_routed_experts`), only tokens without valid distinct forced ids (and not masked out
  as padding) read the router's own top-k selection. When at most `capacity` tokens have `uses=True`, those rows
  are gathered in token order via TensorCore compare-select-sum, top-k'd, and mapped back to token order; when
  more than `capacity` tokens have `uses=True`, `jax.lax.cond` evaluates `topk_fn` on every row instead.

  Args:
    scores: `[..., num_experts]` router scores.
    uses: `[...]` bool mask, True where the token's router ids are consumed by `get_topk`.
    k: Number of experts per token.
    capacity: Maximum rows evaluated on the compacted branch (`> 0`).
    topk_fn: Callable mapping `[rows, num_experts]` scores to `[rows, k]` integer expert ids.

  Returns:
    `[..., k]` int32 expert ids matching `topk_fn(scores)` wherever `uses` is True (0 elsewhere on the compacted
    branch, and `topk_fn(scores)` everywhere on the overflow branch).
  """
  lead = scores.shape[:-1]
  num_tokens = math.prod(lead)
  if num_tokens == 0:
    return jnp.zeros(lead + (k,), dtype=jnp.int32)
  cap = min(int(capacity), num_tokens)
  flat_scores = scores.reshape(num_tokens, scores.shape[-1])
  if cap >= num_tokens:
    return topk_fn(flat_scores).astype(jnp.int32).reshape(lead + (k,))
  flat_uses = uses.reshape(num_tokens).astype(jnp.bool_)
  rank = jnp.cumsum(flat_uses.astype(jnp.int32)) - 1
  slot = jnp.where(flat_uses, rank, -1)
  num_using = jnp.sum(flat_uses, dtype=jnp.int32)

  def compacted(operands):
    flat_scores, flat_uses, slot = operands
    row_iota = jax.lax.broadcasted_iota(jnp.int32, (cap, num_tokens), 0)
    token_iota = jax.lax.broadcasted_iota(jnp.int32, (cap, num_tokens), 1)
    token_of_row = jnp.sum(jnp.where(slot[None, :] == row_iota, token_iota, 0), axis=1)
    row_ids = topk_fn(jnp.take(flat_scores, token_of_row, axis=0)).astype(jnp.int32)
    return jnp.where(flat_uses[:, None], jnp.take(row_ids, jnp.maximum(slot, 0), axis=0), jnp.zeros((), jnp.int32))

  def every_row(operands):
    flat_scores, _, _ = operands
    return topk_fn(flat_scores).astype(jnp.int32)

  ids = jax.lax.cond(num_using <= cap, compacted, every_row, (flat_scores, flat_uses, slot))
  return ids.reshape(lead + (k,))


def pack_routing_for_all_gather(weights: jax.Array, ids: jax.Array) -> jax.Array:
  """Packs `[..., k]` routing weights and expert ids into one `float32 [..., 2 * k]` array.

  Exact for all expert ids in `[-1, num_experts)` (float32 represents integers up to `2**24` exactly) and for
  both `float32` and `bfloat16` routing weights. Inverted by `unpack_routing`.
  """
  return jnp.concatenate([weights.astype(jnp.float32), ids.astype(jnp.float32)], axis=-1)


def unpack_routing(packed: jax.Array, weights_dtype, ids_dtype) -> tuple[jax.Array, jax.Array]:
  """Unpacks routing weights and expert ids produced by `pack_routing_for_all_gather` into their original dtypes."""
  k = packed.shape[-1] // 2
  return packed[..., :k].astype(weights_dtype), packed[..., k:].astype(ids_dtype)


def masked_sequence_mean(
    values: jax.Array,
    token_mask: jax.Array | None = None,
    seq_axis_names: str | Sequence[str] | None = None,
) -> jax.Array:
  """Mean of `values` (batch, sequence, ...) over the sequence axis, restricted to the tokens `token_mask` keeps.

  With `token_mask=None` and `seq_axis_names=None` this is `jnp.mean(values, axis=1)`. Otherwise `token_mask` is
  (batch, sequence) bool and the mean of each sequence is taken over its True tokens only; a sequence with no True
  token yields 0 (not NaN). When `seq_axis_names` is given (inside a `shard_map` whose sequence dim is sharded over
  context or tensor_sequence axes), the per-sequence sums and token counts are reduced across `seq_axis_names`
  before dividing so every sequence shard holds the whole-sequence mean.
  """
  if token_mask is None:
    if not seq_axis_names:
      return jnp.mean(values, axis=1)
    out_dtype = values.dtype if jnp.issubdtype(values.dtype, jnp.floating) else jnp.float32
    local_mean = jnp.mean(values, axis=1, dtype=jnp.float32)
    return jax.lax.pmean(local_mean, seq_axis_names).astype(out_dtype)
  # Same numerics as jnp.mean: accumulate and divide in float32, then return jnp.mean's dtype (float32 for integer
  # inputs, else the input dtype), so an all-True mask reproduces jnp.mean bit for bit.
  out_dtype = values.dtype if jnp.issubdtype(values.dtype, jnp.floating) else jnp.float32
  trailing_axes = (1,) * (values.ndim - 2)
  keep = token_mask.reshape(token_mask.shape + trailing_axes)
  valid_tokens = jnp.sum(token_mask, axis=1, dtype=jnp.float32)
  total = jnp.sum(jnp.where(keep, values, 0).astype(jnp.float32), axis=1)
  if seq_axis_names:
    total, valid_tokens = jax.lax.psum((total, valid_tokens), seq_axis_names)
  denominator = jnp.maximum(valid_tokens, 1.0).reshape(valid_tokens.shape + trailing_axes)
  return (total / denominator).astype(out_dtype)


def megatron_aux_loss_inputs(scores, num_experts_per_tok):
  """Aux-loss probabilities and token assignments of the Megatron-LM sigmoid router.

  Mirrors Megatron-LM `compute_routing_scores_for_aux_loss(score_function="sigmoid")`: the
  probabilities are the fp32 affinity scores (sigmoid, or Sqrt(Softplus) for DeepSeek-V4)
  normalized per token, and the token assignments
  come from a plain top-k over the scores, i.e. without the expert bias and without the
  group-limited mask used for dispatch.

  Args:
      scores: Router affinity scores before the expert bias, shape (batch, sequence, num_experts).
      num_experts_per_tok: Router top-k.

  Returns:
      (aux_probs, aux_top_k_indices) with shapes (batch, sequence, num_experts) and
      (batch, sequence, num_experts_per_tok).
  """
  scores_f32 = scores.astype(jnp.float32)
  aux_probs = scores_f32 / (jnp.sum(scores_f32, axis=-1, keepdims=True) + 1e-20)
  _, aux_top_k_indices = jax.lax.top_k(scores_f32, k=num_experts_per_tok)
  return aux_probs, aux_top_k_indices


def max_expert_shard_load_ratio(group_sizes, num_expert_shards, balanced_load):
  """Largest per-expert-shard load divided by the perfectly balanced load.

  Args:
      group_sizes: Token assignments per expert, shape (num_experts,), experts ordered by shard.
      num_expert_shards: Number of expert-parallel shards.
      balanced_load: Token assignments per shard under a perfectly balanced routing.

  Returns:
      float32 scalar. The ring-of-experts ragged buffer overflows iff this exceeds
      ragged_buffer_factor (up to the int() rounding of the buffer size).
  """
  shard_loads = jnp.sum(group_sizes.reshape(num_expert_shards, -1), axis=-1)
  return jnp.max(shard_loads).astype(jnp.float32) / balanced_load


_ALLOWED_BATCH_AXES = frozenset(
    {
        "data",
        "stage",
        "fsdp",
        "fsdp_transpose",
        "expert",
        "context",
        "context_usp_ulysses",
        "context_autoregressive",
        "tensor_sequence",
    }
)

# Under tp-as-ep, `activation_norm_length_routed` also shards the sequence dim over `tensor`.
_ALLOWED_SEQ_AXES = _ALLOWED_BATCH_AXES | {"tensor"}


def _pspec_axis_names(pspec, dims: tuple[int, ...], allowed_axes: frozenset[str]) -> tuple[str, ...] | None:
  """Returns the allowed mesh axes the requested dims of `pspec` are partitioned over."""
  if not pspec:
    return None
  # 'stage' shards the batch only where it acts as data parallelism (the layers outside the pipeline); inside
  # the pipeline it is the vmapped stage axis and never appears in these per-stage partition specs.
  axes = []
  for idx in dims:
    if idx >= len(pspec):
      continue
    dim = pspec[idx]
    items = (dim,) if isinstance(dim, str) else (dim or ())
    for ax in items:
      if ax in allowed_axes and ax not in axes:
        axes.append(ax)
  return tuple(axes) or None


def _batch_axis_names(pspec) -> tuple[str, ...] | None:
  """Returns the mesh axes the (batch, sequence) dims are partitioned over."""
  return _pspec_axis_names(pspec, dims=(0, 1), allowed_axes=_ALLOWED_BATCH_AXES)


def _seq_axis_names(pspec) -> tuple[str, ...] | None:
  """Returns the mesh axes the sequence dim (axis 1) is partitioned over."""
  return _pspec_axis_names(pspec, dims=(1,), allowed_axes=_ALLOWED_SEQ_AXES)


def _unflatten_ep_seq_axes(
    arr: jax.Array,
    ep_axis_layout: tuple[tuple[int, bool], ...],
) -> jax.Array:
  """Moves sequence axes gathered onto axis 0 by `_ep_all_gather(..., tiled=True)` back onto axis 1.

  Under rules where an EP axis also shards the sequence dim (e.g. `cp-as-ep` with `context`, or
  `tp-as-ep` with `tensor`), `_ep_all_gather` tiles `ep_axes` major-to-minor onto axis 0 as
  `(d_0 * d_1 * ... * B_local, S_local, ...)`. Unflattening axis 0 and moving the sequence EP axes
  before `S_local` reconstructs `(ep_batch * B_local, ep_seq * S_local, ...)` with zero communication.
  """
  ep_sizes = tuple(size for size, _ in ep_axis_layout)
  num_ep = math.prod(ep_sizes)
  b_local = arr.shape[0] // num_ep
  s_local = arr.shape[1]
  trailing = arr.shape[2:]
  n_ep_dims = len(ep_sizes)
  reshaped = arr.reshape(*ep_sizes, b_local, s_local, *trailing)
  batch_dims = [i for i, (_, is_seq) in enumerate(ep_axis_layout) if not is_seq] + [n_ep_dims]
  seq_dims = [i for i, (_, is_seq) in enumerate(ep_axis_layout) if is_seq] + [n_ep_dims + 1]
  trailing_dims = list(range(n_ep_dims + 2, reshaped.ndim))
  transposed = jnp.transpose(reshaped, tuple(batch_dims + seq_dims + trailing_dims))
  new_batch = math.prod(ep_sizes[i] for i, (_, is_seq) in enumerate(ep_axis_layout) if not is_seq) * b_local
  new_seq = math.prod(ep_sizes[i] for i, (_, is_seq) in enumerate(ep_axis_layout) if is_seq) * s_local
  return transposed.reshape(new_batch, new_seq, *trailing)


def _combine_ep_seq_density_prob(
    density_prob: jax.Array,
    ep_axis_layout: tuple[tuple[int, bool], ...],
    token_mask: jax.Array | None = None,
    seq_axis_names: str | Sequence[str] | None = None,
) -> jax.Array:
  """Combines per-EP-sequence-chunk `density_prob` into whole-sequence means.

  `density_prob` arrives with shape `(num_ep * B_local, E)` after `_ep_all_gather`, where each
  `ep_seq` slice holds that chunk's mean router probabilities (masked by `token_mask` if present).
  Combines the `ep_seq` slices locally (weighted by each chunk's valid token count when masked)
  and reduces over any remaining non-EP `seq_axis_names`.
  """
  ep_sizes = tuple(size for size, _ in ep_axis_layout)
  num_ep = math.prod(ep_sizes)
  b_local = density_prob.shape[0] // num_ep
  num_experts = density_prob.shape[1]
  n_ep_dims = len(ep_sizes)
  batch_dims = [i for i, (_, is_seq) in enumerate(ep_axis_layout) if not is_seq] + [n_ep_dims]
  seq_dims = [i for i, (_, is_seq) in enumerate(ep_axis_layout) if is_seq]
  new_batch = math.prod(ep_sizes[i] for i, (_, is_seq) in enumerate(ep_axis_layout) if not is_seq) * b_local
  ep_seq_size = math.prod(ep_sizes[i] for i in seq_dims)

  out_dtype = density_prob.dtype
  dp = density_prob.reshape(*ep_sizes, b_local, num_experts)
  dp = jnp.transpose(dp, tuple(batch_dims + seq_dims + [n_ep_dims + 1]))
  dp = dp.reshape(new_batch, ep_seq_size, num_experts).astype(jnp.float32)

  if token_mask is None:
    combined = jnp.mean(dp, axis=1)
    if seq_axis_names:
      combined = jax.lax.pmean(combined, seq_axis_names)
    return combined.astype(out_dtype)

  tm = token_mask.reshape(*ep_sizes, b_local, token_mask.shape[1])
  tm = jnp.transpose(tm, tuple(batch_dims + seq_dims + [n_ep_dims + 1]))
  tm = tm.reshape(new_batch, ep_seq_size, token_mask.shape[1])
  chunk_valid = jnp.sum(tm, axis=2, dtype=jnp.float32)  # (new_batch, ep_seq_size)
  total = jnp.sum(dp * chunk_valid[..., None], axis=1)  # (new_batch, num_experts)
  valid_tokens = jnp.sum(chunk_valid, axis=1)  # (new_batch,)
  if seq_axis_names:
    total, valid_tokens = jax.lax.psum((total, valid_tokens), seq_axis_names)
  return (total / jnp.maximum(valid_tokens, 1.0)[..., None]).astype(out_dtype)


def _filter_axis_names(
    axis_names: tuple[str, ...] | None,
    exclude_axes: str | tuple[str, ...] | list[str] | None,
) -> tuple[str, ...] | None:
  """Filters out specified axes from a tuple of axis names.

  Args:
    axis_names: Mesh axis names to filter, or None.
    exclude_axes: An axis name or collection of axis names to exclude.

  Returns:
    Filtered axis names tuple, or None if no axes remain.
  """
  if not axis_names or not exclude_axes:
    return axis_names
  exclude = (exclude_axes,) if isinstance(exclude_axes, str) else tuple(exclude_axes)
  filtered = tuple(ax for ax in axis_names if ax not in exclude)
  return filtered or None


def fused_moe_lhs_scale_kwargs(quant, fused_moe_fn, config=None) -> dict[str, Any]:
  """Activation-quantization kwargs for tpu-inference's `fused_moe_func`.

  With `fused_moe_quantize_lhs=False`, both expert grouped matmuls keep their unquantized
  input (`quantize_lhs=False`: W8A16 / W4A16 with float32 accumulation), for any quantized
  expert weights (`moe_quant_dtype` 'fp8' / 'fp4', `serve_fp8_weight`). Otherwise, with `serve_fp8_weight`
  and a fixed `act_quantization_calibration_method`, they quantize their input with the same
  static per-tensor scale as the dense layers, instead of the kernel's dynamic per-row,
  per-K-block scale. Returns {} (dynamic scaling, the kernel default) otherwise.
  """
  if config is not None and not getattr(config, "fused_moe_quantize_lhs", True):
    if "quantize_lhs" not in inspect.signature(fused_moe_fn).parameters:
      raise ValueError("fused_moe_quantize_lhs=False requires a tpu-inference whose fused_moe_func accepts quantize_lhs.")
    return {"quantize_lhs": False}
  if not isinstance(quant, quantizations.ServeFp8WeightQuantization):
    return {}
  scale = quant.static_act_scale()
  if scale is None:
    return {}
  if "w1_lhs_scale" not in inspect.signature(fused_moe_fn).parameters:
    raise ValueError(
        f"act_quantization_calibration_method={quant.act_calibration_method!r} requires a tpu-inference whose"
        " fused_moe_func accepts w1_lhs_scale / w2_lhs_scale; upgrade tpu-inference or use 'absmax'."
    )
  return {"w1_lhs_scale": scale, "w2_lhs_scale": scale}


# GPT-OSS's SwiGLU clamp limit. tpu-inference's fused "swigluoai" activation hardcodes it, along with
# alpha=1.702 (see swigluoai in tpu_inference/kernels/megablox/gmm_v2.py).
_FUSED_SWIGLUOAI_LIMIT = 7.0


def fused_moe_activation(config) -> str:
  """Name of the tpu-inference fused MoE activation that matches `RoutedMoE.apply_ffn_activation`."""
  if config.decoder_block == ctypes.DecoderBlockType.GPT_OSS:
    # GPT-OSS's clamped SwiGLU is the kernel's "swigluoai". Its mlp_activations[0] ("sigmoid") is not a
    # kernel activation at all.
    if config.mlp_activations[0] != "sigmoid" or config.mlp_activations_limit != _FUSED_SWIGLUOAI_LIMIT:
      raise NotImplementedError(
          "The fused MoE kernel only implements GPT-OSS's SwiGLU with mlp_activations[0]='sigmoid' and "
          f"mlp_activations_limit={_FUSED_SWIGLUOAI_LIMIT}, got {config.mlp_activations[0]!r} and "
          f"{config.mlp_activations_limit}."
      )
    return "swigluoai"
  return config.mlp_activations[0]


def fuse_moe_biases_for_kernel(w0_bias, w1_bias, fused_size, num_shards, per_shard_layout) -> jax.Array:
  """Lays out the gate/up expert biases as the `w1_bias` of tpu-inference's `fused_moe_func`.

  The kernel adds `w1_bias` to `x @ w1` before the activation, so the bias has to follow the layout
  the kernel reads `w1` in. The vLLM weight loader zero-pads the tail of every MLP-dim shard of the
  expert kernels (GMM_v2 alignment), so the bias is padded the same way. Then gate and up are either
  interleaved per shard, for the tensor-parallel kernel, which splits each shard of the fused axis
  into gate and up (the layout of a prefused `wi`, see `model_creation_utils._fuse_moe_weights`), or
  concatenated whole, for the expert-parallel kernel, which splits the whole fused axis.

  Args:
    w0_bias: Gate bias, [num_experts, mlp_dim].
    w1_bias: Up bias, [num_experts, mlp_dim].
    fused_size: Last dim of the fused kernel, i.e. twice the (padded) MoE MLP dim.
    num_shards: Number of shards along the expert kernels' MLP dim.
    per_shard_layout: Whether each shard holds its own [gate | up] chunk (tensor-parallel kernel)
      instead of the kernel holding [all of gate | all of up] (expert-parallel kernel).

  Returns:
    The float32 bias, [num_experts, 1, fused_size].
  """
  num_experts, mlp_dim = w0_bias.shape
  padded_mlp_dim = fused_size // 2
  if mlp_dim % num_shards or padded_mlp_dim % num_shards or padded_mlp_dim < mlp_dim:
    raise ValueError(
        f"Cannot lay out MoE biases of MLP dim {mlp_dim} for a fused kernel of MLP dim {padded_mlp_dim} "
        f"over {num_shards} shards."
    )

  def pad_shards(bias):
    """[E, mlp_dim] -> [E, num_shards, padded_mlp_dim // num_shards], zero-padding each shard's tail."""
    bias = bias.astype(jnp.float32).reshape(num_experts, num_shards, mlp_dim // num_shards)
    return jnp.pad(bias, ((0, 0), (0, 0), (0, (padded_mlp_dim - mlp_dim) // num_shards)))

  gate, up = pad_shards(w0_bias), pad_shards(w1_bias)
  if per_shard_layout:
    fused = jnp.concatenate([gate, up], axis=-1)
  else:
    fused = jnp.concatenate([gate.reshape(num_experts, -1), up.reshape(num_experts, -1)], axis=-1)
  return fused.reshape(num_experts, 1, fused_size)


class Tid2EidVar(nnx.Variable):
  """Custom variable to hold tid2eid without trainable param overhead."""


def init_tid2eid(key, vocab_size, num_experts, num_experts_per_tok):
  """Random hash-routing table: each token ID maps to num_experts_per_tok distinct experts.

  The top-k of i.i.d. uniform scores is a uniformly random k-subset of the experts per row. Stored as float32 to
  match Tid2EidVar.
  """
  if num_experts_per_tok > num_experts:
    raise ValueError(f"num_experts_per_tok ({num_experts_per_tok}) must be <= num_experts ({num_experts}).")
  scores = jax.random.uniform(key, (vocab_size, num_experts))
  _, expert_ids = jax.lax.top_k(scores, num_experts_per_tok)
  return expert_ids.astype(jnp.float32)


# Models that use DeepSeek-V3-style routing (`GateLogit` returns both the biased and the pre-bias scores).
DEEPSEEK_V3_ROUTING_MODEL_PREFIXES = ctypes.DEEPSEEK_V3_ROUTING_MODEL_PREFIXES
# Models whose router bias is stored as a `MoEBiasVar` (outside `nnx.Param`). The bias only steers top-k
# selection, so it has no gradient; keeping it out of `nnx.Param` also keeps it out of the optimizer, so AdamW
# weight decay cannot pull it toward zero and no Adam moments are allocated for it. The variable path
# (`.../gate/bias`) is unchanged, and checkpoints that store it under `params` are aliased on restore.
MOE_BIAS_VAR_MODEL_PREFIXES = ("deepseek3", "deepseek4", "kimi-k2", "ming", "hy4", "kimi-k3")


class MoEBiasVar(nnx.Variable):
  """Custom NNX Variable for Auxiliary-Loss-Free MoE Routing Bias (DSV4)."""


def fp8_fake_quant_hoist_mode(config) -> str:
  """Returns `moe_fp8_fake_quant_hoist` ('' when off); the config validator checks its prerequisites."""
  mode = getattr(config, "moe_fp8_fake_quant_hoist", "off")
  return "" if mode == "off" else mode


# Hoist modes that all-gather float8_e4m3fn weight codes instead of the bf16 fake-quantized weights.
FP8_GATHER_MODES = ("gather8", "gather8_vmem")


def fp8_native_fwd_k_splits(mesh_shape, wi_pspec, wo_pspec, num_moe_emb_chunks: int) -> list[str]:
  """Returns descriptions of any K-dim splits seen by the expert `shard_map` (empty means unsplit K)."""
  splits = []
  for name, dim, pspec in (("wi", "embed", wi_pspec), ("wo", "MoE MLP", wo_pspec)):
    k_axis = quantizations.pspec3(pspec)[1] if pspec is not None else None
    axes = [axis for axis in mesh_axes_for_dim(k_axis) if mesh_shape.get(axis, 1) > 1] if k_axis is not None else []
    if axes:
      degree = math.prod(mesh_shape[axis] for axis in axes)
      splits.append(f"{name}'s K ({dim} dim) sharded {degree}-way over {tuple(axes)}")
  if num_moe_emb_chunks > 0:
    splits.append(f"wi's K in num_moe_emb_chunks={num_moe_emb_chunks} chunks")
  return splits


# Attached by the decoder's layer scan for the duration of one layer call to every eligible RoutedMoE in the layer:
# {weight name: that layer's per-channel absmax}, sliced by jax.lax.scan from `stacked_fp8_fake_quant_absmax`.
# Removed before the scan splits the layer's state so graphdef and scanned state stay unchanged.
FP8_HOISTED_ABSMAX_ATTR = "fp8_fake_quant_hoisted_absmax"


class Fp8HoistedAbsmax(nnx.Variable):
  """One layer's per-channel absmax of its routed-expert weights, computed for the whole scanned stack at once."""


# Separate routing randomness from weight initialization without advancing its RNG.
ROUTING_RNG_TAG = 0x524F5554  # ASCII "ROUT"


@jax.custom_vjp
def _replace_router_logits(logits, noise):
  """Use benchmark logits in forward, with a straight-through router gradient."""
  return noise


def _replace_router_logits_fwd(logits, noise):
  return noise, None


def _replace_router_logits_bwd(_, cotangent):
  return cotangent, None


_replace_router_logits.defvjp(_replace_router_logits_fwd, _replace_router_logits_bwd)


# Decoder blocks that always use DeepSeek-V3 routing and MoEBiasVar regardless of model_name.
# DecoderBlockType.DEEPSEEK is excluded because DeepSeek-V2 shares it with different routing semantics.
_DEEPSEEK_ROUTING_DECODER_BLOCKS = (
    ctypes.DecoderBlockType.DEEPSEEK41,
    ctypes.DecoderBlockType.DEEPSEEK41.value,
    ctypes.DecoderBlockType.GLM5,
    ctypes.DecoderBlockType.GLM5.value,
)


def _uses_moe_bias_var(model_name: str, decoder_block: Optional[ctypes.DecoderBlockType | str] = None) -> bool:
  """Returns whether router gate bias is stored as `MoEBiasVar` (outside `nnx.Param`)."""
  return model_name.startswith(MOE_BIAS_VAR_MODEL_PREFIXES) or decoder_block in _DEEPSEEK_ROUTING_DECODER_BLOCKS


def _uses_deepseek_routing(model_name: str, decoder_block: Optional[ctypes.DecoderBlockType | str] = None) -> bool:
  """Returns whether MoE routing uses DeepSeek/GLM5 top-k group routing and bias semantics."""
  return model_name.startswith(DEEPSEEK_V3_ROUTING_MODEL_PREFIXES) or decoder_block in _DEEPSEEK_ROUTING_DECODER_BLOCKS


def _resolve_gate_logit_dtype(dtype: ctypes.DType, float32_gate_logits: bool) -> ctypes.DType:
  """Preserves float64 gate logits for float64 layers; otherwise promotes to float32 when enabled."""
  return dtype if not float32_gate_logits or jnp.dtype(dtype) == jnp.float64 else jnp.float32


def _cast_reduced_kernel(kernel: jax.Array, target_dtype) -> jax.Array:
  """Casts a `reduced`-sharded kernel to `target_dtype` while preserving `unreduced` in backward."""
  orig_dtype = kernel.dtype
  k_sharding = getattr(jax.typeof(kernel), "sharding", None)
  if (
      orig_dtype == jnp.dtype(target_dtype)
      or not isinstance(k_sharding, jax.sharding.NamedSharding)
      or not k_sharding.spec.reduced
  ):
    return jnp.asarray(kernel, target_dtype)
  mesh = k_sharding.mesh
  fwd_spec = k_sharding.spec

  @jax.custom_vjp
  def _cast(x):
    return jax.shard_map(lambda z: z.astype(target_dtype), mesh=mesh, in_specs=fwd_spec, out_specs=fwd_spec)(x)

  def _cast_fwd(x):
    return _cast(x), ()

  def _cast_bwd(_, g):
    g_sharding = getattr(jax.typeof(g), "sharding", None)
    g_spec = g_sharding.spec if isinstance(g_sharding, jax.sharding.NamedSharding) else fwd_spec
    out = jax.shard_map(lambda z: z.astype(orig_dtype), mesh=mesh, in_specs=g_spec, out_specs=g_spec)(g)
    return (out,)

  _cast.defvjp(_cast_fwd, _cast_bwd)
  return _cast(kernel)


class GateLogit(nnx.Module):
  """A layer used to compute gate logits, allowing to return the pre bias values for DeepSeek routing."""

  def __init__(
      self,
      in_features_shape: Union[Iterable[int], int],
      out_features_shape: Union[Iterable[int], int],
      model_name: str,
      mesh: Mesh,
      rngs: nnx.Rngs,
      axis: Union[Iterable[int], int] = -1,
      weight_dtype: ctypes.DType = jnp.float32,
      dtype: ctypes.DType = jnp.float32,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes: Tuple[Optional[str], ...] = (),
      use_bias: bool = False,
      bias_dtype: Optional[ctypes.DType] = None,
      use_bias_vl: bool = False,
      score_func: str = "",
      quant: Optional[quantizations.AqtQuantization] = None,
      shard_mode: ShardMode = ShardMode.AUTO,
      matmul_precision: str = "default",
      decoder_block: Optional[ctypes.DecoderBlockType] = None,
      enable_batch_split: bool = False,
  ):
    """Initializes the GateLogit module.

    Attributes:
      in_features_shape: The shape of the input features.
      out_features_shape: The shape of the output features, typically the number of experts.
      model_name: The name of the model.
      rngs: An `nnx.Rngs` object used for initializing parameters.
      axis: The axis or axes over transformation is applied.
      weight_dtype: The data type of the kernel weights.
      dtype: The data type for the computation.
      kernel_init: The initializer function for the kernel weight matrix.
      kernel_axes: A tuple of logical axis names for partitioning the kernel.
      use_bias: Whether to add learnable bias in gate logit scores. When enabled,
        this bias aids expert load balancing (like in DeepSeek V3), and is not
        part of the loss calculation.
      bias_dtype: Data type of the learnable routing bias; defaults to weight_dtype.
      use_bias_vl: Whether to allocate a separate `bias_vl` buffer for image tokens. By default
        (`ds41_routed_bias_vl_update_rate=0.0`), `train.py` updates only text `self.bias` (excluding
        `image_mask` tokens) and keeps `self.bias_vl` frozen unless `ds41_routed_bias_vl_update_rate > 0`.
      score_func: Scoring function for output normalization before applying bias.
      quant: The quantization configuration. If None, no quantization is applied.
      matmul_precision: The precision level for the matrix multiplication.
      decoder_block: Optional decoder block type for routing/bias conventions.
      enable_batch_split: Whether the batch-split schedule is enabled; it selects the batch-split
        kernel cast and output sharding.
    """
    if isinstance(quant, quantizations.ServeFp8WeightQuantization) and not ctypes.is_fp8_dtype(weight_dtype):
      quant = None
    self.in_features_shape = linears.canonicalize_tuple(in_features_shape)
    self.out_features_shape = linears.canonicalize_tuple(out_features_shape)
    self.model_name = model_name
    self.decoder_block = decoder_block
    self.mesh = mesh
    self.axis = linears.canonicalize_tuple(axis)
    self.weight_dtype = weight_dtype
    self.dtype = dtype
    self.kernel_init = kernel_init
    self.kernel_axes = kernel_axes
    self.use_bias = use_bias
    self.bias_dtype = bias_dtype or self.weight_dtype
    self.use_bias_vl = use_bias_vl
    self.score_func = score_func
    self.quant = quant
    self.shard_mode = shard_mode
    self.matmul_precision = matmul_precision
    self.enable_batch_split = enable_batch_split

    # Parameter initialization
    kernel_shape = self.in_features_shape + self.out_features_shape
    kernel_in_axis = np.arange(len(self.axis))
    kernel_out_axis = np.arange(len(self.axis), len(self.axis) + len(self.out_features_shape))

    if not quantizations.in_serve_mode(self.quant):
      self.kernel = nnx.Param(
          self.kernel_init(
              rngs.params(),
              kernel_shape,
              self.weight_dtype,
              kernel_in_axis,
              kernel_out_axis,
          ),
          out_sharding=self.kernel_axes,
      )

    if self.use_bias:
      bias_axes = self.kernel_axes[-len(self.out_features_shape) :]
      bias_shape = kernel_shape[-len(self.out_features_shape) :]
      if self.use_bias_vl or _uses_moe_bias_var(self.model_name, self.decoder_block):
        # DeepSeek / GLM5 / Kimi-K3 use MoEBiasVar to naturally isolate from sequence-wise updates.
        self.bias = MoEBiasVar(
            default_bias_init(rngs.params(), bias_shape, self.bias_dtype),
            out_sharding=bias_axes,
        )
      else:
        self.bias = nnx.Param(
            default_bias_init(rngs.params(), bias_shape, self.weight_dtype),
            out_sharding=bias_axes,
        )
    else:
      self.bias = None

    if self.use_bias_vl:
      if not (self.use_bias and isinstance(self.bias, MoEBiasVar)):
        raise ValueError(
            f"GateLogit use_bias_vl=True requires use_bias=True with MoEBiasVar "
            f"(model_name={self.model_name!r}, use_bias={self.use_bias})."
        )
      self.bias_vl = MoEBiasVar(
          default_bias_init(rngs.params(), bias_shape, jnp.float32),
          out_sharding=bias_axes,
      )
    else:
      self.bias_vl = None

    if quant and not isinstance(quant, quantizations.ServeFp8WeightQuantization):
      self._quant_dot_general_name, quant_dot_general = quantizations.make_dot_general(quant, kernel_axes, rngs)
      setattr(self, self._quant_dot_general_name, quant_dot_general)
      # See the matching comments in linears.py.
      if isinstance(quant_dot_general, nnx_wrappers.ToNNX):
        block_size = getattr(quant, "get_block_size", lambda: 1)()  # needed for TE block scaling
        dummy_inputs = jnp.zeros((block_size, *self.in_features_shape), dtype=self.dtype)
        self(dummy_inputs, _initializing=True)
        if not quant.needs_apply_rngs:
          quant_dot_general.release_rngs()
    else:
      self._quant_dot_general_name = None

  @property
  def quant_dot_general(self) -> nnx.Module | None:
    if self._quant_dot_general_name is None:
      return None
    return getattr(self, self._quant_dot_general_name)

  def __call__(
      self,
      inputs: jax.Array,
      _initializing: bool = False,
      image_mask: jax.Array | None = None,
      *,
      routing_key: jax.Array | None = None,
  ) -> Tuple[jax.Array, Optional[jax.Array]]:
    inputs = jnp.asarray(inputs, self.dtype)
    norm_axis = linears.normalize_axes(self.axis, inputs.ndim)

    if quantizations.in_serve_mode(self.quant):
      kernel_shape = self.in_features_shape + self.out_features_shape
      kernel = jnp.zeros(kernel_shape, dtype=self.dtype)
    else:
      kernel = self.kernel[...]
    if self.enable_batch_split:
      kernel = _cast_reduced_kernel(kernel, self.dtype)
    else:
      kernel = jnp.asarray(kernel, self.dtype)
    if not _initializing and self.shard_mode != ShardMode.EXPLICIT:
      kernel = linears.route_dense_weight_grad(kernel, self.kernel_axes)

    contract_ind = tuple(range(0, len(norm_axis)))
    if self.shard_mode == ShardMode.EXPLICIT:
      in_sharding = getattr(jax.typeof(inputs), "sharding", None)
      if self.enable_batch_split and isinstance(in_sharding, jax.sharding.NamedSharding) and len(in_sharding.spec) >= 2:
        output_sharding = jax.sharding.NamedSharding(
            self.mesh, jax.sharding.PartitionSpec(in_sharding.spec[0], in_sharding.spec[1], None)
        )
      else:
        output_sharding = create_sharding(self.mesh, ("activation_batch", "activation_length", None))
    else:
      output_sharding = None
    output = linears._compute_dot_general_nnx(
        inputs,
        kernel,
        norm_axis,
        contract_ind,
        self.matmul_precision,
        self.quant_dot_general,
        _initializing,
        out_sharding=output_sharding,
    )
    pre_bias_logits = None

    if routing_key is not None:
      noise = jax.random.normal(routing_key, output.shape, output.dtype)
      output = _replace_router_logits(output, noise)

    if self.score_func:
      output = linears._convert_to_activation_function(self.score_func)(output)

    # NOTE: deepseek2 has a different pattern
    if self.use_bias_vl or _uses_deepseek_routing(self.model_name, self.decoder_block):
      pre_bias_logits = output

    if image_mask is not None:
      if not self.use_bias_vl or self.bias_vl is None or self.bias is None:
        raise ValueError(
            f"GateLogit received image_mask with use_bias_vl={self.use_bias_vl}, "
            f"bias_vl={self.bias_vl is not None}, bias={self.bias is not None}."
        )
      token_shape = output.shape[: -len(self.out_features_shape)]
      if image_mask.shape != token_shape:
        raise ValueError(
            f"GateLogit image_mask shape {image_mask.shape} must match token shape {token_shape} "
            f"for inputs shape {inputs.shape}."
        )

    is_ds41_gate = (
        self.use_bias_vl
        or self.decoder_block == ctypes.DecoderBlockType.DEEPSEEK41
        or self.model_name.startswith("deepseek4.1")
    )
    if self.use_bias:
      if isinstance(self.bias, MoEBiasVar) and is_ds41_gate:
        # Selection-only bias: add in at least float32 so bf16 compute does not round it away (see __init__).
        promote_dtype = jnp.promote_types(output.dtype, jnp.float32)
        text_bias = jnp.asarray(self.bias.get_value(), promote_dtype)
        if image_mask is not None:
          vl_bias = jnp.asarray(self.bias_vl.get_value(), promote_dtype)
          mask_expand = jnp.asarray(image_mask, dtype=jnp.bool_)
          for _ in range(len(self.out_features_shape)):
            mask_expand = mask_expand[..., None]
          routing_bias = jnp.where(mask_expand, vl_bias, text_bias)
        else:
          routing_bias = text_bias
        output = output.astype(promote_dtype) + routing_bias
      else:
        bias = jnp.asarray(self.bias[...], self.dtype)
        output += bias
    return output, pre_bias_logits


def _all_gather_quantized_payload(
    x: jax.Array,
    axis_name: str | tuple[str, ...],
    *,
    axis: int,
    tiled: bool,
    method: str,
    qtype: jnp.dtype = jnp.float8_e5m2,
    num_feature_axes: int = 1,
) -> jax.Array:
  """jax.lax.all_gather with a quantized wire payload; returns dequantized x.dtype.

  Args:
    x: Local shard to gather.
    axis_name: Mesh axis name(s) to gather over.
    axis: Axis of `x` to gather along.
    tiled: Same as `jax.lax.all_gather`.
    method: `<scaling>[@e4m3|@e5m2]`, parsed like the ragged all-to-all methods (`_parse_a2a_quant_method`);
      the optional suffix picks the FP8 wire format, else `qtype`. Scaling is one of
      'fixed,<b>': static per-tensor scale b/qmax. The scale is identical on all
        shards, so only qvalues are gathered. For E5M2, |x| > ~b saturates and
        |x| < ~1.3e-10*b flushes to zero.
      'rowwise': dynamic per-token absmax scale over the token axes (all but
        the trailing `num_feature_axes`, e.g. (batch, seq) for 3D, (tokens,)
        for 2D), matching the per-row gradient quantization in megablox
        `_bwd_quantize_gradient`. Scales differ per shard, so they are
        gathered alongside qvalues.
    qtype: Wire dtype of the quantized payload when `method` has no '@<format>' suffix (default E5M2).
    num_feature_axes: Number of trailing axes that form one token's features.
      'rowwise' computes one scale per token over these axes, e.g. 2 for the
      (batch, seq, emb // 128, 128) layout of moe_tc_ragged_3d_dispatch.

  Returns:
    The gathered, dequantized array in `x.dtype`.
  """
  spec = _parse_a2a_quant_method(method, qtype)
  if spec is None or spec.scaling not in ("rowwise", "fixed") or spec.stochastic_rounding:
    raise ValueError(
        f"Unsupported method: {method!r}. Supported: '', 'rowwise[@e4m3|@e5m2]', 'fixed,<bound>[@e4m3|@e5m2]'."
    )
  static = spec.scaling == "fixed"
  token_axes = tuple(range(x.ndim - num_feature_axes))
  axis_norm = axis % x.ndim
  if not static and axis_norm not in token_axes:
    raise ValueError(f"'rowwise' requires gathering along a token axis, got axis={axis}.")

  x_f32 = x.astype(jnp.float32)
  if static:
    x_q = qpl.quantize(
        x_f32,
        qtype=spec.qtype,
        channelwise_axes=(),
        calibration_method=f"fixed,{spec.bound}",
    )
    scale = x_q.scale
  else:  # dynamic rowwise with per-token scale
    x_q = qpl.quantize(
        x_f32,
        qtype=spec.qtype,
        channelwise_axes=token_axes,
        calibration_method="absmax",
    )
    # Squeeze trailing size-1 dims before all_gather so TPU does not pad a minor size-1 dim to 128 lanes.
    scale_squeezed = jnp.reshape(x_q.scale, x.shape[:-num_feature_axes])
    gathered_scale = jax.lax.all_gather(scale_squeezed, axis_name=axis_name, axis=axis_norm, tiled=tiled)
    gathered_qvals = jax.lax.all_gather(x_q.qvalue, axis_name=axis_name, axis=axis_norm, tiled=tiled)
    scale = jnp.reshape(gathered_scale, (*gathered_qvals.shape[:-num_feature_axes], *(1,) * num_feature_axes))
    return (gathered_qvals.astype(jnp.float32) * scale).astype(x.dtype)
  gathered_qvals = jax.lax.all_gather(x_q.qvalue, axis_name=axis_name, axis=axis, tiled=tiled)
  return (gathered_qvals.astype(jnp.float32) * scale).astype(x.dtype)


@jax.custom_vjp
def _forward_optimization_barrier(operands):
  """`jax.lax.optimization_barrier` on the forward values and the identity on their cotangents.

  `jax.lax.optimization_barrier` transposes to a barrier over the cotangents. This
  variant constrains only the forward schedule and leaves the backward program as it
  is without the barrier.
  """
  return jax.lax.optimization_barrier(operands)


def _forward_optimization_barrier_fwd(operands):
  return jax.lax.optimization_barrier(operands), None


def _forward_optimization_barrier_bwd(_, cotangents):
  return (cotangents,)


_forward_optimization_barrier.defvjp(_forward_optimization_barrier_fwd, _forward_optimization_barrier_bwd)


@jax.custom_vjp
def _forward_optimization_barrier_symbolic_zeros(operands):
  """`symbolic_zeros=True` variant of `_forward_optimization_barrier` for fused `moe_gmm_fusion_mode` paths."""
  return jax.lax.optimization_barrier(operands)


def _forward_optimization_barrier_symbolic_zeros_fwd(operands):
  vals = jax.tree.map(lambda p: p.value if isinstance(p, jax.custom_derivatives.CustomVJPPrimal) else p, operands)
  return jax.lax.optimization_barrier(vals), None


def _forward_optimization_barrier_symbolic_zeros_bwd(_, cotangents):
  return (jax.tree.map(lambda g: None if isinstance(g, jax.custom_derivatives.SymbolicZero) else g, cotangents),)


_forward_optimization_barrier_symbolic_zeros.defvjp(
    _forward_optimization_barrier_symbolic_zeros_fwd,
    _forward_optimization_barrier_symbolic_zeros_bwd,
    symbolic_zeros=True,
)


def barrier_tie(x, dep, backward: bool = False, symbolic_zeros: bool = False):
  """Returns `(x, dep)` unchanged, tied together by `jax.lax.optimization_barrier`.

  XLA orders instructions by data dependencies alone. Nothing computed from either
  output of the tie can start before both inputs exist, so everything that reads the
  returned `x` is ordered after `dep`, and everything that reads the returned `dep`
  after `x`.

  Both outputs must replace both inputs downstream. The ordering is carried only by
  outputs that something reads: where an output has no reader, XLA may drop that
  operand and the dependency with it.

  In the rematerialized forward inside the backward pass, JAX recomputes a tie with all
  of its operands as soon as the backward reads either output (JAX has no rule that
  drops unused barrier operands). If the backward reads only one output, the other
  operand feeds nothing, and XLA removes it along with any work done only to compute
  it, so the tie orders nothing there and costs nothing. A tie holds in the backward
  only if the backward reads both of its outputs.

  backward=False passes the cotangents through untouched, so only the forward schedule
  is constrained. backward=True is the plain barrier, whose transpose also ties the
  cotangents.

  Needs --xla_tpu_aggressive_opt_barrier_removal=false (the libtpu default): with the
  flag true or ENABLED, XLA removes barriers between collectives before scheduling.

  Args:
    x: First operand to tie.
    dep: Second operand to tie.
    backward: If True, use a plain `optimization_barrier` that also ties cotangents.
    symbolic_zeros: If True (with `backward=False`), use the `symbolic_zeros=True` forward barrier.

  Returns:
    Tuple `(x, dep)` unchanged, tied by the selected optimization barrier.
  """
  if backward:
    barrier = jax.lax.optimization_barrier
  elif symbolic_zeros:
    barrier = _forward_optimization_barrier_symbolic_zeros
  else:
    barrier = _forward_optimization_barrier
  return barrier((x, dep))


def _order_after(x, dep):
  """Returns `x` with a forward-only data dependency on `dep`.

  The forward pass adds `0 * dep[0]` to `x`, so every consumer of the result is scheduled after `dep`
  exists. Unlike `optimization_barrier`, XLA does not fold a floating-point multiply by zero even when
  `--xla_tpu_aggressive_opt_barrier_removal` strips barriers. Apply it to a small operand (`routing.weights`).
  The backward pass returns the cotangent of `x` unchanged and a zero cotangent for `dep`.
  """
  if not jnp.issubdtype(x.dtype, jnp.floating):
    raise ValueError(f"_order_after needs a floating-point x, got {x.dtype}")
  d_shape, d_dtype = dep.shape, dep.dtype

  @jax.custom_vjp
  def _tie(v, d):
    return v + (jnp.reshape(d, (-1,))[0] * 0).astype(v.dtype)

  def _fwd(v, d):
    return _tie(v, d), None

  def _bwd(_, g):
    return g, jnp.zeros(d_shape, d_dtype)

  _tie.defvjp(_fwd, _bwd)
  return _tie(x, dep)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4, 5))
def _moe_combine_psum_scatter(
    x: jax.Array,
    axis_name: str | tuple[str, ...],
    scatter_dimension: int = 0,
    tiled: bool = True,
    bwd_method: str = "",
    fwd_method: str = "",
) -> jax.Array:
  """Ring-of-experts combine: psum_scatter (or FP8 all-to-all + f32 sum) in fwd, plain/FP8 AG in bwd.

  Shapes:
    Forward:
      x: [global_batch, sequence_length, *features], where global_batch is across all EP shards and features are
        (hidden_dim,) or (hidden_dim // 128, 128) with moe_tc_ragged_3d_dispatch.
      Output: [local_batch, sequence_length, *features], scattered along scatter_dimension=0.
    Backward:
      grads: [local_batch, sequence_length, *features], incoming cotangent.
      Output: [global_batch, sequence_length, *features], gathered along scatter_dimension=0.
  """
  if not fwd_method:
    return jax.lax.psum_scatter(x, axis_name=axis_name, scatter_dimension=scatter_dimension, tiled=tiled)
  if scatter_dimension != 0 or not tiled or x.ndim not in (3, 4):
    raise ValueError(
        f"Quantized forward combine requires scatter_dimension=0, tiled=True, ndim in (3, 4), got {scatter_dimension}, "
        f"{tiled}, shape={x.shape}."
    )
  spec = _parse_a2a_quant_method(fwd_method, jnp.float8_e4m3fn)
  if spec is None or spec.scaling != "rowwise" or spec.qtype != jnp.float8_e4m3fn or spec.stochastic_rounding:
    raise ValueError(f"Unsupported ring forward combine method: {fwd_method!r}; expected 'rowwise' or 'rowwise@e4m3'.")
  n = jax.lax.axis_size(axis_name)
  feat = math.prod(x.shape[2:])
  qval_2d, scale_2d = _a2a_quantize_rows(x.reshape(-1, feat), spec)
  qval = qval_2d.reshape(x.shape)
  # Squeeze trailing singleton dims before all_to_all so TPU does not pad a minor size-1 dim to 128 lanes.
  scale = scale_2d.reshape(x.shape[:2])
  qval_a2a = jax.lax.all_to_all(qval, axis_name, split_axis=0, concat_axis=0, tiled=True)
  scale_a2a = jax.lax.all_to_all(scale, axis_name, split_axis=0, concat_axis=0, tiled=True)
  scale_a2a = scale_a2a.reshape((*x.shape[:2], *(1,) * (x.ndim - 2)))
  parts = (qval_a2a.astype(jnp.float32) * scale_a2a).reshape((n, x.shape[0] // n, *x.shape[1:]))
  return jnp.sum(parts, axis=0).astype(x.dtype)


def _moe_combine_psum_scatter_fwd(
    x: jax.Array,
    axis_name: str | tuple[str, ...],
    scatter_dimension: int = 0,
    tiled: bool = True,
    bwd_method: str = "",
    fwd_method: str = "",
) -> tuple[jax.Array, None]:
  """Custom VJP forward pass for _moe_combine_psum_scatter."""
  return _moe_combine_psum_scatter(x, axis_name, scatter_dimension, tiled, bwd_method, fwd_method), None


def _moe_combine_psum_scatter_bwd(
    axis_name: str | tuple[str, ...],
    scatter_dimension: int,
    tiled: bool,
    bwd_method: str,
    fwd_method: str,
    res: Any,
    grads: jax.Array,
) -> tuple[jax.Array]:
  """Custom VJP backward pass for _moe_combine_psum_scatter."""
  del fwd_method, res
  if not bwd_method:
    gathered_grads = jax.lax.all_gather(grads, axis_name=axis_name, tiled=tiled, axis=scatter_dimension)
    return (gathered_grads,)

  # The combine tensor is (batch, seq, *features): features are (emb,) or, with moe_tc_ragged_3d_dispatch,
  # (emb // 128, 128). 'rowwise' keeps one scale per token in both layouts.
  gathered_grads = _all_gather_quantized_payload(
      grads, axis_name, axis=scatter_dimension, tiled=tiled, method=bwd_method, num_feature_axes=grads.ndim - 2
  )
  return (gathered_grads,)


_moe_combine_psum_scatter.defvjp(_moe_combine_psum_scatter_fwd, _moe_combine_psum_scatter_bwd)


def _ep_quantized_token_all_gather(
    x: jax.Array,
    axis_name: str | tuple[str, ...],
    all_gather_fn: Callable[[jax.Array], jax.Array],
    *,
    method: str,
    defer_dequant: bool = False,
) -> jax.Array | quantizations.Fp8SteTokens:
  """Ring-of-experts dispatch: EP token all-gather with rowwise e4m3 payload & squeezed f32 scale."""
  spec = _parse_a2a_quant_method(method, jnp.float8_e4m3fn)
  if spec is None or spec.scaling != "rowwise" or spec.qtype != jnp.float8_e4m3fn or spec.stochastic_rounding:
    raise ValueError(f"Unsupported ring dispatch method: {method!r}; expected 'rowwise' or 'rowwise@e4m3'.")

  if x.ndim not in (3, 4):
    raise ValueError(f"Quantized token all-gather requires ndim in (3, 4), got shape={x.shape}.")

  def _gather_q(z):
    feat = math.prod(z.shape[2:])
    qval_2d, scale_2d = _a2a_quantize_rows(z.reshape(-1, feat), spec)
    ag_codes = all_gather_fn(qval_2d.reshape(z.shape))
    # Squeeze trailing singleton dims before all_gather so TPU does not pad a minor size-1 dim to 128 lanes.
    ag_scale = all_gather_fn(scale_2d.reshape(z.shape[:2]))
    return ag_codes, ag_scale.reshape((*ag_codes.shape[:2], *(1,) * (z.ndim - 2)))

  @jax.custom_vjp
  def _gather_deferred(z):
    ag_codes, ag_scale = _gather_q(z)
    ste = jax.lax.broadcast(jnp.zeros((), dtype=z.dtype), ag_codes.shape)
    return quantizations.Fp8SteTokens(ste=ste, codes=ag_codes, scale=ag_scale, dtype=jnp.dtype(z.dtype))

  def _gather_deferred_fwd(z):
    return _gather_deferred(z), None

  def _gather_deferred_bwd(_, g):
    g_arr = g.ste if isinstance(g, quantizations.Fp8SteTokens) else g
    return (jax.lax.psum_scatter(g_arr, axis_name, scatter_dimension=0, tiled=True),)

  _gather_deferred.defvjp(_gather_deferred_fwd, _gather_deferred_bwd)

  @jax.custom_vjp
  def _gather(z):
    ag_codes, ag_scale = _gather_q(z)
    deq_2d = _a2a_dequantize_rows(ag_codes.reshape(-1, math.prod(z.shape[2:])), ag_scale.reshape(-1, 1), z.dtype)
    return deq_2d.reshape(ag_codes.shape)

  def _gather_fwd(z):
    return _gather(z), None

  def _gather_bwd(_, g):
    return (jax.lax.psum_scatter(g, axis_name, scatter_dimension=0, tiled=True),)

  _gather.defvjp(_gather_fwd, _gather_bwd)
  return _gather_deferred(x) if defer_dequant else _gather(x)


def _fold_axis_seed(mix: jax.Array, axis_name: str | tuple[str, ...] | None) -> jax.Array:
  """Mixes mapped `axis_name` index(es) into `mix` (`uint32` scalar) for independent per-shard streams."""
  if axis_name is None:
    return mix
  axes = (axis_name,) if isinstance(axis_name, str) else tuple(axis_name)
  for i, ax in enumerate(axes):
    ax_idx = jax.lax.axis_index(ax).astype(jnp.uint32)
    mix = a2a_quant_pallas.lowbias32(mix ^ ((ax_idx + jnp.uint32(i + 1)) * jnp.uint32(0x9E3779B9)))
  return mix


def _sr_axis_seed(
    salt: int = 0,
    axis_name: str | tuple[str, ...] | None = None,
) -> jax.Array:
  """Derives a deterministic `uint32[1]` stochastic-rounding base seed from `salt` and mapped `axis_name` index(es).

  Unlike `_fingerprint_sr_seed`, this never slices `x` outside `pallas_call`, avoiding XLA TPU layout-mismatch relayout
  copies when `pallas_a2a_quantize(..., fingerprint_input=True)` hashes `x` directly from `VMEM`.
  """
  mix = jnp.uint32(salt & 0xFFFFFFFF) ^ jnp.uint32(0x9E3779B9)
  return a2a_quant_pallas.lowbias32(_fold_axis_seed(mix, axis_name)).reshape((1,))


def _fingerprint_sr_seed(
    x: jax.Array,
    salt: int = 0,
    axis_name: str | tuple[str, ...] | None = None,
) -> jax.Array:
  """Derives a deterministic `uint32[1]` stochastic-rounding seed from `x` and shard index.

  Reads 4 strided scalar elements of `x` (plus early `(0, 64)` and `(4, 64)` coordinates for rank-2 tensors with
  `rows >= 5` and `cols >= 65`, zero full-tensor reduction, no extra RNG state) and folds the optional mapped
  `axis_name` index(es) so distinct steps/activations and EP shards get independent rounding streams without
  triggering recompilation.
  """
  mix = jnp.uint32(salt & 0xFFFFFFFF) ^ jnp.uint32(0x9E3779B9)
  n = x.size
  if n > 0:
    # Index directly with multi-dim scalar coordinates instead of `reshape(-1)`
    # so XLA TPU does not insert a tiled-layout relayout copy on large 2D/3D tensors.
    x_sg = jax.lax.stop_gradient(x)
    shape = x_sg.shape
    samples = [
        (0, 0x9E3779B9),
        (n // 3, 0x85EBCA6B),
        ((2 * n) // 3, 0xC2B2AE35),
        (n - 1, 0x27D4EB2F),
    ]
    if x_sg.ndim == 2 and shape[0] >= 5 and shape[1] >= 65:
      samples.extend(((64, 0x165667B1), (4 * shape[1] + 64, 0xD3A2646D)))
    for flat_idx, coeff in samples:
      coords = []
      rem = flat_idx
      for dim in reversed(shape):
        rem, c = divmod(rem, dim)
        coords.append(c)
      elem = x_sg[tuple(reversed(coords))] if coords else x_sg
      bits = jax.lax.bitcast_convert_type(elem.astype(jnp.float32), jnp.uint32)
      mix = a2a_quant_pallas.lowbias32(mix ^ (bits * jnp.uint32(coeff)))
  return a2a_quant_pallas.lowbias32(_fold_axis_seed(mix, axis_name)).reshape((1,))


def _quantize_dynamic_sr_jax(
    x_f32: jax.Array,
    qtype: jnp.dtype,
    reduce_axes: tuple[int, ...],
    sr_seed: jax.Array | int,
) -> tuple[jax.Array, jax.Array]:
  """Pure-JAX dynamic absmax quantization with software stochastic rounding (`float32` scale)."""
  qmax = float(jnp.finfo(qtype).max)
  amax = jnp.max(jnp.abs(x_f32), axis=reduce_axes, keepdims=True)
  raw_scale = amax / jnp.float32(qmax)
  is_tiny = raw_scale <= jnp.float32(a2a_quant_pallas.SCALE_FLOOR_F32)
  safe_scale = jnp.where(is_tiny, jnp.float32(1.0), raw_scale)
  scaled = jnp.where(
      is_tiny,
      jnp.float32(0.0),
      jnp.clip(x_f32 / safe_scale, jnp.float32(-qmax), jnp.float32(qmax)),
  )
  bits_u32 = a2a_quant_pallas.hash_random_bits_u32(scaled.shape, sr_seed)
  qvalue = a2a_quant_pallas.software_stochastic_round(scaled, bits_u32, qtype)
  return qvalue, safe_scale


def _quantize_fixed_sr_jax(
    x_f32: jax.Array,
    qtype: jnp.dtype,
    bound: float,
    sr_seed: jax.Array | int,
) -> tuple[jax.Array, jax.Array]:
  """Pure-JAX static fixed-bound quantization with software stochastic rounding."""
  qmax = float(jnp.finfo(qtype).max)
  scale_val = a2a_quant_pallas.fixed_scale_f32(bound, qmax)
  scaled = jnp.clip(x_f32 / jnp.float32(scale_val), jnp.float32(-qmax), jnp.float32(qmax))
  bits_u32 = a2a_quant_pallas.hash_random_bits_u32(scaled.shape, sr_seed)
  qvalue = a2a_quant_pallas.software_stochastic_round(scaled, bits_u32, qtype)
  return qvalue, jnp.full((1,) * x_f32.ndim, np.float32(scale_val), jnp.float32)


_A2A_QUANT_FORMATS = dict(
    zip(
        A2A_QUANT_FORMATS,
        (jnp.float8_e4m3fn, jnp.float8_e5m2, jnp.float8_e4m3fn, jnp.float8_e5m2),
    )
)


class A2aQuantSpec(NamedTuple):
  """A parsed EP ragged all-to-all quantization method `<scaling>[,<arg>][@<format>]`.

  Attributes:
    scaling: 'rowwise' (dynamic absmax scale per row), 'block' (dynamic absmax scale per row and run of `block_size`
      contiguous features), or 'fixed' (static per-tensor scale `bound / qmax`).
    qtype: FP8 wire dtype of the values.
    bound: 'fixed' only: values are clipped to [-bound, bound].
    block_size: 'block' only: positive integer number of contiguous features sharing one f32 scale.
    stochastic_rounding: Whether `@e4m3_sr` / `@e5m2_sr` stochastic rounding is enabled (False = round-to-nearest-even).
  """

  scaling: str
  qtype: jnp.dtype
  bound: float | None = None
  block_size: int | None = None
  stochastic_rounding: bool = False


def _parse_a2a_quant_method(method: str, default_qtype: jnp.dtype) -> A2aQuantSpec | None:
  """Parses a ragged all-to-all quantization method; returns None for '' (unquantized).

  Args:
    method: '' or `<scaling>[,<arg>][@<format>]`, with scaling 'rowwise', 'block,<size>' (positive integer block size),
      or 'fixed,<bound>' (bound > 0) and format 'e4m3', 'e5m2', 'e4m3_sr', or 'e5m2_sr'.
    default_qtype: Wire dtype when the '@<format>' suffix is omitted.

  Returns:
    None for '', else the `A2aQuantSpec`.

  Raises:
    ValueError: On any other method.
  """
  if not method:
    return None
  try:
    scaling, param, fmt = parse_a2a_quant_method(method)
  except ValueError as e:
    raise ValueError(
        f"Unsupported ragged all-to-all quantization method: {method!r}. Supported: {A2A_QUANT_SUPPORTED}."
    ) from e
  qtype = _A2A_QUANT_FORMATS[fmt] if fmt else default_qtype
  stochastic_rounding = bool(fmt and fmt.endswith("_sr"))
  if scaling == "block":
    assert isinstance(param, int)
    return A2aQuantSpec(scaling, qtype, block_size=param, stochastic_rounding=stochastic_rounding)
  return A2aQuantSpec(scaling, qtype, bound=param, stochastic_rounding=stochastic_rounding)


def _a2a_quantize_rows(
    x: jax.Array,
    spec: A2aQuantSpec,
    *,
    sr_seed: jax.Array | int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes [rows, features] `x` in f32 math.

  Returns:
    (qvalue, scale): `spec.qtype` values of `x`'s shape and the f32 scale: [rows, 1] ('rowwise'),
    [rows, features // block_size] ('block'), or the static [1, 1] scale ('fixed').
  """
  x_f32 = x.astype(jnp.float32)
  if spec.stochastic_rounding:
    eff_seed = _fingerprint_sr_seed(x) if sr_seed is None else sr_seed
    if spec.scaling == "fixed":
      assert spec.bound is not None
      return _quantize_fixed_sr_jax(x_f32, spec.qtype, spec.bound, eff_seed)
    if spec.scaling == "block":
      rows, features = x.shape
      block = spec.block_size
      if block is None or block <= 0:
        raise ValueError(f"'block' ragged all-to-all quantization requires a positive block_size, got {block!r}.")
      if features % block:
        raise ValueError(
            f"'block,{block}' ragged all-to-all quantization needs features ({features}) divisible by {block}."
        )
      num_blocks = features // block
      q_blk, s_blk = _quantize_dynamic_sr_jax(
          x_f32.reshape(rows, num_blocks, block), spec.qtype, reduce_axes=(-1,), sr_seed=eff_seed
      )
      return q_blk.reshape(rows, features), s_blk.reshape(rows, num_blocks)
    if spec.scaling != "rowwise":
      raise ValueError(f"Unsupported ragged all-to-all scaling: {spec.scaling!r}.")
    return _quantize_dynamic_sr_jax(x_f32, spec.qtype, reduce_axes=(-1,), sr_seed=eff_seed)
  if spec.scaling == "fixed":
    # Same quantizer as the 'fixed' branch of `_all_gather_quantized_payload`: values beyond the bound saturate.
    x_q = qpl.quantize(x_f32, qtype=spec.qtype, channelwise_axes=(), calibration_method=f"fixed,{spec.bound}")
    return x_q.qvalue, x_q.scale
  if spec.scaling == "block":
    rows, features = x.shape
    block = spec.block_size
    if block is None or block <= 0:
      raise ValueError(f"'block' ragged all-to-all quantization requires a positive block_size, got {block!r}.")
    if features % block:
      raise ValueError(
          f"'block,{block}' ragged all-to-all quantization needs features ({features}) divisible by {block}."
      )
    num_blocks = features // block
    # All-zero blocks get scale 1 (qwix guards tiny scales), so they stay 0 and never produce NaN.
    x_q = qpl.quantize(
        x_f32.reshape(rows, num_blocks, block),
        qtype=spec.qtype,
        channelwise_axes=(0, 1),
        calibration_method="absmax",
    )
    return x_q.qvalue.reshape(rows, features), x_q.scale.reshape(rows, num_blocks)
  if spec.scaling != "rowwise":
    raise ValueError(f"Unsupported ragged all-to-all scaling: {spec.scaling!r}.")
  # All-zero rows get scale 1 (qwix guards tiny scales), so they stay 0 and never produce NaN.
  x_q = qpl.quantize(x_f32, qtype=spec.qtype, channelwise_axes=(0,), calibration_method="absmax")
  return x_q.qvalue, x_q.scale


_RA2A_3D_TILE_SUBLANES = 8
_RA2A_3D_TILE_LANES = 128
_RA2A_3D_TILE_WARNED: set[str] = set()
_RA2A_UNWRITTEN_MODES = ("caller", "none", "prefix", "segments")


def _match_vma(arr: jax.Array, prototype: jax.Array) -> jax.Array:
  """Promotes `arr`'s manual axis types to match `prototype` under `shard_map(check_vma=True)`."""
  want = getattr(jax.typeof(prototype), "mat", None)
  have = getattr(jax.typeof(arr), "mat", None)
  if want is None or have is None:
    return arr
  missing_varying = tuple(sorted(want.varying - have.varying))
  if missing_varying:
    arr = jax.lax.pcast(arr, missing_varying, to="varying")
  for ax in sorted(want.reduced - have.reduced):
    arr = jax.lax.pcast(arr, ax, to="reduced")
  for ax in sorted(want.unreduced - have.unreduced):
    if ax not in jax.typeof(arr).mat.varying:
      arr = jax.lax.pcast(arr, ax, to="varying")
    arr = jax.lax.pcast(arr, ax, to="unreduced")
  return arr


def _empty_like(prototype: jax.Array, *, shape=None, dtype=None) -> jax.Array:
  """Returns `jax.lax.empty` matching `prototype`'s manual axis types under `shard_map(check_vma=True)`."""
  out = jax.lax.empty(
      prototype.shape if shape is None else shape,
      prototype.dtype if dtype is None else dtype,
  )
  return _match_vma(out, prototype)


def _ra2a_3d_tile_shape() -> tuple[int, int]:
  """Returns the target TPU `(sublanes, lanes)` tile shape, falling back to `(8, 128)` off-TPU."""
  try:
    info = pltpu.get_tpu_info()
    sublanes, lanes = int(info.num_sublanes), int(info.num_lanes)
    if sublanes > 0 and lanes > 0:
      return sublanes, lanes
    reason = f"non-positive tile shape ({sublanes}, {lanes})"
  except (ValueError, RuntimeError) as exc:
    reason = str(exc)
  if pltpu.is_tpu_device() and not _RA2A_3D_TILE_WARNED:
    _RA2A_3D_TILE_WARNED.add("fallback")
    max_logging.warning(
        f"Failed to query TPU tile shape via pltpu.get_tpu_info() ({reason}); "
        f"falling back to ({_RA2A_3D_TILE_SUBLANES}, {_RA2A_3D_TILE_LANES})."
    )
  return _RA2A_3D_TILE_SUBLANES, _RA2A_3D_TILE_LANES


def _can_tile_ra2a_3d(x: jax.Array, *, quantized: bool = False, tile_shape: tuple[int, int] | None = None) -> bool:
  """Returns True when `[rows, D]` `x` maps onto `[rows, D // lanes, lanes]` whole `(sublanes, lanes)` tiles."""
  sublanes, lanes = _ra2a_3d_tile_shape() if tile_shape is None else tile_shape
  if x.ndim != 2 or x.shape[1] <= 0 or x.shape[1] % (sublanes * lanes) != 0:
    return False
  return quantized or jnp.dtype(x.dtype).itemsize >= 2


def _segment_valid_mask(local_out_offsets: jax.Array, recv_sizes: jax.Array, num_rows: int) -> jax.Array:
  """Loop-free mask of rows written across `[local_out_offsets[d], local_out_offsets[d] + recv_sizes[d])`."""
  row_idx = jnp.arange(num_rows, dtype=jnp.int32)[:, None]
  starts = local_out_offsets.astype(jnp.int32)[None, :]
  ends = (local_out_offsets + recv_sizes).astype(jnp.int32)[None, :]
  return jnp.any((row_idx >= starts) & (row_idx < ends), axis=1)


def _apply_unwritten_mask(
    y: jax.Array,
    recv_sizes: jax.Array,
    mode: str,
    local_out_offsets: jax.Array | None,
) -> jax.Array:
  """Zeros unwritten rows in a 2D `[rows, ...]` receive buffer according to `mode`."""
  if mode in ("none", "caller"):
    return y
  if mode == "prefix":
    mask = jnp.arange(y.shape[0], dtype=jnp.int32) < jnp.sum(recv_sizes, dtype=jnp.int32)
  elif mode == "segments":
    if local_out_offsets is None:
      raise ValueError("unwritten_mode='segments' requires local_out_offsets.")
    mask = _segment_valid_mask(local_out_offsets, recv_sizes, y.shape[0])
  else:
    raise ValueError(f"Unsupported unwritten_mode: {mode!r}.")
  mask_shape = (y.shape[0],) + (1,) * (y.ndim - 1)
  return jnp.where(mask.reshape(mask_shape), y, jnp.zeros((), dtype=y.dtype))


def _a2a_dequantize_rows(qvalue: jax.Array, scale: jax.Array, dtype: jnp.dtype) -> jax.Array:
  """Inverse of `_a2a_quantize_rows`: values times their f32 scale, cast to `dtype`."""
  if scale.ndim == 0 or scale.shape[-1] == 1:
    return (qvalue.astype(jnp.float32) * scale).astype(dtype)
  rows, features = qvalue.shape
  num_blocks = scale.shape[-1]
  if features % num_blocks:
    raise ValueError(f"Features ({features}) must be divisible by num_blocks ({num_blocks}).")
  values = qvalue.astype(jnp.float32).reshape(rows, num_blocks, features // num_blocks)
  return (values * scale[..., None]).reshape(rows, features).astype(dtype)


def _a2a_pack_rows(qvalue: jax.Array, scale: jax.Array) -> jax.Array:
  """Packs FP8 values [rows, H] and f32 scales [rows, nb] into one uint8 [rows, H + 4 * nb] wire row (bit exact)."""
  rows = qvalue.shape[0]
  value_bytes = jax.lax.bitcast_convert_type(qvalue, jnp.uint8)
  scale_bytes = jax.lax.bitcast_convert_type(scale.astype(jnp.float32), jnp.uint8).reshape(rows, -1)
  return jnp.concatenate([value_bytes, scale_bytes], axis=1)


def _a2a_unpack_rows(packed: jax.Array, features: int, qtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
  """Inverse of `_a2a_pack_rows`; returns (values [rows, features] in `qtype`, f32 scales [rows, nb])."""
  rows = packed.shape[0]
  qvalue = jax.lax.bitcast_convert_type(packed[:, :features], qtype)
  scale = jax.lax.bitcast_convert_type(packed[:, features:].reshape(rows, -1, 4), jnp.float32)
  return qvalue, scale


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _a2a_dequantize_and_mask_ste(qvalue: jax.Array, scale: jax.Array, kept: jax.Array, dtype: jnp.dtype) -> jax.Array:
  """Dequantizes deferred dispatch rows and zeroes rows `>= kept`, passing unscaled `dtype` grads through."""
  deq = _a2a_dequantize_rows(qvalue, scale, dtype)
  valid = (jnp.arange(qvalue.shape[0], dtype=kept.dtype) < kept)[:, None]
  return jnp.where(valid, deq, jnp.zeros((), dtype))


def _a2a_dequantize_and_mask_ste_fwd(qvalue: jax.Array, scale: jax.Array, kept: jax.Array, dtype: jnp.dtype):
  return _a2a_dequantize_and_mask_ste(qvalue, scale, kept, dtype), kept


def _a2a_dequantize_and_mask_ste_bwd(dtype: jnp.dtype, kept: jax.Array, g: jax.Array):
  del dtype
  valid = (jnp.arange(g.shape[0], dtype=kept.dtype) < kept)[:, None]
  return jnp.where(valid, g, jnp.zeros((), g.dtype)), None, None


_a2a_dequantize_and_mask_ste.defvjp(_a2a_dequantize_and_mask_ste_fwd, _a2a_dequantize_and_mask_ste_bwd)


@jax.custom_vjp
def _mask_grad_rows(y: jax.Array, kept: jax.Array) -> jax.Array:
  """Identity in forward; zeroes cotangent rows `>= kept` in backward (NaN-safe for uninitialized tails)."""
  del kept
  return y


def _mask_grad_rows_fwd(y: jax.Array, kept: jax.Array) -> tuple[jax.Array, jax.Array]:
  return y, kept


def _mask_grad_rows_bwd(kept: jax.Array, g: jax.Array) -> tuple[jax.Array, None]:
  valid = (jnp.arange(g.shape[0], dtype=kept.dtype) < kept)[:, None]
  return jnp.where(valid, g, jnp.zeros((), g.dtype)), None


_mask_grad_rows.defvjp(_mask_grad_rows_fwd, _mask_grad_rows_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _a2a_quantize_fixed_ste(x: jax.Array, spec: A2aQuantSpec, in_dtype: jnp.dtype) -> jax.Array:
  """Quantizes `x` with a static `fixed` `spec`, using an identity cast STE in backward."""
  del in_dtype
  return _a2a_quantize_rows(x, spec)[0]


def _a2a_quantize_fixed_ste_fwd(x: jax.Array, spec: A2aQuantSpec, in_dtype: jnp.dtype) -> tuple[jax.Array, tuple]:
  return _a2a_quantize_fixed_ste(x, spec, in_dtype), ()


def _a2a_quantize_fixed_ste_bwd(spec: A2aQuantSpec, in_dtype: jnp.dtype, res: tuple, g: jax.Array) -> tuple[jax.Array]:
  del spec, res
  return (g.astype(in_dtype),)


_a2a_quantize_fixed_ste.defvjp(_a2a_quantize_fixed_ste_fwd, _a2a_quantize_fixed_ste_bwd)


_R2A_TC_SORT_WARNED: set[tuple[Any, ...]] = set()


def _warn_r2a_tc_sort_fallback(key: tuple[Any, ...], message: str) -> None:
  """Logs a one-time fallback warning when moe_r2a_tc_sort=True cannot apply."""
  if key not in _R2A_TC_SORT_WARNED:
    _R2A_TC_SORT_WARNED.add(key)
    max_logging.warning(message)


def _is_local_tpu_mesh(mesh) -> bool:
  """Returns True when `mesh` targets TPU (ConcreteMesh or AoT AbstractMesh)."""
  if isinstance(mesh, jax.sharding.AbstractMesh):
    return fsdp_prefetch.is_tpu_mesh(mesh)
  devices = getattr(mesh, "devices", None)
  dev = devices.flat[0] if devices is not None and getattr(devices, "size", 0) > 0 else None
  return dev is not None and getattr(dev, "platform", None) == "tpu"


def _ra2a_maybe_quantized(
    x: jax.Array,
    output: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    axis_name: str,
    spec: A2aQuantSpec | None,
    *,
    unwritten_mode: Literal["caller", "none", "prefix", "segments"] = "caller",
    local_out_offsets: jax.Array | None = None,
    out_vma_proto: jax.Array | None = None,
    pack_scales: bool = False,
    out_3d: bool = False,
    use_pallas: bool | None = None,
    pallas_vmem_budget_bytes: int | None = None,
    pallas_tpu_generation: int | None = None,
    sr_salt: int = 0,
) -> jax.Array:
  """One ragged all-to-all wire of `x`: plain if `spec` is None, else FP8 values and f32 scales.

  Reshapes `[rows, D]` to `[rows, D // lanes, lanes]` when `D % (sublanes * lanes) == 0` (for `>= 2`-byte plain
  dtypes or quantized FP8 wires) so rows map to whole `(sublanes, lanes)` TPU tiles instead of 2-row tiles. On
  quantized wires, dequantizes in 3D before reshaping to 2D so the compiler fuses FP8->F32->dtype without
  materializing an F32 copy.

  The quantized wire sends `x` as `spec.qtype` values and dequantizes them to `x.dtype` on the receiver:
    'fixed': one ragged all-to-all of the values; the static scale is known on both sides.
    'rowwise' / 'block', `pack_scales` False (default): a second ragged all-to-all of the f32 scales on the same
      offsets (`[rows]` for one scale/row, `[rows, num_blocks]` otherwise, or `[rows, align_to(num_blocks, 128)]`
      on the Pallas TPU path).
    'rowwise' / 'block', `pack_scales` True: the f32 scale bytes are appended to each row's value bytes, and one
      uint8 ragged all-to-all (`[rows, H + 4 * num_blocks]`, or padded byte-planes on the Pallas TPU path) moves both.

  `unwritten_mode` controls rows that receive no data:
    'caller': plain wire keeps `output` as-is; quantized wire zero-initializes its receive buffers.
    'none': allocates uninitialized buffers (`_empty_like`); unwritten rows are uninitialized.
    'prefix': allocates uninitialized buffers and zeros rows `[sum(recv_sizes), out_rows)` after 2D reshape.
    'segments': allocates uninitialized buffers and zeros rows outside
      `[local_out_offsets[d], local_out_offsets[d] + recv_sizes[d])` after 2D reshape.

  Args:
    x, output, input_offsets, send_sizes, output_offsets, recv_sizes, axis_name: As in `jax.lax.ragged_all_to_all`.
    spec: The parsed quantization method, or None.
    unwritten_mode: Handling of unwritten rows in the receive buffer.
    local_out_offsets: Per-source write offsets on this receiver, required when `unwritten_mode='segments'`.
    out_vma_proto: Optional array whose manual axis types the receiver buffer should match when
      `unwritten_mode != 'caller'` (defaults to `x`; used in backward to preserve the primal operand's VMA).
    pack_scales: Whether to pack the f32 scales into the value rows as a single uint8 collective.
    out_3d: When True on an unquantized 3D-eligible wire (`spec is None`), return `[out_rows, D // lanes, lanes]`
      instead of reshaping back to 2D so downstream consumers read the 3D tiled layout directly.
    use_pallas: Whether to use the Mosaic TPU Pallas quantize/dequantize kernels when shapes/dtypes qualify.
      `None` auto-detects TPU from `jax.devices()`; `False` forces the pure-JAX fallback.
    pallas_vmem_budget_bytes: Optional double-buffered scoped VMEM tile budget forwarded to the Pallas kernel
      (used on cross-generation AOT / `AbstractMesh` compiles for all recognized TPU generations).
    pallas_tpu_generation: Optional integer TPU generation forwarded to `can_use_pallas_a2a_quant` so CPU-hosted AOT
      compiles targeting TPU v4 and earlier fall back to pure-JAX `software_stochastic_round` for `_sr` legs.
    sr_salt: Integer salt mixed into the stochastic-rounding seed (e.g. `0`/`1` for dispatch fwd/bwd, `2`/`3` for
      combine fwd/bwd) so collectives use independent rounding streams.
  """
  if unwritten_mode not in _RA2A_UNWRITTEN_MODES:
    raise ValueError(f"Unsupported unwritten_mode: {unwritten_mode!r}.")
  if unwritten_mode == "segments" and local_out_offsets is None:
    raise ValueError("unwritten_mode='segments' requires local_out_offsets.")
  if spec is not None and (x.ndim == 3 or out_3d):
    raise ValueError("out_3d and 3D operands in _ra2a_maybe_quantized require an unquantized wire (spec=None).")

  ra2a = functools.partial(
      jax.lax.ragged_all_to_all,
      input_offsets=input_offsets,
      send_sizes=send_sizes,
      output_offsets=output_offsets,
      recv_sizes=recv_sizes,
      axis_name=axis_name,
  )
  out_rows = output.shape[0]
  vma_proto = x if out_vma_proto is None else out_vma_proto

  def ra2a_into(operand: jax.Array, buf: jax.Array) -> jax.Array:
    # JAX <= 0.12.0.1 drops `operand`'s VMA in ragged_all_to_all abstract eval; promote `buf` to the union of
    # `vma_proto` (preserving backward `out_vma_proto`) and `operand` (so SR's `axis_name` on `qvalue`/`packed`
    # is not silently dropped under check_vma=True).
    return ra2a(operand, _match_vma(_match_vma(buf, vma_proto), operand))

  def _alloc_recv_buf(shape: tuple[int, ...], dtype) -> jax.Array:
    # zeros_like preserves `output`'s VMA before ra2a_into promotes it; non-'caller' modes use _empty_like and mask in 2D.
    return (
        jnp.zeros_like(output, dtype=dtype, shape=shape)
        if unwritten_mode == "caller"
        else _empty_like(vma_proto, shape=shape, dtype=dtype)
    )

  if spec is None:
    if x.ndim == 3:
      d = x.shape[1] * x.shape[2]
      x_wire = x
      out_shape = (out_rows, *x.shape[1:])
    else:
      tile_shape = _ra2a_3d_tile_shape()
      if _can_tile_ra2a_3d(x, quantized=False, tile_shape=tile_shape):
        d = x.shape[1]
        _, tile_lanes = tile_shape
        x_wire = x.reshape((x.shape[0], d // tile_lanes, tile_lanes))
        out_shape = (out_rows, d // tile_lanes, tile_lanes)
      else:
        d = None
        x_wire = x
        out_shape = output.shape
    buf = (
        output.reshape(out_shape)
        if unwritten_mode == "caller"
        else _empty_like(vma_proto, shape=out_shape, dtype=x.dtype)
    )
    y = ra2a_into(x_wire, buf)
    if d is not None and not out_3d:
      y = y.reshape((out_rows, d))
    return _apply_unwritten_mask(y, recv_sizes, unwritten_mode, local_out_offsets)

  if x.ndim != 2:
    raise ValueError(f"Quantized ragged all-to-all expects [rows, features] operands, got {x.shape}.")
  d = x.shape[1]
  run_pallas = (
      (use_pallas is not False)
      and jnp.dtype(output.dtype) == jnp.dtype(x.dtype)
      and a2a_quant_pallas.can_use_pallas_a2a_quant(
          x,
          spec.qtype,
          spec.scaling,
          block_size=spec.block_size,
          bound=spec.bound,
          is_tpu=use_pallas,
          vmem_budget_bytes=pallas_vmem_budget_bytes,
          tpu_generation=pallas_tpu_generation,
          stochastic_rounding=spec.stochastic_rounding,
      )
      and a2a_quant_pallas.can_use_pallas_a2a_quant(
          output,
          spec.qtype,
          spec.scaling,
          block_size=spec.block_size,
          bound=spec.bound,
          is_tpu=use_pallas,
          vmem_budget_bytes=pallas_vmem_budget_bytes,
          tpu_generation=pallas_tpu_generation,
          stochastic_rounding=spec.stochastic_rounding,
      )
  )
  if run_pallas:
    pallas_seed = _sr_axis_seed(salt=sr_salt, axis_name=axis_name) if spec.stochastic_rounding else None
    if pack_scales and spec.scaling != "fixed":
      packed = a2a_quant_pallas.pallas_a2a_quantize(
          x,
          spec.qtype,
          block_size=spec.block_size,
          pack_scales=True,
          vmem_budget_bytes=pallas_vmem_budget_bytes,
          stochastic_rounding=spec.stochastic_rounding,
          sr_seed=pallas_seed,
          fingerprint_input=spec.stochastic_rounding,
      )
      packed_buf = _alloc_recv_buf((out_rows, packed.shape[1]), jnp.uint8)
      received = ra2a_into(packed, packed_buf)
      y = a2a_quant_pallas.pallas_a2a_dequantize(
          received,
          None,
          x.dtype,
          features=d,
          qtype=spec.qtype,
          block_size=spec.block_size,
          pack_scales=True,
          vmem_budget_bytes=pallas_vmem_budget_bytes,
      )
      return _apply_unwritten_mask(y, recv_sizes, unwritten_mode, local_out_offsets)

    if spec.scaling == "fixed":
      qvalue, _ = a2a_quant_pallas.pallas_a2a_quantize(
          x,
          spec.qtype,
          bound=spec.bound,
          vmem_budget_bytes=pallas_vmem_budget_bytes,
          stochastic_rounding=spec.stochastic_rounding,
          sr_seed=pallas_seed,
          fingerprint_input=spec.stochastic_rounding,
      )
      scale_pad = None
    else:
      qvalue, scale_pad = a2a_quant_pallas.pallas_a2a_quantize(
          x,
          spec.qtype,
          block_size=spec.block_size,
          pack_scales=False,
          vmem_budget_bytes=pallas_vmem_budget_bytes,
          stochastic_rounding=spec.stochastic_rounding,
          sr_seed=pallas_seed,
          fingerprint_input=spec.stochastic_rounding,
      )
    tile_shape = _ra2a_3d_tile_shape()
    _, tile_lanes = tile_shape
    use_3d = _can_tile_ra2a_3d(x, quantized=True, tile_shape=tile_shape)
    if use_3d:
      qvalue_wire = qvalue.reshape((x.shape[0], d // tile_lanes, tile_lanes))
      q_out_shape = (out_rows, d // tile_lanes, tile_lanes)
    else:
      qvalue_wire = qvalue
      q_out_shape = (out_rows, d)
    q_buf = _alloc_recv_buf(q_out_shape, spec.qtype)
    recv_qvalue = ra2a_into(qvalue_wire, q_buf)
    recv_qvalue_2d = recv_qvalue.reshape((out_rows, d)) if use_3d else recv_qvalue
    if spec.scaling == "fixed":
      y = a2a_quant_pallas.pallas_a2a_dequantize(
          recv_qvalue_2d, None, x.dtype, bound=spec.bound, vmem_budget_bytes=pallas_vmem_budget_bytes
      )
    else:
      assert scale_pad is not None
      scale_buf = _alloc_recv_buf((out_rows, scale_pad.shape[1]), jnp.float32)
      recv_scale = ra2a_into(scale_pad, scale_buf)
      y = a2a_quant_pallas.pallas_a2a_dequantize(
          recv_qvalue_2d,
          recv_scale,
          x.dtype,
          block_size=spec.block_size,
          pack_scales=False,
          vmem_budget_bytes=pallas_vmem_budget_bytes,
      )
    return _apply_unwritten_mask(y, recv_sizes, unwritten_mode, local_out_offsets)

  sr_seed = _fingerprint_sr_seed(x, salt=sr_salt, axis_name=axis_name) if spec.stochastic_rounding else None
  qvalue, scale = _a2a_quantize_rows(x, spec, sr_seed=sr_seed)
  if pack_scales and spec.scaling != "fixed":
    packed = _a2a_pack_rows(qvalue, scale)
    packed_buf = _alloc_recv_buf((out_rows, packed.shape[1]), jnp.uint8)
    received = ra2a_into(packed, packed_buf)
    recv_qvalue, recv_scale = _a2a_unpack_rows(received, d, spec.qtype)
    y = _a2a_dequantize_rows(recv_qvalue, recv_scale, x.dtype)
    return _apply_unwritten_mask(y, recv_sizes, unwritten_mode, local_out_offsets)

  tile_shape = _ra2a_3d_tile_shape()
  _, tile_lanes = tile_shape
  use_3d = _can_tile_ra2a_3d(x, quantized=True, tile_shape=tile_shape)
  if use_3d:
    qvalue_wire = qvalue.reshape((x.shape[0], d // tile_lanes, tile_lanes))
    q_out_shape = (out_rows, d // tile_lanes, tile_lanes)
  else:
    qvalue_wire = qvalue
    q_out_shape = (out_rows, d)

  q_buf = _alloc_recv_buf(q_out_shape, spec.qtype)
  recv_qvalue = ra2a_into(qvalue_wire, q_buf)
  if spec.scaling == "fixed":
    y = _a2a_dequantize_rows(recv_qvalue, scale, x.dtype)
  else:
    num_blocks = scale.shape[1]
    # A single f32 scale per row is sent as [rows], multi-block scales as [rows, num_blocks]. XLA:TPU pads each row
    # to a (1, 128) f32 tile (512 B/row) for any num_blocks <= 128, matching rowwise's 512 B/row scale tile without
    # bitcast/pad.
    scale_shape = (out_rows,) if num_blocks == 1 else (out_rows, num_blocks)
    scale_buf = _alloc_recv_buf(scale_shape, jnp.float32)
    recv_scale = ra2a_into(scale.reshape((scale.shape[0], *scale_shape[1:])), scale_buf)
    if use_3d and num_blocks == 1:
      y = _a2a_dequantize_rows(recv_qvalue, recv_scale[:, None, None], x.dtype)
    elif use_3d and num_blocks == d // tile_lanes:
      y = _a2a_dequantize_rows(recv_qvalue, recv_scale[:, :, None], x.dtype)
    else:
      recv_qvalue_2d = recv_qvalue.reshape((out_rows, d)) if use_3d else recv_qvalue
      y = _a2a_dequantize_rows(recv_qvalue_2d, recv_scale.reshape((out_rows, num_blocks)), x.dtype)
      use_3d = False
  if use_3d:
    y = y.reshape((out_rows, d))
  return _apply_unwritten_mask(y, recv_sizes, unwritten_mode, local_out_offsets)


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19))
def _ragged_all_to_all_vjp(
    x: jax.Array,
    output: jax.Array,
    routing: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    rev_routing: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    fwd_local_out_offsets: jax.Array,
    bwd_local_out_offsets: jax.Array,
    axis_name: str,
    fwd_method: str,
    bwd_method: str,
    operand_rows: int,
    has_rev_routing: bool,
    fwd_unwritten: str,
    bwd_unwritten: str,
    pack_scales: bool = False,
    out_3d: bool = False,
    x_tail_shape: tuple[int, ...] = (),
    use_pallas: bool | None = None,
    pallas_vmem_budget_bytes: int | None = None,
    sr_salt: int = 0,
    pallas_tpu_generation: int | None = None,
) -> jax.Array:
  """custom_vjp core of `_quantized_ragged_all_to_all`; `operand_rows` is `x.shape[0]`."""
  del rev_routing, bwd_local_out_offsets, bwd_method, operand_rows, has_rev_routing, bwd_unwritten, x_tail_shape
  input_offsets, send_sizes, output_offsets, recv_sizes = routing
  return _ra2a_maybe_quantized(
      x,
      output,
      input_offsets,
      send_sizes,
      output_offsets,
      recv_sizes,
      axis_name,
      _parse_a2a_quant_method(fwd_method, jnp.float8_e4m3fn),
      unwritten_mode=fwd_unwritten,
      local_out_offsets=fwd_local_out_offsets if fwd_unwritten == "segments" else None,
      pack_scales=pack_scales,
      out_3d=out_3d,
      use_pallas=use_pallas,
      pallas_vmem_budget_bytes=pallas_vmem_budget_bytes,
      pallas_tpu_generation=pallas_tpu_generation,
      sr_salt=sr_salt,
  )


def _ragged_all_to_all_vjp_fwd(
    x,
    output,
    routing,
    rev_routing,
    fwd_local_out_offsets,
    bwd_local_out_offsets,
    axis_name,
    fwd_method,
    bwd_method,
    operand_rows,
    has_rev_routing,
    fwd_unwritten,
    bwd_unwritten,
    pack_scales,
    out_3d,
    x_tail_shape,
    use_pallas,
    pallas_vmem_budget_bytes,
    sr_salt,
    pallas_tpu_generation,
):
  """Custom VJP forward pass: keeps only the integer routing as residuals."""
  y = _ragged_all_to_all_vjp(
      x,
      output,
      routing,
      rev_routing,
      fwd_local_out_offsets,
      bwd_local_out_offsets,
      axis_name,
      fwd_method,
      bwd_method,
      operand_rows,
      has_rev_routing,
      fwd_unwritten,
      bwd_unwritten,
      pack_scales,
      out_3d,
      x_tail_shape,
      use_pallas,
      pallas_vmem_budget_bytes,
      sr_salt,
      pallas_tpu_generation,
  )
  # Carry a 0-element prototype so backward matches x's manual axis types even when `output` differs (e.g. replicated batch).
  x_vma_proto = _empty_like(x, shape=(0,), dtype=x.dtype)
  return y, (rev_routing if has_rev_routing else routing, bwd_local_out_offsets, x_vma_proto)


def _ragged_all_to_all_vjp_bwd(
    axis_name,
    fwd_method,
    bwd_method,
    operand_rows,
    has_rev_routing,
    fwd_unwritten,
    bwd_unwritten,
    pack_scales,
    out_3d,
    x_tail_shape,
    use_pallas,
    pallas_vmem_budget_bytes,
    sr_salt,
    pallas_tpu_generation,
    res,
    g,
):
  """Sends the cotangent back along the reversed routes without transposing quantized collectives.

  `output` is a fresh (zero or uninitialized) receive buffer at every call site: it gets a symbolic `None` cotangent
  so backward avoids materializing a full-buffer zero broadcast.
  """
  del fwd_method, fwd_unwritten, out_3d
  res_routing, bwd_local_out_offsets, x_vma_proto = res
  if has_rev_routing:
    rev_in_off, rev_send_sz, rev_out_off, rev_recv_sz = res_routing
  else:
    input_offsets, send_sizes, output_offsets, recv_sizes = res_routing
    rev_in_off = jax.lax.all_to_all(output_offsets, axis_name, 0, 0, tiled=True)
    rev_out_off = jax.lax.all_to_all(input_offsets, axis_name, 0, 0, tiled=True)
    rev_send_sz = recv_sizes
    rev_recv_sz = send_sizes
  bwd_out_shape = (operand_rows, *g.shape[1:])
  bwd_out = (
      jnp.zeros_like(x_vma_proto, shape=bwd_out_shape, dtype=g.dtype)
      if bwd_unwritten == "caller"
      else _empty_like(x_vma_proto, shape=bwd_out_shape, dtype=g.dtype)
  )
  bwd_out_3d = len(x_tail_shape) == 2
  dx = _ra2a_maybe_quantized(
      g,
      bwd_out,
      rev_in_off,
      rev_send_sz,
      rev_out_off,
      rev_recv_sz,
      axis_name,
      _parse_a2a_quant_method(bwd_method, jnp.float8_e5m2),
      unwritten_mode=bwd_unwritten,
      local_out_offsets=bwd_local_out_offsets if bwd_unwritten == "segments" else None,
      out_vma_proto=x_vma_proto,
      pack_scales=pack_scales,
      out_3d=bwd_out_3d,
      use_pallas=use_pallas,
      pallas_vmem_budget_bytes=pallas_vmem_budget_bytes,
      pallas_tpu_generation=pallas_tpu_generation,
      sr_salt=sr_salt + 1,
  )
  if x_tail_shape and dx.shape[1:] != x_tail_shape:
    dx = dx.reshape((operand_rows, *x_tail_shape))
  return dx, None, None, None, None, None


_ragged_all_to_all_vjp.defvjp(_ragged_all_to_all_vjp_fwd, _ragged_all_to_all_vjp_bwd)


def _mesh_pallas_tpu_opts(mesh: Mesh | jax.sharding.AbstractMesh) -> tuple[bool, int | None, int | None]:
  """Returns `(use_pallas, vmem_budget_bytes, tpu_generation)` inferred from `mesh` (`Mesh` or `AbstractMesh`)."""
  if isinstance(mesh, jax.sharding.AbstractMesh):
    dev = getattr(mesh, "abstract_device", None)
  else:
    devices = getattr(mesh, "devices", None)
    dev = devices.flat[0] if devices is not None and getattr(devices, "size", 0) > 0 else None
  if dev is None or getattr(dev, "platform", None) != "tpu":
    return False, None, None
  gen = a2a_quant_pallas.tpu_generation_from_device_kind(str(getattr(dev, "device_kind", "") or ""))
  budget = a2a_quant_pallas.default_vmem_budget_bytes(gen) if gen is not None else None
  return True, budget, gen


def _quantized_ragged_all_to_all_vjp(
    x: jax.Array,
    output: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    axis_name: str,
    fwd_method: str,
    bwd_method: str,
    operand_rows: int,
    pack_scales: bool = False,
    use_pallas: bool | None = None,
    pallas_vmem_budget_bytes: int | None = None,
    sr_salt: int = 0,
    pallas_tpu_generation: int | None = None,
) -> jax.Array:
  """Backward-compatible 10-arg `custom_vjp` wrapper around `_ragged_all_to_all_vjp`."""
  routing = (input_offsets, send_sizes, output_offsets, recv_sizes)
  return _ragged_all_to_all_vjp(
      x,
      output,
      routing,
      routing,
      input_offsets,
      input_offsets,
      axis_name,
      fwd_method,
      bwd_method,
      operand_rows,
      False,
      "caller",
      "caller",
      pack_scales,
      False,
      tuple(x.shape[1:]),
      use_pallas,
      pallas_vmem_budget_bytes,
      sr_salt,
      pallas_tpu_generation,
  )


def _quantized_ragged_all_to_all(
    x: jax.Array,
    output: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    *,
    axis_name: str,
    fwd_method: str = "",
    bwd_method: str = "",
    rev_routing: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
    fwd_unwritten: Literal["caller", "none", "prefix", "segments"] = "caller",
    bwd_unwritten: Literal["caller", "none", "prefix", "segments"] = "caller",
    fwd_local_out_offsets: jax.Array | None = None,
    bwd_local_out_offsets: jax.Array | None = None,
    pack_scales: bool = False,
    out_3d: bool = False,
    use_pallas: bool | None = None,
    pallas_vmem_budget_bytes: int | None = None,
    sr_salt: int = 0,
    pallas_tpu_generation: int | None = None,
) -> jax.Array:
  """`jax.lax.ragged_all_to_all` with optional FP8 wire quantization, 3D tiling, and unwritten-row masking.

  Args:
    x, output, input_offsets, send_sizes, output_offsets, recv_sizes, axis_name: As in `jax.lax.ragged_all_to_all`.
      `output` gets no cotangent under the custom VJP.
    fwd_method: Quantization of the forward wire (`x`): '' or `<scaling>[,<arg>][@<format>]` (see
      `_parse_a2a_quant_method`); the format defaults to E4M3. With 'fixed,<bound>' the backward passes the cotangent
      through unmasked (a plain straight-through estimator): unlike qwix's `clip_gradient_to_calibration`, it does not
      zero the gradient of forward-saturated elements.
    bwd_method: Quantization of the backward wire (the cotangent of the result, sent back along the reversed routes):
      '' or `<scaling>[,<arg>][@<format>]` as for `fwd_method`; the format defaults to E5M2. With 'fixed,<bound>' the
      cotangent is clipped to [-bound, bound] (values beyond it saturate) and sent with the static scale bound / qmax.
    rev_routing: Optional precomputed `(input_offsets, send_sizes, output_offsets, recv_sizes)` for the reverse
      backward collective, avoiding backward `all_to_all` offset exchanges.
    fwd_unwritten: How unwritten forward receive rows are handled ('caller', 'none', 'prefix', or 'segments'). When
      'none', unwritten rows are uninitialized; when 'prefix', 'segments', or 'caller' (quantized), they are zero.
    bwd_unwritten: Same as `fwd_unwritten`, applied to the backward receive buffer.
    fwd_local_out_offsets: Per-source write offsets on this receiver, required when `fwd_unwritten='segments'`.
    bwd_local_out_offsets: Per-source write offsets on the backward receiver, required when `bwd_unwritten='segments'`.
    pack_scales: Whether to pack dynamic f32 scales with FP8 values into a single uint8 collective (see
      `_ra2a_maybe_quantized`).
    out_3d: When True on unquantized 3D-eligible wires, return the `(rows, emb // lanes, lanes)` collective buffer
      directly (preserved in backward if `x` is already rank-3).
    use_pallas: Optional override forwarded to `_ra2a_maybe_quantized`.
    pallas_vmem_budget_bytes: Optional double-buffered scoped VMEM tile budget override forwarded to
      `_ra2a_maybe_quantized`.
    sr_salt: Base integer salt forwarded to `_ra2a_maybe_quantized` (`sr_salt` forward, `sr_salt + 1` backward).
    pallas_tpu_generation: Optional integer TPU generation forwarded to `_ra2a_maybe_quantized`.

  Returns:
    The received rows in `x.dtype`.
  """
  if fwd_unwritten not in _RA2A_UNWRITTEN_MODES:
    raise ValueError(f"Unsupported fwd_unwritten: {fwd_unwritten!r}.")
  if bwd_unwritten not in _RA2A_UNWRITTEN_MODES:
    raise ValueError(f"Unsupported bwd_unwritten: {bwd_unwritten!r}.")
  if fwd_unwritten == "segments" and fwd_local_out_offsets is None:
    raise ValueError("fwd_unwritten='segments' requires fwd_local_out_offsets.")
  if bwd_unwritten == "segments" and bwd_local_out_offsets is None:
    raise ValueError("bwd_unwritten='segments' requires bwd_local_out_offsets.")

  if (out_3d or x.ndim == 3) and (fwd_method or bwd_method):
    raise ValueError(
        "out_3d and 3D operands in _quantized_ragged_all_to_all require " "unquantized forward and backward wires."
    )
  if (
      not fwd_method
      and not bwd_method
      and rev_routing is None
      and fwd_unwritten == "caller"
      and bwd_unwritten == "caller"
  ):
    return _ra2a_maybe_quantized(
        x,
        output,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        axis_name,
        spec=None,
        unwritten_mode="caller",
        out_3d=out_3d,
    )
  # Validate both methods at trace time, before the backward is ever traced.
  _parse_a2a_quant_method(fwd_method, jnp.float8_e4m3fn)
  _parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)
  routing = (input_offsets, send_sizes, output_offsets, recv_sizes)
  has_rev_routing = rev_routing is not None
  return _ragged_all_to_all_vjp(
      x,
      output,
      routing,
      rev_routing if has_rev_routing else routing,
      fwd_local_out_offsets if fwd_unwritten == "segments" else input_offsets,
      bwd_local_out_offsets if bwd_unwritten == "segments" else input_offsets,
      axis_name,
      fwd_method,
      bwd_method,
      x.shape[0],
      has_rev_routing,
      fwd_unwritten,
      bwd_unwritten,
      pack_scales,
      out_3d,
      tuple(x.shape[1:]),
      use_pallas,
      pallas_vmem_budget_bytes,
      sr_salt,
      pallas_tpu_generation,
  )


def scanned_qwag_weight_amax(
    routed_moe_params,
    dtype,
    granularity: str,
    layer_axis: int | tuple[int, ...] = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Per-layer `(wi_0, wi_1, wo)` QWAG amax of scanned RoutedMoE params, keeping `layer_axis` scan axis/axes."""

  def value(v):
    return v.get_value() if isinstance(v, nnx.Variable) else v

  def amax(*names):
    return quantizations.qwag_weight_amax(
        tuple(value(routed_moe_params[n]) for n in names), dtype, granularity, layer_axis
    )

  wo_amax = amax("wo")[0]
  if "wi" in routed_moe_params:  # prefuse_moe_weights: wi = [wi_0 | wi_1] along the output channel.
    wi_amax = amax("wi")[0]
    if granularity == "per_tensor":
      return wi_amax, wi_amax, wo_amax
    raw_axes = (layer_axis,) if isinstance(layer_axis, int) else tuple(layer_axis)
    layer_set = {a % wi_amax.ndim for a in raw_axes}
    n_axis = max(i for i in range(wi_amax.ndim) if i not in layer_set)
    n = wi_amax.shape[n_axis] // 2
    wi_0_amax = jax.lax.slice_in_dim(wi_amax, 0, n, axis=n_axis)
    wi_1_amax = jax.lax.slice_in_dim(wi_amax, n, wi_amax.shape[n_axis], axis=n_axis)
    return wi_0_amax, wi_1_amax, wo_amax
  return (*amax("wi_0", "wi_1"), wo_amax)


def _qwag_amax_pspec(amax: jax.Array, weight_pspec: P) -> P:
  """Partition spec of a QWAG amax: the weight's entry on each kept dim (size > 1), None on reduced dims."""
  entries = tuple(weight_pspec) + (None,) * (amax.ndim - len(weight_pspec))
  return P(*(entry if dim > 1 else None for entry, dim in zip(entries, amax.shape)))


# Per-layer and per-stack per-device gathered byte caps up to which a scanned kernel is hoisted out of the scan.
# Applies uniformly to all scanned kernels (including GateLogit and Attention.query): large projections such as
# Attention.query on 70B+ models exceed these caps and can use query_proj_kernel_gather_once instead so only one
# layer's gathered kernel is live at a time.
_GATHER_ONCE_MAX_LAYER_BYTES = 16 * 1024 * 1024
_GATHER_ONCE_MAX_STACK_BYTES = 512 * 1024 * 1024


def _is_small_scanned_kernel(module, metadata_axis_name: str = "layers", non_fsdp_shards: int = 1) -> bool:
  """Returns whether `module.kernel` is a scanned rank>=2 kernel within the per-layer and per-stack byte caps."""
  kernel = getattr(module, "kernel", None)
  if not isinstance(kernel, nnx.Param) or not hasattr(module, "kernel_axes"):
    return False
  val = kernel.get_value()
  if not hasattr(val, "ndim") or not hasattr(val, "dtype"):
    return False
  meta = kernel.get_metadata()
  names = next((meta[k] for k in ("out_sharding", "sharding_names", "sharding") if meta.get(k)), None)
  outer_axis = meta.get(nnx.PARTITION_NAME) or metadata_axis_name
  scan_axes = {outer_axis, metadata_axis_name, "local_layers"}
  if isinstance(names, tuple) and len(names) == val.ndim and any(n in scan_axes for n in names):
    scan_indices = [i for i, n in enumerate(names) if n in scan_axes]
    if val.ndim - len(scan_indices) < 2:
      return False
    layers = math.prod(val.shape[i] for i in scan_indices)
  else:
    if val.ndim < 3:
      return False
    scan_axis = meta.get("param_scan_axis", 0)
    if scan_axis >= val.ndim:
      return False
    layers = val.shape[scan_axis]
  if layers <= 0:
    return False
  shards = max(non_fsdp_shards, 1)
  layer_bytes = math.ceil((val.size // layers) * val.dtype.itemsize / shards)
  stack_bytes = math.ceil(val.size * val.dtype.itemsize / shards)
  return layer_bytes <= _GATHER_ONCE_MAX_LAYER_BYTES and stack_bytes <= _GATHER_ONCE_MAX_STACK_BYTES


def _param_path(path) -> tuple:
  """A params pytree path as the module path keys `nnx.iter_modules` yields, plus the param name.

  Drops the trailing `GetAttrKey("value")` of each Variable leaf.
  """
  keys = []
  for k in path:
    if isinstance(k, jax.tree_util.DictKey):
      keys.append(k.key)
    elif isinstance(k, jax.tree_util.SequenceKey):
      keys.append(k.idx)
  return tuple(keys)


def _resolve_raw_spec(logical_names, rules=None) -> P:
  """Resolves `logical_names` to a PartitionSpec before stripping size-1 mesh axes."""
  if not any(isinstance(name, CompoundLogicalAxis) for name in logical_names):
    return logical_to_spec(logical_names, rules=rules)
  groups = [tuple(name) if isinstance(name, CompoundLogicalAxis) else (name,) for name in logical_names]
  flat_spec = list(logical_to_spec(tuple(n for group in groups for n in group), rules=rules))
  grouped = []
  for group in groups:
    resolved, flat_spec = flat_spec[: len(group)], flat_spec[len(group) :]
    axes = [ax for item in resolved if item is not None for ax in ((item,) if isinstance(item, str) else item)]
    grouped.append(None if not axes else axes[0] if len(axes) == 1 else tuple(axes))
  return P(*grouped)


def _gathered_kernels(layers: nnx.Module, metadata_axis_name: str = "layers") -> dict:
  """{kernel path within a scanned layer stack: its module}, for small scanned kernels eligible for hoisting."""
  return {
      path + ("kernel",): module
      for path, module in nnx.iter_modules(layers)
      if _is_small_scanned_kernel(module, metadata_axis_name=metadata_axis_name)
  }


def _gathered_kernel_shardings(
    layers: nnx.Module, mesh: Mesh, rules=None, metadata_axis_name: str = "layers"
) -> dict[tuple, tuple[NamedSharding, NamedSharding]]:
  """{kernel path: (stacked_fsdp_gathered_sharding, per_layer_sharded_grad_sharding)} for hoisted kernels."""
  if rules is None:
    rules = get_logical_axis_rules()
  out = {}
  for path, module in nnx.iter_modules(layers):
    kernel_var = getattr(module, "kernel", None)
    if not isinstance(kernel_var, nnx.Param) or not hasattr(module, "kernel_axes"):
      continue
    val = kernel_var.get_value()
    if not hasattr(val, "ndim") or not hasattr(val, "dtype"):
      continue
    meta = kernel_var.get_metadata()
    names = next((meta[k] for k in ("out_sharding", "sharding_names", "sharding") if meta.get(k)), None)
    outer_axis = meta.get(nnx.PARTITION_NAME) or metadata_axis_name
    match_axis = outer_axis if (isinstance(names, tuple) and outer_axis in names) else metadata_axis_name
    if isinstance(names, tuple) and match_axis in names and len(names) == val.ndim:
      idx = names.index(match_axis)
      logical_axes = names[:idx] + names[idx + 1 :]
      layer_shape = val.shape[:idx] + val.shape[idx + 1 :]
    else:
      idx = meta.get("param_scan_axis", 0)
      if idx >= val.ndim:
        continue
      logical_axes = tuple(module.kernel_axes)
      layer_shape = val.shape[:idx] + val.shape[idx + 1 :]
    raw_spec = _resolve_raw_spec(logical_axes, rules=rules)
    layer_pspec = adjust_pspec_for_indivisible_shapes(remove_size_one_mesh_axis(raw_spec, mesh), layer_shape, mesh)
    layer_gathered_pspec = adjust_pspec_for_indivisible_shapes(
        remove_size_one_mesh_axis(remove_fsdp_from_partition_spec(raw_spec), mesh), layer_shape, mesh
    )
    if layer_gathered_pspec == layer_pspec:
      continue
    non_fsdp_shards = math.prod(mesh.shape.get(a, 1) for entry in layer_gathered_pspec for a in mesh_axes_for_dim(entry))
    if not _is_small_scanned_kernel(module, metadata_axis_name=metadata_axis_name, non_fsdp_shards=non_fsdp_shards):
      continue
    out[path + ("kernel",)] = (
        NamedSharding(mesh, P(None, *layer_gathered_pspec)),
        NamedSharding(mesh, layer_pspec),
    )
  return out


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _with_sharding_constraint_identity_bwd(x, sharding):
  """Constrains `x` to `sharding` in the forward pass with an identity backward."""
  return jax.lax.with_sharding_constraint(x, sharding)


def _with_sharding_constraint_identity_bwd_fwd(x, sharding):
  return jax.lax.with_sharding_constraint(x, sharding), None


def _with_sharding_constraint_identity_bwd_bwd(sharding, _, cotangent):
  del sharding
  return (cotangent,)


_with_sharding_constraint_identity_bwd.defvjp(
    _with_sharding_constraint_identity_bwd_fwd, _with_sharding_constraint_identity_bwd_bwd
)


def gather_scanned_kernels_once(layers: nnx.Module, params, mesh: Mesh, rules=None, metadata_axis_name: str = "layers"):
  """Gathers small FSDP-sharded kernels of a scanned layer stack once over FSDP, before the scan.

  Small FSDP-sharded kernels such as the MoE router (embed x num_experts, f32 under float32_gate_logits)
  would otherwise be all-gathered inside every scanned layer in both forward and backward. Hoisting them
  to their FSDP-stripped sharding (preserving tensor and other non-FSDP axes) issues one FSDP all-gather
  per stack before the scan. The outer constraint uses an identity custom-VJP backward because
  `reduce_scatter_gathered_grads` inside the scan already reduce-scatters each layer's cotangent back to
  its FSDP sharding (transposing a bare outer sharding constraint would emit a redundant full-size
  post-backward stacked gradient all-gather). `params` has the outer scan axis leading (axis 0).
  """
  shardings = _gathered_kernel_shardings(layers, mesh, rules=rules, metadata_axis_name=metadata_axis_name)
  if not shardings:
    return params

  def hoist_fsdp(path, x):
    keys = _param_path(path)
    if keys not in shardings:
      return x
    return _with_sharding_constraint_identity_bwd(x, shardings[keys][0])

  return jax.tree_util.tree_map_with_path(hoist_fsdp, params)


def gathered_kernel_grad_shardings(layers: nnx.Module, mesh: Mesh, rules, metadata_axis_name: str = "layers") -> dict:
  """{kernel path within one layer: the kernel's own sharding} for the kernels `gather_scanned_kernels_once` gathers."""
  return {
      path: grad_sharding
      for path, (_, grad_sharding) in _gathered_kernel_shardings(
          layers, mesh, rules=rules, metadata_axis_name=metadata_axis_name
      ).items()
  }


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _identity_with_grad_sharding(x, sharding):
  """The identity on `x`; its cotangent is constrained to `sharding`."""
  return x


def _identity_with_grad_sharding_fwd(x, sharding):
  del sharding
  return x, None


def _identity_with_grad_sharding_bwd(sharding, _, cotangent):
  return (jax.lax.with_sharding_constraint(cotangent, sharding),)


_identity_with_grad_sharding.defvjp(_identity_with_grad_sharding_fwd, _identity_with_grad_sharding_bwd)


def reduce_scatter_gathered_grads(params, shardings: dict):
  """Identity on one layer's params whose backward puts the gathered kernels' gradients back on their sharding.

  A layer handed a slice of a replicated kernel otherwise gets a replicated gradient: an all-reduce per
  layer, stacked at full size across the scan. Constraining it to the kernel's own sharding makes it a
  reduce-scatter into a stacked shard, as when the layer gathered the kernel itself.
  """

  def apply(path, x):
    keys = _param_path(path)
    return _identity_with_grad_sharding(x, shardings[keys]) if keys in shardings else x

  return jax.tree_util.tree_map_with_path(apply, params)


_BATCH_SPLIT_SC_WARNED: set[tuple[int, int]] = set()


def batch_split_ep_sparse_core_id(config, mesh) -> int | None:
  """Returns the SparseCore that batch-split EP dispatch/combine collectives are pinned to, or None.

  FSDP prefetch pins its weight all-gathers and deferred gradient reduce-scatters to the SparseCore
  returned by `fsdp_prefetch._default_sparse_core_id` (SC1 on chips with two SparseCores, None on
  others). Batch-split EP token collectives must use the *other* SparseCore so the two in-order queues
  never serialize behind each other:

  * Chips without two SparseCores (e.g. v5e, v5p, v6e): never pin (returns None), so no invalid
    `core_ids` are emitted.
  * `batch_split_ep_sparse_core_id == -1` (default): the SparseCore not used by FSDP prefetch (SC0).
  * `batch_split_ep_sparse_core_id in (0, 1)`: that SparseCore. A warning is logged once if it is the
    same queue FSDP prefetch uses.
  """
  fsdp_core_id = fsdp_prefetch._default_sparse_core_id(mesh)  # pylint: disable=protected-access
  if fsdp_core_id is None:
    return None
  requested = int(getattr(config, "batch_split_ep_sparse_core_id", -1))
  if requested < 0:
    return 1 - fsdp_core_id
  if requested == fsdp_core_id and getattr(config, "prefetch_fsdp_weights", False):
    key = (requested, fsdp_core_id)
    if key not in _BATCH_SPLIT_SC_WARNED:
      _BATCH_SPLIT_SC_WARNED.add(key)
      max_logging.warning(
          f"batch_split_ep_sparse_core_id={requested} pins batch-split EP collectives to the same SparseCore "
          f"queue as FSDP prefetch (SC{fsdp_core_id}); they will serialize. Use -1 (auto) to place them on "
          f"SC{1 - fsdp_core_id}."
      )
  return requested


def _on_sparse_core_ep(fn, x: jax.Array, *, mesh: jax.sharding.Mesh, core_id: int | None):
  """Runs batch-split EP collective `fn(x)` on SparseCore `core_id` on TPU (None: unpinned).

  Every EP collective of the batch-split schedule is pinned, including narrow routing tensors (top-k weights and
  ids, densities, scales): left unpinned, XLA's collective offload may place them on the other SparseCore's queue
  (the one FSDP prefetch uses), which serializes the two streams. Narrow tensors pay SparseCore 128-lane padding,
  which is negligible next to the token all-gathers.
  """
  if core_id is None or mesh.devices.flat[0].platform != "tpu":
    return fn(x)
  if x.ndim < 2:
    return fn(x)
  return compute_on(
      compute_type="tpu_sparsecore",
      out_memory_spaces=jax.memory.Space.Device,
      compiler_options={"sparse_core_config": {"core_ids": [core_id]}},
  )(fn)(x)


def _apply_wgrad_accum_hook(rhs_out, orig_shape, orig_dtype):
  """Zero-valued custom-VJP hook that routes an incoming wgrad cotangent into `tgmm_v2` `partial_sum`."""
  is_qa = isinstance(rhs_out, qpl.QArray)
  rhs_shape = rhs_out.qvalue.shape if is_qa else rhs_out.shape
  qtype = rhs_out.qtype if is_qa else None

  @jax.custom_vjp
  def _hook(rhs):
    val = rhs.qvalue if isinstance(rhs, qpl.QArray) else rhs
    return jnp.zeros(orig_shape, dtype=orig_dtype) * jnp.sum(val[:0]).astype(orig_dtype)

  def _hook_fwd(rhs):
    if is_qa:
      res = (
          jnp.zeros_like(rhs.scale),
          jnp.zeros_like(rhs.zero_point) if rhs.zero_point is not None else None,
      )
    else:
      res = ()
    return jnp.zeros(orig_shape, dtype=orig_dtype), res

  def _hook_bwd(res, g):
    g_3d = jnp.reshape(g, rhs_shape).astype(orig_dtype)
    if is_qa:
      z_scale, z_zp = res
      return (qpl.QArray(qvalue=g_3d, scale=z_scale, zero_point=z_zp, qtype=qtype),)
    return (g_3d,)

  _hook.defvjp(_hook_fwd, _hook_bwd)
  return _hook(rhs_out)


def _ep_all_gather_sc(
    x: jax.Array,
    axis_name: str | tuple[str, ...],
    *,
    mesh: jax.sharding.Mesh,
    core_id: int | None,
    axis: int = 0,
    tiled: bool = True,
) -> jax.Array:
  """EP all-gather pinned to SparseCore `core_id` on TPU."""
  return _on_sparse_core_ep(
      lambda z: jax.lax.all_gather(z, axis_name=axis_name, axis=axis, tiled=tiled),
      x,
      mesh=mesh,
      core_id=core_id,
  )


def _ep_reduce_scatter_sc(
    x: jax.Array,
    axis_name: str | tuple[str, ...],
    *,
    mesh: jax.sharding.Mesh,
    core_id: int | None,
    scatter_dimension: int = 0,
    tiled: bool = True,
) -> jax.Array:
  """EP psum_scatter pinned to SparseCore `core_id` on TPU."""
  return _on_sparse_core_ep(
      lambda z: jax.lax.psum_scatter(z, axis_name=axis_name, scatter_dimension=scatter_dimension, tiled=tiled),
      x,
      mesh=mesh,
      core_id=core_id,
  )


def _ep_combine_bwd_all_gather_sc(
    g: jax.Array,
    axis_name: str | tuple[str, ...],
    *,
    mesh: jax.sharding.Mesh,
    core_id: int | None,
    scatter_dimension: int = 0,
    tiled: bool = True,
    bwd_method: str = "",
    defer_dequant: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Backward of EP combine (`psum_scatter` -> optional quantized `all_gather` on SC).

  Same wire format as `_all_gather_quantized_payload` (the unsplit combine backward): `bwd_method` is parsed by
  `_parse_a2a_quant_method` (`'rowwise'` or `'fixed,<b>'`, optional `@e4m3`/`@e5m2` suffix, default E5M2), and the
  trailing `g.ndim - 2` axes are one token's features.
  """
  spec = _parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)
  if spec is None:
    return _ep_all_gather_sc(g, axis_name, mesh=mesh, core_id=core_id, axis=scatter_dimension, tiled=tiled)
  if spec.scaling not in ("rowwise", "fixed") or spec.stochastic_rounding:
    raise ValueError(
        f"Unsupported method: {bwd_method!r}. Supported: '', 'rowwise[@e4m3|@e5m2]', 'fixed,<bound>[@e4m3|@e5m2]'."
    )
  num_feature_axes = g.ndim - 2
  static = spec.scaling == "fixed"
  token_axes = tuple(range(g.ndim - num_feature_axes))
  if not static and scatter_dimension % g.ndim not in token_axes:
    raise ValueError(f"'rowwise' requires gathering along a token axis, got axis={scatter_dimension}.")
  g_f32 = g.astype(jnp.float32)
  if static:
    g_q = qpl.quantize(g_f32, qtype=spec.qtype, channelwise_axes=(), calibration_method=f"fixed,{spec.bound}")
    scale = g_q.scale
  else:
    g_q = qpl.quantize(g_f32, qtype=spec.qtype, channelwise_axes=token_axes, calibration_method="absmax")
    if scatter_dimension == 0 and g_q.scale.ndim >= 2:
      scale_2d = g_q.scale.reshape(g_q.scale.shape[0], -1)
      gathered_scale = _ep_all_gather_sc(scale_2d, axis_name, mesh=mesh, core_id=core_id, axis=0, tiled=tiled)
      scale = gathered_scale.reshape(*gathered_scale.shape[:-1], *g_q.scale.shape[1:])
    else:
      scale = _ep_all_gather_sc(g_q.scale, axis_name, mesh=mesh, core_id=core_id, axis=scatter_dimension, tiled=tiled)
  gathered_qvals = _ep_all_gather_sc(
      g_q.qvalue, axis_name, mesh=mesh, core_id=core_id, axis=scatter_dimension, tiled=tiled
  )
  if defer_dequant:
    scale_out = jnp.asarray(scale, dtype=jnp.float32).reshape(()) if static else scale
    return gathered_qvals, scale_out
  return (gathered_qvals.astype(jnp.float32) * scale).astype(g.dtype)


class RoutedMoE(nnx.Module):
  """Implements a routed MoE block."""

  @property
  def num_experts(self) -> int:
    # Keep live-config fallback when un-overridden (e.g., tests mutating layer.config.num_experts).
    return self._num_experts_override if self._num_experts_override is not None else self.config.num_experts

  @num_experts.setter
  def num_experts(self, value: Optional[int]) -> None:
    self._num_experts_override = value

  @property
  def num_experts_per_tok(self) -> int:
    return (
        self._num_experts_per_tok_override
        if self._num_experts_per_tok_override is not None
        else self.config.num_experts_per_tok
    )

  @num_experts_per_tok.setter
  def num_experts_per_tok(self, value: Optional[int]) -> None:
    self._num_experts_per_tok_override = value

  def required_ragged_buffer_factor(
      self, group_sizes, bsz_times_seq_len, num_ep, expert_shard_id, local_num_experts=None
  ):
    """log_required_ragged_buffer_factor probe: the smallest ragged_buffer_factor that would not have dropped tokens.

    group_sizes are the global per-expert token counts of the (EP-gathered) batch, as ring_ragged_sort and
    ra2a_and_route compute them before buffer truncation. The per-shard buffer is int(balanced_size * factor) rows, so
    a shard drops tokens iff sum(local group sizes) > balanced_size * factor. The result is max over all devices of
    sum(local group sizes) / balanced_size: one float32 scalar max all-reduce over the mesh axes (no other change).
    On the ragged all-to-all path, only `num_ep > 1` with `is_batch_sharded_by_expert` allocates a
    `ragged_buffer_factor`-sized receive buffer (`get_ragged_buffer_size`); when `num_ep == 1` or batch is unsharded
    over `expert`, no buffer can truncate and `ra2a_and_route` leaves `required_rbf = None`.
    """
    if local_num_experts is None:
      num_experts = getattr(self, "num_experts", self.config.num_experts)
      local_num_experts = num_experts // num_ep
    local_group_sizes = jax.lax.dynamic_slice_in_dim(
        group_sizes, expert_shard_id * local_num_experts, local_num_experts, axis=0
    )
    balanced_size = (bsz_times_seq_len // num_ep) * self.num_experts_per_tok
    required = jnp.sum(local_group_sizes).astype(jnp.float32) / jnp.float32(balanced_size)
    if self.mesh is not None and self.mesh.axis_names:
      required = jax.lax.pmax(required, tuple(self.mesh.axis_names))
    return required

  def __init__(
      self,
      config: ctypes.Config,
      num_experts: Optional[int],
      num_experts_per_tok: Optional[int],
      mesh: jax.sharding.Mesh,
      kernel_init: NdInitializer | BatchedNdInitializer,
      kernel_axes: Tuple[Optional[str], ...],
      rngs: nnx.Rngs,
      intermediate_dim: int = 2048,
      weight_dtype: ctypes.DType = jnp.float32,
      dtype: ctypes.DType = jnp.float32,
      quant: Optional[quantizations.AqtQuantization] = None,
      is_hash_routing: bool = False,
      use_bias_vl: bool = False,
      force_dropless: bool = False,
      weight_quant: Optional[quantizations.WeightQuantConfig] = None,
  ):
    """Initializes the RoutedMoE module.

    Attributes:
      config: The main config setting.
      num_experts: Number of experts.
      num_experts_per_tok: Number of experts for each token.
      mesh: Mesh, device mesh.
      kernel_init: The initializer function for the kernel weight matrix.
      kernel_axes: A tuple of logical axis names for partitioning the kernel.
      rngs: An `nnx.Rngs` object used for initializing parameters.
      intermediate_dim: Intermediate dimension of MoE.
      weight_dtype: The data type of the kernel weights.
      dtype: The data type for the computation.
      quant: The quantization configuration. If None, no quantization is applied.
      is_hash_routing: Whether this layer uses deterministic hash routing instead of top-K routing.
      weight_quant: Optional WeightQuantConfig decoupling weight quantization settings.
    """
    if ctypes.moe_dtype_is(config, "moe_quant_dtype", "fp4"):
      weight_dtype = jnp.float4_e2m1fn
    elif config and config.fp8_moe:
      weight_dtype = jnp.float8_e4m3fn
    elif weight_quant is not None:
      weight_dtype = weight_quant.weight_dtype
    elif ctypes.is_module_unquantized(config, "routed_experts"):
      weight_dtype = ctypes.get_weight_dtype(config, "routed_experts")
      quant = ctypes.get_quant(config, "routed_experts", quant)
    if isinstance(quant, quantizations.ServeFp8WeightQuantization) and quant.fake_quant:
      # fp8_dense_fake_quant only covers non-MoE DenseGeneral layers; routed experts use moe_fake_quant_dtype.
      quant = None

    self.config = config
    self.force_dropless = force_dropless
    self._num_experts_override = (
        None if (num_experts is None or num_experts == getattr(config, "num_experts", None)) else num_experts
    )
    self._num_experts_per_tok_override = (
        None
        if (num_experts_per_tok is None or num_experts_per_tok == getattr(config, "num_experts_per_tok", None))
        else num_experts_per_tok
    )
    self.mesh = mesh
    self.kernel_init = kernel_init
    self.kernel_axes = kernel_axes
    self.intermediate_dim = intermediate_dim
    self.weight_dtype = weight_dtype
    self.dtype = dtype
    self.quant = quant
    self.rngs = rngs
    self.is_hash_routing = is_hash_routing
    if config.te_moe_block and config.use_random_routing:
      if is_hash_routing:
        raise ValueError("Fixed random routing requires TE MoE with ordinary top-k routing.")
      if config.load_balance_loss_weight != 0 or config.routed_bias_update_rate != 0 or config.routed_bias:
        raise ValueError("Fixed random routing requires auxiliary routing loss and expert bias to be disabled.")
    # Layer initialization splits these keys before stacking the layer state.
    # Keep a fixed key across microbatches, steps, and backward rematerialization.
    self.fixed_routing_key = (
        nnx.Variable(jax.random.fold_in(rngs.params.key[...], ROUTING_RNG_TAG))
        if config.te_moe_block and config.use_random_routing
        else None
    )
    self.use_bias_vl = use_bias_vl
    if self.use_bias_vl and self.is_hash_routing:
      raise ValueError("RoutedMoE use_bias_vl=True is incompatible with is_hash_routing=True.")
    self.weight_quant = weight_quant

    # DeepSeek V4 Hash Routing
    if self.is_hash_routing:
      # Token-ID to Expert-ID lookup table for static routing
      # Must be stored as float32 because MaxText passes the entire variable tree
      # through jax.value_and_grad, which strictly requires all leaves to be inexact types
      # (even if they receive no gradients). We cast to int32 dynamically during routing.
      self.tid2eid = Tid2EidVar(
          init_tid2eid(self.rngs.params(), self.config.vocab_size, self.num_experts, self.num_experts_per_tok),
          out_sharding=None,  # Replicated across shards for local lookup
      )
    else:
      self.tid2eid = None

    self.moe_expert_input_dim = (
        self.config.emb_dim if self.config.moe_expert_input_dim <= 0 else self.config.moe_expert_input_dim
    )

    if self.config.custom_mesh_and_rule == ctypes.CustomRule.EXPERT_ON_FSDP_EP:
      if any(
          (
              self.config.shard_exp_on_fsdp,
              self.config.use_2d_fsdp_sharding,
              self.config.use_batch_split_schedule,
              self.config.moe_flat_fsdp_weights,
          )
      ):
        raise ValueError(
            "expert-on-fsdp-ep requires the standard unflattened expert weight axes; "
            "disable shard_exp_on_fsdp, use_2d_fsdp_sharding, use_batch_split_schedule, and moe_flat_fsdp_weights."
        )

    # tp-as-ep: the tensor axis acts as additional expert parallelism inside the routed MoE.
    self._tp_as_ep = self.config.custom_mesh_and_rule == ctypes.CustomRule.TP_AS_EP
    self.moe_ring_pipeline_mode: str | None = None

    if self.config.shard_exp_on_fsdp:
      # special sharding for dsv3
      self.wi_kernel_axes = ("embed_moe", None, "mlp_moe")
      self.wo_kernel_axes = ("embed_moe", "mlp_moe", None)
    elif self.config.use_2d_fsdp_sharding:
      self.wi_kernel_axes = ("embed_moe", "mlp_moe", None)
      self.wo_kernel_axes = ("embed_moe", "mlp_moe", None)
    elif self.config.use_batch_split_schedule:
      self.wi_kernel_axes, self.wo_kernel_axes = get_batchsplit_init_kernel_axes()
    else:
      self.wi_kernel_axes = ("exp", "embed_moe", "mlp_moe")
      # wo is [experts, mlp, embed]. With moe_wo_fsdp_on_mlp=True under mesh rules that define
      # `mlp_moe_out`/`embed_moe_out` (cp-as-ep, cp-as-ep-dense-*), shard its mlp dim over FSDP instead of its embed
      # dim, so its gradient reduce-scatter scatters a middle dimension like wi's instead of transposing to
      # [embed, experts * mlp] and scattering on its major dimension.
      if getattr(self.config, "moe_wo_fsdp_on_mlp", False) and {"mlp_moe_out", "embed_moe_out"} <= {
          rule[0] for rule in (getattr(self.config, "logical_axis_rules", None) or ()) if rule
      }:
        self.wo_kernel_axes = ("exp", "mlp_moe_out", "embed_moe_out")
        if self.mesh is not None and not self.config.moe_flat_fsdp_weights:
          wo_spec = logical_to_mesh_axes(self.wo_kernel_axes, self.mesh, rules=self.config.logical_axis_rules)
          for dim_name, dim_val, spec_entry in (
              ("moe_mlp_dim", self.intermediate_dim, wo_spec[1]),
              ("moe_expert_input_dim", self.moe_expert_input_dim, wo_spec[2]),
          ):
            shards = math.prod(self.mesh.shape.get(ax, 1) for ax in mesh_axes_for_dim(spec_entry))
            if dim_val % shards != 0:
              raise ValueError(
                  f"moe_wo_fsdp_on_mlp=True requires {dim_name} ({dim_val}) to be divisible by its mesh shard"
                  f" count ({shards} on {spec_entry!r})."
              )
      else:
        self.wo_kernel_axes = ("exp", "mlp_moe", "embed_moe")
      if self.config.moe_flat_fsdp_weights:
        # Flat layout: wi [E * embed, mlp], wo [E * mlp, embed]; dim 0 is sharded over (expert, fsdp) via the
        # compound logical axis ("exp", "embed_moe") so every FSDP shard is a contiguous tile-aligned row block
        # and the FSDP-gathered weight is a free bitcast of the [E_local, rows, cols] operand the gmm kernels pin.
        # wo's rows are mlp but reuse the "embed_moe" logical name to get the same (expert, fsdp) dim-0 sharding.
        self.wi_kernel_axes = (CompoundLogicalAxis(("exp", "embed_moe")), "mlp_moe")
        self.wo_kernel_axes = (CompoundLogicalAxis(("exp", "embed_moe")), None)

    if self.config.attention in ("vllm_rpa", "vllm_batched_rpa"):
      # vLLM uses 'model' as the tensor parallelism axis name
      self._tensor_parallelism_name = ("model", "attn_dp")
    else:
      self._tensor_parallelism_name = "tensor"

    if self.config.attention in ("vllm_rpa", "vllm_batched_rpa"):
      expert_axes = ["attn_dp_expert", "expert"]
      if self.mesh is not None and "dcp" in self.mesh.shape and self.mesh.shape["dcp"] > 1:
        expert_axes.append("dcp")
      self._expert_parallelism_name = tuple(expert_axes)
    elif self.config.custom_mesh_and_rule in (
        ctypes.CustomRule.CP_AS_EP,
        ctypes.CustomRule.CP_AS_EP_DUALCORE,
        ctypes.CustomRule.CP_AS_EP_DENSE_NO_CP,
        ctypes.CustomRule.CP_AS_EP_DENSE_FSDP,
    ):
      # when custom mesh and rule is cp-as-ep (or a variant of it), context axis is same with expert in MoE component
      self._expert_parallelism_name = ("context", "expert")
    elif self._tp_as_ep:
      # when custom mesh and rule is tp-as-ep, tensor axis is same with expert in MoE component.
      self._expert_parallelism_name = ("expert", "tensor")
    elif (
        self.mesh is not None
        and not (
            self.config.use_batch_split_schedule or self.config.shard_exp_on_fsdp or self.config.use_2d_fsdp_sharding
        )
        and getattr(self.config, "enable_batch_split", False)
    ):
      exp_rules = get_logical_axis_rules() or getattr(self.config, "logical_axis_rules", ())
      exp_spec = logical_to_mesh_axes(("exp",), mesh=self.mesh, rules=exp_rules)[0]
      if isinstance(exp_spec, (tuple, list)):
        ep_axes = tuple(a for a in exp_spec if a not in ("fsdp", "fsdp_transpose"))
      elif isinstance(exp_spec, str) and exp_spec not in ("fsdp", "fsdp_transpose"):
        ep_axes = (exp_spec,)
      else:
        ep_axes = ()
      if len(ep_axes) > 1:
        self._expert_parallelism_name = ep_axes
      elif len(ep_axes) == 1:
        self._expert_parallelism_name = ep_axes[0]
      else:
        self._expert_parallelism_name = "expert"
    else:
      self._expert_parallelism_name = "expert"

    # TE v1 grouped GEMM stream-syncs a D2H copy inside shard_map, which deadlocks with several local devices.
    # TE v2 is device-side and allowed with multiple local GPUs for unquantized bfloat16 on SM90-SM110.
    if self.config.use_te_grouped_gemm and self.mesh is not None:
      effective_dtype = maxtext_types.te_grouped_gemm_compute_dtype(self.weight_dtype, self.dtype)
      if len(self.mesh.local_devices) > 1:
        if maxtext_types.is_te_grouped_gemm_v2_supported(effective_dtype):
          maxtext_types.validate_te_grouped_gemm_v2_runtime()
        else:
          raise ValueError(
              "use_te_grouped_gemm=True requires one local device per process "
              f"(got {len(self.mesh.local_devices)} local devices in the mesh) unless TransformerEngine v2 "
              "grouped GEMM is available (unquantized bfloat16 on SM90-SM110 GPUs with cuBLAS 13.3+, "
              f"or 13.4+ on SM90; got effective compute dtype {effective_dtype}). "
              "Launch with one GPU per rank (e.g. tools/orchestration/gpu_per_device_run.sh)."
          )
      elif any(d.platform == "gpu" for d in self.mesh.local_devices):
        if maxtext_types.is_te_grouped_gemm_v2_supported(effective_dtype):
          maxtext_types.validate_te_grouped_gemm_v2_runtime()

    if isinstance(self.quant, (quantizations.Fp8Quantization, quantizations.NANOOFp8Quantization)):
      einsum_names = [WI_0, WI_1, WO]
      if self.config.capacity_factor > 0:
        einsum_names += [DISPATCH, COMBINE]
      self.quant_einsums = nnx.Dict(
          {name: quantizations.create_fp8_einsum(self.quant, self.dtype, self.rngs) for name in einsum_names}
      )
    else:
      self.quant_einsums = None

    gate_weight_dtype = ctypes.get_weight_dtype(self.config, "gate")
    self.use_gate_bias = self.config.routed_bias and not self.is_hash_routing
    # The router may read a different (wider) input than the experts, e.g. Kimi-K3's latent MoE routes on the
    # full hidden state but runs the experts on a down-projected latent; that input arrives as `gate_inputs`.
    router_input_dim = getattr(self.config, "moe_router_input_dim", -1)
    self.moe_router_input_dim = self.moe_expert_input_dim if router_input_dim <= 0 else router_input_dim
    gate_dtype = _resolve_gate_logit_dtype(self.dtype, self.config.float32_gate_logits)
    gate_matmul_precision = getattr(self.config, "gate_matmul_precision", "") or self.config.matmul_precision
    self.gate = GateLogit(
        in_features_shape=self.moe_router_input_dim,
        out_features_shape=self.num_experts,
        mesh=self.mesh,
        model_name=self.config.model_name,
        dtype=gate_dtype,
        weight_dtype=gate_weight_dtype,
        quant=ctypes.get_quant(self.config, "gate", self.quant),
        kernel_init=self.kernel_init,
        kernel_axes=self.kernel_axes,
        use_bias=self.use_gate_bias,
        bias_dtype=jnp.float32 if self.config.float32_gate_logits else gate_weight_dtype,
        use_bias_vl=self.use_bias_vl,
        # tpu-inference applies the score function in the fused_moe_gmm kernel,
        # so we don't apply it here to avoid redundant computation.
        # See https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/layers/common/fused_moe_gmm.py#L58.
        score_func="" if self.config.attention in ("vllm_rpa", "vllm_batched_rpa") else self.config.routed_score_func,
        matmul_precision=gate_matmul_precision,
        shard_mode=config.shard_mode,
        decoder_block=self.config.decoder_block,
        rngs=self.rngs,
        enable_batch_split=getattr(self.config, "enable_batch_split", False),
    )
    rule = qpl.get_current_rule("gmm")
    sparsity_rule = None
    if rule is not None:
      if not isinstance(rule, qwix.QtRule):
        raise ValueError("Expect a QtRule for quantized training.")
      if rule.additional_qt_config and "sparsity_rule" in rule.additional_qt_config:
        q_s_rule = rule.additional_qt_config["sparsity_rule"]
        if q_s_rule and q_s_rule.weight_sparsity_n and q_s_rule.weight_sparsity_m:
          sparsity_rule = q_s_rule

    if sparsity_rule is not None:
      self.wi_0_sparsity_module = sparsity_module.SparsityModule(
          shape=(self.num_experts, self.config.emb_dim, self.intermediate_dim),
          sharding_axes=self.wi_kernel_axes,
          sparsity_rule=sparsity_rule,
      )
      self.wi_1_sparsity_module = sparsity_module.SparsityModule(
          shape=(self.num_experts, self.config.emb_dim, self.intermediate_dim),
          sharding_axes=self.wi_kernel_axes,
          sparsity_rule=sparsity_rule,
      )
      self.wo_sparsity_module = sparsity_module.SparsityModule(
          shape=(self.num_experts, self.intermediate_dim, self.config.emb_dim),
          sharding_axes=self.wo_kernel_axes,
          sparsity_rule=sparsity_rule,
      )
    else:
      self.wi_0_sparsity_module = None
      self.wi_1_sparsity_module = None
      self.wo_sparsity_module = None

    # pylint: disable=protected-access
    self.activation_fn = linears._convert_to_activation_function(self.config.mlp_activations[0])
    # Activation on the second (`wi_1`, "up") branch. Every existing config uses "linear" here (or omits it);
    # Kimi-K3 uses SiTU on both branches: situ_gate(wi_0 x) * situ_linear(wi_1 x).
    self.up_activation_name = self.config.mlp_activations[1] if len(self.config.mlp_activations) > 1 else "linear"
    self.up_activation_fn = linears._convert_to_activation_function(self.up_activation_name)
    self.is_situ_glu = (self.config.mlp_activations[0], self.up_activation_name) == ("situ_gate", "situ_linear")
    if self.up_activation_name != "linear" and (
        self.config.te_moe_block or self.config.attention in ("vllm_rpa", "vllm_batched_rpa")
    ):
      raise ValueError(
          f"mlp_activations[1]={self.up_activation_name!r} is not supported by the fused MoE kernels"
          " (te_moe_block / vllm_rpa), which only apply mlp_activations[0]."
      )
    if self.up_activation_name != "linear" and (
        self.config.decoder_block == ctypes.DecoderBlockType.GPT_OSS or self.config.mlp_activations_limit > 0.0
    ):
      raise ValueError(
          f"mlp_activations[1]={self.up_activation_name!r} is not supported with the GPT-OSS or clipped-SwiGLU"
          " (mlp_activations_limit > 0) expert activations, which ignore mlp_activations[1]."
      )

    # Kernels are `[experts, input, output]`. `experts` is marked as a batch
    # axis to exclude it from initializer scale calculation.
    kernel_batch_axis = 0
    kernel_in_axis = 1
    kernel_out_axis = 2
    # Pad the MoE input weight kernels for GMM_v2 execution when configured.
    moe_intermediate_dim = (
        self.config.padded_base_moe_mlp_dim if self.config.padded_base_moe_mlp_dim is not None else self.intermediate_dim
    )

    if quantizations.in_serve_mode(self.quant):
      # During aqt serve mode we omit kernel weights from the module so they are
      # not in nnx.state; they are retrieved from the 'aqt' collection and dummy
      # zeros are materialized locally in __call__ (matching DenseGeneral).
      pass
    elif self.config.prefuse_moe_weights:
      self.wi = nnx.Param(
          call_nd_initializer(
              self.kernel_init,
              self.rngs.params(),
              (num_experts, self.moe_expert_input_dim, moe_intermediate_dim * 2),
              weight_dtype,
              kernel_in_axis,
              kernel_out_axis,
              batch_axis=kernel_batch_axis,
          ),
          out_sharding=self.wi_kernel_axes,
      )
      self.wo = nnx.Param(
          call_nd_initializer(
              self.kernel_init,
              self.rngs.params(),
              (
                  self.num_experts,
                  moe_intermediate_dim,
                  self.moe_expert_input_dim,
              ),
              self.weight_dtype,
              kernel_in_axis,
              kernel_out_axis,
              batch_axis=kernel_batch_axis,
          ),
          out_sharding=self.wo_kernel_axes,
      )
    else:

      def _init_expert_kernel(shape, dtype):
        # Always init in 3D [E, rows, cols] so the fan-in/out (and RNG draw) match the 3D layout, then view it
        # as the flat [E * rows, cols] matrix under moe_flat_fsdp_weights (see wi_kernel_axes above).
        kernel = call_nd_initializer(
            self.kernel_init,
            self.rngs.params(),
            shape,
            dtype,
            kernel_in_axis,
            kernel_out_axis,
            batch_axis=kernel_batch_axis,
        )
        if self.config.moe_flat_fsdp_weights:
          kernel = kernel.reshape(shape[0] * shape[1], shape[2])
        return kernel

      if getattr(self.config, "moe_use_fused_gmm3d", False):
        # moe_use_fused_gmm3d: one flat fused gate parameter wi [E * emb, 2 * mlp] = concat(wi_0, wi_1, -1), the
        # layout the fused gate GMM consumes (silu(x @ wi[:, :mlp]) * (x @ wi[:, mlp:])). Each half is drawn like
        # the unfused wi_0 / wi_1 (same fan-in/out and RNG order), so a from-scratch init matches the unfused
        # model up to the concatenation. Checkpoints with wi_0 / wi_1 need a one-off concat to load.
        wi_shape = (num_experts, self.moe_expert_input_dim, moe_intermediate_dim)
        wi_0 = call_nd_initializer(
            self.kernel_init,
            self.rngs.params(),
            wi_shape,
            weight_dtype,
            kernel_in_axis,
            kernel_out_axis,
            batch_axis=kernel_batch_axis,
        )
        wi_1 = call_nd_initializer(
            self.kernel_init,
            self.rngs.params(),
            wi_shape,
            weight_dtype,
            kernel_in_axis,
            kernel_out_axis,
            batch_axis=kernel_batch_axis,
        )
        wi_fused = jnp.concatenate([wi_0, wi_1], axis=-1).reshape(
            num_experts * self.moe_expert_input_dim, 2 * moe_intermediate_dim
        )
        self.wi = nnx.Param(wi_fused, out_sharding=self.wi_kernel_axes)
        self.wi_0 = None
        self.wi_1 = None
      else:
        self.wi_0 = nnx.Param(
            _init_expert_kernel((num_experts, self.moe_expert_input_dim, moe_intermediate_dim), weight_dtype),
            out_sharding=self.wi_kernel_axes,
        )
        self.wi_1 = nnx.Param(
            _init_expert_kernel((num_experts, self.moe_expert_input_dim, moe_intermediate_dim), weight_dtype),
            out_sharding=self.wi_kernel_axes,
        )
      self.wo = nnx.Param(
          _init_expert_kernel((self.num_experts, moe_intermediate_dim, self.moe_expert_input_dim), self.weight_dtype),
          out_sharding=self.wo_kernel_axes,
      )

    if self.config.mlp_bias:
      # vLLM's rules map "activation_mlp" onto mesh axes that "exp" already takes, which makes no valid
      # NamedSharding; there "activation_mlp_moe" shards the bias like the expert kernels' MLP dim.
      is_vllm = self.config.attention in ("vllm_rpa", "vllm_batched_rpa")
      wi_bias_axes = ("exp", "activation_mlp_moe" if is_vllm else "activation_mlp")
      wo_bias_axes = ("exp", "activation_embed")
      wi_bias_shape = (self.num_experts, self.intermediate_dim)
      wo_bias_shape = (self.num_experts, self.moe_expert_input_dim)
      self.wi_0_bias = nnx.Param(
          default_bias_init(self.rngs.params(), wi_bias_shape, self.weight_dtype),
          out_sharding=wi_bias_axes,
      )
      self.wi_1_bias = nnx.Param(
          default_bias_init(self.rngs.params(), wi_bias_shape, self.weight_dtype),
          out_sharding=wi_bias_axes,
      )
      self.wo_bias = nnx.Param(
          default_bias_init(self.rngs.params(), wo_bias_shape, self.weight_dtype),
          out_sharding=wo_bias_axes,
      )
    else:
      self.wi_0_bias = None
      self.wi_1_bias = None
      self.wo_bias = None

    if self.config.decoder_block == ctypes.DecoderBlockType.GEMMA4:
      self.per_expert_scale = nnx.Param(
          jnp.ones((self.num_experts,), dtype=self.weight_dtype),
          out_sharding=("exp",),
      )
    else:
      self.per_expert_scale = None

    if not quantizations.in_serve_mode(self.quant) and ctypes.is_quantized_weight_dtype(self.weight_dtype):
      resolved_weight_quant = (
          self.weight_quant
          if self.weight_quant is not None
          else quantizations.get_weight_quant_config(self.config, "routed_experts")
      )
      scale_dtype = resolved_weight_quant.scale_dtype if resolved_weight_quant is not None else jnp.float32
      block_size = (
          resolved_weight_quant.block_size
          if resolved_weight_quant is not None
          else getattr(self.config, "weight_block_size", None)
      )
      moe_block_size = getattr(self.config, "moe_weight_block_size", None)

      # Phase 1: Resolve scale shape based on quantization granularity
      # - Block scaling (e.g. weight_block_size=[128, 128] or 128): expert weights with shape
      #   (num_experts, in_dim, out_dim) are partitioned into 2D block grids per expert,
      #   yielding a 3D scale tensor (num_experts, in_blocks, out_blocks).
      #   For prefused weights (wi), the out_dim is doubled (moe_intermediate_dim * 2).
      # - Per-expert / per-tensor scaling (weight_block_size is None): a 1D scale tensor
      #   with shape (num_experts,) containing one scalar scale per expert.
      if ctypes.moe_dtype_is(self.config, "moe_quant_dtype", "fp4") or (self.config.fp8_moe and block_size is None):
        fused_out_dim = moe_intermediate_dim * 2 if self.config.prefuse_moe_weights else moe_intermediate_dim
        if moe_block_size is not None and (
            self.moe_expert_input_dim % moe_block_size != 0 or moe_intermediate_dim % moe_block_size != 0
        ):
          raise ValueError(
              f"MoE contracting dims ({self.moe_expert_input_dim}, {moe_intermediate_dim}) must be divisible by "
              f"moe_weight_block_size {moe_block_size}."
          )
        wi_k_blocks = 1 if moe_block_size is None else self.moe_expert_input_dim // moe_block_size
        wo_k_blocks = 1 if moe_block_size is None else moe_intermediate_dim // moe_block_size
        wi_scale_shape = (num_experts, wi_k_blocks, fused_out_dim)
        wo_scale_shape = (self.num_experts, wo_k_blocks, self.moe_expert_input_dim)
        wi_scale_sharding = (
            self.wi_kernel_axes[0],
            None if wi_k_blocks == 1 else self.wi_kernel_axes[1],
            self.wi_kernel_axes[2] if len(self.wi_kernel_axes) > 2 else self.wi_kernel_axes[-1],
        )
        wo_scale_sharding = (
            self.wo_kernel_axes[0],
            None if wo_k_blocks == 1 else self.wo_kernel_axes[1],
            self.wo_kernel_axes[2] if len(self.wo_kernel_axes) > 2 else self.wo_kernel_axes[-1],
        )
      elif block_size is not None:
        if isinstance(block_size, (list, tuple)):
          b_in = block_size[0]
          b_out = block_size[1] if len(block_size) > 1 else block_size[0]
        else:
          b_in = block_size
          b_out = block_size
        in_blocks = self.moe_expert_input_dim // b_in if self.moe_expert_input_dim >= b_in else self.moe_expert_input_dim
        out_blocks = moe_intermediate_dim // b_out if moe_intermediate_dim >= b_out else moe_intermediate_dim
        if self.config.prefuse_moe_weights:
          fused_out_dim = moe_intermediate_dim * 2
          fused_out_blocks = fused_out_dim // b_out if fused_out_dim >= b_out else fused_out_dim
          wi_scale_shape = (num_experts, in_blocks, fused_out_blocks)
          wo_scale_shape = (self.num_experts, out_blocks, in_blocks)
        else:
          wi_scale_shape = (num_experts, in_blocks, out_blocks)
          wo_scale_shape = (self.num_experts, out_blocks, in_blocks)
        wi_scale_sharding = self.wi_kernel_axes
        wo_scale_sharding = self.wo_kernel_axes
      else:
        wi_scale_shape = (num_experts,)
        wo_scale_shape = (self.num_experts,)
        wi_scale_sharding = (self.wi_kernel_axes[0],)
        wo_scale_sharding = (self.wo_kernel_axes[0],)

      # Phase 2: Resolve scale mesh sharding
      # - 3D block scale grids inherit full 3D kernel axes ("exp", "embed_moe", "mlp_moe")
      #   to partition synchronously with the weight tensors across expert and tensor meshes.
      # - 1D per-expert scales (num_experts,) only span the expert axis, so sharding must
      #   use (self.wi_kernel_axes[0],) to prevent a rank mismatch with the 3D kernel axes.
      self.wi_scale_axes = wi_scale_sharding
      self.wo_scale_axes = wo_scale_sharding

      # Phase 3: Instantiate scale parameters matching prefused or unfused weight layout
      if self.config.prefuse_moe_weights:
        self.wi_scale = nnx.Param(
            jnp.ones(wi_scale_shape, dtype=scale_dtype),
            sharding=wi_scale_sharding,
        )
        self.wo_scale = nnx.Param(
            jnp.ones(wo_scale_shape, dtype=scale_dtype),
            sharding=wo_scale_sharding,
        )
        self.wi_0_scale = None
        self.wi_1_scale = None
      else:
        self.wi_0_scale = nnx.Param(
            jnp.ones(wi_scale_shape, dtype=scale_dtype),
            sharding=wi_scale_sharding,
        )
        self.wi_1_scale = nnx.Param(
            jnp.ones(wi_scale_shape, dtype=scale_dtype),
            sharding=wi_scale_sharding,
        )
        self.wo_scale = nnx.Param(
            jnp.ones(wo_scale_shape, dtype=scale_dtype),
            sharding=wo_scale_sharding,
        )
        self.wi_scale = None
    else:
      self.wi_scale = None
      self.wi_0_scale = None
      self.wi_1_scale = None
      self.wo_scale = None
      self.wi_scale_axes = None
      self.wo_scale_axes = None

    # Scale the output projection ahead of time during inference for higher generation throughput.
    if (
        self.per_expert_scale is not None
        and self.config.model_call_mode == "inference"
        and self.config.fuse_expert_scales
    ):
      if quantizations.in_serve_mode(self.quant):
        raise ValueError("fuse_expert_scales=True is not supported with serve-mode quantization.")
      self.wo.value = self.wo.value * self.per_expert_scale.value[:, None, None]

    # Pre-initialize bridged AqtEinsum wrappers on the dense_matmul path so
    # quant_einsum_* exists in the module graph from construction (matching
    # DenseGeneral and create_fp8_einsum, avoiding graph growth inside scanned
    # or remat nnx.update loops, and provisioning qrhs.frozen in SERVE mode).
    is_fused_moe_path = self.config.attention in ("vllm_rpa", "vllm_batched_rpa") and not self.is_hash_routing
    if (
        isinstance(self.quant, quantizations.AqtQuantization)
        and not self.config.sparse_matmul
        and not self.config.te_moe_block
        and not is_fused_moe_path
        and not getattr(self.config, "moe_use_fused_gmm3d", False)
        and not self.config.moe_flat_fsdp_weights
        and not (self.config.prefuse_moe_weights and self.config.moe_unsliced_prefused_wi)
    ):
      if quantizations.in_serve_mode(self.quant):
        w0_sample = jnp.zeros((num_experts, self.moe_expert_input_dim, moe_intermediate_dim), dtype=self.dtype)
        w1_sample = jnp.zeros((num_experts, self.moe_expert_input_dim, moe_intermediate_dim), dtype=self.dtype)
        wo_sample = jnp.zeros((self.num_experts, moe_intermediate_dim, self.moe_expert_input_dim), dtype=self.dtype)
      elif self.config.prefuse_moe_weights:
        wi_sample = jnp.asarray(self.wi[...], self.dtype)
        w0_sample = wi_sample[..., :moe_intermediate_dim]
        w1_sample = wi_sample[..., moe_intermediate_dim:]
        wo_sample = jnp.asarray(self.wo[...], self.dtype)
      else:
        w0_sample = jnp.asarray(self.wi_0[...], self.dtype)
        w1_sample = jnp.asarray(self.wi_1[...], self.dtype)
        wo_sample = jnp.asarray(self.wo[...], self.dtype)

      if self.config.capacity_factor > 0:
        wi_axes = ("exp", None, "mlp")
        wo_axes = ("exp", "mlp", None)
        if self.config.model_call_mode == "inference":
          up_eqn, down_eqn = "EBNCM,EMH -> EBNCH", "EBNCH,EHM -> EBNCM"
          dummy_x = jnp.zeros((num_experts, 1, 1, 1, self.moe_expert_input_dim), dtype=self.dtype)
          dummy_h = jnp.zeros((num_experts, 1, 1, 1, moe_intermediate_dim), dtype=self.dtype)
        else:
          up_eqn, down_eqn = "EBCM,EMH -> EBCH", "EBCH,EHM -> EBCM"
          dummy_x = jnp.zeros((num_experts, 1, 1, self.moe_expert_input_dim), dtype=self.dtype)
          dummy_h = jnp.zeros((num_experts, 1, 1, moe_intermediate_dim), dtype=self.dtype)
          if not quantizations.in_convert_mode(self.quant) and not quantizations.in_serve_mode(self.quant):
            mask_axes = ("activation_batch_moe", "activation_norm_length_moe", None, None)
            dummy_in = jnp.zeros((1, 1, self.moe_expert_input_dim), dtype=self.dtype)
            dummy_mask = jnp.zeros((1, 1, num_experts, 1), dtype=self.dtype)
            quantizations.init_einsum_in_nnx(
                self,
                DISPATCH,
                self.quant.einsum(mesh_axes=mask_axes),
                "BSM,BSEC -> EBCM",
                dummy_in,
                dummy_mask,
                quant=self.quant,
            )
            quantizations.init_einsum_in_nnx(
                self,
                COMBINE,
                self.quant.einsum(mesh_axes=mask_axes),
                "EBCM,BSEC -> BSM",
                dummy_x,
                dummy_mask,
                quant=self.quant,
            )
      else:
        wi_axes = self.wi_kernel_axes
        wo_axes = self.wo_kernel_axes
        up_eqn, down_eqn = "BSM,EMH -> BSEH", "BSEH,EHM -> BSEM"
        dummy_x = jnp.zeros((1, 1, self.moe_expert_input_dim), dtype=self.dtype)
        dummy_h = jnp.zeros((1, 1, num_experts, moe_intermediate_dim), dtype=self.dtype)

      quantizations.init_einsum_in_nnx(
          self, WI_0, self.quant.einsum(mesh_axes=wi_axes), up_eqn, dummy_x, w0_sample, quant=self.quant
      )
      quantizations.init_einsum_in_nnx(
          self, WI_1, self.quant.einsum(mesh_axes=wi_axes), up_eqn, dummy_x, w1_sample, quant=self.quant
      )
      quantizations.init_einsum_in_nnx(
          self, WO, self.quant.einsum(mesh_axes=wo_axes), down_eqn, dummy_h, wo_sample, quant=self.quant
      )

  def _fold_expert_scale_into_wo(self) -> bool:
    """moe_fold_expert_scale_into_wo: sparse_matmul scales wo by per_expert_scale instead of the top-k weights.

    Config and layer conditions only; `__call__` also requires `model_mode == MODEL_MODE_TRAIN` and threads the
    result down to `get_topk` as `fold_expert_scale`, so get_topk never reads it.
    """
    cfg = self.config
    return (
        self.per_expert_scale is not None
        and cfg.moe_fold_expert_scale_into_wo
        and cfg.sparse_matmul
        and not cfg.mlp_bias  # wo_bias is added after wo; the top-k path scales it, a scaled wo would not.
        # fsdp_prefetch hands __call__ the all-gathered wo, so the multiply would cover every expert, not a shard.
        and not cfg.prefetch_fsdp_weights
        and not cfg.te_moe_block
        and cfg.attention not in ("vllm_rpa", "vllm_batched_rpa")
        and self.wo_scale is None
        and not quantizations.in_serve_mode(self.quant)
        and not (cfg.model_call_mode == "inference" and cfg.fuse_expert_scales)
        # fp8 weight all-gather (QWAG): wo's fixed or (by default) cross-expert scale would not follow a scaled wo.
        and ctypes.moe_qwag_flag(cfg) is None
    )

  def _maybe_shard_with_logical(self, inputs, logical_name):
    return maybe_shard_with_logical(
        inputs,
        logical_name,
        mesh=self.mesh,
        shard_mode=self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
        extra_stack_level=1,
    )

  def _logical_to_mesh_axes(self, logical_name):
    logical_rules = get_logical_axis_rules()
    return logical_to_mesh_axes(logical_name, mesh=self.mesh, rules=logical_rules)

  def _maybe_shard_with_pspec(self, inputs, pspec: jax.sharding.PartitionSpec | None, logical_axes=None):
    return maybe_shard_with_pspec(
        inputs,
        pspec,
        mesh=self.mesh,
        shard_mode=self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
        extra_stack_level=1,
        logical_axes=logical_axes,
    )

  def _maybe_shard_moe_dispatch(self, inputs, logical_axis, peel_expert):
    """Shard a MoE dispatch/MLP activation. When `peel_expert` is set, drop the 'expert'
    mesh axis from the batch dim (index 1) so the GEMM stays expert-parallel (AllToAll)
    instead of double-mapping E and B onto 'expert'. Each logical dim is resolved
    independently so the shared 'expert' axis is not deduped off the expert dim before
    the peel."""
    if not peel_expert:
      return self._maybe_shard_with_logical(inputs, logical_axis)
    spec = [None if name is None else self._logical_to_mesh_axes((name,))[0] for name in logical_axis]
    pspec = remove_expert_from_partition_spec(jax.sharding.PartitionSpec(*spec), dims_to_peel=(1,))
    return self._maybe_shard_with_pspec(inputs, pspec)

  def get_expert_parallelism_size(self):
    # When expert parallelism has more than one physical axes, take product of their shapes
    if isinstance(self._expert_parallelism_name, tuple):
      return math.prod(self.mesh.shape.get(name, 1) for name in self._expert_parallelism_name)
    return self.mesh.shape.get(self._expert_parallelism_name, 1)

  def get_tensor_parallelism_size(self):
    if self._tp_as_ep:
      # The tensor axis is consumed by expert parallelism, so routed experts are not tensor-sharded.
      return 1
    if isinstance(self._tensor_parallelism_name, tuple):
      size = 1
      for axis in self._tensor_parallelism_name:
        size *= self.mesh.shape.get(axis, 1)
      return size
    return self.mesh.shape.get(self._tensor_parallelism_name, 1)

  def get_context_autoregressive_parallelism_size(self):
    return self.mesh.shape.get("context_autoregressive", 1)

  def _moe_mlp_num_shards(self):
    """Number of shards along the expert kernels' MLP dim.

    These are the chunks the vLLM weight loader pads and fuses the expert kernels by: it reads them off
    the sharding of the same logical axis (see `model_creation_utils._fuse_moe_weights`).
    """
    if self.mesh is None:
      return 1
    mlp_axes = self._logical_to_mesh_axes(self.wi_kernel_axes)[-1]
    if mlp_axes is None:
      return 1
    if isinstance(mlp_axes, str):
      mlp_axes = (mlp_axes,)
    return math.prod(self.mesh.shape.get(axis, 1) for axis in mlp_axes)

  def should_update_load_balance(self):
    """Determines if loss-free load balancing updates should be applied.

    The bias update logic is only applicable to Top-K router.
    Hash router does not use routed bias.
    """
    return self.config.routed_bias and self.config.routed_bias_update_rate > 0.0 and not self.is_hash_routing

  def should_update_vl_load_balance(self) -> bool:
    """Returns True when multimodal VL routed-bias updates are active for image tokens."""
    return (
        bool(self.config.routed_bias)
        and not self.is_hash_routing
        and bool(self.use_bias_vl)
        and resolve_vl_bias_update_rate(self.config) > 0.0
    )

  def _compute_multimodal_bias_updates(
      self,
      top_k_indices: jax.Array,
      image_mask: jax.Array,
      *,
      defer_ars: bool = False,
  ) -> tuple[Optional[jax.Array], Optional[jax.Array]]:
    """Computes separate text (`~image_mask`) and VL (`image_mask`) routed-bias updates."""
    img_mask = jnp.asarray(image_mask, dtype=jnp.bool_)
    text_mask = jnp.logical_not(img_mask)
    return_counts = (
        defer_ars
        or getattr(self.config, "gradient_accumulation_steps", 1) > 1
        or getattr(self.config, "using_pipeline_parallelism", False)
    )
    if self.config.routed_bias_update_rate > 0.0:
      if return_counts:
        text_updates = calculate_expert_counts(top_k_indices, self.num_experts, axis_names=None, token_mask=text_mask)
        if defer_ars:
          text_updates = text_updates[None, None, :]
      else:
        text_updates = calculate_load_balance_updates(
            top_k_indices,
            self.num_experts,
            self.config.routed_bias_update_rate,
            axis_names=None,
            token_mask=text_mask,
        )
    else:
      text_updates = None
    vl_rate = resolve_vl_bias_update_rate(self.config)
    if self.use_bias_vl and vl_rate > 0.0:
      if return_counts:
        vl_updates = calculate_expert_counts(top_k_indices, self.num_experts, axis_names=None, token_mask=img_mask)
        if defer_ars:
          vl_updates = vl_updates[None, None, :]
      else:
        vl_updates = calculate_load_balance_updates(
            top_k_indices,
            self.num_experts,
            vl_rate,
            axis_names=None,
            token_mask=img_mask,
        )
    else:
      vl_updates = None
    return text_updates, vl_updates

  def get_topk(
      self,
      gate_logits,
      pre_bias_logits,
      rngs=None,
      input_ids=None,
      forced_routed_experts=None,
      per_expert_scale=None,
      token_mask=None,
      fold_expert_scale=False,
  ):
    """get topk.

    `per_expert_scale` (Gemma 4 only) is normally read off the module, but the
    sparse path runs inside a `jax.shard_map` that cannot close over an array
    living on explicit mesh axes, so it hands the value in instead.

    `fold_expert_scale` (moe_fold_expert_scale_into_wo): the caller already multiplied per_expert_scale into wo,
    so it is not applied to the top-k weights here.

    `token_mask` (batch, sequence) bool, True for real tokens, marks padding rows (e.g. the all-zero rows of
    `elastic_global_batch_size_mode='constant_padded'`). It is applied after the router has run, so the real
    tokens' weights are untouched for every router type; a padded token gets every expert id set to -1 (an unused
    slot, like forced routing's padding) and every weight set to 0, so it is never dispatched, never counted
    toward expert capacity, the aux loss or the routed-bias update, and contributes nothing to the output.
    """

    def apply_token_mask(top_k_weights, top_k_indices):
      if token_mask is None:
        return top_k_weights, top_k_indices
      keep = token_mask[..., None]
      top_k_indices = jnp.where(keep, top_k_indices, -1)
      top_k_weights = jnp.where(keep, top_k_weights, jnp.zeros((), top_k_weights.dtype))
      return top_k_weights, top_k_indices

    # fold_expert_scale (moe_fold_expert_scale_into_wo): the caller multiplied per_expert_scale into wo instead.
    if per_expert_scale is None and self.per_expert_scale is not None and not fold_expert_scale:
      per_expert_scale = self.per_expert_scale[...]
    # shape of top_k_weights & top_k_indices:
    # (batch, sequence, num_experts_per_tok).
    decoder_block = getattr(self.config, "decoder_block", None)
    model_name = getattr(self.config, "model_name", "")
    is_deepseek_routing = _uses_deepseek_routing(model_name, decoder_block)
    valid_token_mask = None
    if forced_routed_experts is not None:
      fallback_capacity = getattr(self.config, "moe_fallback_topk_capacity", 0)
      if fallback_capacity > 0:
        slot_valid = valid_expert_mask(forced_routed_experts, self.num_experts)
        sorted_experts = jnp.sort(forced_routed_experts, axis=-1)
        has_duplicate = jnp.any(sorted_experts[..., 1:] == sorted_experts[..., :-1], axis=-1, keepdims=True)
        token_is_forced = jnp.logical_and(jnp.all(slot_valid, axis=-1, keepdims=True), jnp.logical_not(has_duplicate))
        uses_router_ids = jnp.logical_not(token_is_forced[..., 0])
        if token_mask is not None:
          uses_router_ids = jnp.logical_and(uses_router_ids, token_mask.astype(jnp.bool_))
        if self.is_hash_routing:
          if input_ids is None:
            raise ValueError("input_ids cannot be None when is_hash_routing is True")
          tid2eid_int = self.tid2eid[...].astype(jnp.int32)
          auto_indices = tid2eid_int[input_ids.astype(jnp.int32)]
        else:
          base_topk_ids_fn = (
              functools.partial(topk_indices_by_argmax, k=self.num_experts_per_tok)
              if self.config.moe_routing_index_math == "count"
              else functools.partial(_top_k_ids, k=self.num_experts_per_tok)
          )
          if is_deepseek_routing and self.config.n_routing_groups != -1:

            def topk_ids_fn(row_scores):
              group_mask = self.expert_group_mask(row_scores)
              return base_topk_ids_fn(jnp.where(group_mask > 0, row_scores, -jnp.inf))

          else:
            topk_ids_fn = base_topk_ids_fn
          auto_indices = fallback_topk_indices_compacted(
              gate_logits,
              uses_router_ids,
              self.num_experts_per_tok,
              fallback_capacity,
              topk_ids_fn,
          )
        top_k_indices = jnp.where(token_is_forced, forced_routed_experts, auto_indices)
        valid_token_mask = jnp.ones_like(slot_valid, dtype=jnp.bool_)
        if token_mask is not None:
          valid_token_mask = jnp.where(token_mask.astype(jnp.bool_)[..., None], valid_token_mask, False)
      else:
        top_k_indices = forced_routed_experts
        # Any id outside [0, num_experts) is an unused slot, same as the -1 sentinel.
        valid_token_mask = valid_expert_mask(top_k_indices, self.num_experts)
      # Gather at 0, not -1: take_along_axis would wrap -1 onto the last expert and
      # that value reaches the softmax denominator before the mask zeroes it.
      gather_indices = jnp.where(valid_token_mask, top_k_indices, 0)
      use_dense_vjp = getattr(self.config, "router_topk_matmul_vjp", False) and fallback_capacity > 0

      def _gather_weights(scores):
        if use_dense_vjp:
          return take_along_last_axis_dense_vjp(scores, gather_indices, scores.shape[-1])
        return jnp.take_along_axis(scores, gather_indices, axis=-1)

      if decoder_block == ctypes.DecoderBlockType.GEMMA4:
        router_probs = jax.nn.softmax(gate_logits.astype(jnp.float32), axis=-1)
        top_k_weights = _gather_weights(router_probs).astype(self.dtype)
      elif is_deepseek_routing:
        tag_routing_fn = routing_tag_fn(self.config)
        if tag_routing_fn is not None:
          gather_indices = tag_routing_fn(gather_indices)
        score_logits = pre_bias_logits if pre_bias_logits is not None else gate_logits
        if getattr(self.config, "router_topk_matmul_vjp", False):
          top_k_weights = take_along_last_axis_dense_vjp(score_logits, gather_indices, score_logits.shape[-1])
        else:
          top_k_weights = jnp.take_along_axis(score_logits, gather_indices, axis=-1)
      elif fallback_capacity > 0 and pre_bias_logits is not None and self.is_hash_routing:
        forced_weights = _gather_weights(gate_logits)
        fallback_weights = _gather_weights(pre_bias_logits)
        top_k_weights = jnp.where(token_is_forced, forced_weights, fallback_weights)
      else:
        top_k_weights = _gather_weights(gate_logits)
    else:
      # TE randomizes logits before scoring; retain normal top-k selection here.
      # Native JAX retains its existing random expert-ID selection.
      if self.config.use_random_routing and not self.config.te_moe_block:
        if rngs is None:
          raise ValueError("The random key cannot be None for random routing.")
        # Reuse the 'params' RNG stream to ensure random routing
        rng = rngs.params() if hasattr(rngs, "params") and callable(getattr(rngs, "params")) else rngs
        top_k_weights, top_k_indices = random_routing(rng, gate_logits, self.num_experts_per_tok)
        return apply_token_mask(top_k_weights, top_k_indices)

      if self.is_hash_routing:
        if input_ids is None:
          raise ValueError("input_ids cannot be None when is_hash_routing is True")
        # Access the static routing table
        tid2eid_int = self.tid2eid.value
        # Cast the float32 array to int32 (JAX automatically assigns 0.0 gradients to integer casts)
        tid2eid_int = tid2eid_int.astype(jnp.int32)
        # Cast input_ids to int32 to safely index the hash routing table
        top_k_indices = tid2eid_int[input_ids.astype(jnp.int32)]
        top_k_weights = jnp.take_along_axis(pre_bias_logits, top_k_indices, axis=-1)
      # NOTE: deepseek2 has a different pattern
      elif is_deepseek_routing:
        top_k_weights, top_k_indices = self.deepseek_routing(gate_logits, pre_bias_logits)
      elif self.config.decoder_block == ctypes.DecoderBlockType.GEMMA4:
        router_probs = jax.nn.softmax(gate_logits.astype(jnp.float32), axis=-1)
        if getattr(self.config, "moe_routing_index_math", "sort") == "count":
          top_k_indices = topk_indices_by_argmax(gate_logits, self.num_experts_per_tok)
        else:
          _, top_k_indices = jax.lax.top_k(gate_logits, self.num_experts_per_tok)
        if getattr(self.config, "router_topk_matmul_vjp", False):
          top_k_weights = take_along_last_axis_dense_vjp(router_probs, top_k_indices, router_probs.shape[-1]).astype(
              self.dtype
          )
        else:
          top_k_weights = jnp.take_along_axis(router_probs, top_k_indices, axis=-1).astype(self.dtype)
      elif getattr(self.config, "moe_routing_index_math", "sort") == "count":
        top_k_indices = topk_indices_by_argmax(gate_logits, self.num_experts_per_tok)
        if getattr(self.config, "router_topk_matmul_vjp", False):
          top_k_weights = take_along_last_axis_dense_vjp(gate_logits, top_k_indices, gate_logits.shape[-1])
        else:
          top_k_weights = jnp.take_along_axis(gate_logits, top_k_indices, axis=-1)
      else:
        if getattr(self.config, "router_topk_matmul_vjp", False):
          top_k_weights, top_k_indices = top_k_dense_vjp(
              gate_logits,
              self.num_experts_per_tok,
              gate_logits.shape[-1],
              _save_packed_routing_maps(self.config),
          )
        else:
          top_k_weights, top_k_indices = jax.lax.top_k(gate_logits, self.num_experts_per_tok)

    # Kimi-K3 (kimi_linear block) uses DeepSeek-V3 routing; gate on the model name too so a future kimi_linear
    # model with different routing does not silently pick up the sigmoid renormalization and scaling.
    if decoder_block in (
        ctypes.DecoderBlockType.DEEPSEEK,
        ctypes.DecoderBlockType.DEEPSEEK4,
        ctypes.DecoderBlockType.DEEPSEEK41,
        ctypes.DecoderBlockType.MING,
        ctypes.DecoderBlockType.HY4,
        ctypes.DecoderBlockType.GLM5,
    ) or (
        decoder_block == ctypes.DecoderBlockType.KIMI_LINEAR and model_name.startswith(DEEPSEEK_V3_ROUTING_MODEL_PREFIXES)
    ):
      if valid_token_mask is not None:
        # Exclude padded (-1) slots from normalization denominator; fill all-padded rows with 1.0
        # so scaling stays finite before valid_token_mask zeroes them.
        has_valid = jnp.any(valid_token_mask, axis=-1, keepdims=True)
        pad_fill = jnp.where(has_valid, jnp.zeros((), top_k_weights.dtype), jnp.ones((), top_k_weights.dtype))
        top_k_weights = jnp.where(valid_token_mask, top_k_weights, pad_fill)
      top_k_weights = self.deepseek_scale_weights(top_k_weights)
      if valid_token_mask is not None:
        top_k_weights = top_k_weights * valid_token_mask
    else:
      if self.config.decoder_block not in (ctypes.DecoderBlockType.LLAMA4, ctypes.DecoderBlockType.GEMMA4):
        if valid_token_mask is not None:
          # Padding must stay out of the softmax denominator or it rescales the
          # real slots. Large-negative, not -inf: a fully-padded token would be NaN.
          top_k_weights = jnp.where(valid_token_mask, top_k_weights, jnp.finfo(jnp.float32).min / 2)
        top_k_weights = jax.nn.softmax(top_k_weights.astype(jnp.float32), axis=-1)
        if not self.config.norm_topk_prob:
          top_k_weights = top_k_weights.astype(self.dtype)

      if valid_token_mask is not None:
        top_k_weights = top_k_weights * valid_token_mask

      # Normalization of router weights (e.g. used by Qwen3, Gemma4).
      if self.config.norm_topk_prob:
        weight_sum = top_k_weights.sum(axis=-1, keepdims=True)
        if valid_token_mask is not None:
          # A fully-padded token sums to zero; 0/0 would NaN the whole batch loss.
          weight_sum = jnp.where(weight_sum == 0, 1.0, weight_sum)
        top_k_weights = (top_k_weights / weight_sum).astype(self.dtype)

      if per_expert_scale is not None and not (
          self.config.model_call_mode == "inference" and self.config.fuse_expert_scales
      ):
        topk_spec = (
            getattr(getattr(jax.typeof(top_k_indices), "sharding", None), "spec", None)
            if self.config.shard_mode == ShardMode.EXPLICIT and getattr(self.config, "enable_batch_split", False)
            else None
        )
        if topk_spec is not None and any(ax is not None for ax in topk_spec):
          per_expert_scale_topk = per_expert_scale.at[top_k_indices].get(out_sharding=topk_spec)
        else:
          per_expert_scale_topk = jnp.take_along_axis(per_expert_scale[None, None, :], top_k_indices, axis=-1)
        top_k_weights = top_k_weights * per_expert_scale_topk.astype(top_k_weights.dtype)

    return apply_token_mask(top_k_weights, top_k_indices)

  def deepseek_scale_weights(self, weights):
    """Scales weights according to DeepSeek's v3 reference implementation."""
    # https://github.com/deepseek-ai/DeepSeek-V3/blob/2f7b80eecebf3d1c84da5a0d465f6639ea175012/inference/model.py#L592-L594.
    if self.config.routed_score_func in ("sigmoid", "sqrtsoftplus"):
      weights /= weights.sum(-1, keepdims=True) + 1e-20
    weights *= self.config.routed_scaling_factor
    return weights

  def expert_group_mask(self, gate_logits: jax.Array) -> jax.Array:
    """Returns a mask that selects only the top-k groups of experts.

    Groups of experts are selected based on the sum of the top-2 expert scores
    for each group.

    Args:
      gate_logits: Array of shape `(batch, seq, num_experts)`.

    Returns:
      Array of shape `(batch, seq, num_experts)` that is 1 for experts in the
      top-k groups and 0 elsewhere.
    """
    # Find top groups based on each group's top-2 expert scores, where
    # `scores_grouped.shape =
    # (batch * seq, n_routing_groups, experts_per_group)`.
    scores_grouped = jnp.reshape(
        gate_logits,
        gate_logits.shape[:-1] + (self.config.n_routing_groups, -1),
    )
    group_scores = _top_2_in_group_sum(scores_grouped)
    _, group_idx = jax.lax.top_k(group_scores, k=self.config.topk_routing_group)

    # Mask selected groups so that only those experts are considered.
    group_mask = jax.nn.one_hot(group_idx, num_classes=self.config.n_routing_groups, dtype=jnp.float32)
    group_mask = jnp.sum(group_mask, axis=-2)

    # Apply masks and get top-k indices.
    score_mask_expanded = jnp.broadcast_to(
        group_mask[..., None],
        group_mask.shape + (self.num_experts // self.config.n_routing_groups,),
    )
    return jnp.reshape(
        score_mask_expanded,
        score_mask_expanded.shape[:-2] + (self.num_experts,),
    )

  def deepseek_routing(self, gate_logits: jax.Array, pre_bias_logits: jax.Array) -> tuple[jax.Array, jax.Array]:
    """DeepSeek routing logit.

    If the configuration does not specify routing groups (`n_routing_groups` is
    -1), we use a standard top-k routing mechanism. Otherwise, we force all
    selected experts to be from the a subset of the highest rated expert groups.

    The selection process uses post_bias logits, while the return weights use
    pre_bias logits.

    Args:
      gate_logits: Array of shape `(batch, seq, num_experts)`.
      pre_bias_logits: Array of shape `(batch, seq,num_experts)`.

    Returns:
      - top_k_weights: `(batch, seq, num_experts_per_tok)` array of weight values for
        each selected expert.
      - top_k_indices: `(batch, seq, num_experts_per_tok)` array of indices
        identifying the selected experts for each token.
    """
    expert_mask = 1 if self.config.n_routing_groups == -1 else self.expert_group_mask(gate_logits)
    _, top_k_indices = jax.lax.top_k(
        jnp.where(expert_mask > 0, gate_logits, -jnp.inf),
        k=self.num_experts_per_tok,
    )
    # Tag before the weight gather, so the gather's backward reads the saved ids instead of re-running top-k.
    tag_routing_fn = routing_tag_fn(self.config)
    if tag_routing_fn is not None:
      top_k_indices = tag_routing_fn(top_k_indices)
    if getattr(self.config, "router_topk_matmul_vjp", False):
      top_k_weights = take_along_last_axis_dense_vjp(pre_bias_logits, top_k_indices, pre_bias_logits.shape[-1])
    else:
      top_k_weights = jnp.take_along_axis(pre_bias_logits, top_k_indices, axis=-1)
    return top_k_weights, top_k_indices

  def apply_ffn_activation(self, layer_w0, layer_w1):
    """Applies FFN activation function."""
    with jax.named_scope("ffn_act"):
      if self.config.decoder_block == ctypes.DecoderBlockType.GPT_OSS:
        layer_w0 = jnp.clip(layer_w0, min=None, max=self.config.mlp_activations_limit)
        layer_w1 = jnp.clip(
            layer_w1,
            min=-self.config.mlp_activations_limit,
            max=self.config.mlp_activations_limit,
        )
        layer_act = self.activation_fn(layer_w0 * 1.702)
        glu = jnp.multiply(layer_w0, layer_act)
        intermediate_layer = jnp.multiply(glu, (layer_w1 + 1))
      elif (
          self.config.decoder_block
          in (
              ctypes.DecoderBlockType.DEEPSEEK,
              ctypes.DecoderBlockType.DEEPSEEK4,
              ctypes.DecoderBlockType.DEEPSEEK41,
              ctypes.DecoderBlockType.HY4,
              ctypes.DecoderBlockType.GLM5,
          )
          and self.config.mlp_activations_limit > 0.0
      ):
        # DeepSeek V4 uses bounds to clip the SwiGLU activations
        layer_w0 = jnp.clip(layer_w0, min=None, max=self.config.mlp_activations_limit)
        layer_w1 = jnp.clip(
            layer_w1,
            min=-self.config.mlp_activations_limit,
            max=self.config.mlp_activations_limit,
        )
        layer_act = self.activation_fn(layer_w0)
        intermediate_layer = jnp.multiply(layer_act, layer_w1)
      elif self.is_situ_glu:
        # Kimi-K3 SiTU GLU: gate * up in fp32 with a single final cast, matching HF `SituAndMul`.
        intermediate_layer = linears.situ_and_mul(layer_w0, layer_w1, dtype=self.dtype)
      else:
        layer_act = self.activation_fn(layer_w0)
        intermediate_layer = jnp.multiply(layer_act, self.up_activation_fn(layer_w1))
      return intermediate_layer.astype(self.dtype)

  def _compute_lb_loss_and_bias_updates(
      self,
      selected_experts: jax.Array,
      gate_logits: jax.Array | None = None,
      pre_bias_logits: jax.Array | None = None,
      *,
      mesh_axis_names: tuple[str, ...] | None = None,
      seq_axis_names: tuple[str, ...] | None = None,
      ep_seq_axis_layout: tuple[tuple[int, bool], ...] | None = None,
      compute_lb_loss: bool = True,
      return_expert_counts: bool = False,
      defer_reductions: bool = False,
      precomputed_density_prob: jax.Array | None = None,
      token_mask: jax.Array | None = None,
      summed_expert_mask: jax.Array | None = None,
  ) -> tuple[jax.Array | None, jax.Array | None]:
    """Computes Switch load-balance loss and routed-bias updates/counts from local routing assignments."""
    lb_loss = None
    if compute_lb_loss and self.config.load_balance_loss_weight > 0.0 and not self.is_hash_routing:
      # Sequence axes are reduced inside `load_balance_loss` (or locally reassembled from axis 0 when EP
      # all-gather tiled a sequence axis such as `cp-as-ep` or `tp-as-ep`) to form whole-sequence density
      # and probability means before multiplying. Batch-level reductions only span the remaining batch mesh
      # axes (`lb_batch_axis_names`), counting each nonempty sequence once.
      lb_batch_axis_names = _filter_axis_names(mesh_axis_names, seq_axis_names)
      lb_reduce_axis_names = lb_batch_axis_names if token_mask is not None else None
      lb_selected = selected_experts
      lb_token_mask = token_mask
      lb_summed_mask = summed_expert_mask
      lb_density_prob = precomputed_density_prob
      if ep_seq_axis_layout is not None:
        lb_selected = _unflatten_ep_seq_axes(selected_experts, ep_seq_axis_layout)
        lb_token_mask = None if token_mask is None else _unflatten_ep_seq_axes(token_mask, ep_seq_axis_layout)
        lb_summed_mask = (
            None if summed_expert_mask is None else _unflatten_ep_seq_axes(summed_expert_mask, ep_seq_axis_layout)
        )
        if precomputed_density_prob is not None:
          lb_density_prob = _combine_ep_seq_density_prob(
              precomputed_density_prob,
              ep_seq_axis_layout,
              token_mask=token_mask,
              seq_axis_names=seq_axis_names,
          )
      if lb_density_prob is not None:
        lb_loss = self.load_balance_loss(
            lb_selected,
            None,
            density_prob=lb_density_prob,
            token_mask=lb_token_mask,
            reduce_axis_names=lb_reduce_axis_names,
            summed_expert_mask=lb_summed_mask,
            seq_axis_names=seq_axis_names,
        )
      else:
        # Using pre_bias_logits ensures the router bias does not leak into the auxiliary loss gradient.
        probs_logits = pre_bias_logits if pre_bias_logits is not None else gate_logits
        if probs_logits is None:
          raise ValueError("Expected precomputed_density_prob or router logits when computing load-balance loss.")
        if ep_seq_axis_layout is not None:
          probs_logits = _unflatten_ep_seq_axes(probs_logits, ep_seq_axis_layout)
        softmax_probs = jax.nn.softmax(probs_logits.astype(jnp.float32), axis=-1).astype(self.dtype)
        lb_loss = self.load_balance_loss(
            lb_selected,
            softmax_probs,
            token_mask=lb_token_mask,
            reduce_axis_names=lb_reduce_axis_names,
            summed_expert_mask=lb_summed_mask,
            seq_axis_names=seq_axis_names,
        )
      if (
          lb_loss is not None
          and getattr(self.config, "check_vma", False)
          and not getattr(self.config, "use_ring_of_experts", False)
          and token_mask is None
          and lb_batch_axis_names
      ):
        lb_loss = jax.lax.pmean(lb_loss, lb_batch_axis_names)

    if self.should_update_load_balance():
      if defer_reductions:
        bias_updates = calculate_expert_counts(selected_experts, self.num_experts)
      elif return_expert_counts or getattr(self.config, "using_pipeline_parallelism", False):
        bias_updates = calculate_expert_counts(
            selected_experts,
            self.num_experts,
            axis_names=mesh_axis_names,
        )
      else:
        bias_updates = calculate_load_balance_updates(
            selected_experts,
            self.num_experts,
            self.config.routed_bias_update_rate,
            axis_names=mesh_axis_names,
        )
    else:
      bias_updates = None
    return lb_loss, bias_updates

  def permute(
      self,
      inputs,
      gate_logits,
      pre_bias_logits,
      use_custom_sort_vjp=True,
      rngs=None,
      roll_to_expert_id=None,
      input_ids=None,
      forced_routed_experts=None,
      force_dropless=False,
      mesh_axis_names=None,
      seq_axis_names=None,
      ep_seq_axis_layout=None,
      compute_lb_loss=True,
      return_expert_counts=False,
      defer_reductions=False,
      precomputed_topk=None,
      precomputed_density_prob=None,
      per_expert_scale=None,
      skip_token_gather=False,
      token_mask=None,
      physical_route_fn=None,
      has_invalid_slots=False,
      _return_sorted_weights=False,
      fold_expert_scale=False,
  ):
    """Permute tokens to group by expert to fit gmm call.

    Args:
      compute_lb_loss: If False, skip the load-balance loss here (returned as None) because the
        caller computes the sigmoid-router loss on the full sequences.
      return_expert_counts: If True, the bias-update slot of the return value holds the raw expert
        counts (psum'd over `mesh_axis_names`) instead of the per-call sign update, so the caller
        can sum them over token chunks and take a single sign over the full batch.
      defer_reductions: defer_small_all_reduces. The routed-bias signal is this shard's local expert
        counts, not all-reduced here (see finalize_deferred_bias_signal). Takes precedence over
        return_expert_counts.
      precomputed_topk: Optional (weights, selected_experts) already computed by the caller; skips
        get_topk. gate_logits / pre_bias_logits are then unused.
      precomputed_density_prob: Optional per-sequence mean router probabilities (batch, num_experts)
        used for the load-balance loss instead of recomputing them from the logits.
      skip_token_gather: moe_use_fused_gmm3d: only compute the routing (sort indices, group sizes,
        weights, losses); the sorted token buffer is returned as None because the fused expert
        kernels gather the tokens in-kernel. Standard (non-ragged) sort path only.
      token_mask: Optional (batch, sequence) bool, True for real tokens; see get_topk. Padded tokens
        are unused slots (expert id -1, weight 0) and are excluded from the load-balance loss.
      physical_route_fn: Optional `(flat_logical, valid_mask) -> (physical_bins, num_sort_bins)`
        callback used by online hot-expert replication to remap logical experts into physical
        home/replica slots after `-1` padding slots have been replaced with safe indices.
      has_invalid_slots: True when `precomputed_topk` may contain unused (-1) expert slots even if
        `forced_routed_experts` / `token_mask` were already consumed before the EP all-gather.
      fold_expert_scale: moe_fold_expert_scale_into_wo is active, so get_topk leaves per_expert_scale out of the
        top-k weights (the caller multiplied it into wo).
    """
    is_qarray = isinstance(inputs, qpl.QArray)
    is_ste_tokens = isinstance(inputs, quantizations.Fp8SteTokens)
    has_per_token_scale = is_qarray and inputs.scale.size > 1
    if is_ste_tokens:
      inputs_shape = inputs.codes.shape
      inputs_bsz_seq = inputs_shape[0] * inputs_shape[1]
      scale_1d = None
      ste_2d = None if inputs.ste is None else jnp.reshape(inputs.ste, (inputs_bsz_seq, *inputs_shape[2:]))
      inputs_2d = dataclasses.replace(
          inputs,
          ste=ste_2d,
          codes=jnp.reshape(inputs.codes, (inputs_bsz_seq, *inputs_shape[2:])),
          scale=jnp.reshape(inputs.scale, (inputs_bsz_seq, 1)),
      )
    else:
      raw_inputs = inputs.qvalue if is_qarray else inputs
      # reshape inputs (batch, sequence, emb) to (batch * sequence, emb)
      inputs_shape = raw_inputs.shape
      inputs_bsz_seq = inputs_shape[0] * inputs_shape[1]
      scale_1d = jax.lax.stop_gradient(jnp.reshape(inputs.scale, (inputs_bsz_seq,))) if has_per_token_scale else None
      # moe_tc_ragged_3d_dispatch: inputs arrive as (batch, seq, emb // 128, 128) and stay 3D for the TC sort.
      inputs_2d = jnp.reshape(raw_inputs, (inputs_bsz_seq, *inputs_shape[2:]))
    # Forced routing and token_mask both leave unused (expert id -1) slots in selected_experts.
    has_invalid_slots = has_invalid_slots or forced_routed_experts is not None or token_mask is not None
    if precomputed_topk is not None:
      weights, selected_experts = precomputed_topk
    else:
      weights, selected_experts = self.get_topk(
          gate_logits,
          pre_bias_logits,
          rngs,
          input_ids,
          forced_routed_experts,
          per_expert_scale=per_expert_scale,
          token_mask=token_mask,
          fold_expert_scale=fold_expert_scale,
      )
    bsz_times_seq_len = selected_experts.shape[0] * selected_experts.shape[1]
    # Unused slots (expert id -1, from forced routing or token_mask padding) and physical_route_fn's replica bins are
    # counted by the bincount group sizes below but not by summed_expert_mask, so those calls keep that path.
    tc_offload_free = (
        bool(getattr(self.config, "moe_tc_routing_offload_free", False))
        and not has_invalid_slots
        and physical_route_fn is None
        and roll_to_expert_id is None
        and not (self.config.use_ragged_sort and self.config.use_ring_of_experts)
    )
    summed_expert_mask = None
    if tc_offload_free:
      expert_mask = jax.nn.one_hot(selected_experts, num_classes=self.num_experts, dtype=jnp.int32)
      summed_expert_mask = jnp.sum(expert_mask, axis=-2)
    lb_loss, bias_updates = RoutedMoE._compute_lb_loss_and_bias_updates(
        self,
        selected_experts,
        gate_logits,
        pre_bias_logits,
        mesh_axis_names=mesh_axis_names,
        seq_axis_names=seq_axis_names,
        ep_seq_axis_layout=ep_seq_axis_layout,
        compute_lb_loss=compute_lb_loss,
        return_expert_counts=return_expert_counts,
        defer_reductions=defer_reductions,
        precomputed_density_prob=precomputed_density_prob,
        token_mask=token_mask,
        summed_expert_mask=summed_expert_mask,
    )

    if self.config.decoder_block == ctypes.DecoderBlockType.LLAMA4:
      # weights will be of shape (batch_size, seq_len, num_experts_per_tok)
      router_scores = jax.nn.sigmoid(weights.astype(jnp.float32))  # weights are top_k_weights here
      # Squeeze router_scores to (batch_size * seq_len, num_experts_per_tok)
      inputs_2d = inputs_2d * router_scores.reshape(bsz_times_seq_len, -1)

    num_expert_parallelism = self.get_expert_parallelism_size()
    # The ragged-kernel path inside permute()/unpermute() is only correct for
    # the ring-of-experts strategy: each shard's output is masked to its own
    # [start, end) range within a globally-sorted layout. When ring of experts
    # is disabled, the buffer must instead carry all tokens for the subsequent
    # ragged-all-to-all, so we keep the standard argsort + sort path here and
    # let local_permute()/local_unpermute apply the ragged kernels on the
    # local prefix of valid rows.
    use_ragged_in_permute = self.config.use_ragged_sort and self.config.use_ring_of_experts
    buffer_size = None
    topk_argsort_indices = None
    use_tc_sort = False
    tc_routing = None
    if use_ragged_in_permute:
      topk_indices_2d = jnp.reshape(selected_experts, (bsz_times_seq_len, selected_experts.shape[2]))
      if has_invalid_slots:
        # Padding -> a virtual expert past the last real one: ring_ragged_sort
        # sorts by argsort but counts with one_hot, so -1 would sort before
        # expert 0 while counting as nothing and offset every shard's window.
        topk_indices_2d = jnp.where(
            valid_expert_mask(topk_indices_2d, self.num_experts),
            topk_indices_2d,
            self.num_experts,
        )
      # roll_to_expert_id is not directly used in the kernel, ep axis id is directly called
      ragged_buffer_factor = self.get_ragged_buffer_factor()
      if not force_dropless and ragged_buffer_factor > 0.0:
        balanced_size = (bsz_times_seq_len // num_expert_parallelism) * self.num_experts_per_tok
        buffer_size = self.get_ragged_buffer_size(
            balanced_size,
            num_expert_parallelism,
            self.num_experts,
            self.num_experts_per_tok,
            ragged_buffer_factor,
        )
      else:
        buffer_size = None

      use_tc_sort = (
          getattr(self.config, "moe_tc_ragged_sort", False)
          and buffer_size is not None
          and buffer_size < bsz_times_seq_len * self.num_experts_per_tok
      )
      if getattr(self.config, "moe_tc_ragged_sort", False) and not use_tc_sort:
        # E.g. the dropless program (force_dropless / moe_dropless_fallback) or a buffer covering every slot.
        max_logging.warning(
            "moe_tc_ragged_sort=True but the TensorCore ragged sort needs a truncated buffer "
            f"(buffer_size={buffer_size}, total slots={bsz_times_seq_len * self.num_experts_per_tok}); "
            "using the SparseCore ragged sort for this call."
        )
    if inputs_2d.ndim == 3 and not use_tc_sort:
      # 3D dispatch layout but this call does not use the TC sort (e.g. dropless fallback): back to 2D.
      inputs_2d = jnp.reshape(inputs_2d, (inputs_bsz_seq, -1))
    sorted_scale_1d = None
    sorted_weights = None
    if use_ragged_in_permute and use_tc_sort:
      sorted_inputs, group_size, sorted_selected_experts, tc_routing = ring_ragged_sort_tc(
          inputs_2d,
          topk_indices_2d,
          self.num_experts,
          self.num_experts_per_tok,
          self._expert_parallelism_name,
          num_expert_parallelism,
          buffer_size,
          gather_block_size=self.config.moe_tc_ragged_gather_block_size,
          reduce_block_size=self.config.moe_tc_ragged_reduce_block_size,
          mask_padding=self.config.moe_tc_ragged_mask_padding,
          flatten_block_size=self.config.moe_tc_ragged_flatten_block_size,
          tag_routing_fn=routing_tag_fn(self.config),
          keep_3d=self.config.moe_tc_ragged_3d_gmm,
          window_routing=self.config.moe_tc_window_routing,
          skip_gather=skip_token_gather,
      )
      if has_per_token_scale:
        sorted_scale_1d = _window_token_scale(
            scale_1d,
            tc_routing.token_ids_sorted,
            tc_routing.count,
            sorted_inputs.shape[0],
            start=None if tc_routing.windowed else tc_routing.start,
            use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
            enforce_fallback=self.config.ragged_gather_fallback,
        )
    elif use_ragged_in_permute:
      if skip_token_gather:
        raise NotImplementedError(
            "moe_use_fused_gmm3d with use_ring_of_experts requires a truncated TC ragged buffer "
            "(use_tc_sort=True, 0 < ragged_buffer_factor < ep_size)."
        )
      tag_routing_fn = routing_tag_fn(self.config)
      sorted_inputs, group_size, sorted_selected_experts, topk_argsort_indices = ring_ragged_sort(
          inputs_2d,
          topk_indices_2d,
          self.num_experts,
          self.num_experts_per_tok,
          self._expert_parallelism_name,
          num_expert_parallelism,
          buffer_size=buffer_size,
          enforce_gather_fallback=self.config.ragged_gather_fallback,
          enforce_gather_reduce_fallback=self.config.ragged_gather_reduce_fallback,
          gather_flops_override=self.config.ragged_gather_cost_estimate_flops,
          gather_reduce_flops_override=self.config.ragged_gather_reduce_cost_estimate_flops,
          gather_bytes_accessed_override=self.config.ragged_gather_cost_estimate_bytes_accessed,
          gather_reduce_bytes_accessed_override=self.config.ragged_gather_reduce_cost_estimate_bytes_accessed,
          use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
          tag_routing_fn=tag_routing_fn,
          index_math=self.config.moe_routing_index_math,
      )
      if has_per_token_scale:
        cap = sorted_inputs.shape[0]
        total_slots = bsz_times_seq_len * self.num_experts_per_tok
        token_ids_sorted = topk_argsort_indices // self.num_experts_per_tok
        shard_idx = jax.lax.axis_index(self._expert_parallelism_name) if num_expert_parallelism > 1 else 0
        local_num_experts = self.num_experts // num_expert_parallelism
        group_offsets = jnp.cumulative_sum(group_size, include_initial=True)
        start = group_offsets[shard_idx * local_num_experts]
        end = group_offsets[(shard_idx + 1) * local_num_experts]
        if cap >= total_slots:
          sorted_scale_1d = ragged_gather_1d(
              scale_1d,
              token_ids_sorted,
              cap,
              valid_start=start,
              valid_end=end,
              src_offset=None if token_ids_sorted.shape[0] == cap else jnp.int32(0),
              fill_value=1.0,
              use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
              enforce_fallback=self.config.ragged_gather_fallback,
          )
        else:
          sorted_scale_1d = _window_token_scale(
              scale_1d,
              token_ids_sorted,
              jnp.minimum(end - start, cap),
              cap,
              start=start,
              use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
              enforce_fallback=self.config.ragged_gather_fallback,
          )
      if tag_routing_fn is None and self.config.moe_routing_index_math == "sort":
        # moe_routing_maps=remat: unpermute re-derives the permutation in its backward (existing behavior).
        # moe_routing_index_math="count" always passes it: its inverse covers only this shard's slots, so it
        # cannot be argsorted back, and under remat the replay recomputes it anyway (no memory is saved).
        topk_argsort_indices = None
    else:
      flatten_selected_experts = jnp.ravel(selected_experts)

      # Must precede roll_to_expert_id: `(-1 - roll) % num_experts` wraps padding
      # onto a real expert id, so a mask computed after it sees no padding at all.
      valid_mask = None
      if has_invalid_slots:
        valid_mask = valid_expert_mask(flatten_selected_experts, self.num_experts)

      if roll_to_expert_id is not None:
        flatten_selected_experts = (flatten_selected_experts - roll_to_expert_id) % self.num_experts

      if has_invalid_slots:
        # Spread padding round-robin: it carries zero weight but still counts in
        # group_size, so under ragged_buffer_factor > 0 it can evict real tokens.
        dummy_indices = jnp.arange(flatten_selected_experts.shape[0]) % self.num_experts
        flatten_selected_experts_safe = jnp.where(valid_mask, flatten_selected_experts, dummy_indices)
      else:
        flatten_selected_experts_safe = flatten_selected_experts

      num_sort_bins = self.num_experts
      if physical_route_fn is not None:
        # Expert replication: sort by physical slot (home or replica) instead of logical expert.
        flatten_selected_experts_safe, num_sort_bins = physical_route_fn(flatten_selected_experts_safe, valid_mask)

      num_route_slots = flatten_selected_experts_safe.shape[0]
      # The packed key (expert_id << 20) | slot_idx must fit in uint32.
      packed_route_fits = num_route_slots <= (1 << 20) and num_sort_bins <= (1 << 11)
      if tc_offload_free and not packed_route_fits:
        max_logging.warning(
            f"moe_tc_routing_offload_free=True but {num_route_slots} route slots / {num_sort_bins} experts exceed"
            " the packed routing sort limits (2**20 slots, 2**11 experts); this call uses argsort and gathers the"
            " routing weights on SparseCore instead of co-sorting them on TensorCore."
        )
      if getattr(self.config, "moe_packed_routing_sort", False) and forced_routed_experts is None and packed_route_fits:
        iota_vma = (flatten_selected_experts_safe.astype(jnp.int32) * jnp.int32(0)).astype(jnp.uint32) + jnp.arange(
            num_route_slots, dtype=jnp.uint32
        )
        packed_route = (flatten_selected_experts_safe.astype(jnp.uint32) << jnp.uint32(20)) | iota_vma
        if (
            tc_offload_free
            and _return_sorted_weights
            and skip_token_gather
            and not bool(getattr(self.config, "moe_fused_gmm3d_overlap_dcoeffs_scatter", False))
        ):
          sorted_selected_experts, sorted_weights = _sort_packed_route_and_weights(
              packed_route,
              jnp.ravel(weights).astype(jnp.float32),
              _save_packed_routing_maps(self.config),
          )
        else:
          sorted_selected_experts = (jax.lax.sort(packed_route, is_stable=False) & jnp.uint32(0xFFFFF)).astype(jnp.int32)
          if _save_packed_routing_maps(self.config):
            sorted_selected_experts = adc.checkpoint_name(sorted_selected_experts, MOE_PACKED_ROUTING_MAPS)
      else:
        sorted_selected_experts = jnp.argsort(flatten_selected_experts_safe)
        if _save_packed_routing_maps(self.config):
          # Forced routing, or more than 2**20 route slots / 2**11 sort bins for the packed key.
          sorted_selected_experts = adc.checkpoint_name(sorted_selected_experts, MOE_PACKED_ROUTING_MAPS)

      if tc_offload_free and summed_expert_mask is not None:
        group_size = jnp.sum(summed_expert_mask, axis=tuple(range(summed_expert_mask.ndim - 1)), dtype=jnp.int32)
      else:
        group_size = jnp.bincount(flatten_selected_experts_safe, length=num_sort_bins)
      if _save_packed_routing_maps(self.config):
        group_size = adc.checkpoint_name(group_size, MOE_PACKED_ROUTING_MAPS)

      if skip_token_gather:
        # moe_use_fused_gmm3d: the fused expert kernels DMA the routed rows straight from the token buffer.
        sorted_inputs = None
      elif getattr(self.config, "moe_sc_gather_reduce", False) and not is_qarray:
        # As moe_use_direct_token_gather, with the backward top-k sum on SparseCore.
        sorted_inputs = sort_activations.gather_topk_rows(
            inputs_2d.astype(self.dtype), sorted_selected_experts, self.num_experts_per_tok
        )
      elif self.config.moe_use_direct_token_gather:
        if _use_moe_tc_kernel(self, "moe_tc_permute", is_qarray):
          # Gather tokens into expert-sorted order on the TensorCore (kernels/moe_combine_tc.py).
          with jax.named_scope("moe_permute"):
            sorted_inputs = moe_combine_tc.permute(
                inputs_2d.astype(self.dtype),
                sorted_selected_experts,
                group_size,
                self.num_experts_per_tok,
                block_tokens=self.config.moe_tc_permute_block_tokens,
                expert_chunks=self.config.moe_tc_permute_expert_chunks,
                col_chunks=self.config.moe_tc_permute_col_chunks,
            )
        else:
          sorted_inputs = _route_activations(inputs_2d, flatten_selected_experts_safe)
      elif is_qarray:
        # Keep unwrapped QArray payloads on the existing repeat/sort path.
        replicated_inputs_2d = jnp.repeat(inputs_2d, self.num_experts_per_tok, axis=0)
        sorted_inputs = _sort_activations(replicated_inputs_2d, sorted_selected_experts, use_custom_sort_vjp)
      else:
        # Gather and sort inputs directly without materializing `jnp.repeat(inputs_2d, K, axis=0)`.
        sorted_inputs = _gather_repeat_activations(
            inputs_2d,
            sorted_selected_experts,
            self.num_experts_per_tok,
            use_custom_sort_vjp,
        )
      if has_per_token_scale:
        sorted_scale_1d = ragged_gather_1d(
            scale_1d,
            sorted_selected_experts // self.num_experts_per_tok,
            sorted_selected_experts.shape[0],
            use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
            enforce_fallback=self.config.ragged_gather_fallback,
        )

      # Preserve integer/FP8 payload when inputs are QArray; avoid premature cast to self.dtype.
      if not is_qarray and sorted_inputs is not None:
        sorted_inputs = sorted_inputs.astype(self.dtype)

    num_tokens = bsz_times_seq_len * self.num_experts_per_tok
    use_truncated_buffer = use_ragged_in_permute and buffer_size is not None and buffer_size < num_tokens
    has_overflow = False
    max_load_ratio = None
    if use_ragged_in_permute and getattr(self.config, "moe_log_max_load_ratio", False):
      # group_size is the untruncated per-expert count of this EP group's (all-gathered) tokens,
      # so this is the load every shard of the group would receive with an unbounded buffer.
      balanced_load = (bsz_times_seq_len / num_expert_parallelism) * self.num_experts_per_tok
      max_load_ratio = max_expert_shard_load_ratio(group_size, num_expert_parallelism, balanced_load)
      if self.mesh is not None and self.mesh.axis_names:
        max_load_ratio = jax.lax.pmax(max_load_ratio, tuple(self.mesh.axis_names))
    if use_truncated_buffer:
      local_num_experts = self.num_experts // num_expert_parallelism
      shard_idx = jax.lax.axis_index(self._expert_parallelism_name) if num_expert_parallelism > 1 else 0
      experts_start = shard_idx * local_num_experts
      local_group_size = jax.lax.dynamic_slice_in_dim(
          group_size,
          experts_start,
          local_num_experts,
          axis=0,
      )
      has_overflow = jnp.sum(local_group_size) > buffer_size
      # Clamp local_group_size to buffer_size to ensure we don't exceed buffer
      # capacity by leveraging the helper _truncate_matrix.
      local_group_size = _truncate_matrix(local_group_size[:, None], buffer_size)[:, 0]
      if use_tc_sort and self.config.moe_tc_window_routing and (tag_fn := routing_tag_fn(self.config)):
        local_group_size = tag_fn(local_group_size)
      expert_indices = jnp.arange(local_num_experts)
      sorted_experts = jnp.repeat(
          expert_indices,
          repeats=local_group_size,
          total_repeat_length=buffer_size,
      )
    else:
      local_group_size = None
      expert_indices = jnp.arange(group_size.shape[0])
      sorted_experts = jnp.repeat(
          expert_indices,
          repeats=group_size,
          total_repeat_length=math.prod(selected_experts.shape),
      )

    # Reconstruct QArray with sorted qvalue payload and rank-matched global or per-row scale.
    if is_qarray and sorted_inputs is not None:
      if has_per_token_scale:
        scale_shape = (sorted_inputs.shape[0],) + (1,) * (sorted_inputs.ndim - 1)
        sorted_scale = jax.lax.stop_gradient(jnp.reshape(sorted_scale_1d, scale_shape))
      else:
        sorted_scale = jnp.reshape(inputs.scale, (1,) * sorted_inputs.ndim)
      sorted_inputs = dataclasses.replace(inputs, qvalue=sorted_inputs, scale=sorted_scale)

    ret = (
        sorted_inputs,
        sorted_selected_experts,
        weights,
        group_size,
        sorted_experts,
        lb_loss,
        bias_updates,
        local_group_size,
        has_overflow,
        max_load_ratio,
        topk_argsort_indices,
        tc_routing,
    )
    return (*ret, sorted_weights) if _return_sorted_weights else ret

  def unpermute(
      self,
      intermediate,
      sorted_selected_experts,
      weights,
      batch_size,
      sequence_length,
      use_custom_sort_vjp=True,
      group_sizes=None,
      topk_argsort_indices=None,
      tc_routing=None,
      tc_prescaled=False,
      tc_out_3d=False,
      sc_prescaled=False,
  ):
    """Unpermute tokens to original order and combine weights.

    With tc_out_3d (moe_tc_ragged_3d_dispatch), the TC combine stays in the (emb // 128, 128) layout and
    the result is (batch, seq, emb // 128, 128).

    With sc_prescaled (moe_sc_gather_reduce), the routing weights were applied before wo, so the combine is a plain
    top-k sum.
    """

    if tc_routing is not None:
      output = ring_ragged_unsort_tc(
          intermediate,
          tc_routing,
          self.num_experts_per_tok,
          jnp.ravel(weights).astype(jnp.float32),
          gather_block_size=self.config.moe_tc_ragged_gather_block_size,
          mask_padding=self.config.moe_tc_ragged_mask_padding,
          flatten_block_size=self.config.moe_tc_ragged_flatten_block_size,
          prescaled=tc_prescaled,
          out_3d=tc_out_3d,
      )
      if tc_out_3d:
        # Rows cover the EP-gathered batch (batch_size is the local batch), so the leading dim is inferred.
        return output.reshape(-1, sequence_length, *output.shape[1:]).astype(self.dtype)
    elif self.config.use_ragged_sort and self.config.use_ring_of_experts:
      local_num_experts = self.num_experts // self.get_expert_parallelism_size()
      # Build the flat routing weights in the same layout as
      # topk_argsort_revert_indices (i.e. the flat token×topk order before
      # sorting by expert). `weights` has shape (batch, seq, topk); flatten it.
      flat_weights = jnp.ravel(weights).astype(jnp.float32)
      output = ring_ragged_unsort(
          intermediate,
          group_sizes,
          sorted_selected_experts,
          self.num_experts_per_tok,
          local_num_experts,
          self._expert_parallelism_name,
          topk_weights=flat_weights,
          enforce_gather_fallback=self.config.ragged_gather_fallback,
          enforce_gather_reduce_fallback=self.config.ragged_gather_reduce_fallback,
          gather_flops_override=self.config.ragged_gather_cost_estimate_flops,
          gather_reduce_flops_override=self.config.ragged_gather_reduce_cost_estimate_flops,
          gather_bytes_accessed_override=self.config.ragged_gather_cost_estimate_bytes_accessed,
          gather_reduce_bytes_accessed_override=self.config.ragged_gather_reduce_cost_estimate_bytes_accessed,
          use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
          topk_argsort_indices=topk_argsort_indices,
          index_math=self.config.moe_routing_index_math,
          spread_masked_indices=self.config.ragged_unsort_spread_masked_indices,
      )
    elif sc_prescaled:
      output = sort_activations.unsort_and_sum(intermediate, sorted_selected_experts, self.num_experts_per_tok)
    elif _use_moe_tc_kernel(self, "moe_tc_combine"):
      # Fused TensorCore unpermute + top-k weighted sum (f32 accumulation; kernels/moe_combine_tc.py).
      combine_weights = (
          None
          if self.config.decoder_block == ctypes.DecoderBlockType.LLAMA4
          else jnp.reshape(weights, (-1, self.num_experts_per_tok))
      )
      with jax.named_scope("moe_combine"):
        output = moe_combine_tc.combine(
            intermediate,
            sorted_selected_experts,
            combine_weights,
            group_sizes,
            num_experts_per_tok=self.num_experts_per_tok,
            block_tokens=self.config.moe_tc_combine_block_tokens,
            expert_chunks=self.config.moe_tc_combine_expert_chunks,
            col_chunks=self.config.moe_tc_combine_col_chunks,
        )
    else:
      has_ep_fn = hasattr(self, "get_expert_parallelism_size")
      ep_size = self.get_expert_parallelism_size() if has_ep_fn else 1
      # Reshaping [tokens * k, emb] to [tokens, k, emb] splits TPU 8-sublane
      # tiles into materialized HBM relayouts when k % 8 != 0 (e.g. k=4 in
      # gpt-oss-120b), whereas [k, tokens, emb] keeps `tokens` sublane-aligned
      # as a zero-copy bitcast. Although 8-sublane tiling is TPU-specific, the
      # gate is intentionally not conditioned on `config.hardware`, so other
      # backends take the same transposed path when k % 8 != 0. Both layouts
      # are numerically identical, and the transposed layout was the only one on
      # every backend between PR #6091 and the EP=1 gate (no new path for GPU).
      tpu_sublane_size = 8
      use_transposed_combine = (
          ep_size > 1
          or getattr(self.config, "prefetch_fsdp_weights", False)
          or getattr(self.config, "moe_use_direct_token_gather", False)
          or self.num_experts_per_tok % tpu_sublane_size != 0
      )
      if use_transposed_combine:
        reshaped_weights = jnp.reshape(weights, (-1, self.num_experts_per_tok))
        reshaped_weights = reshaped_weights.T
        num_combine_tokens = reshaped_weights.shape[1]
        revert_indices = jnp.reshape(
            jnp.argsort(sorted_selected_experts),
            (-1, self.num_experts_per_tok),
        ).T.reshape(-1)
        # Inverse of `(argsort.reshape(B, K).T).reshape(-1)`: slot `p` maps to `(p % K) * B + p // K`.
        inv_revert_indices = (sorted_selected_experts % self.num_experts_per_tok) * num_combine_tokens + (
            sorted_selected_experts // self.num_experts_per_tok
        )
        unsort_intermediate = _sort_activations(
            intermediate,
            revert_indices,
            use_custom_sort_vjp,
            inv_sort_indices=inv_revert_indices,
        )
        reshaped_intermediate = jnp.reshape(
            unsort_intermediate,
            (self.num_experts_per_tok, num_combine_tokens, -1),
        )
      else:
        unsort_intermediate = _sort_activations(
            intermediate,
            jnp.argsort(sorted_selected_experts),
            use_custom_sort_vjp,
            inv_sort_indices=sorted_selected_experts,
        )
        reshaped_weights = jnp.reshape(weights, (-1, self.num_experts_per_tok))
        reshaped_intermediate = jnp.reshape(
            unsort_intermediate,
            (reshaped_weights.shape[0], self.num_experts_per_tok, -1),
        )
      with jax.named_scope("weight_sum"):
        if self.config.decoder_block == ctypes.DecoderBlockType.LLAMA4:
          # For Llama4, combine using weights of 1 for selected experts
          reshaped_weights = jnp.ones_like(reshaped_weights)
        if self.config.float32_weight_sum:
          reshaped_intermediate = reshaped_intermediate.astype(jnp.float32)
          reshaped_weights = reshaped_weights.astype(jnp.float32)
        if use_transposed_combine:
          mesh = getattr(self, "mesh", None)
          if isinstance(mesh, jax.sharding.AbstractMesh):
            mesh_platform = getattr(mesh.abstract_device, "platform", getattr(self.config, "hardware", "tpu"))
          elif mesh is not None and getattr(mesh, "devices", None) is not None and mesh.devices.size > 0:
            mesh_platform = mesh.devices.flat[0].platform
          else:
            mesh_platform = getattr(self.config, "hardware", "tpu")
          if mesh_platform == "tpu" and 2 <= self.num_experts_per_tok <= 4:
            # For narrow sublane extents (K in {2, 3, 4}) on TPU, lower the
            # transposed (K, B, E) top-k weighted sum directly as
            # broadcast-multiply and a sum over K rather than a no-free-RHS-dim
            # dot_general ("KBE,KB -> BE"). Emitting multiply + reduce directly
            # avoids a post-layout dot strength-reduction and narrow-sublane
            # reduce relayout tiling mismatch on TPU7x, while keeping CPU/GPU
            # (where dot_general accumulates in fp32 and matches "BKE,BK -> BE")
            # and TPU K = 1 / K >= 5 on einsum with config.matmul_precision.
            output = jnp.sum(reshaped_intermediate * reshaped_weights[:, :, None], axis=0)
          else:
            matmul_precision = jax.lax.Precision(self.config.matmul_precision)
            output = jnp.einsum(
                "KBE,KB -> BE",
                reshaped_intermediate,
                reshaped_weights,
                precision=matmul_precision,
            )
        else:
          matmul_precision = jax.lax.Precision(self.config.matmul_precision)
          output = jnp.einsum(
              "BKE,BK -> BE",
              reshaped_intermediate,
              reshaped_weights,
              precision=matmul_precision,
          )
    return output.reshape(batch_size, sequence_length, -1).astype(self.dtype)

  @staticmethod
  def _maybe_truncate_local_group_size(
      all_shard_local_sizes: jax.Array,
      buffer_size: int,
      ragged_buffer_factor: float,
  ) -> jax.Array:
    """Optionally truncates the local group sizes if ragged_buffer_factor > 0.0.

    When ragged_buffer_factor > 0, the receiver buffer has a fixed capacity
    (buffer_size). Due to routing imbalance, some shards might receive more
    tokens
    than this capacity. We use a prefix sum to deterministically truncate the
    received tokens on all shards, ensuring we don't write out of bounds.
    """
    if ragged_buffer_factor > 0.0:
      flat_sizes = all_shard_local_sizes.reshape(-1)
      cumsum = jnp.cumsum(flat_sizes)
      clamped_cumsum = jnp.minimum(cumsum, buffer_size)
      clamped_cumsum_extended = jnp.concatenate([jnp.zeros((1,), dtype=clamped_cumsum.dtype), clamped_cumsum])
      truncated_flat_sizes = jnp.diff(clamped_cumsum_extended)
      truncated_all_shard_local_sizes = truncated_flat_sizes.reshape(all_shard_local_sizes.shape)
      return jnp.sum(truncated_all_shard_local_sizes, axis=0)
    else:
      return jnp.sum(all_shard_local_sizes, axis=0)

  @staticmethod
  def _local_expert_routing_inputs(
      inputs_rows: int,
      global_group_sizes: jax.Array,
      local_expert_size: int,
      shard_index: jax.Array | int,
      ragged_buffer_factor: float,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes truncated `local_group_size`, per-row `expert_indices`, and `valid_count` for an EP shard."""
    all_shard_local_sizes = jax.lax.dynamic_slice_in_dim(
        global_group_sizes,
        shard_index * local_expert_size,
        local_expert_size,
        axis=1,
    )
    local_sizes = all_shard_local_sizes.reshape(-1)
    local_group_size = RoutedMoE._maybe_truncate_local_group_size(
        all_shard_local_sizes, inputs_rows, ragged_buffer_factor
    )
    exclusive_repeats = jnp.roll(local_sizes, shift=1).at[0].set(0)
    scatter_indices = jnp.cumsum(exclusive_repeats)
    block_split_indicators = jnp.zeros((inputs_rows,), dtype=jnp.int32).at[scatter_indices].add(1, mode="drop")
    chunk_idx = jnp.cumsum(block_split_indicators) - 1
    valid_count = jnp.sum(local_group_size)
    expert_indices = jnp.where(
        jnp.arange(inputs_rows, dtype=jnp.int32) < valid_count,
        jnp.mod(chunk_idx, local_expert_size),
        local_expert_size,
    )
    return local_group_size, expert_indices, valid_count

  @staticmethod
  def local_permute(
      inputs,
      global_group_sizes,
      local_expert_size,
      shard_index,
      is_offset=False,
      global_sorted_experts=None,
      use_custom_sort_vjp=True,
      use_ragged_sort=False,
      ragged_buffer_factor=-1.0,
      use_single_sparsecore=False,
      zero_tail=True,
  ):
    """Permutes tokens locally within an expert shard.

    This function prepares the input tokens for processing by the experts
    located
    on the current shard. It groups the tokens by their assigned local expert
    index (0 to local_expert_size - 1).

    Args:
      inputs: The input data (tokens) assigned to the experts on this shard.
        Shape `[tokens, emb_dim]`.
      global_group_sizes: The count of tokens assignments for each global expert
        across all the batch shards. Shape `[num_batch_shards, num_experts].
      local_expert_size: The number of experts handled by the current shard.
      shard_index: The index of the current expert shard (0 to
        num_expert_parallelism - 1).
      is_offset: If True, assumes `inputs` are pre-sorted by global expert ID
        and selects the slice relevant to this shard's assigned experts. If
        False, assumes that `inputs` corresponding to the shard's experts start
        from the beginning of the tensor but need to be permuted by expert ID.
      global_sorted_experts: Global expert IDs for the `inputs` used when
        `is_offset` is True. Shape `[total_tokens_for_this_shard]`.
      use_custom_sort_vjp: Whether to use the explicit custom-VJP gather/scatter
        for the standard sort path. Ignored when `use_ragged_sort=True`.
      use_ragged_sort: When True, use the Pallas ragged-gather kernel
        (`a2a_ragged_sort`) to sort only the valid prefix of `inputs`. The
        ragged buffer can be much larger than the actually-routed token count,
        so this avoids touching the padded tail in both forward and backward.

    Returns:
      A tuple containing:
        sorted_inputs: Input data permuted local expert ID.
        sorted_indices: Indices used to permute the inputs.
        local_group_size: Number of tokens assigned to each local expert on this
          shard.
        sorted_experts_ids: expert ID corresponding to each token of the permuted
        inputs.
    """

    if is_offset:
      all_shard_local_sizes = jax.lax.dynamic_slice_in_dim(
          global_group_sizes,
          shard_index * local_expert_size,
          local_expert_size,
          axis=1,
      )
      local_group_size = RoutedMoE._maybe_truncate_local_group_size(
          all_shard_local_sizes, inputs.shape[0], ragged_buffer_factor
      )
      divided_assignments = jnp.floor_divide(global_sorted_experts, local_expert_size)
      expert_indices = jnp.where(
          divided_assignments == shard_index,
          jnp.mod(global_sorted_experts, local_expert_size),
          local_expert_size,
      )
    else:
      local_group_size, expert_indices, _ = RoutedMoE._local_expert_routing_inputs(
          inputs.shape[0],
          global_group_sizes,
          local_expert_size,
          shard_index,
          ragged_buffer_factor,
      )

    sorted_indices = jnp.argsort(expert_indices)
    if use_ragged_sort:
      # `sorted_indices[:valid_end]` packs this shard's `local_group_size.sum()`
      # valid rows into the output prefix (the remainder is padding). For
      # `is_offset=False`, valid input rows also occupy `[0, valid_end)`, so
      # `prefix_only=True` restricts both forward and backward gathers to
      # `[0, valid_end)`. For `is_offset=True`, valid input rows can be
      # non-prefix, so `prefix_only=False` gathers over `[0, n)` in backward.
      valid_end = jnp.sum(local_group_size).astype(jnp.int32)
      sorted_inputs = a2a_ragged_sort(
          inputs,
          sorted_indices,
          valid_end,
          use_single_sparsecore=use_single_sparsecore,
          prefix_only=not is_offset,
          zero_tail=zero_tail,
      )
    else:
      sorted_inputs = _sort_activations(inputs, sorted_indices, use_custom_sort_vjp)
    sorted_experts_ids = expert_indices[sorted_indices]
    return (
        sorted_inputs,
        sorted_indices,
        local_group_size,
        sorted_experts_ids,
    )

  @staticmethod
  def local_permute_tc(
      inputs,
      global_group_sizes,
      local_expert_size,
      shard_index,
      *,
      ragged_buffer_factor=-1.0,
      mask_padding=True,
      keep_3d=False,
      gather_block_size=1024,
      reduce_block_size=896,
      flatten_block_size=0,
      is_tpu=True,
      tag_routing_fn=None,
  ):
    """TensorCore local permutation that reads the all-to-all output in `(rows, emb // 128, 128)` layout."""
    local_group_size, expert_indices, valid_count = RoutedMoE._local_expert_routing_inputs(
        inputs.shape[0],
        global_group_sizes,
        local_expert_size,
        shard_index,
        ragged_buffer_factor,
    )
    sorted_inputs, local_routing, _ = local_ep_ragged_sort_tc(
        inputs,
        expert_indices[:, None],
        num_local_experts=local_expert_size,
        expert_start=0,
        topk=1,
        buffer_size=None,
        ep_valid=jnp.arange(inputs.shape[0]) < valid_count,
        gather_block_size=gather_block_size,
        reduce_block_size=reduce_block_size,
        mask_padding=mask_padding,
        flatten_block_size=0 if keep_3d else flatten_block_size,
        keep_3d=keep_3d,
        is_tpu=is_tpu,
        tag_routing_fn=tag_routing_fn,
    )
    sorted_indices = local_routing.tc_routing.slot_order
    sorted_experts_ids = expert_indices[sorted_indices]
    return (
        sorted_inputs,
        sorted_indices,
        local_group_size,
        sorted_experts_ids,
        local_routing.tc_routing,
    )

  @staticmethod
  def get_all_to_all_params(
      all_shards_group_sizes,
      shard_id,
      num_expert_parallelism,
      is_batch_sharded=True,
      ragged_buffer_factor=-1.0,
      buffer_size=None,
      is_dispatch=True,
  ):
    """Generates input offsets, send sizes, output offsets, and receive sizes used for ragged_all_to_all."""

    class TransformStrategy(enum.Enum):
      INPUT_OFFSET = enum.auto()
      SEND_SIZE = enum.auto()
      OUTPUT_OFFSET = enum.auto()
      RECV_SIZE = enum.auto()

    def transform_array(input_array, shard_id, strategy, is_batch_sharded):
      """Transforms the input array based on the specified strategy."""
      # Prepares it for the usage with `ragged_all_to_all` API. The
      # transformation determines how data is sent and received between shards.
      if is_batch_sharded:
        if strategy == TransformStrategy.INPUT_OFFSET:
          # Index of input array for the send
          local_array = input_array[shard_id]
          return jnp.concatenate((jnp.array([0]), jnp.cumsum(local_array)[:-1]))
        elif strategy == TransformStrategy.SEND_SIZE:
          # Size of input array for the send
          return input_array[shard_id]
        elif strategy == TransformStrategy.OUTPUT_OFFSET:
          # Received index in the target output
          zero_row = jnp.zeros((1,) + input_array.shape[1:], dtype=input_array.dtype)
          array_with_zeros = jnp.concatenate((zero_row, input_array), axis=0)
          cumulated_array = jnp.cumsum(array_with_zeros, axis=0, dtype=input_array.dtype)
          return cumulated_array[shard_id]
        elif strategy == TransformStrategy.RECV_SIZE:
          # Received size in the target output
          return input_array[:, shard_id]
        else:
          raise ValueError(f"Unknown transform array strategy: {strategy}")

      # If the batch is unsharded then we send the same data slice to all other
      # shards. We also assume each shard will have the local processed inputs
      # sorted to start from index 0. Finally, len(input_array.shape) == 1 since
      # there is only one batch shard.
      else:
        if strategy == TransformStrategy.INPUT_OFFSET:
          # The data on each shard always starts at 0.
          return jnp.zeros(num_expert_parallelism, dtype=input_array.dtype)
        elif strategy == TransformStrategy.SEND_SIZE:
          # The send amount is always the amount of data the current expert
          # shard needs to process.
          return jnp.repeat(input_array[shard_id], num_expert_parallelism)
        elif strategy == TransformStrategy.OUTPUT_OFFSET:
          # The offset in each shard will just be the start of the group which
          # that shard is responsible for.
          output_offset = jnp.concatenate((jnp.array([0]), jnp.cumsum(input_array[:-1])))[shard_id]
          return jnp.repeat(output_offset, num_expert_parallelism)
        # The amount that each shard receives from all other shards is
        # equivalent to the group sizes (aka input_array).
        elif strategy == TransformStrategy.RECV_SIZE:
          # Received size in the target output
          return input_array
        else:
          raise ValueError(f"Unknown transform array strategy: {strategy}")

    if ragged_buffer_factor > 0.0:
      assert buffer_size is not None
      truncated_all_shards_group_sizes = _truncate_matrix(all_shards_group_sizes, buffer_size)

      if is_dispatch:
        # For input_offsets, we use the untruncated group sizes because the
        # sender's buffer still contains all tokens (including dropped ones).
        input_offsets = transform_array(
            all_shards_group_sizes,
            shard_id,
            TransformStrategy.INPUT_OFFSET,
            is_batch_sharded,
        )
        # For send/recv sizes and output_offsets, we use truncated group sizes
        # to ensure we don't write out of bounds of the receiver's capacity.
        send_sizes = transform_array(
            truncated_all_shards_group_sizes,
            shard_id,
            TransformStrategy.SEND_SIZE,
            is_batch_sharded,
        )
        output_offsets = transform_array(
            truncated_all_shards_group_sizes,
            shard_id,
            TransformStrategy.OUTPUT_OFFSET,
            is_batch_sharded,
        )
        recv_sizes = transform_array(
            truncated_all_shards_group_sizes,
            shard_id,
            TransformStrategy.RECV_SIZE,
            is_batch_sharded,
        )
      else:
        transposed_all_shards = jnp.transpose(all_shards_group_sizes)
        transposed_truncated = jnp.transpose(truncated_all_shards_group_sizes)

        # In combine stage, the roles are reversed:
        # input_offsets/sizes and recv_sizes use truncated parameters because
        # the combine sender buffer (dispatch receiver buffer) is packed.
        input_offsets = transform_array(
            transposed_truncated,
            shard_id,
            TransformStrategy.INPUT_OFFSET,
            is_batch_sharded,
        )
        send_sizes = transform_array(
            transposed_truncated,
            shard_id,
            TransformStrategy.SEND_SIZE,
            is_batch_sharded,
        )
        # output_offsets use untruncated parameters because we write back
        # to their original untruncated positions.
        output_offsets = transform_array(
            transposed_all_shards,
            shard_id,
            TransformStrategy.OUTPUT_OFFSET,
            is_batch_sharded,
        )
        recv_sizes = transform_array(
            transposed_truncated,
            shard_id,
            TransformStrategy.RECV_SIZE,
            is_batch_sharded,
        )
    else:
      matrix = all_shards_group_sizes if is_dispatch else jnp.transpose(all_shards_group_sizes)
      input_offsets = transform_array(
          matrix,
          shard_id,
          TransformStrategy.INPUT_OFFSET,
          is_batch_sharded,
      )
      send_sizes = transform_array(
          matrix,
          shard_id,
          TransformStrategy.SEND_SIZE,
          is_batch_sharded,
      )
      output_offsets = transform_array(
          matrix,
          shard_id,
          TransformStrategy.OUTPUT_OFFSET,
          is_batch_sharded,
      )
      recv_sizes = transform_array(
          matrix,
          shard_id,
          TransformStrategy.RECV_SIZE,
          is_batch_sharded,
      )

    return input_offsets, send_sizes, output_offsets, recv_sizes

  def transform_bias(self, experts_index, *biases):
    """Selects bias values for a variable number of bias tensors based on chosen experts."""
    if self.config.hardware == "tpu":
      return _one_hot_bias_lookup(experts_index, *biases)
    return tuple(None if bias is None else bias[experts_index] for bias in biases)

  def get_ragged_buffer_factor(self):
    """Reads ragged_buffer_factor for this module.

    A per-graphdef `ragged_buffer_factor_override` (set post-construction on the first-phase graphdef via
    first_phase_ragged_buffer_factor, or on the eval graphdef via eval_ragged_buffer_factor) wins when it is > 0.
    Otherwise `eval_ragged_buffer_factor` is used under eval axis rules, and `ragged_buffer_factor` elsewhere.
    """
    override = getattr(self, "ragged_buffer_factor_override", None)
    if override is not None and override > 0:
      return override
    if max_utils.is_eval(self.config):
      return self.config.eval_ragged_buffer_factor
    return self.config.ragged_buffer_factor

  @staticmethod
  def get_ragged_buffer_size(local_batch, ep_degree, global_experts, top_k, ragged_buffer_factor):
    """Calculates the token batch size of the ragged buffer.
    When explicitly setting ragged_buffer_factor>0, this is balanced_size * ragged_buffer_factor, which can drop tokens.
    Otherwise this will be worst case size to ensure no dropping.

    Inputs:
      local_batch: local token batch (batch*seq blown up by top_k) shard on this device (e.g. inside shard_map)
      ep_degree: degree of expert parallelism, generally equal to ici_expert_parallelism
      global_experts: unsharded expert count, e.g. 256 for deepseek
      top_k: aka num_experts_per_tok, 8 for deepseek.
      ragged_buffer_factor: When set > 0, the buffer is balanced_size * ragged_buffer_factor.
        The value 1.0 will be dropless only in the perfectly balanced case, else tokens will be dropped.
    Outputs:
      The ragged buffer's token batch size.
    """
    balanced_size = local_batch
    if ragged_buffer_factor > 0.0:
      # This will drop tokens if the true distribution exceeds this buffer.
      return int(balanced_size * ragged_buffer_factor)
    else:
      # Worst case
      # Either determined by degree of EP, or can be less when num_local_exp is smaller than top_k:
      # Example: If we have 4 EP shards, top_k=8, and experts=256 (deepseek), then worst case is
      # all tokens in our EP replica get routed to a single shard, e.g. rank 0 - thus is |EP|=4x larger than perfectly
      # balanced. However if we use EP=128, then there are only 256/128 = 2 local experts, and thus at most in an EP
      # replica group only the 2 experts of top_k=8 can be chosen, so at most 1/4 of all tokens goes to the most
      # popular shard. Thus the imbalance factor goes like |EP|/(top_k/local_exp) = 128/4 = 32.
      # In general for local_experts < top_k (e.g. |EP|>32), the balance will go as
      # EP * local_experts / top_k = EP * (global_exp/EP) / top_k = global_exp / top_k.
      # This is constant as a function of the model - e.g. for deepseek the imbalance is never worse than
      # 256 exp / 8 top_k = 32. In practice the imbalance should be much less and potentially can use
      # ragged_buffer_factor set to >1  e.g. 3.0, and likely have no dropping (not guaranteed)
      worst_case_factor = min(ep_degree, global_experts / top_k)
      return int(balanced_size * worst_case_factor)

  def get_dropless_fallback_num_chunks(self, seq_len, n_chunks):
    """Chunk count for the in-layer dropless branch, or None if the ragged buffer can never overflow.

    A dropless chunk allocates EP * balanced rows versus factor * balanced for the capped path, so
    n_chunks * EP / factor chunks (rounded up to a divisor of seq_len) keep the fallback's per-chunk
    buffer, and hence peak HBM, no larger than the capped path's.
    """
    ep = self.get_expert_parallelism_size()
    factor = self.get_ragged_buffer_factor()
    num_experts = getattr(self, "num_experts", self.config.num_experts)
    if factor <= 0.0 or factor >= min(ep, num_experts / self.num_experts_per_tok):
      return None
    target = min(math.ceil(n_chunks * ep / factor), seq_len)
    return next(d for d in range(target, seq_len + 1) if seq_len % d == 0)

  def _check_ragged_overflow(
      self,
      logits,
      pre_bias_logits,
      rngs,
      input_ids,
      forced_routed_experts,
      n_chunks,
      per_expert_scale=None,
      token_mask=None,
      fold_expert_scale=False,
  ):
    """Returns True if permute()'s ragged buffer would overflow for any chunk on any EP shard.

    Counts this device's (token, k) pairs per chunk per destination EP shard, all-reduces the counts
    over EP (what each shard receives after the all-gather) and compares them with the buffer size.
    """
    num_ep = self.get_expert_parallelism_size()
    _, selected_experts = self.get_topk(
        logits,
        pre_bias_logits,
        rngs,
        input_ids,
        forced_routed_experts,
        per_expert_scale=per_expert_scale,
        token_mask=token_mask,
        fold_expert_scale=fold_expert_scale,
    )
    batch, seq_len, top_k = selected_experts.shape
    # Forced-routing and token_mask padding (-1) maps to no shard, so one_hot gives it an all-zero row.
    target_shard = selected_experts // (self.num_experts // num_ep)
    counts = jax.nn.one_hot(target_shard, num_ep, dtype=jnp.int32)
    counts = counts.reshape(batch, n_chunks, -1, num_ep).sum(axis=(0, 2))  # [n_chunks, EP]
    if num_ep > 1:
      counts = jax.lax.psum(counts, self._expert_parallelism_name)
    buffer_size = self.get_ragged_buffer_size(
        batch * (seq_len // n_chunks) * top_k, num_ep, self.num_experts, top_k, self.get_ragged_buffer_factor()
    )
    overflow = jnp.any(counts > buffer_size).astype(jnp.int32)
    return jax.lax.psum(overflow, tuple(self.mesh.axis_names)) > 0

  def sparse_matmul(
      self,
      inputs,
      gate_logits,
      pre_bias_logits,
      w0_kernel,
      w1_kernel,
      wo_kernel,
      w0_bias,
      w1_bias,
      wo_bias,
      input_ids=None,
      forced_routed_experts=None,
      token_mask=None,
      moe_qwag_weight_amax=None,
      fold_expert_scale=False,
      image_mask=None,
      _batch_split_dispatched=None,
      fp8_fake_quant_at_gather=None,
  ):
    """Perform sparse matrix multiplication of inputs and Experts.

    `token_mask` (batch, sequence) bool, True for real tokens, is threaded next to `forced_routed_experts`
    (one dim fewer: no expert axis) down to get_topk and the load-balance loss; see get_topk.
    """

    def fwd_tile(name):
      """Reads a forward GMM tile size, preferring `eval_*` under eval axis rules."""
      return getattr(self.config, f"eval_{name}" if max_utils.is_eval(self.config) else name)

    fusion_mode = self.config.moe_gmm_fusion_mode
    if fusion_mode != "none" and self.get_tensor_parallelism_size() > 1:
      raise ValueError(
          f"moe_gmm_fusion_mode={fusion_mode!r} requires tensor parallelism = 1, "
          f"got {self.get_tensor_parallelism_size()}."
      )
    use_wi_fused_swiglu = fusion_mode in ("swiglu_fwd", "swiglu_fwd_bwd", "full") and self.config.hardware != "cpu"
    use_wo_fused_dswiglu = fusion_mode in ("swiglu_fwd_bwd", "full") and self.config.hardware != "cpu"
    use_router_grad_from_wo_input = fusion_mode == "full"

    def jax_ragged_dot_gmm(inputs, kernel, tiling, group_sizes, expert_assignments, padding_amount):
      """Execute jax.lax.ragged_dot, with potential quantization"""
      m, k, n = inputs.shape[0], inputs.shape[1], kernel.shape[2]
      # Clamps the tile size using the minimum
      tiling = (
          min(tiling[0], m),
          min(tiling[1], k),
          min(tiling[2], n),
      )
      rhs_inputs = kernel
      if isinstance(kernel, aqt.QTensor):
        if kernel.bias or kernel.sparsity_mask or len(kernel.scale) > 1:
          raise ValueError("Unsupported usecase for ragged_dot with quantized kernel.")
        rhs_inputs = kernel.qvalue
      if self.config.quantization and self.config.use_qwix_quantization:
        # Use full contraction for QWIX quantization to allow quantization
        # fusion (max reduce over contracting dimension).
        tiling = (tiling[0], k, tiling[2])

      is_tpu = self.mesh.devices.flat[0] == "tpu"
      # TPU needs random mosaic_fusion_group; GPU/CPU needs deterministic ID for autotuner sync
      mosaic_group_id = f"{random.randint(0, 1000000000)}" if is_tpu else "0"
      with set_xla_metadata(
          ragged_dot_tiling=",".join([str(t) for t in tiling]),
          mosaic_fusion_group=mosaic_group_id,
      ):
        output = jax.lax.ragged_dot(
            lhs=inputs,
            rhs=rhs_inputs,
            group_sizes=group_sizes,
            preferred_element_type=self.dtype,
        )
      if isinstance(kernel, aqt.QTensor):
        # Multiply outputs by the kernely scale
        scales = jnp.take(kernel.scale[0].squeeze(), indices=expert_assignments, axis=0, mode="clip")
        if padding_amount > 0:
          scales = jax.lax.pad(
              scales,
              jnp.array(0.0, dtype=scales.dtype),
              [(0, padding_amount, 0), (0, 0, 0)],
          )
        output *= scales
      return output

    def get_tokamax_group_sizes(group_sizes, inputs, _kernel):
      if self.config.quantization and self.config.use_qwix_quantization:
        return group_sizes
      elif self.config.attention in ("vllm_rpa", "vllm_batched_rpa"):
        return group_sizes
      else:
        return tokamax.RaggedDotGroupSizes(
            group_sizes,
            inputs.shape[0],
        )

    def get_quantization_dtypes():
      # AQT describes its numerics through a `quant_dg`, while the fp8 schemes just name the
      # dtype they quantize to. Under qwix there is no quantization object here at all, and
      # the gmm takes its rule from the qwix rule instead.
      if self.quant is not None and not isinstance(self.quant, quantizations.ServeFp8WeightQuantization):
        quant_dg = getattr(self.quant, "quant_dg", None)
        if quant_dg is not None:
          return quant_dg.fwd.dg_quantizer.lhs.numerics.get_dtype(), quant_dg.fwd.dg_quantizer.rhs.numerics.get_dtype()
        quantize_dtype = getattr(self.quant, "quantize_dtype", None)
        return quantize_dtype, quantize_dtype
      return None, None

    def localize_groups(inputs, num_local_groups, group_sizes, group_offset):
      """Moves the rows of groups [group_offset, group_offset + num_local_groups) to the front of `inputs`.

      Backends without a `group_offset` read their groups from row 0. Returns `(inputs, local_group_sizes,
      row_start)`, where `row_start` is the shift for `jnp.roll(output, row_start, axis=0)`, or `None` when
      `group_offset` is statically 0.
      """
      start = 0 if group_offset is None else group_offset
      local_group_sizes = jax.lax.dynamic_slice_in_dim(group_sizes, start, num_local_groups)
      if isinstance(start, int) and start == 0:
        return inputs, local_group_sizes, None
      row_start = jnp.sum(jnp.where(jnp.arange(group_sizes.shape[0]) < start, group_sizes, 0))
      return jnp.roll(inputs, -row_start, axis=0), local_group_sizes, row_start

    def te_grouped_dense_gmm(inputs, kernel, group_sizes, group_offset, bias=None):
      """Grouped GEMM via TransformerEngine `grouped_dense` (custom VJP).

      Group sizes are passed as routed, so TE walks only the rows that actually
      hold tokens and skips the ragged-buffer padding.

      When TE v2 is available (unquantized bfloat16 on SM90-SM110 with cuBLAS
      13.3+, or 13.4+ on SM90), execution is fully device-side with no D2H copy
      or stream sync. Because TE v2 falls back to v1 when given a bias and leaves
      rows past `sum(group_sizes)` uninitialized in both forward output and
      backward dgrad, we pass `bias=None`, apply per-expert bias in JAX after the
      GEMM, and mask tail rows on both `inputs` and `output` with `jnp.where`
      (which also zeroes tail cotangents and uninitialized dgrad rows in VJP).
      TE v1 copies group_sizes D2H inside the FFI and requires one local device
      per process.
      """
      # pylint: disable=import-outside-toplevel
      from transformer_engine.jax.dense import grouped_dense

      inputs, te_group_sizes, row_start = localize_groups(inputs, kernel.shape[0], group_sizes, group_offset)
      # TE asserts lhs.dtype == rhs.dtype and reuses that dtype in its custom VJP,
      # so a wider `preferred_element_type` also fails in the backward pass. The
      # GPT-OSS GLU can hand `wo` f32 activations while the experts stay bf16;
      # jax.lax.ragged_dot tolerates that mix, TE does not, so narrow everything
      # to one dtype and restore self.dtype on the output.
      out_dtype = jnp.dtype(self.dtype)
      compute_dtype = maxtext_types.te_grouped_gemm_compute_dtype(kernel.dtype, inputs.dtype, out_dtype)
      use_v2 = maxtext_types.is_te_grouped_gemm_v2_supported(compute_dtype)
      if use_v2:
        maxtext_types.validate_te_grouped_gemm_v2_runtime()
      elif self.mesh is not None and len(self.mesh.local_devices) > 1:
        raise ValueError(
            "use_te_grouped_gemm=True requires one local device per process "
            f"(got {len(self.mesh.local_devices)} local devices in the mesh) when TransformerEngine v2 "
            f"grouped GEMM is unavailable (compute_dtype={compute_dtype}). "
            "Launch with one GPU per rank (e.g. tools/orchestration/gpu_per_device_run.sh)."
        )
      inputs = jax.lax.convert_element_type(inputs, compute_dtype)
      kernel = jax.lax.convert_element_type(kernel, compute_dtype)
      te_group_sizes = te_group_sizes.astype(jnp.int32)
      if bias is not None:
        bias = jax.lax.convert_element_type(bias, compute_dtype)
      if use_v2:
        valid_rows = (jnp.arange(inputs.shape[0], dtype=jnp.int32) < jnp.sum(te_group_sizes, dtype=jnp.int32))[:, None]
        zero = jnp.zeros((), dtype=compute_dtype)
        # Zero padding inputs and ensure VJP zeroes uninitialized dgrad tail rows.
        inputs = jnp.where(valid_rows, inputs, zero)
      output = grouped_dense(
          inputs,
          kernel,
          te_group_sizes,
          contracting_dims=((1,), (1,)),
          bias=None if use_v2 else bias,
          preferred_element_type=compute_dtype,
      )
      if use_v2:
        if bias is not None:
          seg_ids = jnp.repeat(
              jnp.arange(kernel.shape[0], dtype=jnp.int32),
              te_group_sizes,
              total_repeat_length=inputs.shape[0],
          )
          output = output + bias[seg_ids]
        # Zero uninitialized output/tail-bias rows and tail cotangents to dbias/dgrad/wgrad.
        output = jnp.where(valid_rows, output, zero)
      if row_start is not None:
        output = jnp.roll(output, row_start, axis=0)
      return jax.lax.convert_element_type(output, out_dtype)

    def extract_vma(tensor):
      # Extract underlying array from QArray to inspect sharding annotation string.
      if isinstance(tensor, qpl.QArray):
        tensor = tensor.qvalue
      # Parses the varying mesh axes from JAX's type string for a tensor inside shard_map.
      # jax.typeof(t) renders as e.g. 'f32[128,256]{V:(expert, fsdp)}'; this extracts
      # ('expert', 'fsdp'). Returns () if the tensor has no varying axes.
      type_str = str(jax.typeof(tensor))
      if "{V:" in type_str:
        start = type_str.index("{V:") + 3
        end = type_str.index("}", start)
        vma_content = type_str[start:end].strip("()")
        return tuple(sorted(a.strip() for a in vma_content.split(",")))
      return tuple()

    def gmm(
        inputs,
        kernel,
        tiling,
        group_sizes,
        expert_assignments,
        weight_gather_axes,
        group_offset,
        partial_sum=None,
        return_lhs=False,
        return_rhs=False,
        out_is_3d=False,
        tc_routing=None,
        tc_unsort_cfg=None,
        bias=None,
        rhs_amax=None,
        fwd_rhs_buffer_count=None,
        rhs_transposed_anchor=None,
    ):
      is_native_kernel = isinstance(kernel, qpl.QArray)
      if self.config.megablox and not self.config.use_tokamax_gmm and not self.config.moe_quantize_token_all_gather:
        lhs_vma_axes = extract_vma(inputs)
        rhs_vma_axes = extract_vma(kernel.qvalue if is_native_kernel else kernel)
      else:
        lhs_vma_axes = tuple()
        rhs_vma_axes = tuple()
      if inputs.shape[0] != expert_assignments.shape[0]:
        raise ValueError("The number of input tokens must match the number of expert assignments!")

      if self.config.use_te_grouped_gemm:
        if (
            return_lhs
            or return_rhs
            or out_is_3d
            or tc_unsort_cfg is not None
            or fwd_rhs_buffer_count is not None
            or rhs_transposed_anchor is not None
        ):
          raise NotImplementedError(
              "use_te_grouped_gemm does not support return_lhs, return_rhs, out_is_3d, a fused TC unsort,"
              " fwd_rhs_buffer_count or rhs_transposed_anchor "
              f"(got {return_lhs=}, {return_rhs=}, {out_is_3d=}, tc_unsort={tc_unsort_cfg is not None},"
              f" {fwd_rhs_buffer_count=}, has_rhs_transposed_anchor={rhs_transposed_anchor is not None})."
          )
        # Highest priority when the flag is on. Skip megablox/tokamax tile padding:
        # TE walks only sum(group_sizes) rows, and te_grouped_dense_gmm handles v2 tail
        # masking, post-GEMM bias, and dtype unification (f32 acts vs bf16 weights).
        output = te_grouped_dense_gmm(inputs, kernel, group_sizes, group_offset, bias)
        if partial_sum is not None:
          output = output + partial_sum
        return output

      tokamax_group_sizes = get_tokamax_group_sizes(group_sizes, inputs, kernel)
      orig_inputs_shape = inputs.shape  # save shape of inputs before potentially padding.
      # Pad underlying qvalue (and per-row scale, if dynamic) to tile size boundaries.
      if isinstance(inputs, qpl.QArray):
        padded_qval, padding_amount = max_utils.maybe_pad(inputs.qvalue, fwd_tile("wi_tile_fwd_batch_seq"))
        padded_scale = (
            max_utils.maybe_pad(inputs.scale, fwd_tile("wi_tile_fwd_batch_seq"))[0]
            if inputs.scale.size > 1
            else inputs.scale
        )
        inputs = dataclasses.replace(inputs, qvalue=padded_qval, scale=padded_scale)
      else:
        inputs, padding_amount = max_utils.maybe_pad(inputs, fwd_tile("wi_tile_fwd_batch_seq"))
      if padding_amount > 0 and partial_sum is not None:
        partial_sum = jnp.pad(partial_sum, ((0, padding_amount),) + ((0, 0),) * (partial_sum.ndim - 1))
      if not isinstance(inputs, qpl.QArray):
        inputs = inputs.astype(self.dtype)
      if not is_native_kernel:
        kernel = kernel.astype(self.dtype)
      lhs_quantize_dtype, rhs_quantize_dtype = get_quantization_dtypes()

      # Interpret the megablox Pallas kernel only when the TARGET is NOT TPU (CPU or GPU,
      # e.g. equiv_chunk_test executing locally). During train_compile the local backend is
      # CPU (JAX_PLATFORMS=cpu) but self.mesh targets tpu7x -> compile natively; interpret
      # mode on a TPU target breaks check_vma and bloats HBM temporaries.
      mesh_platform = (
          getattr(self.mesh.abstract_device, "platform", self.config.hardware)
          if isinstance(self.mesh, jax.sharding.AbstractMesh)
          else self.mesh.devices.flat[0].platform
      )
      megablox_interpret = mesh_platform != "tpu"

      # We support various implementations for gmm - TE grouped_dense, tokamax gmm (v1, v2),
      # older forked megablox, or jax.lax.ragged_dot.
      # Determine whether we can use: tokamax gmm v1 (quantized)
      # Pre-quantized QArray inputs must route through gmm_v2 custom VJP.
      is_tokamax_v1_unquantized = (
          self.config.use_tokamax_gmm
          and not self.config.quantization
          and not self.config.use_gmm_v2
          and not isinstance(inputs, qpl.QArray)
          and self.config.hardware != "cpu"
      )
      # Use custom vjp: tokamax gmm v1 (quantized), tokamax gmm v2 (quantized, unquantized), older forked megablox.
      # On CPU (hardware="cpu"), bypass TPU Pallas custom-VJP kernels and fall back to jax.lax.ragged_dot.
      use_custom_vjp_gmm = (self.config.use_tokamax_gmm or self.config.megablox) and self.config.hardware != "cpu"

      if is_tokamax_v1_unquantized:
        # tokamax v1 (unquantized)
        if not (group_offset is None or (isinstance(group_offset, int) and group_offset == 0)):
          raise NotImplementedError(
              "tokamax ragged_dot (use_tokamax_gmm=True, use_gmm_v2=False) does not support a non-zero "
              "group_offset, which ring-of-experts ragged sort uses when the ragged buffer holds every routed row."
          )
        output = tokamax.ragged_dot(
            lhs=inputs,
            rhs=kernel,
            group_sizes=tokamax_group_sizes,
            precision=jax.lax.Precision.DEFAULT,
            preferred_element_type=self.dtype,
            implementation="mosaic",
            # `group_offset` is not yet supported
            group_offset=None,
        )
      elif use_custom_vjp_gmm:
        # tokamax gmm v1 (quantized), tokamax gmm v2 (quantized, unquantized), older forked megablox
        flat_fsdp_shard = None
        if self.config.moe_flat_fsdp_weights and not is_native_kernel and kernel.ndim == 2:
          # `kernel` is the local [rows_local, cols] block of the flat (expert, fsdp)-sharded weight. After the
          # dim-0 FSDP all-gather it holds this shard's E_local experts back to back: a free bitcast to
          # [E_local, rows, cols]. With no FSDP gather axis the local block already is the whole expert group.
          num_local_experts = self.num_experts // self.get_expert_parallelism_size()
          gather_factor = 1
          for axis_name, axis_idx in weight_gather_axes:
            if axis_idx == 0:
              gather_factor *= self.mesh.shape[axis_name]
          gathered_rows = kernel.shape[0] * gather_factor
          if gathered_rows % num_local_experts != 0:
            raise ValueError(
                f"moe_flat_fsdp_weights: {gathered_rows} gathered rows not divisible by {num_local_experts} experts"
            )
          gathered_shape = (num_local_experts, gathered_rows // num_local_experts, kernel.shape[1])
          if weight_gather_axes:
            flat_fsdp_shard = gathered_shape
          else:
            kernel = kernel.reshape(gathered_shape)
        output = mblx.gmm(
            lhs=inputs,
            rhs=kernel,
            group_sizes=group_sizes,
            preferred_element_type=self.dtype,
            tiling=tiling,
            group_offset=group_offset,
            lhs_quantize_dtype=lhs_quantize_dtype,
            rhs_quantize_dtype=rhs_quantize_dtype,
            use_qwix_quantization=self.config.use_qwix_quantization,
            use_tokamax_backend=self.config.use_tokamax_gmm,
            weight_gather_axes=weight_gather_axes,
            lhs_vma_axes=lhs_vma_axes,
            rhs_vma_axes=rhs_vma_axes,
            use_gmm_v2=self.config.use_gmm_v2,
            use_gmm_v2_heuristic_tiling=self.config.use_gmm_v2_heuristic_tiling,
            use_dlhs_transpose_rhs=self.config.moe_gmm_v2_dlhs_transpose_rhs,
            gmm_v2_tail_chunks=self.config.moe_gmm_v2_tail_chunks,
            partial_sum=partial_sum,
            interpret=megablox_interpret,
            return_lhs=return_lhs,
            fuse_dlhs_scale=self.config.moe_accumulate_wi_dlhs,
            return_rhs=return_rhs,
            flat_fsdp_shard=flat_fsdp_shard,
            fuse_3d_dlhs_ps=self.config.moe_3d_dlhs_partial_sum,
            rhs_amax=rhs_amax,
            rhs_scale_kept_axes=(
                ()
                if rhs_amax is None
                else quantizations.qwag_amax_kept_axes(self.config.moe_weight_quantization_granularity, rhs_amax.ndim)
            ),
            **({"out_is_3d": True} if out_is_3d else {}),
            **({"tc_routing": tc_routing, "tc_unsort_cfg": tc_unsort_cfg} if tc_unsort_cfg is not None else {}),
            **({"fwd_rhs_buffer_count": fwd_rhs_buffer_count} if fwd_rhs_buffer_count is not None else {}),
            **({"rhs_transposed_anchor": rhs_transposed_anchor} if rhs_transposed_anchor is not None else {}),
        )
      else:
        # jax.lax.ragged_dot takes no group_offset and expects one group per expert in `kernel`.
        inputs, local_group_sizes, row_start = localize_groups(inputs, kernel.shape[0], group_sizes, group_offset)
        if isinstance(kernel, aqt.QTensor) and (row_start is not None or local_group_sizes.shape != group_sizes.shape):
          raise NotImplementedError(
              "ragged_dot with a quantized kernel does not support a group_offset or more groups than kernel experts."
          )
        output = jax_ragged_dot_gmm(
            inputs,
            kernel,
            tiling,
            local_group_sizes,
            expert_assignments,
            padding_amount,
        )
        if row_start is not None:
          output = jnp.roll(output, row_start, axis=0)

      def unpad(t):
        if padding_amount == 0:
          return t
        # Mirror the padding above for QArray qvalue and any per-row scale.
        if isinstance(t, qpl.QArray):
          unpadded_scale = t.scale[: orig_inputs_shape[0]] if t.scale.size > 1 else t.scale
          return dataclasses.replace(t, qvalue=t.qvalue[: orig_inputs_shape[0]], scale=unpadded_scale)
        return t[: orig_inputs_shape[0]]

      # With tc_unsort_cfg the output is already reduced to token order, so it has no padding rows.
      unpad_out = (lambda t: t) if tc_unsort_cfg is not None else unpad
      # The returned lhs is padded like the output; the returned rhs (weights) is not.
      if return_lhs and return_rhs:
        output, lhs_out, rhs_out = output
        return unpad_out(output), unpad(lhs_out), rhs_out
      if return_lhs:
        output, lhs_out = output
        return unpad_out(output), unpad(lhs_out)
      if return_rhs:
        output, rhs_out = output
        return unpad_out(output), rhs_out
      return unpad_out(output)

    def fused_m_pad_align(tile_m: int, *extra_dtypes) -> int:
      """Returns row-padding alignment for fused Tokamax GMMs (LCM of tile_m and TPU sublane packing)."""
      tile_m_int = int(tile_m)
      if tile_m_int <= 0:
        raise ValueError(f"Expected positive tile_m for fused Tokamax GMM row alignment, got {tile_m!r}.")
      min_itemsize = min(jnp.dtype(dt).itemsize for dt in (self.dtype, *extra_dtypes))
      packing = 8 * max(1, 4 // min_itemsize)
      return math.lcm(tile_m_int, packing)

    def gmm_silu_local(
        inputs,
        kernel,
        tiling,
        group_sizes,
        group_offset,
        *,
        fwd_rhs_buffer_count=None,
        return_pre_act=False,
    ):
      """Pads `inputs` and invokes `mblx.gmm_silu` for fused `[gate | up]` SwiGLU up-projection."""
      orig_rows = inputs.shape[0]
      is_ste_lhs = isinstance(inputs, quantizations.Fp8SteTokens)
      pad_align = fused_m_pad_align(tiling[0], *((inputs.codes.dtype,) if is_ste_lhs else ()))
      if is_ste_lhs:
        padding_amount = (-orig_rows) % pad_align
        inputs_pad = jax.tree.map(lambda a: max_utils.maybe_pad(a, pad_align)[0], inputs) if padding_amount else inputs
      else:
        inputs_pad, padding_amount = max_utils.maybe_pad(inputs, pad_align)
      out = mblx.gmm_silu(
          inputs_pad.astype(self.dtype),
          kernel.astype(self.dtype),
          group_sizes,
          preferred_element_type=self.dtype,
          tiling=tiling,
          group_offset=group_offset,
          fwd_rhs_buffer_count=fwd_rhs_buffer_count,
          return_pre_act=return_pre_act,
          use_dlhs_transpose_rhs=self.config.moe_gmm_v2_dlhs_transpose_rhs,
      )
      if padding_amount > 0:
        if return_pre_act:
          return tuple(t[:orig_rows] for t in out)
        return out[:orig_rows]
      return out

    def gmm_dswiglu_local(
        act,
        kernel,
        gate,
        up,
        tiling,
        group_sizes,
        group_offset,
        *,
        rhs_transposed_anchor=None,
    ):
      """Pads `(act, gate, up)` and invokes `mblx.gmm_dswiglu` for fused down-projection + dSwiGLU."""
      orig_rows = act.shape[0]
      pad_align = math.lcm(fused_m_pad_align(tiling[0]), fused_m_pad_align(tiling[3]))
      act_pad, padding_amount = max_utils.maybe_pad(act, pad_align)
      if padding_amount > 0:
        gate_pad = jnp.pad(gate, ((0, padding_amount), (0, 0)))
        up_pad = jnp.pad(up, ((0, padding_amount), (0, 0)))
      else:
        gate_pad, up_pad = gate, up
      anchor_in = None if rhs_transposed_anchor is None else rhs_transposed_anchor.astype(self.dtype)
      out = mblx.gmm_dswiglu(
          act_pad.astype(self.dtype),
          kernel.astype(self.dtype),
          gate_pad.astype(self.dtype),
          up_pad.astype(self.dtype),
          group_sizes,
          preferred_element_type=self.dtype,
          tiling=tiling,
          group_offset=group_offset,
          use_dlhs_transpose_rhs=self.config.moe_gmm_v2_dlhs_transpose_rhs,
          rhs_transposed_anchor=anchor_in,
      )
      return out[:orig_rows] if padding_amount > 0 else out

    def is_batch_sharded_by_ep(input_activation):
      # The batch is sharded by expert, except during inference decoding (where batch size == 1).
      # In the decoding case, the expert axis is instead replicated along the tensor's batch dimension.
      return input_activation.shape[0] > 1

    def explicitly_weight_ag():
      """Returns the gmm Qwix rule if the routed-expert weights take QWAG, else None."""
      if ctypes.moe_qwag_flag(self.config) is None:
        return None
      quantization_rule = qpl.get_current_rule("gmm")
      if quantization_rule and (
          quantizations.is_static_calibration(quantization_rule.weight_calibration_method)
          or quantizations.is_dynamic_qwag_calibration(quantization_rule.weight_calibration_method)
      ):
        return quantization_rule
      return None

    def maybe_aqt_partition(w0_kernel, w0_pspec, w1_kernel, w1_pspec, wo_kernel, wo_pspec):
      if isinstance(w0_kernel, aqt.QTensor):
        w0_pspec = aqt.partition_spec(w0_pspec, (1,), w0_kernel.dtype, use_bias=False)
      if isinstance(w1_kernel, aqt.QTensor):
        w1_pspec = aqt.partition_spec(w1_pspec, (1,), w1_kernel.dtype, use_bias=False)
      if isinstance(wo_kernel, aqt.QTensor):
        wo_pspec = aqt.partition_spec(wo_pspec, (1,), wo_kernel.dtype, use_bias=False)
      return w0_pspec, w1_pspec, wo_pspec

    allow_batch_replication = self.get_expert_parallelism_size() == 1

    def maybe_replicate_incompatible_batch(pspec, value):
      """Replicate an incompatible batch only when routing is not expert-parallel."""
      if not allow_batch_replication or pspec is None or value is None:
        return pspec
      return remove_incompatible_mesh_axes_from_partition_spec(
          pspec,
          value.shape,
          self.mesh,
          dims=(0,),
          allow_remove_axes=True,
      )

    def get_routed_moe_shardings(is_batch_sharded_by_expert, has_input_ids):
      if is_batch_sharded_by_expert:
        batch_logical_axis = "activation_batch"
      else:
        batch_logical_axis = "decode_batch_moe"

      # Routed-MoE boundary names mirror activation_norm_length / activation_embed by default; a custom
      # rule (e.g. tp-as-ep) can override them to change the token layout at the MoE boundary only.
      input_partition_pspec = self._logical_to_mesh_axes((batch_logical_axis, "activation_norm_length_routed", None))
      w0_bias_pspec = self._logical_to_mesh_axes(("exp", "activation_mlp"))
      w1_bias_pspec = self._logical_to_mesh_axes(("exp", "activation_mlp"))
      wo_bias_pspec = self._logical_to_mesh_axes(("exp", "activation_embed"))

      gate_logits_pspec = self._logical_to_mesh_axes((batch_logical_axis, "activation_norm_length_routed", None))
      # NOTE: deepseek2 has a different pattern
      if _uses_deepseek_routing(self.config.model_name, self.config.decoder_block):
        pre_bias_logits_pspec = self._logical_to_mesh_axes((batch_logical_axis, "activation_norm_length_routed", None))
      else:
        # pre_bias_logits is None for non-deepseek3/4 models, including deepseek2
        pre_bias_logits_pspec = None

      if has_input_ids:
        decoder_tokens_pspec = self._logical_to_mesh_axes((batch_logical_axis, "activation_norm_length_routed"))
      else:
        decoder_tokens_pspec = None

      # w0, w1, wo needs to be un sharded on fsdp / fsdp_transpose axis, so use
      # mlp_no_fsdp axis
      if self.config.shard_exp_on_fsdp:
        if weight_gather:
          # QWAG with shard_exp_on_fsdp: keep experts fsdp-sharded; gmm gathers dim 0.
          w0_pspec = self._logical_to_mesh_axes(self.wi_kernel_axes)
          w1_pspec = self._logical_to_mesh_axes(self.wi_kernel_axes)
          wo_pspec = self._logical_to_mesh_axes(self.wo_kernel_axes)
        else:
          # special sharding for dsv3 to remove overhead between gmm/AG
          w0_pspec = self._logical_to_mesh_axes((None, None, "mlp_no_fsdp"))
          w1_pspec = self._logical_to_mesh_axes((None, None, "mlp_no_fsdp"))
          wo_pspec = self._logical_to_mesh_axes((None, "mlp_no_fsdp", None))
      elif self.config.use_2d_fsdp_sharding:
        w0_pspec = self._logical_to_mesh_axes((None, "mlp_no_fsdp", None))
        w1_pspec = self._logical_to_mesh_axes((None, "mlp_no_fsdp", None))
        wo_pspec = self._logical_to_mesh_axes((None, "mlp_no_fsdp", None))
      elif self.config.shard_embed_moe_on_fsdp and weight_gather:
        # Keep embed_moe sharded so we can manually QAG it over FSDP
        if self.config.moe_flat_fsdp_weights:
          # Flat [E * rows, cols] weights: keep the (expert, fsdp) row sharding; gmm QAGs dim 0 over FSDP.
          w0_pspec = self._logical_to_mesh_axes((CompoundLogicalAxis(("exp", "embed_moe")), "mlp_no_fsdp"))
          w1_pspec = self._logical_to_mesh_axes((CompoundLogicalAxis(("exp", "embed_moe")), "mlp_no_fsdp"))
          wo_pspec = self._logical_to_mesh_axes((CompoundLogicalAxis(("exp", "embed_moe")), None))
        else:
          w0_pspec = self._logical_to_mesh_axes(("exp", "embed_moe", "mlp_no_fsdp"))
          w1_pspec = self._logical_to_mesh_axes(("exp", "embed_moe", "mlp_no_fsdp"))
          wo_kernel_axes = getattr(self, "wo_kernel_axes", None)
          if wo_kernel_axes == ("exp", "mlp_moe_out", "embed_moe_out"):
            wo_pspec = self._logical_to_mesh_axes(wo_kernel_axes)
          else:
            wo_pspec = self._logical_to_mesh_axes(("exp", "mlp_no_fsdp", "embed_moe"))
      else:
        # Tell XLA to automatically gather the D dimension (e.g. for dynamic absmax scaling)
        if self.config.moe_flat_fsdp_weights:
          w0_pspec = self._logical_to_mesh_axes((CompoundLogicalAxis(("exp", "embed_moe")), "mlp_no_fsdp"))
          w1_pspec = self._logical_to_mesh_axes((CompoundLogicalAxis(("exp", "embed_moe")), "mlp_no_fsdp"))
          wo_pspec = self._logical_to_mesh_axes((CompoundLogicalAxis(("exp", "embed_moe")), None))
        else:
          w0_pspec = self._logical_to_mesh_axes(("exp", None, "mlp_no_fsdp"))
          w1_pspec = self._logical_to_mesh_axes(("exp", None, "mlp_no_fsdp"))
          wo_kernel_axes = getattr(self, "wo_kernel_axes", None)
          if wo_kernel_axes == ("exp", "mlp_moe_out", "embed_moe_out"):
            wo_pspec = self._logical_to_mesh_axes(wo_kernel_axes)
          else:
            wo_pspec = self._logical_to_mesh_axes(("exp", "mlp_no_fsdp", None))
        # Update kernel pspec for FSDP AG: strip the FSDP axes and any axes co-sharded with them
        # (e.g. `context` under context parallelism), matching the FSDP all-gather.
        w0_pspec = remove_fsdp_from_partition_spec(w0_pspec)
        w1_pspec = remove_fsdp_from_partition_spec(w1_pspec)
        wo_pspec = remove_fsdp_from_partition_spec(wo_pspec)
      return (
          batch_logical_axis,
          input_partition_pspec,
          gate_logits_pspec,
          pre_bias_logits_pspec,
          w0_pspec,
          w1_pspec,
          wo_pspec,
          w0_bias_pspec,
          w1_bias_pspec,
          wo_bias_pspec,
          decoder_tokens_pspec,
      )

    if _batch_split_dispatched is not None:
      is_batch_sharded_by_expert = _batch_split_dispatched["is_batch_sharded_by_expert"]
      has_input_ids = _batch_split_dispatched.get("input_ids") is not None
    else:
      is_batch_sharded_by_expert = is_batch_sharded_by_ep(inputs)
      has_input_ids = input_ids is not None
    qwag_rule = explicitly_weight_ag()
    weight_gather = qwag_rule is not None
    # Dynamic QWAG: whole-weight amax, precomputed for scanned DeepSeek, else computed here (outside shard_map).
    if qwag_rule is not None and quantizations.is_dynamic_qwag_calibration(qwag_rule.weight_calibration_method):
      if w1_kernel is None and self.config.moe_unsliced_prefused_wi:
        raise ValueError("moe_unsliced_prefused_wi=True is not supported with dynamic QWAG weight calibration.")
      if moe_qwag_weight_amax is None:
        moe_qwag_weight_amax = quantizations.qwag_weight_amax(
            (w0_kernel, w1_kernel, wo_kernel), self.dtype, self.config.moe_weight_quantization_granularity
        )
    else:
      moe_qwag_weight_amax = None
    (
        batch_logical_axis,
        input_partition_pspec,
        gate_logits_pspec,
        pre_bias_logits_pspec,
        w0_pspec,
        w1_pspec,
        wo_pspec,
        w0_bias_pspec,
        w1_bias_pspec,
        wo_bias_pspec,
        decoder_tokens_pspec,
    ) = get_routed_moe_shardings(is_batch_sharded_by_expert, has_input_ids)
    w0_pspec, w1_pspec, wo_pspec = maybe_aqt_partition(w0_kernel, w0_pspec, w1_kernel, w1_pspec, wo_kernel, wo_pspec)
    qwag_amax_pspecs = None
    if moe_qwag_weight_amax is not None:
      qwag_amax_pspecs = tuple(
          _qwag_amax_pspec(amax, pspec)
          for amax, pspec in zip(moe_qwag_weight_amax, (w0_pspec, w1_pspec, wo_pspec), strict=True)
      )
      if self.config.shard_mode == ShardMode.EXPLICIT:
        moe_qwag_weight_amax = tuple(
            self._maybe_shard_with_pspec(amax, pspec)
            for amax, pspec in zip(moe_qwag_weight_amax, qwag_amax_pspecs, strict=True)
        )
    if w1_kernel is None:  # fused prefused wi travels as w0_kernel
      w1_pspec = None
      if self.config.moe_unsliced_prefused_wi:
        # A shard of a sharded [gate | up] dim would hold a contiguous piece of [w0 | w1] instead of matching
        # pieces of w0 and w1. (FSDP axes are all-gathered before the GMM, so they do not count.)
        mlp_axes = remove_fsdp_from_partition_spec(w0_pspec)[-1] or ()
        mlp_axes = (mlp_axes,) if isinstance(mlp_axes, str) else mlp_axes
        if math.prod(self.mesh.shape.get(axis, 1) for axis in mlp_axes) != 1:
          raise ValueError(
              "moe_unsliced_prefused_wi=True is not supported with the expert MLP dim sharded "
              f"(tensor parallelism > 1): it is sharded over {tuple(mlp_axes)}."
          )

    output_pspec = self._logical_to_mesh_axes(
        (
            batch_logical_axis,
            "activation_norm_length_routed",
            "activation_embed_routed",
        )
    )
    if _batch_split_dispatched is not None:
      input_partition_pspec = _batch_split_dispatched["input_partition_pspec"]
      gate_logits_pspec = _batch_split_dispatched["gate_logits_pspec"]
      pre_bias_logits_pspec = _batch_split_dispatched["pre_bias_logits_pspec"]
      output_pspec = _batch_split_dispatched["output_pspec"]
      decoder_tokens_pspec = maybe_replicate_incompatible_batch(
          decoder_tokens_pspec, _batch_split_dispatched.get("input_ids")
      )
    else:
      input_partition_pspec = maybe_replicate_incompatible_batch(input_partition_pspec, inputs)
      gate_logits_pspec = maybe_replicate_incompatible_batch(gate_logits_pspec, gate_logits)
      pre_bias_logits_pspec = maybe_replicate_incompatible_batch(pre_bias_logits_pspec, pre_bias_logits)
      decoder_tokens_pspec = maybe_replicate_incompatible_batch(decoder_tokens_pspec, input_ids)
      output_pspec = maybe_replicate_incompatible_batch(output_pspec, inputs)
    # token_mask is (batch, sequence) like input_ids, so it takes the same partition spec.
    token_mask_pspec = None
    if token_mask is not None:
      token_mask_pspec = maybe_replicate_incompatible_batch(
          self._logical_to_mesh_axes((batch_logical_axis, "activation_norm_length_routed")), token_mask
      )
    varying_route_axes = set()
    for route_spec in (gate_logits_pspec, decoder_tokens_pspec, token_mask_pspec):
      if route_spec is not None:
        for dim in route_spec.partitions if isinstance(route_spec, P) else route_spec:
          for ax in mesh_axes_for_dim(dim):
            if self.mesh.shape.get(ax, 1) > 1:
              varying_route_axes.add(ax)
    bias_update_axis_names = _batch_axis_names(gate_logits_pspec)
    seq_axis_names = _seq_axis_names(gate_logits_pspec)
    # In RoE, logits are already all-gathered across self._expert_parallelism_name before
    # routing, so each shard evaluates the full batch and computes identical token counts.
    # Exclude the EP axis so psum doesn't redundantly reduce and scale counts by num_ep
    # for calculate_load_balance_updates().
    roe_bias_axis_names = _filter_axis_names(bias_update_axis_names, self._expert_parallelism_name)
    roe_seq_axis_names = _filter_axis_names(seq_axis_names, self._expert_parallelism_name)
    ep_axes_tuple = (
        (self._expert_parallelism_name,)
        if isinstance(self._expert_parallelism_name, str)
        else tuple(self._expert_parallelism_name)
    )
    seq_axes_set = set(seq_axis_names or ())
    if any(ax in seq_axes_set and self.mesh.shape.get(ax, 1) > 1 for ax in ep_axes_tuple):
      # Sequence axis gathered onto axis 0 by `_ep_all_gather` (e.g. `cp-as-ep`, `tp-as-ep`):
      # record the EP axis order/sizes so LB loss can unflatten them back onto the sequence dim.
      roe_ep_seq_layout = tuple((self.mesh.shape.get(ax, 1), ax in seq_axes_set) for ax in ep_axes_tuple)
    else:
      roe_ep_seq_layout = None
    # Sigmoid and Sqrt(Softplus) routers use Megatron-LM's seq_aux_loss, computed once on the full sequences after the
    # shard_map (below), so the per-chunk loss inside the ring-of-experts loop is skipped.
    use_megatron_seq_aux_loss = (
        self.config.load_balance_loss_weight > 0.0
        and not self.is_hash_routing
        and uses_megatron_seq_aux_loss(self.config)
    )
    # Debug only: the shard_map gets a 5th (max_load_ratio) output only when requested, so the
    # default shard_map signature is unchanged. Stub configs in tests may lack the field.
    log_max_load_ratio = getattr(self.config, "moe_log_max_load_ratio", False)
    log_dropped_frac = bool(getattr(self.config, "log_moe_dropped_frac", False))

    def global_dropped_frac(dropped_in_slice, routed_in_slice):
      """Dropped-token fraction over the full batch, replicated across every active routing and EP axis.

      Reduces over all batch/sequence axes present on the routing inputs plus active EP axes; counts that are
      identical across an axis scale numerator and denominator by the same factor, so the ratio is unchanged.
      """
      routing_axes = [
          ax
          for spec in (gate_logits_pspec, token_mask_pspec)
          if spec is not None
          for dim in (spec.partitions if isinstance(spec, P) else spec)
          for ax in mesh_axes_for_dim(dim)
      ]
      ep_axes = (
          self._expert_parallelism_name
          if isinstance(self._expert_parallelism_name, (tuple, list))
          else (self._expert_parallelism_name,)
          if self._expert_parallelism_name
          else ()
      )
      active_ep_axes = [
          ax for ax in ep_axes if self.mesh is None or (ax in self.mesh.axis_names and self.mesh.shape.get(ax, 1) > 1)
      ]
      reduce_axes = tuple(dict.fromkeys((*routing_axes, *active_ep_axes)))

      def _psum_over(val):
        if not reduce_axes:
          return val
        vma = getattr(jax.typeof(val), "vma", frozenset())
        if vma:
          varying = tuple(ax for ax in reduce_axes if ax in vma)
          invarying = tuple(ax for ax in reduce_axes if ax not in vma)
          if varying and invarying:
            return jax.lax.psum(jax.lax.psum(val, axis_name=varying), axis_name=invarying)
        return jax.lax.psum(val, axis_name=reduce_axes)

      global_dropped = _psum_over(dropped_in_slice)
      global_routed = _psum_over(routed_in_slice)
      return jnp.reshape(global_dropped / jnp.maximum(global_routed, 1.0), (1,))

    def finalize_bias_updates(summed_expert_counts):
      """Loss-free-balancing update from expert counts summed over all token chunks (the full batch)."""
      if summed_expert_counts is None:
        return None
      if getattr(self.config, "gradient_accumulation_steps", 1) > 1:
        # Under gradient accumulation, emit raw per-microbatch expert counts so
        # gradient_accumulation_loss_and_grad sums counts across microbatches
        # before taking a single sign() over the global batch.
        return summed_expert_counts
      return load_balance_updates_from_counts(summed_expert_counts, self.num_experts, self.config.routed_bias_update_rate)

    # defer_small_all_reduces: the ring-of-experts layer emits local partial counts (leading axis sharded over the
    # axes the per-layer psum would have used) and loss_fn reduces the stacked arrays once after the layer loop.
    defer_small_ars = bool(getattr(self.config, "defer_small_all_reduces", False)) and self.config.use_ring_of_experts

    def has_gmm_quantization() -> bool:
      """Returns True when expert GMMs or activations use quantization (absmax/Qwix/AQT)."""
      return (
          bool(self.config.quantization)
          or get_quantization_dtypes()[0] is not None
          or qpl.get_current_rule("gmm") is not None
          or qpl.get_current_rule("ragged_dot") is not None
      )

    def is_local_tpu_mesh() -> bool:
      """Returns True when the mesh targets TPU (ConcreteMesh or AoT AbstractMesh)."""
      return _is_local_tpu_mesh(self.mesh)

    def resolve_tc_flatten_block_size() -> int:
      """Returns a nonzero Pallas flatten/unflatten block size so 2D R2A+TC avoids full-buffer relayouts."""
      return self.config.moe_tc_ragged_flatten_block_size or 256

    def resolve_r2a_tc_sort(num_ep: int, is_batch_sharded: bool, x_dtype: Any) -> tuple[bool, bool]:
      """Returns `(use_r2a_tc_sort, tc_is_tpu)`, logging a one-time warning when falling back."""
      if not getattr(self.config, "moe_r2a_tc_sort", False):
        return False, False
      fallback_reason = None
      fallback_msg = ""
      if num_ep <= 1:
        fallback_reason = ("ep1", num_ep)
        fallback_msg = (
            "moe_r2a_tc_sort=True requires expert parallelism > 1 (got num_ep=1); "
            "falling back to SparseCore/regular sort."
        )
      elif self.get_tensor_parallelism_size() > 1:
        fallback_reason = ("tp", self.get_tensor_parallelism_size())
        fallback_msg = (
            f"moe_r2a_tc_sort=True requires tensor parallelism == 1 (got tp={self.get_tensor_parallelism_size()}); "
            "falling back to SparseCore sort."
        )
      elif not is_batch_sharded:
        fallback_reason = ("replicated_batch",)
        fallback_msg = (
            "moe_r2a_tc_sort=True requires batch sharded across expert; " "falling back to SparseCore/regular sort."
        )
      elif not fsdp_prefetch.is_tpu_mesh(self.mesh):
        fallback_reason = ("non_tpu_mesh",)
        fallback_msg = "moe_r2a_tc_sort=True requires a TPU mesh; falling back to SparseCore/regular sort."
      else:
        tile_sublanes, tile_lanes = _ra2a_3d_tile_shape()
        min_align = tile_sublanes * tile_lanes
        if tile_lanes != _RA2A_3D_TILE_LANES:
          fallback_reason = ("unsupported_tile_lanes", tile_lanes)
          fallback_msg = (
              f"moe_r2a_tc_sort=True requires TPU tile lanes == {_RA2A_3D_TILE_LANES} (got {tile_lanes}); "
              "falling back to SparseCore sort."
          )
        elif self.moe_expert_input_dim % min_align != 0:
          fallback_reason = ("unaligned_dim", self.moe_expert_input_dim, min_align)
          fallback_msg = (
              f"moe_r2a_tc_sort=True requires moe_expert_input_dim ({self.moe_expert_input_dim}) % "
              f"{min_align} == 0; falling back to SparseCore sort."
          )
        elif x_dtype is not None and jnp.dtype(x_dtype).itemsize < 2:
          fallback_reason = ("itemsize", str(jnp.dtype(x_dtype)))
          fallback_msg = (
              f"moe_r2a_tc_sort=True requires a >=2-byte operand dtype (got {jnp.dtype(x_dtype)}); "
              "falling back to SparseCore sort."
          )
        elif any(
            (
                self.config.moe_quantize_dispatch_fwd_method,
                self.config.moe_quantize_dispatch_bwd_method,
                self.config.moe_quantize_combine_fwd_method,
                self.config.moe_quantize_combine_bwd_method,
            )
        ):
          fallback_reason = ("quantized_wire",)
          fallback_msg = (
              "moe_r2a_tc_sort=True keeps FP8 R2A dispatch/combine wires on the 2D path; "
              "falling back to SparseCore sort."
          )
      if fallback_reason is not None:
        _warn_r2a_tc_sort_fallback(fallback_reason, fallback_msg)
        return False, False
      return True, is_local_tpu_mesh()

    def use_tc_3d_dispatch():
      """moe_tc_ragged_3d_dispatch: tokens are all-gathered, TC-sorted and combined in (emb // 128, 128) layout.

      Raises instead of silently falling back to the 2D layout when the flag is set but cannot apply.
      """
      if not self.config.moe_tc_ragged_3d_dispatch:
        return False
      requirements = {
          "moe_tc_ragged_sort=True": self.config.moe_tc_ragged_sort,
          "moe_tc_ragged_3d_gmm=True": self.config.moe_tc_ragged_3d_gmm,
          "use_ring_of_experts=True": self.config.use_ring_of_experts,
          "use_ragged_sort=True": self.config.use_ragged_sort,
          "num_moe_emb_chunks <= 0": self.config.num_moe_emb_chunks <= 0,
          "no tensor parallelism": self.get_tensor_parallelism_size() == 1,
          "mlp_bias=False": not self.config.mlp_bias,
          f"MoE expert input dim ({self.moe_expert_input_dim}) % 128 == 0": self.moe_expert_input_dim % 128 == 0,
      }
      unmet = [name for name, ok in requirements.items() if not ok]
      if unmet:
        raise ValueError(f"moe_tc_ragged_3d_dispatch=True requires: {', '.join(unmet)}.")
      return True

    def quantize_and_all_gather_tokens(
        x: jax.Array,
        axis_name: str,
        calibration_method: str,
        all_gather_fn=jax.lax.all_gather,
        scale_all_gather_fn=None,
    ) -> qpl.QArray:
      """Quantizes tokens to act_qtype (e.g., FP8) before All-Gather across EP shards in Ring of Experts."""
      del axis_name  # Collectives route through all_gather_fn / scale_all_gather_fn.
      cal_prefix = calibration_method.lower().split(",")[0]
      if cal_prefix not in ("fixed", "absmax"):
        raise ValueError(
            "moe_quantize_token_all_gather currently only supports fixed or absmax"
            f" calibration, got {calibration_method}."
        )
      quantization_rule = qpl.get_current_rule("gmm")
      if quantization_rule is None:
        raise ValueError("Quantization rule is None, cannot quantize activation.")
      # The gmm backward (ops._lhs_rhs_share_fixed_scale) assumes a static QArray's fixed scale is the rule's act
      # scale, so it must be quantized with the rule's act calibration.
      if calibration_method != quantization_rule.act_calibration_method:
        raise ValueError(
            f"moe_quantize_token_all_gather calibration {calibration_method!r} must match the gmm rule's"
            f" act_calibration_method {quantization_rule.act_calibration_method!r}."
        )
      is_static = quantizations.is_static_calibration(calibration_method)
      if not is_static and quantization_rule.disable_channelwise_axes:
        raise ValueError(
            "moe_quantize_token_all_gather with dynamic (absmax) calibration requires"
            " per-token channelwise_axes (disable_channelwise_axes=False)."
        )
      cal_args = calibration_method.split(",")[1:]
      if not is_static and cal_args and float(cal_args[0]) < 1.0:
        # _ste_quantize_tokens passes every element's gradient through; exact only without clipping.
        raise ValueError(
            "moe_quantize_token_all_gather with absmax calibration requires a scale factor >= 1.0"
            f" (no clipping), got {calibration_method}."
        )
      act_qtype = quantization_rule.act_qtype

      if is_static:
        # Constant scale: autodiff through qpl.quantize already yields the clipped STE gradient.
        x_input = qpl.quantize(
            x,
            qtype=act_qtype,
            channelwise_axes=(),
            calibration_method=calibration_method,
        )
      else:
        # Data-dependent per-token scale: use the STE custom VJP (see _ste_quantize_tokens).
        # qwix gives the scale x's dtype, so casting here keeps the per-token scale and the STE
        # cotangent in the activation dtype.
        x_input = _ste_quantize_tokens(
            x.astype(self.dtype),
            act_qtype,
            tuple(range(x.ndim - 1)),
            calibration_method,
        )
      # All-gather quantized byte payloads to reduce inter-chip communication volume.
      x_gathered_qval = all_gather_fn(x_input.qvalue)
      if is_static:
        x_gathered_scale = jnp.reshape(x_input.scale, (1,) * x_gathered_qval.ndim)
      else:
        if scale_all_gather_fn is None:
          scale_all_gather_fn = all_gather_fn
        # Squeeze trailing singleton axis before all-gather to avoid 1 -> 128 lane padding on TPU,
        # then restore trailing singleton axes matching x_gathered_qval's rank (3D or 4D).
        scale_2d = scale_all_gather_fn(jnp.squeeze(x_input.scale, axis=-1))
        scale_shape = scale_2d.shape + (1,) * (x_gathered_qval.ndim - scale_2d.ndim)
        x_gathered_scale = jax.lax.stop_gradient(jnp.reshape(scale_2d, scale_shape))
      return dataclasses.replace(x_input, qvalue=x_gathered_qval, scale=x_gathered_scale)

    if self.config.moe_pin_sparse_core_all_gathers or self.config.moe_pin_sparse_core_ep_all_gathers:

      @functools.partial(
          compute_on,
          compute_type="tpu_sparsecore",
          out_memory_spaces=jax.memory.Space.Device,
          compiler_options={"sparse_core_config": {"core_ids": [self.config.moe_ep_all_gather_sparse_core_id]}},
      )
      def _ep_all_gather(z):
        return jax.lax.all_gather(z, axis_name=self._expert_parallelism_name, tiled=True)

    else:

      def _ep_all_gather(z):
        return jax.lax.all_gather(z, axis_name=self._expert_parallelism_name, tiled=True)

    def maybe_pack_and_all_gather_routing(
        logits,
        pre_bias_logits,
        rngs,
        input_ids=None,
        forced_routed_experts=None,
        per_expert_scale=None,
        token_mask=None,
    ):
      """Routes all local tokens once and all-gathers (weights, ids) as one packed f32 array when enabled."""
      if not (
          self.config.moe_roe_packed_routing_gather
          and self.config.use_ring_of_experts
          and self.config.moe_topk_before_ep_all_gather
          and not self.is_hash_routing
          and not self.config.use_random_routing
      ):
        return None
      local_weights, local_ids = self.get_topk(
          logits,
          pre_bias_logits,
          rngs,
          input_ids,
          forced_routed_experts,
          per_expert_scale=per_expert_scale,
          token_mask=token_mask,
          fold_expert_scale=fold_expert_scale,
      )
      packed = _ep_all_gather(pack_routing_for_all_gather(local_weights, local_ids))
      tag_fn = routing_tag_fn(self.config)
      if tag_fn is not None:
        packed = tag_fn(packed)
      gathered_weights, gathered_ids = unpack_routing(packed, local_weights.dtype, local_ids.dtype)
      need_gathered_mask = (
          token_mask is not None and self.config.load_balance_loss_weight > 0.0 and not use_megatron_seq_aux_loss
      )
      gathered_token_mask = _ep_all_gather(token_mask) if need_gathered_mask else None
      if gathered_token_mask is not None and tag_fn is not None:
        gathered_token_mask = tag_fn(gathered_token_mask)
      return gathered_weights, gathered_ids, gathered_token_mask

    def roe_ag_and_route(
        x,
        logits,
        pre_bias_logits,
        num_ep,
        expert_shard_id,
        rngs,
        input_ids=None,
        forced_routed_experts=None,
        force_dropless=False,
        per_expert_scale=None,
        skip_token_gather=False,
        token_mask=None,
        gathered_topk=None,
    ):
      if skip_token_gather:
        if (
            num_ep <= 1
            or not self.config.use_ragged_sort
            or not getattr(self.config, "moe_tc_ragged_sort", False)
            or not getattr(self.config, "moe_tc_window_routing", False)
            or x.shape[-1] % 128 != 0
        ):
          raise NotImplementedError(
              "moe_use_fused_gmm3d with use_ring_of_experts requires expert_parallelism > 1, "
              "use_ragged_sort=True, moe_tc_ragged_sort=True, moe_tc_window_routing=True, "
              "and embed_dim divisible by 128."
          )
      if use_tc_3d_dispatch():
        # moe_tc_ragged_3d_dispatch: all-gather the tokens in the TC kernels' (emb // 128, 128) layout; the
        # reshape is on the local tokens, so the gathered tensor needs no relayout before the TC sort.
        def token_all_gather(z):
          return _ep_all_gather(z.reshape(*z.shape[:-1], z.shape[-1] // 128, 128))

      else:
        token_all_gather = _ep_all_gather

      # Duplicate token inputs across all expert shards (skipped when fused_moe_experts_ep handles quant+AG).
      if skip_token_gather:
        x = x.reshape(*x.shape[:-1], x.shape[-1] // 128, 128)
      elif self.config.moe_quantize_token_all_gather:
        # If enabled, tokens are quantized to FP8 before all-gather to minimize bandwidth.
        # Quantization runs on TensorCore/Device memory; the all-gather collective itself is pinned.
        x = quantize_and_all_gather_tokens(
            x,
            axis_name=self._expert_parallelism_name,
            calibration_method=self.config.act_quantization_calibration_method,
            all_gather_fn=token_all_gather,
            scale_all_gather_fn=_ep_all_gather,
        )
      elif self.config.moe_quantize_dispatch_fwd_method:
        x = _ep_quantized_token_all_gather(
            x,
            self._expert_parallelism_name,
            token_all_gather,
            method=self.config.moe_quantize_dispatch_fwd_method,
            defer_dequant=uses_deferred_fp8_token_dispatch(self.config),
        )
      else:
        x = token_all_gather(x)

      local_tokens = logits.shape[0] * logits.shape[1]
      precomputed_topk = None
      precomputed_density_prob = None
      has_invalid_slots_override = False
      topk_before_all_gather = (
          self.config.moe_topk_before_ep_all_gather and not self.is_hash_routing and not self.config.use_random_routing
      )
      if gathered_topk is not None:
        gathered_weights, gathered_ids, gathered_token_mask = gathered_topk
        precomputed_topk = (gathered_weights, gathered_ids)
        has_invalid_slots_override = forced_routed_experts is not None or token_mask is not None
        if self.config.load_balance_loss_weight > 0.0 and not use_megatron_seq_aux_loss:
          probs_logits = pre_bias_logits if pre_bias_logits is not None else logits
          softmax_probs = jax.nn.softmax(probs_logits.astype(jnp.float32), axis=-1).astype(self.dtype)
          local_density_prob = (
              masked_sequence_mean(softmax_probs, token_mask, seq_axis_names=roe_seq_axis_names)
              if roe_seq_axis_names and roe_ep_seq_layout is None
              else masked_sequence_mean(softmax_probs, token_mask)
          )
          precomputed_density_prob = _ep_all_gather(local_density_prob)
        logits, pre_bias_logits, forced_routed_experts = None, None, None
        token_mask = gathered_token_mask
      elif topk_before_all_gather:
        # Top-k is per token, so run it on the local tokens and all-gather only the (batch, seq, k)
        # weights and expert ids instead of the (batch, seq, num_experts) logits: every shard
        # otherwise redoes top-k on the full gathered batch, and the logit gather (and its
        # reduce-scatter in the backward) moves num_experts / k times more bytes. Only the index map
        # is computed here; permute() below still sorts the gathered tokens.
        weights, selected_experts = self.get_topk(
            logits,
            pre_bias_logits,
            rngs,
            input_ids,
            forced_routed_experts,
            per_expert_scale=per_expert_scale,
            token_mask=token_mask,
            fold_expert_scale=fold_expert_scale,
        )
        precomputed_topk = (_ep_all_gather(weights), _ep_all_gather(selected_experts))
        has_invalid_slots_override = forced_routed_experts is not None or token_mask is not None
        if self.config.load_balance_loss_weight > 0.0 and not use_megatron_seq_aux_loss:
          # Per-sequence statistic, so gathering it over EP gives the same loss as the full batch.
          probs_logits = pre_bias_logits if pre_bias_logits is not None else logits
          softmax_probs = jax.nn.softmax(probs_logits.astype(jnp.float32), axis=-1).astype(self.dtype)
          local_density_prob = (
              masked_sequence_mean(softmax_probs, token_mask, seq_axis_names=roe_seq_axis_names)
              if roe_seq_axis_names and roe_ep_seq_layout is None
              else masked_sequence_mean(softmax_probs, token_mask)
          )
          precomputed_density_prob = _ep_all_gather(local_density_prob)
          if token_mask is not None:
            token_mask = _ep_all_gather(token_mask)
        else:
          token_mask = None
        logits, pre_bias_logits, forced_routed_experts = None, None, None
      else:
        logits, pre_bias_logits, forced_routed_experts, input_ids = tuple(
            _ep_all_gather(z) if z is not None else None
            for z in (logits, pre_bias_logits, forced_routed_experts, input_ids)
        )
        # permute() needs the gathered mask whichever branch ran: the loss divides by the valid tokens per sequence
        # and the invalid-slot handling of the sort keys on it.
        if token_mask is not None:
          token_mask = _ep_all_gather(token_mask)

      # "Route" tokens within each shard.
      num_experts_per_shard = self.num_experts // num_ep
      (
          x,
          sorted_selected_experts,
          weights,
          group_sizes,
          selected_experts,
          lb_loss,
          bias_updates,
          local_group_sizes,
          has_overflow,
          max_load_ratio,
          topk_argsort_indices,
          tc_routing,
      ) = self.permute(
          x,
          logits,
          pre_bias_logits,
          self.config.use_custom_sort_vjp,
          roll_to_expert_id=num_experts_per_shard * expert_shard_id,
          rngs=rngs,
          input_ids=input_ids,
          forced_routed_experts=forced_routed_experts,
          force_dropless=force_dropless,
          mesh_axis_names=roe_bias_axis_names,
          seq_axis_names=roe_seq_axis_names,
          ep_seq_axis_layout=roe_ep_seq_layout,
          compute_lb_loss=not use_megatron_seq_aux_loss,
          return_expert_counts=True,
          defer_reductions=defer_small_ars,
          precomputed_topk=precomputed_topk,
          precomputed_density_prob=precomputed_density_prob,
          per_expert_scale=per_expert_scale,
          fold_expert_scale=fold_expert_scale,
          skip_token_gather=skip_token_gather,
          token_mask=token_mask,
          has_invalid_slots=has_invalid_slots_override,
      )
      required_rbf = None
      if getattr(self.config, "log_required_ragged_buffer_factor", False):
        required_rbf = self.required_ragged_buffer_factor(group_sizes, local_tokens * num_ep, num_ep, expert_shard_id)
      dropped_frac = jnp.zeros((1,), dtype=jnp.float32) if log_dropped_frac else None
      if log_dropped_frac and not force_dropless and self.get_ragged_buffer_factor() > 0.0:
        routed_in_slice = jnp.sum(group_sizes).astype(jnp.float32)
        if local_group_sizes is None:
          kept_in_slice = routed_in_slice
        elif num_ep > 1:
          kept_on_shard = jnp.sum(local_group_sizes).astype(jnp.float32)
          kept_in_slice = jax.lax.psum(kept_on_shard, axis_name=self._expert_parallelism_name)
        else:
          kept_in_slice = jnp.sum(local_group_sizes).astype(jnp.float32)
        dropped_in_slice = jnp.maximum(routed_in_slice - kept_in_slice, 0.0)
        dropped_frac = global_dropped_frac(dropped_in_slice, routed_in_slice)
      return (
          x,
          RouteOutput(
              group_sizes=group_sizes,
              selected_experts=selected_experts,
              sorted_selected_experts=sorted_selected_experts,
              weights=weights,
              lb_loss=lb_loss,
              bias_updates=bias_updates,
              local_group_sizes=local_group_sizes,
              has_overflow=has_overflow,
              required_rbf=required_rbf,
              max_load_ratio=max_load_ratio,
              topk_argsort_indices=topk_argsort_indices,
              tc_routing=tc_routing,
              dropped_frac=dropped_frac,
          ),
          RouteMetadata(
              expert_shard_id=expert_shard_id,
              local_sorted_indices=None,
              all_shards_group_sizes=None,
              reshaped_group_sizes=None,
          ),
      )

    def ra2a_and_route(
        x,
        logits,
        pre_bias_logits,
        num_ep,
        expert_shard_id,
        rngs,
        input_ids=None,
        forced_routed_experts=None,
        force_dropless=False,
        per_expert_scale=None,
        skip_token_gather=False,
        token_mask=None,
        replica_gather_axes=(),
    ):
      local_sorted_indices = None
      all_shards_group_sizes = None
      reshaped_group_sizes = None
      required_rbf = None
      max_load_ratio = None
      replica_plan = None
      has_overflow = False
      dispatch_a2a_params = None
      combine_a2a_params = None
      dispatch_buffer_size = None
      local_tc_routing = None
      local_tokens = math.prod(x.shape[:-1])
      num_replicas = self.config.expert_replicas_per_device
      use_replication = num_replicas > 0
      physical_route_fn = None
      if use_replication:
        if num_ep <= 1:
          raise ValueError(f"expert_replicas_per_device={num_replicas} requires num_ep > 1, got num_ep={num_ep}.")
        if not is_batch_sharded_by_expert:
          raise ValueError(
              f"expert_replicas_per_device={num_replicas} requires batch sharded across expert "
              "(is_batch_sharded_by_expert=True; batch size 1 decode is unsupported)."
          )
        if self.num_experts % num_ep != 0:
          raise ValueError(
              f"num_experts ({self.num_experts}) must be divisible by num_ep ({num_ep}) for expert replication."
          )

        local_num_home_experts = self.num_experts // num_ep

        def _physical_route_fn(flat_logical, valid_mask=None):
          # Build the replica plan inside permute() once flattened top-k expert IDs are available,
          # and capture it in ra2a_and_route's scope so RouteMetadata can thread it to _moe_body.
          # When has_invalid_slots is True (forced_routed_experts or token_mask), permute() has
          # already replaced -1 slots with round-robin dummy indices in [0, num_experts); mask them
          # out of the planner's [EP, E] counts and keep them in home slots [0, L) (never replicas).
          nonlocal replica_plan
          count_weights = None if valid_mask is None else valid_mask.astype(jnp.int32)
          local_counts = jnp.bincount(flat_logical, weights=count_weights, length=self.num_experts).astype(jnp.int32)
          if replica_gather_axes:
            varying_axes = extract_vma(local_counts) if self.config.check_vma else varying_route_axes
            sync_axes = tuple(ax for ax in replica_gather_axes if ax in varying_axes)
            if sync_axes:
              # Sum counts across non-EP weight-gather axes (e.g. QAG over "fsdp") so every shard that gathers
              # or reduce-scatters replica slots [L, L + R) computes the exact same ReplicaPlan.
              local_counts = jax.lax.psum(local_counts, axis_name=sync_axes[0] if len(sync_axes) == 1 else sync_axes)
          counts_src = jax.lax.all_gather(local_counts, axis_name=self._expert_parallelism_name)
          replica_plan = moe_replica_planner.compute_plan_iter(
              counts_src,
              num_ep,
              num_replicas,
              self.config.expert_replica_max_send,
          )
          phys = replica_plan.route_table[expert_shard_id][flat_logical]
          if valid_mask is not None:
            home_phys = (
                (flat_logical // local_num_home_experts) * replica_plan.num_slots
                + (flat_logical % local_num_home_experts)
            ).astype(phys.dtype)
            phys = jnp.where(valid_mask, phys, home_phys)
          return phys, num_ep * replica_plan.num_slots

        physical_route_fn = _physical_route_fn
      # force_dropless (the in-layer dropless fallback) sizes the receive buffer for the worst case
      # instead of ragged_buffer_factor * balanced, so no tokens can be dropped.
      ragged_buffer_factor = -1.0 if force_dropless else self.get_ragged_buffer_factor()
      dropped_frac = jnp.zeros((1,), dtype=jnp.float32) if log_dropped_frac else None
      (
          x,
          sorted_selected_experts,
          weights,
          group_sizes,
          selected_experts,
          lb_loss,
          bias_updates,
          local_group_sizes,
          _,
          _,
          _,
          _,
          sorted_weights,
      ) = self.permute(
          x,
          logits,
          pre_bias_logits,
          self.config.use_custom_sort_vjp,
          rngs,
          input_ids=input_ids,
          forced_routed_experts=forced_routed_experts,
          force_dropless=force_dropless,
          mesh_axis_names=bias_update_axis_names,
          seq_axis_names=seq_axis_names,
          compute_lb_loss=not use_megatron_seq_aux_loss,
          return_expert_counts=True,
          per_expert_scale=per_expert_scale,
          fold_expert_scale=fold_expert_scale,
          skip_token_gather=skip_token_gather,
          token_mask=token_mask,
          physical_route_fn=physical_route_fn,
          _return_sorted_weights=True,
      )

      if num_ep > 1:
        if skip_token_gather:
          raise NotImplementedError("moe_use_fused_gmm3d requires expert parallelism 1 (no ragged all-to-all).")
        batch_axis = self._expert_parallelism_name if is_batch_sharded_by_expert else "data"
        # get group sizes for all shards
        local_expert_size = self.num_experts // num_ep + (num_replicas if use_replication else 0)
        reshaped_group_sizes = jnp.sum(group_sizes.reshape(-1, local_expert_size), axis=1)
        global_group_sizes = group_sizes

        if is_batch_sharded_by_expert:
          global_group_sizes = jax.lax.all_gather(group_sizes, axis_name=batch_axis)
          all_shards_group_sizes = jnp.sum(global_group_sizes.reshape(num_ep, num_ep, local_expert_size), axis=2)
          buffer_size = self.get_ragged_buffer_size(
              jnp.shape(x)[0],
              num_ep,
              self.num_experts,
              self.num_experts_per_tok,
              ragged_buffer_factor,
          )
          if ragged_buffer_factor > 0.0:
            has_overflow = jnp.sum(all_shards_group_sizes[:, expert_shard_id]) > buffer_size
          if log_dropped_frac and not force_dropless and self.get_ragged_buffer_factor() > 0.0:
            col_totals = jnp.sum(all_shards_group_sizes, axis=0)
            dropped_in_slice = jnp.sum(jnp.maximum(col_totals - buffer_size, 0)).astype(jnp.float32)
            routed_in_slice = jnp.float32(jnp.shape(x)[0] * num_ep)
            dropped_frac = global_dropped_frac(dropped_in_slice, routed_in_slice)
          dispatch_buffer_size = buffer_size
          dispatch_a2a_params = RoutedMoE.get_all_to_all_params(
              all_shards_group_sizes,
              expert_shard_id,
              num_ep,
              ragged_buffer_factor=ragged_buffer_factor,
              buffer_size=buffer_size,
              is_dispatch=True,
          )
          combine_a2a_params = RoutedMoE.get_all_to_all_params(
              all_shards_group_sizes,
              expert_shard_id,
              num_ep,
              ragged_buffer_factor=ragged_buffer_factor,
              buffer_size=buffer_size,
              is_dispatch=False,
          )
          input_offsets, send_sizes, output_offsets, recv_sizes = dispatch_a2a_params

          # Even in dropless mode (ragged_buffer_factor <= 0.0), the worst-case dispatch buffer
          # leaves ~(1 - 1/num_ep) tail rows unwritten by ragged_all_to_all. With
          # use_ragged_sort=True, the sort only reads [0, valid_end) and zeros the tail only when
          # ragged_buffer_factor > 0.0 or expert GMMs/activations are quantized; otherwise XLA
          # _sort_activations forwards uninitialized tail rows to GMM.
          use_r2a_tc_sort, tc_is_tpu = resolve_r2a_tc_sort(num_ep, True, x.dtype)
          zero_tail = ragged_buffer_factor > 0.0 or has_gmm_quantization()
          output_shape = _empty_like(x, shape=(buffer_size, self.moe_expert_input_dim))
          needs_dispatch_zero_tail = (not self.config.use_ragged_sort) and zero_tail
          fwd_unwritten = "prefix" if needs_dispatch_zero_tail else "none"
          bwd_unwritten = "segments" if ragged_buffer_factor > 0.0 else "none"

          # Token Dispatch: leg 1 (forward) and leg 4 (backward) of the EP ragged all-to-all.
          # When use_r2a_tc_sort=True, reads the all-to-all output in the (rows, emb // 128, 128)
          # layout to avoid a full-buffer relayout copy.
          use_pallas, pallas_vmem_budget, pallas_tpu_gen = _mesh_pallas_tpu_opts(self.mesh)
          if self.config.moe_quantize_a2a_pallas_fallback:
            use_pallas = False
          x = _quantized_ragged_all_to_all(
              x,
              output_shape,
              input_offsets,
              send_sizes,
              output_offsets,
              recv_sizes,
              axis_name=self._expert_parallelism_name,
              fwd_method=self.config.moe_quantize_dispatch_fwd_method,
              bwd_method=self.config.moe_quantize_dispatch_bwd_method,
              rev_routing=combine_a2a_params,
              fwd_unwritten=fwd_unwritten,
              bwd_unwritten=bwd_unwritten,
              bwd_local_out_offsets=input_offsets if ragged_buffer_factor > 0.0 else None,
              pack_scales=self.config.moe_quantize_a2a_pack_scales,
              out_3d=use_r2a_tc_sort,
              use_pallas=use_pallas,
              pallas_vmem_budget_bytes=pallas_vmem_budget,
              sr_salt=0,
              pallas_tpu_generation=pallas_tpu_gen,
          )
          log_required_rbf = getattr(self.config, "log_required_ragged_buffer_factor", False)
          if log_required_rbf or log_max_load_ratio:
            load_ratio = self.required_ragged_buffer_factor(
                jnp.sum(global_group_sizes, axis=0),
                local_tokens * num_ep,
                num_ep,
                expert_shard_id,
                local_num_experts=local_expert_size,
            )
            if log_required_rbf:
              required_rbf = load_ratio
            if log_max_load_ratio:
              max_load_ratio = load_ratio
          if use_r2a_tc_sort:
            keep_3d = bool(self.config.moe_tc_ragged_3d_gmm) and self.config.num_moe_emb_chunks <= 0
            x, local_sorted_indices, group_sizes, selected_experts, local_tc_routing = RoutedMoE.local_permute_tc(
                x,
                global_group_sizes,
                local_expert_size,
                shard_index=expert_shard_id,
                ragged_buffer_factor=ragged_buffer_factor,
                mask_padding=zero_tail,
                keep_3d=keep_3d,
                gather_block_size=self.config.moe_tc_ragged_gather_block_size,
                reduce_block_size=self.config.moe_tc_ragged_reduce_block_size,
                flatten_block_size=resolve_tc_flatten_block_size(),
                is_tpu=tc_is_tpu,
                tag_routing_fn=routing_tag_fn(self.config),
            )
          else:
            x, local_sorted_indices, group_sizes, selected_experts = RoutedMoE.local_permute(
                x,
                global_group_sizes,
                local_expert_size,
                shard_index=expert_shard_id,
                use_custom_sort_vjp=self.config.use_custom_sort_vjp,
                use_ragged_sort=self.config.use_ragged_sort,
                ragged_buffer_factor=ragged_buffer_factor,
                use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
                zero_tail=zero_tail,
            )
        else:
          resolve_r2a_tc_sort(num_ep, False, x.dtype)
          zero_tail = ragged_buffer_factor > 0.0 or has_gmm_quantization()
          # Batch is replicated across `expert`, so no `ragged_all_to_all` receive buffer is allocated;
          # `required_rbf` stays `None` (same as `num_ep == 1` below).
          x, local_sorted_indices, group_sizes, selected_experts = RoutedMoE.local_permute(
              x,
              global_group_sizes[None, :],
              local_expert_size,
              shard_index=expert_shard_id,
              is_offset=True,
              global_sorted_experts=selected_experts,
              use_custom_sort_vjp=self.config.use_custom_sort_vjp,
              use_ragged_sort=self.config.use_ragged_sort,
              ragged_buffer_factor=ragged_buffer_factor,
              use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
              zero_tail=zero_tail,
          )
          if log_dropped_frac and not force_dropless and self.get_ragged_buffer_factor() > 0.0:
            kept_on_shard = jnp.sum(group_sizes).astype(jnp.float32)
            kept_in_slice = jax.lax.psum(kept_on_shard, axis_name=self._expert_parallelism_name)
            routed_in_slice = jnp.sum(global_group_sizes).astype(jnp.float32)
            dropped_in_slice = jnp.maximum(routed_in_slice - kept_in_slice, 0.0)
            dropped_frac = global_dropped_frac(dropped_in_slice, routed_in_slice)
      else:
        resolve_r2a_tc_sort(num_ep, is_batch_sharded_by_expert, None if x is None else x.dtype)
        if log_dropped_frac and not force_dropless and self.get_ragged_buffer_factor() > 0.0:
          routed_in_slice = jnp.sum(group_sizes).astype(jnp.float32)
          if local_group_sizes is not None:
            kept_in_slice = jnp.sum(local_group_sizes).astype(jnp.float32)
          else:
            kept_in_slice = routed_in_slice
          dropped_in_slice = jnp.maximum(routed_in_slice - kept_in_slice, 0.0)
          dropped_frac = global_dropped_frac(dropped_in_slice, routed_in_slice)

      if log_max_load_ratio and max_load_ratio is None and num_ep == 1:
        max_load_ratio = jnp.float32(1.0)

      return (
          x,
          RouteOutput(
              group_sizes=group_sizes,
              selected_experts=selected_experts,
              sorted_selected_experts=sorted_selected_experts,
              weights=weights,
              lb_loss=lb_loss,
              bias_updates=bias_updates,
              local_group_sizes=local_group_sizes,
              has_overflow=has_overflow,
              required_rbf=required_rbf,
              max_load_ratio=max_load_ratio,
              sorted_weights=sorted_weights,
              dropped_frac=dropped_frac,
          ),
          RouteMetadata(
              expert_shard_id=expert_shard_id,
              local_sorted_indices=local_sorted_indices,
              all_shards_group_sizes=all_shards_group_sizes,
              reshaped_group_sizes=reshaped_group_sizes,
              replica_plan=replica_plan,
              dispatch_a2a_params=dispatch_a2a_params,
              combine_a2a_params=combine_a2a_params,
              dispatch_buffer_size=dispatch_buffer_size,
              local_tc_routing=local_tc_routing,
          ),
      )

    def route(
        x,
        logits,
        pre_bias_logits,
        rngs,
        input_ids=None,
        forced_routed_experts=None,
        force_dropless=False,
        per_expert_scale=None,
        skip_token_gather=False,
        token_mask=None,
        gathered_topk=None,
        replica_gather_axes=(),
    ):
      """Performs both across device and within device token routing/sorting"""
      num_ep = self.get_expert_parallelism_size()
      expert_shard_id = jax.lax.axis_index(self._expert_parallelism_name) if num_ep > 1 else 0

      if self.config.use_ring_of_experts:
        if self.config.expert_replicas_per_device > 0:
          raise NotImplementedError(
              "expert replication is only supported on the ragged all-to-all path (use_ring_of_experts=False)."
          )
        return roe_ag_and_route(
            x,
            logits,
            pre_bias_logits,
            num_ep,
            expert_shard_id,
            rngs,
            input_ids=input_ids,
            forced_routed_experts=forced_routed_experts,
            force_dropless=force_dropless,
            per_expert_scale=per_expert_scale,
            skip_token_gather=skip_token_gather,
            token_mask=token_mask,
            gathered_topk=gathered_topk,
        )
      else:
        return ra2a_and_route(
            x,
            logits,
            pre_bias_logits,
            num_ep,
            expert_shard_id,
            rngs,
            input_ids=input_ids,
            forced_routed_experts=forced_routed_experts,
            force_dropless=force_dropless,
            per_expert_scale=per_expert_scale,
            skip_token_gather=skip_token_gather,
            token_mask=token_mask,
            replica_gather_axes=replica_gather_axes,
        )

    def non_expert_axes(pspec_dim_axes):
      """Drops the expert-parallel mesh axis name(s) from one PartitionSpec entry (flat dim 0 = (expert, fsdp))."""
      if pspec_dim_axes is None:
        return None
      ep = self._expert_parallelism_name
      ep_names = set(ep) if isinstance(ep, tuple) else {ep}
      axes = (pspec_dim_axes,) if isinstance(pspec_dim_axes, str) else tuple(pspec_dim_axes)
      return tuple(ax for ax in axes if ax not in ep_names)

    def get_active_sharding_axes(pspec_dim_axes, tensor_dim_index):
      if pspec_dim_axes is None:
        return []
      axes = (pspec_dim_axes,) if isinstance(pspec_dim_axes, str) else pspec_dim_axes
      active = []
      for ax in axes:
        if ax and self.mesh.shape.get(ax, 1) > 1:
          active.append((ax, tensor_dim_index))
      return active

    def get_wi_gmm_params():
      wi_gather_axes = []
      if weight_gather:
        # weight_gather implies either exp or embed_moe is sharded.
        if self.config.moe_flat_fsdp_weights:
          # Flat wi [E * In, Hidden]: gather the non-expert (FSDP) axes of dim 0, then Hidden(1).
          wi_gather_axes.extend(get_active_sharding_axes(non_expert_axes(w0_pspec[0]), 0))
          wi_gather_axes.extend(get_active_sharding_axes(w0_pspec[1], 1))
        else:
          if self.config.shard_exp_on_fsdp:
            # wi [Experts, In, Hidden] -> Gather Exp(0)
            wi_gather_axes.extend(get_active_sharding_axes(w0_pspec[0], 0))
          else:
            # Gather In(1) where embed_moe is sharded.
            wi_gather_axes.extend(get_active_sharding_axes(w0_pspec[1], 1))
          # Gather Hidden(2)
          wi_gather_axes.extend(get_active_sharding_axes(w0_pspec[2], 2))
      wi_tile_size = (
          fwd_tile("wi_tile_fwd_batch_seq"),  # m (LHS batch)
          fwd_tile("wi_tile_fwd_embed_dim"),  # k  (contracting)
          fwd_tile("wi_tile_fwd_mlp_dim"),  # n (RHS batch)
          self.config.wi_tile_dlhs_batch_seq,  # m (LHS batch)
          self.config.wi_tile_dlhs_mlp_dim,  # k (contracting)
          self.config.wi_tile_dlhs_embed_dim,  # n (RHS batch)
          self.config.wi_tile_drhs_batch_seq,  # Called m in megablox, but this is contracting
          self.config.wi_tile_drhs_embed_dim,  # Called k in megablox, but this is LHS batch dim
          self.config.wi_tile_drhs_mlp_dim,  # Called n in megablox, and indeed is RHS batch dim
      )
      return wi_gather_axes, wi_tile_size

    def get_wo_gmm_params():
      wo_gather_axes = []
      if weight_gather:
        # weight_gather implies either exp or embed_moe is sharded.
        if self.config.moe_flat_fsdp_weights:
          # Flat wo [E * Hidden, Out]: gather the non-expert (FSDP) axes of dim 0, then Out(1).
          wo_gather_axes.extend(get_active_sharding_axes(non_expert_axes(wo_pspec[0]), 0))
          wo_gather_axes.extend(get_active_sharding_axes(wo_pspec[1], 1))
        else:
          if self.config.shard_exp_on_fsdp:
            # wo [Experts, Hidden, Out] -> Gather Exp(0)
            wo_gather_axes.extend(get_active_sharding_axes(wo_pspec[0], 0))
          else:
            # Gather Out(2) where embed_moe is sharded.
            wo_gather_axes.extend(get_active_sharding_axes(wo_pspec[2], 2))
          # Gather Hidden(1)
          wo_gather_axes.extend(get_active_sharding_axes(wo_pspec[1], 1))
      wo_tile_size = (
          fwd_tile("wo_tile_fwd_batch_seq"),  # m (LHS batch)
          fwd_tile("wo_tile_fwd_mlp_dim"),  # k (contracting)
          fwd_tile("wo_tile_fwd_embed_dim"),  # n (RHS batch)
          self.config.wo_tile_dlhs_batch_seq,  # m (LHS batch)
          self.config.wo_tile_dlhs_embed_dim,  # k (contracting)
          self.config.wo_tile_dlhs_mlp_dim,  # n (RHS)
          self.config.wo_tile_drhs_batch_seq,  # Called m in megablox, but this is contracting
          self.config.wo_tile_drhs_mlp_dim,  # Called k in megablox, but this is LHS batch dim
          self.config.wo_tile_drhs_embed_dim,  # Called n in megablox, and indeed is the RHS batch dim
      )
      return wo_gather_axes, wo_tile_size

    def gmm_up(
        x,
        w0,
        w1,
        w0_bias,
        w1_bias,
        gmm_fn,
        _weight_gather,
        partial_accum0=None,
        partial_accum1=None,
        mask=None,
        gather_weights=True,
        return_weights=False,
        rhs_amax=None,
        group_sizes=None,
        group_offset=None,
    ):
      """Run the two up-projections (gate + up) and apply the FFN activation."""
      wi_gather_axes, wi_tile_size = get_wi_gmm_params()
      if not gather_weights:
        wi_gather_axes = []
      use_te_bias = self.config.use_te_grouped_gemm and self.config.mlp_bias
      wi_fwd_rhs_buffer_count = self.config.wi_tile_fwd_rhs_buffer_count or None

      def _gmm_maybe_bias(x_, w_, bias_, partial_sum=None, *, return_lhs=False, return_rhs=False, rhs_amax_=None):
        # With return_lhs / return_rhs, gmm returns (out, [lhs], [rhs]); bias and mask apply to `out` only.
        te_bias = use_te_bias and bias_ is not None
        res = gmm_fn(
            x_,
            w_,
            tiling=wi_tile_size,
            weight_gather_axes=wi_gather_axes,
            partial_sum=partial_sum,
            return_lhs=return_lhs,
            return_rhs=return_rhs,
            bias=bias_ if te_bias else None,
            rhs_amax=rhs_amax_,
            **({"fwd_rhs_buffer_count": wi_fwd_rhs_buffer_count} if wi_fwd_rhs_buffer_count is not None else {}),
        )
        layer, extras = (res[0], tuple(res[1:])) if return_lhs or return_rhs else (res, ())
        if te_bias:
          if mask is not None:
            layer = jnp.where(mask[:, None], layer, 0)
        elif self.config.mlp_bias and bias_ is not None:
          layer = layer + bias_
          if mask is not None:
            layer = jnp.where(mask[:, None], layer, 0)
        return (layer, *extras) if extras else layer

      w0_amax, w1_amax = (None, None) if rhs_amax is None else rhs_amax
      if self.config.prefuse_moe_weights:
        # w1 is None when the fused (G, K, 2N) wi was passed through as one operand; otherwise w0/w1 are
        # adjacent slices of it, so XLA elides this concat.
        if w1 is None:
          w_fused = w0
        elif isinstance(w0, quantizations.Fp8SteWeight):
          w_fused = quantizations.Fp8SteWeight.concat_last(w0, w1)
        else:
          w_fused = jnp.concatenate([w0, w1], axis=-1)
        if use_wi_fused_swiglu:
          assert not return_weights
          silu_out = gmm_silu_local(
              x,
              w_fused,
              wi_tile_size,
              group_sizes,
              group_offset,
              fwd_rhs_buffer_count=wi_fwd_rhs_buffer_count,
              return_pre_act=use_wo_fused_dswiglu,
          )
          if use_wo_fused_dswiglu:
            act, gate, up = silu_out
            return act, (gate, up)
          return silu_out, None
        fused_bias = None
        if use_te_bias and w0_bias is not None and w1_bias is not None:
          fused_bias = jnp.concatenate([w0_bias, w1_bias], axis=-1)
        fused_amax = None
        if rhs_amax is not None:  # Fused [w0 | w1]: max per tensor, else concat.
          if self.config.moe_weight_quantization_granularity == "per_tensor":
            fused_amax = jnp.maximum(w0_amax, w1_amax)
          else:
            fused_amax = jnp.concatenate([w0_amax, w1_amax], axis=-1)
        out = _gmm_maybe_bias(x, w_fused, fused_bias, rhs_amax_=fused_amax)
        layer_w0, layer_w1 = _split_gate_up(out)
        if self.config.mlp_bias and not use_te_bias and w0_bias is not None and w1_bias is not None:
          layer_w0 = layer_w0 + w0_bias
          layer_w1 = layer_w1 + w1_bias
          if mask is not None:
            layer_w0 = jnp.where(mask[:, None], layer_w0, 0)
            layer_w1 = jnp.where(mask[:, None], layer_w1, 0)
        layer_w0 = adc.checkpoint_name(adc.checkpoint_name(layer_w0, "mlpwi_0"), "moe_mlpwi_0")
        layer_w1 = adc.checkpoint_name(layer_w1, "moe_mlpwi_1")
        return layer_w0, layer_w1
      else:
        # With moe_accumulate_wi_dlhs, the wi_0 GMM returns its input and the wi_1 GMM consumes that, so in the
        # backward pass the wi_1 DLHS arrives as the cotangent of the returned input and the wi_0 DLHS GMM
        # accumulates onto it in place (gmm_v2 partial_sum) instead of a separate add of the two DLHS.
        accum_wi_dlhs = self.config.moe_accumulate_wi_dlhs
        layer_w0 = _gmm_maybe_bias(
            x, w0, w0_bias, partial_accum0, return_lhs=accum_wi_dlhs, return_rhs=return_weights, rhs_amax_=w0_amax
        )
        x_for_w1 = x
        if accum_wi_dlhs and return_weights:
          layer_w0, x_for_w1, w0 = layer_w0
        elif accum_wi_dlhs:
          layer_w0, x_for_w1 = layer_w0
        elif return_weights:
          layer_w0, w0 = layer_w0
        layer_w0 = adc.checkpoint_name(adc.checkpoint_name(layer_w0, "mlpwi_0"), "moe_mlpwi_0")

        layer_w1 = _gmm_maybe_bias(x_for_w1, w1, w1_bias, partial_accum1, return_rhs=return_weights, rhs_amax_=w1_amax)
        if return_weights:
          layer_w1, w1 = layer_w1
        layer_w1 = adc.checkpoint_name(layer_w1, "moe_mlpwi_1")
        if return_weights:
          return layer_w0, layer_w1, w0, w1
        return layer_w0, layer_w1

    def local_gmm_groups(x, routing, route_metadata):
      """Returns the group sizes and group offset of this shard's experts in `x`."""
      num_ep = self.get_expert_parallelism_size()
      num_experts_per_shard = self.num_experts // num_ep
      if self.config.use_ring_of_experts and x.shape[0] < routing.sorted_selected_experts.shape[0]:
        return routing.local_group_sizes, 0
      if self.config.use_ragged_sort and self.config.use_ring_of_experts:
        return routing.group_sizes, route_metadata.expert_shard_id * num_experts_per_shard
      return routing.group_sizes, 0

    def local_rows_mask(x, routing, route_metadata):
      """Returns a mask for the rows of `x` that belong to this shard's experts."""
      group_sizes, group_offset = local_gmm_groups(x, routing, route_metadata)
      num_experts_per_shard = self.num_experts // self.get_expert_parallelism_size()
      group_ends = jnp.cumulative_sum(group_sizes, include_initial=True)
      rows = jnp.arange(x.shape[0])
      return (rows >= group_ends[group_offset]) & (rows < group_ends[group_offset + num_experts_per_shard])

    def local_expert_ids(x, routing, route_metadata):
      """Returns per-row local expert ids for `x`. Values outside `local_rows_mask` are unused."""
      _, group_offset = local_gmm_groups(x, routing, route_metadata)
      num_experts_per_shard = self.num_experts // self.get_expert_parallelism_size()
      return jnp.clip(routing.selected_experts - group_offset, 0, num_experts_per_shard - 1)

    def get_gmm_for_local_experts(x, routing, route_metadata):
      """Return a partial GMM function with preconfigured routing params."""
      group_sizes, group_offset = local_gmm_groups(x, routing, route_metadata)
      return functools.partial(
          gmm,
          group_sizes=group_sizes,
          expert_assignments=routing.selected_experts,
          group_offset=group_offset,
      )

    def unsort_output_and_ra2a(
        intermediate_output,
        routing,
        route_metadata,
        output_shape,
        is_batch_sharded_by_expert,
        force_dropless=False,
    ):
      """Unsort tokens and return them to original shards using ragged all-to-all."""
      # Token Combine: leg 2 (forward) and leg 3 (backward) of the EP ragged all-to-all. With ring of experts,
      # moe_quantize_combine_bwd_method applies to the ring's all-gather instead.
      use_pallas, pallas_vmem_budget, pallas_tpu_gen = _mesh_pallas_tpu_opts(self.mesh)
      if self.config.moe_quantize_a2a_pallas_fallback:
        use_pallas = False
      combine_ra2a = functools.partial(
          _quantized_ragged_all_to_all,
          axis_name=self._expert_parallelism_name,
          fwd_method=self.config.moe_quantize_combine_fwd_method,
          bwd_method="" if self.config.use_ring_of_experts else self.config.moe_quantize_combine_bwd_method,
          pack_scales=self.config.moe_quantize_a2a_pack_scales,
          use_pallas=use_pallas,
          pallas_vmem_budget_bytes=pallas_vmem_budget,
          sr_salt=2,
          pallas_tpu_generation=pallas_tpu_gen,
      )
      if is_batch_sharded_by_expert:
        buffer_size = intermediate_output.shape[0]
        ragged_buffer_factor = -1.0 if force_dropless else self.get_ragged_buffer_factor()
        zero_tail = ragged_buffer_factor > 0.0 or has_gmm_quantization()
        # locally unpermute back to the original order
        if route_metadata.local_tc_routing is not None:
          tc_is_tpu = is_local_tpu_mesh()
          keep_3d_in = intermediate_output.ndim == 3
          tc_blocks = (
              self.config.moe_tc_ragged_gather_block_size,
              resolve_tc_flatten_block_size(),
              keep_3d_in,
              True,
              tc_is_tpu,
          )
          local_output = tc_unsort_reduce(
              intermediate_output,
              route_metadata.local_tc_routing,
              buffer_size,
              1,
              tc_blocks,
              zero_tail,
          )
        elif self.config.use_ragged_sort:
          # Mirror the ragged-prefix gather used in `local_permute`. The
          # un-permute can use the same valid-prefix length because the
          # routed token count is identical for forward and backward.
          valid_end = jnp.sum(routing.group_sizes).astype(jnp.int32)
          local_output = a2a_ragged_unsort(
              intermediate_output,
              jnp.argsort(route_metadata.local_sorted_indices),  # pylint: disable=undefined-variable
              valid_end,
              use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
              zero_tail=zero_tail,
          )
        else:
          local_output = _sort_activations(
              intermediate_output,
              jnp.argsort(route_metadata.local_sorted_indices),
              self.config.use_custom_sort_vjp,
              inv_sort_indices=route_metadata.local_sorted_indices,
          )
        if route_metadata.combine_a2a_params is not None and route_metadata.dispatch_a2a_params is not None:
          if intermediate_output.shape[0] != route_metadata.dispatch_buffer_size:
            raise ValueError(
                f"Expected intermediate_output leading dim {route_metadata.dispatch_buffer_size}, "
                f"got {intermediate_output.shape[0]}."
            )
          input_offsets, send_sizes, output_offsets, recv_sizes = route_metadata.combine_a2a_params
          dispatch_params = route_metadata.dispatch_a2a_params
        else:
          num_ep = self.get_expert_parallelism_size()
          input_offsets, send_sizes, output_offsets, recv_sizes = RoutedMoE.get_all_to_all_params(
              route_metadata.all_shards_group_sizes,
              route_metadata.expert_shard_id,
              num_ep,
              ragged_buffer_factor=ragged_buffer_factor,
              buffer_size=buffer_size,
              is_dispatch=False,
          )
          dispatch_params = RoutedMoE.get_all_to_all_params(
              route_metadata.all_shards_group_sizes,
              route_metadata.expert_shard_id,
              num_ep,
              ragged_buffer_factor=ragged_buffer_factor,
              buffer_size=buffer_size,
              is_dispatch=True,
          )
        fwd_unwritten = "segments" if ragged_buffer_factor > 0.0 else "none"
        bwd_unwritten = "none" if self.config.use_ragged_sort else "prefix"
        return combine_ra2a(
            local_output,
            output_shape,
            input_offsets,
            send_sizes,
            output_offsets,
            recv_sizes,
            rev_routing=dispatch_params,
            fwd_unwritten=fwd_unwritten,
            bwd_unwritten=bwd_unwritten,
            fwd_local_out_offsets=dispatch_params[0] if ragged_buffer_factor > 0.0 else None,
        )

      # If batch is replicated across EP shards then each shard should send
      # 0..local_shard_size data to the other shards and receive the
      # local_shard data from all of the other shards using ragged_all_to_all.
      input_offsets, send_sizes, output_offsets, recv_sizes = RoutedMoE.get_all_to_all_params(
          route_metadata.reshaped_group_sizes,
          route_metadata.expert_shard_id,
          self.get_expert_parallelism_size(),
          is_batch_sharded=False,
          is_dispatch=False,
      )
      return combine_ra2a(
          intermediate_output,
          output_shape,
          input_offsets,
          send_sizes,
          output_offsets,
          recv_sizes,
      )

    def moe_emb_chunking(
        x,
        logits,
        pre_bias_logits,
        w0,
        w1,
        w0_bias,
        w1_bias,
        wo_bias,
        sharded_input_ids,
        rngs,
        embed_dim,
        forced_routed_experts=None,
        per_expert_scale=None,
        token_mask=None,
    ):
      """Overlap token all-gather and GMM computation along embedding dimension."""
      num_ep = self.get_expert_parallelism_size()
      expert_shard_id = jax.lax.axis_index(self._expert_parallelism_name) if num_ep > 1 else 0

      chunk_dim = embed_dim // self.config.num_moe_emb_chunks
      chunk_rngs_key = (
          rngs.params() if rngs is not None and hasattr(rngs, "params") and callable(getattr(rngs, "params")) else None
      )

      first_x_unrouted = jax.lax.dynamic_slice_in_dim(x, 0, chunk_dim, axis=2)
      cur_x_chunk, routing, route_metadata = roe_ag_and_route(
          first_x_unrouted,
          logits,
          pre_bias_logits,
          num_ep,
          expert_shard_id,
          chunk_rngs_key,
          input_ids=sharded_input_ids,
          forced_routed_experts=forced_routed_experts,
          per_expert_scale=per_expert_scale,
          token_mask=token_mask,
      )

      if self.config.mlp_bias:
        bias_experts = local_expert_ids(cur_x_chunk, routing, route_metadata)
        if not self.config.use_te_grouped_gemm:
          w0_bias, w1_bias, wo_bias = self.transform_bias(bias_experts, w0_bias, w1_bias, wo_bias)
        elif self.get_tensor_parallelism_size() > 1:
          # TE fuses per-expert wi bias in the GEMM. wo bias is added after
          # psum_scatter, so index it per token like the non-TE path.
          (wo_bias,) = self.transform_bias(bias_experts, wo_bias)

      partial_sum0 = jnp.zeros((cur_x_chunk.shape[0], w0.shape[-1]), dtype=cur_x_chunk.dtype)
      partial_sum1 = jnp.zeros((cur_x_chunk.shape[0], w1.shape[-1]), dtype=cur_x_chunk.dtype)

      def scan_fn(carry, _):
        cur_x, ps0, ps1, chunk_idx = carry

        cur_w0 = jax.lax.dynamic_slice_in_dim(w0, chunk_idx * chunk_dim, chunk_dim, axis=1)
        cur_w1 = jax.lax.dynamic_slice_in_dim(w1, chunk_idx * chunk_dim, chunk_dim, axis=1)
        gmm_fn = get_gmm_for_local_experts(cur_x, routing, route_metadata)
        next_ps0, next_ps1 = gmm_up(
            cur_x,
            cur_w0,
            cur_w1,
            None,  # Only add biases once at the end of the loop
            None,  # Only add biases once at the end of the loop
            gmm_fn,
            weight_gather,
            partial_accum0=ps0,
            partial_accum1=ps1,
        )
        next_x_unrouted = jax.lax.dynamic_slice_in_dim(x, (chunk_idx + 1) * chunk_dim, chunk_dim, axis=2)
        next_x, _, _ = roe_ag_and_route(
            next_x_unrouted,
            logits,
            pre_bias_logits,
            num_ep,
            expert_shard_id,
            chunk_rngs_key,
            input_ids=sharded_input_ids,
            forced_routed_experts=forced_routed_experts,
            per_expert_scale=per_expert_scale,
            token_mask=token_mask,
        )
        return (next_x, next_ps0, next_ps1, chunk_idx + 1), None

      (last_x_chunk, ps0, ps1, _), _ = jax.lax.scan(
          scan_fn,
          (cur_x_chunk, partial_sum0, partial_sum1, 0),
          None,
          length=self.config.num_moe_emb_chunks - 1,
      )
      # gmm the last chunk
      last_w0 = jax.lax.dynamic_slice_in_dim(w0, (self.config.num_moe_emb_chunks - 1) * chunk_dim, chunk_dim, axis=1)
      last_w1 = jax.lax.dynamic_slice_in_dim(w1, (self.config.num_moe_emb_chunks - 1) * chunk_dim, chunk_dim, axis=1)
      gmm_fn = get_gmm_for_local_experts(last_x_chunk, routing, route_metadata)
      mask = local_rows_mask(last_x_chunk, routing, route_metadata) if self.config.mlp_bias else None
      output0, output1 = gmm_up(
          last_x_chunk,
          last_w0,
          last_w1,
          w0_bias,
          w1_bias,
          gmm_fn,
          weight_gather,
          partial_accum0=ps0,
          partial_accum1=ps1,
          mask=mask,
      )
      return output0, output1, gmm_fn, routing, route_metadata, wo_bias

    def fused_gmm3d_experts(x_tokens, routing, wi_fused, wo, batch_size, sequence_length):
      """moe_use_fused_gmm3d: routed experts of all local tokens with the Lineage fused 3D-layout GMM kernels.

      The routing permutation (`routing.sorted_selected_experts`), the fp8 token quantization, the SwiGLU, the
      routing coefficients and the top-k combine are fused into the expert GMMs (see moe_fused_gmm3d.py), so no
      sorted token buffer is materialized in HBM and the SparseCore sort / gather / scatter disappear.
      """
      use_ep = self.config.use_ring_of_experts and routing.tc_routing is not None
      if self.get_tensor_parallelism_size() != 1 or (not use_ep and self.get_expert_parallelism_size() != 1):
        raise NotImplementedError(
            "moe_use_fused_gmm3d requires tensor parallelism 1 and either expert parallelism 1 or "
            "use_ring_of_experts=True."
        )
      if self.config.mlp_bias:
        raise NotImplementedError("moe_use_fused_gmm3d does not support mlp_bias.")
      if (
          self.config.decoder_block in (ctypes.DecoderBlockType.LLAMA4, ctypes.DecoderBlockType.GPT_OSS)
          or self.config.mlp_activations_limit > 0.0
          or isinstance(x_tokens, qpl.QArray)
      ):
        raise NotImplementedError(
            "moe_use_fused_gmm3d does not support Llama4/GPT-OSS FFN, mlp_activations_limit, or pre-quantized tokens."
        )
      if wi_fused is None or wo is None:
        raise ValueError("moe_use_fused_gmm3d needs the fused gate weight (w0_kernel) and wo.")
      num_tokens = batch_size * sequence_length
      emb_dim = x_tokens.shape[-1]
      mlp_dim = wi_fused.shape[-1] // 2
      # fp8 per-tensor static scales from the qwix gmm rule (fixed act / weight calibration), like the QAG
      # path of mblx.gmm. Without a rule (unquantized), the pure-JAX reference runs in the compute dtype.
      rule = None
      if self.config.quantization and self.config.use_qwix_quantization:
        rule = qpl.get_current_rule("gmm")
        if rule is not None and not isinstance(rule, qwix.QtRule):
          raise ValueError("Expect a QtRule for quantized training.")
      # Kernels only on a TPU compile target (the local backend may be CPU during train_compile).
      use_reference = self.mesh.devices.flat[0].platform != "tpu"
      if rule is not None and rule.act_qtype is not None:
        for name, method in (
            ("act", rule.act_calibration_method),
            ("weight", rule.weight_calibration_method),
        ):
          if not quantizations.is_static_calibration(method):
            raise NotImplementedError(f"moe_use_fused_gmm3d needs a fixed {name} calibration, got {method!r}.")
        act_qtype, weight_qtype = rule.act_qtype, rule.weight_qtype
        bwd_qtype = getattr(rule, "bwd_qtype", None)
        act_scale = quantizations.get_static_scale(act_qtype, rule.act_calibration_method)
        weight_scale = quantizations.get_static_scale(weight_qtype, rule.weight_calibration_method)
        if bwd_qtype is None:
          if not use_reference:
            raise NotImplementedError("moe_use_fused_gmm3d kernels need a bwd_qtype (fp8_full).")
        else:
          bwd_cal = getattr(rule, "bwd_calibration_method", None)
          if bwd_cal not in (None, "absmax"):
            raise NotImplementedError(
                f"moe_use_fused_gmm3d only supports 'absmax' bwd_calibration_method, got {bwd_cal!r}."
            )
      else:
        if not use_reference:
          raise NotImplementedError("moe_use_fused_gmm3d kernels need fp8_full qwix quantization.")
        act_qtype = weight_qtype = bwd_qtype = None
        act_scale = weight_scale = 1.0
      wi_gather_axes, _ = get_wi_gmm_params()
      wo_gather_axes, _ = get_wo_gmm_params()
      for axes in (wi_gather_axes, wo_gather_axes):
        if any(dim != 0 for _, dim in axes):
          raise ValueError(f"moe_use_fused_gmm3d expects flat weights gathered on dim 0, got {axes}.")
      params = moe_fused_gmm3d.FusedGmm3dParams(
          num_experts=self.num_experts // self.get_expert_parallelism_size() if use_ep else self.num_experts,
          top_k=self.num_experts_per_tok,
          emb_dim=emb_dim,
          mlp_dim=mlp_dim,
          act_qtype=act_qtype,
          weight_qtype=weight_qtype,
          bwd_qtype=bwd_qtype,
          act_scale=act_scale,
          weight_scale=weight_scale,
          compute_dtype=jnp.dtype(self.dtype),
          grad_dtype=jnp.dtype(self.dtype),
          wi_gather_axes=tuple(axis for axis, _ in wi_gather_axes),
          wo_gather_axes=tuple(axis for axis, _ in wo_gather_axes),
          gate_tile_m=int(getattr(self.config, "moe_fused_gmm3d_gate_tile_m", 768)),
          gate_tile_k=int(getattr(self.config, "moe_fused_gmm3d_gate_tile_k", 1024)),
          dgrad_tile_rows=int(getattr(self.config, "moe_fused_gmm3d_dgrad_tile_rows", 256)),
          dgrad_bucket_rows=int(getattr(self.config, "moe_fused_gmm3d_dgrad_bucket_rows", 128)),
          dgrad_tile_n=int(getattr(self.config, "moe_fused_gmm3d_dgrad_tile_n", 512)),
          dgrad_tile_k=int(getattr(self.config, "moe_fused_gmm3d_dgrad_tile_k", 1024)),
          dx_tile_m=int(getattr(self.config, "moe_fused_gmm3d_dx_tile_m", 512)),
          dx_tile_k=int(getattr(self.config, "moe_fused_gmm3d_dx_tile_k", 3072)),
          dx_tile_n=int(getattr(self.config, "moe_fused_gmm3d_dx_tile_n", 2048)),
          dw_tile_k=int(getattr(self.config, "moe_fused_gmm3d_dw_tile_k", 1024)),
          use_gmm_linear_combine=bool(getattr(self.config, "moe_fused_gmm3d_gmm_combine", True)),
          split_gate_bwd=bool(getattr(self.config, "moe_fused_gmm3d_split_gate_bwd", True)),
          split_dw_gate=bool(getattr(self.config, "moe_fused_gmm3d_split_dw_gate", True)),
          prequant_dy=bool(getattr(self.config, "moe_fused_gmm3d_prequant_dy", False)),
          early_dwo_rs=bool(getattr(self.config, "moe_fused_gmm3d_early_dwo_rs", False)),
          sc_routed_gather=bool(getattr(self.config, "moe_fused_gmm3d_sc_routed_gather", False)),
          exact_topk_combine=False if use_ep else bool(getattr(self.config, "moe_fused_gmm3d_exact_topk_combine", False)),
          exact_topk_out_2d=bool(getattr(self.config, "moe_fused_gmm3d_exact_topk_out_2d", False)),
          inv_perm_combine=bool(getattr(self.config, "moe_fused_gmm3d_inv_perm_combine", False)),
          relayout_x_2d_to_3d=bool(getattr(self.config, "moe_fused_gmm3d_relayout_x_2d_to_3d", False)),
          fused_quant_relayout=bool(getattr(self.config, "moe_fused_gmm3d_fused_quant_relayout", False)),
          overlap_dcoeffs_scatter=bool(getattr(self.config, "moe_fused_gmm3d_overlap_dcoeffs_scatter", False)),
          wgrad_schedule_mode=int(getattr(self.config, "moe_fused_gmm3d_wgrad_schedule_mode", 0) or 0),
          wi_ag_latency_ns=int(getattr(self.config, "moe_wi_ag_latency_ns", 0) or 0),
          save_reduce_meta=False if use_ep else _save_packed_routing_maps(self.config),
          use_reference=use_reference,
      )
      for w_name, w_arr in (("wi_fused", wi_fused), ("wo", wo)):
        if ctypes.is_fp8_dtype(w_arr.dtype) and (weight_qtype is None or w_arr.dtype != weight_qtype):
          raise ValueError(
              f"moe_use_fused_gmm3d received FP8 {w_name} with dtype {w_arr.dtype}, "
              f"which does not match expected weight_qtype={weight_qtype}."
          )
      wi_in = wi_fused if (weight_qtype is not None and wi_fused.dtype == weight_qtype) else wi_fused.astype(self.dtype)
      wo_in = wo if (weight_qtype is not None and wo.dtype == weight_qtype) else wo.astype(self.dtype)
      if use_ep:
        tc_routing = routing.tc_routing
        cap = tc_routing.token_ids_sorted.shape[0]
        w_rows = tc_buffer_row_weights(tc_routing, jnp.ravel(routing.weights), cap)
        x_local_3d = jnp.reshape(x_tokens, (-1, emb_dim // 128, 128)).astype(self.dtype)
        y3d = quantizations.without_qwix_interception(moe_fused_gmm3d.fused_moe_experts_ep)(
            params,
            x_local_3d,
            wi_in,
            wo_in,
            w_rows[:, None],
            tc_routing.token_ids_sorted,
            routing.local_group_sizes.astype(jnp.int32),
            tc_routing.count,
            ep_axis_name=self._expert_parallelism_name,
            ep_ag_fn=_ep_all_gather,
            precomputed_reduce_meta=tc_routing.reduce_meta,
        )
        output = jnp.reshape(y3d, (-1, sequence_length, *y3d.shape[1:]))
        combine_bwd_method = self.config.moe_quantize_combine_bwd_method
        if combine_bwd_method:
          output = _moe_combine_psum_scatter(
              output,
              self._expert_parallelism_name,
              scatter_dimension=0,
              tiled=True,
              bwd_method=combine_bwd_method,
          )
        else:
          output = jax.lax.psum_scatter(
              output,
              self._expert_parallelism_name,
              scatter_dimension=0,
              tiled=True,
          )
        output = jnp.reshape(output, (batch_size, sequence_length, emb_dim)).astype(self.dtype)
        return adc.checkpoint_name(adc.checkpoint_name(output, "mlpwo"), "moe_mlpwo")
      sort_indices = routing.sorted_selected_experts.astype(jnp.int32)
      # Routing coefficients in sorted-slot order (fused into the GLU epilogue). A [C, 1] gather with unique
      # indices: its transpose is a [C, 1] scatter-add of the coefficient gradient (no second argsort).
      if routing.sorted_weights is not None and not params.overlap_dcoeffs_scatter:
        sorted_coeffs = routing.sorted_weights
      else:
        weights_flat = jnp.reshape(routing.weights, (-1, 1)).astype(jnp.float32)
        sorted_coeffs = (
            weights_flat
            if params.overlap_dcoeffs_scatter
            else weights_flat.at[sort_indices].get(mode="promise_in_bounds", unique_indices=True)
        )
      y2d = quantizations.without_qwix_interception(moe_fused_gmm3d.fused_moe_experts)(
          params,
          jnp.reshape(x_tokens, (num_tokens, emb_dim)).astype(self.dtype),
          wi_in,
          wo_in,
          sorted_coeffs,
          sort_indices,
          routing.group_sizes.astype(jnp.int32),
      )
      y2d = adc.checkpoint_name(adc.checkpoint_name(y2d, "mlpwo"), "moe_mlpwo")
      return jnp.reshape(y2d, (batch_size, sequence_length, emb_dim)).astype(self.dtype)

    def _tag_routed(x, routing, route_metadata):
      # moe_x_sorted: tag the routed (expert-sorted) MoE input and its small routing/metadata
      # bundle for the custom remat policy. With moe_x_sorted=device the backward loads these
      # instead of re-running route(), which removes the rematted dispatch token all-gather (EP
      # axis) and the SparseCore ragged sort from the backward pass; the expert GMMs re-run from
      # the saved tensor. The routing/metadata leaves (indices, group sizes, weights) are tiny but
      # must be saved too, or the sort re-runs just to reproduce them. Tags are inert under the
      # default moe_x_sorted=remat. tree.map so a QArray input (moe_quantize_token_all_gather)
      # gets its qvalue/scale leaves tagged.
      def _cn(t):
        return adc.checkpoint_name(t, "moe_x_sorted") if isinstance(t, jax.Array) else t

      if isinstance(x, quantizations.Fp8SteTokens):
        # Tag only the compact 1-byte FP8 codes and per-row f32 scale; never tag the bf16 zero-broadcast `ste`.
        x_tagged = dataclasses.replace(x, codes=_cn(x.codes), scale=_cn(x.scale))
      else:
        x_tagged = jax.tree.map(_cn, x)
      return x_tagged, jax.tree.map(_cn, routing), jax.tree.map(_cn, route_metadata)

    def _up_projection(
        x,
        routing,
        route_metadata,
        w0,
        w1,
        w0_bias,
        w1_bias,
        wo_bias,
        gather_weights=True,
        return_weights=False,
        already_tagged=False,
        moe_qwag_weight_amax=None,
    ):
      """The gate and up projections of the routed tokens `x`."""
      if not already_tagged:
        x, routing, route_metadata = _tag_routed(x, routing, route_metadata)
      mask = local_rows_mask(x, routing, route_metadata)

      if self.config.mlp_bias:
        bias_experts = local_expert_ids(x, routing, route_metadata)
        if not self.config.use_te_grouped_gemm:
          w0_bias, w1_bias, wo_bias = self.transform_bias(bias_experts, w0_bias, w1_bias, wo_bias)
        elif self.get_tensor_parallelism_size() > 1:
          # TE fuses per-expert wi bias in the GEMM. wo bias is added after
          # psum_scatter, so index it per token like the non-TE path.
          (wo_bias,) = self.transform_bias(bias_experts, wo_bias)

      gmm_fn = get_gmm_for_local_experts(x, routing, route_metadata)
      local_gs, local_go = local_gmm_groups(x, routing, route_metadata)
      up_res = gmm_up(
          x,
          w0,
          w1,
          w0_bias,
          w1_bias,
          gmm_fn,
          weight_gather,
          mask=mask,
          gather_weights=gather_weights,
          return_weights=return_weights,
          rhs_amax=None if moe_qwag_weight_amax is None else moe_qwag_weight_amax[:2],
          group_sizes=local_gs,
          group_offset=local_go,
      )
      if return_weights:
        output0, output1, w0, w1 = up_res  # pylint: disable=unbalanced-tuple-unpacking
      else:
        output0, output1 = up_res  # pylint: disable=unbalanced-tuple-unpacking
      return x, routing, route_metadata, output0, output1, gmm_fn, wo_bias, (w0, w1)

    def _down_projection(
        x,
        output0,
        output1,
        gmm_fn,
        wo,
        wo_bias,
        routing,
        route_metadata,
        sequence_length,
        gather_weights=True,
        return_weights=False,
        moe_qwag_weight_amax=None,
        wo_anchor=None,
    ):
      """The activation and the down projection, per routed token."""
      tc_prescaled = (
          self.config.use_ring_of_experts
          and routing.tc_routing is not None
          and self.config.moe_tc_ragged_weights_on_activation
      )
      if tc_prescaled:
        # Routing weights applied on the (buffer, mlp) activation (fuses into silu * mul), as in
        # lineage ragged_silu_mul, instead of on the (buffer, emb) expert output before the unsort.
        w_rows = tc_buffer_row_weights(routing.tc_routing, jnp.ravel(routing.weights), output0.shape[0])
        if self.config.moe_tc_routing_checkpoint != "remat":
          w_rows = adc.checkpoint_name(w_rows, "moe_tc_routing_checkpoint")
      # moe_sc_gather_reduce: weight the sorted (rows, mlp) activation instead of the (rows, emb) expert output, so the
      # combine is a plain top-k sum; w * (h @ wo + b) = (w * h) @ wo + w * b, so the wo bias is weighted too where it
      # is added after the GEMM (not with use_te_grouped_gemm, which can fuse it). f32 weights keep the product and the
      # routing-weight gradient (a reduction over mlp) in f32.
      sc_prescaled = (
          self.config.moe_sc_gather_reduce
          and not self.config.use_ring_of_experts
          and self.get_expert_parallelism_size() == 1
          and not (self.config.mlp_bias and self.config.use_te_grouped_gemm)
          and self.config.decoder_block != ctypes.DecoderBlockType.LLAMA4
      )
      if sc_prescaled:
        flat_weights = jnp.ravel(routing.weights).astype(jnp.float32)
        w_rows = _sort_activations(flat_weights, routing.sorted_selected_experts, self.config.use_custom_sort_vjp)
      if use_wi_fused_swiglu:
        intermediate_layer = output0
      else:
        intermediate_layer = self.apply_ffn_activation(output0, output1)
      if tc_prescaled or sc_prescaled:
        intermediate_layer = (intermediate_layer * w_rows[:, None]).astype(intermediate_layer.dtype)
      wo_gather_axes, wo_tile_size = get_wo_gmm_params()
      # Native TE bias is baked into the GEMM, which runs *before* the TP
      # psum_scatter. wo_bias is sharded on activation_embed -> tensor, so its
      # local shape is [G, embed/TP] while the GEMM output is still embed-wide.
      # Fuse bias into TE only when TP=1; otherwise keep the post-scatter add
      # of the per-token wo_bias from transform_bias.
      use_te_wo_bias = (
          self.config.use_te_grouped_gemm
          and self.config.mlp_bias
          and wo_bias is not None
          and self.get_tensor_parallelism_size() == 1
      )
      if not gather_weights:
        wo_gather_axes = []
      # moe_tc_ragged_3d_gmm: the TC sort left the token buffer in the (buffer, emb // 128, 128) layout;
      # the wo gmm then also writes its output in that layout for the TC unsort.
      x_is_3d = self.config.num_moe_emb_chunks <= 0 and (x.qvalue if isinstance(x, qpl.QArray) else x).ndim == 3
      if x_is_3d and (self.get_tensor_parallelism_size() > 1 or self.config.mlp_bias):
        raise NotImplementedError("moe_tc_ragged_3d_gmm does not support tensor parallelism or mlp_bias.")
      # moe_bwd_prequant_before_unsort: fuse the TC unsort (and with moe_combine_bwd_direct_qarray, the EP
      # combine) into the wo gmm so its backward quantizes the token-order cotangent before the TC gather.
      # The config validation guarantees the 3D TC dispatch with routing weights on the activation.
      use_fused_tc_unsort = self.config.moe_bwd_prequant_before_unsort and tc_prescaled and x_is_3d
      use_fused_combine_bwd_qarray = use_fused_tc_unsort and self.config.moe_combine_bwd_direct_qarray
      tc_unsort_kwargs = {}
      if use_fused_tc_unsort:
        tc_unsort_kwargs = {
            "tc_routing": routing.tc_routing,
            "tc_unsort_cfg": mblx.TcUnsortCfg(
                unpadded_cap=intermediate_layer.shape[0],
                num_out_tokens=routing.tc_routing.num_out_tokens,
                topk=self.num_experts_per_tok,
                blocks=(
                    self.config.moe_tc_ragged_gather_block_size,
                    self.config.moe_tc_ragged_flatten_block_size,
                    True,
                    True,
                ),
                mask_padding=self.config.moe_tc_ragged_mask_padding,
                combine_rs_cfg=(
                    (self._expert_parallelism_name, sequence_length) if use_fused_combine_bwd_qarray else None
                ),
            ),
        }
      wo_rhs = jax.lax.stop_gradient(wo) if wo_anchor is not None else wo
      if use_wo_fused_dswiglu:
        assert not return_weights
        if tc_prescaled or sc_prescaled:
          raise ValueError(
              f"moe_gmm_fusion_mode={fusion_mode!r} cannot be combined with prescaled activations "
              "(moe_tc_ragged_weights_on_activation or moe_sc_gather_reduce)."
          )
        gate_pre, up_pre = output1
        wo_gs, wo_go = local_gmm_groups(x, routing, route_metadata)
        intermediate_output = gmm_dswiglu_local(
            intermediate_layer,
            wo_rhs,
            gate_pre,
            up_pre,
            wo_tile_size,
            wo_gs,
            wo_go,
            rhs_transposed_anchor=wo_anchor,
        )
      else:
        intermediate_output = gmm_fn(
            intermediate_layer,
            wo_rhs,
            tiling=wo_tile_size,
            weight_gather_axes=wo_gather_axes,
            bias=wo_bias if use_te_wo_bias else None,
            return_rhs=return_weights,
            rhs_amax=None if moe_qwag_weight_amax is None else moe_qwag_weight_amax[2],
            **({"out_is_3d": True} if x_is_3d else {}),
            **({"rhs_transposed_anchor": wo_anchor} if wo_anchor is not None else {}),
            **tc_unsort_kwargs,
        )
      if return_weights:
        intermediate_output, wo = intermediate_output
      if self.get_tensor_parallelism_size() > 1:
        intermediate_output = jax.lax.psum_scatter(
            intermediate_output,
            self._tensor_parallelism_name,
            scatter_dimension=1,
            tiled=True,
        )
      if self.config.mlp_bias:
        mask = local_rows_mask(intermediate_output, routing, route_metadata)
        if not use_te_wo_bias:
          if tc_prescaled or sc_prescaled:
            # The unsort skips the routing weights, so weight the bias too: w * (h @ wo + b) = (w * h) @ wo + w * b.
            wo_bias = (wo_bias * w_rows[:, None]).astype(wo_bias.dtype)
          intermediate_output = intermediate_output + wo_bias
        intermediate_output = jnp.where(mask[:, None], intermediate_output, 0)
      intermediate_output = adc.checkpoint_name(adc.checkpoint_name(intermediate_output, "mlpwo"), "moe_mlpwo")
      return (
          intermediate_output,
          wo,
          tc_prescaled,
          sc_prescaled,
          x_is_3d,
          use_fused_tc_unsort,
          use_fused_combine_bwd_qarray,
      )

    def _ring_unpermute(intermediate_output, routing, batch_size, sequence_length, tc_prescaled=False, x_is_3d=False):
      """Ring of experts: unsort, weight and sum the outputs locally, as [expert shards x batch, seq, ...]."""
      output = self.unpermute(
          intermediate_output,
          routing.sorted_selected_experts,
          routing.weights,
          batch_size=batch_size,
          sequence_length=sequence_length,
          use_custom_sort_vjp=self.config.use_custom_sort_vjp,
          group_sizes=routing.group_sizes,
          topk_argsort_indices=routing.topk_argsort_indices,
          tc_routing=routing.tc_routing,
          tc_prescaled=tc_prescaled,
          tc_out_3d=x_is_3d and use_tc_3d_dispatch(),
      )
      if output.ndim == 4:
        # moe_tc_ragged_3d_dispatch: reduce-scatter in the (emb // 128, 128) layout; only the local result is
        # reshaped back below.
        return jnp.reshape(output, (-1, sequence_length, *output.shape[2:]))
      return jnp.reshape(
          output,
          (
              -1,
              sequence_length,
              self.moe_expert_input_dim // self.get_tensor_parallelism_size(),
          ),
      )

    def _ring_down_project_and_unpermute(
        x,
        output0,
        output1,
        wo,
        routing,
        route_metadata,
        sequence_length,
        *,
        wo_anchor=None,
        forward_tie=None,
    ):
      """Ring of experts (`moe_gmm_fusion_mode='full'`): fuses `wo` + ring unsort without saving `wo` output."""
      intermediate_layer = output0 if use_wi_fused_swiglu else self.apply_ffn_activation(output0, output1)
      wo_rhs = jax.lax.stop_gradient(wo) if wo_anchor is not None else wo
      wo_anchor_in = None if wo_anchor is None else wo_anchor.astype(self.dtype)
      _, wo_tile_size = get_wo_gmm_params()
      group_sizes, group_offset = local_gmm_groups(x, routing, route_metadata)
      local_num_experts = self.config.num_experts // self.get_expert_parallelism_size()
      flat_weights = jnp.ravel(routing.weights).astype(jnp.float32)

      def _down_proj_fwd(h, wo_in, gs_raw, go):
        return gmm(
            h,
            wo_in,
            tiling=wo_tile_size,
            group_sizes=gs_raw,
            expert_assignments=routing.selected_experts,
            weight_gather_axes=[],
            group_offset=go,
        )

      down_proj_bwd = None
      dact_inputs = None
      if use_wo_fused_dswiglu:
        dact_inputs = output1

        def _down_proj_bwd(gathered, h, dact_in, wo_in, weight_for_sorted, gs_raw, go):
          gate_in, up_in = dact_in
          orig_rows = h.shape[0]
          tile_m = fused_m_pad_align(wo_tile_size[3])
          gathered_pad, pad_amt = max_utils.maybe_pad(gathered, tile_m)
          if pad_amt > 0:
            h_pad = jnp.pad(h, ((0, pad_amt), (0, 0)))
            gate_pad = jnp.pad(gate_in, ((0, pad_amt), (0, 0)))
            up_pad = jnp.pad(up_in, ((0, pad_amt), (0, 0)))
            w_pad = jnp.pad(weight_for_sorted, (0, pad_amt))
          else:
            h_pad, gate_pad, up_pad, w_pad = h, gate_in, up_in, weight_for_sorted
          dgate, dup, dot, dwo = mblx.gmm_dswiglu_bwd(
              gathered_pad.astype(self.dtype),
              h_pad.astype(self.dtype),
              gate_pad.astype(self.dtype),
              up_pad.astype(self.dtype),
              wo_in.astype(self.dtype),
              gs_raw,
              group_offset=go,
              preferred_element_type=self.dtype,
              tiling=wo_tile_size,
              row_scale=w_pad,
              use_dlhs_transpose_rhs=self.config.moe_gmm_v2_dlhs_transpose_rhs,
              transpose_drhs=wo_anchor_in is not None,
          )
          if pad_amt > 0:
            dgate = dgate[:orig_rows]
            dup = dup[:orig_rows]
            dot = dot[:orig_rows]
          wo_grad_dtype = wo_anchor_in.dtype if wo_anchor_in is not None else wo_in.dtype
          return None, (dgate, dup), dot, dwo.astype(wo_grad_dtype)

        down_proj_bwd = _down_proj_bwd

      res = ring_ragged_unsort_down_projection(
          intermediate_layer,
          wo_rhs,
          _down_proj_fwd,
          (group_sizes, group_offset),
          routing.group_sizes,
          routing.sorted_selected_experts,
          self.num_experts_per_tok,
          local_num_experts,
          self._expert_parallelism_name,
          flat_weights,
          dact_inputs=dact_inputs,
          down_projection_bwd=down_proj_bwd,
          forward_tie=forward_tie,
          wo_anchor=wo_anchor_in,
          enforce_gather_fallback=self.config.ragged_gather_fallback,
          enforce_gather_reduce_fallback=self.config.ragged_gather_reduce_fallback,
          gather_flops_override=self.config.ragged_gather_cost_estimate_flops,
          gather_reduce_flops_override=self.config.ragged_gather_reduce_cost_estimate_flops,
          gather_bytes_accessed_override=self.config.ragged_gather_cost_estimate_bytes_accessed,
          gather_reduce_bytes_accessed_override=self.config.ragged_gather_reduce_cost_estimate_bytes_accessed,
          use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
          topk_argsort_indices=routing.topk_argsort_indices,
          index_math=self.config.moe_routing_index_math,
          spread_masked_indices=self.config.ragged_unsort_spread_masked_indices,
      )
      if forward_tie is not None:
        output, tie_out = res
      else:
        output, tie_out = res, None
      output = jnp.reshape(
          output,
          (
              -1,
              sequence_length,
              self.moe_expert_input_dim // self.get_tensor_parallelism_size(),
          ),
      ).astype(self.dtype)
      return (output, tie_out) if forward_tie is not None else output

    def _ring_reduce_scatter(output):
      """Ring of experts: sum the partial outputs across the expert shards."""
      if self.config.ring_of_experts_row_major_reduce_scatter:
        # Left to itself, layout assignment can give this input the layer output's layout, which may be
        # sequence-minor. XLA then copies the whole [expert shards x batch, seq, embed] combine output into that
        # layout and the reduce-scatter's result back to row-major. Row-major makes the reduce-scatter read the
        # combine output where it is.
        output = max_utils.forward_row_major(output)
      combine_bwd_method = self.config.moe_quantize_combine_bwd_method
      combine_fwd_method = self.config.moe_quantize_combine_fwd_method
      if combine_bwd_method or combine_fwd_method:
        output = _moe_combine_psum_scatter(
            output,
            self._expert_parallelism_name,
            scatter_dimension=0,
            tiled=True,
            bwd_method=combine_bwd_method,
            fwd_method=combine_fwd_method,
        )
      else:
        output = jax.lax.psum_scatter(
            output,
            self._expert_parallelism_name,
            scatter_dimension=0,
            tiled=True,
        )
      if output.ndim == 4:
        output = jnp.reshape(output, (*output.shape[:2], -1))
      return output

    def _moe_body(
        x,
        logits,
        pre_bias_logits,
        w0,
        w1,
        wo,
        w0_bias,
        w1_bias,
        wo_bias,
        sharded_input_ids,
        rngs,
        forced_routed_experts=None,
        force_dropless=False,
        gather_weights=True,
        return_weights=False,
        per_expert_scale=None,
        token_mask=None,
        moe_qwag_weight_amax=None,
        gathered_topk=None,
        combine_after=None,
        wo_anchor=None,
    ):
      def _unpermute_inputs(intermediate_output, routing):
        """moe_ring_pipeline_mode='combine_per_chunk': orders this chunk's unpermute after the previous chunk's
        combine reduce-scatter (`combine_after`), through a forward-only data dependency."""
        if combine_after is None:
          return intermediate_output, routing
        if (
            self.config.decoder_block == ctypes.DecoderBlockType.LLAMA4
            and not self.config.use_ragged_sort
            and routing.tc_routing is None
        ):
          # Llama4 non-ragged unpermute replaces routing.weights with ones without reading its values;
          # save a 0-D scalar ordering token under 'moe_combine_order' and tie intermediate_output to it.
          order_token = adc.checkpoint_name(
              _order_after(jnp.zeros((), dtype=intermediate_output.dtype), combine_after), "moe_combine_order"
          )
          return _order_after(intermediate_output, order_token), routing
        weights = adc.checkpoint_name(_order_after(routing.weights, combine_after), "moe_combine_order")
        return intermediate_output, routing.replace(weights=weights)

      batch_size, sequence_length, embed_dim = x.shape
      use_fused_gmm3d = getattr(self.config, "moe_use_fused_gmm3d", False)
      if use_fused_gmm3d and (forced_routed_experts is not None or force_dropless or return_weights):
        raise NotImplementedError(
            "moe_use_fused_gmm3d does not support forced routing, the dropless fallback or chunk weight accumulation."
        )
      if self.config.num_moe_emb_chunks > 0:
        if self.config.expert_replicas_per_device > 0:
          raise NotImplementedError("expert replication does not support num_moe_emb_chunks > 0 yet.")
        output0, output1, gmm_fn, routing, route_metadata, wo_bias = moe_emb_chunking(
            x,
            logits,
            pre_bias_logits,
            w0,
            w1,
            w0_bias,
            w1_bias,
            wo_bias,
            sharded_input_ids,
            rngs,
            embed_dim,
            forced_routed_experts=forced_routed_experts,
            per_expert_scale=per_expert_scale,
            token_mask=token_mask,
        )
      else:
        ep_name = self._expert_parallelism_name
        ep_names = set(ep_name) if isinstance(ep_name, tuple) else {ep_name}
        replica_gather_axes = (
            tuple(dict.fromkeys(ax for ax, _ in get_wi_gmm_params()[0] + get_wo_gmm_params()[0] if ax not in ep_names))
            if self.config.expert_replicas_per_device > 0
            else ()
        )
        x_tokens = x
        x, routing, route_metadata = route(
            x,
            logits,
            pre_bias_logits,
            rngs,
            input_ids=sharded_input_ids,
            forced_routed_experts=forced_routed_experts,
            force_dropless=force_dropless,
            per_expert_scale=per_expert_scale,
            skip_token_gather=use_fused_gmm3d,
            token_mask=token_mask,
            gathered_topk=gathered_topk,
            replica_gather_axes=replica_gather_axes,
        )
        x, routing, route_metadata = _tag_routed(x, routing, route_metadata)
        if route_metadata.replica_plan is not None:
          if w0_bias is not None or w1_bias is not None or wo_bias is not None:
            raise NotImplementedError("expert replication does not support MoE biases yet.")
          if return_weights:
            raise NotImplementedError("expert replication does not support moe_accumulate_chunk_wgrad yet.")
          plan = route_metadata.replica_plan
          ep_size = self.get_expert_parallelism_size()
          expected_local = self.num_experts // ep_size
          for w_name, w_arr in (("w0", w0), ("w1", w1), ("wo", wo)):
            if w_name == "w1" and w_arr is None:
              continue
            if w_arr.ndim != 3 or w_arr.shape[0] != expected_local:
              raise ValueError(
                  f"expert replication expects 3D local {w_name} weights with leading dim {expected_local} "
                  f"(num_experts={self.num_experts} // num_ep={ep_size}), got shape {w_arr.shape}."
              )
          gmm_rule = qpl.get_current_rule("gmm") if self.config.use_qwix_quantization else None
          if gmm_rule is not None and gmm_rule.weight_qtype is not None:
            # Quantize at home so home rows match R=0 codes/scales and replicas carry their home scale.
            if not (self.config.use_tokamax_gmm and self.config.use_gmm_v2 and self.config.hardware != "cpu"):
              raise NotImplementedError("quantized expert replication requires the tokamax gmm_v2 kernel on TPU.")
            # ops.gmm only runs QAG (_fwd_gather_weight / _drhs_scatter_weight) when both bwd_qtype and fixed
            # weight calibration are set on the gmm rule.
            if replica_gather_axes and not (
                gmm_rule.bwd_qtype and (gmm_rule.weight_calibration_method or "").startswith("fixed")
            ):
              raise NotImplementedError(
                  "expert_replicas_per_device > 0 with in-kernel expert weight gathers (e.g. "
                  "shard_embed_moe_on_fsdp=True) requires fixed weight calibration and bwd_qtype on the Qwix gmm rule."
              )
            channelwise = () if gmm_rule.disable_channelwise_axes else (2,)
            w0, w1, wo = (
                None
                if w is None
                else moe_replica_weights.extend_quantized_with_replicas(
                    w,
                    plan,
                    ep_name,
                    ep_size,
                    self.dtype,
                    gmm_rule.weight_qtype,
                    gmm_rule.weight_calibration_method,
                    channelwise,
                )
                for w in (w0, w1, wo)
            )
          else:
            if replica_gather_axes:
              raise NotImplementedError(
                  "unquantized expert_replicas_per_device > 0 does not support in-kernel expert weight gathers."
              )
            w0 = moe_replica_weights.extend_with_replicas(w0, plan, ep_name, ep_size, self.dtype)
            if w1 is not None:
              w1 = moe_replica_weights.extend_with_replicas(w1, plan, ep_name, ep_size, self.dtype)
            wo = moe_replica_weights.extend_with_replicas(wo, plan, ep_name, ep_size, self.dtype)

        if use_fused_gmm3d:
          # The fused kernels gather the tokens in-kernel (route() returned x=None): the whole expert MLP and
          # the top-k combine happen in fused_gmm3d_experts.
          output = fused_gmm3d_experts(x_tokens, routing, w0, wo, batch_size, sequence_length)
          return (
              output,
              routing.lb_loss,
              routing.bias_updates,
              routing.has_overflow,
              routing.required_rbf,
              routing.max_load_ratio,
              routing.dropped_frac,
              (w0, w1, wo),
          )
        x, routing, route_metadata, output0, output1, gmm_fn, wo_bias, (w0, w1) = _up_projection(
            x,
            routing,
            route_metadata,
            w0,
            w1,
            w0_bias,
            w1_bias,
            wo_bias,
            gather_weights=gather_weights,
            return_weights=return_weights,
            already_tagged=True,
            moe_qwag_weight_amax=moe_qwag_weight_amax,
        )

      if use_router_grad_from_wo_input:
        _, unpermute_routing = _unpermute_inputs(output0, routing)
        output = _ring_down_project_and_unpermute(
            x,
            output0,
            output1,
            wo,
            unpermute_routing,
            route_metadata,
            sequence_length,
            wo_anchor=wo_anchor,
        )
        output = _ring_reduce_scatter(output)
        return (
            output,
            routing.lb_loss,
            routing.bias_updates,
            routing.has_overflow,
            routing.required_rbf,
            routing.max_load_ratio,
            routing.dropped_frac,
            (w0, w1, wo),
        )

      intermediate_output, wo, tc_prescaled, sc_prescaled, x_is_3d, use_fused_tc_unsort, use_fused_combine_bwd_qarray = (
          _down_projection(
              x,
              output0,
              output1,
              gmm_fn,
              wo,
              wo_bias,
              routing,
              route_metadata,
              sequence_length,
              gather_weights=gather_weights,
              return_weights=return_weights,
              moe_qwag_weight_amax=moe_qwag_weight_amax,
              wo_anchor=wo_anchor,
          )
      )

      if self.config.use_ring_of_experts:
        if use_fused_combine_bwd_qarray:
          output = intermediate_output
        else:
          if use_fused_tc_unsort:
            output = intermediate_output.reshape(-1, sequence_length, *intermediate_output.shape[1:]).astype(self.dtype)
            if output.ndim == 4:
              output = jnp.reshape(output, (-1, sequence_length, *output.shape[2:]))
            else:
              output = jnp.reshape(
                  output,
                  (
                      -1,
                      sequence_length,
                      self.moe_expert_input_dim // self.get_tensor_parallelism_size(),
                  ),
              )
          else:
            intermediate_output, unpermute_routing = _unpermute_inputs(intermediate_output, routing)
            output = _ring_unpermute(
                intermediate_output,
                unpermute_routing,
                batch_size,
                sequence_length,
                tc_prescaled=tc_prescaled,
                x_is_3d=x_is_3d,
            )
          output = _ring_reduce_scatter(output)
        return (
            output,
            routing.lb_loss,
            routing.bias_updates,
            routing.has_overflow,
            routing.required_rbf,
            routing.max_load_ratio,
            routing.dropped_frac,
            (w0, w1, wo),
        )

      if self.get_expert_parallelism_size() > 1:
        original_inputs_first_dim = batch_size * sequence_length * self.num_experts_per_tok
        if routing.sorted_selected_experts.shape[0] != original_inputs_first_dim:
          raise ValueError("original_inputs_first_dim does not match the original tensor" " shape!")
        # Rows of tokens dropped by a capped ragged buffer are never written by the
        # return ragged_all_to_all. When batch is EP-sharded, combine_ra2a zeroes unwritten
        # segments via fwd_unwritten='segments'; replicated batch keeps jnp.zeros.
        effective_rbf = -1.0 if force_dropless else self.get_ragged_buffer_factor()
        buffer_init = jnp.zeros if (effective_rbf > 0.0 and not is_batch_sharded_by_expert) else jax.lax.empty
        output_shape = buffer_init(
            (
                original_inputs_first_dim,
                self.moe_expert_input_dim // self.get_tensor_parallelism_size(),
            ),
            dtype=intermediate_output.dtype,
        )

        intermediate_output = unsort_output_and_ra2a(
            intermediate_output,
            routing,
            route_metadata,
            output_shape,
            is_batch_sharded_by_expert,
            force_dropless=force_dropless,
        )

      output = self.unpermute(
          intermediate_output,
          routing.sorted_selected_experts,
          routing.weights,
          batch_size=batch_size,
          sequence_length=sequence_length,
          use_custom_sort_vjp=self.config.use_custom_sort_vjp,
          group_sizes=routing.group_sizes,
          sc_prescaled=sc_prescaled,
      )

      return (
          output,
          routing.lb_loss,
          routing.bias_updates,
          routing.has_overflow,
          routing.required_rbf,
          routing.max_load_ratio,
          routing.dropped_frac,
          (w0, w1, wo),
      )

    # Gemma 4's per-expert router scale is consumed by get_topk, deep inside the
    # shard_map below. A shard_map cannot close over an array that lives on explicit
    # mesh axes, so it is threaded down as an argument instead of read off the module.
    # With `fold_expert_scale` the caller already multiplied it into wo.
    per_expert_scale = None if self.per_expert_scale is None or fold_expert_scale else self.per_expert_scale[...]

    def keep_reduced(pspec, w):
      # Weights all-gathered by fsdp_prefetch arrive typed `reduced` over the FSDP axes; shard_map requires
      # in_specs to match, and keeping the type makes their gradient leave the shard_map `unreduced`, so the
      # FSDP reduce-scatter happens once outside it instead of an all-reduce here.
      reduced = _reduced_axes(w)
      if pspec is None or not reduced or not isinstance(pspec, P):
        return pspec
      return P(*pspec, unreduced=pspec.unreduced, reduced=reduced, unreduced_kind=pspec.unreduced_kind)

    # FSDP all-gather inside the shard_map with a major-most backward reduce-scatter (`_fsdp_all_gather_major_rs`).
    # The (8, 128) tile reasoning below is TPU-specific, so other backends keep the boundary all-gather. The other
    # exclusions are paths that already own the expert-weight FSDP all-gather (QWAG, the two-stage and the
    # SparseCore-pinned gathers) or whose `check_vma` kernels take their varying type from the boundary gather.
    # Weight layouts (`shard_exp_on_fsdp`, `use_2d_fsdp_sharding`, `moe_flat_fsdp_weights`, `moe_wo_fsdp_on_mlp`) are
    # not listed: the FSDP dimension is derived from `wi_kernel_axes` / `wo_kernel_axes` below.
    use_fsdp_grad_reduce_scatter = (
        self.config.moe_fsdp_grad_reduce_scatter
        and self.config.hardware == "tpu"
        and not weight_gather
        and not self.config.moe_fsdp_use_two_stage_all_gather
        and not self.config.moe_pin_sparse_core_all_gathers
        and not self.config.moe_pin_sparse_core_fsdp_all_gathers
        and not (self.config.check_vma and (self.config.megablox or self.config.use_tokamax_gmm))
    )

    def _active_mesh_axes(entry):
      return tuple(a for a in mesh_axes_for_dim(entry) if self.mesh.shape.get(a, 1) > 1)

    def _maybe_in_shard_map_fsdp_spec(w, pspec, kernel_axes):
      """Returns `(in_spec, (gather_axes, fsdp_dim))` to all-gather `w` inside the shard_map, else `(pspec, None)`."""
      if (
          not use_fsdp_grad_reduce_scatter
          or not isinstance(w, jax.Array)
          or w.ndim != 3
          or _reduced_axes(w)
          or not isinstance(pspec, P)
      ):
        return pspec, None
      init_pspec = self._logical_to_mesh_axes(kernel_axes)
      init_parts = tuple(init_pspec.partitions) if isinstance(init_pspec, P) else tuple(init_pspec)
      padded_init = init_parts + (None,) * (3 - len(init_parts))
      padded_pspec = tuple(pspec.partitions) + (None,) * (3 - len(pspec.partitions))
      # The FSDP dimension comes from the weight's own kernel axes: dim 1 for wi (and for wo under
      # `moe_wo_fsdp_on_mlp`), dim 2 for wo otherwise. Weights that are FSDP-sharded on the expert dimension or on
      # more than one dimension keep the boundary all-gather.
      fsdp_dims = [d for d in range(3) if fsdp_axes_for_dim(_active_mesh_axes(padded_init[d]))]
      if len(fsdp_dims) != 1 or fsdp_dims[0] == 0:
        return pspec, None
      fsdp_dim = fsdp_dims[0]
      if _active_mesh_axes(padded_pspec[fsdp_dim]):
        return pspec, None
      init_dim_axes = _active_mesh_axes(padded_init[fsdp_dim])
      gather_axes = fsdp_axes_for_dim(init_dim_axes)
      if gather_axes != init_dim_axes:
        return pspec, None
      if set(gather_axes).intersection(pspec.unreduced | pspec.reduced) or any(
          set(gather_axes).intersection(_active_mesh_axes(padded_pspec[d])) for d in range(3) if d != fsdp_dim
      ):
        return pspec, None
      if self.config.shard_mode == ShardMode.EXPLICIT:
        w_type_spec = getattr(getattr(jax.typeof(w), "sharding", None), "spec", None)
        if w_type_spec is None:
          return pspec, None
        w_type_parts = tuple(w_type_spec.partitions) if isinstance(w_type_spec, P) else tuple(w_type_spec)
        padded_type = w_type_parts + (None,) * (3 - len(w_type_parts))
        if _active_mesh_axes(padded_type[fsdp_dim]) != gather_axes:
          return pspec, None
      gather_size = math.prod(self.mesh.shape[a] for a in gather_axes)
      if w.shape[fsdp_dim] % gather_size != 0:
        return pspec, None
      # `Layout((fsdp_dim, 0, 3 - fsdp_dim))` places dim 0 in the 8-sublane slot and `3 - fsdp_dim` in the 128-lane
      # slot; smaller local dimensions cannot form a full (8, 128) TPU tile and XLA rewrites the reduce-scatter back
      # into an all-reduce + slice.
      sublane_shards = math.prod(self.mesh.shape[a] for a in _active_mesh_axes(padded_pspec[0]))
      minor_dim = 3 - fsdp_dim
      minor_shards = math.prod(self.mesh.shape[a] for a in _active_mesh_axes(padded_pspec[minor_dim]))
      if w.shape[0] // sublane_shards < 8 or w.shape[minor_dim] // minor_shards < 128:
        return pspec, None
      # In the default `{2, 1, 0:T(8, 128)(2, 1)}` layout, dim 1 is sublane-tiled (`8 * (4 // itemsize)` alignment from
      # `(packing, 1)` sublane packing: 8 for float32, 16 for bfloat16/float16, 32 for 8-bit) and dim 2 is lane-tiled
      # (128-element alignment). When the per-shard slice already divides that tile, XLA's `AllReduceFolder` folds the
      # boundary `all-reduce` + `dynamic-slice` natively without a major-most relayout.
      sublane_align = 8 * max(1, 4 // jnp.dtype(w.dtype).itemsize)
      tile_align = 128 if fsdp_dim == 2 else sublane_align
      if (w.shape[fsdp_dim] // gather_size) % tile_align == 0:
        return pspec, None
      gather_entry = gather_axes[0] if len(gather_axes) == 1 else gather_axes
      sharded_parts = tuple(
          gather_entry if d == fsdp_dim else (None if not _active_mesh_axes(padded_pspec[d]) else padded_pspec[d])
          for d in range(3)
      )
      return pspec.update(partitions=sharded_parts), (gather_entry, fsdp_dim)

    use_transpose_wo_drhs = self.config.moe_transpose_wo_drhs and self.config.hardware != "cpu"
    wo_anchor_pspec = None
    wo_transposed_param_pspec = None
    if use_transpose_wo_drhs:
      if weight_gather or _reduced_axes(wo_kernel) or not isinstance(wo_kernel, jax.Array) or wo_kernel.ndim != 3:
        raise NotImplementedError(
            "moe_transpose_wo_drhs=True requires an ungathered, unquantized 3D wo array without QWAG or"
            " prefetch_fsdp_weights."
        )
      wo_param_pspec = (
          getattr(getattr(jax.typeof(wo_kernel), "sharding", None), "spec", None)
          if self.config.shard_mode == ShardMode.EXPLICIT
          else None
      )
      if wo_param_pspec is None:
        wo_param_pspec = adjust_pspec_for_indivisible_shapes(
            self._logical_to_mesh_axes(self.wo_kernel_axes), wo_kernel.shape, self.mesh
        )
      param_parts = tuple(wo_param_pspec.partitions if isinstance(wo_param_pspec, P) else wo_param_pspec)
      param_parts = param_parts + (None,) * (3 - len(param_parts))
      # Dim-1 reduce-scatter on bf16/fp16/fp32 dW_o^T [E_local, emb, mlp] only helps when wo dim 2 carries an FSDP
      # axis and the per-shard embed slice is sublane-aligned (16 for bf16/fp16, 8 for fp32); otherwise fall back
      # cleanly instead of emitting a wasted transpose barrier or shifting FSDP onto lane-tiled dim 2.
      dim2_axes = _active_mesh_axes(param_parts[2])
      fsdp_dim2_axes = fsdp_axes_for_dim(dim2_axes)
      dim2_shards = math.prod(self.mesh.shape[a] for a in dim2_axes)
      sublane_align = 8 * max(1, 4 // min(jnp.dtype(self.dtype).itemsize, jnp.dtype(wo_kernel.dtype).itemsize))
      if not fsdp_dim2_axes or (
          wo_kernel.shape[2] % dim2_shards != 0 or (wo_kernel.shape[2] // dim2_shards) % sublane_align != 0
      ):
        use_transpose_wo_drhs = False
      else:
        pspec_parts = tuple(wo_pspec.partitions if isinstance(wo_pspec, P) else wo_pspec)
        pspec_parts = pspec_parts + (None,) * (3 - len(pspec_parts))
        wo_anchor_pspec = P(pspec_parts[0], pspec_parts[2], pspec_parts[1])
        wo_transposed_param_pspec = P(param_parts[0], param_parts[2], param_parts[1])

    if fp8_fake_quant_at_gather is not None:
      w0_in_pspec, w0_fsdp_ag = w0_pspec, None
      w1_in_pspec, w1_fsdp_ag = w1_pspec, None
      wo_in_pspec, wo_fsdp_ag = wo_pspec, None
    else:
      w0_in_pspec, w0_fsdp_ag = _maybe_in_shard_map_fsdp_spec(w0_kernel, w0_pspec, self.wi_kernel_axes)
      w1_in_pspec, w1_fsdp_ag = _maybe_in_shard_map_fsdp_spec(w1_kernel, w1_pspec, self.wi_kernel_axes)
      if use_transpose_wo_drhs:
        wo_in_pspec, wo_fsdp_ag = wo_pspec, None
      else:
        wo_in_pspec, wo_fsdp_ag = _maybe_in_shard_map_fsdp_spec(wo_kernel, wo_pspec, self.wo_kernel_axes)

    in_specs = SparseMatmulArgs(
        inputs=input_partition_pspec,
        gate_logits=gate_logits_pspec,
        pre_bias_logits=pre_bias_logits_pspec,
        w0=keep_reduced(w0_in_pspec, w0_kernel),
        w1=keep_reduced(w1_in_pspec, w1_kernel),
        wo=keep_reduced(wo_in_pspec, wo_kernel),
        w0_bias=w0_bias_pspec,
        w1_bias=w1_bias_pspec,
        wo_bias=wo_bias_pspec,
        decoder_tokens=decoder_tokens_pspec,
        rngs=P(),  # Replicate the input key
        # Reuse gate_logits_pspec (which forced_routed_experts is sharded
        # with below); recomputing it would skip
        # maybe_replicate_incompatible_batch.
        forced_routed_experts=gate_logits_pspec if forced_routed_experts is not None else None,
        # Routing sees every expert, so the per-expert scale enters replicated.
        per_expert_scale=P() if per_expert_scale is not None else None,
        token_mask=token_mask_pspec,
        moe_qwag_weight_amax=None,
        wo_anchor=None,
    )
    # Not every mesh axis: shard_map rejects axes an enclosing vmap mapped away ("stage", "diloco").
    input_mesh_axes = {
        axis
        for spec in in_specs
        if spec is not None
        for dim in (spec.partitions if isinstance(spec, P) else spec)
        for axis in mesh_axes_for_dim(dim)
    }
    overflow_mesh_axes = tuple(axis for axis in self.mesh.axis_names if axis in input_mesh_axes)
    in_specs = in_specs._replace(moe_qwag_weight_amax=qwag_amax_pspecs, wo_anchor=wo_anchor_pspec)
    # The CPU path (jax.lax.ragged_dot) takes dense weights, and `gather8` is bit-identical.
    use_in_vmem_fp8_dequant = (
        fp8_fake_quant_hoist_mode(self.config) == "gather8_vmem"
        and fp8_fake_quant_at_gather is not None
        and self.config.hardware != "cpu"
    )
    use_fp8_native_fwd = bool(getattr(self.config, "moe_fp8_native_fwd", False)) and fp8_fake_quant_at_gather is not None
    fp8_native_lhs_block_size = int(self.config.moe_fp8_native_fwd_lhs_block_size) if use_fp8_native_fwd else 0
    fp8_native_lhs_f32_scale = bool(self.config.moe_fp8_native_fwd_lhs_f32_scale) if use_fp8_native_fwd else True
    fp8_native_acc_dtype = (
        jnp.dtype(self.config.moe_fp8_native_fwd_acc_dtype) if use_fp8_native_fwd else jnp.dtype(jnp.float32)
    )
    if use_fp8_native_fwd:
      if k_splits := fp8_native_fwd_k_splits(self.mesh.shape, w0_in_pspec, wo_in_pspec, self.config.num_moe_emb_chunks):
        scale_desc = (
            "one scale over the whole K dim"
            if fp8_native_lhs_block_size == 0
            else f"{fp8_native_lhs_block_size}-column K blocks over an unsplit K dim"
        )
        raise ValueError(
            f"moe_fp8_native_fwd=True quantizes each activation row with {scale_desc} of the"
            f" forward GMMs, but here: {'; '.join(k_splits)}."
        )
    use_ste_weight = use_fp8_native_fwd or use_in_vmem_fp8_dequant
    if use_ste_weight:

      def _ste_spec(spec, kernel):
        return (
            spec
            if kernel is None
            else quantizations.Fp8SteWeight.pspec(
                spec,
                dtype=jnp.dtype(kernel.dtype),
                native=use_fp8_native_fwd,
                vmem_dlhs=use_in_vmem_fp8_dequant,
                lhs_quant_block_size=fp8_native_lhs_block_size,
                lhs_f32_scale=fp8_native_lhs_f32_scale,
                acc_dtype=fp8_native_acc_dtype,
            )
        )

      in_specs = in_specs._replace(
          w0=_ste_spec(in_specs.w0, w0_kernel),
          w1=_ste_spec(in_specs.w1, w1_kernel),
          wo=_ste_spec(in_specs.wo, wo_kernel),
      )

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        # Pass a plain tuple: jax.shard_map requires in_specs' top-level pytree container to match *args.
        in_specs=tuple(in_specs),
        out_specs=(
            output_pspec,
            P(),  # Handle None or replicate the output
            # bias_updates: replicated, or under defer_small_all_reduces the local counts (1, n_chunks, E) per shard of
            # the axes the per-layer psum would have used.
            P(roe_bias_axis_names, None, None) if defer_small_ars else P(),
            P(overflow_mesh_axes),  # has_overflow: unreduced, reduced once per step in loss_fn
            P(),  # took_fallback: replicated scalar, True if the in-layer dropless branch ran
            P(),  # required_rbf (probe): replicated scalar max-reduced across entire mesh, or None
        )
        # max_load_ratio (moe_log_max_load_ratio only): replicated scalar, max-reduced across the mesh.
        + ((P(),) if log_max_load_ratio else ()) + ((P(),) if log_dropped_frac else ()),
        check_vma=self.config.check_vma,
    )
    def sparse_matmul_route_and_compute(*raw_args):
      args = SparseMatmulArgs(*raw_args)
      x = args.inputs
      logits = args.gate_logits
      pre_bias_logits = args.pre_bias_logits
      w0 = args.w0
      w1 = args.w1
      wo = args.wo
      w0_bias = args.w0_bias
      w1_bias = args.w1_bias
      wo_bias = args.wo_bias
      sharded_input_ids = args.decoder_tokens
      rngs = args.rngs
      forced_routed_experts = args.forced_routed_experts
      per_expert_scale = args.per_expert_scale
      token_mask = args.token_mask
      moe_qwag_weight_amax = args.moe_qwag_weight_amax
      wo_anchor = args.wo_anchor
      # The expert weights (w0/w1/wo) are all-gathered over FSDP once at this
      # shard_map entry (either via the explicit `_fsdp_all_gather_major_rs` below
      # when needed for backward reduce-scatter, or implicitly via the boundary
      # pspec) and reused across all chunks of the token-chunk pipeline below.
      if w0_fsdp_ag is not None:
        w0 = _fsdp_all_gather_major_rs(w0, *w0_fsdp_ag)
      if w1_fsdp_ag is not None:
        w1 = _fsdp_all_gather_major_rs(w1, *w1_fsdp_ag)
      if wo_fsdp_ag is not None:
        wo = _fsdp_all_gather_major_rs(wo, *wo_fsdp_ag)
      override_chunks = getattr(self, "num_moe_token_chunks", None)
      n_chunks = override_chunks if override_chunks is not None else self.config.num_moe_token_chunks
      if x.shape[1] == 1:
        n_chunks = 1
      elif n_chunks > 1 and x.shape[1] % n_chunks != 0:
        raise ValueError(
            f"Per-shard sequence length ({x.shape[1]}) must be divisible by num_moe_token_chunks ({n_chunks})."
        )
      barrier_enabled = getattr(self, "moe_chunk_barrier", None)
      if barrier_enabled is None:
        barrier_enabled = self.config.moe_chunk_barrier
      pipeline_mode = (
          self.moe_ring_pipeline_mode if self.moe_ring_pipeline_mode is not None else self.config.moe_ring_pipeline_mode
      )
      software_pipeline_enabled = (
          pipeline_mode == "software_pipeline"
          and n_chunks > 1
          and self.config.use_ring_of_experts
          and not barrier_enabled
      )
      if software_pipeline_enabled and max_utils.xla_strips_optimization_barriers(self.config.compile_xla_flags):
        # XLA would remove the barriers before scheduling, so the pipeline could not order anything.
        max_logging.warning(
            "moe_ring_pipeline_mode='software_pipeline' is skipped:"
            " --xla_tpu_aggressive_opt_barrier_removal=true (or ENABLED) removes optimization barriers"
            " before scheduling. Set it to false to use the pipeline."
        )
        software_pipeline_enabled = False
      combine_per_chunk_enabled = (
          pipeline_mode == "combine_per_chunk"
          and n_chunks > 1
          and self.config.use_ring_of_experts
          and not barrier_enabled
      )

      def _pipelined_route_and_compute(force_dropless, n_chunks=n_chunks, packed_topk=None):
        """The chunked ring of experts below, as a two-stage software pipeline.

        Same chunks, same per-chunk ops, same reductions. The SparseCore runs the
        offloaded collectives and ragged gathers one at a time, in the order they are
        issued, and left alone XLA issues both chunks' token all-gathers back to back
        and both reduce-scatters after both chunks' expert GEMMs. Four ties
        (`barrier_tie`, a forward-only optimization barrier) set the issue order instead:
          1. chunk c+1's token all-gather waits for chunk c's routed tokens, so it
             queues behind chunk c's ragged gather and runs under chunk c's GEMMs;
          2. chunk c's gather-reduce waits for chunk c+1's routed tokens, so chunk
             c+1's ragged gather is ahead of it in the queue;
          3. chunk c+1's gather-reduce waits for chunk c's reduce-scatter, so that
             reduce-scatter runs under chunk c+1's GEMMs, not after them;
          4. chunk c's reduce-scatter waits for chunk c+1's first expert GEMM, so the
             TensorCore does not idle while chunk c's gather-reduce runs.
        Each tie returns both of its inputs and both replace the originals, so every
        barrier output is read. Because `_forward_optimization_barrier` has an identity
        VJP, zero backward `opt-barrier` ops are emitted in `jax.grad`.
        """
        seq_len = x.shape[1]
        chunk = seq_len // n_chunks

        def _dispatch(c, x_c):
          sl = slice(c * chunk, (c + 1) * chunk)
          chunk_gathered_topk = (
              None
              if packed_topk is None
              else (
                  packed_topk[0][:, sl, :],
                  packed_topk[1][:, sl, :],
                  None if packed_topk[2] is None else packed_topk[2][:, sl],
              )
          )
          return route(
              x_c,
              logits[:, sl, :],
              None if pre_bias_logits is None else pre_bias_logits[:, sl, :],
              rngs,
              input_ids=None if sharded_input_ids is None else sharded_input_ids[:, sl],
              forced_routed_experts=None if forced_routed_experts is None else forced_routed_experts[:, sl, :],
              force_dropless=force_dropless,
              per_expert_scale=per_expert_scale,
              token_mask=None if token_mask is None else token_mask[:, sl],
              gathered_topk=chunk_gathered_topk,
          )

        def _with_routed(dispatched_c, routed):
          return (routed,) + tuple(dispatched_c[1:])

        dispatched = [_dispatch(0, x[:, 0:chunk, :])] + [None] * (n_chunks - 1)
        outs, lb_losses, bias_updates_list, has_overflows, required_rbfs, max_load_ratios, dropped_fracs = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        unpermuted = None  # the previous chunk's combine input, not yet reduce-scattered
        accum_chunk_wgrad = self.config.moe_accumulate_chunk_wgrad
        cur_w0, cur_w1, cur_wo = w0, w1, wo
        for c in range(n_chunks):
          gather_c = not accum_chunk_wgrad or c == 0
          return_c = accum_chunk_wgrad and c < n_chunks - 1
          if c + 1 < n_chunks:
            # 1. The next chunk's token all-gather waits for this chunk's routed tokens.
            x_next, routed = barrier_tie(x[:, (c + 1) * chunk : (c + 2) * chunk, :], dispatched[c][0])
            dispatched[c] = _with_routed(dispatched[c], routed)
            dispatched[c + 1] = _dispatch(c + 1, x_next)
          x_c, routing, route_metadata = dispatched[c]
          x_c, routing, route_metadata, output0, output1, gmm_fn, wo_bias_c, (w0_c, w1_c) = _up_projection(
              x_c,
              routing,
              route_metadata,
              cur_w0,
              cur_w1,
              w0_bias,
              w1_bias,
              wo_bias,
              gather_weights=gather_c,
              return_weights=return_c,
              moe_qwag_weight_amax=moe_qwag_weight_amax,
          )
          if unpermuted is not None:
            # 4. The previous chunk's reduce-scatter waits for this chunk's first expert GEMM,
            #    so the TensorCore runs that GEMM while the gather-reduce is on the SparseCore.
            unpermuted, output0 = barrier_tie(unpermuted, output0, symbolic_zeros=use_wo_fused_dswiglu)
            outs.append(_ring_reduce_scatter(unpermuted))
          if use_router_grad_from_wo_input:
            if outs:
              weights, outs[-1] = barrier_tie(routing.weights, outs[-1])
              routing = routing.replace(weights=weights)
            if c + 1 < n_chunks:
              unpermuted, routed = _ring_down_project_and_unpermute(
                  x_c,
                  output0,
                  output1,
                  cur_wo,
                  routing,
                  route_metadata,
                  chunk,
                  wo_anchor=wo_anchor,
                  forward_tie=dispatched[c + 1][0],
              )
              dispatched[c + 1] = _with_routed(dispatched[c + 1], routed)
            else:
              unpermuted = _ring_down_project_and_unpermute(
                  x_c,
                  output0,
                  output1,
                  cur_wo,
                  routing,
                  route_metadata,
                  chunk,
                  wo_anchor=wo_anchor,
              )
          else:
            intermediate_output, wo_c, tc_prescaled, _, x_is_3d, _, _ = _down_projection(
                x_c,
                output0,
                output1,
                gmm_fn,
                cur_wo,
                wo_bias_c,
                routing,
                route_metadata,
                chunk,
                gather_weights=gather_c,
                return_weights=return_c,
                moe_qwag_weight_amax=moe_qwag_weight_amax,
                wo_anchor=wo_anchor,
            )
            if return_c:
              cur_w0, cur_w1, cur_wo = w0_c, w1_c, wo_c
            if c + 1 < n_chunks:
              # 2. This chunk's gather-reduce waits for the next chunk's routed tokens.
              intermediate_output, routed = barrier_tie(intermediate_output, dispatched[c + 1][0])
              dispatched[c + 1] = _with_routed(dispatched[c + 1], routed)
            if outs:
              # 3. This chunk's gather-reduce waits for the previous chunk's reduce-scatter via the
              #    small routing-weight operand of unpermute (or intermediate_output on Llama4 with
              #    use_ragged_sort=False, where unpermute replaces routing.weights with ones).
              if (
                  self.config.decoder_block == ctypes.DecoderBlockType.LLAMA4
                  and not self.config.use_ragged_sort
                  and routing.tc_routing is None
              ):
                intermediate_output, outs[-1] = barrier_tie(intermediate_output, outs[-1])
              else:
                weights, outs[-1] = barrier_tie(routing.weights, outs[-1])
                routing = routing.replace(weights=weights)
            unpermuted = _ring_unpermute(
                intermediate_output, routing, x.shape[0], chunk, tc_prescaled=tc_prescaled, x_is_3d=x_is_3d
            )
          lb_losses.append(routing.lb_loss)
          bias_updates_list.append(routing.bias_updates)
          has_overflows.append(routing.has_overflow)
          required_rbfs.append(routing.required_rbf)
          max_load_ratios.append(routing.max_load_ratio)
          dropped_fracs.append(routing.dropped_frac)
        outs.append(_ring_reduce_scatter(unpermuted))
        output = jnp.concatenate(outs, axis=1)
        lb_loss = None if lb_losses[0] is None else sum(lb_losses) / n_chunks
        if bias_updates_list[0] is None:
          bias_updates = None
        elif defer_small_ars:
          bias_updates = jnp.stack(bias_updates_list)
        else:
          bias_updates = finalize_bias_updates(sum(bias_updates_list))
        has_overflow = jnp.any(jnp.stack(has_overflows))
        required_rbf = None if required_rbfs[0] is None else jnp.max(jnp.stack(required_rbfs))
        max_load_ratio = None if max_load_ratios[0] is None else jnp.max(jnp.stack(max_load_ratios))
        dropped_frac = (
            None if not dropped_fracs or dropped_fracs[0] is None else jnp.mean(jnp.stack(dropped_fracs), axis=0)
        )
        return output, lb_loss, bias_updates, has_overflow, required_rbf, max_load_ratio, dropped_frac

      def _route_and_compute(force_dropless, n_chunks=n_chunks, barrier_enabled=barrier_enabled):
        """Runs route+compute once; force_dropless=True redoes all n_chunks, not just the overflowing one(s)."""
        packed_topk = maybe_pack_and_all_gather_routing(
            logits,
            pre_bias_logits,
            rngs,
            input_ids=sharded_input_ids,
            forced_routed_experts=forced_routed_experts,
            per_expert_scale=per_expert_scale,
            token_mask=token_mask,
        )
        if software_pipeline_enabled and n_chunks > 1 and not barrier_enabled:
          return _pipelined_route_and_compute(force_dropless, n_chunks=n_chunks, packed_topk=packed_topk)
        if n_chunks <= 1:
          out, lb_loss, bias_updates, has_overflow, required_rbf, max_load_ratio, dropped_frac, _ = _moe_body(
              x,
              logits,
              pre_bias_logits,
              w0,
              w1,
              wo,
              w0_bias,
              w1_bias,
              wo_bias,
              sharded_input_ids,
              rngs,
              forced_routed_experts,
              force_dropless=force_dropless,
              per_expert_scale=per_expert_scale,
              token_mask=token_mask,
              moe_qwag_weight_amax=moe_qwag_weight_amax,
              gathered_topk=packed_topk,
              wo_anchor=wo_anchor,
          )
          if not defer_small_ars:
            bias_updates = finalize_bias_updates(bias_updates)
          return out, lb_loss, bias_updates, has_overflow, required_rbf, max_load_ratio, dropped_frac

        # Chunked MoE pipeline: split the per-shard tokens along the sequence dim
        # into `n_chunks` data-independent chunks. Each chunk runs the full
        # route -> GMM -> combine path; with no barrier between them XLA is free to
        # overlap one chunk's EP communication with another chunk's GMM compute
        # (ring of experts: the token all-gather and output reduce-scatter; ragged
        # all-to-all path: the dispatch and combine ragged all-to-alls, whose
        # buffers are sized from each chunk's own token count). Token routing is
        # per-token, so the main (lm) output is identical to n_chunks=1. The bias
        # update (one sign of the expert counts summed over chunks) and the
        # sigmoid-router aux loss (computed on full sequences after the shard_map)
        # do not depend on n_chunks; the Switch-style loss of other routers is
        # averaged across chunks.
        seq_len = x.shape[1]
        chunk = seq_len // n_chunks
        outs, lb_losses, bias_updates_list, has_overflows, required_rbfs, max_load_ratios, dropped_fracs = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        _prev = None
        # With moe_accumulate_chunk_wgrad, each chunk's GMMs return the (gathered, possibly quantized)
        # weights they consumed and the next chunk reuses them. The weights are then gathered and
        # quantized once (chunk 0), and in bwd each chunk's tgmm accumulates its weight gradient in place
        # onto the later chunks' gradient instead of materializing and summing one per chunk.
        accum_chunk_wgrad = self.config.moe_accumulate_chunk_wgrad
        cur_w0, cur_w1, cur_wo = w0, w1, wo
        for c in range(n_chunks):
          sl = slice(c * chunk, (c + 1) * chunk)
          x_c = x[:, sl, :]
          # Fence each chunk's input on the previous chunk's output to control XLA's
          # scheduling and prevent it from interleaving/fusing the chunks -- forces
          # sequential pipelining. Math is unchanged (the barrier is identity), so
          # loss stays bit-exact.
          if barrier_enabled and _prev is not None:
            x_c, _prev = jax.lax.optimization_barrier((x_c, _prev))
          chunk_gathered_topk = (
              None
              if packed_topk is None
              else (
                  packed_topk[0][:, sl, :],
                  packed_topk[1][:, sl, :],
                  None if packed_topk[2] is None else packed_topk[2][:, sl],
              )
          )
          out_c, lb_c, bu_c, ov_c, req_c, ratio_c, drop_c, chunk_weights = _moe_body(
              x_c,
              logits[:, sl, :],
              None if pre_bias_logits is None else pre_bias_logits[:, sl, :],
              cur_w0,
              cur_w1,
              cur_wo,
              w0_bias,
              w1_bias,
              wo_bias,
              None if sharded_input_ids is None else sharded_input_ids[:, sl],
              rngs,
              None if forced_routed_experts is None else forced_routed_experts[:, sl, :],
              force_dropless=force_dropless,
              gather_weights=not accum_chunk_wgrad or c == 0,
              return_weights=accum_chunk_wgrad and c < n_chunks - 1,
              per_expert_scale=per_expert_scale,
              token_mask=None if token_mask is None else token_mask[:, sl],
              moe_qwag_weight_amax=moe_qwag_weight_amax,
              gathered_topk=chunk_gathered_topk,
              combine_after=outs[-1] if (combine_per_chunk_enabled and outs) else None,
              wo_anchor=wo_anchor,
          )
          if accum_chunk_wgrad:
            cur_w0, cur_w1, cur_wo = chunk_weights
          if barrier_enabled:
            _prev = out_c
          outs.append(out_c)
          lb_losses.append(lb_c)
          bias_updates_list.append(bu_c)
          has_overflows.append(ov_c)
          required_rbfs.append(req_c)
          max_load_ratios.append(ratio_c)
          dropped_fracs.append(drop_c)
        output = jnp.concatenate(outs, axis=1)
        lb_loss = None if lb_losses[0] is None else sum(lb_losses) / n_chunks
        if bias_updates_list[0] is None:
          bias_updates = None
        elif defer_small_ars:
          # Local per-chunk counts, reduced over the mesh and combined over chunks in finalize_deferred_bias_signal.
          bias_updates = jnp.stack(bias_updates_list)
        else:
          bias_updates = finalize_bias_updates(sum(bias_updates_list))
        has_overflow = jnp.any(jnp.stack(has_overflows))
        # Each chunk has its own buffer, so the step needs the largest per-chunk factor.
        required_rbf = None if required_rbfs[0] is None else jnp.max(jnp.stack(required_rbfs))
        max_load_ratio = None if max_load_ratios[0] is None else jnp.max(jnp.stack(max_load_ratios))
        dropped_frac = (
            None if not dropped_fracs or dropped_fracs[0] is None else jnp.mean(jnp.stack(dropped_fracs), axis=0)
        )
        return output, lb_loss, bias_updates, has_overflow, required_rbf, max_load_ratio, dropped_frac

      force_dropless = getattr(self, "force_dropless", False)

      def _per_device_flag(has_overflow):
        return jnp.reshape(jnp.asarray(has_overflow, dtype=jnp.bool_), (1,))

      fallback_chunks = None
      if self.config.moe_dropless_fallback == "layer":
        fallback_chunks = self.get_dropless_fallback_num_chunks(x.shape[1], n_chunks)
      if fallback_chunks is None:
        out, lb_loss, bias_updates, has_overflow, required_rbf, max_load_ratio, dropped_frac = _route_and_compute(
            force_dropless
        )
        has_overflow = _per_device_flag(has_overflow)
        if defer_small_ars and bias_updates is not None:
          if bias_updates.ndim == 1:  # unchunked path: one chunk
            bias_updates = bias_updates[None, :]
          bias_updates = bias_updates[None]  # (1, n_chunks, E): this shard's partial counts
        ret = (out, lb_loss, bias_updates, has_overflow, jnp.bool_(False), required_rbf)
        if log_max_load_ratio:
          ret = ret + (max_load_ratio,)
        if log_dropped_frac:
          ret = ret + (dropped_frac,)
        return ret

      # In-layer dropless fallback: calculate the overflow, then run either the
      # normal capped path or a chunked dropless path for this layer only (no step replay).
      took_fallback = self._check_ragged_overflow(
          logits,
          pre_bias_logits,
          rngs,
          sharded_input_ids,
          forced_routed_experts,
          n_chunks,
          per_expert_scale,
          token_mask=token_mask,
          fold_expert_scale=fold_expert_scale,
      )

      # Both branches return required_rbf with the same structure: None when the
      # log_required_ragged_buffer_factor probe is off, a float32 scalar otherwise. The dropless
      # branch returns the probe value of its own (fallback_chunks) chunking.
      def _capped_branch():
        out, lb_loss, bias_updates, has_overflow, required_rbf, max_load_ratio, dropped_frac = _route_and_compute(False)
        return (
            out,
            lb_loss,
            bias_updates,
            jnp.asarray(has_overflow, dtype=jnp.bool_),
            required_rbf,
            max_load_ratio,
            dropped_frac,
        )

      def _dropless_chunks(n_chunks):
        """Dropless MoE (ring of experts or ragged all-to-all) over n_chunks sequence chunks, run as a lax.scan.

        Each chunk sizes its buffer for the worst case (force_dropless), which
        get_dropless_fallback_num_chunks keeps no larger than the capped path's buffer. The scan body
        is checkpointed, so the backward recomputes one chunk at a time and accumulates the expert
        weight gradients in the scan carry instead of materializing one per chunk. Unlike the
        unrolled chunk loop in _route_and_compute (which exists to overlap EP communication with
        compute), chunks run strictly one after another.
        """
        batch, seq_len = x.shape[0], x.shape[1]
        chunk = seq_len // n_chunks

        def split(a):  # [batch, seq, ...] -> [n_chunks, batch, chunk, ...]
          if a is None:
            return None
          return jnp.moveaxis(a.reshape((batch, n_chunks, chunk) + a.shape[2:]), 1, 0)

        def body(carry, xs):
          x_c, logits_c, pre_bias_logits_c, input_ids_c, forced_c, token_mask_c = xs
          out_c, lb_c, bu_c, _, req_c, ratio_c, _, _ = _moe_body(
              x_c,
              logits_c,
              pre_bias_logits_c,
              w0,
              w1,
              wo,
              w0_bias,
              w1_bias,
              wo_bias,
              input_ids_c,
              rngs,
              forced_c,
              force_dropless=True,
              per_expert_scale=per_expert_scale,
              token_mask=token_mask_c,
              wo_anchor=wo_anchor,
          )
          return carry, (out_c, lb_c, bu_c, req_c, ratio_c)

        xs = tuple(split(a) for a in (x, logits, pre_bias_logits, sharded_input_ids, forced_routed_experts, token_mask))
        body = jax.checkpoint(body, policy=jax.checkpoint_policies.nothing_saveable)
        _, (outs, lb_losses, bias_updates, required_rbfs, max_load_ratios) = jax.lax.scan(body, None, xs)
        output = jnp.moveaxis(outs, 0, 1).reshape((batch, seq_len) + outs.shape[3:])
        lb_loss = None if lb_losses is None else jnp.mean(lb_losses, axis=0)
        bias_updates = None if bias_updates is None else finalize_bias_updates(jnp.sum(bias_updates, axis=0))
        required_rbf = None if required_rbfs is None else jnp.max(required_rbfs)
        max_load_ratio = None if max_load_ratios is None else jnp.max(max_load_ratios)
        return output, lb_loss, bias_updates, jnp.bool_(False), required_rbf, max_load_ratio

      # Save nothing from the rare dropless branch: lax.cond gives both branches the union of
      # their residuals, so the (larger) dropless residuals would otherwise be held every step.
      @functools.partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)
      def _dropless_branch():
        out, lb_loss, bias_updates, overflow, required_rbf, max_load_ratio = _dropless_chunks(fallback_chunks)
        dropped_frac = jnp.zeros((1,), dtype=jnp.float32) if log_dropped_frac else None
        return out, lb_loss, bias_updates, overflow, required_rbf, max_load_ratio, dropped_frac

      out, lb_loss, bias_updates, has_overflow, required_rbf, max_load_ratio, dropped_frac = jax.lax.cond(
          took_fallback, _dropless_branch, _capped_branch
      )
      has_overflow = _per_device_flag(has_overflow)
      ret = (out, lb_loss, bias_updates, has_overflow, took_fallback, required_rbf)
      if log_max_load_ratio:
        ret = ret + (max_load_ratio,)
      if log_dropped_frac:
        ret = ret + (dropped_frac,)
      return ret

    # Note: SparseCore pinning (`moe_pin_sparse_core_all_gathers`) is currently not supported
    # with `moe_fsdp_use_two_stage_all_gather` (enforced via validation in types.py).
    if self.config.moe_fsdp_use_two_stage_all_gather and not _reduced_axes(w0_kernel):
      # Unshard on fsdp axis
      w0_kernel = self._maybe_shard_with_logical(w0_kernel, ("exp_with_fsdp", None, "mlp"))
      w1_kernel = self._maybe_shard_with_logical(w1_kernel, ("exp_with_fsdp", None, "mlp"))

      # Unshard on fsdp_transpose axis
      wo_kernel = self._maybe_shard_with_logical(wo_kernel, ("exp_with_fsdp", "mlp", None))

      # Make sure XLA does not optimize by combining above All-Gather to unshard
      # on FSDP axis and the subsequent unshard on fsdp_transpose axis
      w0_kernel = jax.lax.optimization_barrier(w0_kernel)
      w1_kernel = jax.lax.optimization_barrier(w1_kernel)
      wo_kernel = jax.lax.optimization_barrier(wo_kernel)

      # Unshard on both fsdp and fsdp_transpose transpose
      w0_kernel = self._maybe_shard_with_logical(w0_kernel, ("exp_with_fsdp", None, "mlp_no_fsdp"))
      w1_kernel = self._maybe_shard_with_logical(w1_kernel, ("exp_with_fsdp", None, "mlp_no_fsdp"))
      wo_kernel = self._maybe_shard_with_logical(wo_kernel, ("exp_with_fsdp", "mlp_no_fsdp", None))

    if _batch_split_dispatched is None:
      input_logical_axes = (batch_logical_axis, "activation_norm_length_routed", None)
      gate_logits_logical_axes = (batch_logical_axis, "activation_norm_length_routed", None)
      pre_bias_logits_logical_axes = (
          (batch_logical_axis, "activation_norm_length_routed", None)
          if _uses_deepseek_routing(self.config.model_name, self.config.decoder_block)
          else None
      )
      inputs = self._maybe_shard_with_pspec(inputs, input_partition_pspec, logical_axes=input_logical_axes)
      gate_logits = self._maybe_shard_with_pspec(
          gate_logits,
          gate_logits_pspec,
          logical_axes=gate_logits_logical_axes,
      )
      pre_bias_logits = self._maybe_shard_with_pspec(
          pre_bias_logits,
          pre_bias_logits_pspec,
          logical_axes=pre_bias_logits_logical_axes,
      )
      if forced_routed_experts is not None:
        forced_routed_experts = self._maybe_shard_with_pspec(
            forced_routed_experts,
            gate_logits_pspec,
            logical_axes=gate_logits_logical_axes,
        )
    if token_mask is not None:
      token_mask = self._maybe_shard_with_pspec(
          token_mask, token_mask_pspec, logical_axes=(batch_logical_axis, "activation_norm_length_routed")
      )

    if self.config.moe_pin_sparse_core_all_gathers or getattr(self.config, "moe_pin_sparse_core_fsdp_all_gathers", False):
      fwd_only = getattr(self.config, "moe_pin_sparse_core_fsdp_all_gathers_fwd_only", False)

      def _fsdp_all_gather(w, pspec):
        if w is None or pspec is None:
          return w

        @functools.partial(
            compute_on,
            compute_type="tpu_sparsecore",
            out_memory_spaces=jax.memory.Space.Device,
            compiler_options={"sparse_core_config": {"core_ids": [self.config.moe_fsdp_all_gather_sparse_core_id]}},
        )
        def _reshard_fn(x):
          return self._maybe_shard_with_pspec(x, pspec)

        if not fwd_only:
          return _reshard_fn(w)

        # Forward: the pinned SparseCore all-gather. Backward: the transpose of the unpinned reshard (a sharding
        # constraint on the cotangent), so the weight-gradient reduce-scatter and its cross-slice all-reduce are
        # not wrapped in a SparseCore compute_on region.
        @jax.custom_vjp
        def _pinned_fwd_reshard(x):
          return _reshard_fn(x)

        def _pinned_fwd_reshard_fwd(x):
          return _reshard_fn(x), None

        def _pinned_fwd_reshard_bwd(_, g):
          return (self._maybe_shard_with_pspec(g, pspec),)

        _pinned_fwd_reshard.defvjp(_pinned_fwd_reshard_fwd, _pinned_fwd_reshard_bwd)
        return _pinned_fwd_reshard(w)

    else:

      def _fsdp_all_gather(w, pspec):
        if w is None or pspec is None:
          return w
        return self._maybe_shard_with_pspec(w, pspec)

    if (
        jnp.dtype(self.weight_dtype) == jnp.dtype(self.dtype)
        and self.config.scan_layers
        and not getattr(self.config, "prefetch_fsdp_weights", False)
    ):
      # Without this, XLA rewrites all_gather(dynamic_slice(w)) into dynamic_slice(all_gather(w)) and hoists the
      # gather out of the scanned decoder, keeping every layer's experts live; the dtype cast normally blocks that.
      # Forward-only: the transpose of a plain `jax.lax.optimization_barrier` is a barrier between the dW reduction
      # and its FSDP dynamic-slice, which blocks their fusion into a reduce-scatter.
      # Skipped with prefetch_fsdp_weights: the weights arrive already gathered.
      w0_kernel, w1_kernel, wo_kernel = _forward_optimization_barrier((w0_kernel, w1_kernel, wo_kernel))

    if use_transpose_wo_drhs:
      wo_anchor = _make_transposed_grad_anchor(
          wo_kernel,
          wo_anchor_pspec,
          wo_transposed_param_pspec,
          self.mesh,
          self.config.shard_mode,
      )
    else:
      wo_anchor = None
    # Weights already all-gathered (typed `reduced`) by fsdp_prefetch skip the reshard, which would drop the type.
    if fp8_fake_quant_at_gather is None:
      w0_kernel = w0_kernel if _reduced_axes(w0_kernel) else _fsdp_all_gather(w0_kernel, w0_in_pspec)
      w1_kernel = w1_kernel if _reduced_axes(w1_kernel) else _fsdp_all_gather(w1_kernel, w1_in_pspec)
      wo_kernel = wo_kernel if _reduced_axes(wo_kernel) else _fsdp_all_gather(wo_kernel, wo_in_pspec)
      fp8_dequantize_after_gather = None
    else:
      # moe_fp8_fake_quant_hoist='gather8*': quantize on each FSDP shard with the hoisted absmax, all-gather 1-byte
      # float8_e4m3fn codes, and dequantize (or wrap in Fp8SteWeight for VMEM dequant) after the gather.
      def _gather_codes(w, absmax, pspec):
        if w is None:
          return None, None
        codes, scale = quantizations.quantize_weight_codes_per_channel(jax.lax.stop_gradient(w), absmax=absmax)
        pspec3 = quantizations.pspec3(pspec)
        scale = self._maybe_shard_with_pspec(scale, P(pspec3[0], None, pspec3[2]))
        return _fsdp_all_gather(codes, pspec), (w, scale, pspec)

      (w0_kernel, w0_deq), (w1_kernel, w1_deq), (wo_kernel, wo_deq) = (
          _gather_codes(w, absmax, pspec)
          for w, absmax, pspec in zip(
              (w0_kernel, w1_kernel, wo_kernel), fp8_fake_quant_at_gather, (w0_in_pspec, w1_in_pspec, wo_in_pspec)
          )
      )
      fp8_dequantize_after_gather = (w0_deq, w1_deq, wo_deq)
    if w0_bias is not None:
      w0_bias = _fsdp_all_gather(w0_bias, w0_bias_pspec)
    if w1_bias is not None:
      w1_bias = _fsdp_all_gather(w1_bias, w1_bias_pspec)
    if wo_bias is not None:
      wo_bias = _fsdp_all_gather(wo_bias, wo_bias_pspec)
    if per_expert_scale is not None and self.config.shard_mode == ShardMode.EXPLICIT:
      # shard_map will not insert a reshard for an operand whose layout disagrees with
      # `in_specs`, and the scale is declared "exp" -> the expert axis.
      per_expert_scale = self._maybe_shard_with_pspec(per_expert_scale, P())

    if fp8_dequantize_after_gather is not None:

      def _after_gather(codes, deq):
        if deq is None:
          return None
        master_weight, scale, grad_pspec = deq
        # The weight gradient leaves with the gathered layout; explicit-mode custom VJPs must return it in the
        # parameter's own (FSDP-sharded) type.
        grad_specs = [grad_pspec]
        if self.config.shard_mode == ShardMode.EXPLICIT:
          master_spec = getattr(getattr(jax.typeof(master_weight), "sharding", None), "spec", None)
          if master_spec is not None:
            grad_specs.append(master_spec)

        def _grad_transform(g):
          for spec in grad_specs:
            if spec is not None:
              g = self._maybe_shard_with_pspec(g, spec)
          return g

        return quantizations.dequantize_weight_codes_ste(
            master_weight,
            codes,
            scale,
            grad_transform=_grad_transform,
            in_vmem=use_ste_weight,
            native=use_fp8_native_fwd,
            vmem_dlhs=use_in_vmem_fp8_dequant,
            lhs_quant_block_size=fp8_native_lhs_block_size,
            lhs_f32_scale=fp8_native_lhs_f32_scale,
            acc_dtype=fp8_native_acc_dtype,
        )

      w0_kernel, w1_kernel, wo_kernel = (
          _after_gather(codes, deq) for codes, deq in zip((w0_kernel, w1_kernel, wo_kernel), fp8_dequantize_after_gather)
      )

    if _batch_split_dispatched is not None:
      bs = _batch_split_dispatched
      x_val_bs = bs["x_val"]
      x_scale_bs = bs["x_scale"]
      route_ag_bs = bs["route_ag"]
      topk_before_ag_bs = bs["topk_before_all_gather"]
      is_ragged_bs = bool(bs.get("ragged", False))
      x_dtype_bs = bs.get("x_dtype", self.dtype)
      prequantize_combine_bs = bool(bs.get("prequantize_combine", False))
      input_ids_bs = bs.get("input_ids")
      emit_wgrad_hooks = bool(bs.get("emit_wgrad_hooks", False))

      if (
          w0_fsdp_ag is not None
          or w1_fsdp_ag is not None
          or wo_fsdp_ag is not None
          or (weight_gather and (bool(get_wi_gmm_params()[0]) or bool(get_wo_gmm_params()[0])))
      ):
        emit_wgrad_hooks = False
      bs_in_specs = (
          bs["x_val_pspec"],
          bs["x_scale_pspec"],
          bs["route_ag_pspec"],
          keep_reduced(w0_in_pspec, w0_kernel),
          keep_reduced(w1_in_pspec, w1_kernel),
          keep_reduced(wo_in_pspec, wo_kernel),
          keep_reduced(w0_bias_pspec, w0_bias),
          keep_reduced(w1_bias_pspec, w1_bias),
          keep_reduced(wo_bias_pspec, wo_bias),
          decoder_tokens_pspec,
          P(),
          P() if per_expert_scale is not None else None,
          qwag_amax_pspecs,
      )
      # Per-device overflow flags stay unreduced, as in the regular path (loss_fn reduces them once per step).
      bs_in_axes = {
          axis
          for spec in jax.tree_util.tree_leaves(bs_in_specs, is_leaf=lambda x: isinstance(x, P))
          if isinstance(spec, P)
          for dim in spec.partitions
          for axis in mesh_axes_for_dim(dim)
      }
      bs_overflow_axes = tuple(axis for axis in self.mesh.axis_names if axis in bs_in_axes)
      bs_out_specs = (
          bs["y_partial_pspec"],
          P(),
          P(roe_bias_axis_names, None, None) if defer_small_ars else P(),
          P(bs_overflow_axes),
      )
      if emit_wgrad_hooks:
        # When `check_vma=False`, JAX's `_shard_map_transpose_fancy` divides output cotangents by the
        # product of sizes of unmentioned mesh axes (`k > 1`), which fails on `{U:fsdp}` cotangents
        # (`Denominator should be reduced along the same axes numerator is unreduced on`). Only emit
        # `{U:...}` wgrad hooks when every size>1 mesh axis is mentioned in the weight spec.
        def _hook_spec_safe(sp: P) -> bool:
          if not sp.reduced:
            return True
          mentioned = set(sp.reduced) | set(sp.unreduced)
          for entry in sp.partitions:
            if isinstance(entry, tuple):
              mentioned.update(entry)
            elif entry is not None:
              mentioned.add(entry)
          return not any(size > 1 for axis, size in self.mesh.shape.items() if axis not in mentioned)

        emit_wgrad_hooks = all(_hook_spec_safe(sp) for sp in bs_in_specs[3:6])
      if emit_wgrad_hooks:
        bs_out_specs = (*bs_out_specs, (bs_in_specs[3], bs_in_specs[4], bs_in_specs[5]))

      @functools.partial(
          jax.shard_map,
          mesh=self.mesh,
          in_specs=bs_in_specs,
          out_specs=bs_out_specs,
          check_vma=self.config.check_vma,
      )
      def _batch_split_experts_shard_map(
          x_val_local,
          x_scale_local,
          route_ag_local,
          w0,
          w1,
          wo,
          w0_b,
          w1_b,
          wo_b,
          sharded_input_ids_local,
          rngs,
          pes,
          moe_qwag_weight_amax_local,
      ):
        if w0_fsdp_ag is not None:
          w0 = _fsdp_all_gather_major_rs(w0, *w0_fsdp_ag)
        if w1_fsdp_ag is not None:
          w1 = _fsdp_all_gather_major_rs(w1, *w1_fsdp_ag)
        if wo_fsdp_ag is not None:
          wo = _fsdp_all_gather_major_rs(wo, *wo_fsdp_ag)
        num_ep = self.get_expert_parallelism_size()
        expert_shard_id = jax.lax.axis_index(self._expert_parallelism_name) if num_ep > 1 else 0
        x_v = x_val_local[0]

        if is_ragged_bs:
          w_recv_local, dens_local, sel_local, mask_local, meta_local = route_ag_local
          w_recv = w_recv_local[0]
          ash = meta_local.all_shards_group_sizes[0]
          ggs = meta_local.global_group_sizes[0]
          local_expert_size = self.num_experts // num_ep
          rbf = -1.0 if getattr(self, "force_dropless", False) else self.get_ragged_buffer_factor()
          kept_rows = jnp.sum(ash[:, expert_shard_id])
          has_overflow = (kept_rows > x_v.shape[0]) if (num_ep > 1 and rbf > 0.0) else False
          if x_scale_local is not None:
            x_v = _a2a_dequantize_and_mask_ste(x_v, x_scale_local[0], kept_rows, x_dtype_bs)
          x_sorted, lsi, lgs, lids = RoutedMoE.local_permute(
              x_v,
              ggs,
              local_expert_size,
              shard_index=expert_shard_id,
              use_custom_sort_vjp=self.config.use_custom_sort_vjp,
              use_ragged_sort=self.config.use_ragged_sort,
              ragged_buffer_factor=rbf,
              use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
          )
          lb_loss, expert_counts = self._compute_lb_loss_and_bias_updates(
              sel_local,
              mesh_axis_names=bias_update_axis_names,
              seq_axis_names=seq_axis_names,
              compute_lb_loss=not use_megatron_seq_aux_loss,
              return_expert_counts=True,
              defer_reductions=False,
              precomputed_density_prob=dens_local,
              token_mask=mask_local,
          )
          routing = RouteOutput(
              group_sizes=lgs,
              selected_experts=lids,
              sorted_selected_experts=None,
              weights=None,
              lb_loss=lb_loss,
              bias_updates=expert_counts,
              local_group_sizes=lgs,
              has_overflow=has_overflow,
              required_rbf=None,
          )
          route_metadata = RouteMetadata(
              expert_shard_id=expert_shard_id,
              local_sorted_indices=lsi,
              all_shards_group_sizes=ash,
              reshaped_group_sizes=None,
          )
        else:
          x_in = qpl.QArray(qvalue=x_v, scale=x_scale_local[0], qtype=x_v.dtype) if x_scale_local is not None else x_v
          local_batch_size = x_v.shape[0] // num_ep
          sequence_length = x_v.shape[1]

          if topk_before_ag_bs:
            w_ag, sel_ag, dens_ag, mask_ag = route_ag_local
            precomputed_topk = (w_ag[0], sel_ag[0])
            precomputed_density_prob = None if dens_ag is None else dens_ag[0]
            logits_local, pre_bias_local = None, None
          else:
            logits_ag, pre_bias_ag, mask_ag = route_ag_local
            precomputed_topk = None
            precomputed_density_prob = None
            logits_local = logits_ag[0]
            pre_bias_local = None if pre_bias_ag is None else pre_bias_ag[0]
          # EP-gathered token_mask: padding slots are -1 in the precomputed top-k and excluded from the lb loss.
          bs_token_mask = None if mask_ag is None else mask_ag[0]

          num_experts_per_shard = self.config.num_experts // num_ep
          (
              x_sorted,
              sorted_selected_experts,
              weights,
              group_sizes,
              selected_experts,
              lb_loss,
              expert_counts,
              local_group_sizes,
              has_overflow,
              max_load_ratio,
              topk_argsort_indices,
              tc_routing,
          ) = self.permute(
              x_in,
              logits_local,
              pre_bias_local,
              self.config.use_custom_sort_vjp,
              roll_to_expert_id=num_experts_per_shard * expert_shard_id,
              rngs=rngs,
              input_ids=sharded_input_ids_local,
              forced_routed_experts=None,
              force_dropless=getattr(self, "force_dropless", False),
              mesh_axis_names=roe_bias_axis_names,
              seq_axis_names=roe_seq_axis_names,
              ep_seq_axis_layout=roe_ep_seq_layout,
              compute_lb_loss=not use_megatron_seq_aux_loss,
              return_expert_counts=True,
              defer_reductions=defer_small_ars,
              precomputed_topk=precomputed_topk,
              precomputed_density_prob=precomputed_density_prob,
              per_expert_scale=pes,
              token_mask=bs_token_mask,
              has_invalid_slots=bs_token_mask is not None,
          )
          routing = RouteOutput(
              group_sizes=group_sizes,
              selected_experts=selected_experts,
              sorted_selected_experts=sorted_selected_experts,
              weights=weights,
              lb_loss=lb_loss,
              bias_updates=expert_counts,
              local_group_sizes=local_group_sizes,
              has_overflow=has_overflow,
              required_rbf=None,
              max_load_ratio=max_load_ratio,
              topk_argsort_indices=topk_argsort_indices,
              tc_routing=tc_routing,
          )
          route_metadata = RouteMetadata(
              expert_shard_id=expert_shard_id,
              local_sorted_indices=None,
              all_shards_group_sizes=None,
              reshaped_group_sizes=None,
          )

        def _cn(t):
          return adc.checkpoint_name(t, "moe_x_sorted") if isinstance(t, jax.Array) else t

        x_sorted = jax.tree.map(_cn, x_sorted)
        routing = jax.tree.map(_cn, routing)
        route_metadata = jax.tree.map(_cn, route_metadata)

        mask = (lids < local_expert_size) if is_ragged_bs else local_rows_mask(x_sorted, routing, route_metadata)
        if self.config.mlp_bias:
          bias_experts = (
              jnp.clip(lids, 0, local_expert_size - 1)
              if is_ragged_bs
              else local_expert_ids(x_sorted, routing, route_metadata)
          )
          if not self.config.use_te_grouped_gemm:
            w0_b, w1_b, wo_b = self.transform_bias(bias_experts, w0_b, w1_b, wo_b)
          elif self.get_tensor_parallelism_size() > 1:
            (wo_b,) = self.transform_bias(bias_experts, wo_b)

        gmm_fn = get_gmm_for_local_experts(x_sorted, routing, route_metadata)
        up_res = gmm_up(
            x_sorted,
            w0,
            w1,
            w0_b,
            w1_b,
            gmm_fn,
            weight_gather,
            mask=mask,
            gather_weights=True,
            return_weights=emit_wgrad_hooks,
            rhs_amax=None if moe_qwag_weight_amax_local is None else moe_qwag_weight_amax_local[:2],
        )
        if emit_wgrad_hooks:
          output0, output1, w0_rhs, w1_rhs = up_res  # pylint: disable=unbalanced-tuple-unpacking
        else:
          output0, output1 = up_res  # pylint: disable=unbalanced-tuple-unpacking
          w0_rhs, w1_rhs = None, None
        tc_prescaled = (
            self.config.use_ring_of_experts
            and getattr(routing, "tc_routing", None) is not None
            and self.config.moe_tc_ragged_weights_on_activation
        )
        if tc_prescaled:
          w_rows = tc_buffer_row_weights(routing.tc_routing, jnp.ravel(routing.weights), output0.shape[0])
          if self.config.moe_tc_routing_checkpoint != "remat":
            w_rows = adc.checkpoint_name(w_rows, "moe_tc_routing_checkpoint")
        intermediate_layer = self.apply_ffn_activation(output0, output1)
        if tc_prescaled:
          intermediate_layer = (intermediate_layer * w_rows[:, None]).astype(intermediate_layer.dtype)

        wo_gather_axes, wo_tile_size = get_wo_gmm_params()
        use_te_wo_bias = (
            self.config.use_te_grouped_gemm
            and self.config.mlp_bias
            and wo_b is not None
            and self.get_tensor_parallelism_size() == 1
        )
        x_is_3d = (
            self.config.num_moe_emb_chunks <= 0
            and (x_sorted.qvalue if isinstance(x_sorted, qpl.QArray) else x_sorted).ndim == 3
        )
        use_fused_tc_unsort = self.config.moe_bwd_prequant_before_unsort and tc_prescaled and x_is_3d
        tc_unsort_kwargs = {}
        if use_fused_tc_unsort:
          tc_unsort_kwargs = {
              "tc_routing": routing.tc_routing,
              "tc_unsort_cfg": mblx.TcUnsortCfg(
                  unpadded_cap=intermediate_layer.shape[0],
                  num_out_tokens=routing.tc_routing.num_out_tokens,
                  topk=self.num_experts_per_tok,
                  blocks=(
                      self.config.moe_tc_ragged_gather_block_size,
                      self.config.moe_tc_ragged_flatten_block_size,
                      True,
                      True,
                  ),
                  mask_padding=self.config.moe_tc_ragged_mask_padding,
                  combine_rs_cfg=None,
              ),
          }
        wo_res = gmm_fn(
            intermediate_layer,
            wo,
            tiling=wo_tile_size,
            weight_gather_axes=wo_gather_axes,
            bias=wo_b if use_te_wo_bias else None,
            return_rhs=emit_wgrad_hooks,
            rhs_amax=None if moe_qwag_weight_amax_local is None else moe_qwag_weight_amax_local[2],
            **({"out_is_3d": True} if x_is_3d else {}),
            **tc_unsort_kwargs,
        )
        if emit_wgrad_hooks:
          intermediate_output, wo_rhs = wo_res
        else:
          intermediate_output, wo_rhs = wo_res, None
        if self.get_tensor_parallelism_size() > 1:
          intermediate_output = jax.lax.psum_scatter(
              intermediate_output,
              self._tensor_parallelism_name,
              scatter_dimension=1,
              tiled=True,
          )
        if self.config.mlp_bias:
          if not use_te_wo_bias:
            if tc_prescaled:
              wo_b = (wo_b * w_rows[:, None]).astype(wo_b.dtype)
            intermediate_output = intermediate_output + wo_b
          intermediate_output = jnp.where(mask[:, None], intermediate_output, 0)
        intermediate_output = adc.checkpoint_name(adc.checkpoint_name(intermediate_output, "mlpwo"), "moe_mlpwo")

        if is_ragged_bs:
          w_safe = jnp.where(mask, w_recv[lsi].astype(jnp.float32), jnp.float32(0.0))
          weighted = (jnp.where(mask[:, None], intermediate_output, 0).astype(jnp.float32) * w_safe[:, None]).astype(
              self.dtype
          )
          revert_indices = (
              jnp.argsort(lsi) if fsdp_prefetch.is_tpu_mesh(self.mesh) else sort_activations.invert_permutation(lsi)
          )
          if self.config.use_ragged_sort:
            valid_end = jnp.sum(lgs).astype(jnp.int32)
            y_part = a2a_ragged_unsort(
                weighted,
                revert_indices,
                valid_end,
                use_single_sparsecore=self.config.ragged_sort_use_single_sparsecore,
            )
          else:
            y_part = _sort_activations(weighted, revert_indices, self.config.use_custom_sort_vjp)
          # Guard backward against uninitialized `[kept_rows:]` tails from `combine_bwd(defer_dequant=True)`.
          y_part = _mask_grad_rows(y_part, kept_rows)
          if prequantize_combine_bs and num_ep > 1:
            comb_fwd_spec = _parse_a2a_quant_method(self.config.moe_quantize_combine_fwd_method, jnp.float8_e4m3fn)
            if comb_fwd_spec is not None and comb_fwd_spec.scaling == "fixed":
              y_part = _a2a_quantize_fixed_ste(y_part, comb_fwd_spec, y_part.dtype)
        else:
          if use_fused_tc_unsort:
            y_part = intermediate_output.reshape(-1, sequence_length, *intermediate_output.shape[1:]).astype(self.dtype)
          else:
            y_part = self.unpermute(
                intermediate_output,
                routing.sorted_selected_experts,
                routing.weights,
                batch_size=local_batch_size,
                sequence_length=sequence_length,
                use_custom_sort_vjp=self.config.use_custom_sort_vjp,
                group_sizes=routing.group_sizes,
                topk_argsort_indices=routing.topk_argsort_indices,
                tc_routing=routing.tc_routing,
                tc_prescaled=tc_prescaled,
                tc_out_3d=x_is_3d and use_tc_3d_dispatch(),
            )
          if y_part.ndim == 4:
            y_part = jnp.reshape(y_part, (-1, sequence_length, *y_part.shape[2:]))
          else:
            y_part = jnp.reshape(
                y_part,
                (
                    -1,
                    sequence_length,
                    self.moe_expert_input_dim // self.get_tensor_parallelism_size(),
                ),
            )
            if use_tc_3d_dispatch():
              # permute() may fall back to 2D SparseCore sort (e.g., force_dropless or buffer_size >= total_slots);
              # keep y_part in the 4D (B_ep, seq, emb // 128, 128) layout expected by y_partial_pspec and combine.
              y_part = jnp.reshape(y_part, (*y_part.shape[:2], y_part.shape[-1] // 128, 128))
        raw_counts = routing.bias_updates
        if defer_small_ars and raw_counts is not None:
          if raw_counts.ndim == 1:
            raw_counts = raw_counts[None, :]
          raw_counts = raw_counts[None]
        if emit_wgrad_hooks:
          hooks = (
              _apply_wgrad_accum_hook(w0_rhs, w0.shape, w0.dtype),
              _apply_wgrad_accum_hook(w1_rhs, w1.shape, w1.dtype),
              _apply_wgrad_accum_hook(wo_rhs, wo.shape, wo.dtype),
          )
        overflow_flag = jnp.reshape(jnp.asarray(routing.has_overflow, dtype=jnp.bool_), (1,))
        if emit_wgrad_hooks:
          return y_part[None, ...], routing.lb_loss, raw_counts, overflow_flag, hooks
        return y_part[None, ...], routing.lb_loss, raw_counts, overflow_flag

      bs_res = _batch_split_experts_shard_map(
          x_val_bs,
          x_scale_bs,
          route_ag_bs,
          w0_kernel,
          w1_kernel,
          wo_kernel,
          w0_bias,
          w1_bias,
          wo_bias,
          input_ids_bs,
          self.rngs,
          per_expert_scale,
          moe_qwag_weight_amax,
      )
      bs_y_part, bs_lb_loss, bs_counts, bs_overflow, *bs_extra_hooks = bs_res
      bs_hooks = bs_extra_hooks[0] if bs_extra_hooks else None
      return bs_y_part, bs_lb_loss, _BatchSplitSparseMatmulAux(counts=bs_counts, has_overflow=bs_overflow, hooks=bs_hooks)

    route_and_compute_outputs = sparse_matmul_route_and_compute(
        *SparseMatmulArgs(
            inputs=inputs,
            gate_logits=gate_logits,
            pre_bias_logits=pre_bias_logits,
            w0=w0_kernel,
            w1=w1_kernel,
            wo=wo_kernel,
            w0_bias=w0_bias,
            w1_bias=w1_bias,
            wo_bias=wo_bias,
            decoder_tokens=input_ids,
            rngs=self.rngs,
            forced_routed_experts=forced_routed_experts,
            per_expert_scale=per_expert_scale,
            token_mask=token_mask,
            moe_qwag_weight_amax=moe_qwag_weight_amax,
            wo_anchor=wo_anchor,
        )
    )
    output, lb_loss, bias_updates, has_overflow, took_fallback, required_rbf = route_and_compute_outputs[:6]
    extra_idx = 6
    max_load_ratio = None
    if log_max_load_ratio:
      max_load_ratio = route_and_compute_outputs[extra_idx]
      extra_idx += 1
    dropped_frac = None
    if log_dropped_frac:
      dropped_frac = route_and_compute_outputs[extra_idx]
    if use_megatron_seq_aux_loss:
      # Global (batch, sequence) arrays: one loss per full sequence (not per token chunk), averaged
      # over the global batch.
      lb_loss = self.megatron_seq_aux_loss(
          pre_bias_logits if pre_bias_logits is not None else gate_logits, token_mask=token_mask
      )
    if getattr(self, "force_dropless", False):
      self.sow(nnx.Intermediate, "moe_has_overflow", jnp.zeros((), jnp.bool_))
    else:
      self.sow(nnx.Intermediate, "moe_has_overflow", has_overflow)
    if self.config.moe_dropless_fallback == "layer":
      self.sow(nnx.Intermediate, "moe_dropless_fallback", took_fallback)
    if required_rbf is not None:
      self.sow(nnx.Intermediate, "moe_required_rbf", required_rbf)
    if max_load_ratio is not None:
      self.sow(nnx.Intermediate, "moe_max_load_ratio", max_load_ratio)
    if dropped_frac is not None:
      self.sow(nnx.Intermediate, "moe_dropped_frac", dropped_frac)
    if image_mask is not None and (self.should_update_load_balance() or self.should_update_vl_load_balance()):
      if self.config.use_random_routing:
        raise ValueError("use_random_routing=True does not support multimodal image_mask load balancing.")
      _, mm_top_k_indices = self.get_topk(
          gate_logits,
          pre_bias_logits,
          self.rngs,
          input_ids=input_ids,
          forced_routed_experts=forced_routed_experts,
          token_mask=token_mask,
      )
      bias_updates, bias_vl_updates = self._compute_multimodal_bias_updates(
          mm_top_k_indices,
          image_mask,
          defer_ars=bool(getattr(self.config, "defer_small_all_reduces", False)),
      )
      if bias_vl_updates is not None:
        self.sow(nnx.Intermediate, "moe_bias_vl_updates", bias_vl_updates)
    return output, lb_loss, bias_updates

  def reshape_and_update_weights(self, weights, indices, safe_updates=False):
    """Reshape and update weights.

    safe_updates (forced routing): padding is masked to (index 0, weight 0) and
    the scatter accumulates instead of setting.
    """
    # input of weights and indices: (batch_size, seq_len, num_experts_per_tok)
    # output of updated weights: (batch_size, seq_len, num_experts)
    update_weights = jnp.zeros(
        (weights.shape[0], weights.shape[1], self.num_experts),
        dtype=weights.dtype if self.config.float32_weight_sum else self.dtype,
    )
    if safe_updates:
      valid_mask = indices >= 0
      safe_indices = jnp.where(valid_mask, indices, 0)
      safe_weights = jnp.where(valid_mask, weights, 0.0)
    else:
      safe_indices = indices
      safe_weights = weights.astype(update_weights.dtype)

    index_update = (
        self._maybe_shard_with_logical(
            jnp.arange(weights.shape[0])[:, None, None],
            ("activation_batch", None, None),
        ),
        self._maybe_shard_with_logical(jnp.arange(weights.shape[1])[:, None], ("activation_length", None)),
        safe_indices,
    )
    weight_sharding = (
        create_sharding(self.mesh, ("activation_batch", "activation_length", None))
        if self.config.shard_mode == ShardMode.EXPLICIT
        else None
    )
    if safe_updates:
      # Forced routing may replay duplicate expert indices for the same token
      # (e.g. multiple padding slots mapped to index 0). `.set()` with
      # duplicate indices has undefined ordering in the underlying scatter,
      # so accumulate with `.add()` instead: padding slots always carry a
      # zero weight, so summing duplicates is safe and avoids silently
      # dropping a real weight update.
      update_weights = update_weights.at[index_update].add(safe_weights, out_sharding=weight_sharding)
    else:
      update_weights = update_weights.at[index_update].set(safe_weights, out_sharding=weight_sharding)
    return update_weights

  def get_context_partition_and_sub_seq(self, seq_len):
    cp = self.get_context_autoregressive_parallelism_size()
    if seq_len % cp != 0:
      cp = 1
    sub_seq = seq_len // cp
    return cp, sub_seq

  def generate_masks_subgroup(self, top_k_indices, softmax_probs):
    """Subgroup mask generation for inference only."""
    # calculate
    # expert_capacity = (tokens_per_batch / num_experts) * capacity_factor
    batch_size, seq_len, _ = top_k_indices.shape
    cp, sub_seq = self.get_context_partition_and_sub_seq(seq_len)

    # Break sequence into subsequences (groups) of tokens, and route only within
    # each group.
    top_k_indices = jnp.reshape(top_k_indices, (batch_size, cp, sub_seq, top_k_indices.shape[2]))

    tokens_per_batch = sub_seq * self.num_experts_per_tok
    # this is to avoid expert_capacity_per_batch = 0
    expert_capacity_per_batch = int(
        max(
            math.ceil(tokens_per_batch / self.num_experts) * self.config.capacity_factor,
            self.config.capacity_factor,
        )
    )
    max_logging.log("Applying potential token dropping with a batch expert_capacity of" f" {expert_capacity_per_batch}")

    # calculate expert mask and drop tokens if needed
    # shape of output expert mask: (batch, sequence, num_experts_per_tok)
    #
    # A small example:
    # give num_experts=4 & num_experts_per_tok=2, and two tokens are routed to
    # expert [0, 1] & [1, 3],
    # then expert_mask becomes
    # [[[[1, 0, 0, 0],[0, 1, 0, 0]], [[0, 1, 0, 0],[0, 0, 0, 1]]]],
    # after cumsum, expert_token_count becomes
    # [[[[1, 0, 0, 0],[1, 1, 0, 0]], [[1, 2, 0, 0],[1, 2, 0, 1]]]],
    # if we set expert_capacity=1,
    # trunc_expert_mask becomes
    # [[[[1, 0, 0, 0],[0, 1, 0, 0]], [[0, 0, 0, 0],[0, 0, 0, 1]]]],
    # so the 2nd token for expert #1 ([0, 1] & [1, 3]) is dropped, output of
    # updated_expert_mask is [[[1, 1],[0, 1]]].
    expert_mask = jax.nn.one_hot(top_k_indices, num_classes=self.num_experts, dtype=jnp.int32)
    expert_mask_fused = jnp.reshape(
        expert_mask,
        (batch_size, cp, sub_seq * self.num_experts_per_tok, self.num_experts),
    )
    expert_mask_fused = self._maybe_shard_with_logical(expert_mask_fused, ("activation_batch", None, None, None))
    expert_token_count_fused = jnp.cumsum(expert_mask_fused, axis=2)
    expert_token_count = jnp.reshape(
        expert_token_count_fused,
        ((batch_size, cp, sub_seq, self.num_experts_per_tok, self.num_experts)),
    )
    expert_token_count = self._maybe_shard_with_logical(
        expert_token_count,
        ("activation_batch", "activation_norm_length", None, None, None),
    )
    trunc_expert_mask = expert_mask * jnp.less_equal(expert_token_count, expert_capacity_per_batch)
    combined_expert_mask = jnp.sum(trunc_expert_mask, axis=3)

    # reshape & update weights
    softmax_probs = jnp.reshape(
        softmax_probs,
        ((batch_size, cp, sub_seq, self.num_experts)),
    )
    softmax_probs *= combined_expert_mask

    # calculate token position in expert capacity dimension
    expert_token_position_fused = expert_mask_fused * expert_token_count_fused
    expert_token_position = jnp.reshape(
        expert_token_position_fused,
        (batch_size, cp, sub_seq, self.num_experts_per_tok, self.num_experts),
    )
    combined_expert_token_position = jnp.sum(expert_token_position, axis=3) * combined_expert_mask
    expert_token_position_in_capacity = jax.nn.one_hot(
        combined_expert_token_position,
        num_classes=expert_capacity_per_batch + 1,
        dtype=jnp.int32,
    )

    # shape of combine_mask is
    # (batch_size, seq_len, num_experts, expert_capacity_per_batch + 1),
    # and cut 0-dimension which is always 0
    combine_mask = softmax_probs[..., None] * expert_token_position_in_capacity
    combine_mask = combine_mask[..., 1:]
    dispatch_mask = combine_mask.astype(bool)

    # ici_context_parallelism
    dispatch_mask = jnp.reshape(
        dispatch_mask,
        (batch_size, cp, sub_seq, self.num_experts, expert_capacity_per_batch),
    )
    combine_mask = jnp.reshape(
        combine_mask,
        (batch_size, cp, sub_seq, self.num_experts, expert_capacity_per_batch),
    )

    return dispatch_mask, combine_mask

  def generate_masks(self, top_k_indices, softmax_probs):
    """Generate masks."""
    # calculate
    # expert_capacity = (tokens_per_batch / num_experts) * capacity_factor
    batch_size, seq_len, _ = top_k_indices.shape

    tokens_per_batch = seq_len * self.num_experts_per_tok
    # this is to avoid expert_capacity_per_batch = 0
    expert_capacity_per_batch = int(
        max(
            math.ceil(tokens_per_batch / self.num_experts) * self.config.capacity_factor,
            self.config.capacity_factor,
        )
    )
    max_logging.log("Applying potential token dropping with a batch expert_capacity of" f" {expert_capacity_per_batch}")

    # calculate expert mask and drop tokens if needed
    # shape of output expert mask: (batch, sequence, num_experts_per_tok)
    #
    # A small example:
    # give num_experts=4 & num_experts_per_tok=2, and two tokens are routed to
    # expert [0, 1] & [1, 3],
    # then expert_mask becomes
    # [[[[1, 0, 0, 0],[0, 1, 0, 0]], [[0, 1, 0, 0],[0, 0, 0, 1]]]],
    # after cumsum, expert_token_count becomes
    # [[[[1, 0, 0, 0],[1, 1, 0, 0]], [[1, 2, 0, 0],[1, 2, 0, 1]]]],
    # if we set expert_capacity=1,
    # trunc_expert_mask becomes
    # [[[[1, 0, 0, 0],[0, 1, 0, 0]], [[0, 0, 0, 0],[0, 0, 0, 1]]]],
    # so the 2nd token for expert #1 ([0, 1] & [1, 3]) is dropped, output of
    # updated_expert_mask is [[[1, 1],[0, 1]]].
    expert_mask = jax.nn.one_hot(top_k_indices, num_classes=self.num_experts, dtype=jnp.int32)
    expert_mask_fused = jnp.reshape(
        expert_mask,
        (batch_size, seq_len * self.num_experts_per_tok, self.num_experts),
    )
    expert_mask_fused = self._maybe_shard_with_logical(expert_mask_fused, ("activation_batch_moe", None, None))
    expert_token_count_fused = jnp.cumsum(expert_mask_fused, axis=1)
    expert_token_count = jnp.reshape(
        expert_token_count_fused,
        ((batch_size, seq_len, self.num_experts_per_tok, self.num_experts)),
    )
    expert_token_count = self._maybe_shard_with_logical(
        expert_token_count,
        ("activation_batch", "activation_norm_length", None, None),
    )
    trunc_expert_mask = expert_mask * jnp.less_equal(expert_token_count, expert_capacity_per_batch)
    combined_expert_mask = jnp.sum(trunc_expert_mask, axis=2)

    softmax_probs *= combined_expert_mask

    # calculate token position in expert capacity dimension
    expert_token_position_fused = expert_mask_fused * expert_token_count_fused
    expert_token_position = jnp.reshape(
        expert_token_position_fused,
        (batch_size, seq_len, self.num_experts_per_tok, self.num_experts),
    )
    combined_expert_token_position = jnp.sum(expert_token_position, axis=2) * combined_expert_mask
    expert_token_position_in_capacity = jax.nn.one_hot(
        combined_expert_token_position,
        num_classes=expert_capacity_per_batch + 1,
        dtype=jnp.int32,
    )

    # shape of combine_mask is
    # (batch_size, seq_len, num_experts, expert_capacity_per_batch + 1),
    # and cut 0-dimension which is always 0
    combine_mask = softmax_probs[..., None] * expert_token_position_in_capacity
    combine_mask = combine_mask[..., 1:]
    dispatch_mask = combine_mask.astype(bool)

    return dispatch_mask, combine_mask

  # See Switch Transformer (https://arxiv.org/abs/2101.03961) for more details.
  def load_balance_loss(
      self,
      top_k_indices: jax.Array,
      logits: jax.Array,
      density_prob: jax.Array | None = None,
      token_mask: jax.Array | None = None,
      reduce_axis_names: str | Sequence[str] | None = None,
      summed_expert_mask: jax.Array | None = None,
      seq_axis_names: str | Sequence[str] | None = None,
  ) -> jax.Array:
    """Compute the sequence-wise load balance loss.

    For DeepSeek V4 like models, standard load balancing across an entire batch can
    be inadequate due to heterogeneous prompt lengths and varying sequence
    characteristics. This method implements sequence-wise load balancing by
    computing the token density and routing probabilities on a per-sequence basis.

    The resulting loss is scaled by `self.config.load_balance_loss_weight`.
    When this configuration value is set > 0, the computed loss is aggregated
    into the total training loss. By minimizing this scaled auxiliary loss,
    the optimizer updates the routing parameters to actively enforce an even
    distribution of tokens to experts within each individual sequence.

    Args:
      top_k_indices: (batch, sequence, num_experts_per_tok) routed expert ids; -1 marks an unused slot (its one_hot
        is all zero).
      logits: (batch, sequence, num_experts) routing probabilities whose per-sequence mean is the probability term.
      density_prob: Optional precomputed per-sequence mean of `logits`, shape (batch, num_experts); with a
        `token_mask` it must be the masked mean (see `masked_sequence_mean`). Computed from `logits` if None.
      token_mask: Optional (batch, sequence) bool, True for real tokens; excludes padding from the loss. The
        per-sequence densities and probabilities are means over the valid tokens of the sequence (padded tokens
        carry expert id -1), a sequence without valid tokens contributes 0, and the batch mean divides by the
        number of sequences with any valid token. The loss of a batch padded with all-zero rows is therefore the
        loss of the unpadded batch, rather than scaled by (logical rows / physical rows).
      reduce_axis_names: Optional mesh axis name(s) the batch is sharded over when this runs inside a `shard_map`
        (the sparse path); only used with a `token_mask`. The loss sum and the valid-sequence count are `psum`'d
        over them before the division, so the masked loss is the mean over the global batch rather than a
        per-shard statistic. Without it, padding placed at the tail of the batch (whole shards without a valid
        sequence contribute 0 and would be averaged with equal weight once the shard outputs are combined) would
        dilute the loss and its gradient. The unmasked branch is unchanged (no reduction, as before).
      summed_expert_mask: Optional precomputed `one_hot(top_k_indices).sum(axis=2)`, (batch, sequence, num_experts),
        so a caller that already has it skips the one_hot here. Computed from `top_k_indices` if None.
      seq_axis_names: Optional mesh axis name(s) the sequence dim is sharded over inside a `shard_map` (e.g.
        context, tensor_sequence, or tensor under tp-as-ep). Per-sequence assignment densities, probability
        means, and masked sequence-validity flags are reduced across `seq_axis_names` before multiplying
        `density * density_prob` so the sequence-wise loss and its router gradient are invariant to sequence
        parallelism.

    Returns:
      Scalar loss averaged over the (valid) sequences of the batch, already scaled by load_balance_loss_weight.
    """
    if summed_expert_mask is None:
      expert_mask = jax.nn.one_hot(top_k_indices, num_classes=self.num_experts, dtype=jnp.int32)
      summed_expert_mask = jnp.sum(expert_mask, axis=2)
    # Get fraction of tokens dispatched to each expert
    # jnp.mean over axis=1 (sequence length) isolates the token density per sequence.
    # divide by top_k so that sum(density) == 1 across experts (Switch Transformer topk=1)
    density_mean = (
        masked_sequence_mean(summed_expert_mask, token_mask, seq_axis_names=seq_axis_names)
        if seq_axis_names
        else masked_sequence_mean(summed_expert_mask, token_mask)
    )
    density = jax.lax.stop_gradient(density_mean / self.num_experts_per_tok)
    if _save_packed_routing_maps(self.config):
      density = adc.checkpoint_name(density, MOE_PACKED_ROUTING_MAPS)
    # get fraction of probability allocated to each expert
    # jnp.mean over axis=1 isolates the routing probability per sequence.
    if density_prob is None:
      density_prob = (
          masked_sequence_mean(logits, token_mask, seq_axis_names=seq_axis_names)
          if seq_axis_names
          else masked_sequence_mean(logits, token_mask)
      )
    # The sequence-wise densities and probabilities are multiplied and then averaged
    # over the batch dimension, scaled by the required constant.
    if token_mask is None:
      batch_mean = jnp.mean(density * density_prob)
    else:
      valid_sequence = jnp.any(token_mask, axis=1)  # (batch,)
      if seq_axis_names:
        # A sequence is nonempty if any of its sequence shards holds a real token.
        valid_sequence = jax.lax.psum(valid_sequence.astype(jnp.int32), seq_axis_names) > 0
      per_sequence = jnp.where(valid_sequence[:, None], density * density_prob, 0)
      loss_sum = jnp.sum(per_sequence)
      num_valid_sequences = jnp.sum(valid_sequence, dtype=jnp.int32)
      if reduce_axis_names:
        # Inside a shard_map: reduce the numerator and denominator over the batch shards so every shard holds the
        # global mean (the gradient of the psum hands each shard's real sequences the global cotangent).
        loss_sum, num_valid_sequences = jax.lax.psum((loss_sum, num_valid_sequences), reduce_axis_names)
      batch_mean = loss_sum / (jnp.maximum(num_valid_sequences, 1) * self.num_experts)
    loss = batch_mean * (self.num_experts**2) * self.config.load_balance_loss_weight
    return loss

  def megatron_seq_aux_loss(self, scores: jax.Array, token_mask: jax.Array | None = None) -> jax.Array:
    """Sequence-wise aux loss of the Megatron-LM sigmoid router (seq_aux_loss).

    Used for sigmoid and Sqrt(Softplus) routers (see `uses_megatron_seq_aux_loss`). Pass whole sequences: the token
    fractions and probabilities are per-sequence statistics.

    Args:
      scores: Router affinity scores before the expert bias, shape (batch, sequence, num_experts).
      token_mask: Optional (batch, sequence) bool, True for real tokens; padded tokens are left out of the token
        fractions and probabilities (see `load_balance_loss`).

    Returns:
      Scalar loss averaged over the batch, already scaled by load_balance_loss_weight.
    """
    aux_probs, aux_top_k_indices = megatron_aux_loss_inputs(scores, self.num_experts_per_tok)
    if token_mask is not None:
      aux_top_k_indices = jnp.where(token_mask[..., None], aux_top_k_indices, -1)
    return self.load_balance_loss(aux_top_k_indices, aux_probs, token_mask=token_mask)

  def get_einsum(
      self,
      rhs_mesh_axes: Tuple[Optional[str], ...] = (),
      einsum_name: str | None = None,
  ):
    """Get the Einstein summation."""

    # the check is to prevent aqteinsum as einsum op for dispatch and combine
    # einsums in ase when capacity_factor > 0
    # this is necessary to load pre-quantized weights in case of inference
    if (
        self.config.model_call_mode == "inference"
        or quantizations.in_convert_mode(self.quant)
        or quantizations.in_serve_mode(self.quant)
    ) and einsum_name in (
        DISPATCH,
        COMBINE,
    ):
      return jnp.einsum

    if self.quant and not isinstance(self.quant, quantizations.ServeFp8WeightQuantization):
      op_id = einsum_name if einsum_name is not None else "einsum"

      def quant_einsum(*args, **kwargs):  # pylint: disable=unused-argument
        # simply skip kwargs, since aqt einsum doesn't support any kwargs
        # like precision
        if self.quant_einsums is not None:
          if op_id not in self.quant_einsums:
            raise ValueError(
                f"Einsum name '{op_id}' is not registered in quant_einsums. "
                f"Available names: {list(self.quant_einsums.keys())}"
            )
          return self.quant_einsums[op_id](*args)
        einsum = self.quant.einsum(mesh_axes=rhs_mesh_axes)  # pytype: disable=attribute-error
        return quantizations.apply_einsum_in_nnx(self, op_id, einsum, ["aqt"], *args, quant=self.quant)

      einsum_op = quant_einsum
    else:
      einsum_op = jnp.einsum
    return einsum_op

  def maybe_all_gather_kernel_weight_in_expert_parallelism(
      self, kernel: jax.Array, kernel_axes: Tuple[Optional[str], ...]
  ):
    """All-gather kernel weight in expert parallelism if needed."""
    if self.get_expert_parallelism_size() > 1:
      # This will trigger all-gather using weight_dtype
      # relax it unless really necessary in expert parallelism only
      # Otherwise compiler will handle communication automatically
      # esp. with int8 quantization, kernel will be all-gathered in int8 instead
      # of weight_dtype
      kernel = self._maybe_shard_with_logical(kernel, kernel_axes)
    return kernel

  def dense_matmul(
      self,
      inputs,
      gate_logits,
      pre_bias_logits,
      w0_kernel,
      w1_kernel,
      wo_kernel,
      w0_bias,
      w1_bias,
      wo_bias,
      input_ids=None,
      forced_routed_experts=None,
      token_mask: jax.Array | None = None,
      image_mask=None,
  ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Dense matrix multiplication.

    `token_mask` (batch, sequence) bool, True for real tokens; see get_topk. A padded token has no expert id
    (-1) and zero weight, so it takes no expert capacity in generate_masks and gets a zero output.
    """
    # gate_logits: batch, length, expert
    gate_logits = self._maybe_shard_with_logical(gate_logits, ("activation_batch_moe", "activation_length_moe", None))
    # NOTE: deepseek2 has a different pattern
    if _uses_deepseek_routing(self.config.model_name, self.config.decoder_block):
      # pre_bias_logits is None for non-deepseek3/4 models, including deepseek2
      pre_bias_logits = self._maybe_shard_with_logical(
          pre_bias_logits, ("activation_batch_moe", "activation_length_moe", None)
      )
    if forced_routed_experts is not None:
      forced_routed_experts = self._maybe_shard_with_logical(
          forced_routed_experts,
          ("activation_batch_moe", "activation_length_moe", None),
      )
    if token_mask is not None:
      token_mask = self._maybe_shard_with_logical(token_mask, ("activation_batch_moe", "activation_length_moe"))
    # Forced routing and token_mask both leave unused (expert id -1, weight 0) slots in top_k_indices.
    has_invalid_slots = forced_routed_experts is not None or token_mask is not None
    top_k_weights, top_k_indices = self.get_topk(
        gate_logits,
        pre_bias_logits,
        self.rngs,
        input_ids=input_ids,
        forced_routed_experts=forced_routed_experts,
        token_mask=token_mask,
    )
    is_llama4_decoder_layer = self.config.decoder_block == ctypes.DecoderBlockType.LLAMA4
    if is_llama4_decoder_layer:
      router_scores = jax.nn.sigmoid(top_k_weights.astype(jnp.float32)).astype(self.dtype)
      inputs = inputs * router_scores
    else:
      weights = self.reshape_and_update_weights(
          top_k_weights,
          top_k_indices,
          safe_updates=has_invalid_slots,
      )
    matmul_precision = jax.lax.Precision(self.config.matmul_precision)

    # Calculate load balance loss
    # DeepSeek V4 uses Hash Routing for the first `first_num_hash_layers` layers.
    # These layers route deterministically based on token IDs and do not generate auxiliary loss.
    if self.config.model_call_mode != "inference" and not self.is_hash_routing:
      if self.config.load_balance_loss_weight > 0.0 and uses_megatron_seq_aux_loss(self.config):
        # Same loss as sparse_matmul: Megatron-LM's seq_aux_loss on the pre-bias affinity scores.
        lb_loss = self.megatron_seq_aux_loss(
            pre_bias_logits if pre_bias_logits is not None else gate_logits, token_mask=token_mask
        )
      else:
        softmax_probs = jax.nn.softmax(gate_logits.astype(jnp.float32), axis=-1).astype(self.dtype)
        lb_loss = (
            self.load_balance_loss(top_k_indices, softmax_probs, token_mask=token_mask)
            if self.config.load_balance_loss_weight > 0.0
            else None
        )
    else:
      lb_loss = None

    # Calculate routed bias updates (loss-free)
    # The bias update logic is only applicable to Top-K routed layers.
    if image_mask is not None and (self.should_update_load_balance() or self.should_update_vl_load_balance()):
      # Under plain JIT (dense_matmul), GSPMD automatically inserts the all-reduce
      # across partitioned batch/sequence axes on global arrays, so axis_names=None.
      bias_updates, bias_vl_updates = self._compute_multimodal_bias_updates(top_k_indices, image_mask)
      if bias_vl_updates is not None:
        self.sow(nnx.Intermediate, "moe_bias_vl_updates", bias_vl_updates)
    elif self.should_update_load_balance():
      if getattr(self.config, "gradient_accumulation_steps", 1) > 1 or getattr(
          self.config, "using_pipeline_parallelism", False
      ):
        bias_updates = calculate_expert_counts(
            top_k_indices,
            self.num_experts,
            axis_names=None,
        )
      else:
        bias_updates = calculate_load_balance_updates(
            top_k_indices,
            self.num_experts,
            self.config.routed_bias_update_rate,
            axis_names=None,
        )
    else:
      bias_updates = None

    batch_size = inputs.shape[0]
    seq_len = inputs.shape[1]

    cp, sub_seq = self.get_context_partition_and_sub_seq(seq_len)

    if self.config.capacity_factor > 0:
      # token dropping if needed
      moe_peel_expert = False  # only the training dispatch/MLP path peels 'expert' from the batch dim
      if self.config.model_call_mode != "inference":
        # TODO(b/425930949): remove this pylint by refactoring the logic here.
        dispatch_mask, combine_mask = self.generate_masks(
            top_k_indices, weights  # pylint: disable=undefined-variable,possibly-used-before-assignment
        )
        mask_axes = (
            "activation_batch_moe",
            "activation_norm_length_moe",
            None,
            None,
        )
        # Dispatch/MLP are already expert-sharded via "activation_exp". With
        # moe_dispatch_no_expert_sharding we peel 'expert' off the batch dim of these specs
        # (see _maybe_shard_moe_dispatch) so the GEMM stays expert-parallel (AllToAll) instead
        # of double-mapping E and B onto 'expert' (FSDP-style fallback).
        moe_peel_expert = self.config.moe_dispatch_no_expert_sharding
        dispatch_axis = (
            "activation_exp",
            "activation_batch_moe",
            None,
            "activation_embed_moe",
        )
        mlp_axis = (
            "activation_exp",
            "activation_batch_moe",
            None,
            "activation_mlp",
        )
        dispatch_eimsum = "BSM,BSEC -> EBCM"
        mlp_up_einsum = "EBCM,EMH -> EBCH"
        mlp_down_einsum = "EBCH,EHM -> EBCM"
        output_einsum = "EBCM,BSEC -> BSM"
      else:
        # TODO(b/425930507): Try replacing `softmax_probs` with padded weights
        # and verify with decode acc tests.
        softmax_probs = jax.nn.softmax(gate_logits.astype(jnp.float32), axis=-1).astype(self.dtype)
        dispatch_mask, combine_mask = self.generate_masks_subgroup(top_k_indices, softmax_probs)
        if self.get_context_autoregressive_parallelism_size() > 0 and cp == 1:
          mask_axes = (
              "activation_norm_length_moe",
              "activation_batch_moe",
              None,
              None,
              None,
          )
          input_axis = (
              "activation_norm_length_moe",
              "activation_batch_moe",
              None,
              "activation_embed_moe",
          )
          dispatch_axis = (
              "activation_exp",
              "activation_batch_moe",
              None,
              None,
              "activation_embed_moe",
          )
          mlp_axis = (
              "activation_exp",
              "activation_batch_moe",
              None,
              None,
              "activation_mlp",
          )
        else:
          mask_axes = (
              "activation_batch_moe",
              "activation_norm_length_moe",
              None,
              None,
              None,
          )
          input_axis = (
              "activation_batch_moe",
              "activation_norm_length_moe",
              None,
              "activation_embed_moe",
          )
          dispatch_axis = (
              "activation_exp",
              "activation_batch_moe",
              None,
              None,
              "activation_embed_moe",
          )
          mlp_axis = (
              "activation_exp",
              "activation_batch_moe",
              None,
              None,
              "activation_mlp",
          )
        dispatch_eimsum = "BNSM,BNSEC -> EBNCM"
        mlp_up_einsum = "EBNCM,EMH -> EBNCH"
        mlp_down_einsum = "EBNCH,EHM -> EBNCM"
        output_einsum = "EBNCM,BNSEC -> BNSM"

        inputs = jnp.reshape(inputs, (batch_size, cp, sub_seq, inputs.shape[2]))
        inputs = self._maybe_shard_with_logical(inputs, input_axis)

      dispatch_mask = self._maybe_shard_with_logical(dispatch_mask, mask_axes)
      combine_mask = self._maybe_shard_with_logical(combine_mask, mask_axes)

      with jax.named_scope("dispatch"):
        # only cp during prefill
        dispatch = self.get_einsum(rhs_mesh_axes=mask_axes, einsum_name=DISPATCH)(
            dispatch_eimsum, inputs, dispatch_mask, precision=matmul_precision
        )
        if cp > 1:
          dispatch = self._maybe_shard_with_logical(
              dispatch,
              (
                  None,
                  "activation_batch_moe",
                  "activation_norm_length_moe",
                  None,
                  "activation_embed_moe",
              ),
          )
        dispatch = self._maybe_shard_moe_dispatch(dispatch, dispatch_axis, moe_peel_expert)
      with jax.named_scope("wi_0"):
        w0_kernel_axes = ("exp", None, "mlp")
        w0_kernel = self.maybe_all_gather_kernel_weight_in_expert_parallelism(w0_kernel, w0_kernel_axes)
        layer_w0 = self.get_einsum(rhs_mesh_axes=w0_kernel_axes, einsum_name=WI_0)(
            mlp_up_einsum, dispatch, w0_kernel, precision=matmul_precision
        )
        if self.config.mlp_bias:
          w0_bias = w0_bias[:, None, None, :]
          layer_w0 = layer_w0 + w0_bias

        if self.config.activations_in_float32:
          layer_w0 = layer_w0.astype(jnp.float32)
        layer_w0 = self._maybe_shard_moe_dispatch(layer_w0, mlp_axis, moe_peel_expert)
        layer_w0 = adc.checkpoint_name(adc.checkpoint_name(layer_w0, "mlpwi_0"), "moe_mlpwi_0")
      with jax.named_scope("wi_1"):
        w1_kernel_axes = ("exp", None, "mlp")
        w1_kernel = self.maybe_all_gather_kernel_weight_in_expert_parallelism(w1_kernel, w1_kernel_axes)
        layer_w1 = self.get_einsum(rhs_mesh_axes=w1_kernel_axes, einsum_name=WI_1)(
            mlp_up_einsum, dispatch, w1_kernel, precision=matmul_precision
        )
        if self.config.mlp_bias:
          w1_bias = w1_bias[:, None, None, :]
          layer_w1 = layer_w1 + w1_bias
        if self.config.activations_in_float32:
          layer_w1 = layer_w1.astype(jnp.float32)
        layer_w1 = self._maybe_shard_moe_dispatch(layer_w1, mlp_axis, moe_peel_expert)
        layer_w1 = adc.checkpoint_name(adc.checkpoint_name(layer_w1, "mlpwi_1"), "moe_mlpwi_1")
      layer_multiply = self.apply_ffn_activation(layer_w0, layer_w1)
      with jax.named_scope("wo"):
        wo_kernel_axes = ("exp", "mlp", None)
        wo_kernel = self.maybe_all_gather_kernel_weight_in_expert_parallelism(wo_kernel, wo_kernel_axes)
        intermediate_layer = self.get_einsum(rhs_mesh_axes=wo_kernel_axes, einsum_name=WO)(
            mlp_down_einsum,
            layer_multiply,
            wo_kernel,
            precision=matmul_precision,
        )
        if self.config.mlp_bias:
          wo_bias = wo_bias[:, None, None, :]
          intermediate_layer = intermediate_layer + wo_bias
        if self.config.activations_in_float32:
          intermediate_layer = intermediate_layer.astype(jnp.float32)
        if self.config.model_call_mode != "inference":
          intermediate_layer = self._maybe_shard_with_logical(
              intermediate_layer,
              (
                  "activation_exp",
                  "activation_batch_moe",
                  None,
                  "activation_embed_moe",
              ),
          )
        intermediate_layer = adc.checkpoint_name(adc.checkpoint_name(intermediate_layer, "mlpwo"), "moe_mlpwo")
      with jax.named_scope("combine"):
        # Matmul & element wise operation
        output = self.get_einsum(rhs_mesh_axes=mask_axes, einsum_name=COMBINE)(
            output_einsum,
            intermediate_layer,
            combine_mask,
            precision=matmul_precision,
        ).astype(self.dtype)
        if output.ndim == 4:
          output = jnp.reshape(
              output,
              (
                  output.shape[0],
                  output.shape[1] * output.shape[2],
                  output.shape[3],
              ),
          )
      return output, lb_loss, bias_updates
    else:
      inputs = self._maybe_shard_with_logical(
          inputs,
          (
              "activation_batch_moe",
              "activation_norm_length_moe",
              "activation_embed_moe",
          ),
      )
      # DeepSeek-V4.1 reference: FP8 activation round trips into both expert GEMMs, and the routing weight is
      # applied before the down projection (so before its input is quantized).
      ds41_quant = deepseek41_quant.enabled(self.config)
      if ds41_quant:
        inputs = deepseek41_quant.fp8_qdq(inputs)
      with jax.named_scope("wi_0"):
        layer_w0 = self.get_einsum(rhs_mesh_axes=self.wi_kernel_axes, einsum_name=WI_0)(
            "BSM,EMH -> BSEH", inputs, w0_kernel, precision=matmul_precision
        )
        if self.config.mlp_bias:
          layer_w0 = layer_w0 + w0_bias[None, None, :, :]
        if self.config.activations_in_float32:
          layer_w0 = layer_w0.astype(jnp.float32)
        layer_w0 = adc.checkpoint_name(adc.checkpoint_name(layer_w0, "mlpwi_0"), "moe_mlpwi_0")
      with jax.named_scope("wi_1"):
        layer_w1 = self.get_einsum(rhs_mesh_axes=self.wi_kernel_axes, einsum_name=WI_1)(
            "BSM,EMH -> BSEH", inputs, w1_kernel, precision=matmul_precision
        )
        if self.config.mlp_bias:
          layer_w1 = layer_w1 + w1_bias[None, None, :, :]
        if self.config.activations_in_float32:
          layer_w1 = layer_w1.astype(jnp.float32)
        layer_w1 = adc.checkpoint_name(adc.checkpoint_name(layer_w1, "mlpwi_1"), "moe_mlpwi_1")
      layer_multiply = self.apply_ffn_activation(layer_w0, layer_w1)
      if ds41_quant:
        layer_multiply = layer_multiply.astype(jnp.float32) * weights.astype(jnp.float32)[..., None]
        layer_multiply = deepseek41_quant.fp8_qdq(layer_multiply).astype(self.dtype)
        weights = (weights != 0).astype(weights.dtype)

      with jax.named_scope("wo"):
        intermediate_layer = self.get_einsum(rhs_mesh_axes=self.wo_kernel_axes, einsum_name=WO)(
            "BSEH,EHM -> BSEM",
            layer_multiply,
            wo_kernel,
            precision=matmul_precision,
        )
        if self.config.mlp_bias:
          intermediate_layer = intermediate_layer + wo_bias[None, None, :, :]
        if self.config.activations_in_float32:
          intermediate_layer = intermediate_layer.astype(jnp.float32)
        intermediate_layer = adc.checkpoint_name(adc.checkpoint_name(intermediate_layer, "mlpwo"), "moe_mlpwo")
      with jax.named_scope("weight_sum"):
        if is_llama4_decoder_layer:
          weights = self.reshape_and_update_weights(
              jnp.ones_like(top_k_weights),
              top_k_indices,
              safe_updates=has_invalid_slots,
          )
        if self.config.float32_weight_sum:
          intermediate_layer = intermediate_layer.astype(jnp.float32)
          weights = weights.astype(jnp.float32)
        # cast to f32 for sum up in einsum op
        output = jnp.einsum(
            "BSEM,BSE -> BSM",
            intermediate_layer,
            weights,
            precision=matmul_precision,
        ).astype(self.dtype)
      if bool(getattr(self.config, "log_moe_dropped_frac", False)):
        self.sow(nnx.Intermediate, "moe_dropped_frac", jnp.zeros((1,), dtype=jnp.float32))
      return output, lb_loss, bias_updates

  def fused_moe_matmul(
      self,
      inputs,
      gate_logits,
      wo_kernel,
      w0_kernel=None,
      w1_kernel=None,
      fused_kernel=None,
      forced_routed_experts=None,
      native_w1_scale=None,
      native_w2_scale=None,
      w0_bias=None,
      w1_bias=None,
      wo_bias=None,
      token_mask=None,
  ) -> tuple[jax.Array, None, None]:
    """Fused MoE via tpu_inference fused_moe_func (vllm_rpa path only).

    fused_moe_func handles routing, GMM, and weighted combination internally.
    It does not compute lb_loss or bias_updates (inference-only). Expert biases
    (`w0_bias`, `w1_bias`, `wo_bias`, e.g. GPT-OSS) are applied by the kernel.
    """
    if forced_routed_experts is not None:
      raise NotImplementedError("Forced routing via forced_routed_experts is not supported with" " fused_moe_matmul.")
    if token_mask is not None:
      raise NotImplementedError("token_mask is not supported with fused_moe_matmul.")
    try:
      # pylint: disable=import-outside-toplevel
      # pytype: disable=import-error
      from tpu_inference.layers.common.fused_moe_gmm import fused_moe_func
      from tpu_inference import envs as tpu_inference_envs
    except ImportError as e:
      raise ImportError("fused_moe_matmul requires the tpu-inference package.") from e

    # Reshape 3D [B, S, D] -> 2D [T, D] (fused_moe_func expects 2D input)
    batch_size, seq_len, emb_dim = inputs.shape
    hidden_states = jnp.reshape(inputs, (batch_size * seq_len, emb_dim))
    gating_output = jnp.reshape(gate_logits, (batch_size * seq_len, self.num_experts))

    if self.config.return_routed_experts:
      _, top_k_indices = jax.lax.top_k(gating_output, self.num_experts_per_tok)
      self.selected_experts = nnx.Intermediate(top_k_indices)

    # Concatenate gate and up projections: [E, D, H] + [E, D, H] -> [E, D, 2H]
    # fused_moe_func splits this internally: gate=w1[..., :H], up=w1[..., H:]
    if fused_kernel is None:
      fused_kernel = jnp.concatenate([w0_kernel, w1_kernel], axis=-1)

    # Use expert parallelism if the expert axis has size > 1
    use_ep = self.get_expert_parallelism_size() > 1

    # The kernel takes the biases as [E, 1, N], the gate/up one in the layout it reads the fused kernel in.
    fused_w1_bias = None
    if w0_bias is not None and w1_bias is not None:
      fused_w1_bias = fuse_moe_biases_for_kernel(
          w0_bias, w1_bias, fused_kernel.shape[-1], self._moe_mlp_num_shards(), per_shard_layout=not use_ep
      )
    fused_w2_bias = None if wo_bias is None else wo_bias.astype(jnp.float32)[:, None, :]

    # Map MaxText config fields to fused_moe_func args
    activation = fused_moe_activation(self.config)  # e.g. "silu"
    scoring_fn = self.config.routed_score_func if self.config.routed_score_func else "softmax"

    # Check if the model architecture intrinsically renormalizes weights
    renormalize = self.config.norm_topk_prob or (
        self.config.decoder_block not in (ctypes.DecoderBlockType.LLAMA4, ctypes.DecoderBlockType.GEMMA4)
    )

    if native_w1_scale is not None and native_w2_scale is not None:
      # Checkpoint-native FP8: kernels are already raw FP8, scales already in
      # gmm_v2's rhs_scale layout (see prepare_fused_gmm_scale) -- no requantize.
      quantized_w1, quantized_w2 = fused_kernel, wo_kernel
      w1_scale, w2_scale = native_w1_scale, native_w2_scale
    else:
      # The fused kernel quantizes for itself: expert weights go in pre-quantized with
      # per-block scales (when the qwix rule covers the grouped matmul) and the kernel
      # quantizes the activations in-kernel, accumulating in f32. The call runs outside
      # qwix's interception: qwix only guards pallas_call, while the kernel is launched
      # through pl.kernel, so under a QtProvider its tiled matmuls would otherwise be
      # fake-quantized into fp8 x fp8 with a bf16 accumulator, which Mosaic rejects.
      rule = quantizations.get_fused_moe_rule()
      quantized_w1, w1_scale = quantizations.quantize_weight_for_fused_moe(fused_kernel, rule)
      quantized_w2, w2_scale = quantizations.quantize_weight_for_fused_moe(wo_kernel, rule)
    # fused_moe_quantize_lhs=False: the experts keep unquantized activations (W8A16 / W4A16).
    # Otherwise serve_fp8_weight with a fixed act_quantization_calibration_method: the experts use
    # the same static activation scale as the dense layers ({} keeps the kernel's dynamic scale).
    lhs_scale_kwargs = fused_moe_lhs_scale_kwargs(getattr(self, "quant", None), fused_moe_func, self.config)
    fused_moe = quantizations.without_qwix_interception(fused_moe_func)

    output_2d = fused_moe(
        hidden_states=hidden_states,
        w1=quantized_w1,
        w2=quantized_w2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=fused_w1_bias,
        w2_bias=fused_w2_bias,
        gating_output=gating_output,
        topk=self.num_experts_per_tok,
        renormalize=renormalize,
        mesh=self.mesh,
        use_ep=use_ep,
        activation=activation,
        scoring_fn=scoring_fn,
        **lhs_scale_kwargs,
        # Forward the same environment-backed kernel knobs that tpu-inference passes on its
        # own serving path (tpu_inference/layers/common/moe.py). Without these, env vars such
        # as ONEHOT_MOE_PERMUTE_THRESHOLD and VLLM_MOE_CHUNK_SIZE are silently ignored when a
        # MaxText model is served through vLLM, so the two paths run the same kernel with
        # different configurations. In particular, ONEHOT_MOE_PERMUTE_THRESHOLD selects the
        # one-hot permute path instead of the SparseCore ragged_gather_reduce kernel, which
        # is what makes expert parallelism usable on TPU generations whose SparseCore has
        # fewer SIMD lanes than the kernel requires (e.g. v5p).
        enable_rs_kernel=tpu_inference_envs.ENABLE_RS_KERNEL,
        use_gmm_fused_rs_kernel=tpu_inference_envs.USE_GMM_FUSED_RS_KERNEL,
        onehot_moe_permute_threshold=tpu_inference_envs.ONEHOT_MOE_PERMUTE_THRESHOLD,
        moe_chunk_size=tpu_inference_envs.VLLM_MOE_CHUNK_SIZE,
        scatter_results=(
            self.mesh is not None
            and (
                self.mesh.shape.get("data", 1)
                * self.mesh.shape.get("attn_dp", 1)
                * self.mesh.shape.get("attn_dp_expert", 1)
            )
            > 1
        ),
    )

    # Reshape output 2D [T, D] -> 3D [B, S, D]
    output = jnp.reshape(output_2d, (batch_size, seq_len, emb_dim))
    return output, None, None

  def retrieve_quantized_weight(
      self,
      inputs,
      gate_logits,
      pre_bias_logits,
      w0_kernel,
      w1_kernel,
      wo_kernel,
      w0_bias,
      w1_bias,
      wo_bias,
  ) -> tuple[aqt.QTensor, aqt.QTensor, aqt.QTensor]:
    """Retrieve quantized weights."""
    # This is called only during tracing. This is to invoke creation of
    # quantized tensor inside AqtEinsum.  After jit, this will become no-op and
    # will not affect performance.
    _ = self.dense_matmul(
        inputs,
        gate_logits,
        pre_bias_logits,
        w0_kernel,
        w1_kernel,
        wo_kernel,
        w0_bias,
        w1_bias,
        wo_bias,
    )

    w0_kernel = self.variables["aqt"]["AqtEinsum_0"]["AqtDotGeneral_0"]["qrhs"]["frozen"]
    w1_kernel = self.variables["aqt"]["AqtEinsum_1"]["AqtDotGeneral_0"]["qrhs"]["frozen"]
    wo_kernel = self.variables["aqt"]["AqtEinsum_2"]["AqtDotGeneral_0"]["qrhs"]["frozen"]

    w0_kernel = max_utils.unbox_logicallypartioned(w0_kernel)
    w1_kernel = max_utils.unbox_logicallypartioned(w1_kernel)
    wo_kernel = max_utils.unbox_logicallypartioned(wo_kernel)
    return w0_kernel, w1_kernel, wo_kernel

  def _te_moe_block(
      self,
      inputs: jax.Array,
      gate_kernel: jax.Array,
      wi_kernel: jax.Array,
      wo_kernel: jax.Array,
      w0_bias: jax.Array | None,
      w1_bias: jax.Array | None,
      wo_bias: jax.Array | None,
      routing_indices: jax.Array | None = None,
      routing_weights: jax.Array | None = None,
      out_sharding: NamedSharding | None = None,
  ) -> tuple[jax.Array, Optional[jax.Array], Optional[jax.Array]]:
    """Run TransformerEngine's fused EP MoEBlock using MaxText-owned params."""
    try:
      from transformer_engine.jax import moe as te_moe  # pylint: disable=import-outside-toplevel
      from transformer_engine.jax.sharding import MeshResource  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
      raise ImportError(
          "te_moe_block=True requires TransformerEngine JAX MoE support. "
          "Please upgrade to the latest version of TransformerEngine."
      ) from exc

    if not self.config.te_gmm_quantization:
      raise ValueError("te_moe_block=True requires te_gmm_quantization (te_no_quant or te_mxfp8).")
    if self.wi_scale is not None or self.wo_scale is not None:
      # The TE branch of __call__ passes the raw expert weights, so stored FP8 weights would be used unscaled.
      raise ValueError(
          "te_moe_block=True does not support FP8 expert weights with separate scales (wi_scale/wo_scale); "
          "the TE MoE block would use them unscaled."
      )
    get_moe_block_quantizer_sets = quantizations.TransformerEngineQuantization.get_moe_block_quantizer_sets
    if self.is_hash_routing and (routing_indices is None or routing_weights is None):
      raise ValueError("TE MoE hash routing requires precomputed routing indices and weights.")

    expert_bias = jnp.asarray(self.gate.bias[...], jnp.float32) if self.use_gate_bias else None

    fsdp_size = self.mesh.shape.get("fsdp", 1)
    ep_size = self.mesh.shape.get(self._expert_parallelism_name, 1)
    if ep_size > 1 and max_utils.is_te_moe_compile_only():
      raise NotImplementedError(
          "Compile-only TE MoE AoT needs enable_batch_split=True: the monolithic te_moe.moe sizes its NCCL EP "
          "handle buffers from a live EP group at trace time."
      )
    if max_utils._te_moe_bootstrap_signature is not None:  # pylint: disable=protected-access
      dp_ep_size = self.mesh.shape.get("data", 1) * fsdp_size * ep_size
      if dp_ep_size > 0 and inputs.shape[0] % dp_ep_size == 0:
        actual_tokens_per_rank = (inputs.shape[0] // dp_ep_size) * inputs.shape[1]
        bootstrapped_max_tpr = max_utils.get_te_moe_max_tokens_per_rank()
        if actual_tokens_per_rank > bootstrapped_max_tpr:
          hint = (
              " (TE EP was bootstrapped for halved batch-split microbatches, but batch-split fell back to "
              "the regular scan at trace time; inspect the batch-split fallback warning or set "
              "enable_batch_split=False.)"
              if max_utils.is_te_moe_bootstrapped_for_batch_split()
              else ""
          )
          raise ValueError(
              f"Monolithic te_moe.moe requires max_tokens_per_rank={actual_tokens_per_rank}, which exceeds "
              f"the bootstrapped TE EP bound ({bootstrapped_max_tpr}){hint}"
          )
    if self.config.custom_mesh_and_rule == ctypes.CustomRule.EXPERT_ON_FSDP_EP:
      if self._expert_parallelism_name != "expert":
        raise ValueError("TE expert FSDP sharding currently requires the standard expert mesh axis.")
      if self.num_experts % (ep_size * fsdp_size) != 0:
        raise ValueError(f"num_experts={self.num_experts} must be divisible by EP x FSDP={ep_size * fsdp_size}.")
    if self.num_experts % ep_size != 0:
      raise ValueError(f"num_experts={self.num_experts} must be divisible by EP size={ep_size}.")

    fc1_quantizer_set, fc2_quantizer_set = get_moe_block_quantizer_sets(
        self.config.te_gmm_quantization,
        # Dispatch buffers have one group per (fsdp, ep, local_expert),
        # while model weights retain their global expert-group descriptor.
        # TE owns either the BF16 gather or the opt-in quantized gather.
        n_token_groups=self.mesh.shape.get("data", 1) * fsdp_size * self.num_experts,
        n_expert_groups=self.num_experts,
    )

    checkpoint_kwargs = _get_te_moe_checkpoint_kwargs(te_moe.moe)
    cudnn_gmm_fusion_kwargs = _get_te_moe_cudnn_gmm_fusion_kwargs(self.config.te_moe_disable_cudnn_gmm_fusion)
    weight_layout_kwargs = _get_te_moe_weight_layout_kwargs(te_moe.moe)

    # Older TE versions take the router arguments directly and do not return expert counts.
    supports_router_info = hasattr(te_moe, "RouterComputationInfo")
    if (
        self.config.te_moe_block
        and self.config.use_random_routing
        and (not supports_router_info or not hasattr(te_moe, "RoutingMapInfo"))
    ):
      raise ImportError("Fixed random routing requires TransformerEngine with moe.RoutingMapInfo support.")
    if not supports_router_info:
      if self.is_hash_routing:
        raise ImportError(
            "te_moe_block=True with hash routing requires TransformerEngine with "
            "moe.RoutingMapInfo support. Please upgrade TransformerEngine."
        )
      if self.should_update_load_balance():
        raise ImportError(
            "te_moe_block=True with routed_bias_update_rate > 0 requires TransformerEngine with "
            "MoE expert-count support. Please upgrade TransformerEngine."
        )
    elif self.config.te_moe_block and self.config.use_random_routing:
      gate_dtype = jnp.float32 if self.config.float32_gate_logits else self.config.dtype
      gate_logits, pre_bias_logits = self.gate(inputs.astype(gate_dtype), routing_key=self.fixed_routing_key[...])
      routing_weights, routing_indices = self.get_topk(gate_logits, pre_bias_logits)

    def _build_router_kwargs(g_k, e_b, r_idx, r_w):
      if not supports_router_info:
        return {
            "gate_kernel": g_k,
            "num_experts_per_tok": self.num_experts_per_tok,
            "expert_bias": e_b,
            "score_function": self.config.routed_score_func or "softmax",
            "use_pre_softmax": False,
            "num_groups": None if self.config.n_routing_groups <= 0 else self.config.n_routing_groups,
            "group_topk": None if self.config.topk_routing_group <= 0 else self.config.topk_routing_group,
            "scaling_factor": self.config.routed_scaling_factor,
            "aux_loss_coeff": self.config.load_balance_loss_weight,
            "gate_kernel_axes": self.kernel_axes,
        }
      if (self.config.te_moe_block and self.config.use_random_routing) or self.is_hash_routing:
        return {
            "router_info": te_moe.RoutingMapInfo(routing_indices=r_idx, routing_weights=r_w),
            "collect_expert_counts": False,
        }
      return {
          "router_info": te_moe.RouterComputationInfo(
              gate_kernel=g_k,
              num_experts_per_tok=self.num_experts_per_tok,
              expert_bias=e_b,
              score_function=self.config.routed_score_func or "softmax",
              use_pre_softmax=False,
              num_groups=None if self.config.n_routing_groups <= 0 else self.config.n_routing_groups,
              group_topk=None if self.config.topk_routing_group <= 0 else self.config.topk_routing_group,
              scaling_factor=self.config.routed_scaling_factor,
              aux_loss_coeff=self.config.load_balance_loss_weight,
              gate_kernel_axes=self.kernel_axes,
          ),
          "collect_expert_counts": self.should_update_load_balance(),
      }

    dispatch_kwargs: dict[str, Any] = {}
    if (
        "dispatch_quantizer" in inspect.signature(te_moe.moe).parameters
        and self.config.te_gmm_quantization == "te_mxfp8"
        and inputs.shape[-1] % 512 == 0
    ):
      from transformer_engine.jax import cpp_extensions as tex  # pylint: disable=import-outside-toplevel
      from transformer_engine.jax.quantize import QuantizerFactory, ScalingMode  # pylint: disable=import-outside-toplevel

      if hasattr(tex, "grouped_requantize"):
        dispatch_kwargs["dispatch_quantizer"] = QuantizerFactory.create_set(
            scaling_mode=ScalingMode.MXFP8_1D_SCALING,
            fwd_dtype=jnp.float8_e4m3fn,
            bwd_dtype=jnp.float8_e4m3fn,
            is_2x2x=False,
        ).x

    explicit_axes = (
        tuple(
            name
            for name, ax_type in zip(getattr(self.mesh, "axis_names", ()), getattr(self.mesh, "axis_types", ()))
            if ax_type == jax.sharding.AxisType.Explicit
        )
        if getattr(self.config, "shard_mode", None) == ctypes.ShardMode.EXPLICIT
        else ()
    )
    te_mesh_resource = MeshResource(dp_resource="data", fsdp_resource="fsdp", ep_resource=self._expert_parallelism_name)
    recv_capacity_per_rank = max_utils.get_te_moe_recv_capacity_per_rank()
    te_common_kwargs = {
        "num_experts": self.num_experts,
        "activation_type": self.config.mlp_activations[0],
        "apply_topk_weights_early": True,
        "quantizer_sets": (fc1_quantizer_set, fc2_quantizer_set),
        "mesh_resource": te_mesh_resource,
        "input_axes": ("activation_batch", "activation_norm_length", None),
        "wi_kernel_axes": self.wi_kernel_axes,
        "wo_kernel_axes": self.wo_kernel_axes,
        "dtype": self.dtype,
        "recv_capacity_per_rank": recv_capacity_per_rank,
        "quant_before_fsdp_ag": self.config.te_moe_quantize_before_fsdp_all_gather,
        **cudnn_gmm_fusion_kwargs,
        **weight_layout_kwargs,
        **checkpoint_kwargs,
        **dispatch_kwargs,
    }
    if explicit_axes:
      ep_axes_t = (
          (self._expert_parallelism_name,)
          if isinstance(self._expert_parallelism_name, str)
          else tuple(self._expert_parallelism_name)
      )
      outer_axes_t = tuple(ax for ax in ("data", "fsdp") if ax in self.mesh.shape and ax not in ep_axes_t)
      active_batch = tuple(ax for ax in (*outer_axes_t, *ep_axes_t) if self.mesh.shape.get(ax, 1) > 1)
      batch_axis_spec = active_batch if len(active_batch) > 1 else (active_batch[0] if active_batch else None)
      y_sh = out_sharding if out_sharding is not None else jax.typeof(inputs).sharding
      rep_sh = NamedSharding(self.mesh, P())
      tot_sh = NamedSharding(self.mesh, P(batch_axis_spec, None))
      te_out_sh = (y_sh, rep_sh, tot_sh, rep_sh) if supports_router_info else (y_sh, rep_sh, tot_sh)

      def _run_te_moe_explicit(x_in, g_k, wi_in, wo_in, w0_b, w1_b, wo_b, e_b, r_idx, r_w):
        return tuple(
            te_moe.moe(
                x_in,
                wi=wi_in,
                wo=wo_in,
                wi_0_bias=w0_b,
                wi_1_bias=w1_b,
                wo_bias=wo_b,
                **_build_router_kwargs(g_k, e_b, r_idx, r_w),
                **te_common_kwargs,
            )
        )

      # pylint: disable-next=too-many-function-args
      te_moe_outputs = jax.sharding.auto_axes(_run_te_moe_explicit, out_sharding=te_out_sh, axes=explicit_axes)(
          inputs,
          gate_kernel,
          wi_kernel,
          wo_kernel,
          w0_bias,
          w1_bias,
          wo_bias,
          expert_bias,
          routing_indices,
          routing_weights,
      )
    else:
      # Pass the weights by keyword: the older interface has gate_kernel in the second positional slot.
      te_moe_outputs = te_moe.moe(
          inputs,
          wi=wi_kernel,
          wo=wo_kernel,
          wi_0_bias=w0_bias,
          wi_1_bias=w1_bias,
          wo_bias=wo_bias,
          **_build_router_kwargs(gate_kernel, expert_bias, routing_indices, routing_weights),
          **te_common_kwargs,
      )
    if supports_router_info:
      output, lb_loss, total_recv_tokens, expert_counts = te_moe_outputs
    else:
      output, lb_loss, total_recv_tokens = te_moe_outputs
      expert_counts = None
    output = output.astype(self.dtype)
    if lb_loss is not None:
      lb_loss = lb_loss.astype(self.dtype)
    if out_sharding is not None:
      if explicit_axes:
        output = jax.sharding.reshard(output, out_sharding)
      else:
        output = jax.lax.with_sharding_constraint(output, out_sharding)
    bias_updates = None
    if self.should_update_load_balance():
      bias_updates = load_balance_updates_from_counts(
          expert_counts, self.num_experts, self.config.routed_bias_update_rate
      )
    return (
        output,
        lb_loss,
        (
            total_recv_tokens,
            jnp.asarray(recv_capacity_per_rank, dtype=jnp.int32),
            bias_updates,
        ),
    )

  def _fp8_hoisted_absmax(self, wi_half_width: int | None):
    """(w0, w1, wo) absmax attached by the decoder's layer scan (`moe_fp8_fake_quant_hoist`), else (None, None, None)."""
    hoisted = getattr(self, FP8_HOISTED_ABSMAX_ATTR, None)
    if hoisted is None:
      return None, None, None
    absmax = hoisted.get_value()
    if fp8_fake_quant_hoist_mode(self.config) in FP8_GATHER_MODES:
      # Pin the gathered-scale layout here at first use inside the layer as well as on the stack so XLA keeps it
      # replicated across FSDP instead of re-gathering the f32 wo scale on every scan step.
      absmax = {k: self._maybe_shard_with_pspec(v, self._fp8_gathered_scale_pspec(k)) for k, v in absmax.items()}
    if "wi" in absmax:
      if wi_half_width is None:
        return absmax["wi"], None, absmax["wo"]
      return absmax["wi"][..., :wi_half_width], absmax["wi"][..., wi_half_width:], absmax["wo"]
    return absmax["wi_0"], absmax["wi_1"], absmax["wo"]

  def _fp8_gathered_scale_pspec(self, weight_name: str) -> P:
    """Layout of one layer's (E, 1, C) fp8 scale for `weight_name` next to its FSDP-gathered weight.

    Mirrors the gathered weight pspecs of `sparse_matmul` (FSDP and co-sharded axes removed).
    """
    if weight_name != "wo":
      logical = ("exp", None, "mlp_no_fsdp")
    elif self.wo_kernel_axes == ("exp", "mlp_moe_out", "embed_moe_out"):
      logical = self.wo_kernel_axes
    else:
      logical = ("exp", "mlp_no_fsdp", None)
    pspec = quantizations.pspec3(remove_fsdp_from_partition_spec(self._logical_to_mesh_axes(logical)))
    return P(pspec[0], None, pspec[2])

  def __call__(
      self,
      inputs: jax.Array,
      input_ids: jax.Array | None = None,
      gate_inputs: jax.Array | None = None,
      out_sharding: NamedSharding | None = None,
      forced_routed_experts: jax.Array | None = None,
      token_mask: jax.Array | None = None,
      moe_qwag_weight_amax: tuple[jax.Array, jax.Array, jax.Array] | None = None,
      model_mode: str | None = None,
      image_mask: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Executes the routed MoE block.

    Args:
      inputs: The input activations.
      input_ids: Optional token IDs corresponding to the inputs, used strictly for Hash Routing
        in DeepSeek V4's early MoE layers. If None, routing relies purely on `gate_inputs` or `inputs`.
      gate_inputs: Optional alternate inputs to feed into the routing gate.
      out_sharding: Optional sharding specification for the output.
      forced_routed_experts: Optional (batch, sequence, num_experts_per_tok) expert ids replayed instead of
        the router's choice; -1 marks an unused slot.
      token_mask: Optional (batch, sequence) bool, True for real tokens. Padded tokens (e.g. the all-zero rows
        of `elastic_global_batch_size_mode='constant_padded'`) are kept out of routing, expert capacity, the
        load-balance loss and the routed-bias update, and get a zero output; real tokens are computed exactly
        as without the mask. Not supported with `te_moe_block` or the fused inference MoE kernel.
      moe_qwag_weight_amax: Optional precomputed (wi_0, wi_1, wo) amax for dynamic QWAG; computed here if None.
      model_mode: One of the `common_types.MODEL_MODE_*` values, if the caller knows it. Only
        `moe_fold_expert_scale_into_wo` reads it: the fold applies only for MODEL_MODE_TRAIN.
      image_mask: Optional boolean mask selecting `bias_vl` instead of `bias` on image tokens.

    Returns:
      A tuple containing the MoE output, the load balance loss (if applicable),
      and any routed bias updates.
    """
    bs_trace = batch_split_auto.active_trace()
    if bs_trace is not None:  # Only while enable_batch_split traces a layer; never on the regular path.
      return bs_trace.boundary(
          self,
          {
              "inputs": inputs,
              "input_ids": input_ids,
              "gate_inputs": gate_inputs,
              "out_sharding": out_sharding,
              "forced_routed_experts": forced_routed_experts,
              "token_mask": token_mask,
              "moe_qwag_weight_amax": moe_qwag_weight_amax,
              "model_mode": model_mode,
              "image_mask": image_mask,
          },
      )
    cfg = self.config
    fold_expert_scale = model_mode == ctypes.MODEL_MODE_TRAIN and self._fold_expert_scale_into_wo()
    if cfg.te_moe_block and gate_inputs is not None:
      raise ValueError("te_moe_block=True does not support separate gate_inputs.")
    if cfg.te_moe_block and cfg.use_random_routing and forced_routed_experts is not None:
      raise ValueError("Fixed random routing does not support forced expert indices.")
    if gate_inputs is None and self.moe_router_input_dim != self.moe_expert_input_dim:
      raise ValueError(
          f"moe_router_input_dim={self.moe_router_input_dim} differs from the expert input dim"
          f" {self.moe_expert_input_dim}, so the router input must be passed as `gate_inputs`."
      )
    if cfg.te_moe_block and image_mask is not None:
      raise ValueError("te_moe_block=True does not support multimodal image_mask.")
    if self.is_hash_routing and image_mask is not None:
      raise ValueError("is_hash_routing=True does not support multimodal image_mask.")
    if cfg.te_moe_block and quantizations.in_serve_mode(self.quant):
      raise ValueError("te_moe_block=True does not support serve-mode quantized weights.")
    if cfg.te_moe_block and token_mask is not None:
      raise ValueError("te_moe_block=True does not support token_mask (TransformerEngine routes every token).")

    gate_dtype = _resolve_gate_logit_dtype(self.dtype, cfg.float32_gate_logits)
    routing_inputs = (inputs if gate_inputs is None else gate_inputs).astype(gate_dtype)
    inputs = inputs.astype(cfg.dtype)

    if cfg.te_moe_block:
      routing_indices = None
      routing_weights = None
      if self.is_hash_routing:
        gate_logits, pre_bias_logits = self.gate(routing_inputs)
        routing_weights, routing_indices = self.get_topk(
            gate_logits,
            pre_bias_logits,
            self.rngs,
            input_ids=input_ids,
        )
      gate_kernel = jnp.asarray(self.gate.kernel[...], self.dtype)
      wi_kernel = jnp.asarray(self.wi[...], self.dtype)
      wo_kernel = jnp.asarray(self.wo[...], self.dtype)
      if self.per_expert_scale is not None:
        wo_kernel = wo_kernel * jnp.asarray(self.per_expert_scale[...], self.dtype)[:, None, None]
      if cfg.mlp_bias:
        w0_bias = jnp.asarray(self.wi_0_bias[...], self.dtype)
        w1_bias = jnp.asarray(self.wi_1_bias[...], self.dtype)
        wo_bias = jnp.asarray(self.wo_bias[...], self.dtype)
      else:
        w0_bias, w1_bias, wo_bias = None, None, None
      return self._te_moe_block(
          inputs,
          gate_kernel,
          wi_kernel,
          wo_kernel,
          w0_bias,
          w1_bias,
          wo_bias,
          routing_indices=routing_indices,
          routing_weights=routing_weights,
          out_sharding=out_sharding,
      )

    gate_logits, pre_bias_logits = (
        self.gate(routing_inputs, image_mask=image_mask) if image_mask is not None else self.gate(routing_inputs)
    )

    is_fused_moe_path = cfg.attention in ("vllm_rpa", "vllm_batched_rpa") and not self.is_hash_routing
    if is_fused_moe_path and image_mask is not None:
      raise ValueError("vllm_rpa fused_moe_matmul does not support multimodal image_mask.")

    native_gmm = (
        isinstance(self.quant, quantizations.ServeFp8WeightQuantization)
        and cfg.sparse_matmul
        and cfg.use_gmm_v2
        and not is_fused_moe_path
    )
    is_kernel_quantized = (
        isinstance(self.quant, quantizations.ServeFp8WeightQuantization)
        or (cfg and (cfg.fp8_moe or ctypes.moe_dtype_is(cfg, "moe_quant_dtype", "fp4")))
    ) and is_fused_moe_path

    def _maybe_native_gmm_weight(kernel, scale):
      """Non-fused (gmm_v2) path: a qpl.QArray wrapping kernel+scale when
      native_gmm applies, else the plain dequantized kernel."""
      if native_gmm and ctypes.is_fp8_dtype(kernel.dtype) and scale is not None:
        scheme, channel_axis = quantizations.infer_scale_granularity(scale.shape[1:])
        if scheme == "per_tensor":
          per_expert_scale = jnp.max(scale.reshape(scale.shape[0], -1), axis=1).reshape(-1, 1, 1)
          return qpl.QArray(qvalue=kernel, scale=per_expert_scale)
        elif scheme == "per_channel" and channel_axis == 1:
          # gmm_v2 only natively broadcasts per-output-channel (N-axis) scales.
          per_channel_scale = scale.reshape(scale.shape[0], 1, -1)
          return qpl.QArray(qvalue=kernel, scale=per_channel_scale)
      if getattr(cfg, "moe_use_fused_gmm3d", False) and scale is None and ctypes.is_fp8_dtype(kernel.dtype):
        return kernel
      return linears.dequantize_weight(kernel, scale, self.dtype)

    def _maybe_native_fused_weight(kernel, scale):
      """Fused (tpu_inference) path: returns (kernel, native_scale). Native
      (is_kernel_quantized, quantized kernel, scale present): kernel stays raw
      FP8/FP4, scale is expanded to gmm_v2's rhs_scale layout. Otherwise:
      kernel is dequantized and native_scale is None."""
      if is_kernel_quantized and ctypes.is_quantized_weight_dtype(kernel.dtype) and scale is not None:
        return kernel, quantizations.prepare_fused_gmm_scale(scale, kernel.shape)
      return linears.dequantize_weight(kernel, scale, self.dtype), None

    wo_scale = self.wo_scale[...] if self.wo_scale is not None else None
    moe_intermediate_dim = (
        cfg.padded_base_moe_mlp_dim if cfg.padded_base_moe_mlp_dim is not None else self.intermediate_dim
    )
    if quantizations.in_serve_mode(self.quant):
      wo_raw = jnp.zeros((self.num_experts, moe_intermediate_dim, self.moe_expert_input_dim), dtype=self.dtype)
    else:
      wo_raw = self.wo[...]
    if is_fused_moe_path:
      wo_kernel, wo_native_scale = _maybe_native_fused_weight(wo_raw, wo_scale)
    elif fold_expert_scale:
      # Scale the sharded f32 weight (~1 expert per device under shard_exp_on_fsdp) before the cast, instead of a
      # per-token gather of the scale in get_topk.
      wo = wo_raw
      scale = self.per_expert_scale[...].astype(wo.dtype)
      if cfg.shard_mode == ShardMode.EXPLICIT:
        # Explicit mode does not reshard a broadcast operand. The scale is sharded on "exp", but wo's expert dim
        # may be on other mesh axes (shard_exp_on_fsdp puts it on fsdp), so replicate the scale. Matching wo's
        # `reduced` axes also covers a wo all-gathered by fsdp_prefetch, which the gate excludes today.
        scale = jax.sharding.reshard(scale, NamedSharding(self.mesh, P(None, reduced=_reduced_axes(wo))))
      wo = wo * scale[:, None, None]
      wo_kernel, wo_native_scale = _maybe_native_gmm_weight(wo, None), None
    else:
      wo_kernel, wo_native_scale = _maybe_native_gmm_weight(wo_raw, wo_scale), None

    fused_kernel = None
    w0_kernel = None
    w1_kernel = None
    wi_native_scale = None
    if cfg.prefuse_moe_weights and is_fused_moe_path:
      wi_scale = self.wi_scale[...] if self.wi_scale is not None else None
      fused_kernel, wi_native_scale = _maybe_native_fused_weight(self.wi[...], wi_scale)
    elif cfg.prefuse_moe_weights:
      if cfg.moe_unsliced_prefused_wi and (
          quantizations.in_serve_mode(self.quant) or self.wi_0_sparsity_module is not None
      ):
        raise ValueError(
            "moe_unsliced_prefused_wi=True is not supported with serve-mode quantization or weight sparsity."
        )
      if quantizations.in_serve_mode(self.quant):
        w0_kernel = jnp.zeros((self.num_experts, self.moe_expert_input_dim, moe_intermediate_dim), dtype=self.dtype)
        w1_kernel = jnp.zeros((self.num_experts, self.moe_expert_input_dim, moe_intermediate_dim), dtype=self.dtype)
      else:
        wi_scale = self.wi_scale[...] if self.wi_scale is not None else None
        wi = quantizations.dequantize_weight(self.wi[...], wi_scale, self.dtype)
        if cfg.moe_unsliced_prefused_wi:
          # Keep the fused [E, emb, 2N] wi as a single operand: slicing it into w0 / w1
          # here and re-concatenating inside gmm_up (and the mirror in backward) costs
          # full-weight copies; gmm_up consumes the fused weight directly (w1 is None).
          w0_kernel = wi
        else:
          n = wi.shape[-1] // 2
          w0_kernel = wi[..., :n]
          w1_kernel = wi[..., n:]
    elif getattr(cfg, "moe_use_fused_gmm3d", False):
      # The flat fused gate weight [E * emb, 2 * mlp] goes to sparse_matmul whole as w0_kernel (w1_kernel is
      # None); the fused gate GMM consumes both halves in one pass.
      if is_fused_moe_path or not cfg.sparse_matmul or quantizations.in_serve_mode(self.quant):
        raise NotImplementedError("moe_use_fused_gmm3d only supports the sparse_matmul training path (not serve mode).")
      w0_kernel = _maybe_native_gmm_weight(self.wi[...], None)
      w1_kernel = None
    else:
      wi_0_scale = self.wi_0_scale[...] if self.wi_0_scale is not None else None
      wi_1_scale = self.wi_1_scale[...] if self.wi_1_scale is not None else None
      if quantizations.in_serve_mode(self.quant):
        wi_0_raw = jnp.zeros((self.num_experts, self.moe_expert_input_dim, moe_intermediate_dim), dtype=self.dtype)
        wi_1_raw = jnp.zeros((self.num_experts, self.moe_expert_input_dim, moe_intermediate_dim), dtype=self.dtype)
      else:
        wi_0_raw = self.wi_0[...]
        wi_1_raw = self.wi_1[...]
      if is_fused_moe_path:
        w0_kernel, w0_native_scale = _maybe_native_fused_weight(wi_0_raw, wi_0_scale)
        w1_kernel, w1_native_scale = _maybe_native_fused_weight(wi_1_raw, wi_1_scale)
        if w0_native_scale is not None and w1_native_scale is not None:
          wi_native_scale = jnp.concatenate([w0_native_scale, w1_native_scale], axis=-1)
      else:
        w0_kernel = _maybe_native_gmm_weight(wi_0_raw, wi_0_scale)
        w1_kernel = _maybe_native_gmm_weight(wi_1_raw, wi_1_scale)

    fp8_fake_quant_at_gather = None
    if cfg.fp8_moe_fake_quant and not is_fused_moe_path:
      # Axis 2 is the output dim of wi_0/wi_1 (mlp) and wo (embed). An fp8_moe rollout quantizes the
      # fused wi = [wi_0 | wi_1] per output channel, so rounding the halves separately is identical.
      w0_absmax, w1_absmax, wo_absmax = self._fp8_hoisted_absmax(None if w1_kernel is None else w0_kernel.shape[-1])
      if wo_absmax is not None and cfg.sparse_matmul and fp8_fake_quant_hoist_mode(cfg) in FP8_GATHER_MODES:
        fp8_fake_quant_at_gather = (w0_absmax, w1_absmax, wo_absmax)
      else:
        if getattr(cfg, "moe_fp8_native_fwd", False):
          raise ValueError(
              "moe_fp8_native_fwd=True needs the gather8 absmax that the decoder's layer scan attaches"
              " (stacked_fp8_fake_quant_absmax); this RoutedMoE call has none (unscanned layers, KV-cache decode,"
              " or a Qwix-intercepted call), so it would silently run fake QAT instead of the FP8 forward."
          )
        w0_kernel = quantizations.fake_quantize_weight_per_channel(w0_kernel, absmax=w0_absmax)
        if w1_kernel is not None:  # None when the fused wi travels whole as w0_kernel
          w1_kernel = quantizations.fake_quantize_weight_per_channel(w1_kernel, absmax=w1_absmax)
        wo_kernel = quantizations.fake_quantize_weight_per_channel(wo_kernel, absmax=wo_absmax)
    elif ctypes.moe_dtype_is(cfg, "moe_fake_quant_dtype", "fp4") and not is_fused_moe_path:
      moe_block_size = getattr(cfg, "moe_weight_block_size", None)
      fp4_kwargs = {"weight_dtype": jnp.float4_e2m1fn, "block_size": moe_block_size}
      w0_kernel = quantizations.fake_quantize_weight_per_channel(w0_kernel, **fp4_kwargs)
      if w1_kernel is not None:  # None when the fused wi travels whole as w0_kernel
        w1_kernel = quantizations.fake_quantize_weight_per_channel(w1_kernel, **fp4_kwargs)
      wo_kernel = quantizations.fake_quantize_weight_per_channel(wo_kernel, **fp4_kwargs)

    # For fused MoE path (inference only), if we have not fused expert
    # scales at init, we must apply them to wo_kernel here because
    # fused_moe_func doesn't support them. Other paths (dense/sparse
    # matmul) apply them to top_k_weights in get_topk, or to wo above
    # under moe_fold_expert_scale_into_wo.
    if is_fused_moe_path:
      if self.per_expert_scale is not None and not (cfg.model_call_mode == "inference" and cfg.fuse_expert_scales):
        if wo_native_scale is not None:
          # Fold into the companion scale -- wo_kernel is still raw FP8 here.
          per_expert = jnp.asarray(self.per_expert_scale[...], jnp.float32)[:, None, None, None]
          wo_native_scale = wo_native_scale * per_expert
        else:
          wo_kernel = wo_kernel * jnp.asarray(self.per_expert_scale[...], self.dtype)[:, None, None]

    # Weight-only N:M sparsity from a `WeightSparsityRule.rhs_sparsity_rule`.
    # `WeightSparsityProvider` only applies it to dot_general/einsum, so mask the
    # 3D expert kernels here, before the matmul path is chosen, along their
    # contracting (input) axis: axis 1 of [E, in, out].
    gmm_rule = (
        qpl.get_current_rule("gmm")
        if (
            getattr(cfg, "weight_sparsity_n", None)
            and getattr(cfg, "weight_sparsity_m", None)
            and not getattr(cfg, "quantization", "")
        )
        else None
    )
    rhs_sparsity_rule = getattr(gmm_rule, "rhs_sparsity_rule", None)
    if isinstance(rhs_sparsity_rule, sparsity_utils.NMSparsityRule):
      if cfg.moe_use_fused_gmm3d or cfg.moe_unsliced_prefused_wi or cfg.moe_flat_fsdp_weights:
        raise ValueError(
            "Weight-only N:M sparsity is not supported with moe_use_fused_gmm3d=True, "
            "moe_unsliced_prefused_wi=True, or moe_flat_fsdp_weights=True."
        )
      if fused_kernel is not None:
        fused_kernel = sparsity_utils.sparsify(fused_kernel, rhs_sparsity_rule, axis=1)
      if w0_kernel is not None:
        w0_kernel = sparsity_utils.sparsify(w0_kernel, rhs_sparsity_rule, axis=1)
      if w1_kernel is not None:
        w1_kernel = sparsity_utils.sparsify(w1_kernel, rhs_sparsity_rule, axis=1)
      if wo_kernel is not None:
        wo_kernel = sparsity_utils.sparsify(wo_kernel, rhs_sparsity_rule, axis=1)
    elif self.wi_0_sparsity_module is not None:
      _, w0_kernel = self.wi_0_sparsity_module(jnp.zeros_like(w0_kernel), w0_kernel)
      _, w1_kernel = self.wi_1_sparsity_module(jnp.zeros_like(w1_kernel), w1_kernel)
      _, wo_kernel = self.wo_sparsity_module(jnp.zeros_like(wo_kernel), wo_kernel)
    if getattr(gmm_rule, "fp8_qat", False):
      # FP8 QAT (`WeightSparsityRule.fp8_qat`): fake-quantize the (already N:M-masked) expert kernels per
      # (expert, output channel), i.e. over their input axis 1, and the token inputs per token. Note: the
      # intermediate SwiGLU/GeGLU activation entering `wo_kernel` inside sparse_matmul/dense_matmul stays in
      # activation precision (not fake-quantized here).
      rounding = getattr(gmm_rule, "fp8_qat_rounding", "convert")
      if fused_kernel is not None:
        fused_kernel = quantizations.fp8_e4m3_ste(fused_kernel, (1,), round_scale_bf16=True, rounding=rounding)
      if w0_kernel is not None:
        w0_kernel = quantizations.fp8_e4m3_ste(w0_kernel, (1,), round_scale_bf16=True, rounding=rounding)
      if w1_kernel is not None:
        w1_kernel = quantizations.fp8_e4m3_ste(w1_kernel, (1,), round_scale_bf16=True, rounding=rounding)
      if wo_kernel is not None:
        wo_kernel = quantizations.fp8_e4m3_ste(wo_kernel, (1,), round_scale_bf16=True, rounding=rounding)
      inputs = quantizations.fp8_e4m3_ste(inputs, (-1,), round_scale_bf16=False, rounding=rounding)
    if cfg.mlp_bias:
      w0_bias = jnp.asarray(self.wi_0_bias[...], self.dtype)
      w1_bias = jnp.asarray(self.wi_1_bias[...], self.dtype)
      wo_bias = jnp.asarray(self.wo_bias[...], self.dtype)
    else:
      w0_bias, w1_bias, wo_bias = None, None, None

    # vllm_rpa codepath uses fused_moe_func from tpu_inference for optimized inference.
    # The fused MoE kernel currently only supports standard Top-K routing with associated
    # weights. Hash routed layers bypass this kernel and fall back
    # to the sparse matmul implementation.
    if is_fused_moe_path:
      output, lb_loss, bias_updates = self.fused_moe_matmul(
          inputs,
          gate_logits,
          wo_kernel,
          w0_kernel=w0_kernel,
          w1_kernel=w1_kernel,
          fused_kernel=fused_kernel,
          forced_routed_experts=forced_routed_experts,
          native_w1_scale=wi_native_scale,
          native_w2_scale=wo_native_scale,
          w0_bias=w0_bias,
          w1_bias=w1_bias,
          wo_bias=wo_bias,
          token_mask=token_mask,
      )
    elif cfg.sparse_matmul:
      if quantizations.in_serve_mode(self.quant):
        w0_kernel, w1_kernel, wo_kernel = self.retrieve_quantized_weight(
            inputs,
            gate_logits,
            pre_bias_logits,
            w0_kernel,
            w1_kernel,
            wo_kernel,
            w0_bias,
            w1_bias,
            wo_bias,
        )
      output, lb_loss, bias_updates = self.sparse_matmul(
          inputs,
          gate_logits,
          pre_bias_logits,
          w0_kernel,
          w1_kernel,
          wo_kernel,
          w0_bias,
          w1_bias,
          wo_bias,
          input_ids=input_ids,
          forced_routed_experts=forced_routed_experts,
          token_mask=token_mask,
          moe_qwag_weight_amax=moe_qwag_weight_amax,
          fold_expert_scale=fold_expert_scale,
          image_mask=image_mask,
          fp8_fake_quant_at_gather=fp8_fake_quant_at_gather,
      )
    else:
      dense_matmul = self.dense_matmul if gmm_rule is None else quantizations.without_qwix_interception(self.dense_matmul)
      output, lb_loss, bias_updates = dense_matmul(
          inputs,
          gate_logits,
          pre_bias_logits,
          w0_kernel,
          w1_kernel,
          wo_kernel,
          w0_bias,
          w1_bias,
          wo_bias,
          input_ids=input_ids,
          forced_routed_experts=forced_routed_experts,
          token_mask=token_mask,
          image_mask=image_mask,
      )
    # Remat tag for the routed output after unpermute and the top-k combine (custom policy, moe_routed_output).
    # Saving it skips replaying the combine; with moe_sc_gather_reduce (weights applied before wo) also the wo matmul
    # and unpermute, which the weighted combine still needs for the routing-weight gradient. te_moe_block returns
    # above without it; config validation rejects moe_routed_output != remat there.
    output = adc.checkpoint_name(output, "moe_routed_output")
    return output, lb_loss, bias_updates

  # ---------------------------------------------------------------------------
  # Generalized Batch-Split primitives (used only when config.enable_batch_split)
  # ---------------------------------------------------------------------------

  def _batch_split_ep_core_id(self) -> int | None:
    """SparseCore to pin batch-split EP dispatch/combine collectives to, or None to leave them unpinned.

    EP axes that span slices (DCN) are left unpinned, like the cross-slice FSDP collectives of fsdp_prefetch.
    """
    ep_axes = (
        (self._expert_parallelism_name,)
        if isinstance(self._expert_parallelism_name, str)
        else tuple(self._expert_parallelism_name)
    )
    dcn_axes = fsdp_prefetch._dcn_mesh_axes(self.mesh, self.config)  # pylint: disable=protected-access
    if any(axis in dcn_axes for axis in ep_axes):
      return None
    return batch_split_ep_sparse_core_id(self.config, self.mesh)

  def _batch_split_use_tc_3d_dispatch(self) -> bool:
    """Returns True if 3D TensorCore ragged dispatch is enabled and validates its config prerequisites."""
    if not self.config.moe_tc_ragged_3d_dispatch:
      return False
    requirements = {
        "moe_tc_ragged_sort=True": self.config.moe_tc_ragged_sort,
        "moe_tc_ragged_3d_gmm=True": self.config.moe_tc_ragged_3d_gmm,
        "use_ring_of_experts=True": self.config.use_ring_of_experts,
        "use_ragged_sort=True": self.config.use_ragged_sort,
        "num_moe_emb_chunks <= 0": self.config.num_moe_emb_chunks <= 0,
        "no tensor parallelism": self.get_tensor_parallelism_size() == 1,
        "mlp_bias=False": not self.config.mlp_bias,
        f"MoE expert input dim ({self.moe_expert_input_dim}) % 128 == 0": self.moe_expert_input_dim % 128 == 0,
    }
    unmet = [name for name, ok in requirements.items() if not ok]
    if unmet:
      raise ValueError(f"moe_tc_ragged_3d_dispatch=True requires: {', '.join(unmet)}.")
    return True

  def _batch_split_use_te_moe(self) -> bool:
    """Returns True when batch-split uses TransformerEngine NCCL-EP MoE."""
    return bool(getattr(self.config, "te_moe_block", False))

  def _batch_split_use_ragged_a2a(self) -> bool:
    """Returns True when batch-split uses ragged all-to-all instead of ring-of-experts."""
    return batch_split_auto.uses_ragged_a2a(self.config)

  def _batch_split_routed_seq_sharded(self) -> bool:
    """Returns True when `activation_norm_length_routed` spans a mesh axis of size > 1."""
    seq_spec = self._logical_to_mesh_axes(("activation_norm_length_routed",))[0]
    seq_axes = (seq_spec,) if isinstance(seq_spec, str) else tuple(a for a in (seq_spec or ()) if a is not None)
    return any(self.mesh.shape.get(a, 1) > 1 for a in seq_axes)

  def _batch_split_topk_before_ag(self) -> bool:
    """Returns True when top-k selection runs prior to the batch-split EP token all-gather."""
    if not (
        self.config.moe_topk_before_ep_all_gather and not self.is_hash_routing and not self.config.use_random_routing
    ):
      return False
    # Outside shard_map, masked_sequence_mean computes density_prob across the global sequence while the experts
    # shard_map computes token density per sequence shard. Route after the EP all-gather when the routed sequence
    # dimension is sharded and Switch load-balance loss is active so both terms use the same local token set.
    if self.config.load_balance_loss_weight > 0.0 and not self._batch_split_use_megatron_seq_aux_loss():
      seq_spec = self._logical_to_mesh_axes(("activation_norm_length_routed",))[0]
      seq_axes = (seq_spec,) if isinstance(seq_spec, str) else tuple(a for a in (seq_spec or ()) if a is not None)
      if any(self.mesh.shape.get(a, 1) > 1 for a in seq_axes):
        return False
    return True

  def _batch_split_topk_in_route(self) -> bool:
    """Returns True when top-k runs inside `batch_split_route` instead of `batch_split_experts`."""
    return self._batch_split_use_ragged_a2a() or self._batch_split_topk_before_ag()

  def _batch_split_use_megatron_seq_aux_loss(self) -> bool:
    return (
        self.config.load_balance_loss_weight > 0.0
        and not self.is_hash_routing
        and uses_megatron_seq_aux_loss(self.config)
    )

  def _batch_split_pspecs(self, inputs: jax.Array, has_pre_bias: bool) -> dict[str, Any]:
    """Computes consistent PartitionSpecs for batch-split dispatch/experts/combine."""
    is_batch_sharded_by_expert = inputs.shape[0] > 1
    batch_logical_axis = "activation_batch" if is_batch_sharded_by_expert else "activation_batch_no_exp"
    input_partition_pspec = self._logical_to_mesh_axes((batch_logical_axis, "activation_norm_length_routed", None))
    gate_logits_pspec = self._logical_to_mesh_axes((batch_logical_axis, "activation_norm_length_routed", None))
    pre_bias_logits_pspec = gate_logits_pspec if has_pre_bias else None
    output_pspec = self._logical_to_mesh_axes(
        (batch_logical_axis, "activation_norm_length_routed", "activation_embed_routed")
    )

    num_ep = self.get_expert_parallelism_size()
    if num_ep == 1:
      input_partition_pspec = remove_incompatible_mesh_axes_from_partition_spec(
          input_partition_pspec, inputs.shape, self.mesh
      )
      gate_logits_pspec = remove_incompatible_mesh_axes_from_partition_spec(gate_logits_pspec, inputs.shape, self.mesh)
      if pre_bias_logits_pspec is not None:
        pre_bias_logits_pspec = remove_incompatible_mesh_axes_from_partition_spec(
            pre_bias_logits_pspec, inputs.shape, self.mesh
        )
      output_pspec = remove_incompatible_mesh_axes_from_partition_spec(output_pspec, inputs.shape, self.mesh)

    ep_axes_tuple = (
        (self._expert_parallelism_name,)
        if isinstance(self._expert_parallelism_name, str)
        else tuple(self._expert_parallelism_name)
    )
    ep_spec = self._expert_parallelism_name if num_ep > 1 else None
    disp_in = remove_mesh_axes_from_partition_spec(input_partition_pspec, ep_axes_tuple)
    disp_gate = remove_mesh_axes_from_partition_spec(gate_logits_pspec, ep_axes_tuple)
    disp_out = remove_mesh_axes_from_partition_spec(output_pspec, ep_axes_tuple)

    use_3d = self._batch_split_use_tc_3d_dispatch()
    if use_3d:
      x_val_pspec = P(ep_spec, disp_in[0], disp_in[1], None, None)
      y_partial_pspec = P(ep_spec, disp_out[0], disp_out[1], None, None)
    else:
      x_val_pspec = P(ep_spec, *disp_in)
      y_partial_pspec = P(ep_spec, *disp_out)

    if self.config.moe_quantize_token_all_gather:
      scale_ndim = 4 if use_3d else 3
      if quantizations.is_static_calibration(self.config.act_quantization_calibration_method):
        x_scale_pspec = P(ep_spec, *(None,) * scale_ndim)
      else:
        x_scale_pspec = P(ep_spec, disp_in[0], disp_in[1], *(None,) * (scale_ndim - 2))
    else:
      x_scale_pspec = None

    return {
        "is_batch_sharded_by_expert": is_batch_sharded_by_expert,
        "batch_logical_axis": batch_logical_axis,
        "input_partition_pspec": input_partition_pspec,
        "gate_logits_pspec": gate_logits_pspec,
        "pre_bias_logits_pspec": pre_bias_logits_pspec,
        "output_pspec": output_pspec,
        "ep_spec": ep_spec,
        "disp_gate": disp_gate,
        "x_val_pspec": x_val_pspec,
        "x_scale_pspec": x_scale_pspec,
        "y_partial_pspec": y_partial_pspec,
        "use_3d": use_3d,
    }

  def batch_split_route(
      self,
      inputs: jax.Array,
      gate_inputs: jax.Array | None = None,
      input_ids: jax.Array | None = None,
      token_mask: jax.Array | None = None,
  ) -> tuple[jax.Array, tuple, jax.Array | None]:
    """Runs the MoE router gate (and optional local top-k) on local microbatch tokens.

    Args:
      inputs: (batch, sequence, emb) microbatch tokens fed to the experts.
      gate_inputs: Optional router inputs (defaults to `inputs`).
      input_ids: Optional token ids (hash routing).
      token_mask: Optional (batch, sequence) bool, True for real tokens (see `routing_token_mask`). Padding tokens
        are kept out of routing, capacity, the load-balance loss and the routed-bias counts, as in `sparse_matmul`.

    Returns:
      (moe_inputs, route_in, seq_lb_loss) where `route_in` is a tuple of local arrays consumed by
      `batch_split_dispatch` (`(weights, selected_experts, density_prob, token_mask)` with
      `moe_topk_before_ep_all_gather`, else `(gate_logits, pre_bias_logits, token_mask)`; optional entries are None)
      and `seq_lb_loss` is the Megatron sequence aux loss (when applicable) or None.
    """
    if self._batch_split_use_te_moe():
      return batch_split_te_moe.route(self, inputs, gate_inputs=gate_inputs, input_ids=input_ids, token_mask=token_mask)
    cfg = self.config
    gate_dtype = _resolve_gate_logit_dtype(self.dtype, cfg.float32_gate_logits)
    routing_inputs = (inputs if gate_inputs is None else gate_inputs).astype(gate_dtype)
    moe_inputs = inputs.astype(cfg.dtype)
    gate_logits, pre_bias_logits = self.gate(routing_inputs)

    use_megatron = self._batch_split_use_megatron_seq_aux_loss()
    if self._batch_split_use_ragged_a2a():
      if cfg.decoder_block == ctypes.DecoderBlockType.LLAMA4:
        raise NotImplementedError("enable_batch_split=True with use_ring_of_experts=False does not support LLAMA4.")
      if cfg.load_balance_loss_weight > 0.0 and not use_megatron and self._batch_split_routed_seq_sharded():
        raise NotImplementedError(
            "enable_batch_split=True with use_ring_of_experts=False and Switch load_balance_loss_weight > 0 "
            "does not support sharded activation_norm_length_routed."
        )
    seq_lb_loss = None
    if use_megatron:
      seq_lb_loss = self.megatron_seq_aux_loss(
          pre_bias_logits if pre_bias_logits is not None else gate_logits, token_mask=token_mask
      )

    if self._batch_split_topk_in_route():
      per_expert_scale = None if self.per_expert_scale is None else self.per_expert_scale[...]
      if per_expert_scale is not None and cfg.shard_mode == ShardMode.EXPLICIT:
        per_expert_scale = self._maybe_shard_with_pspec(per_expert_scale, P())
      weights, selected_experts = self.get_topk(
          gate_logits,
          pre_bias_logits,
          self.rngs,
          input_ids=input_ids,
          per_expert_scale=per_expert_scale,
          token_mask=token_mask,
      )
      density_prob = None
      if cfg.load_balance_loss_weight > 0.0 and not use_megatron:
        probs_logits = pre_bias_logits if pre_bias_logits is not None else gate_logits
        softmax_probs = jax.nn.softmax(probs_logits.astype(jnp.float32), axis=-1).astype(self.dtype)
        density_prob = masked_sequence_mean(softmax_probs, token_mask)
      route_in = (weights, selected_experts, density_prob, token_mask)
    else:
      route_in = (gate_logits, pre_bias_logits, token_mask)
    return moe_inputs, route_in, seq_lb_loss

  def batch_split_dispatch(
      self,
      moe_inputs: jax.Array,
      route_in: Any,
      *,
      precomputed_meta: Any = None,
      precomputed_w_recv: jax.Array | None = None,
      defer_dequant: bool = False,
      route_res: Any = None,
  ) -> tuple[jax.Array, jax.Array | None, Any]:
    """Weight-free EP dispatch of microbatch tokens and routing metadata (ragged A2A or RoE All-Gather).

    When `precomputed_meta` and `precomputed_w_recv` are supplied in ragged A2A mode (e.g. backward
    dispatch rematerialization), routing metadata and weights are reused instead of recomputed.
    When `defer_dequant=True` in ragged A2A mode with `fixed` `moe_quantize_dispatch_fwd_method`
    and `num_ep > 1`, returns the quantized payload in `x_val_ag` and static scale in `x_scale_ag`
    so `batch_split_experts` can fuse dequantization into `local_permute` (ignored in RoE mode).

    Returns:
      (x_val_ag, x_scale_ag, route_ag), each carrying a leading size-1 EP axis
      sharded over `self._expert_parallelism_name` so every EP shard owns an
      independent local slice with zero boundary all-reduces in backward.
    """
    if self._batch_split_use_te_moe():
      effective_route_res = route_res if route_res is not None else precomputed_meta
      return batch_split_te_moe.dispatch(self, moe_inputs, route_in, route_res=effective_route_res)
    if self._batch_split_use_ragged_a2a():
      return batch_split_ragged.dispatch(
          self,
          moe_inputs,
          route_in,
          precomputed_meta=precomputed_meta,
          precomputed_w_recv=precomputed_w_recv,
          defer_dequant=defer_dequant,
      )
    topk_before_ag = self._batch_split_topk_before_ag()
    has_pre_bias = (not topk_before_ag) and (route_in[1] is not None)
    specs = self._batch_split_pspecs(moe_inputs, has_pre_bias=has_pre_bias)
    num_ep = self.get_expert_parallelism_size()
    ep_axis = self._expert_parallelism_name
    core_id = self._batch_split_ep_core_id()
    use_3d = specs["use_3d"]
    ep_spec = specs["ep_spec"]
    disp_gate = specs["disp_gate"]
    gate_pspec = specs["gate_logits_pspec"]

    moe_inputs = self._maybe_shard_with_pspec(
        moe_inputs,
        specs["input_partition_pspec"],
        logical_axes=(specs["batch_logical_axis"], "activation_norm_length_routed", None),
    )
    if topk_before_ag:
      w_in, sel_in, dens_in, mask_in = route_in
      w_in = self._maybe_shard_with_pspec(w_in, gate_pspec)
      sel_in = self._maybe_shard_with_pspec(sel_in, gate_pspec)
      dens_pspec = P(gate_pspec[0], None) if dens_in is not None else None
      if dens_in is not None:
        dens_in = self._maybe_shard_with_pspec(dens_in, dens_pspec)
      route_in_sharded = (w_in, sel_in, dens_in)
      route_in_specs = (gate_pspec, gate_pspec, dens_pspec)
      route_out_specs = (
          P(ep_spec, *disp_gate),
          P(ep_spec, *disp_gate),
          P(ep_spec, disp_gate[0], None) if dens_in is not None else None,
      )
    else:
      logits_in, pre_bias_in, mask_in = route_in
      logits_in = self._maybe_shard_with_pspec(logits_in, gate_pspec)
      if pre_bias_in is not None:
        pre_bias_in = self._maybe_shard_with_pspec(pre_bias_in, specs["pre_bias_logits_pspec"])
      route_in_sharded = (logits_in, pre_bias_in)
      route_in_specs = (gate_pspec, specs["pre_bias_logits_pspec"])
      route_out_specs = (
          P(ep_spec, *disp_gate),
          P(ep_spec, *disp_gate) if pre_bias_in is not None else None,
      )
    # The (batch, sequence) token_mask takes the (batch, sequence) dims of the gate logits spec.
    mask_pspec = P(gate_pspec[0], gate_pspec[1]) if mask_in is not None else None
    if mask_in is not None:
      mask_in = self._maybe_shard_with_pspec(mask_in, mask_pspec)
    route_in_sharded = (*route_in_sharded, mask_in)
    route_in_specs = (*route_in_specs, mask_pspec)
    route_out_specs = (*route_out_specs, P(ep_spec, disp_gate[0], disp_gate[1]) if mask_in is not None else None)

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(specs["input_partition_pspec"], route_in_specs),
        out_specs=(specs["x_val_pspec"], specs["x_scale_pspec"], route_out_specs),
        check_vma=self.config.check_vma,
    )
    def _dispatch_body(x_local, r_local):
      def _ag(z):
        if num_ep <= 1:
          return z
        return _ep_all_gather_sc(z, ep_axis, mesh=self.mesh, core_id=core_id, tiled=True)

      def _token_ag(z):
        if use_3d:
          z = z.reshape(*z.shape[:-1], z.shape[-1] // 128, 128)
        return _ag(z)

      if self.config.moe_quantize_token_all_gather:
        cal_method = self.config.act_quantization_calibration_method
        quantization_rule = qpl.get_current_rule("gmm")
        if quantization_rule is None:
          raise ValueError("Quantization rule is None, cannot quantize activation.")
        is_static = quantizations.is_static_calibration(cal_method)
        act_qtype = quantization_rule.act_qtype
        if is_static:
          x_q = qpl.quantize(x_local, qtype=act_qtype, channelwise_axes=(), calibration_method=cal_method)
        else:
          x_q = _ste_quantize_tokens(x_local.astype(self.dtype), act_qtype, tuple(range(x_local.ndim - 1)), cal_method)
        x_val = _token_ag(x_q.qvalue)
        if is_static:
          x_scale = jnp.reshape(x_q.scale, (1,) * x_val.ndim)
        else:
          s2d = _ag(jnp.squeeze(x_q.scale, axis=-1))
          x_scale = jax.lax.stop_gradient(jnp.reshape(s2d, s2d.shape + (1,) * (x_val.ndim - s2d.ndim)))
        x_val_out = x_val[None, ...]
        x_scale_out = x_scale[None, ...]
      else:
        x_val_out = _token_ag(x_local)[None, ...]
        x_scale_out = None

      *r_core, mask_local = r_local
      r_out = tuple(_ag(t)[None, ...] if t is not None else None for t in r_core)
      # The (batch, sequence) bool token_mask rides the same SparseCore queue as an int32 (non-differentiable).
      if mask_local is not None and num_ep > 1:
        mask_local = _ag(mask_local.astype(jnp.int32)) != 0
      r_out = (*r_out, None if mask_local is None else mask_local[None, ...])
      return x_val_out, x_scale_out, r_out

    with jax.named_scope("batch_split_ep_dispatch"):
      return _dispatch_body(moe_inputs, route_in_sharded)

  def batch_split_dispatch_bwd(
      self,
      moe_inputs: jax.Array,
      route_in: tuple,
      g_x_val_ag: jax.Array,
      g_route_ag_diff: tuple,
      route_ag: tuple | None = None,
  ) -> tuple[jax.Array, tuple]:
    """Weight-free backward of `batch_split_dispatch` (ragged A2A or RoE EP Reduce-Scatter).

    Explicitly implements the VJP of `batch_split_dispatch` instead of relying on
    `jax.vjp` so that:
      1. FP8 token all-gather (`moe_quantize_token_all_gather=True`) cleanly accepts
         high-precision (`bfloat16`) `g_x_val_ag` cotangents from `gmm` backward without
         hitting JAX's primal/cotangent dtype equality check on `float8`.
      2. No dispatch VJP residuals need to be carried across backward phases.
      3. In RoE mode, the EP reduce-scatter runs pinned to SparseCore `core_id` (`SC0`).
    """
    if self._batch_split_use_te_moe():
      if route_ag is None:
        raise ValueError("batch_split_dispatch_bwd requires route_ag when te_moe_block=True.")
      return batch_split_te_moe.dispatch_bwd(self, moe_inputs, route_in, g_x_val_ag, g_route_ag_diff, route_ag=route_ag)
    if self._batch_split_use_ragged_a2a():
      if route_ag is None:
        raise ValueError("batch_split_dispatch_bwd requires route_ag when use_ring_of_experts=False.")
      return batch_split_ragged.dispatch_bwd(self, moe_inputs, route_in, g_x_val_ag, g_route_ag_diff, route_ag)
    topk_before_ag = self._batch_split_topk_before_ag()
    has_pre_bias = (not topk_before_ag) and (route_in[1] is not None)
    specs = self._batch_split_pspecs(moe_inputs, has_pre_bias=has_pre_bias)
    num_ep = self.get_expert_parallelism_size()
    ep_axis = self._expert_parallelism_name
    core_id = self._batch_split_ep_core_id()
    use_3d = specs["use_3d"]
    ep_spec = specs["ep_spec"]
    disp_gate = specs["disp_gate"]
    gate_pspec = specs["gate_logits_pspec"]

    if topk_before_ag:
      # Differentiable leaves of route_in=(weights, selected_experts, density_prob)
      # are (weights,) or (weights, density_prob).
      has_dens = route_in[2] is not None
      g_r_in_specs = (P(ep_spec, *disp_gate), P(ep_spec, disp_gate[0], None)) if has_dens else (P(ep_spec, *disp_gate),)
      g_r_out_specs = (gate_pspec, P(gate_pspec[0], None)) if has_dens else (gate_pspec,)
    else:
      # Differentiable leaves of route_in=(gate_logits, pre_bias_logits).
      g_r_in_specs = (P(ep_spec, *disp_gate), P(ep_spec, *disp_gate)) if has_pre_bias else (P(ep_spec, *disp_gate),)
      g_r_out_specs = (gate_pspec, specs["pre_bias_logits_pspec"]) if has_pre_bias else (gate_pspec,)

    moe_inputs = self._maybe_shard_with_pspec(
        moe_inputs,
        specs["input_partition_pspec"],
        logical_axes=(specs["batch_logical_axis"], "activation_norm_length_routed", None),
    )

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(specs["input_partition_pspec"], specs["x_val_pspec"], g_r_in_specs),
        out_specs=(specs["input_partition_pspec"], g_r_out_specs),
        check_vma=self.config.check_vma,
    )
    def _dispatch_bwd_body(x_local, g_xv_local, g_r_local):
      def _rs(z):
        if num_ep <= 1:
          return z
        return _ep_reduce_scatter_sc(z, ep_axis, mesh=self.mesh, core_id=core_id, scatter_dimension=0, tiled=True)

      g_x = _rs(g_xv_local[0])
      if use_3d:
        g_x = jnp.reshape(g_x, (*g_x.shape[:2], -1))

      if self.config.moe_quantize_token_all_gather:
        cal_method = self.config.act_quantization_calibration_method
        quantization_rule = qpl.get_current_rule("gmm")
        if quantization_rule is None:
          raise ValueError("Quantization rule is None, cannot unscale quantized activation gradient.")
        is_static = quantizations.is_static_calibration(cal_method)
        act_qtype = quantization_rule.act_qtype
        if is_static:
          # Match the forward pass scale dtype (e.g. bf16-rounded fixed scale returned by qpl.quantize).
          x_q = qpl.quantize(x_local, qtype=act_qtype, channelwise_axes=(), calibration_method=cal_method)
          scale = x_q.scale.astype(jnp.float32)
          qinfo = jnp.finfo(act_qtype) if jnp.issubdtype(act_qtype, jnp.floating) else jnp.iinfo(act_qtype)
          scaled = x_local.astype(jnp.float32) / scale
          in_range = (scaled >= float(qinfo.min)) & (scaled <= float(qinfo.max))
          g_x = jnp.where(in_range, g_x.astype(jnp.float32) / scale, 0.0).astype(x_local.dtype)
        else:
          x_q = qpl.quantize(
              x_local.astype(self.dtype),
              qtype=act_qtype,
              channelwise_axes=tuple(range(x_local.ndim - 1)),
              calibration_method=cal_method,
          )
          scale_f32 = x_q.scale.astype(jnp.float32)
          safe_scale = jnp.where(scale_f32 != 0.0, scale_f32, 1.0)
          g_x = jnp.where(scale_f32 != 0.0, g_x.astype(jnp.float32) / safe_scale, 0.0).astype(x_local.dtype)
      else:
        g_x = g_x.astype(x_local.dtype)

      g_r_out = tuple(_rs(t[0]) for t in g_r_local)
      return g_x, g_r_out

    with jax.named_scope("batch_split_ep_dispatch_bwd"):
      return _dispatch_bwd_body(moe_inputs, g_x_val_ag, g_route_ag_diff)

  def _batch_split_prepare_weights(self):
    """Extracts MoE expert kernels and biases (matching RoutedMoE.__call__)."""
    cfg = self.config
    native_gmm = isinstance(self.quant, quantizations.ServeFp8WeightQuantization) and cfg.sparse_matmul and cfg.use_gmm_v2

    def _maybe_native_gmm_weight(kernel, scale):
      if native_gmm and ctypes.is_fp8_dtype(kernel.dtype) and scale is not None:
        scheme, channel_axis = quantizations.infer_scale_granularity(scale.shape[1:])
        if scheme == "per_tensor":
          per_expert_scale = jnp.max(scale.reshape(scale.shape[0], -1), axis=1).reshape(-1, 1, 1)
          return qpl.QArray(qvalue=kernel, scale=per_expert_scale)
        elif scheme == "per_channel" and channel_axis == 1:
          per_channel_scale = scale.reshape(scale.shape[0], 1, -1)
          return qpl.QArray(qvalue=kernel, scale=per_channel_scale)
      return linears.dequantize_weight(kernel, scale, self.dtype)

    wo_scale = self.wo_scale[...] if self.wo_scale is not None else None
    wo_kernel = _maybe_native_gmm_weight(self.wo[...], wo_scale)
    if cfg.prefuse_moe_weights:
      wi_scale = self.wi_scale[...] if self.wi_scale is not None else None
      wi = quantizations.dequantize_weight(self.wi[...], wi_scale, self.dtype)
      n = wi.shape[-1] // 2
      w0_kernel = wi[..., :n]
      w1_kernel = wi[..., n:]
    else:
      wi_0_scale = self.wi_0_scale[...] if self.wi_0_scale is not None else None
      wi_1_scale = self.wi_1_scale[...] if self.wi_1_scale is not None else None
      w0_kernel = _maybe_native_gmm_weight(self.wi_0[...], wi_0_scale)
      w1_kernel = _maybe_native_gmm_weight(self.wi_1[...], wi_1_scale)

    if cfg.fp8_moe_fake_quant:
      w0_kernel = quantizations.fake_quantize_weight_per_channel(w0_kernel)
      w1_kernel = quantizations.fake_quantize_weight_per_channel(w1_kernel)
      wo_kernel = quantizations.fake_quantize_weight_per_channel(wo_kernel)

    gmm_rule = (
        qpl.get_current_rule("gmm")
        if (
            getattr(cfg, "weight_sparsity_n", None)
            and getattr(cfg, "weight_sparsity_m", None)
            and not getattr(cfg, "quantization", "")
        )
        else None
    )
    rhs_sparsity_rule = getattr(gmm_rule, "rhs_sparsity_rule", None)
    if isinstance(rhs_sparsity_rule, sparsity_utils.NMSparsityRule):
      if cfg.moe_use_fused_gmm3d or cfg.moe_unsliced_prefused_wi or cfg.moe_flat_fsdp_weights:
        raise ValueError(
            "Weight-only N:M sparsity is not supported with moe_use_fused_gmm3d=True, "
            "moe_unsliced_prefused_wi=True, or moe_flat_fsdp_weights=True."
        )
      w0_kernel = sparsity_utils.sparsify(w0_kernel, rhs_sparsity_rule, axis=1)
      w1_kernel = sparsity_utils.sparsify(w1_kernel, rhs_sparsity_rule, axis=1)
      wo_kernel = sparsity_utils.sparsify(wo_kernel, rhs_sparsity_rule, axis=1)
    elif self.wi_0_sparsity_module is not None:
      _, w0_kernel = self.wi_0_sparsity_module(jnp.zeros_like(w0_kernel), w0_kernel)
      _, w1_kernel = self.wi_1_sparsity_module(jnp.zeros_like(w1_kernel), w1_kernel)
      _, wo_kernel = self.wo_sparsity_module(jnp.zeros_like(wo_kernel), wo_kernel)

    if cfg.mlp_bias:
      w0_bias = jnp.asarray(self.wi_0_bias[...], self.dtype)
      w1_bias = jnp.asarray(self.wi_1_bias[...], self.dtype)
      wo_bias = jnp.asarray(self.wo_bias[...], self.dtype)
    else:
      w0_bias, w1_bias, wo_bias = None, None, None
    return w0_kernel, w1_kernel, wo_kernel, w0_bias, w1_bias, wo_bias

  def batch_split_wgrad_partial_sds(
      self,
      *,
      fsdp_weights_prefetched: bool = False,
      wi_already_gathered: bool = False,
      wo_already_gathered: bool = False,
  ):
    """`(wi, wo)` unreduced expert wgrad partial specs for `batch_split_experts`, or None.

    Non-None only with `te_moe_block=True` when the expert weight grads reduce across ranks inside
    `batch_split_experts` (FSDP and/or data > 1, no `mlp_bias`, weights not FSDP-prefetched as `reduced`).
    """
    if not self._batch_split_use_te_moe():
      return None
    return batch_split_te_moe.wgrad_partial_sds(
        self,
        fsdp_weights_prefetched=fsdp_weights_prefetched,
        wi_already_gathered=wi_already_gathered,
        wo_already_gathered=wo_already_gathered,
    )

  def batch_split_zero_wgrad_partials(self, **plan_kwargs):
    """Zero `(wi, wo)` partials for `batch_split_experts(..., wgrad_partial_sinks=...)`, or None."""
    if not self._batch_split_use_te_moe():
      return None
    return batch_split_te_moe.zero_wgrad_partials(self, **plan_kwargs)

  def _batch_split_can_accum_wgrad(self) -> bool:
    """Returns True if microbatch expert weight gradients can accumulate in-place via `tgmm_v2` `partial_sum`."""
    cfg = self.config
    return bool(
        cfg.use_tokamax_gmm
        and cfg.use_gmm_v2
        and cfg.hardware == "tpu"
        and not cfg.prefuse_moe_weights
        and not cfg.mlp_bias
        and not cfg.fp8_moe_fake_quant
        and not isinstance(self.quant, quantizations.ServeFp8WeightQuantization)
        and self.wi_0_scale is None
        and self.wi_1_scale is None
        and self.wo_scale is None
        and self.wi_0_sparsity_module is None
        and self.wi_1_sparsity_module is None
        and self.wo_sparsity_module is None
        and not (
            getattr(cfg, "weight_sparsity_n", None)
            and getattr(cfg, "weight_sparsity_m", None)
            and not getattr(cfg, "quantization", "")
        )
        and jnp.dtype(self.weight_dtype) == jnp.dtype(self.dtype)
        and not (cfg.shard_exp_on_fsdp or cfg.shard_embed_moe_on_fsdp)
        and not cfg.check_vma
    )

  def batch_split_experts(
      self,
      moe_inputs_ref: jax.Array,
      x_val_ag: jax.Array,
      x_scale_ag: jax.Array | None,
      route_ag: Any,
      input_ids: jax.Array | None = None,
      return_wgrad_hooks: bool = False,
      *,
      prequantize_combine: bool = False,
      fsdp_weights_prefetched: bool = False,
      wi_already_gathered: bool = False,
      wo_already_gathered: bool = False,
      wgrad_partial_sinks: tuple[jax.Array, jax.Array] | None = None,
  ):
    """Runs local expert permute -> GMMs -> unpermute without EP dispatch/combine.

    With `te_moe_block=True`, `wgrad_partial_sinks` and `return_wgrad_hooks` implement single-reduction
    expert wgrad accumulation across microbatches (see `batch_split_te_moe.experts` and
    `batch_split_wgrad_partial_sds`).
    """
    if self._batch_split_use_te_moe():
      return batch_split_te_moe.experts(
          self,
          moe_inputs_ref,
          x_val_ag,
          x_scale_ag,
          route_ag,
          input_ids=input_ids,
          fsdp_weights_prefetched=fsdp_weights_prefetched,
          wi_already_gathered=wi_already_gathered,
          wo_already_gathered=wo_already_gathered,
          return_wgrad_hooks=return_wgrad_hooks,
          wgrad_partial_sinks=wgrad_partial_sinks,
      )
    if wgrad_partial_sinks is not None:
      raise ValueError("wgrad_partial_sinks is only supported with te_moe_block=True.")
    w0_kernel, w1_kernel, wo_kernel, w0_bias, w1_bias, wo_bias = self._batch_split_prepare_weights()
    emit_wgrad_hooks = bool(return_wgrad_hooks and self._batch_split_can_accum_wgrad())
    if self._batch_split_use_ragged_a2a():
      _, dens, _, mask, _ = route_ag
      specs = batch_split_ragged.ragged_specs(self, moe_inputs_ref, has_dens=dens is not None, has_mask=mask is not None)
      route_ag_pspec = (
          specs.w_recv_pspec,
          specs.dens_pspec if dens is not None else None,
          specs.gate_pspec,
          specs.mask_pspec if mask is not None else None,
          specs.meta_pspecs,
      )
      dispatched = {
          "ragged": True,
          "is_batch_sharded_by_expert": moe_inputs_ref.shape[0] > 1,
          "x_val": x_val_ag,
          "x_scale": x_scale_ag,
          "x_val_pspec": specs.x_recv_pspec,
          "x_scale_pspec": P(specs.x_recv_pspec[0], None, None) if x_scale_ag is not None else None,
          "x_dtype": moe_inputs_ref.dtype,
          "prequantize_combine": bool(prequantize_combine),
          "route_ag": route_ag,
          "route_ag_pspec": route_ag_pspec,
          "topk_before_all_gather": True,
          "input_partition_pspec": specs.input_pspec,
          "gate_logits_pspec": specs.gate_pspec,
          "pre_bias_logits_pspec": None,
          "output_pspec": specs.output_pspec,
          "y_partial_pspec": specs.y_recv_pspec,
          "input_ids": input_ids,
          "emit_wgrad_hooks": emit_wgrad_hooks,
      }
    else:
      topk_before_ag = self._batch_split_topk_before_ag()
      has_pre_bias = (not topk_before_ag) and (route_ag[1] is not None)
      specs = self._batch_split_pspecs(moe_inputs_ref, has_pre_bias=has_pre_bias)
      ep_spec = specs["ep_spec"]
      disp_gate = specs["disp_gate"]
      if topk_before_ag:
        route_ag_pspec = (
            P(ep_spec, *disp_gate),
            P(ep_spec, *disp_gate),
            P(ep_spec, disp_gate[0], None) if route_ag[2] is not None else None,
        )
      else:
        route_ag_pspec = (
            P(ep_spec, *disp_gate),
            P(ep_spec, *disp_gate) if route_ag[1] is not None else None,
        )
      route_ag_pspec = (*route_ag_pspec, P(ep_spec, disp_gate[0], disp_gate[1]) if route_ag[-1] is not None else None)
      dispatched = {
          "is_batch_sharded_by_expert": specs["is_batch_sharded_by_expert"],
          "x_val": x_val_ag,
          "x_scale": x_scale_ag,
          "x_val_pspec": specs["x_val_pspec"],
          "x_scale_pspec": specs["x_scale_pspec"],
          "route_ag": route_ag,
          "route_ag_pspec": route_ag_pspec,
          "topk_before_all_gather": topk_before_ag,
          "input_partition_pspec": specs["input_partition_pspec"],
          "gate_logits_pspec": specs["gate_logits_pspec"],
          "pre_bias_logits_pspec": specs["pre_bias_logits_pspec"],
          "output_pspec": specs["output_pspec"],
          "y_partial_pspec": specs["y_partial_pspec"],
          "input_ids": input_ids,
          "emit_wgrad_hooks": emit_wgrad_hooks,
      }
    with jax.named_scope("batch_split_experts"):
      y_part, lb_loss, bs_aux = self.sparse_matmul(
          None,
          None,
          None,
          w0_kernel,
          w1_kernel,
          wo_kernel,
          w0_bias,
          w1_bias,
          wo_bias,
          input_ids=input_ids,
          _batch_split_dispatched=dispatched,
      )
    counts = bs_aux.counts
    has_overflow = bs_aux.has_overflow
    hooks = bs_aux.hooks
    if getattr(self, "force_dropless", False):
      has_overflow = jnp.zeros_like(has_overflow)
    aux = BatchSplitExpertsAux(counts=counts, has_overflow=has_overflow)
    if return_wgrad_hooks:
      if hooks is not None:
        h0, h1, ho = hooks
        return y_part, lb_loss, aux, ((self.wi_0[...], h0), (self.wi_1[...], h1), (self.wo[...], ho))
      return y_part, lb_loss, aux, ()
    return y_part, lb_loss, aux

  def batch_split_combine(
      self,
      y_partial: jax.Array,
      moe_inputs_ref: jax.Array,
      route_ag: Any = None,
      *,
      prequantized: bool = False,
      out_sharding: NamedSharding | None = None,
  ) -> jax.Array:
    """Weight-free EP combine of expert partial outputs (TE NCCL-EP, ragged A2A, or RoE Reduce-Scatter on SC0)."""
    if self._batch_split_use_te_moe():
      if route_ag is None:
        raise ValueError("batch_split_combine requires route_ag when te_moe_block=True.")
      return batch_split_te_moe.combine(self, y_partial, moe_inputs_ref, route_ag=route_ag, out_sharding=out_sharding)
    if self._batch_split_use_ragged_a2a():
      if route_ag is None:
        raise ValueError("batch_split_combine requires route_ag when use_ring_of_experts=False.")
      return batch_split_ragged.combine(self, y_partial, moe_inputs_ref, route_ag, prequantized=prequantized)
    specs = self._batch_split_pspecs(moe_inputs_ref, has_pre_bias=False)
    num_ep = self.get_expert_parallelism_size()
    ep_axis = self._expert_parallelism_name
    core_id = self._batch_split_ep_core_id()

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=specs["y_partial_pspec"],
        out_specs=specs["output_pspec"],
        check_vma=self.config.check_vma,
    )
    def _combine_body(y_p):
      y = y_p[0]
      if num_ep > 1:
        y = _ep_reduce_scatter_sc(y, ep_axis, mesh=self.mesh, core_id=core_id, scatter_dimension=0, tiled=True)
      if y.ndim == 4:
        y = jnp.reshape(y, (*y.shape[:2], -1))
      return y

    with jax.named_scope("batch_split_ep_combine"):
      return _combine_body(y_partial)

  def batch_split_combine_bwd(
      self,
      g_out: jax.Array,
      moe_inputs_ref: jax.Array,
      route_ag: tuple | None = None,
      *,
      defer_dequant: bool = False,
  ) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Weight-free backward of `batch_split_combine` (ragged A2A or RoE EP All-Gather on SC0)."""
    if self._batch_split_use_te_moe():
      if route_ag is None:
        raise ValueError("batch_split_combine_bwd requires route_ag when te_moe_block=True.")
      return batch_split_te_moe.combine_bwd(self, g_out, moe_inputs_ref, route_ag=route_ag)
    if self._batch_split_use_ragged_a2a():
      if route_ag is None:
        raise ValueError("batch_split_combine_bwd requires route_ag when use_ring_of_experts=False.")
      return batch_split_ragged.combine_bwd(self, g_out, moe_inputs_ref, route_ag, defer_dequant=defer_dequant)
    specs = self._batch_split_pspecs(moe_inputs_ref, has_pre_bias=False)
    num_ep = self.get_expert_parallelism_size()
    ep_axis = self._expert_parallelism_name
    core_id = self._batch_split_ep_core_id()
    use_3d = specs["use_3d"]
    bwd_method = self.config.moe_quantize_combine_bwd_method

    g_out = self._maybe_shard_with_pspec(g_out, specs["output_pspec"])

    if defer_dequant and bwd_method and num_ep > 1:
      is_static = _parse_a2a_quant_method(bwd_method, jnp.float8_e5m2).scaling == "fixed"
      y_pspec = specs["y_partial_pspec"]
      has_feature_sharding = any(ax is not None for ax in (*specs["output_pspec"][2:], *y_pspec[3:]))
      if is_static or not has_feature_sharding:
        scale_ndim = 4 if use_3d else 3
        ep_spec = specs["ep_spec"]
        scale_pspec = (
            P(ep_spec, *(None,) * scale_ndim)
            if is_static
            else P(ep_spec, y_pspec[1], y_pspec[2], *(None,) * (scale_ndim - 2))
        )

        @functools.partial(
            jax.shard_map,
            mesh=self.mesh,
            in_specs=specs["output_pspec"],
            out_specs=(y_pspec, scale_pspec),
            check_vma=self.config.check_vma,
        )
        def _combine_bwd_deferred_body(g):
          if use_3d:
            g = jnp.reshape(g, (*g.shape[:2], g.shape[-1] // 128, 128))
          qvals, scale = _ep_combine_bwd_all_gather_sc(
              g,
              ep_axis,
              mesh=self.mesh,
              core_id=core_id,
              scatter_dimension=0,
              tiled=True,
              bwd_method=bwd_method,
              defer_dequant=True,
          )
          if is_static:
            scale = jnp.reshape(scale, (1,) * qvals.ndim)
          return qvals[None, ...], scale[None, ...]

        with jax.named_scope("batch_split_ep_combine_bwd"):
          return _combine_bwd_deferred_body(g_out)

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=specs["output_pspec"],
        out_specs=specs["y_partial_pspec"],
        check_vma=self.config.check_vma,
    )
    def _combine_bwd_body(g):
      if use_3d:
        g = jnp.reshape(g, (*g.shape[:2], g.shape[-1] // 128, 128))
      if num_ep > 1:
        g = _ep_combine_bwd_all_gather_sc(
            g,
            ep_axis,
            mesh=self.mesh,
            core_id=core_id,
            scatter_dimension=0,
            tiled=True,
            bwd_method=bwd_method,
        )
      return g[None, ...]

    with jax.named_scope("batch_split_ep_combine_bwd"):
      return _combine_bwd_body(g_out)

  def batch_split_finalize_bias_updates(self, summed_expert_counts: jax.Array | None) -> jax.Array | None:
    """Converts microbatch-summed expert counts to bias updates (matching `sparse_matmul`)."""
    if summed_expert_counts is None:
      return None
    if bool(getattr(self.config, "defer_small_all_reduces", False)) and self.config.use_ring_of_experts:
      return summed_expert_counts
    if getattr(self.config, "gradient_accumulation_steps", 1) > 1:
      return summed_expert_counts
    return load_balance_updates_from_counts(
        summed_expert_counts, self.config.num_experts, self.config.routed_bias_update_rate
    )


class RoutedAndSharedMoE(nnx.Module):
  """Implements a block which combines shared and routed experts."""

  def __init__(
      self,
      config: ctypes.Config,
      mesh: jax.sharding.Mesh,
      kernel_init: NdInitializer | BatchedNdInitializer,
      kernel_axes: Tuple[Optional[str], ...],
      rngs: nnx.Rngs,
      weight_dtype: ctypes.DType = jnp.float32,
      dtype: ctypes.DType = jnp.float32,
      quant: Optional[quantizations.AqtQuantization] = None,
      is_hash_routing: bool = False,
      use_bias_vl: bool = False,
      num_experts: Optional[int] = None,
      num_experts_per_tok: Optional[int] = None,
  ):
    """Initializes the RoutedAndSharedMoE module.

    Attributes:
      config: The main config setting.
      mesh: Mesh, device mesh.
      kernel_init: The initializer function for the kernel weight matrix.
      kernel_axes: A tuple of logical axis names for partitioning the kernel.
      rngs: An `nnx.Rngs` object used for initializing parameters.
      weight_dtype: The data type of the kernel weights.
      dtype: The data type for the computation.
      quant: The quantization configuration. If None, no quantization is applied.
      is_hash_routing: Passed down to the internal `RoutedMoE` to determine routing behavior (e.g. hash vs top-K).
    """
    self.config = config
    self.mesh = mesh
    self.kernel_init = kernel_init
    self.kernel_axes = kernel_axes
    self.weight_dtype = weight_dtype
    self.dtype = dtype
    self.quant = quant
    self.rngs = rngs
    self.is_hash_routing = is_hash_routing
    self.use_bias_vl = use_bias_vl
    self.num_experts = self.config.num_experts if num_experts is None else num_experts
    self.num_experts_per_tok = self.config.num_experts_per_tok if num_experts_per_tok is None else num_experts_per_tok
    self.moe_expert_input_dim = (
        self.config.emb_dim if self.config.moe_expert_input_dim <= 0 else self.config.moe_expert_input_dim
    )

    # The router ('embed_router') has its own logical axis so a rule set can
    # replicate or shard it independently from the routed experts ('embed_moe').
    # NOTE: the name MoeBlock_0 is to ensure reverse compatibility with
    # existing checkpoints for routed experts.
    self.MoeBlock_0 = RoutedMoE(
        config=self.config,
        num_experts=self.num_experts,
        num_experts_per_tok=self.num_experts_per_tok,
        mesh=self.mesh,
        kernel_init=self.kernel_init,
        kernel_axes=("embed_router", None),
        intermediate_dim=self.config.moe_mlp_dim,
        dtype=self.config.dtype,
        weight_dtype=self.config.weight_dtype,
        quant=self.quant,
        rngs=self.rngs,
        is_hash_routing=self.is_hash_routing,
        use_bias_vl=self.use_bias_vl,
    )

    shared_expert_mlp_dim = maxtext_utils.get_shared_expert_mlp_dim(self.config)
    # DeepSeek-V4 clamps the shared expert's SwiGLU like the routed experts (apply_ffn_activation).
    clamp_shared = (
        getattr(self.config, "decoder_block", None)
        in (ctypes.DecoderBlockType.DEEPSEEK4, ctypes.DecoderBlockType.DEEPSEEK41)
        and self.config.mlp_activations_limit > 0.0
    )
    self.shared_experts = linears.MlpBlock(
        mesh=self.mesh,
        in_features=self.moe_expert_input_dim,
        intermediate_dim=self.config.shared_experts * shared_expert_mlp_dim,
        activations=self.config.mlp_activations,
        kernel_init=self.kernel_init,
        intermediate_dropout_rate=self.config.dropout_rate,
        dtype=self.config.dtype,
        weight_dtype=self.config.weight_dtype,
        config=self.config,
        quant=self.quant,
        act_quant_fn=deepseek41_quant.fp8_qdq if deepseek41_quant.enabled(self.config) else None,
        rngs=self.rngs,
        activations_limit=self.config.mlp_activations_limit if clamp_shared else None,
    )

  @property
  def routed_moe(self):
    return self.MoeBlock_0

  def __call__(
      self,
      inputs: jax.Array,
      original_inputs: jax.Array | None = None,
      gate_inputs: jax.Array | None = None,
      intermediate_sharding: NamedSharding | None = None,
      out_sharding: NamedSharding | None = None,
      input_ids: jax.Array | None = None,
      forced_routed_experts: jax.Array | None = None,
      token_mask: jax.Array | None = None,
      moe_qwag_weight_amax: tuple[jax.Array, jax.Array, jax.Array] | None = None,
      image_mask: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Executes both the routed experts and the shared expert block.

    Args:
      inputs: The input activations.
      original_inputs: The original pre-normalization inputs (unused by default).
      gate_inputs: Optional alternate inputs to feed into the routing gate.
      intermediate_sharding: Optional sharding spec for the shared experts intermediate output.
      out_sharding: Optional sharding spec for the final combined output.
      input_ids: Optional token IDs corresponding to the inputs, used strictly for Hash Routing
        in DeepSeek V4's early MoE layers.
      forced_routed_experts: Optional replayed expert ids, see `RoutedMoE.__call__`.
      token_mask: Optional (batch, sequence) bool, True for real tokens, see `RoutedMoE.__call__`. The shared
        experts are dense and need no mask.
      moe_qwag_weight_amax: Optional routed-expert weight amax for dynamic QWAG (see RoutedMoE).

    Returns:
      A tuple containing the combined MoE output (routed + shared),
      the load balance loss, and any routed bias updates.
    """
    routed_experts, load_balance_loss, moe_bias_updates = self.routed_moe(
        inputs,
        gate_inputs=gate_inputs,
        out_sharding=out_sharding,
        input_ids=input_ids,
        forced_routed_experts=forced_routed_experts,
        token_mask=token_mask,
        moe_qwag_weight_amax=moe_qwag_weight_amax,
        image_mask=image_mask,
    )
    shared_experts = self.shared_experts(
        inputs,
        intermediate_sharding=intermediate_sharding,
        out_sharding=out_sharding,
    )
    return routed_experts + shared_experts, load_balance_loss, moe_bias_updates


def _fp8_hoistable_weight_names(module: "RoutedMoE") -> tuple[str, ...]:
  """Returns the expert weights whose fake-quant absmax can be computed for the whole stack, () if none."""
  cfg = module.config
  if module.quant is not None:
    return ()
  if getattr(module, "wi_0_sparsity_module", None) is not None or (
      getattr(cfg, "weight_sparsity_n", None) and getattr(cfg, "weight_sparsity_m", None)
  ):
    return ()
  if cfg.prefuse_moe_weights:
    names, scales = ("wi", "wo"), ("wi_scale", "wo_scale")
  else:
    names, scales = ("wi_0", "wi_1", "wo"), ("wi_0_scale", "wi_1_scale", "wo_scale")
  if any(getattr(module, s, None) is not None for s in scales):
    return ()
  if any(not isinstance(getattr(module, n, None), nnx.Param) for n in names):
    return ()
  return names


def stacked_fp8_fake_quant_absmax(layers: nnx.Module, config, mode: str) -> tuple[list, list]:
  """Per-layer fp8 fake-quant absmax of every eligible RoutedMoE in a scanned layer stack, for the whole stack."""
  paths, values = [], []
  for path, node in nnx.iter_graph(layers):
    if not isinstance(node, RoutedMoE):
      continue
    names = _fp8_hoistable_weight_names(node)
    if not names:
      continue
    per_weight = {}
    for name in names:
      stacked = getattr(node, name).get_value()
      if stacked.ndim < 4:
        raise ValueError(f"moe_fp8_fake_quant_hoist expects scanned 3D expert weights, got {name} {stacked.shape}.")
      num_scan_axes = stacked.ndim - 3
      w = quantizations.dequantize_weight(jax.lax.stop_gradient(stacked), None, node.dtype)
      absmax = quantizations.stacked_per_channel_absmax(w, layer_axis=config.param_scan_axis)
      if mode in FP8_GATHER_MODES:
        scale_pspec = node._fp8_gathered_scale_pspec(name)  # pylint: disable=protected-access
        absmax = node._maybe_shard_with_pspec(  # pylint: disable=protected-access
            absmax, P(*((None,) * num_scan_axes), *scale_pspec)
        )
      per_weight[name] = absmax
    paths.append(path)
    values.append(per_weight)
  if paths:
    max_logging.log(
        f"moe_fp8_fake_quant_hoist={mode!r}: fp8 fake-quant absmax hoisted out of the layer scan for {len(paths)} "
        f"RoutedMoE x {sorted(values[0])} of {type(layers).__name__}, shapes "
        + ", ".join(f"{k}{tuple(v.shape)}" for k, v in sorted(values[0].items()))
    )
  return paths, values


@contextlib.contextmanager
def fp8_hoisted_absmax_attached(layer: nnx.Module, paths: list, values: list | None):
  """Attaches one layer's hoisted absmax (`values`, a scan slice) to its RoutedMoEs at `paths` for one call."""
  if not paths or values is None:
    yield
    return
  nodes = dict(nnx.iter_graph(layer))
  modules = [nodes[p] for p in paths]
  if len(modules) != len(values):
    raise ValueError(f"fp8_hoisted_absmax_attached: got {len(paths)} paths and {len(values)} values.")
  attached = []
  try:
    for module, per_weight in zip(modules, values, strict=True):
      setattr(module, FP8_HOISTED_ABSMAX_ATTR, Fp8HoistedAbsmax(per_weight))
      attached.append(module)
    yield
  finally:
    for module in attached:
      delattr(module, FP8_HOISTED_ABSMAX_ATTR)
