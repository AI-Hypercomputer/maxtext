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

"""Shared routed-expert execution, router replay, load-balancing stats, and overlap hooks.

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

For RL router replay and teacher-forced routing verification, optional
`forced_routed_experts` (integer shape `[..., num_experts_per_tok]`, where
`UNSET_ROUTED_EXPERT = -1` marks a padded/inactive slot) can be passed to
`route_top_k`, `apply_forced_routed_experts`, `MoEExecutor`, `routed_experts`,
or `routed_experts_fused`.

Resolving `PartitionSpec` axes from `Sharding` at construction avoids reading
`jax.typeof(x).sharding` at trace time, which reports replicated `P(None, ...)`
on `Auto` mesh axes inside `jax.jit` and `ScannedLayers`. Because `MoEExecutor`
is a frozen dataclass of hashable primitives, Flax NNX treats it as a static
attribute across `nnx.split`, `nnx.merge`, `jax.jit`, and layer scan transforms.
"""

from collections.abc import Callable
import dataclasses
import functools
import math
import types
from typing import Any, Literal

# pylint: disable=too-many-positional-arguments

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import qwix
from qwix import pallas as qpl

from maxtext.m3.configs.moe_config import (
    MoEConfig,
    MoEKernel,
    resolve_moe_kernel,
    unsupported_moe_settings,
)
from maxtext.m3.core import kernels
from maxtext.m3.core.sharding import MeshAxes, Sharding, TensorType, ambient_mesh_is_explicit, sharding_from_config

ExecutorKind = MoEKernel
SHARDED_EXECUTOR_KINDS: tuple[str, ...] = ("gmm_v2", "tokamax")
RouterScoring = Literal["softmax", "topk_softmax", "sigmoid"]

UNSET_ROUTED_EXPERT = -1

_COMBINE_DTYPE = jnp.float32
_TOKAMAX_M_ALIGN = 256
_DRHS_RAGGED_DOT_DIM_NUMS = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(((0,), (0,)), ((), ())),
    lhs_ragged_dimensions=(0,),
    rhs_group_dimensions=(),
)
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


def on_tensor_core(fn: Callable[..., Any], enabled: bool = True) -> Callable[..., Any]:
  """Pins `fn` to TensorCore (`_xla_compute_type='dense'`) so XLA does not auto-offload tiny ops to SparseCore.

  Uses `set_xla_metadata(_xla_compute_type="dense")` instead of `compute_on(compute_type="device")`,
  which hit `Encountered Call op during TPU lowering` inside `shard_map` + `value_and_grad` on
  `jax==0.12.0.1` / `libtpu==0.0.51` TPU CI. `set_xla_metadata` tags forward ops only and does not
  automatically propagate to autodiff transposes; differentiable callers should pair it with a
  `custom_vjp` (or detach auxiliary non-differentiated scales via `jax.lax.stop_gradient`).
  """
  if not enabled:
    return fn
  from jax.experimental import xla_metadata  # pylint: disable=import-outside-toplevel

  @functools.wraps(fn)
  def _wrapped(*args: Any, **kwargs: Any) -> Any:
    with xla_metadata.set_xla_metadata(_xla_compute_type="dense"):
      return fn(*args, **kwargs)

  return _wrapped


def on_any_sparse_core(fn: Callable[..., Any], enabled: bool = True) -> Callable[..., Any]:
  """Offloads `fn` to TPU SparseCore (`compute_type='tpu_sparsecore'`)."""
  if not enabled:
    return fn
  from jax.experimental.compute_on import compute_on  # pylint: disable=import-outside-toplevel

  return compute_on(
      fn,
      compute_type="tpu_sparsecore",
      out_memory_spaces=jax.memory.Space.Device,
  )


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


@jax.custom_vjp
def _backward_wgrad_tie(
    x: jax.Array,
    weights: tuple[jax.Array, ...],
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
  """Ties token input cotangents to expert weight cotangents in backward.

  Fencing `dx` with local expert weight gradients (`dw`) inside `shard_map`
  forces expert TGMM kernels to run immediately after `dx` grouped matmuls, so
  FSDP weight-gradient reduce-scatters overlap with the preceding sublayer's
  attention or linear-attention backward pass instead of queuing at block end.
  """
  return x, weights


def _backward_wgrad_tie_fwd(
    x: jax.Array,
    weights: tuple[jax.Array, ...],
) -> tuple[tuple[jax.Array, tuple[jax.Array, ...]], None]:
  return (x, weights), None


def _backward_wgrad_tie_bwd(
    _: None,
    cotangents: tuple[jax.Array, tuple[jax.Array, ...]],
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
  dx, dweights = jax.lax.optimization_barrier(cotangents)
  return dx, dweights


_backward_wgrad_tie.defvjp(_backward_wgrad_tie_fwd, _backward_wgrad_tie_bwd)


# ==============================================================================
# Router replay & forced_routed_experts helpers
# ==============================================================================


def valid_expert_mask(indices: jax.Array, num_experts: int) -> jax.Array:
  """Returns boolean mask where expert IDs are active (`0 <= id < num_experts`)."""
  return (indices >= 0) & (indices < int(num_experts))


def _validate_forced_routed_experts(
    forced_routed_experts: jax.Array,
    token_prefix: tuple[int, ...],
    top_k: int,
    num_experts: int,
) -> None:
  """Validates `forced_routed_experts` shape, integer dtype, and eager concrete ID range.

  Concrete (untraced) arrays with entries outside `[-1, num_experts)` raise
  `ValueError`; traced `jax.jit` arrays skip host value inspection and mask
  out-of-range entries to `-1` (`0.0` weight) via `valid_expert_mask`.
  """
  if num_experts < 1:
    raise ValueError(f"num_experts must be >= 1; got {num_experts}.")
  if top_k < 1:
    raise ValueError(f"top_k (num_experts_per_tok) must be >= 1; got {top_k}.")
  expected_shape = (*token_prefix, int(top_k))
  if forced_routed_experts.ndim != len(expected_shape) or tuple(forced_routed_experts.shape) != expected_shape:
    raise ValueError(
        f"forced_routed_experts shape {forced_routed_experts.shape} must match "
        f"(*token_prefix, num_experts_per_tok)={expected_shape}."
    )
  if jnp.issubdtype(forced_routed_experts.dtype, jnp.bool_) or not jnp.issubdtype(
      forced_routed_experts.dtype, jnp.integer
  ):
    raise ValueError(f"forced_routed_experts must have an integer dtype (not bool); got {forced_routed_experts.dtype}.")
  # Traced inputs are masked to UNSET_ROUTED_EXPERT via valid_expert_mask; skip to avoid dead reduce_min/max ops.
  if isinstance(forced_routed_experts, jax.core.Tracer) or not hasattr(forced_routed_experts, "min"):
    return
  try:
    if forced_routed_experts.size > 0:
      min_id = int(forced_routed_experts.min())
      max_id = int(forced_routed_experts.max())
      if min_id < UNSET_ROUTED_EXPERT or max_id >= int(num_experts):
        raise ValueError(f"forced_routed_experts entries must be in [-1, {num_experts}); got min={min_id}, max={max_id}.")
  except (jax.errors.ConcretizationTypeError, TypeError):
    pass


def apply_forced_routed_experts(
    scores: jax.Array,
    forced_routed_experts: jax.Array,
    *,
    norm_topk_prob: bool = False,
    routed_scaling_factor: float = 1.0,
    scores_are_logits: bool = False,
    eps: float = 0.0,
    dtype: Any | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Gathers and normalizes routing weights at `forced_routed_experts` indices.

  Args:
    scores: Full router probabilities or pre-softmax router logits of shape
      `[*token_prefix, num_experts]`.
    forced_routed_experts: Integer tensor of shape
      `[*token_prefix, num_experts_per_tok]` where `-1` (`UNSET_ROUTED_EXPERT`)
      denotes a padded/inactive expert slot.
    norm_topk_prob: Whether to normalize active slot weights by their sum.
    routed_scaling_factor: Multiplicative scaling factor applied after normalization.
    scores_are_logits: If True, applies masked `softmax` over gathered top-k
      logits (excluding `-1` padded slots from the softmax denominator).
    eps: Optional additive epsilon in the normalization denominator.
    dtype: Output dtype for `routing_weights` (defaults to `scores.dtype`).

  Returns:
    Tuple `(routing_weights, effective_indices)` of shape
    `[*token_prefix, num_experts_per_tok]`, where inactive slots have weight
    `0.0` and index `-1` (concrete out-of-range IDs outside `[-1, num_experts)`
    raise `ValueError`, whereas traced `jax.jit` arrays mask them to `-1` with
    `0.0` weight).
  """
  if scores.ndim < 2:
    raise ValueError(f"Expected scores with rank >= 2 ([..., num_experts]); got shape {scores.shape}.")
  num_experts = int(scores.shape[-1])
  token_prefix = tuple(scores.shape[:-1])
  if forced_routed_experts.ndim != scores.ndim:
    raise ValueError(
        f"forced_routed_experts rank ({forced_routed_experts.ndim}, shape={forced_routed_experts.shape}) "
        f"must match scores rank ({scores.ndim}, shape={scores.shape})."
    )
  top_k = int(forced_routed_experts.shape[-1])
  _validate_forced_routed_experts(forced_routed_experts, token_prefix, top_k, num_experts)

  valid_mask = valid_expert_mask(forced_routed_experts, num_experts)
  forced_idx = jnp.where(valid_mask, forced_routed_experts, UNSET_ROUTED_EXPERT).astype(jnp.int32)
  gather_idx = jnp.where(valid_mask, jnp.maximum(forced_idx, 0), 0)
  scores_f32 = scores.astype(jnp.float32)

  if scores_are_logits:
    gathered_logits = jnp.take_along_axis(scores_f32, gather_idx, axis=-1)
    has_valid = jnp.any(valid_mask, axis=-1, keepdims=True)
    masked_logits = jnp.where(valid_mask, gathered_logits, -jnp.inf)
    safe_logits = jnp.where(has_valid, masked_logits, 0.0)
    weights = jnp.where(valid_mask, jax.nn.softmax(safe_logits, axis=-1), jnp.zeros_like(gathered_logits))
  else:
    gathered_probs = jnp.take_along_axis(scores_f32, gather_idx, axis=-1)
    weights = jnp.where(valid_mask, gathered_probs, jnp.zeros_like(gathered_probs))

  if norm_topk_prob:
    denom = jnp.sum(weights, axis=-1, keepdims=True)
    denom_with_eps = denom + jnp.asarray(eps, dtype=denom.dtype) if eps > 0.0 else denom
    safe_denom = jnp.where(denom > 0, denom_with_eps, jnp.ones_like(denom))
    weights = weights / safe_denom

  if routed_scaling_factor != 1.0:
    weights = weights * jnp.asarray(routed_scaling_factor, dtype=weights.dtype)

  out_dtype = scores.dtype if dtype is None else dtype
  eff_indices = jnp.where(valid_mask, forced_idx, UNSET_ROUTED_EXPERT)
  return weights.astype(out_dtype), eff_indices


def route_top_k(  # public-api: shared router top-k helper for m3 models and router replay
    router_logits: jax.Array,
    top_k: int,
    *,
    scoring: RouterScoring = "softmax",
    norm_topk_prob: bool = False,
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: jax.Array | None = None,
    num_group: int = 1,
    topk_group: int = 1,
    eps: float = 0.0,
    forced_routed_experts: jax.Array | None = None,
    dtype: Any | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Computes `(routing_weights, router_indices, router_probs)` with optional router replay.

  Supports `"softmax"` (post-softmax top-k, e.g. Qwen3.8 / Gemma4),
  `"topk_softmax"` (pre-softmax top-k, e.g. GraniteMoE / Mixtral), and
  `"sigmoid"` (sigmoid with optional `e_score_correction_bias` and group-limited
  top-k, e.g. GLM-5 / DeepSeek-V4).
  """
  if router_logits.ndim < 2:
    raise ValueError(f"Expected router_logits with rank >= 2 ([..., num_experts]); got {router_logits.shape}.")
  num_experts = int(router_logits.shape[-1])
  if top_k < 1 or top_k > num_experts:
    raise ValueError(f"top_k ({top_k}) must be in [1, num_experts ({num_experts})].")
  if forced_routed_experts is not None:
    _validate_forced_routed_experts(
        forced_routed_experts,
        tuple(router_logits.shape[:-1]),
        top_k,
        num_experts,
    )

  out_dtype = router_logits.dtype if dtype is None else dtype
  logits_f32 = router_logits.astype(jnp.float32)

  if scoring == "softmax":
    router_probs = jax.nn.softmax(logits_f32, axis=-1)
    if forced_routed_experts is not None:
      weights, indices = apply_forced_routed_experts(
          router_probs,
          forced_routed_experts,
          norm_topk_prob=norm_topk_prob,
          routed_scaling_factor=routed_scaling_factor,
          scores_are_logits=False,
          eps=eps,
          dtype=out_dtype,
      )
      return weights, indices, router_probs
    top_vals, top_idx = jax.lax.top_k(router_probs, top_k)
  elif scoring == "topk_softmax":
    router_probs = jax.nn.softmax(logits_f32, axis=-1)
    if forced_routed_experts is not None:
      weights, indices = apply_forced_routed_experts(
          logits_f32,
          forced_routed_experts,
          norm_topk_prob=norm_topk_prob,
          routed_scaling_factor=routed_scaling_factor,
          scores_are_logits=True,
          eps=eps,
          dtype=out_dtype,
      )
      return weights, indices, router_probs
    top_logits, top_idx = jax.lax.top_k(logits_f32, top_k)
    top_vals = jax.nn.softmax(top_logits, axis=-1)
  elif scoring == "sigmoid":
    if num_group < 1 or (num_group > 1 and num_experts % num_group != 0):
      raise ValueError(f"num_experts ({num_experts}) must be divisible by num_group ({num_group}) >= 1.")
    if num_group > 1 and (topk_group < 1 or topk_group > num_group):
      raise ValueError(f"topk_group ({topk_group}) must be in [1, num_group ({num_group})].")
    if e_score_correction_bias is not None and (
        e_score_correction_bias.ndim > router_logits.ndim
        or jnp.broadcast_shapes(router_logits.shape, e_score_correction_bias.shape) != router_logits.shape
    ):
      raise ValueError(
          f"e_score_correction_bias shape {e_score_correction_bias.shape} must broadcast to {router_logits.shape}."
      )
    router_probs = jax.nn.sigmoid(logits_f32)
    if forced_routed_experts is not None:
      weights, indices = apply_forced_routed_experts(
          router_probs,
          forced_routed_experts,
          norm_topk_prob=norm_topk_prob,
          routed_scaling_factor=routed_scaling_factor,
          scores_are_logits=False,
          eps=eps,
          dtype=out_dtype,
      )
      return weights, indices, router_probs
    if e_score_correction_bias is not None:
      scores_for_choice = jax.lax.stop_gradient(router_probs + e_score_correction_bias.astype(jnp.float32))
    else:
      scores_for_choice = router_probs
    if num_group > 1:
      exp_per_group = num_experts // num_group
      prefix_shape = scores_for_choice.shape[:-1]
      grouped = jnp.reshape(scores_for_choice, (*prefix_shape, num_group, exp_per_group))
      group_k = min(2, exp_per_group) if e_score_correction_bias is not None else 1
      group_scores = jnp.sum(jax.lax.top_k(grouped, group_k)[0], axis=-1)
      _, group_idx = jax.lax.top_k(group_scores, topk_group)
      g_arange = jnp.arange(num_group, dtype=jnp.int32)
      bcast_shape = (1,) * len(prefix_shape) + (num_group, 1)
      group_mask = jnp.any(jnp.reshape(g_arange, bcast_shape) == group_idx[..., None, :], axis=-1)
      score_mask = jnp.repeat(group_mask, exp_per_group, axis=-1)
      masked_scores = jnp.where(score_mask, scores_for_choice, jnp.finfo(jnp.float32).min)
    else:
      masked_scores = scores_for_choice
    _, top_idx = jax.lax.top_k(masked_scores, top_k)
    top_vals = jnp.take_along_axis(router_probs, top_idx, axis=-1)
  else:
    raise ValueError(f"Unknown router scoring mode {scoring!r}; expected 'softmax', 'topk_softmax', or 'sigmoid'.")

  if norm_topk_prob:
    denom = jnp.sum(top_vals, axis=-1, keepdims=True)
    denom_with_eps = denom + jnp.asarray(eps, dtype=denom.dtype) if eps > 0.0 else denom
    safe_denom = jnp.where(denom > 0, denom_with_eps, jnp.ones_like(denom))
    top_vals = top_vals / safe_denom
  if routed_scaling_factor != 1.0:
    top_vals = top_vals * jnp.asarray(routed_scaling_factor, dtype=top_vals.dtype)
  return top_vals.astype(out_dtype), top_idx.astype(jnp.int32), router_probs


# ==============================================================================
# Permutation & grouped-matmul primitives
# ==============================================================================


@jax.custom_vjp
def _permute_rows_with_inv(inputs: jax.Array, perm: jax.Array, inv_perm: jax.Array) -> jax.Array:
  """Permutes axis 0 by bijection `perm` with gather-only inverse VJP reusing `inv_perm`."""
  del inv_perm
  return inputs[perm]


def _permute_rows_with_inv_fwd(
    inputs: jax.Array, perm: jax.Array, inv_perm: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  return inputs[perm], (perm, inv_perm)


def _permute_rows_with_inv_bwd(residuals: tuple[jax.Array, jax.Array], grad: jax.Array) -> tuple[jax.Array, None, None]:
  perm, inv_perm = residuals
  return _permute_rows_with_inv(grad, inv_perm, perm), None, None


_permute_rows_with_inv.defvjp(_permute_rows_with_inv_fwd, _permute_rows_with_inv_bwd)


def _permute_rows(inputs: jax.Array, perm: jax.Array, inv_perm: jax.Array | None = None) -> jax.Array:
  """Permutes axis 0 by bijection `perm` with gather-only inverse VJP."""
  if inv_perm is None:
    inv_perm = jnp.argsort(perm)
  return _permute_rows_with_inv(inputs, perm, inv_perm)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _gather_repeat_permute_rows(inputs: jax.Array, perm: jax.Array, inv_perm: jax.Array, top_k: int) -> jax.Array:
  """Fuses `jnp.repeat(inputs, top_k, axis=0)[perm]` with a gather+sum VJP.

  Avoids materializing the `(num_tokens * top_k, d_dim)` repeated tensor in forward
  and replaces the default float scatter-add + backward argsort with a single gather
  using `inv_perm` followed by a contiguous `(num_tokens, top_k, ...)` reduction.
  """
  del inv_perm
  if top_k == 1:
    return inputs[perm]
  return inputs[perm // top_k]


def _gather_repeat_permute_rows_fwd(
    inputs: jax.Array, perm: jax.Array, inv_perm: jax.Array, top_k: int
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  return _gather_repeat_permute_rows(inputs, perm, inv_perm, top_k), (perm, inv_perm)


def _gather_repeat_permute_rows_bwd(
    top_k: int, residuals: tuple[jax.Array, jax.Array], grad: jax.Array
) -> tuple[jax.Array, None, None]:
  perm, inv_perm = residuals
  unsorted = _permute_rows_with_inv(grad, inv_perm, perm)
  if top_k == 1:
    return unsorted, None, None
  num_tokens = perm.shape[0] // top_k
  return jnp.sum(jnp.reshape(unsorted, (num_tokens, top_k, *grad.shape[1:])), axis=1), None, None


_gather_repeat_permute_rows.defvjp(_gather_repeat_permute_rows_fwd, _gather_repeat_permute_rows_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _gather_token_slots(
    flat_x: jax.Array,
    perm: jax.Array,
    inv_perm_bwd: jax.Array,
    top_k: int,
    slot_major_bwd: bool,
) -> jax.Array:
  """Gathers token rows directly into expert-sorted slot order with scatter-free inverse VJP."""
  del inv_perm_bwd, slot_major_bwd
  return flat_x[perm // top_k]


def _gather_token_slots_fwd(
    flat_x: jax.Array,
    perm: jax.Array,
    inv_perm_bwd: jax.Array,
    top_k: int,
    slot_major_bwd: bool,
) -> tuple[jax.Array, tuple[jax.Array, int]]:
  """Forward rule for `_gather_token_slots`."""
  del slot_major_bwd
  return flat_x[perm // top_k], (inv_perm_bwd, flat_x.shape[0])


def _gather_token_slots_bwd(
    top_k: int,
    slot_major_bwd: bool,
    res: tuple[jax.Array, int],
    grad: jax.Array,
) -> tuple[jax.Array, None, None]:
  """Backward rule for `_gather_token_slots` using a single gather + sum."""
  inv_perm_bwd, num_tokens = res
  d_dim = grad.shape[1]
  d_slots = grad[inv_perm_bwd]
  if slot_major_bwd:
    d_flat_x = jnp.sum(jnp.reshape(d_slots, (top_k, num_tokens, d_dim)), axis=0)
  else:
    d_flat_x = jnp.sum(jnp.reshape(d_slots, (num_tokens, top_k, d_dim)), axis=1)
  return d_flat_x, None, None


_gather_token_slots.defvjp(_gather_token_slots_fwd, _gather_token_slots_bwd)


def _chunk_indices_from_ends(chunk_ends: jax.Array, out_len: int) -> jax.Array:
  """Computes `jnp.searchsorted(chunk_ends, jnp.arange(out_len), side='right')` in O(out_len) prefix sum."""
  if out_len <= 0:
    return jnp.zeros((0,), dtype=jnp.int32)
  clamped_ends = jnp.clip(chunk_ends.astype(jnp.int32), 0, out_len)
  delta = jnp.zeros((out_len + 1,), dtype=jnp.int32).at[clamped_ends].add(1)
  return jnp.cumsum(delta[:-1])


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def _ste_quantize_tokens(
    x_f32: jax.Array,
    qtype: Any,
    channelwise_axes: tuple[int, ...],
    calibration_method: str,
) -> qpl.QArray:
  """Quantizes `float32` token activations to `qpl.QArray` with exact STE backward (`g_qa.qvalue / scale`)."""
  return qpl.quantize(
      x_f32,
      qtype=qtype,
      channelwise_axes=channelwise_axes,
      calibration_method=calibration_method,
  )


def _ste_quantize_tokens_fwd(
    x_f32: jax.Array,
    qtype: Any,
    channelwise_axes: tuple[int, ...],
    calibration_method: str,
) -> tuple[qpl.QArray, jax.Array]:
  """Forward rule for `_ste_quantize_tokens`."""
  qa = _ste_quantize_tokens(x_f32, qtype, channelwise_axes, calibration_method)
  return qa, checkpoint_name(qa.scale, "moe_routing")


def _ste_quantize_tokens_bwd(
    qtype: Any,
    channelwise_axes: tuple[int, ...],
    calibration_method: str,
    scale: jax.Array,
    g_qa: qpl.QArray,
) -> tuple[jax.Array]:
  """STE backward rule dividing quantized cotangents by `scale`."""
  del qtype, channelwise_axes, calibration_method
  scale_f32 = scale.astype(jnp.float32)
  safe_scale = jnp.where(scale_f32 != 0.0, scale_f32, 1.0)
  g_x = jnp.where(scale_f32 != 0.0, g_qa.qvalue.astype(jnp.float32) / safe_scale, 0.0)
  return (g_x,)


_ste_quantize_tokens.defvjp(_ste_quantize_tokens_fwd, _ste_quantize_tokens_bwd)


def _window_token_scale(
    scale_1d: jax.Array,
    token_ids_sorted: jax.Array,
    count: jax.Array,
    cap: int,
    start: jax.Array | None = None,
) -> jax.Array:
  """Gathers per-token scales into a truncated `[cap]` ragged buffer (`0` past `count`)."""
  if start is not None:
    token_ids_sorted = jax.lax.dynamic_slice_in_dim(jnp.pad(token_ids_sorted, (0, cap)), start, cap, axis=0)
  valid = jnp.arange(cap, dtype=jnp.int32) < count
  safe_ids = jnp.where(valid, jnp.clip(token_ids_sorted, 0, scale_1d.shape[0] - 1), 0)
  return jnp.where(valid, scale_1d[safe_ids], jnp.zeros((), scale_1d.dtype))


@jax.custom_vjp
def _ste_quantize_routed_weight(w_local: jax.Array) -> qpl.QArray:
  """Quantizes local `[e_loc, K, N]` weights to `float8_e4m3fn` via per-`(expert, out_channel)` STE."""
  qa = qpl.quantize(
      w_local.astype(jnp.float32),
      qtype=jnp.float8_e4m3fn,
      channelwise_axes=(0, 2),
      calibration_method="absmax",
  )
  return qpl.QArray(qvalue=qa.qvalue, scale=jax.lax.stop_gradient(qa.scale))


def _ste_quantize_routed_weight_fwd(w_local: jax.Array) -> tuple[qpl.QArray, jax.Array]:
  """Forward rule for `_ste_quantize_routed_weight`."""
  return _ste_quantize_routed_weight(w_local), jnp.zeros((), dtype=w_local.dtype)


def _ste_quantize_routed_weight_bwd(dtype_proto: jax.Array, g_qa: qpl.QArray) -> tuple[jax.Array]:
  """Backward rule passing through unscaled `drhs` from `megablox.ops._gmm_bwd`."""
  return (g_qa.qvalue.astype(dtype_proto.dtype),)


_ste_quantize_routed_weight.defvjp(_ste_quantize_routed_weight_fwd, _ste_quantize_routed_weight_bwd)


def _ep_all_gather_aligned128(arr: jax.Array, ep_axis: str, *, is_tpu: bool = False) -> jax.Array:
  """All-gathers `arr` along axis 0 over `ep_axis` on TensorCore ICI in 128-lane minor tiles."""

  def _impl(x_in: jax.Array) -> jax.Array:
    flat = jnp.reshape(x_in, (-1,))
    n = flat.shape[0]
    n_pad = _align_up(n, 128)
    flat_pad = jnp.pad(flat, (0, n_pad - n)) if n_pad > n else flat
    ag_3d = jax.lax.all_gather(jnp.reshape(flat_pad, (n_pad // 128, 128)), ep_axis, axis=0, tiled=False)
    ep_count = ag_3d.shape[0]
    ag_2d = jnp.reshape(ag_3d, (ep_count, n_pad))
    if n_pad > n:
      ag_2d = ag_2d[:, :n]
    return jnp.reshape(ag_2d, (ep_count * x_in.shape[0], *x_in.shape[1:]))

  return on_tensor_core(_impl, is_tpu)(arr)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _ep_all_gather_weights_aligned128(
    arr: jax.Array,
    ep_axis: str,
    is_tpu: bool = False,
) -> jax.Array:
  """All-gathers routing weights on TensorCore in forward; `psum_scatter`s cotangents in 128-lane tiles in backward."""
  return _ep_all_gather_aligned128(arr, ep_axis, is_tpu=is_tpu)


def _ep_all_gather_weights_aligned128_fwd(
    arr: jax.Array,
    ep_axis: str,
    is_tpu: bool = False,
) -> tuple[jax.Array, tuple[tuple[int, ...], jax.Array]]:
  """Forward rule for `_ep_all_gather_weights_aligned128`."""
  return _ep_all_gather_weights_aligned128(arr, ep_axis, is_tpu), (arr.shape, jnp.zeros((), dtype=arr.dtype))


def _ep_all_gather_weights_aligned128_bwd(
    ep_axis: str,
    is_tpu: bool,
    res: tuple[tuple[int, ...], jax.Array],
    g_ag: jax.Array,
) -> tuple[jax.Array]:
  """Backward rule `psum_scatter`ing weight cotangents in 128-lane tiles."""
  del is_tpu
  orig_shape, dtype_proto = res
  orig_dtype = dtype_proto.dtype
  n_loc = math.prod(orig_shape)
  if n_loc == 0:
    return (jnp.zeros(orig_shape, dtype=orig_dtype),)
  ep_count = g_ag.size // n_loc
  n_pad = _align_up(n_loc, 1024)
  rs_dtype = g_ag.dtype if g_ag.dtype in (jnp.bfloat16, jnp.float32) else jnp.float32
  g_2d = jnp.reshape(g_ag.astype(rs_dtype), (ep_count, n_loc))
  g_pad = jnp.pad(g_2d, ((0, 0), (0, n_pad - n_loc))) if n_pad > n_loc else g_2d
  g_aligned = jnp.reshape(g_pad, (ep_count * (n_pad // 128), 128))
  g_loc_2d = jax.lax.psum_scatter(g_aligned, ep_axis, scatter_dimension=0, tiled=True)
  g_loc_flat = jnp.reshape(g_loc_2d, (n_pad,))[:n_loc]
  return (jnp.reshape(g_loc_flat, orig_shape).astype(orig_dtype),)


_ep_all_gather_weights_aligned128.defvjp(
    _ep_all_gather_weights_aligned128_fwd,
    _ep_all_gather_weights_aligned128_bwd,
)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def _ep_gather_tokens(
    x_loc: jax.Array,
    ep_axis: str,
    bwd_dtype: Any,
    bwd_on_tc: bool = False,
    after: Any = None,
) -> jax.Array:
  """All-gathers token payload (FP8 or BF16) over `ep_axis` in forward; `psum_scatter`s in `bwd_dtype` in backward."""
  del bwd_dtype, bwd_on_tc
  if after is not None:
    x_loc, _ = jax.lax.optimization_barrier((x_loc, jax.lax.stop_gradient(after)))
  return jax.lax.all_gather(x_loc, ep_axis, axis=0, tiled=True)


def _ep_gather_tokens_fwd(
    x_loc: jax.Array,
    ep_axis: str,
    bwd_dtype: Any,
    bwd_on_tc: bool = False,
    after: Any = None,
) -> tuple[jax.Array, None]:
  """Forward rule for `_ep_gather_tokens`."""
  return _ep_gather_tokens(x_loc, ep_axis, bwd_dtype, bwd_on_tc, after), None


def _ep_gather_tokens_bwd(
    ep_axis: str,
    bwd_dtype: Any,
    bwd_on_tc: bool,
    _: None,
    g_ag: jax.Array,
) -> tuple[jax.Array, None]:
  """Backward rule `psum_scatter`ing gathered token cotangents."""
  g_cast = g_ag.astype(bwd_dtype)

  def _rs_fn(arr: jax.Array) -> jax.Array:
    return jax.lax.psum_scatter(arr, ep_axis, scatter_dimension=0, tiled=True)

  if bwd_on_tc:
    return on_tensor_core(_rs_fn, True)(g_cast), None
  return _rs_fn(g_cast), None


_ep_gather_tokens.defvjp(_ep_gather_tokens_fwd, _ep_gather_tokens_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _ep_combine_tokens(
    y_ag: jax.Array,
    ep_axis: str,
    use_fp8_bwd: bool,
    is_tpu: bool = False,
    fwd_on_tc: bool = False,
) -> jax.Array:
  """Reduce-scatters EP partial token sums in forward; rowwise-`e5m2` (or BF16) `all_gather`s cotangents in backward."""
  del use_fp8_bwd

  def _rs_fn(arr: jax.Array) -> jax.Array:
    return jax.lax.psum_scatter(arr, ep_axis, scatter_dimension=0, tiled=True)

  if fwd_on_tc and is_tpu:
    return on_tensor_core(_rs_fn, True)(y_ag)
  return _rs_fn(y_ag)


def _ep_combine_tokens_fwd(
    y_ag: jax.Array,
    ep_axis: str,
    use_fp8_bwd: bool,
    is_tpu: bool = False,
    fwd_on_tc: bool = False,
) -> tuple[jax.Array, None]:
  """Forward rule for `_ep_combine_tokens`."""
  return _ep_combine_tokens(y_ag, ep_axis, use_fp8_bwd, is_tpu, fwd_on_tc), None


def _ep_combine_tokens_bwd(
    ep_axis: str,
    use_fp8_bwd: bool,
    is_tpu: bool,
    fwd_on_tc: bool,
    _: None,
    g_loc: jax.Array,
) -> tuple[jax.Array]:
  """Backward rule all-gathering combined token cotangents in FP8 `e5m2` or BF16."""
  del fwd_on_tc
  if not use_fp8_bwd:
    return (jax.lax.all_gather(g_loc, ep_axis, axis=0, tiled=True),)
  g_qa = qpl.quantize(
      g_loc.astype(jnp.float32),
      qtype=jnp.float8_e5m2,
      channelwise_axes=(0,),
      calibration_method="absmax",
  )
  qval_ag = jax.lax.all_gather(g_qa.qvalue, ep_axis, axis=0, tiled=True)
  scale_ag_1d = _ep_all_gather_aligned128(jax.lax.stop_gradient(jnp.reshape(g_qa.scale, (-1,))), ep_axis, is_tpu=is_tpu)
  scale_ag = jnp.reshape(scale_ag_1d, (qval_ag.shape[0],) + (1,) * (qval_ag.ndim - 1))
  return ((qval_ag.astype(jnp.float32) * scale_ag).astype(g_loc.dtype),)


_ep_combine_tokens.defvjp(_ep_combine_tokens_fwd, _ep_combine_tokens_bwd)


def _cpu_qarray_gmm(
    lhs: jax.Array | qpl.QArray,
    rhs: jax.Array | qpl.QArray,
    group_sizes: jax.Array,
    preferred_element_type: Any,
    *,
    moe_fp8: bool,
    out_is_3d: bool,
) -> jax.Array:
  """CPU reference mirroring `megablox.ops.gmm` (`use_gmm_v2=True`) QArray scale & `e5m2` backward semantics."""
  lhs_is_qa = isinstance(lhs, qpl.QArray)
  rhs_is_qa = isinstance(rhs, qpl.QArray)

  @jax.custom_vjp
  def _impl(l_in: Any, r_in: Any, gs: jax.Array) -> jax.Array:
    lv = l_in.qvalue if lhs_is_qa else l_in
    rv = r_in.qvalue if rhs_is_qa else r_in
    m = lv.shape[0]
    k = rv.shape[1]
    n = rv.shape[2]
    l_mat = jnp.reshape(lv, (m, k)).astype(jnp.float32)
    l_scale_dyn = None
    if not lhs_is_qa and moe_fp8:
      lq_fwd = qpl.quantize(l_mat, qtype=jnp.float8_e4m3fn, channelwise_axes=(0,), calibration_method="absmax")
      l_mat = lq_fwd.qvalue.astype(jnp.float32)
      l_scale_dyn = lq_fwd.scale.astype(jnp.float32)
    out = jax.lax.ragged_dot(l_mat, rv.astype(jnp.float32), gs.astype(jnp.int32))
    if rhs_is_qa:
      rs_row = jnp.repeat(jnp.squeeze(r_in.scale, axis=1).astype(jnp.float32), gs, axis=0, total_repeat_length=m)
      out = out * rs_row
    elif moe_fp8:
      rq = qpl.quantize(
          rv.astype(jnp.float32), qtype=jnp.float8_e4m3fn, channelwise_axes=(0, 2), calibration_method="absmax"
      )
      out = jax.lax.ragged_dot(l_mat, rq.qvalue.astype(jnp.float32), gs.astype(jnp.int32))
      out = out * jnp.repeat(jnp.squeeze(rq.scale, axis=1).astype(jnp.float32), gs, axis=0, total_repeat_length=m)
    if lhs_is_qa:
      out = out * jnp.reshape(l_in.scale.astype(jnp.float32), (m, 1))
    elif l_scale_dyn is not None:
      out = out * l_scale_dyn
    out_cast = out.astype(preferred_element_type)
    if out_is_3d:
      return jnp.reshape(out_cast, (m, n // 128, 128))
    return out_cast

  def _fwd(l_in: Any, r_in: Any, gs: jax.Array):
    return _impl(l_in, r_in, gs), (l_in, r_in, gs)

  def _bwd(res: Any, grad: jax.Array):
    l_in, r_in, gs = res
    lv = l_in.qvalue if lhs_is_qa else l_in
    rv = r_in.qvalue if rhs_is_qa else r_in
    m = lv.shape[0]
    k = rv.shape[1]
    n = rv.shape[2]
    g2d = jnp.reshape(grad, (m, n)).astype(jnp.float32)
    dlhs_dout = g2d
    drhs_dout = g2d
    if rhs_is_qa:
      rs_row = jnp.repeat(jnp.squeeze(r_in.scale, axis=1).astype(jnp.float32), gs, axis=0, total_repeat_length=m)
      dlhs_dout = dlhs_dout * rs_row
    if lhs_is_qa:
      drhs_dout = drhs_dout * jnp.reshape(l_in.scale.astype(jnp.float32), (m, 1))
    elif moe_fp8:
      lq = qpl.quantize(
          jnp.reshape(lv, (m, k)).astype(jnp.float32),
          qtype=jnp.float8_e4m3fn,
          channelwise_axes=(0,),
          calibration_method="absmax",
      )
      lv = jnp.reshape(lq.qvalue, lv.shape)
      drhs_dout = drhs_dout * lq.scale
    if moe_fp8:
      dlq = qpl.quantize(dlhs_dout, qtype=jnp.float8_e5m2, channelwise_axes=(0,), calibration_method="absmax")
      drq = qpl.quantize(drhs_dout, qtype=jnp.float8_e5m2, channelwise_axes=(1,), calibration_method="absmax")
      dlhs_dout = dlq.qvalue.astype(jnp.float32) * dlq.scale
      drhs_dout = drq.qvalue.astype(jnp.float32) * drq.scale
    dlhs_2d = jax.lax.ragged_dot(dlhs_dout, jnp.swapaxes(rv.astype(jnp.float32), 1, 2), gs.astype(jnp.int32))
    dlhs = jnp.reshape(dlhs_2d.astype(preferred_element_type), lv.shape)
    drhs = jax.lax.ragged_dot_general(
        jnp.reshape(lv, (m, k)).astype(jnp.float32),
        drhs_dout,
        gs.astype(jnp.int32),
        _DRHS_RAGGED_DOT_DIM_NUMS,
    ).astype(preferred_element_type)
    if lhs_is_qa:
      dlhs = dlhs * jnp.reshape(l_in.scale, (m, *([1] * (dlhs.ndim - 1)))).astype(dlhs.dtype)
      dlhs_out: Any = qpl.QArray(
          qvalue=dlhs,
          scale=jnp.zeros_like(l_in.scale),
          zero_point=jnp.zeros_like(l_in.zero_point) if l_in.zero_point is not None else None,
          qtype=l_in.qtype,
      )
    else:
      dlhs_out = dlhs
    if rhs_is_qa:
      drhs_out: Any = qpl.QArray(
          qvalue=drhs,
          scale=jnp.zeros_like(r_in.scale),
          zero_point=jnp.zeros_like(r_in.zero_point) if r_in.zero_point is not None else None,
          qtype=r_in.qtype,
      )
    else:
      drhs_out = drhs
    return dlhs_out, drhs_out, None

  _impl.defvjp(_fwd, _bwd)
  return _impl(lhs, rhs, group_sizes)


def _pick_gmm_v2_tile(dim: int, *, max_tile: int = 1024) -> int:
  """Picks the largest 128-aligned divisor of `dim` up to `max_tile` (preserves 3D fuser 1024 alignment)."""
  if dim <= 128:
    return max(128, dim)
  if dim <= max_tile and dim % 128 == 0:
    return dim
  for cand in range((min(max_tile, dim) // 128) * 128, 0, -128):
    if dim % cand == 0:
      return cand
  return min(max_tile, (dim // 128) * 128)


def _gmm_fp8_or_ref(
    lhs: jax.Array | qpl.QArray,
    rhs: jax.Array | qpl.QArray,
    group_sizes: jax.Array,
    preferred_element_type: Any,
    *,
    moe_fp8: bool,
    is_tpu: bool,
    out_is_3d: bool = False,
    backend: str = "gmm_v2",
) -> jax.Array:
  """Dispatches pre-quantized `QArray` (or 3D/BF16) grouped matmul to upstream Tokamax on TPU or CPU ref."""
  if not is_tpu:
    return _cpu_qarray_gmm(lhs, rhs, group_sizes, preferred_element_type, moe_fp8=moe_fp8, out_is_3d=out_is_3d)
  if (
      not moe_fp8
      and not out_is_3d
      and not isinstance(lhs, qpl.QArray)
      and not isinstance(rhs, qpl.QArray)
      and lhs.ndim == 2
  ):
    return grouped_matmul(
        lhs,
        rhs,
        group_sizes,
        backend=backend,
        is_tpu=True,
        preferred_element_type=preferred_element_type,
    )
  from maxtext.kernels.megablox import ops as megablox_ops  # pylint: disable=import-outside-toplevel

  orig_m = (lhs.qvalue if isinstance(lhs, qpl.QArray) else lhs).shape[0]
  padded_m = _align_up(orig_m, _TOKAMAX_M_ALIGN)
  pad_rows = padded_m - orig_m
  if pad_rows > 0:
    if isinstance(lhs, qpl.QArray):
      pq = jnp.pad(lhs.qvalue, ((0, pad_rows), *([(0, 0)] * (lhs.qvalue.ndim - 1))))
      ps = jnp.pad(lhs.scale, ((0, pad_rows), *([(0, 0)] * (lhs.scale.ndim - 1)))) if lhs.scale.size > 1 else lhs.scale
      lhs_in: jax.Array | qpl.QArray = dataclasses.replace(lhs, qvalue=pq, scale=ps)
    else:
      lhs_in = jnp.pad(lhs, ((0, pad_rows), *([(0, 0)] * (lhs.ndim - 1))))
  else:
    lhs_in = lhs

  lhs_arr = lhs_in.qvalue if isinstance(lhs_in, qpl.QArray) else lhs_in
  rhs_arr = rhs.qvalue if isinstance(rhs, qpl.QArray) else rhs
  k_dim = lhs_arr.shape[1] * lhs_arr.shape[2] if lhs_arr.ndim == 3 else lhs_arr.shape[1]
  n_dim = rhs_arr.shape[2]
  tm = min(256, padded_m)
  tk = _pick_gmm_v2_tile(k_dim)
  tn = _pick_gmm_v2_tile(n_dim)
  tiling = (tm, tk, tn, tm, tn, tk, tm, tk, tn)

  quant_rule = (
      qwix.QtRule(
          module_path=".*",
          weight_qtype=jnp.float8_e4m3fn,
          act_qtype=jnp.float8_e4m3fn,
          bwd_qtype=jnp.float8_e5m2,
          weight_calibration_method="absmax",
          act_calibration_method="absmax",
          bwd_calibration_method="absmax",
          disable_channelwise_axes=False,
          op_names=("gmm",),
      )
      if moe_fp8
      else None
  )
  out = megablox_ops.gmm(
      lhs_in,
      rhs,
      group_sizes.astype(jnp.int32),
      preferred_element_type=preferred_element_type,
      tiling=tiling,
      use_qwix_quantization=moe_fp8,
      qwix_rule=quant_rule,
      use_tokamax_backend=True,
      use_gmm_v2=True,
      use_gmm_v2_heuristic_tiling=False,
      use_dlhs_transpose_rhs=True,
      out_is_3d=out_is_3d,
  )
  return out[:orig_m] if pad_rows > 0 else out


@jax.custom_vjp
def _window_gather_rows(
    x_ag: jax.Array,
    token_ids_win: jax.Array,
    valid_mask: jax.Array,
) -> jax.Array:
  """Gathers `x_ag[token_ids_win]` on valid window rows, propagating full-precision cotangents for FP8 primals."""
  safe_tok = jnp.where(valid_mask, token_ids_win, 0)
  bcast = valid_mask.reshape(valid_mask.shape[0], *([1] * (x_ag.ndim - 1)))
  return jnp.where(bcast, x_ag[safe_tok], jnp.zeros((), x_ag.dtype))


def _window_gather_rows_fwd(
    x_ag: jax.Array,
    token_ids_win: jax.Array,
    valid_mask: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, int]]:
  return _window_gather_rows(x_ag, token_ids_win, valid_mask), (token_ids_win, valid_mask, x_ag.shape[0])


def _window_gather_rows_bwd(
    res: tuple[jax.Array, jax.Array, int],
    g_sorted: jax.Array,
) -> tuple[jax.Array, None, None]:
  token_ids_win, valid_mask, n_tok = res
  safe_tok = jnp.where(valid_mask, token_ids_win, 0)
  bcast = valid_mask.reshape(valid_mask.shape[0], *([1] * (g_sorted.ndim - 1)))
  g_valid = jnp.where(bcast, g_sorted, jnp.zeros((), g_sorted.dtype))
  dx_ag = jnp.zeros((n_tok, *g_sorted.shape[1:]), dtype=g_sorted.dtype).at[safe_tok].add(g_valid)
  return dx_ag, None, None


_window_gather_rows.defvjp(_window_gather_rows_fwd, _window_gather_rows_bwd)


def _clamp_group_sizes_to_cap(gs: jax.Array, cap: int) -> jax.Array:
  """Clamps cumulative per-expert counts to buffer capacity `cap`."""
  cumsum = jnp.cumsum(gs.astype(jnp.int32))
  clamped_end = jnp.minimum(cumsum, cap)
  clamped_start = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), clamped_end[:-1]])
  return (clamped_end - clamped_start).astype(jnp.int32)


def _tag_disp_ep(arr: jax.Array, disp_ep_tags: tuple[str, ...]) -> jax.Array:
  """Applies each configured post-dispatch checkpoint tag in `disp_ep_tags`."""
  for tag in disp_ep_tags:
    arr = checkpoint_name(arr, tag)
  return arr


# ==============================================================================
# W4A16 MXFP4 expert weights (`qwix.QArray`, block-32 scales)
# ==============================================================================


def _is_qarray(w: Any) -> bool:
  """Returns True when `w` is a `qwix.QArray`."""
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
  """Calls `fn(*args)` and raises `NotImplementedError` on differentiation (CPU fallback matches TPU)."""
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
  eff_prec = _matmul_precision(lhs.dtype) if precision is None else precision
  rhs_norm = _normalize_mxfp4_weight(rhs)
  force_fp32 = eff_prec == jax.lax.Precision.HIGHEST or jnp.dtype(lhs.dtype) == jnp.dtype(jnp.float32)
  if force_fp32:
    # Public `tokamax.ragged_dot` defers Op lowering outside `default_matmul_precision`
    # and `gmm_v2` ignores `precision=`, matching `_pallas_grouped_matmul`.
    gmm_v2, _ = _load_gmm_v2_backends()
    with _pallas_matmul_precision_context(lhs.dtype, force_fp32=True):
      return gmm_v2.gmm_v2(
          lhs=lhs,
          rhs=rhs_norm.qvalue,
          group_sizes=group_sizes,
          rhs_scale=jnp.expand_dims(rhs_norm.scale, axis=2),
          preferred_element_type=out_dtype,
          maybe_quantize_lhs=False,
          rhs_quant_dtype=jnp.float4_e2m1fn,
      )

  import tokamax  # pylint: disable=import-outside-toplevel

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


_pallas_matmul_precision_context = kernels._pallas_matmul_precision_context  # pylint: disable=protected-access
_load_gmm_v2_backends = kernels._load_gmm_v2_backends  # pylint: disable=protected-access
_pallas_grouped_matmul = kernels._pallas_grouped_matmul  # pylint: disable=protected-access


def grouped_matmul(
    lhs: jax.Array,
    rhs: Any,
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
  if not _is_qarray(rhs):
    return kernels.grouped_matmul(
        lhs,
        rhs,
        group_sizes,
        backend=backend,
        is_tpu=is_tpu,
        preferred_element_type=preferred_element_type,
        precision=precision,
        cast_tangent_dtypes=cast_tangent_dtypes,
    )
  if backend not in ("ragged_dot", "gmm_v2", "tokamax"):
    raise ValueError(f"Unknown grouped matmul backend {backend!r}; expected 'ragged_dot', 'gmm_v2', or 'tokamax'.")
  _validate_mxfp4_weight(rhs, "rhs")
  eff_prec = _matmul_precision(lhs.dtype) if precision is None else precision
  out_dtype = jnp.dtype(lhs.dtype if preferred_element_type is None else preferred_element_type)
  group_sizes_i32 = group_sizes.astype(jnp.int32)
  valid_rows = (jnp.arange(lhs.shape[0], dtype=jnp.int32) < jnp.sum(group_sizes_i32))[:, None]
  lhs_safe = jnp.where(valid_rows, lhs, jnp.zeros((), dtype=lhs.dtype))
  if backend != "ragged_dot" and is_tpu:
    matmul = functools.partial(_mxfp4_tpu_ragged_dot, out_dtype=out_dtype, precision=eff_prec)
  else:

    def matmul(lhs_in: jax.Array, rhs_in: Any, sizes: jax.Array) -> jax.Array:
      rhs_deq = _dequantize_mxfp4(rhs_in.qvalue, rhs_in.scale, lhs_in.dtype)
      out = jax.lax.ragged_dot(lhs_in, rhs_deq, sizes, precision=eff_prec, preferred_element_type=jnp.float32)
      return out.astype(out_dtype)

  out = _forward_only_w4a16(matmul, lhs_safe, rhs, group_sizes_i32)
  return jnp.where(valid_rows, out, jnp.zeros((), dtype=out_dtype))


# ==============================================================================
# Executor descriptor & config resolution
# ==============================================================================


def _validate_ragged_sort_kernel(kind: ExecutorKind, use_ragged_sort: bool) -> None:
  """Rejects `use_ragged_sort=True` on kernels that do not use SparseCore ragged sort."""
  if use_ragged_sort and kind not in SHARDED_EXECUTOR_KINDS:
    raise ValueError(f"use_ragged_sort=True requires a sharded kernel (gmm_v2 or tokamax); got kind={kind!r}.")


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
  disp_ep_tags: tuple[str, ...] = ("moe_disp_ep",)
  bwd_wgrad_overlap: bool = False
  ep_allgather_tc: bool = False
  moe_fp8: bool = False
  ep_combine_mode: str = "auto"
  row_scale_placement: str = "tc"
  tc_3d_gmm: bool = False
  tc_ragged_flatten_block_size: int = 0
  # Three-state contract (do not normalize () -> None): None = same as experts,
  # () = explicitly unsharded weights distinct from experts, non-empty = explicit axes.
  weight_experts: MeshAxes = None

  def __post_init__(self) -> None:
    _validate_dropless_buffer_factor(self.dropless_buffer_factor)
    if self.ragged_buffer_factor > 0.0 and self.dropless_buffer_factor > 0.0:
      raise ValueError("ragged_buffer_factor > 0 and dropless_buffer_factor > 0 cannot both be set.")
    if self.capacity_factor > 0.0 and self.dropless_buffer_factor > 0.0:
      raise ValueError("capacity_factor > 0 and dropless_buffer_factor > 0 cannot both be set.")
    _validate_ragged_sort_kernel(self.kind, self.use_ragged_sort)
    if self.bwd_wgrad_overlap and self.kind == "dense":
      raise ValueError("moe_bwd_wgrad_overlap=True requires sparse_matmul=True.")
    if (self.ep_allgather_tc or self.moe_fp8) and self.kind != "gmm_v2":
      raise ValueError(f"ep_allgather_tc / moe_fp8 requires kind='gmm_v2'; got kind={self.kind!r}.")
    if self.ep_combine_mode not in ("auto", "tensorcore"):
      raise ValueError(f"ep_combine_mode must be 'auto' or 'tensorcore'; got {self.ep_combine_mode!r}.")
    if self.row_scale_placement not in ("tc", "auto", "sc"):
      raise ValueError(f"row_scale_placement must be 'tc', 'auto', or 'sc'; got {self.row_scale_placement!r}.")
    if (
        isinstance(self.tc_ragged_flatten_block_size, bool)
        or not isinstance(self.tc_ragged_flatten_block_size, int)
        or self.tc_ragged_flatten_block_size < 0
    ):
      raise ValueError(
          f"tc_ragged_flatten_block_size must be a non-negative int; got {self.tc_ragged_flatten_block_size!r}."
      )
    if self.tc_3d_gmm and not self.ep_allgather_tc:
      raise ValueError("tc_3d_gmm=True requires ep_allgather_tc=True in m3 MoE.")
    if self.tc_ragged_flatten_block_size > 0 and not self.ep_allgather_tc:
      raise ValueError("tc_ragged_flatten_block_size > 0 requires ep_allgather_tc=True in m3 MoE.")

  @classmethod
  def from_settings(
      cls,
      moe: MoEConfig,
      *,
      sharding: Sharding,
      allow_sharded_ragged_dot: bool = False,
  ) -> "MoEExecutor":
    """Builds the executor from typed `MoEConfig` settings and the model's `sharding`.

    `moe.kernel` must already be resolved (None means "family default", which the caller picks). Refuses
    `ragged_dot` when the active mesh shards experts or the expert MLP, unless the family runs `ragged_dot` inside
    its own `shard_map` (`allow_sharded_ragged_dot`).

    Only the active mesh is checked: there is no config here to read EP / TP sizes (or their `-1` auto-fill) from.
    Callers must build under the training mesh (`create_model` enters the mesh it is given) or check the config
    first; `moe_from_config` runs `validate_moe_config` on the legacy config before calling this.
    """
    if moe.kernel is None:
      raise ValueError("MoEConfig.kernel is None; resolve it to the model family's default kernel first.")
    _validate_ragged_sort_kernel(moe.kernel, moe.use_ragged_sort)
    common = {
        "capacity_factor": -1.0 if moe.capacity_factor is None else moe.capacity_factor,
        "ragged_buffer_factor": -1.0 if moe.ragged_buffer_factor is None else moe.ragged_buffer_factor,
        "dropless_buffer_factor": -1.0 if moe.dropless_buffer_factor is None else moe.dropless_buffer_factor,
    }
    if moe.kernel == "dense":
      if moe.bwd_wgrad_overlap:
        raise ValueError("bwd_wgrad_overlap=True requires a non-dense kernel (sparse_matmul=True).")
      if moe.ep_allgather_tc or moe.fp8:
        raise ValueError("ep_allgather_tc / fp8 requires kernel='gmm_v2'.")
      return cls(kind="dense", **common)
    if moe.kernel == "ragged_dot":
      if moe.ep_allgather_tc or moe.fp8:
        raise ValueError("ep_allgather_tc / fp8 requires kernel='gmm_v2'.")
      if not allow_sharded_ragged_dot:
        # No legacy config here: only the active mesh and the expert weight layout decide.
        _require_sharded_gmm_for_ep_or_tp(None, mesh=_active_mesh_or_none(), sharding=sharding)
      return cls(kind="ragged_dot", bwd_wgrad_overlap=moe.bwd_wgrad_overlap, **common)
    if (moe.ep_allgather_tc or moe.fp8) and moe.kernel != "gmm_v2":
      raise ValueError(f"ep_allgather_tc / fp8 requires kernel='gmm_v2'; got {moe.kernel!r}.")
    tokens_spec = sharding("moe_tokens", ("batch", "length", "embed"), TensorType.ACTIVATION)
    wi_spec = sharding("wi_0", ("experts", "expert_embed", "expert_mlp"), TensorType.WEIGHT)
    weight_experts: MeshAxes = None
    try:
      act_experts = sharding("moe_act", ("experts",), TensorType.ACTIVATION)[0]
      raw_act_experts = sharding.map_axis("experts", "moe_act", TensorType.ACTIVATION)
      if act_experts is None and wi_spec[0] is not None and raw_act_experts is None:
        # Strategies leaving activation "experts" unmapped (e.g. Glm5Sharding) dispatch on wi_spec[0].
        act_experts = wi_spec[0]
      elif wi_spec[0] != act_experts and (
          kernels.mesh_axis_names(sharding.map_axis("experts", "wi_0", TensorType.WEIGHT))
          != kernels.mesh_axis_names(raw_act_experts)
      ):
        weight_experts = () if wi_spec[0] is None else wi_spec[0]
    except KeyError:
      # Model-specific Sharding strategies (e.g. GraniteMoeSharding) only map "experts" on WEIGHT.
      act_experts = wi_spec[0]
    return cls(
        kind=moe.kernel,
        batch=tokens_spec[0],
        experts=act_experts,
        mlp=wi_spec[2],
        use_ragged_sort=moe.use_ragged_sort,
        length=tokens_spec[1],
        bwd_wgrad_overlap=moe.bwd_wgrad_overlap,
        ep_allgather_tc=moe.ep_allgather_tc,
        moe_fp8=moe.fp8,
        ep_combine_mode=moe.ep_combine_mode,
        row_scale_placement=moe.row_scale_placement,
        tc_3d_gmm=moe.tc_ragged_3d_gmm,
        tc_ragged_flatten_block_size=moe.tc_ragged_flatten_block_size,
        weight_experts=weight_experts,
        **common,
    )

  def __call__(
      self,
      x: jax.Array,
      weights: jax.Array,
      indices: jax.Array | None,
      wi_0: jax.Array,
      wi_1: jax.Array,
      wo: jax.Array,
      forced_routed_experts: jax.Array | None = None,
      *,
      activation: Callable[[jax.Array], jax.Array] = jax.nn.silu,
      swiglu_limit: float | None = None,
      gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
      router_probs: jax.Array | None = None,
      norm_topk_prob: bool = False,
      routed_scaling_factor: float = 1.0,
      scores_are_logits: bool = False,
      eps: float = 0.0,
  ) -> jax.Array:
    """Executes routed experts with separate `(wi_0, wi_1, wo)` projections."""
    return routed_experts(
        x,
        weights,
        indices,
        wi_0,
        wi_1,
        wo,
        forced_routed_experts=forced_routed_experts,
        executor=self,
        activation=activation,
        swiglu_limit=swiglu_limit,
        gated_activation=gated_activation,
        router_probs=router_probs,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        scores_are_logits=scores_are_logits,
        eps=eps,
    )

  def fused(
      self,
      x: jax.Array,
      weights: jax.Array,
      indices: jax.Array | None,
      gate_up_proj: jax.Array,
      down_proj: jax.Array,
      forced_routed_experts: jax.Array | None = None,
      *,
      activation: Callable[[jax.Array], jax.Array] = jax.nn.silu,
      swiglu_limit: float | None = None,
      gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
      router_probs: jax.Array | None = None,
      norm_topk_prob: bool = False,
      routed_scaling_factor: float = 1.0,
      scores_are_logits: bool = False,
      eps: float = 0.0,
  ) -> jax.Array:
    """Executes routed experts with 3D `(E, D, 2*M)` or 4D `(E, D, 2, M)` `gate_up_proj`."""
    return routed_experts_fused(
        x,
        weights,
        indices,
        gate_up_proj,
        down_proj,
        forced_routed_experts=forced_routed_experts,
        executor=self,
        activation=activation,
        swiglu_limit=swiglu_limit,
        gated_activation=gated_activation,
        router_probs=router_probs,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        scores_are_logits=scores_are_logits,
        eps=eps,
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


def _resolve_executor_kind(config: Any) -> ExecutorKind:
  """Resolves `MoEExecutor.kind` following legacy MoE backend flag precedence."""
  # Legacy precedence (`layers/moe.py:3098-3189`, `megablox/ops.py:320-346`, `configs/types.py:7956`):
  # `sparse_matmul=False` runs dense einsum; `use_gmm_v2` requires `use_tokamax_gmm`; `use_tokamax_gmm=True`
  # selects `"gmm_v2"` when `use_gmm_v2=True` else `"tokamax"` (even if `megablox=True`); `megablox=True` without
  # `use_tokamax_gmm` selects the legacy Megablox kernel, which m3 refuses rather than remapping to `gmm_v2`.
  kind = resolve_moe_kernel(
      sparse_matmul=bool(getattr(config, "sparse_matmul", True)),
      megablox=bool(getattr(config, "megablox", False)),
      use_tokamax_gmm=bool(getattr(config, "use_tokamax_gmm", False)),
      use_gmm_v2=bool(getattr(config, "use_gmm_v2", False)),
  )
  if kind is None:
    raise ValueError(
        "m3 MoE does not implement the legacy Megablox kernel (megablox=True with use_tokamax_gmm=False). "
        "Set use_tokamax_gmm=True and use_gmm_v2=True for Tokamax GMM v2 (sharded EP/TP on TPU), "
        "use_tokamax_gmm=True and use_gmm_v2=False for Tokamax v1 ragged_dot, or "
        "megablox=False for jax.lax.ragged_dot (EP=1, TP=1)."
    )
  return kind


def _require_sharded_gmm_for_ep_or_tp(
    config: Any,
    *,
    mesh: Any = None,
    sharding: Sharding | None = None,
) -> None:
  """Rejects unsharded `ragged_dot` when EP or TP exceeds 1, uses `-1` auto-fill, or shards in the active mesh."""
  ep_attrs: list[str] = list(_EP_PARALLELISM_ATTRS)
  tp_attrs: list[str] = list(_TP_PARALLELISM_ATTRS)
  wi_spec = None
  if sharding is not None:
    try:
      wi_spec = sharding("wi_0", ("experts", "expert_embed", "expert_mlp"), TensorType.WEIGHT)
      for ax in kernels.mesh_axis_names(wi_spec[0]):
        ep_attrs.extend((f"ici_{ax}_parallelism", f"dcn_{ax}_parallelism"))
      for ax in kernels.mesh_axis_names(wi_spec[2]):
        tp_attrs.extend((f"ici_{ax}_parallelism", f"dcn_{ax}_parallelism"))
    except KeyError:
      wi_spec = None
  ep_cfg = _parallelism_product(config, *tuple(dict.fromkeys(ep_attrs)))
  tp_cfg = _parallelism_product(config, *tuple(dict.fromkeys(tp_attrs)))
  ep_auto = _has_auto_parallelism(config, *tuple(dict.fromkeys(ep_attrs)))
  tp_auto = _has_auto_parallelism(config, *tuple(dict.fromkeys(tp_attrs)))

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
    if wi_spec is not None:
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
    sharding: Sharding | None = None,
    allow_sharded_ragged_dot: bool = False,
) -> ExecutorKind:
  """Validates resolved MoE backend flags against `use_ragged_sort`, `moe_fp8`, `moe_ep_allgather_tc`, and EP/TP."""
  use_ragged_sort = bool(getattr(config, "use_ragged_sort", False))
  bwd_wgrad_overlap = bool(getattr(config, "moe_bwd_wgrad_overlap", False))
  ep_allgather_tc = bool(getattr(config, "moe_ep_allgather_tc", False))
  moe_fp8 = bool(getattr(config, "moe_fp8", False))
  kind = _resolve_executor_kind(config)
  if (ep_allgather_tc or moe_fp8) and kind != "gmm_v2":
    raise ValueError(
        "moe_ep_allgather_tc / moe_fp8 requires sparse_matmul=True with use_tokamax_gmm=True and "
        f"use_gmm_v2=True (kind='gmm_v2'); got kind={kind!r}."
    )
  if use_ragged_sort and kind not in SHARDED_EXECUTOR_KINDS:
    raise ValueError("use_ragged_sort=True requires sparse_matmul=True with a sharded GMM backend (gmm_v2 or tokamax).")
  if bwd_wgrad_overlap and kind == "dense":
    raise ValueError("moe_bwd_wgrad_overlap=True requires sparse_matmul=True.")
  if kind == "ragged_dot" and not allow_sharded_ragged_dot:
    _require_sharded_gmm_for_ep_or_tp(
        config,
        mesh=mesh,
        sharding=sharding if sharding is not None else sharding_from_config(config),
    )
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
    sharding: Sharding | None = None,
    allow_sharded_ragged_dot: bool = False,
) -> None:
  """Validates m3 MoE configuration fields, failing closed on unsupported modes."""
  num_experts = int(getattr(config, "num_experts", 1) or 1)
  capacity_factor = float(getattr(config, "capacity_factor", -1.0))
  ragged_buffer_factor = float(getattr(config, "ragged_buffer_factor", -1.0))
  dropless_buffer_factor = _extract_dropless_buffer_factor(config)
  use_ragged_sort = bool(getattr(config, "use_ragged_sort", False))
  use_ring_of_experts = bool(getattr(config, "use_ring_of_experts", False))
  bwd_wgrad_overlap = bool(getattr(config, "moe_bwd_wgrad_overlap", False))
  ep_allgather_tc = bool(getattr(config, "moe_ep_allgather_tc", False))
  moe_fp8 = bool(getattr(config, "moe_fp8", False))
  tc_3d_gmm = bool(getattr(config, "moe_tc_ragged_3d_gmm", False))
  ep_combine_mode = str(getattr(config, "moe_ep_combine_mode", "auto") or "auto")
  row_scale_placement = str(getattr(config, "moe_row_scale_placement", "tc") or "tc")
  tc_flat_blk = int(getattr(config, "moe_tc_ragged_flatten_block_size", 0) or 0)

  if ep_combine_mode not in ("auto", "tensorcore"):
    raise ValueError(f"moe_ep_combine_mode must be 'auto' or 'tensorcore'; got {ep_combine_mode!r}.")
  if row_scale_placement not in ("tc", "auto", "sc"):
    raise ValueError(f"moe_row_scale_placement must be 'tc', 'auto', or 'sc'; got {row_scale_placement!r}.")
  if tc_flat_blk < 0:
    raise ValueError(f"moe_tc_ragged_flatten_block_size must be >= 0; got {tc_flat_blk}.")
  if tc_3d_gmm and not ep_allgather_tc:
    raise ValueError("moe_tc_ragged_3d_gmm=True requires moe_ep_allgather_tc=True in m3 MoE.")
  if tc_flat_blk > 0 and not ep_allgather_tc:
    raise ValueError("moe_tc_ragged_flatten_block_size > 0 requires moe_ep_allgather_tc=True in m3 MoE.")

  if capacity_factor == 0.0:
    raise ValueError("capacity_factor cannot be 0.0; set < 0 for dropless routing or > 0 for capacity dropping.")
  if ragged_buffer_factor == 0.0:
    raise ValueError("ragged_buffer_factor cannot be 0.0; set < 0 for worst-case buffer or > 0 to bound buffer size.")
  if ragged_buffer_factor > 0.0 and dropless_buffer_factor > 0.0:
    raise ValueError("ragged_buffer_factor > 0 and moe_dropless_buffer_factor > 0 cannot both be set.")
  if capacity_factor > 0.0 and dropless_buffer_factor > 0.0:
    raise ValueError("capacity_factor > 0 and moe_dropless_buffer_factor > 0 cannot both be set.")

  if use_ring_of_experts:
    raise NotImplementedError(
        "m3 MoE uses ragged_all_to_all expert parallelism; use_ring_of_experts=True is not supported."
    )

  unsupported = unsupported_moe_settings(config)
  if unsupported:
    raise ValueError(f"m3 MoE does not support {unsupported} (see m3/README.md).")

  if bool(getattr(config, "use_gmm_v2", False)) and not bool(getattr(config, "use_tokamax_gmm", False)):
    raise ValueError("use_gmm_v2=True requires use_tokamax_gmm=True.")

  if (
      not require_moe
      and num_experts <= 1
      and not bwd_wgrad_overlap
      and not use_ragged_sort
      and not ep_allgather_tc
      and not moe_fp8
      and not tc_3d_gmm
  ):
    return

  if not check_executor_backend:
    unwired = {
        field: getattr(config, field)
        for field in (
            "use_tokamax_gmm",
            "use_gmm_v2",
            "use_ragged_sort",
            "moe_bwd_wgrad_overlap",
            "moe_ep_allgather_tc",
            "moe_fp8",
            "moe_tc_ragged_3d_gmm",
        )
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

  _validate_executor_backend_config(
      config, mesh=mesh, sharding=sharding, allow_sharded_ragged_dot=allow_sharded_ragged_dot
  )


# Legacy `getattr` defaults `validate_moe_config` assumes for partial test stubs (unlike `base.yml`, `megablox` is off).
_LEGACY_MOE_DEFAULTS: dict[str, Any] = {
    "sparse_matmul": True,
    "megablox": False,
    "use_tokamax_gmm": False,
    "use_gmm_v2": False,
    "capacity_factor": -1.0,
    "ragged_buffer_factor": -1.0,
    "moe_dropless_buffer_factor": -1.0,
    "use_ragged_sort": False,
    "moe_bwd_wgrad_overlap": False,
    "moe_ep_allgather_tc": False,
    "moe_fp8": False,
    "moe_ep_combine_mode": "auto",
    "moe_row_scale_placement": "tc",
    "moe_tc_ragged_3d_gmm": False,
    "moe_tc_ragged_flatten_block_size": 0,
}


def resolve_executor(
    config: Any,
    sharding: Sharding | None = None,
    *,
    moe: MoEConfig | None = None,
    default_kernel: MoEKernel | None = None,
    allow_sharded_ragged_dot: bool = False,
) -> MoEExecutor:
  """Builds a model's executor: from typed `moe` settings when given, else from `config`'s legacy settings.

  When `moe` is given, a `None` `moe.kernel` resolves to `default_kernel` and legacy MoE settings on `config`
  are not read.
  """
  if moe is None:
    return moe_from_config(config, sharding, allow_sharded_ragged_dot=allow_sharded_ragged_dot)
  if moe.kernel is None and default_kernel is not None:
    moe = moe.model_copy(update={"kernel": default_kernel})
  resolved_sharding = sharding if sharding is not None else sharding_from_config(config)
  if moe.kernel == "ragged_dot" and not allow_sharded_ragged_dot:
    _require_sharded_gmm_for_ep_or_tp(config, mesh=_active_mesh_or_none(), sharding=resolved_sharding)
  return MoEExecutor.from_settings(
      moe,
      sharding=resolved_sharding,
      allow_sharded_ragged_dot=allow_sharded_ragged_dot,
  )


def moe_from_config(
    config: Any,
    sharding: Sharding | None = None,
    *,
    allow_sharded_ragged_dot: bool = False,
) -> MoEExecutor:
  """Resolves a static `MoEExecutor` from a `pyconfig`-style `config` and `sharding`.

  Adapter over `MoEExecutor.from_settings`: validates the legacy settings (including the ~150 legacy MoE flags m3
  refuses), then reads them into an `MoEConfig`.
  """
  active_mesh = _active_mesh_or_none()
  resolved_sharding = sharding if sharding is not None else sharding_from_config(config)
  validate_moe_config(
      config,
      require_moe=True,
      mesh=active_mesh,
      sharding=resolved_sharding,
      allow_sharded_ragged_dot=allow_sharded_ragged_dot,
  )
  moe_ns = types.SimpleNamespace(**{k: getattr(config, k, default) for k, default in _LEGACY_MOE_DEFAULTS.items()})
  return MoEExecutor.from_settings(
      MoEConfig.from_pyconfig(moe_ns),
      sharding=resolved_sharding,
      allow_sharded_ragged_dot=allow_sharded_ragged_dot,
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


def _validate_gated_activation(
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None,
    swiglu_limit: float | None,
) -> None:
  """Rejects setting both `gated_activation` and `swiglu_limit`."""
  if gated_activation is not None and swiglu_limit is not None:
    raise ValueError("gated_activation and swiglu_limit cannot both be set.")


def _apply_gated_activation(
    gate: jax.Array,
    up: jax.Array,
    *,
    activation: Callable[[jax.Array], jax.Array],
    swiglu_limit: float | None,
    out_dtype: Any,
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> jax.Array:
  """Computes `gated_activation(gate, up)` or `activation(gate) * up` with optional clipping."""
  _validate_gated_activation(gated_activation, swiglu_limit)
  if gated_activation is not None:
    return gated_activation(gate, up).astype(out_dtype)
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


_RA2A_3D_TILE_LANES = 128
_RA2A_3D_MIN_ALIGN = 1024  # 8 sublanes * 128 lanes -> full (8, 128) tiles without dim-1 padding.


def _empty_like(
    prototype: jax.Array,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: Any | None = None,
) -> jax.Array:
  """Allocates an uninitialized buffer via `jax.lax.empty` preserving manual axis types."""
  out = jax.lax.empty(
      prototype.shape if shape is None else shape,
      prototype.dtype if dtype is None else dtype,
  )
  want = getattr(jax.typeof(prototype), "mat", None)
  if want is not None:
    have = jax.typeof(out).mat
    for ax in sorted(want.varying - have.varying):
      out = jax.lax.pcast(out, ax, to="varying")
    for ax in sorted(want.reduced - have.reduced):
      out = jax.lax.pcast(out, ax, to="reduced")
    for ax in sorted(want.unreduced - have.unreduced):
      if ax not in jax.typeof(out).mat.varying:
        out = jax.lax.pcast(out, ax, to="varying")
      out = jax.lax.pcast(out, ax, to="unreduced")
  return out


def _can_tile_ra2a_3d(operand: jax.Array) -> bool:
  """Returns True when `[M, D]` maps cleanly to `[M, D // 128, 128]` with whole (8, 128) tiles."""
  return (
      operand.ndim == 2
      and operand.shape[1] > 0
      and operand.shape[1] % _RA2A_3D_MIN_ALIGN == 0
      and jnp.dtype(operand.dtype).itemsize >= 2
  )


def _ra2a_routing_from_counts(
    counts_matrix: jax.Array,
    ep_id: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Computes `(in_off, send_sz, out_off, recv_sz)` from `[ep, ep]` send-count matrix."""
  ep_size = counts_matrix.shape[0]
  send_sz = counts_matrix[ep_id]
  in_off = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(send_sz)[:-1]], axis=0)
  out_off_all = jnp.cumsum(
      jnp.concatenate([jnp.zeros((1, ep_size), dtype=jnp.int32), counts_matrix], axis=0),
      axis=0,
  )[:-1]
  out_off = out_off_all[ep_id]
  recv_sz = counts_matrix[:, ep_id]
  return in_off, send_sz, out_off, recv_sz


def _ep_ragged_exchange_tpu_op(
    operand: jax.Array,
    out_len: int,
    in_off: jax.Array,
    send_sz: jax.Array,
    out_off: jax.Array,
    recv_sz: jax.Array,
    ep_axis: str | tuple[str, ...],
    *,
    zero_unwritten: bool,
) -> jax.Array:
  """Executes TPU `ragged_all_to_all` with rank-3 tiling, `_empty_like`, and optional prefix mask."""
  d_dim = operand.shape[1]
  if _can_tile_ra2a_3d(operand):
    # Reshape [rows, D] to [rows, D // 128, 128] when D % 1024 == 0 so rows map
    # to whole (8, 128) tiles instead of 2-row tiles.
    x_wire = operand.reshape((operand.shape[0], d_dim // _RA2A_3D_TILE_LANES, _RA2A_3D_TILE_LANES))
    out_buf = _empty_like(operand, shape=(out_len, d_dim // _RA2A_3D_TILE_LANES, _RA2A_3D_TILE_LANES))
    y = jax.lax.ragged_all_to_all(
        x_wire,
        out_buf,
        in_off,
        send_sz,
        out_off,
        recv_sz,
        axis_name=ep_axis,
    ).reshape((out_len, d_dim))
  else:
    out_buf = _empty_like(operand, shape=(out_len, d_dim))
    y = jax.lax.ragged_all_to_all(
        operand,
        out_buf,
        in_off,
        send_sz,
        out_off,
        recv_sz,
        axis_name=ep_axis,
    )
  if zero_unwritten:
    # Apply the prefix mask after reshaping back to 2D so the compiler fuses
    # the zero-fill select with the 3D-to-2D copy.
    valid = jnp.arange(out_len, dtype=jnp.int32) < jnp.sum(recv_sz)
    y = jnp.where(valid[:, None], y, jnp.zeros((), dtype=y.dtype))
  return y


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def _ep_ragged_exchange_tpu_vjp(
    operand: jax.Array,
    routing: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    rev_routing: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    in_len: int,
    out_len: int,
    ep_axis: str | tuple[str, ...],
    zero_unwritten_fwd: bool,
    zero_unwritten_bwd: bool,
) -> jax.Array:
  """Custom VJP for TPU ragged exchange using precomputed reverse routing and `_empty_like`."""
  del in_len, rev_routing, zero_unwritten_bwd
  return _ep_ragged_exchange_tpu_op(
      operand,
      out_len,
      *routing,
      ep_axis,
      zero_unwritten=zero_unwritten_fwd,
  )


def _ep_ragged_exchange_tpu_vjp_fwd(
    operand: jax.Array,
    routing: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    rev_routing: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    in_len: int,
    out_len: int,
    ep_axis: str | tuple[str, ...],
    zero_unwritten_fwd: bool,
    zero_unwritten_bwd: bool,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
  """Custom VJP forward pass: returns output and precomputed reverse routing."""
  del in_len, zero_unwritten_bwd
  y = _ep_ragged_exchange_tpu_op(
      operand,
      out_len,
      *routing,
      ep_axis,
      zero_unwritten=zero_unwritten_fwd,
  )
  return y, rev_routing


def _ep_ragged_exchange_tpu_vjp_bwd(
    in_len: int,
    out_len: int,
    ep_axis: str | tuple[str, ...],
    zero_unwritten_fwd: bool,
    zero_unwritten_bwd: bool,
    rev_routing: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    g: jax.Array,
) -> tuple[jax.Array, None, None]:
  """Custom VJP backward pass: exchanges cotangent along precomputed reverse routing."""
  del out_len, zero_unwritten_fwd
  dx = _ep_ragged_exchange_tpu_op(
      g,
      in_len,
      *rev_routing,
      ep_axis,
      zero_unwritten=zero_unwritten_bwd,
  )
  return dx, None, None


_ep_ragged_exchange_tpu_vjp.defvjp(_ep_ragged_exchange_tpu_vjp_fwd, _ep_ragged_exchange_tpu_vjp_bwd)


def _ep_ragged_exchange(
    operand: jax.Array,
    out_len: int,
    counts_matrix: jax.Array,
    ep_id: jax.Array,
    ep_axis: str | tuple[str, ...],
    *,
    is_tpu: bool,
    zero_unwritten_fwd: bool = True,
    zero_unwritten_bwd: bool = True,
) -> jax.Array:
  """Exchanges variable-length token slices across `ep_axis`.

  `counts_matrix[src, dst]` gives the number of rows sent from `src` to `dst`.
  On TPU, dispatches directly to `jax.lax.ragged_all_to_all` using sender-side
  destination offsets and a custom VJP with precomputed reverse routing from
  `counts_matrix.T`. Valid rows `[0, sum(recv_sz))` are bit-identical between
  TPU and CPU (and the full `[out_len, d_dim]` buffer is zero-tailed when
  `zero_unwritten_fwd=True`); unwritten tail rows `[sum(recv_sz), out_len)` are
  uninitialized on TPU when `zero_unwritten_fwd=False` (and likewise in backward
  on `[sum(send_sz), in_len)` when `zero_unwritten_bwd=False`). On CPU (where
  XLA's CPU thunk emitter lacks `ragged-all-to-all`), computes the zero-tailed
  `[out_len, d_dim]` buffer via token-only `jax.lax.all_to_all`.
  """
  routing = _ra2a_routing_from_counts(counts_matrix, ep_id)
  if is_tpu:
    rev_routing = _ra2a_routing_from_counts(counts_matrix.T, ep_id)
    return _ep_ragged_exchange_tpu_vjp(
        operand,
        routing,
        rev_routing,
        operand.shape[0],
        out_len,
        ep_axis,
        zero_unwritten_fwd,
        zero_unwritten_bwd,
    )

  ep_size = counts_matrix.shape[0]
  in_off, send_sz, _, recv_sz = routing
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
  src_idx = _chunk_indices_from_ends(recv_ends, out_len)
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
  slot_valid = checkpoint_name(slot_valid.astype(jnp.int32), "moe_routing") != 0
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
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> jax.Array:
  """Runs every expert on every token and combines selected expert outputs."""
  eff_weights, eff_indices = _dense_effective_routing(
      x, weights, indices, num_experts=num_experts, capacity_factor=capacity_factor
  )
  table = checkpoint_name(combine_weights(eff_weights, eff_indices, num_experts), "moe_routing")
  prec = _matmul_precision(x.dtype)
  gate = checkpoint_name(jnp.einsum("bse,neh->bsnh", x, wi_0, precision=prec), "moe_gate_up")
  up = checkpoint_name(jnp.einsum("bse,neh->bsnh", x, wi_1, precision=prec), "moe_gate_up")
  hidden = _apply_gated_activation(
      gate,
      up,
      activation=activation,
      swiglu_limit=swiglu_limit,
      out_dtype=x.dtype,
      gated_activation=gated_activation,
  )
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
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> jax.Array:
  """Dense reference execution for 3D `(E, D, 2*M)` or 4D `(E, D, 2, M)` `gate_up_proj`."""
  if gate_up_proj.ndim == 4:
    eff_weights, eff_indices = _dense_effective_routing(
        x, weights, indices, num_experts=num_experts, capacity_factor=capacity_factor
    )
    table = checkpoint_name(combine_weights(eff_weights, eff_indices, num_experts), "moe_routing")
    prec = _matmul_precision(x.dtype)
    gu = checkpoint_name(jnp.einsum("bse,negh->bsngh", x, gate_up_proj, precision=prec), "moe_gate_up")
    hidden = _apply_gated_activation(
        gu[..., 0, :],
        gu[..., 1, :],
        activation=activation,
        swiglu_limit=swiglu_limit,
        out_dtype=x.dtype,
        gated_activation=gated_activation,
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
      gated_activation=gated_activation,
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
        # vmap avoids XLA CPU DotThunk batched BF16xBF16->F32 UNIMPLEMENTED; x.dtype cast matches moe_routed_slots.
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
    expert_out = expert_out.astype(x.dtype).astype(_COMBINE_DTYPE)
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
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> jax.Array:
  """Runs gate/up (or non-gated up) + activation + down grouped matmuls on sorted rows."""
  if not gated:
    w_up, w_dn = projections
    hidden = activation(matmul_fn(sorted_x, w_up, group_sizes)).astype(sorted_x.dtype)
    return matmul_fn(hidden, w_dn, group_sizes, preferred_element_type=out_dtype)

  if fused:
    w_gu, w_dn = projections
    gate_up = checkpoint_name(matmul_fn(sorted_x, w_gu, group_sizes), "moe_gate_up")
    gate, up = jnp.split(gate_up, 2, axis=-1)
    hidden = _apply_gated_activation(
        gate,
        up,
        activation=activation,
        swiglu_limit=swiglu_limit,
        out_dtype=sorted_x.dtype,
        gated_activation=gated_activation,
    )
    return matmul_fn(hidden, w_dn, group_sizes, preferred_element_type=out_dtype)

  wi_0, wi_1, wo = projections
  gate = checkpoint_name(matmul_fn(sorted_x, wi_0, group_sizes), "moe_gate_up")
  up = checkpoint_name(matmul_fn(sorted_x, wi_1, group_sizes), "moe_gate_up")
  hidden = _apply_gated_activation(
      gate,
      up,
      activation=activation,
      swiglu_limit=swiglu_limit,
      out_dtype=sorted_x.dtype,
      gated_activation=gated_activation,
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
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> jax.Array:
  """Portable `ragged_dot` grouped execution without `shard_map`."""
  # Forward-only QArray weights have no wgrad kernels; tying them would trace them on router/norm grads.
  if executor.bwd_wgrad_overlap and not any(_is_qarray(p) for p in projections):
    x, projections = _backward_wgrad_tie(x, projections)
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
  if executor.capacity_factor > 0.0 or executor.ragged_buffer_factor > 0.0:
    slot_valid = checkpoint_name(slot_valid.astype(jnp.int32), "moe_routing") != 0

  sort_key = jnp.where(slot_valid, safe_idx, num_experts)
  perm = checkpoint_name(jnp.argsort(sort_key, stable=True), "moe_routing")
  inv_perm = checkpoint_name(jnp.argsort(perm), "moe_routing")
  group_sizes = checkpoint_name(
      jnp.bincount(safe_idx, weights=slot_valid.astype(jnp.int32), length=num_experts).astype(jnp.int32),
      "moe_routing",
  )
  valid_count = jnp.sum(group_sizes)

  sorted_x = permute_ragged_rows(
      jnp.reshape(x, (num_tokens, embed)),
      perm,
      valid_count,
      inv_perm=inv_perm,
      top_k=top_k,
      use_ragged_sort=executor.use_ragged_sort,
      is_tpu=is_tpu,
  )
  sorted_x = jnp.where((jnp.arange(num_slots, dtype=jnp.int32) < valid_count)[:, None], sorted_x, 0)
  sorted_x = _tag_disp_ep(sorted_x, executor.disp_ep_tags)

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
      gated_activation=gated_activation,
  )
  if post_norm_weight is not None:
    expert_out = _apply_local_post_expert_norm(
        expert_out, group_sizes, post_norm_weight, eps=post_norm_eps, tp_axes=(), out_dtype=x.dtype
    )
  unsorted_out = checkpoint_name(
      unpermute_ragged_rows(
          expert_out, inv_perm, num_slots, perm=perm, use_ragged_sort=executor.use_ragged_sort, is_tpu=is_tpu
      ).astype(x.dtype),
      "moe_routed_slots",
  )
  eff_w = jnp.where(slot_valid, flat_w.astype(_COMBINE_DTYPE), 0.0)
  safe_out = jnp.where(slot_valid[:, None], unsorted_out.astype(_COMBINE_DTYPE), 0.0)
  weighted = safe_out * eff_w[:, None]
  combined = jnp.sum(jnp.reshape(weighted, (num_tokens, top_k, embed)), axis=1)
  return jnp.reshape(combined, (batch, length, embed))


_DEFAULT_TPU_VMEM_BYTES = 16 * 1024 * 1024  # Conservative 16 MiB VMEM fallback when tracing off TPU.
_TC_FLATTEN_VMEM_FRACTION = 0.875  # 56 MiB on 64 MiB VMEM, 28 MiB on 32 MiB, 14 MiB on 16 MiB.


def _tpu_vmem_capacity_bytes(default_bytes: int = _DEFAULT_TPU_VMEM_BYTES) -> int:
  """Returns active TPU VMEM capacity in bytes, or conservative `default_bytes` when tracing off TPU."""
  from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

  try:
    return int(pltpu.get_tpu_info().vmem_capacity_bytes)
  except (ValueError, RuntimeError, NotImplementedError):
    return default_bytes


def _resolve_tc_flatten_block_size(
    raw_flat_blk: int,
    *,
    total_ag_tokens: int,
    cap: int,
    d_dim: int,
    dtype: Any,
    use_3d_gmm: bool,
) -> int:
  """Clamps `tc_ragged_flatten_block_size` to valid GCD, 128-row floor, and active TPU VMEM budget."""
  if use_3d_gmm or raw_flat_blk <= 0:
    return 0
  eff_flat_blk = math.gcd(int(raw_flat_blk), math.gcd(total_ag_tokens, cap))
  if eff_flat_blk < 128:
    return 0
  # Double-buffered (2x) input + output (2x) BlockSpecs in VMEM sized by activation dtype itemsize.
  itemsize = jnp.dtype(dtype).itemsize
  vmem_budget = int(_tpu_vmem_capacity_bytes() * _TC_FLATTEN_VMEM_FRACTION)
  if eff_flat_blk * d_dim * itemsize * 4 > vmem_budget:
    return 0
  return eff_flat_blk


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
    inv_perm: jax.Array | None = None,
    top_k: int = 1,
    use_ragged_sort: bool = False,
    is_tpu: bool = False,
) -> jax.Array:
  """Permutes `[num_tokens, dim]` rows by `perm`, dispatching to SparseCore `a2a_ragged_sort` when eligible.

  When `top_k > 1`, `rows` is `[num_tokens, dim]` with `perm.shape[0] == num_tokens * top_k`
  (equivalent to `jnp.repeat(rows, top_k, axis=0)[perm]`), and `inv_perm`, if provided, must be `jnp.argsort(perm)`.
  """
  if top_k < 1:
    raise ValueError(f"top_k must be >= 1; got {top_k}.")
  if rows.shape[0] * top_k != perm.shape[0]:
    raise ValueError(
        f"rows.shape[0] * top_k ({rows.shape[0]} * {top_k} = {rows.shape[0] * top_k}) "
        f"must equal perm.shape[0] ({perm.shape[0]})."
    )
  num_rows = perm.shape[0]
  d_dim = rows.shape[1]
  if use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(num_rows, d_dim, rows.dtype):
    from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

    slot_rows = jnp.repeat(rows, top_k, axis=0) if top_k > 1 else rows
    return ragged_sort.a2a_ragged_sort(slot_rows, perm, valid_count)
  if inv_perm is None:
    inv_perm = jnp.argsort(perm)
  if top_k > 1:
    return _gather_repeat_permute_rows(rows, perm, inv_perm, top_k)
  return _permute_rows_with_inv(rows, perm, inv_perm)


def unpermute_ragged_rows(  # public-api
    rows: jax.Array,
    inv_perm: jax.Array,
    valid_end: jax.Array | int,
    *,
    perm: jax.Array | None = None,
    use_ragged_sort: bool = False,
    is_tpu: bool = False,
) -> jax.Array:
  """Unpermutes `[num_rows, dim]` by `inv_perm`, dispatching to SparseCore `a2a_ragged_unsort` when eligible."""
  num_rows, d_dim = rows.shape
  if use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(num_rows, d_dim, rows.dtype):
    from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

    return ragged_sort.a2a_ragged_unsort(rows, inv_perm, valid_end)
  return _permute_rows(rows, inv_perm, perm)


def _validate_forced_routed_inputs(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array | None,
    forced_routed_experts: jax.Array,
    num_experts: int,
    *,
    router_probs: jax.Array | None = None,
) -> None:
  """Validates 3D inputs when `forced_routed_experts` overrides routing indices."""
  if x.ndim != 3:
    raise ValueError(f"Expected 3D x (B, S, D); got x={x.shape}.")
  if forced_routed_experts.ndim != 3:
    raise ValueError(
        f"Expected 3D forced_routed_experts (B, S, K); got forced_routed_experts={forced_routed_experts.shape}."
    )
  top_k = int(forced_routed_experts.shape[2])
  _validate_forced_routed_experts(forced_routed_experts, (x.shape[0], x.shape[1]), top_k, num_experts)
  if indices is not None and (indices.ndim != 3 or indices.shape != forced_routed_experts.shape):
    raise ValueError(
        f"indices shape {indices.shape} must match forced_routed_experts shape {forced_routed_experts.shape}."
    )
  if router_probs is not None:
    if router_probs.ndim != 3 or router_probs.shape[:2] != x.shape[:2] or router_probs.shape[2] != num_experts:
      raise ValueError(
          f"router_probs shape {router_probs.shape} must match (B, S, num_experts)="
          f"({x.shape[0]}, {x.shape[1]}, {num_experts})."
      )
  else:
    if indices is not None:
      raise ValueError(
          "forced_routed_experts with indices provided requires full-expert router_probs "
          "(or pass indices=None with full-expert scores in weights; if weights and indices "
          "are already forced-gathered via route_top_k/apply_forced_routed_experts, pass "
          "forced_routed_experts=None)."
      )
    if weights.ndim != 3 or weights.shape[:2] != x.shape[:2]:
      raise ValueError(f"Expected 3D weights matching x batch/length {x.shape[:2]}; got weights={weights.shape}.")
    if weights.shape[2] != num_experts:
      raise ValueError(
          f"When indices is None without router_probs, weights last dim ({weights.shape[2]}) must match "
          f"num_experts ({num_experts}); got weights={weights.shape}."
      )


def _resolve_forced_weights_source(
    weights: jax.Array,
    *,
    router_probs: jax.Array | None = None,
) -> jax.Array:
  """Returns full-expert routing scores (`router_probs` when provided, else `weights`)."""
  return router_probs if router_probs is not None else weights


def _apply_forced_routed_inputs(
    weights_or_scores: jax.Array,
    forced_routed_experts: jax.Array,
    *,
    norm_topk_prob: bool = False,
    routed_scaling_factor: float = 1.0,
    scores_are_logits: bool = False,
    eps: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
  """Resolves per-slot `(weights, indices)` from full-expert scores under `forced_routed_experts`."""
  return apply_forced_routed_experts(
      weights_or_scores,
      forced_routed_experts,
      norm_topk_prob=norm_topk_prob,
      routed_scaling_factor=routed_scaling_factor,
      scores_are_logits=scores_are_logits,
      eps=eps,
      dtype=_COMBINE_DTYPE,
  )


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
    forced_routed_experts: jax.Array | None = None,
    norm_topk_prob: bool = False,
    routed_scaling_factor: float = 1.0,
    scores_are_logits: bool = False,
    eps: float = 0.0,
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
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
  batch_names = kernels.mesh_axis_names(batch_ax)

  def _active(axes: MeshAxes) -> tuple[str, ...]:
    return tuple(ax for ax in kernels.mesh_axis_names(axes) if int(mesh.shape[ax]) > 1)

  def _pack(axes: list[str] | tuple[str, ...]) -> MeshAxes:
    return axes[0] if len(axes) == 1 else (tuple(axes) if axes else None)

  active_ep_axes = _active(experts_ax)
  experts_ax = _pack(active_ep_axes)
  ep_axis: str | tuple[str, ...] = experts_ax or ()
  tp_axes = _active(mlp_ax)
  mlp_ax = _pack(tp_axes)
  if ep_tp_overlap := tuple(ax for ax in active_ep_axes if ax in tp_axes):
    raise ValueError(f"Expert {active_ep_axes!r} and MLP {tp_axes!r} axes must be disjoint: {ep_tp_overlap!r}.")
  if executor.weight_experts is not None:
    active_w_ep = _active(kernels.resolve_mesh_axes(mesh, executor.weight_experts))
    if missing_w := tuple(ax for ax in active_ep_axes if ax not in active_w_ep):
      raise ValueError(f"weight_experts {active_w_ep!r} must include all active {active_ep_axes!r}: {missing_w!r}.")
    if weight_only := tuple(ax for ax in active_w_ep if ax not in active_ep_axes):
      raise NotImplementedError(
          f"Expert sharding supports at most one mesh axis set; weight-only {weight_only!r} requires hoisted weight gather."
      )
  extra_ep = tuple(ax for ax in active_ep_axes if ax not in batch_names)
  extra_ep_size = kernels.mesh_axis_size(mesh, extra_ep) if extra_ep else 1
  raw_length_ax = kernels.resolve_mesh_axes(mesh, executor.length)

  def _resolve_length_axes(excluded_axes: set[str]) -> tuple[list[str], int, MeshAxes]:
    axes = [ax for ax in kernels.mesh_axis_names(raw_length_ax) if ax not in excluded_axes and int(mesh.shape[ax]) > 1]
    cand_ax = _pack(axes)
    shards = kernels.mesh_axis_size(mesh, cand_ax)
    return axes, shards, cand_ax if (shards > 1 and x.shape[1] > 1 and x.shape[1] % shards == 0) else None

  non_ep_claimed_axes = set(batch_names) | set(tp_axes)
  _, _, expected_length_ax = _resolve_length_axes(non_ep_claimed_axes)
  # Tokens stay on sequence shards under EP=CP/CP=EP when divisible, else fold extra_ep onto batch;
  # must remain replicated over `tp_axes` because `per_device` reduces via `jax.lax.psum(combined, tp_axes)`.
  cand_length_axes, length_shards, length_ax = _resolve_length_axes(non_ep_claimed_axes | set(active_ep_axes))

  if x.shape[0] % batch_shards != 0:
    raise ValueError(f"Batch {x.shape[0]} does not divide over the {batch_shards} token shards of {batch_ax!r}.")
  if executor.ep_allgather_tc or not extra_ep:
    tokens_spec = P(batch_ax, expected_length_ax, None)
  else:
    extra_ax = _pack(extra_ep)
    if cand_length_axes and x.shape[1] > 1 and x.shape[1] % (length_shards * extra_ep_size) == 0:
      tokens_spec = P(batch_ax, (*cand_length_axes, *extra_ep), None)
    # Put extra_ax on sequence if length_ax is None; else try batch-fold to keep length_ax before replacing it.
    elif length_ax is None and x.shape[1] > 1 and x.shape[1] % extra_ep_size == 0:
      tokens_spec = P(batch_ax, extra_ax, None)
    elif x.shape[0] % (batch_shards * extra_ep_size) == 0:
      tokens_spec = P(_pack((*batch_names, *extra_ep)), length_ax, None)
    elif x.shape[1] > 1 and x.shape[1] % extra_ep_size == 0:
      tokens_spec = P(batch_ax, extra_ax, None)
    else:
      # Executors whose `batch` excludes an expert axis now partition tokens across `extra_ep` or fail
      # closed here instead of duplicating tokens across expert shards when shapes do not divide evenly.
      raise ValueError(
          f"Token shape {x.shape[:2]} cannot partition disjointly across batch={batch_ax!r} ({batch_shards}) "
          f"and extra expert axes {extra_ep!r} ({extra_ep_size})."
      )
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
      if w_dn_global.shape[1] != mlp_dim:
        raise ValueError(f"down_proj MLP dim ({w_dn_global.shape[1]}) must match gate_up MLP dim ({mlp_dim}).")
      axis_types = tuple(getattr(mesh, "axis_types", ()))
      is_explicit = bool(axis_types) and all(t == jax.sharding.AxisType.Explicit for t in axis_types)
      cur_spec = tuple(getattr(jax.typeof(w_gu_global).sharding, "spec", ())) if is_explicit else ()
      dim2_shards = kernels.mesh_axis_size(mesh, cur_spec[2]) if len(cur_spec) > 2 else 1
      if tp_size == 1 and dim2_shards == 1:
        if is_explicit:
          ax0 = cur_spec[0] if len(cur_spec) > 0 else None
          ax1 = cur_spec[1] if len(cur_spec) > 1 else None
          w_gu_unsharded_tp = kernels.ensure_explicit_spec(w_gu_global, P(ax0, ax1, None, None), mesh)
          assert w_gu_unsharded_tp is not None
          w_gu_global = jax.lax.reshape(
              w_gu_unsharded_tp,
              (num_experts, w_gu_global.shape[1], 2 * mlp_dim),
              out_sharding=P(ax0, ax1, None),
          )
        else:
          w_gu_global = jnp.reshape(w_gu_global, (num_experts, w_gu_global.shape[1], 2 * mlp_dim))
        projections = (w_gu_global, w_dn_global)
        is_4d_fused = False
        proj_specs = (P(experts_ax, None, None), P(experts_ax, mlp_ax, None))
      else:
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

  has_qarray = any(_is_qarray(p) for p in projections)
  if has_qarray and executor.moe_fp8:
    raise NotImplementedError("W4A16 MXFP4 QArray weights are not supported with moe_fp8=True.")
  has_norm = post_norm_weight is not None
  if fused and has_norm:
    raise NotImplementedError("post_norm_weight is not supported for fused gated experts.")
  if has_norm:
    # Per-expert norm weights stay on each expert's home EP rank.
    projections = (*projections, post_norm_weight)
    proj_specs = (*proj_specs, P(experts_ax, None))

  d_embed = x.shape[2]
  e_loc = num_experts // ep_size
  m_tp = mlp_dim // tp_size
  if executor.moe_fp8:
    if tp_size > 1:
      raise NotImplementedError("moe_fp8 currently requires expert tensor parallelism == 1.")
    use_fp8_tc_gmm = is_tpu and (d_embed % 128 == 0) and (m_tp % 128 == 0)

    def _fp8_matmul_fn(lhs: Any, rhs: Any, gs: jax.Array, *, preferred_element_type: Any = None) -> jax.Array:
      out = _gmm_fp8_or_ref(
          lhs,
          rhs,
          gs,
          x.dtype,
          moe_fp8=True,
          is_tpu=use_fp8_tc_gmm,
          out_is_3d=False,
      )
      return out if preferred_element_type is None else out.astype(preferred_element_type)

    matmul_fn: Callable[..., jax.Array] = _fp8_matmul_fn
  else:
    matmul_fn = functools.partial(grouped_matmul, backend=executor.kind, is_tpu=is_tpu, cast_tangent_dtypes=has_norm)

  def _slice_local_projections(proj_local: tuple[jax.Array, ...]) -> tuple[Any, ...]:
    mlp_projs = proj_local[:-1] if has_norm else proj_local
    norm_tail: tuple[Any, ...] = (proj_local[-1],) if has_norm else ()
    if not gated:
      out_projs: tuple[Any, ...] = mlp_projs
    elif not fused:
      wi_0_loc, wi_1_loc, wo_loc = mlp_projs
      if executor.ep_allgather_tc or executor.moe_fp8:
        out_projs = (jnp.concatenate([wi_0_loc, wi_1_loc], axis=-1), wo_loc)
      else:
        out_projs = mlp_projs
    else:
      w_gu, w_dn = mlp_projs
      if is_4d_fused:
        out_projs = (jnp.reshape(w_gu, (e_loc, w_gu.shape[1], 2 * m_tp)), w_dn)
      else:
        out_projs = (w_gu, w_dn)
    return (*out_projs, *norm_tail)

  def _local_expert_forward(
      sorted_rows: jax.Array,
      projs: tuple[Any, ...],
      group_sizes: jax.Array,
      out_dtype: Any,
  ) -> jax.Array:
    mlp_projs: tuple[Any, ...] = projs[:-1] if has_norm else projs
    if executor.moe_fp8:
      # Quantize inside per-round forward rather than in `_slice_local_projections` so A2A overflow
      # `jax.lax.cond` boundaries only carry full-precision weights and matching cotangent dtypes.
      mlp_projs = tuple(p if isinstance(p, qpl.QArray) else _ste_quantize_routed_weight(p) for p in mlp_projs)
    expert_out = _run_local_expert_mlp(
        sorted_rows,
        mlp_projs,
        group_sizes,
        fused=fused or (gated and executor.moe_fp8),
        matmul_fn=matmul_fn,
        activation=activation,
        swiglu_limit=swiglu_limit,
        out_dtype=_COMBINE_DTYPE if has_norm else out_dtype,
        gated=gated,
        gated_activation=gated_activation,
    )
    if not has_norm:
      return expert_out
    return _apply_local_post_expert_norm(
        expert_out, group_sizes, projs[-1], eps=post_norm_eps, tp_axes=tp_axes, out_dtype=sorted_rows.dtype
    )

  def per_device(x_sh: jax.Array, weights_sh: jax.Array, indices_sh: jax.Array, *proj_sh: jax.Array) -> jax.Array:
    proj_tuple: tuple[jax.Array, ...] = tuple(proj_sh)
    if executor.bwd_wgrad_overlap and not has_qarray:
      x_sh, proj_tuple = _backward_wgrad_tie(x_sh, proj_tuple)
    local_projs = _slice_local_projections(proj_tuple)

    b_loc, seq_len, d_dim = x_sh.shape
    top_k = indices_sh.shape[-1]
    num_tokens = b_loc * seq_len
    num_slots = num_tokens * top_k

    flat_x = jnp.reshape(x_sh, (num_tokens, d_dim))
    flat_idx = jnp.reshape(indices_sh, (num_slots,)).astype(jnp.int32)
    flat_w = jnp.reshape(weights_sh, (num_slots,))
    use_slot_major = (top_k > 1) and (num_tokens % 8 == 0)

    slot_valid = (flat_idx >= 0) & (flat_idx < num_experts)
    safe_idx = jnp.where(slot_valid, flat_idx, 0)

    token_axes = set(kernels.mesh_axis_names(tokens_spec[0])) | set(kernels.mesh_axis_names(tokens_spec[1]))
    ep_on_tokens = bool(active_ep_axes) and set(active_ep_axes).issubset(token_axes)
    if executor.capacity_factor > 0.0:
      if executor.ep_allgather_tc and ep_size > 1 and not ep_on_tokens:
        expert_cap = max(1, int(math.ceil((num_slots / num_experts) * executor.capacity_factor)))
        prior_exp = None
      else:
        # Truncate in global rank-major order `(ep_rank, local_token, k)` (unlike flat `(B, S)` order).
        expert_cap = max(1, int(math.ceil((num_slots / e_loc) * executor.capacity_factor)))
        prior_exp = None
        if ep_size > 1:
          local_counts_pre = jnp.bincount(safe_idx, weights=slot_valid.astype(jnp.int32), length=num_experts).astype(
              jnp.int32
          )
          all_counts_pre = jax.lax.all_gather(local_counts_pre, ep_axis, axis=0, tiled=False)
          ep_id_pre = jax.lax.axis_index(ep_axis)
          prior_exp = (jnp.cumsum(all_counts_pre, axis=0) - all_counts_pre)[ep_id_pre]
      slot_valid = _truncate_slots_by_capacity(
          safe_idx,
          slot_valid,
          num_experts=num_experts,
          expert_cap=expert_cap,
          prior_expert_counts=prior_exp,
      )

    if executor.ep_allgather_tc:
      if tp_size > 1:
        raise NotImplementedError("moe_ep_allgather_tc / moe_fp8 currently requires expert tensor parallelism == 1.")
      if not gated or has_norm:
        raise NotImplementedError("moe_ep_allgather_tc currently requires gated experts without post_expert_norm_weight.")
      if len(active_ep_axes) > 1:
        raise NotImplementedError(
            f"moe_ep_allgather_tc currently supports at most one active expert axis; got {active_ep_axes}."
        )
      w_gu_use, w_dn_use = local_projs
      if executor.moe_fp8:
        w_gu_use = w_gu_use if isinstance(w_gu_use, qpl.QArray) else _ste_quantize_routed_weight(w_gu_use)
        w_dn_use = w_dn_use if isinstance(w_dn_use, qpl.QArray) else _ste_quantize_routed_weight(w_dn_use)
      use_tc_kernels = is_tpu and (d_dim % 128 == 0) and (m_tp % 128 == 0)
      gather_ep = ep_size > 1 and ep_on_tokens
      ep_axis_tc = active_ep_axes[0] if ep_size > 1 else ""
      total_ag_tokens = (ep_size * num_tokens) if gather_ep else num_tokens
      total_ag_slots = total_ag_tokens * top_k
      cap = total_ag_slots
      if executor.capacity_factor > 0.0:
        expert_cap_tc = max(1, int(math.ceil((total_ag_slots / num_experts) * executor.capacity_factor)))
        cap = min(cap, e_loc * expert_cap_tc)
      if executor.ragged_buffer_factor > 0.0:
        rbf_cap_tc = max(1, int(math.ceil((total_ag_slots / ep_size) * executor.ragged_buffer_factor)))
        cap = min(cap, rbf_cap_tc)
      if use_tc_kernels and cap < total_ag_slots:
        cap = min(total_ag_slots, _align_up(cap, _TOKAMAX_M_ALIGN))

      gmm_3d_align = 4096 if executor.moe_fp8 else 2048
      use_3d_gmm = executor.tc_3d_gmm and use_tc_kernels and (d_dim % gmm_3d_align == 0)
      x_tok = jnp.reshape(x_sh, (num_tokens, d_dim // 128, 128) if use_3d_gmm else (num_tokens, d_dim))

      # Route invalid/dropped slots to bucket `num_experts` (past all shards' [start, end) windows) so they
      # never consume `cap` of real experts or corrupt FP8 absmax scales with zeroed activations.
      route_idx_loc = jnp.reshape(jnp.where(slot_valid, safe_idx, num_experts), (num_tokens, top_k))
      route_w_loc = jnp.reshape(jnp.where(slot_valid, flat_w, jnp.zeros_like(flat_w)), (num_tokens, top_k))
      tc_combine_bwd = is_tpu and executor.ep_combine_mode == "tensorcore"

      if executor.moe_fp8:
        qa_loc = _ste_quantize_tokens(x_tok.astype(jnp.float32), jnp.float8_e4m3fn, (0,), "absmax")
        scale_loc_1d = jax.lax.stop_gradient(jnp.reshape(qa_loc.scale, (num_tokens,)))
        if gather_ep:
          packed_meta_1d = jnp.concatenate(
              [jax.lax.bitcast_convert_type(scale_loc_1d, jnp.int32), jnp.ravel(route_idx_loc)],
              axis=0,
          )
          packed_meta_ag = jax.lax.stop_gradient(
              jnp.reshape(
                  _ep_all_gather_aligned128(packed_meta_1d, ep_axis_tc, is_tpu=is_tpu),
                  (ep_size, num_tokens + num_slots),
              )
          )
          route_w_ag = _ep_all_gather_weights_aligned128(route_w_loc, ep_axis_tc, is_tpu)
          qval_ag = _ep_gather_tokens(
              qa_loc.qvalue,
              ep_axis_tc,
              x_sh.dtype,
              tc_combine_bwd,
              after=(jax.lax.bitcast_convert_type(packed_meta_ag, jnp.float32), route_w_ag),
          )
          scale_ag_1d: jax.Array | None = jax.lax.bitcast_convert_type(
              jnp.reshape(packed_meta_ag[:, :num_tokens], (ep_size * num_tokens,)),
              jnp.float32,
          )
          route_idx_ag = jnp.reshape(packed_meta_ag[:, num_tokens:], (ep_size * num_tokens, top_k))
        else:
          qval_ag = qa_loc.qvalue
          scale_ag_1d = scale_loc_1d
          route_idx_ag = route_idx_loc
          route_w_ag = route_w_loc
      else:
        scale_ag_1d = None
        if gather_ep:
          route_idx_ag = jax.lax.stop_gradient(_ep_all_gather_aligned128(route_idx_loc, ep_axis_tc, is_tpu=is_tpu))
          route_w_ag = _ep_all_gather_weights_aligned128(route_w_loc, ep_axis_tc, is_tpu)
          qval_ag = _ep_gather_tokens(
              x_tok,
              ep_axis_tc,
              x_sh.dtype,
              tc_combine_bwd,
              after=(jax.lax.bitcast_convert_type(route_idx_ag, jnp.float32), route_w_ag),
          )
        else:
          qval_ag = x_tok
          route_idx_ag = route_idx_loc
          route_w_ag = route_w_loc

      raw_flat_blk = 0 if use_3d_gmm else executor.tc_ragged_flatten_block_size
      eff_flat_blk = (
          _resolve_tc_flatten_block_size(
              raw_flat_blk,
              total_ag_tokens=total_ag_tokens,
              cap=cap,
              d_dim=d_dim,
              dtype=x_sh.dtype,
              use_3d_gmm=use_3d_gmm,
          )
          if use_tc_kernels
          else 0
      )
      if raw_flat_blk > 0 and use_tc_kernels:
        kernels.log_kernel_dispatch(
            f"moe_tc_flat_blk_{raw_flat_blk}_{eff_flat_blk}_{total_ag_tokens}_{cap}",
            f"m3.moe: ring_ragged_sort_tc flatten_block_size={eff_flat_blk} "
            f"(requested={raw_flat_blk}, total_ag_tokens={total_ag_tokens}, cap={cap})",
        )

      shard_idx = jax.lax.axis_index(ep_axis_tc) if ep_size > 1 else jnp.int32(0)

      def _tag_routing(t: jax.Array) -> jax.Array:
        return checkpoint_name(t, "moe_routing")

      if use_tc_kernels:
        from maxtext.kernels.ragged import ragged_sort_tc  # pylint: disable=import-outside-toplevel

        sorted_qval, global_gs, _, tc_routing = ragged_sort_tc.ring_ragged_sort_tc(
            qval_ag,
            route_idx_ag,
            num_experts,
            top_k,
            ep_axis_tc,
            ep_size,
            cap,
            gather_block_size=1024,
            reduce_block_size=896,
            mask_padding=True,
            flatten_block_size=eff_flat_blk,
            keep_3d=use_3d_gmm,
            window_routing=True,
            max_key=num_experts,
            tag_routing_fn=_tag_routing,
        )
        raw_local_gs = jax.lax.dynamic_slice_in_dim(global_gs, shard_idx * e_loc, e_loc, axis=0)
        local_gs = _tag_routing(_clamp_group_sizes_to_cap(raw_local_gs, cap))
        pin_tc_scales = use_tc_kernels and executor.row_scale_placement == "tc"
        pin_sc_scales = use_tc_kernels and executor.row_scale_placement == "sc"

        def _wrap_row_scale(fn: Any) -> Any:
          if pin_sc_scales:
            return on_any_sparse_core(fn, True)
          return on_tensor_core(fn, pin_tc_scales)

        w_rows = _tag_routing(
            _wrap_row_scale(lambda rw: ragged_sort_tc.tc_buffer_row_weights(tc_routing, jnp.ravel(rw), cap))(route_w_ag)
        )
        if scale_ag_1d is not None:
          sorted_scale_1d = _wrap_row_scale(
              lambda s_1d, tids, cnt: _window_token_scale(
                  s_1d,
                  tids,
                  cnt,
                  cap,
                  start=None if tc_routing.windowed else tc_routing.start,
              )
          )(scale_ag_1d, tc_routing.token_ids_sorted, tc_routing.count)
          scale_shape = (cap,) + (1,) * (sorted_qval.ndim - 1)
          sorted_lhs: jax.Array | qpl.QArray = qpl.QArray(
              qvalue=_tag_disp_ep(sorted_qval, executor.disp_ep_tags),
              scale=_tag_routing(jax.lax.stop_gradient(jnp.reshape(sorted_scale_1d, scale_shape))),
          )
        else:
          sorted_lhs = _tag_disp_ep(sorted_qval, executor.disp_ep_tags)
        token_ids_win = jnp.zeros((1,), dtype=jnp.int32)
        valid_win = jnp.zeros((1,), dtype=jnp.bool_)
      else:
        flat_idx_ag = jnp.ravel(route_idx_ag).astype(jnp.int32)
        valid_ag = flat_idx_ag < num_experts
        safe_ag = jnp.where(valid_ag, flat_idx_ag, 0)
        order_ag = _tag_routing(jnp.argsort(flat_idx_ag, stable=True).astype(jnp.int32))
        global_gs = _tag_routing(
            jnp.bincount(safe_ag, weights=valid_ag.astype(jnp.int32), length=num_experts).astype(jnp.int32)
        )
        offsets_ag = jnp.cumulative_sum(global_gs, include_initial=True)
        win_start = offsets_ag[shard_idx * e_loc].astype(jnp.int32)
        win_end = offsets_ag[(shard_idx + 1) * e_loc].astype(jnp.int32)
        win_count = jnp.minimum(win_end - win_start, cap).astype(jnp.int32)
        slot_win = jax.lax.dynamic_slice_in_dim(jnp.pad(order_ag, (0, cap)), win_start, cap, axis=0)
        token_ids_win = _tag_routing(jax.lax.stop_gradient(slot_win // top_k))
        valid_win = jnp.arange(cap, dtype=jnp.int32) < win_count
        raw_local_gs = jax.lax.dynamic_slice_in_dim(global_gs, shard_idx * e_loc, e_loc, axis=0)
        local_gs = _tag_routing(_clamp_group_sizes_to_cap(raw_local_gs, cap))
        sorted_qval = _window_gather_rows(qval_ag, token_ids_win, valid_win)
        w_flat_ag = jnp.ravel(route_w_ag).astype(jnp.float32)
        safe_slot_win = jnp.where(valid_win, slot_win, total_ag_slots + jnp.arange(cap, dtype=jnp.int32))
        w_rows = _tag_routing(w_flat_ag.at[safe_slot_win].get(mode="fill", fill_value=0.0, unique_indices=True))
        if scale_ag_1d is not None:
          sorted_scale_1d = _window_token_scale(scale_ag_1d, token_ids_win, win_count, cap, start=None)
          sorted_lhs = qpl.QArray(
              qvalue=_tag_disp_ep(sorted_qval, executor.disp_ep_tags),
              scale=_tag_routing(jax.lax.stop_gradient(jnp.reshape(sorted_scale_1d, (cap, 1)))),
          )
        else:
          sorted_lhs = _tag_disp_ep(sorted_qval, executor.disp_ep_tags)
        tc_routing = None

      gate_up_out = checkpoint_name(
          _gmm_fp8_or_ref(
              sorted_lhs,
              w_gu_use,
              local_gs,
              x_sh.dtype,
              moe_fp8=executor.moe_fp8,
              is_tpu=use_tc_kernels,
              out_is_3d=False,
              backend=executor.kind,
          ),
          "moe_gate_up",
      )
      gate_part, up_part = jnp.split(gate_up_out, 2, axis=-1)
      act_hidden = _apply_gated_activation(
          gate_part,
          up_part,
          activation=activation,
          swiglu_limit=swiglu_limit,
          out_dtype=x_sh.dtype,
          gated_activation=gated_activation,
      )
      act_prescaled = (act_hidden.astype(jnp.float32) * w_rows[:, None]).astype(x_sh.dtype)
      expert_out_tc = _gmm_fp8_or_ref(
          act_prescaled,
          w_dn_use,
          local_gs,
          x_sh.dtype,
          moe_fp8=executor.moe_fp8,
          is_tpu=use_tc_kernels,
          out_is_3d=use_3d_gmm,
          backend=executor.kind,
      )

      if use_tc_kernels:
        from maxtext.kernels.ragged import ragged_sort_tc  # pylint: disable=import-outside-toplevel

        combined_ag = ragged_sort_tc.ring_ragged_unsort_tc(
            expert_out_tc,
            tc_routing,
            top_k,
            jnp.ravel(route_w_ag).astype(jnp.float32),
            gather_block_size=1024,
            mask_padding=True,
            flatten_block_size=eff_flat_blk,
            prescaled=True,
            out_3d=use_3d_gmm,
        ).astype(x_sh.dtype)
      else:
        safe_tok_out = jnp.where(valid_win, token_ids_win, 0)
        valid_out = jnp.where(valid_win[:, None], expert_out_tc.astype(_COMBINE_DTYPE), 0.0)
        combined_ag = (
            jnp.zeros((total_ag_tokens, d_dim), dtype=_COMBINE_DTYPE).at[safe_tok_out].add(valid_out).astype(x_sh.dtype)
        )

      if gather_ep:
        tc_combine = is_tpu and executor.ep_combine_mode == "tensorcore"
        combined_loc = _ep_combine_tokens(combined_ag, ep_axis_tc, executor.moe_fp8, is_tpu, tc_combine)
      elif ep_size > 1:
        # Tokens are replicated across `ep_axis_tc` (e.g. decode S=1); sum disjoint shard expert outputs.
        tc_combine = is_tpu and executor.ep_combine_mode == "tensorcore"

        def _psum_fn(arr: jax.Array) -> jax.Array:
          return jax.lax.psum(arr.astype(_COMBINE_DTYPE), ep_axis_tc).astype(x_sh.dtype)

        combined_loc = on_tensor_core(_psum_fn, tc_combine)(combined_ag)
      else:
        combined_loc = combined_ag
      return jnp.reshape(combined_loc, (b_loc, seq_len, d_dim))

    if ep_size == 1:
      if executor.ragged_buffer_factor > 0.0:
        buf_cap = max(1, int(math.ceil(num_slots * executor.ragged_buffer_factor)))
        slot_valid = _truncate_slots_by_buffer(safe_idx, slot_valid, num_experts=num_experts, buf_cap=buf_cap)
      if executor.capacity_factor > 0.0 or executor.ragged_buffer_factor > 0.0:
        slot_valid = checkpoint_name(slot_valid.astype(jnp.int32), "moe_routing") != 0

      sort_key = jnp.where(slot_valid, safe_idx, num_experts)
      perm = checkpoint_name(jnp.argsort(sort_key, stable=True), "moe_routing")
      raw_inv_perm = jnp.argsort(perm)
      group_sizes = checkpoint_name(
          jnp.bincount(safe_idx, weights=slot_valid.astype(jnp.int32), length=num_experts).astype(jnp.int32),
          "moe_routing",
      )
      valid_count = jnp.sum(group_sizes)
      use_sc_rsort = (
          executor.use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(num_slots, d_dim, flat_x.dtype)
      )
      inv_perm = raw_inv_perm
      inv_perm_bwd = raw_inv_perm

      if use_sc_rsort:
        from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

        inv_perm = checkpoint_name(raw_inv_perm, "moe_routing")
        slot_rows = jnp.repeat(flat_x, top_k, axis=0)
        sorted_x = ragged_sort.a2a_ragged_sort(slot_rows, perm, valid_count)
      else:
        inv_perm_bwd = (
            jnp.reshape(jnp.swapaxes(jnp.reshape(raw_inv_perm, (num_tokens, top_k)), 0, 1), (num_slots,))
            if use_slot_major
            else raw_inv_perm
        )
        inv_perm_bwd = checkpoint_name(inv_perm_bwd, "moe_routing")
        sorted_x = _gather_token_slots(flat_x, perm, inv_perm_bwd, top_k, use_slot_major)
        sorted_x = jnp.where((jnp.arange(num_slots, dtype=jnp.int32) < valid_count)[:, None], sorted_x, 0)
      sorted_x = _tag_disp_ep(sorted_x, executor.disp_ep_tags)

      expert_out = _local_expert_forward(sorted_x, local_projs, group_sizes, _COMBINE_DTYPE)

      if use_sc_rsort:
        if _can_use_sparsecore_ragged_sort(num_slots, d_dim, expert_out.dtype):
          from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

          unsorted = checkpoint_name(
              ragged_sort.a2a_ragged_unsort(expert_out, inv_perm, num_slots).astype(x.dtype),
              "moe_routed_slots",
          )
        else:
          unsorted = checkpoint_name(_permute_rows(expert_out, inv_perm, perm).astype(x.dtype), "moe_routed_slots")
        valid, w = slot_valid, flat_w
        out_shape, sum_axis = (num_tokens, top_k, d_dim), 1
      elif use_slot_major:
        perm_kt = (perm % top_k) * num_tokens + (perm // top_k)
        unsorted = checkpoint_name(_permute_rows(expert_out, inv_perm_bwd, perm_kt).astype(x.dtype), "moe_routed_slots")
        valid = jnp.reshape(jnp.swapaxes(jnp.reshape(slot_valid, (num_tokens, top_k)), 0, 1), (num_slots,))
        w = jnp.reshape(jnp.swapaxes(jnp.reshape(flat_w, (num_tokens, top_k)), 0, 1), (num_slots,))
        out_shape, sum_axis = (top_k, num_tokens, d_dim), 0
      else:
        unsorted = checkpoint_name(_permute_rows(expert_out, inv_perm_bwd, perm).astype(x.dtype), "moe_routed_slots")
        valid, w = slot_valid, flat_w
        out_shape, sum_axis = (num_tokens, top_k, d_dim), 1

      eff_w = jnp.where(valid, w.astype(_COMBINE_DTYPE), 0.0)
      safe_out = jnp.where(valid[:, None], unsorted.astype(_COMBINE_DTYPE), 0.0)
      weighted = safe_out * eff_w[:, None]
      combined = jnp.sum(jnp.reshape(weighted, out_shape), axis=sum_axis)
      if tp_axes and not has_norm:
        combined = jax.lax.psum(combined, tp_axes)
      return jnp.reshape(combined, (b_loc, seq_len, d_dim))

    # Multi-device Expert Parallelism (EP > 1) via ragged_all_to_all.
    ep_id = jax.lax.axis_index(ep_axis)

    def _ep_dispatch_round(
        f_x: jax.Array,
        s_idx: jax.Array,
        r_valid: jax.Array,
        buf_len: int,
        projs_in: tuple[jax.Array, ...],
        *,
        clamp_to_buf: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      n_slots_in = s_idx.shape[0]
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

      if executor.capacity_factor > 0.0 or clamp_to_buf:
        round_valid = checkpoint_name(round_valid.astype(jnp.int32), "moe_routing") != 0

      send_key = jnp.where(round_valid, s_idx, num_experts)
      send_perm = checkpoint_name(jnp.argsort(send_key, stable=True), "moe_routing")
      raw_inv_send_perm = jnp.argsort(send_perm)
      inv_send_bwd = (
          jnp.reshape(jnp.swapaxes(jnp.reshape(raw_inv_send_perm, (num_tokens, top_k)), 0, 1), (n_slots_in,))
          if use_slot_major
          else raw_inv_send_perm
      )
      inv_send_bwd = checkpoint_name(inv_send_bwd, "moe_routing")
      send_x = _gather_token_slots(f_x, send_perm, inv_send_bwd, top_k, use_slot_major)

      counts_matrix = checkpoint_name(
          jnp.sum(jnp.reshape(round_exp_counts, (ep_size, ep_size, e_loc)), axis=2),
          "moe_routing",
      )
      recv_x = _ep_ragged_exchange(
          send_x,
          buf_len,
          counts_matrix,
          ep_id,
          ep_axis,
          is_tpu=is_tpu,
          zero_unwritten_fwd=False,
          zero_unwritten_bwd=True,
      )

      recv_exp_by_src = jax.lax.dynamic_slice_in_dim(round_exp_counts, ep_id * e_loc, e_loc, axis=1)
      local_group_sizes = checkpoint_name(jnp.sum(recv_exp_by_src, axis=0), "moe_routing")
      recv_valid_end = jnp.sum(local_group_sizes)
      chunk_sizes = jnp.reshape(recv_exp_by_src, (ep_size * e_loc,))
      chunk_ends = jnp.cumsum(chunk_sizes)
      row_idx = jnp.arange(buf_len, dtype=jnp.int32)
      chunk_idx = _chunk_indices_from_ends(chunk_ends, buf_len)
      recv_local_exp = jnp.where(row_idx < recv_valid_end, chunk_idx % e_loc, e_loc)

      local_perm = checkpoint_name(jnp.argsort(recv_local_exp, stable=True), "moe_routing")
      inv_local_perm = checkpoint_name(jnp.argsort(local_perm), "moe_routing")

      if executor.use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(buf_len, d_dim, recv_x.dtype):
        from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

        sorted_recv_x = ragged_sort.a2a_ragged_sort(recv_x, local_perm, recv_valid_end)
      else:
        sorted_recv_x = _permute_rows(recv_x, local_perm, inv_local_perm)
        sorted_recv_x = jnp.where((row_idx < recv_valid_end)[:, None], sorted_recv_x, 0)
      sorted_recv_x = _tag_disp_ep(sorted_recv_x, executor.disp_ep_tags)

      expert_out = _local_expert_forward(sorted_recv_x, projs_in, local_group_sizes, None)

      if executor.use_ragged_sort and is_tpu and _can_use_sparsecore_ragged_sort(buf_len, d_dim, expert_out.dtype):
        from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel

        recv_unsorted = ragged_sort.a2a_ragged_unsort(expert_out, inv_local_perm, recv_valid_end)
      else:
        recv_unsorted = _permute_rows(expert_out, inv_local_perm, local_perm)
        recv_unsorted = jnp.where((row_idx < recv_valid_end)[:, None], recv_unsorted, 0)

      returned_sorted_slots = _ep_ragged_exchange(
          recv_unsorted,
          n_slots_in,
          counts_matrix.T,
          ep_id,
          ep_axis,
          is_tpu=is_tpu,
          zero_unwritten_fwd=False,
          zero_unwritten_bwd=False,
      )
      if use_slot_major:
        send_perm_kt = (send_perm % top_k) * num_tokens + (send_perm // top_k)
        unsorted_kt = checkpoint_name(
            _permute_rows(returned_sorted_slots, inv_send_bwd, send_perm_kt).astype(x.dtype), "moe_routed_slots"
        )
        round_valid_kt = jnp.reshape(jnp.swapaxes(jnp.reshape(round_valid, (num_tokens, top_k)), 0, 1), (n_slots_in,))
        safe_slots = jnp.where(round_valid_kt[:, None], unsorted_kt.astype(_COMBINE_DTYPE), 0.0)
      else:
        unsorted_slots = checkpoint_name(
            _permute_rows(returned_sorted_slots, inv_send_bwd, send_perm).astype(x.dtype), "moe_routed_slots"
        )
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
    if executor.moe_fp8 and is_tpu and recv_buf_len < ep_size * num_slots:
      recv_buf_len = min(ep_size * num_slots, _align_up(recv_buf_len, _TOKAMAX_M_ALIGN))

    need_recv_clamp = (recv_buf_len < ep_size * num_slots) and not (
        ep_on_tokens and executor.ragged_buffer_factor <= 0.0 < executor.capacity_factor and eff_dbf <= 0.0
    )
    safe_slots, rem_valid, any_overflow = _ep_dispatch_round(
        flat_x,
        safe_idx,
        slot_valid,
        recv_buf_len,
        local_projs,
        clamp_to_buf=need_recv_clamp,
    )

    # Bounded receive buffer + conditional overflow round(s) with zero dropped tokens.
    if eff_dbf > 0.0 and recv_buf_len < ep_size * num_slots:
      max_overflow_rounds = max(1, int(math.ceil((ep_size * num_slots) / recv_buf_len)) - 1)

      @functools.partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)
      def _maybe_run_overflow_rounds(
          acc_slots: jax.Array,
          f_x: jax.Array,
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
              f_x, s_idx, cur_valid, recv_buf_len, round_projs, clamp_to_buf=True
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

      safe_slots = _maybe_run_overflow_rounds(safe_slots, flat_x, safe_idx, rem_valid, any_overflow, *local_projs)

    if use_slot_major:
      valid = jnp.reshape(jnp.swapaxes(jnp.reshape(slot_valid, (num_tokens, top_k)), 0, 1), (num_slots,))
      w = jnp.reshape(jnp.swapaxes(jnp.reshape(flat_w, (num_tokens, top_k)), 0, 1), (num_slots,))
      out_shape, sum_axis = (top_k, num_tokens, d_dim), 0
    else:
      valid, w = slot_valid, flat_w
      out_shape, sum_axis = (num_tokens, top_k, d_dim), 1
    eff_w = jnp.where(valid, w.astype(_COMBINE_DTYPE), 0.0)
    weighted = safe_slots * eff_w[:, None]
    combined = jnp.sum(jnp.reshape(weighted, out_shape), axis=sum_axis)
    if tp_axes and not has_norm:
      combined = jax.lax.psum(combined, tp_axes)
    return jnp.reshape(combined, (b_loc, seq_len, d_dim))

  x_in = kernels.ensure_explicit_spec(x, tokens_spec, mesh)
  weights_in = kernels.ensure_explicit_spec(weights, tokens_spec, mesh)
  proj_in = tuple(
      jax.tree.map(lambda leaf, s=spec: kernels.ensure_explicit_spec(leaf, s, mesh), p)
      for p, spec in zip(projections, proj_specs)
  )

  def _restore_out_spec(out: jax.Array) -> jax.Array:
    if ambient_mesh_is_explicit():
      if (orig_x_spec := getattr(jax.typeof(x).sharding, "spec", None)) is not None:
        return kernels.ensure_explicit_spec(out, orig_x_spec, mesh)
    elif extra_ep and tokens_spec != (exp_spec := P(batch_ax, expected_length_ax, None)):
      return jax.lax.with_sharding_constraint(out, jax.sharding.NamedSharding(mesh, exp_spec))
    return out

  if forced_routed_experts is None:
    sharded_fn = jax.shard_map(
        per_device,
        mesh=mesh,
        in_specs=(tokens_spec, tokens_spec, tokens_spec, *proj_specs),
        out_specs=tokens_spec,
        check_vma=False,
    )
    indices_in = kernels.ensure_explicit_spec(indices, tokens_spec, mesh)
    return _restore_out_spec(sharded_fn(x_in, weights_in, indices_in, *proj_in))

  def per_device_forced(
      x_sh: jax.Array,
      weights_sh: jax.Array,
      forced_sh: jax.Array,
      *proj_sh: jax.Array,
  ) -> jax.Array:
    eff_w_sh, eff_idx_sh = _apply_forced_routed_inputs(
        weights_sh,
        forced_sh,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        scores_are_logits=scores_are_logits,
        eps=eps,
    )
    return per_device(x_sh, eff_w_sh, eff_idx_sh, *proj_sh)

  sharded_forced_fn = jax.shard_map(
      per_device_forced,
      mesh=mesh,
      in_specs=(tokens_spec, tokens_spec, tokens_spec, *proj_specs),
      out_specs=tokens_spec,
      check_vma=False,
  )
  forced_in = kernels.ensure_explicit_spec(forced_routed_experts, tokens_spec, mesh)
  return _restore_out_spec(sharded_forced_fn(x_in, weights_in, forced_in, *proj_in))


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
    indices: jax.Array | None,
    wi_0: jax.Array,
    wi_1: jax.Array,
    wo: jax.Array,
    forced_routed_experts: jax.Array | None = None,
    *,
    executor: MoEExecutor = DENSE,
    activation: Callable[[jax.Array], jax.Array] = jax.nn.silu,
    swiglu_limit: float | None = None,
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    router_probs: jax.Array | None = None,
    norm_topk_prob: bool = False,
    routed_scaling_factor: float = 1.0,
    scores_are_logits: bool = False,
    eps: float = 0.0,
) -> jax.Array:
  """Executes selected experts with separate `(wi_0, wi_1, wo)` projections."""
  _validate_gated_activation(gated_activation, swiglu_limit)
  if wi_0.ndim != 3 or wi_1.ndim != 3 or wo.ndim != 3:
    raise ValueError(f"Expected 3D wi_0, wi_1, wo; got {wi_0.shape}, {wi_1.shape}, {wo.shape}.")
  num_experts = wi_0.shape[0]
  if forced_routed_experts is None:
    if indices is None:
      raise ValueError("indices must be provided when forced_routed_experts is None.")
    _validate_routed_inputs(x, weights, indices, num_experts)
    weights_source, replay_indices = weights, indices
  else:
    _validate_forced_routed_inputs(
        x,
        weights,
        indices,
        forced_routed_experts,
        num_experts,
        router_probs=router_probs,
    )
    weights_source = _resolve_forced_weights_source(weights, router_probs=router_probs)
    replay_indices = forced_routed_experts
  if wi_0.shape[1] != x.shape[2] or wo.shape[0] != num_experts or wo.shape[2] != x.shape[2]:
    raise ValueError(f"Incompatible expert weight shapes for x={x.shape}: wi_0={wi_0.shape}, wo={wo.shape}.")

  projections = (wi_0.astype(x.dtype), wi_1.astype(x.dtype), wo.astype(x.dtype))

  def _unsharded_inputs() -> tuple[jax.Array, jax.Array]:
    if forced_routed_experts is None:
      return weights_source, replay_indices
    return _apply_forced_routed_inputs(
        weights_source,
        replay_indices,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        scores_are_logits=scores_are_logits,
        eps=eps,
    )

  match executor.kind:
    case "dense":
      eff_weights, eff_indices = _unsharded_inputs()
      out = _dense_separate(
          x,
          eff_weights,
          eff_indices,
          *projections,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          capacity_factor=executor.capacity_factor,
          gated_activation=gated_activation,
      )
    case "ragged_dot":
      eff_weights, eff_indices = _unsharded_inputs()
      out = _grouped_unsharded(
          x,
          eff_weights,
          eff_indices,
          projections,
          fused=False,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          executor=executor,
          gated_activation=gated_activation,
      )
    case "gmm_v2" | "tokamax":
      out = _sharded_grouped(
          x,
          weights_source,
          replay_indices,
          projections,
          fused=False,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          executor=executor,
          forced_routed_experts=forced_routed_experts,
          norm_topk_prob=norm_topk_prob,
          routed_scaling_factor=routed_scaling_factor,
          scores_are_logits=scores_are_logits,
          eps=eps,
          gated_activation=gated_activation,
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
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    is_tpu: bool = False,
) -> jax.Array:
  """Executes fused routed experts on a single device when no `Mesh` is in scope."""
  _validate_gated_activation(gated_activation, swiglu_limit)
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
        gated_activation=gated_activation,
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
            gated_activation=gated_activation,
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
      gated_activation=gated_activation,
  )
  return jax.ad_checkpoint.checkpoint_name(out.astype(x.dtype), "moe_routed_output")


def routed_experts_fused(
    x: jax.Array,
    weights: jax.Array,
    indices: jax.Array | None,
    gate_up_proj: jax.Array,
    down_proj: jax.Array,
    forced_routed_experts: jax.Array | None = None,
    *,
    executor: MoEExecutor = DENSE,
    activation: Callable[[jax.Array], jax.Array] = jax.nn.silu,
    swiglu_limit: float | None = None,
    gated_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    router_probs: jax.Array | None = None,
    norm_topk_prob: bool = False,
    routed_scaling_factor: float = 1.0,
    scores_are_logits: bool = False,
    eps: float = 0.0,
) -> jax.Array:
  """Executes selected experts with fused 3D `(E, D, 2*M)` or 4D `(E, D, 2, M)` `gate_up_proj`."""
  _validate_gated_activation(gated_activation, swiglu_limit)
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
  if forced_routed_experts is None:
    if indices is None:
      raise ValueError("indices must be provided when forced_routed_experts is None.")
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
            gated_activation=gated_activation,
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
            gated_activation=gated_activation,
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
            gated_activation=gated_activation,
        )
      case other:
        raise ValueError(f"Unknown MoE executor kind {other!r}; expected 'dense', 'ragged_dot', 'gmm_v2', or 'tokamax'.")
    return checkpoint_name(out.astype(x.dtype), "moe_routed_output")

  _validate_forced_routed_inputs(
      x,
      weights,
      indices,
      forced_routed_experts,
      num_experts,
      router_probs=router_probs,
  )
  if gate_up_proj.shape[1] != x.shape[2] or down_proj.shape[0] != num_experts or down_proj.shape[2] != x.shape[2]:
    raise ValueError(
        f"Incompatible fused expert weight shapes for x={x.shape}: "
        f"gate_up_proj={gate_up_proj.shape}, down_proj={down_proj.shape}."
    )

  projections = (gate_up_proj.astype(x.dtype), down_proj.astype(x.dtype))
  weights_source = _resolve_forced_weights_source(
      weights,
      router_probs=router_probs,
  )

  match executor.kind:
    case "dense":
      eff_weights, eff_indices = _apply_forced_routed_inputs(
          weights_source,
          forced_routed_experts,
          norm_topk_prob=norm_topk_prob,
          routed_scaling_factor=routed_scaling_factor,
          scores_are_logits=scores_are_logits,
          eps=eps,
      )
      out = _dense_fused(
          x,
          eff_weights,
          eff_indices,
          *projections,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          capacity_factor=executor.capacity_factor,
          gated_activation=gated_activation,
      )
    case "ragged_dot":
      eff_weights, eff_indices = _apply_forced_routed_inputs(
          weights_source,
          forced_routed_experts,
          norm_topk_prob=norm_topk_prob,
          routed_scaling_factor=routed_scaling_factor,
          scores_are_logits=scores_are_logits,
          eps=eps,
      )
      out = _grouped_unsharded(
          x,
          eff_weights,
          eff_indices,
          projections,
          fused=True,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          executor=executor,
          gated_activation=gated_activation,
      )
    case "gmm_v2" | "tokamax":
      out = _sharded_grouped(
          x,
          weights_source,
          forced_routed_experts,
          projections,
          fused=True,
          num_experts=num_experts,
          activation=activation,
          swiglu_limit=swiglu_limit,
          executor=executor,
          forced_routed_experts=forced_routed_experts,
          norm_topk_prob=norm_topk_prob,
          routed_scaling_factor=routed_scaling_factor,
          scores_are_logits=scores_are_logits,
          eps=eps,
          gated_activation=gated_activation,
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
