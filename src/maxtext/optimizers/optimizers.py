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

# pylint: disable=bare-except, consider-using-generator, too-many-positional-arguments
"""Utils that are only interesting to MaxText."""

import functools
import math
import re
from typing import Any
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp

import optax
from optax.contrib._muon import MuonDimensionNumbers as optax_mdn
from optax.contrib._muon import muon as optax_muon
from maxtext.common import train_state_nnx
from maxtext.common.common_types import DecoderBlockType, UntrainableParam
from maxtext.optimizers import reshape_utils
from maxtext.optimizers.muon import muon as maxtext_muon
from maxtext.optimizers.split_muon import split_muon
from maxtext.utils import max_logging
from maxtext.utils import sharding as sharding_lib
from maxtext.utils.muon_utils import NESTED_SCAN_AXIS_NAME
from maxtext.utils.muon_utils import MOE_BLOCK_NAMES
from maxtext.utils.muon_utils import get_muon_weight_dimension_numbers
from maxtext.utils.muon_utils import get_scan_axes
from maxtext.utils.muon_utils import get_split_output_chunks_tree
from maxtext.utils.maxtext_muon_utils import get_maxtext_muon_weight_dimension_numbers


def get_path_mask_fn(patterns, match_returns_true=True):
  """Helper to create a mask function from a list of regex patterns."""
  if not patterns:
    return None

  compiled_patterns = [re.compile(pattern) for pattern in patterns]

  def mask_fn(params):
    def _is_masked(path, _):
      # Join path keys into a single string for pattern matching (e.g., "layer1/bias")
      path_str = jax.tree_util.keystr(path, simple=True, separator="/")
      matched = any(pattern.search(path_str) for pattern in compiled_patterns)
      return matched if match_returns_true else not matched

    return jax.tree_util.tree_map_with_path(_is_masked, params)

  return mask_fn


def _get_effective_freeze_patterns(config) -> tuple[list[str], list[str]]:
  """Returns `(trainable_patterns, frozen_patterns)` configured via regex masks."""
  trainable_patterns = list(config.trainable_parameters_mask)
  frozen_patterns = list(config.frozen_parameters_mask)
  return trainable_patterns, frozen_patterns


def _build_path_trainable_predicate(config):
  """Returns `is_trainable_path(path_str: str) -> bool`, or None if no regex freeze masks are set."""
  trainable_patterns, frozen_patterns = _get_effective_freeze_patterns(config)
  if not trainable_patterns and not frozen_patterns:
    return None

  compiled_trainable = [re.compile(p) for p in trainable_patterns]
  compiled_frozen = [re.compile(p) for p in frozen_patterns]

  def is_trainable_path(path_str: str) -> bool:
    is_trainable = True
    if compiled_trainable:
      is_trainable = any(p.search(path_str) for p in compiled_trainable)
    if is_trainable and compiled_frozen:
      if any(p.search(path_str) for p in compiled_frozen):
        is_trainable = False
    return is_trainable

  return is_trainable_path


def get_freeze_mask_fn(config):
  """Creates a boolean mask function returning True for frozen leaves and False for trainable ones.

  Supports `trainable_parameters_mask` (whitelist) and `frozen_parameters_mask` (blacklist, which takes
  precedence when both are set). Returns None when neither mask is configured.
  """
  is_trainable_path = _build_path_trainable_predicate(config)
  if is_trainable_path is None:
    return None

  def mask_fn(params):
    def _is_path_frozen(path, _):
      path_str = jax.tree_util.keystr(path, simple=True, separator="/")
      return not is_trainable_path(path_str)

    return jax.tree_util.tree_map_with_path(_is_path_frozen, params)

  return mask_fn


def get_trainable_param_filter(config) -> nnx.filterlib.Filter:
  """Returns an NNX Filter matching only trainable parameters according to config."""
  base_param_type = (
      getattr(nnx, "LoRAParam", nnx.Param) if getattr(getattr(config, "lora", None), "enable_lora", False) else nnx.Param
  )
  is_trainable_path = _build_path_trainable_predicate(config)
  if is_trainable_path is None:
    return base_param_type

  base_pred = nnx.filterlib.to_predicate(base_param_type)

  def _trainable_predicate(path, x) -> bool:
    if not base_pred(path, x):
      return False
    path_str = "/".join(str(p) for p in path)
    return is_trainable_path(path_str)

  return _trainable_predicate


def _filter_tree_for_target(source_tree, target_tree):
  """Extracts the subset of `source_tree` whose keys and container types (`nnx.State` vs `dict`) match `target_tree`."""
  if source_tree is None:
    return None

  def _filter_node(s_node, t_node):
    s_is_map = isinstance(s_node, (nnx.State, dict)) and not isinstance(s_node, nnx.Variable)
    t_is_map = isinstance(t_node, (nnx.State, dict)) and not isinstance(t_node, nnx.Variable)
    if s_is_map and t_is_map:
      s_map = s_node.raw_mapping if isinstance(s_node, nnx.State) else s_node
      t_map = t_node.raw_mapping if isinstance(t_node, nnx.State) else t_node
      filtered = {k: _filter_node(s_map[k], v) for k, v in t_map.items() if k in s_map}
      return nnx.State(filtered) if isinstance(t_node, nnx.State) else filtered
    return s_node

  return _filter_node(source_tree, target_tree)


def get_adamw_mask(config):
  """Create a mask function for AdamW optimizer to exclude certain parameters from weight decay."""
  return get_path_mask_fn(config.adamw_mask, match_returns_true=False)


def untrainable_paths(model):
  """Paths ("a/b/c") of `model`'s UntrainableParam weights; empty unless `model` is an NNX module."""
  if not isinstance(model, nnx.Module):
    return frozenset()
  untrainable = nnx.to_flat_state(nnx.state(model, UntrainableParam))
  return frozenset("/".join(str(key) for key in path) for path, _ in untrainable)


def _path_str(path):
  """A pytree key path as "a/b/c"."""
  return jax.tree_util.keystr(path, simple=True, separator="/")


def _is_frozen(path, frozen_paths):
  """True if `path` is the path of a weight in `frozen_paths`."""
  return _path_str(path) in frozen_paths


def freeze_params(tx, frozen_paths):
  """Wraps `tx` so the weights at `frozen_paths` get no update, weight decay or optimizer state."""
  if frozen_paths:

    def labels(params):
      # Stop at each frozen weight so `optax.masked` swaps all of it for one `MaskedNode`, both in `init`, where the
      # weight is an `nnx.Variable`, and in `update`, where it is a plain value. A Variable left around the
      # `MaskedNode` keeps its sharding metadata, for which `nnx.get_partition_spec` (used by Tunix's
      # `PeftTrainer._shard_optimizer`) returns a `PartitionSpec` that matches no array.
      return jax.tree_util.tree_map_with_path(
          lambda path, _: "frozen" if _is_frozen(path, frozen_paths) else "trainable",
          params,
          is_leaf=lambda path, _: _is_frozen(path, frozen_paths),
          is_leaf_takes_path=True,
      )

    tx = optax.multi_transform({"trainable": tx, "frozen": optax.set_to_zero()}, labels)

  def init(params):
    # An optimizer built without the model would otherwise apply weight decay to these weights.
    for path, variable in jax.tree_util.tree_leaves_with_path(params, is_leaf=lambda x: isinstance(x, nnx.Variable)):
      name = _path_str(path)
      if isinstance(variable, UntrainableParam) and name not in frozen_paths:
        raise ValueError(f"UntrainableParam weights would be trained: {name}. Pass the model to get_optimizer.")
    return tx.init(params)

  if frozen_paths:
    init.has_freeze_partition = True
  return tx._replace(init=init)


def _compute_rolling_stats(arr: jax.Array, count: jax.Array, interval: int):
  """Computes mean and unbiased std (Bessel's correction) over a rolling window."""
  valid_elements = jnp.minimum(count, interval)
  safe_elements = jnp.maximum(1, valid_elements)
  mask = jnp.arange(interval) < valid_elements

  mean = jnp.sum(jnp.where(mask, arr, 0.0)) / safe_elements
  sq_diff = jnp.where(mask, (arr - mean) ** 2, 0.0)

  # Use Bessel's correction (N - 1) for unbiased variance to align with torch.std
  variance = jnp.sum(sq_diff) / jnp.maximum(1, valid_elements - 1)
  std = jnp.sqrt(variance)
  return mean, std


def skip_step_on_spikes(
    inner_opt: optax.GradientTransformation, interval: int, scaling_factor: float
) -> optax.GradientTransformationExtraArgs:
  """Wrapper that skips updates when loss or grad_norm spike.

  This wrapper calculates a rolling mean and standard deviation (using
  Bessel's correction) over the last `interval` steps for both the loss
  and the gradient norm. If the current step's loss or gradient norm
  exceeds `mean + scaling_factor * std`, the update is zeroed and the
  optimizer state is not advanced, effectively skipping the step.

  Reference implementation:
  https://github.com/allenai/OLMo-core/blob/c757b7c3c15197154c753d883330afbfa4869dcc/src/olmo_core/optim/skip_step_optimizer.py#L12

  Args:
    inner_opt: The inner Optax gradient transformation to wrap.
    interval: The number of recent steps to use for calculating mean and std.
    scaling_factor: The multiplier for standard deviation to set the spike threshold.

  Returns:
    An optax.GradientTransformationExtraArgs that skips spikes.
  """

  def init_fn(params):
    return {
        "inner_state": inner_opt.init(params),
        "losses": jnp.zeros(interval, dtype=jnp.float32),
        "grad_norms": jnp.zeros(interval, dtype=jnp.float32),
        "count": jnp.zeros((), dtype=jnp.int32),
        "is_skipped": jnp.array(False, dtype=jnp.bool_),
    }

  def update_fn(updates, state, params=None, **extra_args):
    # Using `pop()` removes `loss` and `grad_norm` from `extra_args` before they are
    # passed downstream to `inner_opt.update()`. This prevents `TypeError` if the
    # inner optimizer doesn't explicitly accept these as `kwargs`.
    loss = extra_args.pop("loss", None)
    grad_norm = extra_args.pop("grad_norm", None)

    # Fallback to standard update if loss is not provided
    if loss is None:
      inner_updates, new_inner_state = inner_opt.update(updates, state["inner_state"], params, **extra_args)
      return inner_updates, {
          "inner_state": new_inner_state,
          "losses": state["losses"],
          "grad_norms": state["grad_norms"],
          "count": state["count"],
          "is_skipped": jnp.array(False, dtype=jnp.bool_),
      }

    count = state["count"]
    losses = state["losses"]
    grad_norms = state["grad_norms"]

    # Ensure non-finite metrics are never treated as valid
    is_finite = jnp.isfinite(loss)
    if grad_norm is not None:
      is_finite = jnp.logical_and(is_finite, jnp.isfinite(grad_norm))

    # Compute rolling stats
    loss_mean, loss_std = _compute_rolling_stats(losses, count, interval)
    grad_norm_mean, grad_norm_std = _compute_rolling_stats(grad_norms, count, interval)

    # Check if the current metrics are within the allowed thresholds
    is_loss_ok = (loss - loss_mean) <= scaling_factor * loss_std
    if grad_norm is not None:
      is_grad_norm_ok = (grad_norm - grad_norm_mean) <= scaling_factor * grad_norm_std
      is_ok = jnp.logical_and(is_loss_ok, is_grad_norm_ok)
    else:
      is_ok = is_loss_ok

    # Only enforce skip if we have at least half the interval filled (or 2 elements minimum).
    # Warmup permits normal variations before statistics stabilize, but never non-finite values.
    min_history = max(2, interval // 2)
    is_warmup = (count + 1) < min_history
    is_ok = jnp.logical_and(is_finite, jnp.logical_or(is_warmup, is_ok))

    # Conditionally execute the inner optimizer to prevent momentum poisoning
    def do_update():
      return inner_opt.update(updates, state["inner_state"], params, **extra_args)

    def skip_update():
      # b/500923599: Investigate logging compatible with jax.jit, jax.lax.cond, and Pathway
      # Match the dtypes `do_update` returns (e.g. bf16 updates from bf16 params while
      # gradients are float32), since both `jax.lax.cond` branches must agree.
      update_avals = jax.eval_shape(lambda: do_update()[0])
      inner_updates = jax.tree_util.tree_map(lambda u, a: jnp.zeros_like(u, dtype=a.dtype), updates, update_avals)
      return inner_updates, state["inner_state"]

    inner_updates, new_inner_state = jax.lax.cond(is_ok, do_update, skip_update)

    # Update rolling buffers (append only finite values so spikes become the new baseline without NaN poisoning)
    idx = count % interval
    new_losses = jnp.where(is_finite, losses.at[idx].set(loss), losses)

    new_grad_norms = grad_norms
    if grad_norm is not None:
      new_grad_norms = jnp.where(is_finite, grad_norms.at[idx].set(grad_norm), grad_norms)

    new_count = jnp.where(is_finite, count + 1, count)

    new_state = {
        "inner_state": new_inner_state,
        "losses": new_losses,
        "grad_norms": new_grad_norms,
        "count": new_count,
        "is_skipped": jnp.logical_not(is_ok),
    }
    return inner_updates, new_state

  return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def _resolve_mask_container(mask, tree):
  """Matches `mask` keys and container type (`nnx.State` vs `dict`) to `tree`."""
  if isinstance(mask, (nnx.State, dict)) and isinstance(tree, (nnx.State, dict)):
    return _filter_tree_for_target(mask, tree)
  if isinstance(mask, nnx.State) and not isinstance(tree, nnx.State):
    return nnx.to_pure_dict(mask)
  return mask


def _is_split_spec_leaf(x) -> bool:
  return x is None or (isinstance(x, tuple) and len(x) == 2 and all(isinstance(v, int) for v in x))


def _extract_split_spec_tree(chunks_tree, dim_nums):
  """Maps each split leaf to `(output_axis, num_chunks)` from `dim_nums`, or `None` otherwise."""
  resolved_chunks = _resolve_mask_container(chunks_tree, dim_nums)

  def _extract_spec(num_chunks: int, dim_num):
    if num_chunks <= 1 or dim_num is None:
      return None
    out_ax = dim_num.output_axis
    if isinstance(out_ax, int):
      return (out_ax, num_chunks)
    out_axes = tuple(out_ax)
    if len(out_axes) != 1:
      raise ValueError(f"split_output_chunks > 1 requires a single output_axis, got {out_axes}")
    return (out_axes[0], num_chunks)

  return jax.tree.map(
      _extract_spec,
      resolved_chunks,
      dim_nums,
      is_leaf=lambda c: isinstance(c, int) and not isinstance(c, bool),
  )


def _normalize_split_axis(axis: int, shape: tuple[int, ...]) -> int:
  ndim = len(shape)
  if not -ndim <= axis < ndim:
    raise ValueError(f"split output axis {axis} out of range for shape {shape}.")
  return axis % ndim


def _get_explicit_sharding(a) -> jax.sharding.NamedSharding | None:
  """Returns `a`'s `NamedSharding` if `a` uses Explicit mesh axes, else `None`."""
  try:
    sharding = jax.typeof(a).sharding
  except (TypeError, AttributeError):
    return None
  if isinstance(sharding, jax.sharding.NamedSharding) and reshape_utils.is_explicit_axes(sharding):
    return sharding
  return None


def _split_output_tree(split_specs, tree):
  """Reshapes leaves with `k > 1` chunks from `(..., k * d, ...)` to `(..., k, d, ...)` along `output_axis`."""
  if tree is None:
    return None
  resolved_specs = _resolve_mask_container(split_specs, tree)

  def _split_leaf(spec: tuple[int, int] | None, leaf):
    if spec is None or leaf is None:
      return leaf
    split_axis, k = spec

    def _reshape_split(a):
      norm_ax = _normalize_split_axis(split_axis, a.shape)
      size = a.shape[norm_ax]
      if size % k != 0:
        raise ValueError(f"Split output axis {norm_ax} of size {size} is not divisible by {k} for shape {a.shape}.")
      new_shape = (*a.shape[:norm_ax], k, size // k, *a.shape[norm_ax + 1 :])
      sharding = _get_explicit_sharding(a)
      if sharding is not None:
        out_mesh_axes = reshape_utils.get_dim_mesh_axes(sharding, norm_ax)
        out_shards = math.prod(sharding.mesh.shape.get(axis, 1) for axis in out_mesh_axes)
        padded_spec = list(sharding.spec) + [None] * max(0, a.ndim - len(sharding.spec))
        if out_shards > 1 and k % out_shards == 0:
          split_spec = jax.sharding.PartitionSpec(
              *(padded_spec[:norm_ax] + [padded_spec[norm_ax], None] + padded_spec[norm_ax + 1 :])
          )
        else:
          if out_mesh_axes:
            work_spec = jax.sharding.PartitionSpec(*(padded_spec[:norm_ax] + [None] + padded_spec[norm_ax + 1 :]))
            a = jax.reshard(a, jax.sharding.NamedSharding(sharding.mesh, work_spec))
          split_spec = jax.sharding.PartitionSpec(*(padded_spec[:norm_ax] + [None, None] + padded_spec[norm_ax + 1 :]))
        return jnp.reshape(a, new_shape, out_sharding=jax.sharding.NamedSharding(sharding.mesh, split_spec))
      return jnp.reshape(a, new_shape)

    return jax.tree.map(_reshape_split, leaf)

  return jax.tree.map(_split_leaf, resolved_specs, tree, is_leaf=_is_split_spec_leaf)


class _SplitLeafShardings:
  """Per-array pre-split Explicit shardings captured for a single split leaf."""

  def __init__(self, shardings: tuple[jax.sharding.NamedSharding | None, ...]):
    self.shardings = shardings


def _extract_explicit_sharding_tree(split_specs, tree):
  """Captures pre-split Explicit shardings for every split leaf in `tree`."""
  if tree is None:
    return None
  resolved_specs = _resolve_mask_container(split_specs, tree)

  def _extract_leaf(spec: tuple[int, int] | None, leaf):
    if spec is None or leaf is None or isinstance(leaf, optax.MaskedNode):
      return None
    arr_leaves = jax.tree.leaves(leaf)
    if not arr_leaves:
      return None
    return _SplitLeafShardings(tuple(_get_explicit_sharding(a) for a in arr_leaves))

  return jax.tree.map(_extract_leaf, resolved_specs, tree, is_leaf=_is_split_spec_leaf)


def _merge_output_tree(split_specs, tree, target_shardings=None):
  """Reshapes split leaves `(..., k, d, ...)` back to `(..., k * d, ...)`."""
  if tree is None:
    return None
  resolved_specs = _resolve_mask_container(split_specs, tree)
  resolved_targets = _resolve_mask_container(target_shardings, tree) if target_shardings is not None else None

  def _merge_leaf(spec: tuple[int, int] | None, leaf, target_leaf: _SplitLeafShardings | None = None):
    if spec is None or leaf is None or isinstance(leaf, optax.MaskedNode):
      return leaf
    arr_leaves, treedef = jax.tree.flatten(leaf)
    if not arr_leaves:
      return leaf
    split_axis, k = spec

    def _reshape_merge(a, target_sharding: jax.sharding.NamedSharding | None = None):
      orig_ndim = a.ndim - 1
      norm_ax = _normalize_split_axis(split_axis, (0,) * orig_ndim)
      new_shape = (*a.shape[:norm_ax], k * a.shape[norm_ax + 1], *a.shape[norm_ax + 2 :])
      sharding = _get_explicit_sharding(a)
      if sharding is not None:
        padded_spec = list(sharding.spec) + [None] * max(0, a.ndim - len(sharding.spec))
        if padded_spec[norm_ax + 1] is not None:
          unshard_spec = jax.sharding.PartitionSpec(*(padded_spec[: norm_ax + 1] + [None] + padded_spec[norm_ax + 2 :]))
          a = jax.reshard(a, jax.sharding.NamedSharding(sharding.mesh, unshard_spec))
        merged_spec = jax.sharding.PartitionSpec(
            *(padded_spec[:norm_ax] + [padded_spec[norm_ax]] + padded_spec[norm_ax + 2 :])
        )
        res = jnp.reshape(a, new_shape, out_sharding=jax.sharding.NamedSharding(sharding.mesh, merged_spec))
        if target_sharding is not None and target_sharding != jax.typeof(res).sharding:
          res = jax.reshard(res, target_sharding)
        return res
      return jnp.reshape(a, new_shape)

    if target_leaf is not None:
      if not isinstance(target_leaf, _SplitLeafShardings) or len(arr_leaves) != len(target_leaf.shardings):
        raise ValueError(
            "Target sharding structure mismatch when merging split output leaf: "
            f"expected {len(target_leaf.shardings) if isinstance(target_leaf, _SplitLeafShardings) else target_leaf!r}"
            f" array(s), got {len(arr_leaves)}."
        )
      return treedef.unflatten([_reshape_merge(a, sh) for a, sh in zip(arr_leaves, target_leaf.shardings)])
    return treedef.unflatten([_reshape_merge(a) for a in arr_leaves])

  if resolved_targets is not None:
    return jax.tree.map(_merge_leaf, resolved_specs, tree, resolved_targets, is_leaf=_is_split_spec_leaf)
  return jax.tree.map(_merge_leaf, resolved_specs, tree, is_leaf=_is_split_spec_leaf)


def _map_opt_state_trees(fn, state):
  """Applies `fn` to every parameter-shaped tree (`mu`, `nu`) inside an Optax Muon `PartitionState`."""
  if isinstance(state, dict):
    return type(state)((k, _map_opt_state_trees(fn, v)) for k, v in state.items())
  if isinstance(state, tuple) and hasattr(state, "_fields"):
    replacements = {
        f: fn(getattr(state, f)) if f in ("mu", "nu") else _map_opt_state_trees(fn, getattr(state, f))
        for f in state._fields
    }
    return state._replace(**replacements)
  if isinstance(state, tuple):
    return tuple(_map_opt_state_trees(fn, s) for s in state)
  return state


def _build_split_output_optax_muon(muon_kwargs: dict[str, Any], split_chunks_tree) -> optax.GradientTransformation:
  """Wraps `optax_muon` so split output tensors (pre-fused MoE `wi`, per-head Q/K/V, MLA `wkv_b`) are
  orthogonalized per chunk while keeping optimizer state in the original unsplit parameter shape."""
  dim_nums = muon_kwargs["muon_weight_dimension_numbers"]
  split_specs = _extract_split_spec_tree(split_chunks_tree, dim_nums)

  def _shifted_dim_nums_fn(split_params):
    resolved_specs = _resolve_mask_container(split_specs, split_params)
    resolved_dims = _resolve_mask_container(dim_nums, split_params)

    def _shift_leaf(spec, d, leaf):
      if spec is None or d is None:
        return d
      arr_leaves = jax.tree.leaves(leaf)
      if not arr_leaves:
        return d
      orig_ndim = arr_leaves[0].ndim - 1
      out_ax, _ = spec
      norm_out = out_ax % orig_ndim
      red = (d.reduction_axis,) if isinstance(d.reduction_axis, int) else tuple(d.reduction_axis)
      norm_red = tuple(ax % orig_ndim for ax in red)
      shifted_red = tuple(ax + 1 if ax >= norm_out else ax for ax in norm_red)
      return optax_mdn(reduction_axis=shifted_red, output_axis=(norm_out + 1,))

    return jax.tree.map(_shift_leaf, resolved_specs, resolved_dims, split_params, is_leaf=_is_split_spec_leaf)

  inner_kwargs = dict(muon_kwargs)
  inner_kwargs["muon_weight_dimension_numbers"] = _shifted_dim_nums_fn
  inner_opt = optax_muon(**inner_kwargs)  # pyrefly: ignore[bad-argument-type]

  def init_fn(params):
    param_shardings = _extract_explicit_sharding_tree(split_specs, params)
    split_state = inner_opt.init(_split_output_tree(split_specs, params))
    return _map_opt_state_trees(
        lambda t: _merge_output_tree(split_specs, t, target_shardings=param_shardings), split_state
    )

  def update_fn(updates, state, params=None):
    update_shardings = _extract_explicit_sharding_tree(split_specs, updates)
    ref_shardings = _extract_explicit_sharding_tree(split_specs, params) if params is not None else update_shardings
    split_updates = _split_output_tree(split_specs, updates)
    split_state = _map_opt_state_trees(lambda t: _split_output_tree(split_specs, t), state)
    split_params = _split_output_tree(split_specs, params)
    new_updates, new_state = inner_opt.update(split_updates, split_state, split_params)
    return (
        _merge_output_tree(split_specs, new_updates, target_shardings=update_shardings),
        _map_opt_state_trees(lambda t: _merge_output_tree(split_specs, t, target_shardings=ref_shardings), new_state),
    )

  return optax.GradientTransformation(init_fn, update_fn)


def get_optimizer(config, learning_rate_schedule, model=None, mesh=None, frozen_paths=None):
  """Create optimizer. `frozen_paths` overrides `untrainable_paths(model)`, for callers that run under jit."""
  if config.opt_type == "adamw":
    # Create AdamW Optimizer following Llama2's training details, see https://arxiv.org/pdf/2307.09288.pdf section 2.2
    base_opt = optax.adamw(
        learning_rate_schedule,
        b1=config.adam_b1,
        b2=config.adam_b2,
        eps=config.adam_eps,
        eps_root=config.adam_eps_root,
        weight_decay=config.adam_weight_decay,
        mu_dtype=config.mu_dtype,
        mask=get_adamw_mask(config),
    )
  elif config.opt_type == "adam_pax":
    base_opt = adam_pax(
        learning_rate_schedule,
        beta1=config.adam_b1,
        beta2=config.adam_b2,
        epsilon=config.adam_eps,
        epsilon_root=config.adam_eps_root,
        weight_decay=config.adam_weight_decay,
        mask=get_adamw_mask(config),
    )
  elif config.opt_type == "adam_pax_low_memory":
    if isinstance(model, nnx.Module):
      param_scan_axes = get_param_scan_axes(model)
      if getattr(config, "using_pipeline_parallelism", False) and not param_scan_axes:
        max_logging.warning(
            "opt_type='adam_pax_low_memory' with pipeline parallelism found no layer-scan axes in the model's"
            " parameter metadata, so RMS normalization of stacked parameters may reduce across layers."
        )
    elif config.scan_layers:
      raise ValueError(
          "opt_type='adam_pax_low_memory' with scan_layers=True needs the NNX `model` passed to get_optimizer to"
          " find each parameter's layer-scan axes, so that RMS normalization stays within a layer. Pass `model`"
          " or set scan_layers=False."
      )
    else:
      param_scan_axes = None
    if config.bf16_update_rounding != "nearest" and jnp.dtype(config.weight_dtype) != jnp.bfloat16:
      max_logging.warning(
          f"bf16_update_rounding={config.bf16_update_rounding!r} only affects bfloat16 parameters, but"
          f" weight_dtype={config.weight_dtype}; non-bf16 parameters use plain updates."
      )
    # `mu_dtype` defaults to `weight_dtype` (see types.py); only an explicit, different value overrides the
    # params' dtype for the first moment.
    mu_dtype = config.mu_dtype if jnp.dtype(config.mu_dtype) != jnp.dtype(config.weight_dtype) else None
    base_opt = adam_pax_low_memory(
        learning_rate_schedule,
        beta1=config.adam_b1,
        epsilon=config.adam_eps,
        epsilon_root=config.adam_eps_root,
        weight_decay=config.adam_weight_decay,
        mask=get_adamw_mask(config),
        update_rounding=config.bf16_update_rounding,
        stochastic_rounding_seed=config.stochastic_rounding_seed,
        moe_expert_lr_multiplier=config.moe_expert_lr_multiplier,
        mu_dtype=mu_dtype,
        param_scan_axes=param_scan_axes,
        moe_expert_idle_aware_update=config.moe_expert_idle_aware_update,
    )
  elif config.opt_type == "sgd":
    base_opt = optax.sgd(learning_rate_schedule)
  elif config.opt_type == "muon":
    muon_type = getattr(config, "muon_type", "optax_muon")
    if config.decoder_block == DecoderBlockType.DEEPSEEK4:
      ns_coeffs = [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2
      ns_steps = 10
    else:
      ns_coeffs = (3.4445, -4.7750, 2.0315)
      ns_steps = 5

    muon_kwargs = {
        # Shared parameters: "nesterov" uses default
        "learning_rate": learning_rate_schedule,
        "eps": config.adam_eps,
        "mu_dtype": config.mu_dtype,
        # Muon-specific parameters: "weight_decay_mask", "adaptive" uses default
        "beta": config.muon_beta,
        "weight_decay": config.muon_weight_decay,
        "consistent_rms": config.muon_consistent_rms,
        "ns_coeffs": ns_coeffs,
        "ns_steps": ns_steps,
        # AdamW-specific parameters
        "adam_b1": config.adam_b1,
        "adam_b2": config.adam_b2,
        "adam_eps_root": config.adam_eps_root,
        "adam_weight_decay": config.adam_weight_decay,
    }

    has_freeze_masks = _build_path_trainable_predicate(config) is not None
    if muon_type == "split_muon":
      if model is None:
        raise ValueError("Please specify model to extract muon dimension number.")
      if config.muon_use_all_to_all:
        raise ValueError("split_muon does not support muon_use_all_to_all.")
      if get_split_output_chunks_tree(model, config) is not None:
        raise ValueError(
            "split_muon does not yet support split_output_chunks (e.g. prefuse_moe_weights or muon_per_head_qkv)."
        )
      raw_muon_dim_nums = get_muon_weight_dimension_numbers(model, config)
      # Extract physical PartitionSpec per parameter so split_muon pins orthogonalized
      # updates back to each parameter's native sharding before casting back to master dtype.
      _, abs_params, _ = nnx.split(model, nnx.Param, ...)
      param_mesh = mesh if mesh is not None else getattr(model, "mesh", None)
      logical_rules = getattr(config, "logical_axis_rules", None)
      if param_mesh is not None and logical_rules is not None:
        with logical_axis_rules(logical_rules):
          named_shardings = nnx.to_pure_dict(sharding_lib.nnx_construct_named_sharding(abs_params, param_mesh))
        raw_param_pspecs = nnx.State(
            jax.tree.map(
                lambda ns: ns.spec if isinstance(ns, jax.sharding.NamedSharding) else None,
                named_shardings,
                is_leaf=lambda x: isinstance(x, jax.sharding.NamedSharding) or x is None,
            )
        )
      else:
        raw_param_pspecs = None
      if has_freeze_masks:
        muon_weight_dimension_numbers = functools.partial(_filter_tree_for_target, raw_muon_dim_nums)
        param_pspecs = (
            functools.partial(_filter_tree_for_target, raw_param_pspecs) if raw_param_pspecs is not None else None
        )
      else:
        muon_weight_dimension_numbers = raw_muon_dim_nums
        param_pspecs = raw_param_pspecs
      wd_mask = get_adamw_mask(config) if config.muon_use_adamw_mask else None
      base_opt = split_muon(
          learning_rate_schedule,
          muon_weight_dimension_numbers,
          ns_coeffs=ns_coeffs,
          ns_steps=ns_steps,
          beta=config.muon_beta,
          eps=config.adam_eps,
          weight_decay=config.muon_weight_decay,
          weight_decay_mask=wd_mask,
          mu_dtype=config.mu_dtype,
          momentum_style=config.muon_momentum_style,
          consistent_rms=config.muon_consistent_rms,
          adam_b1=config.adam_b1,
          adam_b2=config.adam_b2,
          adam_eps_root=config.adam_eps_root,
          adam_weight_decay=config.adam_weight_decay,
          adam_nesterov=config.muon_adam_nesterov,
          adam_weight_decay_mask=wd_mask,
          adam_eps_placement=config.muon_adam_eps_placement,
          ns_dtype=config.muon_ns_dtype or None,
          ns_eps=config.muon_ns_eps,
          ns_shard_batch=config.muon_ns_shard_batch,
          ns_eps_in_float32=config.muon_ns_eps_in_float32,
          param_pspecs=param_pspecs,
          batch_orthogonalize=config.muon_batch_orthogonalize,
          batch_max_merged=config.muon_batch_max_merged,
      )
    elif muon_type in ("optax", "optax_muon"):
      assert not getattr(
          config, "muon_use_all_to_all", False
      ), "all-to-all communication in muon is only supported with maxtext_muon, not optax_muon."
      if model is not None:
        raw_muon_dim_nums = get_muon_weight_dimension_numbers(model, config)
      else:
        raise ValueError("Please specify model to extract muon dimension number.")
      split_chunks_tree = get_split_output_chunks_tree(model, config)
      if split_chunks_tree is not None:
        muon_kwargs = muon_kwargs | {"muon_weight_dimension_numbers": raw_muon_dim_nums}
        base_opt = _build_split_output_optax_muon(muon_kwargs, split_chunks_tree)
      else:
        dim_nums_arg = (
            functools.partial(_filter_tree_for_target, raw_muon_dim_nums) if has_freeze_masks else raw_muon_dim_nums
        )
        muon_kwargs = muon_kwargs | {"muon_weight_dimension_numbers": dim_nums_arg}
        base_opt = optax_muon(**muon_kwargs)  # pyrefly: ignore[bad-argument-type]
    elif muon_type in ("maxtext", "maxtext_muon"):
      if model is not None:
        raw_muon_dim_nums = get_maxtext_muon_weight_dimension_numbers(model, config, mesh=mesh)
      else:
        raise ValueError("Please specify model to extract muon dimension number.")

      use_all_to_all = getattr(config, "muon_use_all_to_all", True)
      dim_nums_arg = (
          functools.partial(_filter_tree_for_target, raw_muon_dim_nums) if has_freeze_masks else raw_muon_dim_nums
      )
      muon_kwargs = muon_kwargs | {
          "muon_weight_dimension_numbers": dim_nums_arg,
          "use_all_to_all": use_all_to_all,
      }
      base_opt = maxtext_muon(**muon_kwargs)  # pyrefly: ignore[bad-argument-type]
    else:
      raise ValueError(
          f"Unsupported muon_type: {muon_type}. Must be 'optax_muon' (or 'optax'), 'maxtext_muon' (or 'maxtext'),"
          " or 'split_muon'."
      )
  else:
    raise ValueError(f"{config.opt_type=} is not a supported.")

  base_opt = freeze_params(base_opt, untrainable_paths(model) if frozen_paths is None else frozen_paths)

  # Apply `trainable_parameters_mask` before `skip_step_on_spikes` so `skip_step_on_spikes`
  # stays the outermost transformation: callers expect `opt_state` to be a top-level dict
  # exposing `opt_state["is_skipped"]` (whereas `optax.multi_transform` wraps state in
  # `PartitionState`), while `multi_transform` still forwards extra_args (`loss`, `grad_norm`)
  # and avoids allocating optimizer state for frozen parameters (`MaskedNode` placeholders in
  # the trainable branch's state and a single `EmptyState` for the frozen branch).
  base_opt = apply_trainable_parameters_mask(base_opt, config, model=model)

  if config.skip_step_on_spikes:
    base_opt = skip_step_on_spikes(
        base_opt,
        interval=config.skip_step_interval,
        scaling_factor=config.skip_step_scaling_factor,
    )

  return base_opt


def apply_trainable_parameters_mask(base_opt, config, model=None):
  """Freeze parameters excluded by `trainable_parameters_mask` / `frozen_parameters_mask`.

  Returns `base_opt` unchanged when no freeze rules are active, so callers can apply this
  unconditionally. When `nnx.Optimizer(..., wrt=get_trainable_param_filter(config))` has already
  filtered frozen parameters out before `init`/`update`, this runs `base_opt` directly without
  wrapping state in `optax.PartitionState`. Unfiltered callers (such as `MaxTextTrainingEngine`
  or direct `tx.init(all_params)` callers) still fall back to `optax.multi_transform`.
  """
  trainable_patterns = config.trainable_parameters_mask
  frozen_patterns = config.frozen_parameters_mask
  freeze_mask_fn = get_freeze_mask_fn(config)
  dec_block = config.decoder_block
  dec_block_val = getattr(dec_block, "value", dec_block)
  freeze_ds41_dspark = dec_block_val == DecoderBlockType.DEEPSEEK41.value and config.ds41_dspark_num_layers > 0
  if freeze_mask_fn is None and not freeze_ds41_dspark:
    return base_opt

  has_logged = False

  def _mask_desc() -> str:
    reasons = []
    if freeze_mask_fn is not None:
      if trainable_patterns:
        reasons.append(f"trainable_parameters_mask={trainable_patterns}")
      if frozen_patterns:
        reasons.append(f"frozen_parameters_mask={frozen_patterns}")
    if freeze_ds41_dspark:
      reasons.append("ds41_dspark_auto_freeze=True")
    return " + ".join(reasons)

  def _compute_labels(params):
    if freeze_mask_fn is not None:
      mask_tree = freeze_mask_fn(params)
    else:
      mask_tree = jax.tree_util.tree_map(lambda _: False, params)
    if freeze_ds41_dspark:

      def _mark_ds41_dspark_frozen(path, is_frozen):
        is_dspark = any(getattr(k, "key", None) == "dspark_block" for k in path)
        return bool(is_frozen or is_dspark)

      mask_tree = jax.tree_util.tree_map_with_path(_mark_ds41_dspark_frozen, mask_tree)
    return jax.tree_util.tree_map(lambda x: "frozen" if x else "trainable", mask_tree)

  def _log_frozen_paths(frozen_paths):
    max_display = 50
    for path in frozen_paths[:max_display]:
      max_logging.log(f"  frozen: {jax.tree_util.keystr(path, simple=True, separator='/')}")
    if len(frozen_paths) > max_display:
      max_logging.log(f"  ... and {len(frozen_paths) - max_display} more frozen parameter arrays")

  def _label_params(params, *, log_once: bool = True):
    """Labels every parameter array and logs once what the freeze masks matched."""
    nonlocal has_logged
    labels = _compute_labels(params)
    if log_once and not has_logged:
      has_logged = True
      leaves = jax.tree_util.tree_flatten_with_path(labels)[0]
      frozen = [p for p, v in leaves if v == "frozen"]
      mask_desc = _mask_desc()
      # If `nnx.Optimizer(..., wrt=get_trainable_param_filter(config))` pre-filtered `params`,
      # `frozen` is empty even when parameters were frozen on `model`. Inspect `model` when
      # available so logs report the true frozen count without a spurious warning.
      if not frozen and isinstance(model, nnx.Module) and freeze_mask_fn is not None:
        base_param_type = (
            getattr(nnx, "LoRAParam", nnx.Param)
            if getattr(getattr(config, "lora", None), "enable_lora", False)
            else nnx.Param
        )
        model_params = nnx.state(model, base_param_type)
        model_labels = _compute_labels(model_params)
        model_leaves = jax.tree_util.tree_flatten_with_path(model_labels)[0]
        model_frozen = [p for p, v in model_leaves if v == "frozen"]
        if model_frozen:
          max_logging.log(
              f"{mask_desc}: pre-filtered {len(model_frozen)} of {len(model_leaves)} parameter arrays via wrt"
              f" ({len(leaves)} trainable)"
          )
          if not leaves:
            max_logging.warning(f"{mask_desc} froze EVERY parameter -- training is a no-op")
          _log_frozen_paths(model_frozen)
          return labels
      max_logging.log(f"{mask_desc}: freezing {len(frozen)} of {len(leaves)} parameter arrays")
      if not frozen:
        max_logging.warning(f"{mask_desc} froze nothing -- did the pattern match everything?")
      elif len(frozen) == len(leaves):
        max_logging.warning(f"{mask_desc} froze EVERY parameter -- training is a no-op")
      _log_frozen_paths(frozen)
    return labels

  # Use optax.multi_transform to map frozen parameters to a stateless set_to_zero() optimizer when
  # called with an unfiltered parameter tree. When `wrt=get_trainable_param_filter(config)` already
  # removed frozen leaves, bypass multi_transform so opt_state stays free of PartitionState wrappers.
  partitioned_opt = optax.multi_transform(
      {"trainable": base_opt, "frozen": optax.set_to_zero()},
      lambda params: _label_params(params, log_once=False),
  )

  def _freeze_partition_depth(state) -> int:
    depth = 0
    cur = state
    while (
        isinstance(cur, optax.transforms.PartitionState)
        and set(cur.inner_states.keys()) == {"trainable", "frozen"}
        and isinstance(cur.inner_states["trainable"], optax.MaskedState)
    ):
      depth += 1
      cur = cur.inner_states["trainable"].inner_state
    return depth

  base_partition_depth = 1 if getattr(base_opt.init, "has_freeze_partition", False) else 0

  def _init_fn(params):
    nonlocal base_partition_depth
    labels = _label_params(params, log_once=True)
    if any(v == "frozen" for v in jax.tree_util.tree_leaves(labels)):
      state = partitioned_opt.init(params)
      base_partition_depth = _freeze_partition_depth(state) - 1
      return state
    state = base_opt.init(params)
    base_partition_depth = _freeze_partition_depth(state)
    return state

  def _update_fn(updates, state, params=None, **extra_args):
    if _freeze_partition_depth(state) > base_partition_depth:
      return partitioned_opt.update(updates, state, params, **extra_args)
    return base_opt.update(updates, state, params, **extra_args)

  return optax.GradientTransformationExtraArgs(_init_fn, _update_fn)


def _stochastic_round_update(u, p, step_size, key):
  """Returns a bf16 update d with p + d == SR_bf16(p + step_size * u) whenever |step| <= |p|.

  Stochastic rounding keeps tiny updates (|lr * u| < half a bf16 ulp) from being
  silently rounded away; E[p_new] equals the exact fp32 result. Zero weights
  with a zero update (2:4-masked entries) stay exactly zero. The rounding itself
  is `train_state_nnx.stochastic_round_to`, the helper behind
  `param_update_stochastic_rounding`, so a non-finite result (e.g. a round-up
  past the largest bf16) falls back to round-to-nearest.

  The update is returned in bf16 so no param-sized float32 tree is materialized.
  The bf16 delta is exact whenever the old and new weights are within a factor of
  2 of each other (Sterbenz), which covers every sub-ULP or few-ULP step. Only a
  step larger than the weight itself (|p| near 0) can land one bf16 ULP of the new
  value away from the stochastically rounded target.
  """
  if p.dtype != jnp.bfloat16:
    return (step_size * u).astype(u.dtype)
  p32 = p.astype(jnp.float32)
  new32 = p32 + jnp.asarray(step_size, jnp.float32) * u.astype(jnp.float32)
  new_bf16 = train_state_nnx.stochastic_round_to(new32, jnp.bfloat16, key)
  return (new_bf16.astype(jnp.float32) - p32).astype(p.dtype)


def _kahan_residual_init(p):
  """Returns the initial Kahan residual for a param leaf `p` (an array or an `nnx.Variable`).

  A bf16 param gets zeros of its shape and dtype, inside the same `nnx.Variable` wrapper (if any) so the residual
  keeps the param's metadata and is sharded like it. A frozen slot (`optax.MaskedNode`, including
  `nnx.Param(MaskedNode())` produced by `optax.masked`) stays a bare `optax.MaskedNode()` placeholder. Any other
  param gets a bare 0-d placeholder: wrapping the scalar in the param's Variable would carry over its rank >= 1
  sharding metadata, which `nnx.Optimizer` then applies to the scalar (an error under eager sharding).
  """
  value = p.get_value() if isinstance(p, nnx.Variable) else p
  if isinstance(value, optax.MaskedNode):
    return optax.MaskedNode()
  if value.dtype != jnp.bfloat16:
    return jnp.zeros([], jnp.float32)
  return jax.tree_util.tree_map(jnp.zeros_like, p)


def _kahan_update(u, r, p, step_size, m=None):
  """Returns (bf16 update, new residual) for a Kahan-compensated bf16 update of `p`.

  The residual is computed from the weight `p + update` actually reaches when the
  update is added in bf16 (as `optax.apply_updates` does), so nothing is lost even
  when the bf16 delta cannot represent the exact step. Weights that are zero with a
  zero update (e.g. N:M-masked entries) stay zero with a zero residual; any other
  weight keeps carrying its residual. If the first moment `m` is given, idle
  entries (zero update) get no update and keep their residual, and zero weights
  with a zero update and zero first moment get a zero residual.
  """
  p32 = p.astype(jnp.float32)
  tot32 = r.astype(jnp.float32) + jnp.asarray(step_size, jnp.float32) * u.astype(jnp.float32)
  update = ((p32 + tot32).astype(jnp.bfloat16).astype(jnp.float32) - p32).astype(p.dtype)
  applied32 = (p + update).astype(p.dtype).astype(jnp.float32) - p32
  new_r = (tot32 - applied32).astype(r.dtype)
  if m is None:
    masked = (p == 0) & (u == 0)
    return jnp.where(masked, jnp.zeros_like(update), update), jnp.where(masked, jnp.zeros_like(new_r), new_r)
  # With the first moment `m`: idle entries (u == 0, e.g. experts that got no tokens) keep their residual and
  # get no update, and N:M-masked weights (zero weight, zero update, zero first moment) keep a zero residual.
  idle = u == 0
  update = jnp.where(idle, jnp.zeros_like(update), update)
  new_r = jnp.where((m == 0) & (p == 0) & idle, jnp.zeros_like(new_r), jnp.where(idle, r, new_r))
  return update, new_r


_ROUTED_MOE_EXPERT_WEIGHT_NAMES = frozenset(("wi", "wi_0", "wi_1", "wo"))
_SHARED_EXPERT_NAMES = frozenset(("shared_experts", "shared_expert"))


def _key_names(path) -> tuple[str, ...]:
  return tuple(str(getattr(k, "key", getattr(k, "name", getattr(k, "idx", k)))) for k in path)


def _is_routed_moe_expert_path(path) -> bool:
  """Returns True for routed MoE expert weights (`wi`, `wi_0`, `wi_1`, `wo` in a MoE block, not shared experts)."""
  names = _key_names(path)
  return (
      any(n in MOE_BLOCK_NAMES for n in names)
      and not any(n in _SHARED_EXPERT_NAMES for n in names)
      and any(n in _ROUTED_MOE_EXPERT_WEIGHT_NAMES for n in names)
  )


def _dict_key_path(path) -> tuple[str, ...]:
  """Returns the dict keys of a pytree key path, dropping attribute and sequence entries."""
  return tuple(str(k.key) for k in path if isinstance(k, jax.tree_util.DictKey))


# Logical axis names of the axes that stack layers rather than hold features: scanned layers and pipeline stages
# ("layers"), the layers inside a pipeline stage ("layers_per_stage"), circular pipeline repeats
# ("circular_repeats"), and nested block scans ("local_layers").
_STACKED_LOGICAL_AXIS_NAMES = frozenset(("layers", "layers_per_stage", "circular_repeats", NESTED_SCAN_AXIS_NAME))


def _logical_stack_axes(variable) -> tuple[int, ...]:
  """Returns the axes of `variable` whose logical axis name marks a stack of layers.

  `nnx.vmap` with `transform_metadata={nnx.PARTITION_NAME: ...}` (the pipeline's `NNXScannedPipelineStage` and its
  stage / circular-repeat vmaps) inserts the partition name into the variable's logical axis names but, unlike
  `nnx_scan`, records no `param_scan_axis`, so `get_scan_axes` misses those axes. They are found here by name. The
  logical axis names are only trusted when there is one per array axis.
  """
  metadata = variable.get_metadata() if hasattr(variable, "get_metadata") else {}
  ndim = getattr(variable.get_value(), "ndim", 0)
  logical_axes = next(
      (
          axes
          for key in ("sharding_names", "out_sharding", "sharding")
          if isinstance(axes := metadata.get(key), (tuple, list))
      ),
      (),
  )
  if len(logical_axes) != ndim:
    return ()
  names = set(_STACKED_LOGICAL_AXIS_NAMES)
  if partition_name := metadata.get(nnx.PARTITION_NAME):
    names.add(partition_name)
  return tuple(axis for axis, name in enumerate(logical_axes) if name in names)


def get_param_scan_axes(model) -> dict[tuple[str, ...], tuple[int, ...]]:
  """Maps the dict-key path of each scanned `nnx.Param` of `model` to its layer-scan axes.

  The axes are the ones `get_scan_axes` reads from `param_scan_axis` metadata (`nnx_scan`) plus any axis whose
  logical name marks a stack of layers (`nnx.vmap`, e.g. under pipeline parallelism).
  """
  _, abstract_params, _ = nnx.split(model, nnx.Param, ...)
  leaves = jax.tree_util.tree_flatten_with_path(abstract_params, is_leaf=lambda x: isinstance(x, nnx.Variable))[0]
  return {
      _dict_key_path(path): axes
      for path, variable in leaves
      if (axes := tuple(sorted(set(get_scan_axes(variable)) | set(_logical_stack_axes(variable)))))
  }


def _rms_reduction_axis(ndim: int, scan_axes: tuple[int, ...]):
  """Returns the axis the RMS is taken over: the last non-scan axis.

  Scalars use their magnitude (None reduces over everything), and a stack of
  scalars (only scan axes) normalizes each element by its own magnitude (`()`).
  """
  if ndim == 0:
    return None
  feature_axes = [axis for axis in range(ndim) if axis not in scan_axes]
  return feature_axes[-1] if feature_axes else ()


def adam_pax(
    learning_rate_fn: optax.Schedule,
    beta1: float,
    beta2: float,
    epsilon: float,
    epsilon_root: float,
    weight_decay: float,
    mask=None,
) -> optax.GradientTransformation:
  """Standard Adam optimizer that supports weight decay.

  Follows the implementation in pax/praxis sharded_adam
  https://github.com/google/praxis/blob/545e00ab126b823265d70c715950d39333484f38/praxis/optimizers.py#L621

  Args:
    learning_rate_fn: a callable that given the current training step, returns
      the learning rate to apply.
    beta1: decay rate to track the first moment.
    beta2: decay rate to track the second moment.
    epsilon: Small constant applied to the denominator outside of the square
      root to avoid dividing by zero when rescaling.
    epsilon_root: Small constant applied to the denominator inside of the square
      root to avoid dividing by zero when rescaling.
    weight_decay: If > 0, weight decay to apply.

  Returns:
    A `optax.GradientTransformation`.
  """

  def init_fn(params):
    mu = jax.tree_util.tree_map(jnp.zeros_like, params)  # First moment
    nu = jax.tree_util.tree_map(jnp.zeros_like, params)  # Second moment
    return optax.ScaleByAdamState(count=jnp.zeros([], jnp.int32), mu=mu, nu=nu)

  def bias_corrected_decay(step: jnp.int32, decay: float):
    """Incorporates bias correction into decay.

    Please see section 7.1 in https://arxiv.org/pdf/1804.04235.pdf for the
    derivation of the formulas below. With bias-corrected decay, we can simply
    do

    m_{t} = decay1 * m_{t-1} + (1 - decay1) * g
    v_{t} = decay2 * v_{t-1} + (1 - decay2) * g ^ 2

    without further bias correction.

    Args:
      step: current step, 0-based.
      decay: the raw decay. As t -> infinity, bias corrected decay converges to
        this value.

    Returns:
      Bias corrected decay.
    """
    t = step.astype(jnp.float32) + 1.0
    return decay * (1.0 - jnp.power(decay, t - 1.0)) / (1.0 - jnp.power(decay, t))

  def update_fn(updates, state, params=None):
    # Sanitize updates just in case.
    if weight_decay > 0:
      assert params is not None
    count = state.count

    class _slot_opt_state:

      def __init__(self, mu, nu):
        self.mu = mu
        self.nu = nu

    def _update_momentum(update, mu, nu):
      # The conversion to the data type of the update ensures that bfloat16 remains
      # bfloat16 in the optimizer state. This conversion has to be done after
      # `bias_corrected_dacay` is calculated as calculating `jnp.power(decay, t)` in low
      # precision can result in it being rounded to 1 and subsequently a
      # "division by zero" error.
      beta1_decay = bias_corrected_decay(count, beta1).astype(update.dtype)
      beta2_decay = bias_corrected_decay(count, beta2).astype(update.dtype)
      mu = (1.0 - beta1_decay) * update + beta1_decay * mu
      nu = (1.0 - beta2_decay) * (update**2) + beta2_decay * nu
      return _slot_opt_state(mu=mu, nu=nu)

    updated_moments = jax.tree_util.tree_map(_update_momentum, updates, state.mu, state.nu)

    mu = jax.tree_util.tree_map(lambda x: x.mu, updated_moments)
    nu = jax.tree_util.tree_map(lambda x: x.nu, updated_moments)

    updates = jax.tree_util.tree_map(lambda mu, nu: mu / (jnp.sqrt(nu + epsilon_root) + epsilon), mu, nu)

    if weight_decay > 0:
      if mask is not None:
        mask_tree = mask(params) if callable(mask) else mask
        updates = jax.tree_util.tree_map(lambda x, v, m: x + weight_decay * v if m else x, updates, params, mask_tree)
      else:
        updates = jax.tree_util.tree_map(lambda x, v: x + weight_decay * v, updates, params)

    # learning_rate_fn may be a callable schedule or a scalar (e.g. when wrapped
    # by optax.inject_hyperparams, it is passed as a pre-evaluated scalar).
    step_size = -1.0 * (learning_rate_fn(count) if callable(learning_rate_fn) else learning_rate_fn)
    # Finally, fold in step size.
    updates = jax.tree_util.tree_map(lambda x: step_size * x, updates)

    updated_states = optax.ScaleByAdamState(count=count + 1, mu=mu, nu=nu)
    return updates, updated_states

  return optax.GradientTransformation(init_fn, update_fn)


def adam_pax_low_memory(
    learning_rate_fn: optax.ScalarOrSchedule,
    beta1: float,
    epsilon: float,
    epsilon_root: float,
    weight_decay: float,
    mask=None,
    update_rounding: str = "nearest",
    stochastic_rounding_seed: int = 0,
    moe_expert_lr_multiplier: float = 1.0,
    mu_dtype=None,
    param_scan_axes: dict[tuple[str, ...], tuple[int, ...]] | None = None,
    moe_expert_idle_aware_update: bool = False,
) -> optax.GradientTransformation:
  """Low-memory single-moment variant of `adam_pax` for bf16 parameters.

  Instead of a per-parameter second moment, each gradient is normalized on the
  fly by its RMS over its last feature axis (for MaxText `[in, out]` kernels this
  is the output dimension, i.e. one scale per input row; 1-D params use one scale
  per layer and scalars their magnitude). Layer-scan axes are never reduced over,
  so scanned and unscanned layers are normalized the same way. Only the first
  moment of the normalized gradient is kept. Optimizer state is the first moment
  plus, for `update_rounding="kahan"`, a compensation residual with the bf16
  params' shape and dtype.

  The state is an `optax.ScaleByAdamState` so it checkpoints like `adam_pax`;
  `nu` holds the Kahan residual (or 0-d placeholders where unused) rather than a
  second moment.

  Args:
    learning_rate_fn: the learning rate, either a scalar or a callable that given
      the current training step returns it.
    beta1: decay rate to track the first moment.
    epsilon: Small constant added to the RMS denominator (outside the sqrt).
    epsilon_root: Small constant added inside the square root of the RMS.
    weight_decay: If > 0, weight decay to apply.
    mask: Optional weight decay mask (tree or callable).
    update_rounding: How bf16 parameter updates are rounded: "nearest" (default
      round-to-nearest), "kahan" (deterministic Kahan-compensated summation that
      carries the sub-ULP residual in optimizer state), or "stochastic"
      (unbiased stochastic rounding).
    stochastic_rounding_seed: PRNG seed for `update_rounding="stochastic"`.
    moe_expert_lr_multiplier: Multiplier on the learning rate of routed MoE
      expert weights (`wi`, `wi_0`, `wi_1`, `wo` under a MoE block, excluding
      shared experts), applied before rounding. 1.0 leaves all updates unchanged.
    mu_dtype: Optional dtype for the first moment; defaults to each param's dtype.
    param_scan_axes: Optional map from a param's dict-key path to its layer-scan
      axes (see `get_param_scan_axes`); unlisted params have none.
    moe_expert_idle_aware_update: If True, routed MoE expert weights (as matched
      for `moe_expert_lr_multiplier`, with shape [experts, in, out]) are normalized
      by a blend of their row RMS and the tensor-wide mean (`0.7 * row + 0.3 *
      mean` of the squared row RMS) instead of the row RMS alone, so a 1-token
      tail expert's noise is not scaled up to a full-size step. Entries with a
      zero gradient (N:M-masked weights or unrouted rows) get a zero first
      moment, and experts that received no tokens this step (all-zero
      gradient) keep their previous first moment and get a zero update.

  Returns:
    A `optax.GradientTransformation`.
  """
  if update_rounding not in ("nearest", "kahan", "stochastic"):
    raise ValueError(f"Unsupported update_rounding: {update_rounding!r}")
  use_kahan = update_rounding == "kahan"

  def init_fn(params):
    mu = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=mu_dtype), params)
    if use_kahan:
      # `nu` holds the Kahan compensation residual for bf16 params; other params never use it (see
      # `_kahan_residual_init`). `is_leaf` stops at `nnx.Variable` wrappers so each leaf is handled as a whole.
      nu = jax.tree_util.tree_map(_kahan_residual_init, params, is_leaf=lambda x: isinstance(x, nnx.Variable))
    else:
      nu = jnp.zeros([], jnp.float32)  # 0-d placeholder; no per-param state.
    return optax.ScaleByAdamState(count=jnp.zeros([], jnp.int32), mu=mu, nu=nu)

  def bias_corrected_decay(step: jnp.int32, decay: float):
    t = step.astype(jnp.float32) + 1.0
    return decay * (1.0 - jnp.power(decay, t - 1.0)) / (1.0 - jnp.power(decay, t))

  def update_fn(updates, state, params=None):
    if weight_decay > 0 or update_rounding != "nearest":
      assert params is not None
    count = state.count
    num_scan_matches = 0

    def _update_mu_rms(path, update, mu):
      nonlocal num_scan_matches
      scan_axes = ()
      if param_scan_axes:
        scan_axes = param_scan_axes.get(_dict_key_path(path), ())
        num_scan_matches += bool(scan_axes)
      u_f32 = update.astype(jnp.float32)
      axis = _rms_reduction_axis(u_f32.ndim, scan_axes)
      rms = jnp.sqrt(jnp.mean(jnp.square(u_f32), axis=axis, keepdims=True) + epsilon_root) + epsilon
      # The EMA runs in float32 (a bf16 `beta1` is off by up to ~17% in `1 - beta1`); only `mu` is stored narrow.
      beta1_decay = bias_corrected_decay(count, beta1)
      return ((1.0 - beta1_decay) * (u_f32 / rms) + beta1_decay * mu.astype(jnp.float32)).astype(mu.dtype)

    def _update_mu_idle_aware_expert(update, mu):
      """Returns (new_mu, update, idle_mask) for an [experts, in, out] routed expert weight."""
      u_f32 = update.astype(jnp.float32)
      row_sq = jnp.mean(jnp.square(u_f32), axis=-1, keepdims=True)  # [E, in, 1]
      mean_sq = jnp.mean(row_sq, axis=(0, 1), keepdims=True)  # [1, 1, 1]
      rms = jnp.sqrt(jnp.maximum(0.7 * row_sq + 0.3 * mean_sq + epsilon_root, 1e-30)) + epsilon
      beta1_decay = bias_corrected_decay(count, beta1)
      cand_mu = ((1.0 - beta1_decay) * (u_f32 / rms) + beta1_decay * mu.astype(jnp.float32)).astype(mu.dtype)
      cand_mu = jnp.where(u_f32 == 0.0, jnp.zeros_like(cand_mu), cand_mu)
      idle = jnp.mean(row_sq, axis=1, keepdims=True) == 0.0  # [E, 1, 1]: expert got no tokens.
      return jnp.where(idle, mu, cand_mu), jnp.where(idle, jnp.zeros_like(cand_mu), cand_mu), idle

    idle_masks = None
    if moe_expert_idle_aware_update:
      u_with_paths, mu_treedef = jax.tree_util.tree_flatten_with_path(updates)
      m_leaves = mu_treedef.flatten_up_to(state.mu)
      new_mu_leaves, step_leaves, idle_mask_leaves = [], [], []
      num_idle_aware_matches = 0
      for (path, u_leaf), m_leaf in zip(u_with_paths, m_leaves, strict=True):
        if u_leaf.ndim == 3 and _is_routed_moe_expert_path(path):
          new_m, step_u, idle_m = _update_mu_idle_aware_expert(u_leaf, m_leaf)
          num_idle_aware_matches += 1
        else:
          new_m = step_u = _update_mu_rms(path, u_leaf, m_leaf)
          idle_m = None
        new_mu_leaves.append(new_m)
        step_leaves.append(step_u)
        idle_mask_leaves.append(idle_m)
      if not num_idle_aware_matches:
        max_logging.warning(
            "moe_expert_idle_aware_update=True matched no 3D routed MoE expert weights; it has no effect."
        )
      mu = jax.tree_util.tree_unflatten(mu_treedef, new_mu_leaves)
      updates = jax.tree_util.tree_unflatten(mu_treedef, step_leaves)
      idle_masks = idle_mask_leaves
    else:
      mu = jax.tree_util.tree_map_with_path(_update_mu_rms, updates, state.mu)
      updates = mu
    if param_scan_axes and not num_scan_matches:
      max_logging.warning(
          "adam_pax_low_memory: none of the model's scanned parameter paths (e.g."
          f" {next(iter(param_scan_axes))}) match a trainable update, so no layer-scan axes were applied."
      )
    nu = state.nu

    if weight_decay > 0:
      if mask is not None:
        mask_tree = mask(params) if callable(mask) else mask
        updates = jax.tree_util.tree_map(
            lambda x, v, m: x + weight_decay * v.astype(x.dtype) if m else x, updates, params, mask_tree
        )
      else:
        updates = jax.tree_util.tree_map(lambda x, v: x + weight_decay * v.astype(x.dtype), updates, params)
      if idle_masks is not None:
        u_wd_leaves, wd_treedef = jax.tree_util.tree_flatten(updates)
        updates = jax.tree_util.tree_unflatten(
            wd_treedef,
            [
                u if idle_m is None else jnp.where(idle_m, jnp.zeros_like(u), u)
                for u, idle_m in zip(u_wd_leaves, idle_masks, strict=True)
            ],
        )

    step_size = -1.0 * (learning_rate_fn(count) if callable(learning_rate_fn) else learning_rate_fn)

    u_paths_and_leaves, treedef = jax.tree_util.tree_flatten_with_path(updates)
    u_leaves = [u for _, u in u_paths_and_leaves]
    if moe_expert_lr_multiplier != 1.0:
      is_expert = [_is_routed_moe_expert_path(path) for path, _ in u_paths_and_leaves]
      if not any(is_expert):
        max_logging.warning(
            f"moe_expert_lr_multiplier={moe_expert_lr_multiplier} matched no routed MoE expert weights; it has no"
            " effect."
        )
      step_sizes = [step_size * moe_expert_lr_multiplier if e else step_size for e in is_expert]
    else:
      step_sizes = [step_size] * len(u_leaves)

    if update_rounding == "stochastic":
      base_key = jax.random.fold_in(jax.random.PRNGKey(stochastic_rounding_seed), count)
      p_leaves = treedef.flatten_up_to(params)
      updates = jax.tree_util.tree_unflatten(
          treedef,
          [
              _stochastic_round_update(u, p, s, jax.random.fold_in(base_key, i))
              for i, (u, p, s) in enumerate(zip(u_leaves, p_leaves, step_sizes))
          ],
      )
    elif use_kahan:
      m_leaves = treedef.flatten_up_to(mu)
      r_leaves = treedef.flatten_up_to(state.nu)
      p_leaves = treedef.flatten_up_to(params)
      new_u_leaves = []
      new_r_leaves = []
      for u, m, r, p, s in zip(u_leaves, m_leaves, r_leaves, p_leaves, step_sizes, strict=True):
        if p.dtype != jnp.bfloat16:
          new_u_leaves.append((s * u).astype(u.dtype))
          new_r_leaves.append(r)
        else:
          # Passing `m` across all bf16 leaves keeps idle (u == 0) residuals intact and zeroes N:M-masked ones.
          new_u, new_r = _kahan_update(u, r, p, s, m if moe_expert_idle_aware_update else None)
          new_u_leaves.append(new_u)
          new_r_leaves.append(new_r)
      updates = jax.tree_util.tree_unflatten(treedef, new_u_leaves)
      nu = jax.tree_util.tree_unflatten(treedef, new_r_leaves)
    else:
      updates = jax.tree_util.tree_unflatten(treedef, [(s * u).astype(u.dtype) for u, s in zip(u_leaves, step_sizes)])

    updated_states = optax.ScaleByAdamState(count=count + 1, mu=mu, nu=nu)
    return updates, updated_states

  return optax.GradientTransformation(init_fn, update_fn)
