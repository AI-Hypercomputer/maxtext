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

from collections.abc import Mapping
import re
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp

import optax
from optax.contrib._muon import muon as optax_muon
from maxtext.common.common_types import DecoderBlockType
from maxtext.optimizers.muon import muon as maxtext_muon
from maxtext.utils import max_logging
from maxtext.utils.muon_utils import get_muon_weight_dimension_numbers
from maxtext.utils.muon_utils import get_prefused_moe_wi_mask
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


def get_adamw_mask(config):
  """Create a mask function for AdamW optimizer to exclude certain parameters from weight decay."""
  return get_path_mask_fn(config.adamw_mask, match_returns_true=False)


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


def _compute_is_step_valid(
    loss,
    grad_norm,
    *,
    skip_on_nan: bool,
    max_grad_norm_spike: float,
) -> jax.Array:
  """Returns whether a step passes NaN/Inf and static pre-clipping grad-norm cap checks."""
  is_valid = jnp.array(True, dtype=jnp.bool_)
  if skip_on_nan:
    if loss is not None:
      is_valid = jnp.logical_and(is_valid, jnp.isfinite(loss))
    if grad_norm is not None:
      is_valid = jnp.logical_and(is_valid, jnp.isfinite(grad_norm))
  if max_grad_norm_spike > 0.0 and grad_norm is not None:
    is_valid = jnp.logical_and(is_valid, jnp.logical_and(jnp.isfinite(grad_norm), grad_norm <= max_grad_norm_spike))
  return is_valid


def extract_is_skipped(opt_state):
  """Extracts the boolean `is_skipped` scalar from an optimizer state tree if present."""
  if isinstance(opt_state, Mapping):
    if "is_skipped" in opt_state:
      value = opt_state["is_skipped"]
      if isinstance(value, nnx.Variable):
        value = value.get_value()
      if value is not None:
        return value
    for value in opt_state.values():
      found = extract_is_skipped(value)
      if found is not None:
        return found
  elif isinstance(opt_state, (tuple, list)):
    for item in opt_state:
      found = extract_is_skipped(item)
      if found is not None:
        return found
  return None


def skip_step_on_nan_or_grad_spike(
    inner_opt: optax.GradientTransformation,
    skip_on_nan: bool = True,
    max_grad_norm_spike: float = 0.0,
) -> optax.GradientTransformationExtraArgs:
  """Lightweight wrapper that skips updates on NaN/Inf metrics or absolute grad-norm spikes.

  Unlike `skip_step_on_spikes`, this wrapper allocates no rolling history buffers,
  making it suitable when only non-finite protection and/or a static pre-clipping
  gradient-norm ceiling (`max_grad_norm_spike`) is desired.
  """

  def init_fn(params):
    return {
        "inner_state": inner_opt.init(params),
        "is_skipped": jnp.array(False, dtype=jnp.bool_),
    }

  def update_fn(updates, state, params=None, **extra_args):
    loss = extra_args.pop("loss", None)
    grad_norm = extra_args.pop("grad_norm", None)

    if loss is None and grad_norm is None:
      inner_updates, new_inner_state = inner_opt.update(updates, state["inner_state"], params, **extra_args)
      return inner_updates, {
          "inner_state": new_inner_state,
          "is_skipped": jnp.array(False, dtype=jnp.bool_),
      }

    is_ok = _compute_is_step_valid(
        loss,
        grad_norm,
        skip_on_nan=skip_on_nan,
        max_grad_norm_spike=max_grad_norm_spike,
    )

    def do_update():
      return inner_opt.update(updates, state["inner_state"], params, **extra_args)

    def skip_update():
      return jax.tree_util.tree_map(jnp.zeros_like, updates), state["inner_state"]

    inner_updates, new_inner_state = jax.lax.cond(is_ok, do_update, skip_update)
    return inner_updates, {
        "inner_state": new_inner_state,
        "is_skipped": jnp.logical_not(is_ok),
    }

  return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def skip_step_on_spikes(
    inner_opt: optax.GradientTransformation,
    interval: int,
    scaling_factor: float,
    max_grad_norm_spike: float = 0.0,
) -> optax.GradientTransformationExtraArgs:
  """Wrapper that skips updates when loss or grad_norm spike.

  This wrapper calculates a rolling mean and standard deviation (using
  Bessel's correction) over the last `interval` steps for both the loss
  and the gradient norm. If the current step's loss or gradient norm
  exceeds `mean + scaling_factor * std` (or is NaN/Inf, or exceeds
  `max_grad_norm_spike` when positive), the update is zeroed and the
  optimizer state is not advanced, effectively skipping the step.

  Reference implementation:
  https://github.com/allenai/OLMo-core/blob/c757b7c3c15197154c753d883330afbfa4869dcc/src/olmo_core/optim/skip_step_optimizer.py#L12

  Args:
    inner_opt: The inner Optax gradient transformation to wrap.
    interval: The number of recent steps to use for calculating mean and std.
    scaling_factor: The multiplier for standard deviation to set the spike threshold.
    max_grad_norm_spike: Optional absolute upper bound on pre-clipping `grad_norm`.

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

    # Ensure non-finite metrics and static grad-norm cap breaches are never treated as valid, even during warmup.
    is_finite = _compute_is_step_valid(loss, grad_norm, skip_on_nan=True, max_grad_norm_spike=0.0)
    is_hard_valid = (
        _compute_is_step_valid(loss, grad_norm, skip_on_nan=True, max_grad_norm_spike=max_grad_norm_spike)
        if max_grad_norm_spike > 0.0
        else is_finite
    )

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

    # Only enforce rolling-stat skip if we have at least half the interval filled (or 2 elements minimum).
    # Warmup permits normal variations before statistics stabilize, but never non-finite values or static cap breaches.
    min_history = max(2, interval // 2)
    is_warmup = (count + 1) < min_history
    is_ok = jnp.logical_and(is_hard_valid, jnp.logical_or(is_warmup, is_ok))

    # Conditionally execute the inner optimizer to prevent momentum poisoning
    def do_update():
      return inner_opt.update(updates, state["inner_state"], params, **extra_args)

    def skip_update():
      # b/500923599: Investigate logging compatible with jax.jit, jax.lax.cond, and Pathway
      inner_updates = jax.tree_util.tree_map(jnp.zeros_like, updates)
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
  """Matches `mask` container type (`nnx.State` vs `dict`) to `tree`."""
  if isinstance(mask, nnx.State) and not isinstance(tree, nnx.State):
    return nnx.to_pure_dict(mask)
  return mask


def _is_split_axis_leaf(x) -> bool:
  return x is None or (isinstance(x, int) and not isinstance(x, bool))


def _extract_split_axis_tree(mask, dim_nums):
  """Maps each masked `wi` leaf to its single `output_axis` int from `dim_nums`, or `None` otherwise."""
  resolved_mask = _resolve_mask_container(mask, dim_nums)

  def _extract_axis(should_split: bool, dim_num):
    if not should_split or dim_num is None:
      return None
    out_ax = dim_num.output_axis
    if isinstance(out_ax, int):
      return out_ax
    out_axes = tuple(out_ax)
    if len(out_axes) != 1:
      raise ValueError(f"Pre-fused MoE `wi` splitting requires a single output_axis, got {out_axes}")
    return out_axes[0]

  return jax.tree.map(
      _extract_axis,
      resolved_mask,
      dim_nums,
      is_leaf=lambda m: isinstance(m, bool),
  )


def _normalize_split_axis(axis: int, shape: tuple[int, ...]) -> int:
  ndim = len(shape)
  if not -ndim <= axis < ndim:
    raise ValueError(f"Pre-fused MoE `wi` output axis {axis} out of range for shape {shape}.")
  return axis % ndim


def _split_wi_tree(split_axes, tree):
  """Splits pre-fused MoE `wi` leaves into `{'0': wi_0, '1': wi_1}` along each leaf's `output_axis`."""
  if tree is None:
    return None
  resolved_axes = _resolve_mask_container(split_axes, tree)

  def _split_leaf(split_axis: int | None, leaf):
    if split_axis is None or leaf is None:
      return leaf
    arr_leaves = jax.tree.leaves(leaf)
    if not arr_leaves:
      return {"0": leaf, "1": leaf}

    def _slice_half(a, second_half: bool):
      norm_ax = _normalize_split_axis(split_axis, a.shape)
      size = a.shape[norm_ax]
      if size % 2 != 0:
        raise ValueError(
            f"Pre-fused MoE `wi` output axis {norm_ax} of size {size} is not divisible by 2 for shape {a.shape}."
        )
      half = size // 2
      return jax.lax.slice_in_dim(a, half if second_half else 0, size if second_half else half, axis=norm_ax)

    return {
        "0": jax.tree.map(lambda a: _slice_half(a, False), leaf),
        "1": jax.tree.map(lambda a: _slice_half(a, True), leaf),
    }

  return jax.tree.map(_split_leaf, resolved_axes, tree, is_leaf=_is_split_axis_leaf)


def _merge_wi_tree(split_axes, tree):
  """Concatenates split `{'0': wi_0, '1': wi_1}` subtrees back along each leaf's `output_axis`."""
  if tree is None:
    return None
  resolved_axes = _resolve_mask_container(split_axes, tree)

  def _merge_leaf(split_axis: int | None, subtree):
    if split_axis is None or subtree is None:
      return subtree
    v0, v1 = subtree["0"], subtree["1"]
    return jax.tree.map(
        lambda a, b: jnp.concatenate([a, b], axis=_normalize_split_axis(split_axis, a.shape)),
        v0,
        v1,
    )

  return jax.tree.map(_merge_leaf, resolved_axes, tree, is_leaf=_is_split_axis_leaf)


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


def _build_prefused_wi_optax_muon(muon_kwargs: dict[str, Any], split_wi_mask) -> optax.GradientTransformation:
  """Wraps `optax_muon` so pre-fused `wi = [wi_0 | wi_1]` is orthogonalized per projection while keeping stacked state."""
  dim_nums = muon_kwargs["muon_weight_dimension_numbers"]
  split_axes = _extract_split_axis_tree(split_wi_mask, dim_nums)
  static_split_dim_nums = jax.tree.map(
      lambda m, d: {"0": d, "1": d} if (m and d is not None) else d,
      _resolve_mask_container(split_wi_mask, dim_nums),
      dim_nums,
      is_leaf=lambda m: isinstance(m, bool),
  )
  inner_kwargs = dict(muon_kwargs)
  inner_kwargs["muon_weight_dimension_numbers"] = lambda p: _resolve_mask_container(static_split_dim_nums, p)
  inner_opt = optax_muon(**inner_kwargs)  # pyrefly: ignore[bad-argument-type]

  def init_fn(params):
    split_state = inner_opt.init(_split_wi_tree(split_axes, params))
    return _map_opt_state_trees(lambda t: _merge_wi_tree(split_axes, t), split_state)

  def update_fn(updates, state, params=None):
    split_updates = _split_wi_tree(split_axes, updates)
    split_state = _map_opt_state_trees(lambda t: _split_wi_tree(split_axes, t), state)
    split_params = _split_wi_tree(split_axes, params)
    new_updates, new_state = inner_opt.update(split_updates, split_state, split_params)
    return (
        _merge_wi_tree(split_axes, new_updates),
        _map_opt_state_trees(lambda t: _merge_wi_tree(split_axes, t), new_state),
    )

  return optax.GradientTransformation(init_fn, update_fn)


def get_optimizer(config, learning_rate_schedule, model=None, mesh=None):
  """Create optimizer."""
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

    if muon_type in ("optax", "optax_muon"):
      assert not getattr(
          config, "muon_use_all_to_all", False
      ), "all-to-all communication in muon is only supported with maxtext_muon, not optax_muon."
      if model is not None:
        muon_weight_dimension_numbers = get_muon_weight_dimension_numbers(model, config)
      else:
        raise ValueError("Please specify model to extract muon dimension number.")
      muon_kwargs = muon_kwargs | {"muon_weight_dimension_numbers": muon_weight_dimension_numbers}
      split_wi_mask = get_prefused_moe_wi_mask(model, config)
      if split_wi_mask is not None:
        base_opt = _build_prefused_wi_optax_muon(muon_kwargs, split_wi_mask)
      else:
        base_opt = optax_muon(**muon_kwargs)  # pyrefly: ignore[bad-argument-type]
    elif muon_type in ("maxtext", "maxtext_muon"):
      if model is not None:
        muon_weight_dimension_numbers = get_maxtext_muon_weight_dimension_numbers(model, config, mesh=mesh)
      else:
        raise ValueError("Please specify model to extract muon dimension number.")

      use_all_to_all = getattr(config, "muon_use_all_to_all", True)
      muon_kwargs = muon_kwargs | {
          "muon_weight_dimension_numbers": muon_weight_dimension_numbers,
          "use_all_to_all": use_all_to_all,
      }
      base_opt = maxtext_muon(**muon_kwargs)  # pyrefly: ignore[bad-argument-type]
    else:
      raise ValueError(
          f"Unsupported muon_type: {muon_type}. Must be 'optax_muon' (or 'optax') or 'maxtext_muon' (or 'maxtext')."
      )
  else:
    raise ValueError(f"{config.opt_type=} is not a supported.")

  # Apply `trainable_parameters_mask` before the skip-step wrappers so `skip_step_on_spikes`
  # and `skip_step_on_nan_or_grad_spike` stay the outermost transformation: callers expect
  # `opt_state` to be a top-level dict exposing `opt_state["is_skipped"]` (whereas
  # `optax.multi_transform` wraps state in `PartitionState`), while `multi_transform` still
  # forwards extra_args (`loss`, `grad_norm`) and avoids allocating optimizer state for frozen
  # parameters (`MaskedNode` placeholders in the trainable branch's state and a single
  # `EmptyState` for the frozen branch).
  base_opt = apply_trainable_parameters_mask(base_opt, config)

  max_grad_norm_spike = float(config.max_grad_norm_spike)
  skip_on_nan = bool(config.skip_step_on_nan)
  if config.skip_step_on_spikes:
    base_opt = skip_step_on_spikes(
        base_opt,
        interval=config.skip_step_interval,
        scaling_factor=config.skip_step_scaling_factor,
        max_grad_norm_spike=max_grad_norm_spike,
    )
  elif skip_on_nan or max_grad_norm_spike > 0.0:
    base_opt = skip_step_on_nan_or_grad_spike(
        base_opt,
        skip_on_nan=skip_on_nan,
        max_grad_norm_spike=max_grad_norm_spike,
    )

  return base_opt


def apply_trainable_parameters_mask(base_opt, config):
  """Freeze every parameter not matched by `config.trainable_parameters_mask`.

  Returns `base_opt` unchanged when the mask is empty, so callers can apply this
  unconditionally. Wrap only the optimizer itself, not a chain that includes
  gradient clipping: in the `pre_train` loop, clipping sees the whole gradient
  tree before updates are zeroed, whereas `MaxTextTrainingEngine` also stops
  gradients on frozen parameters inside its forward-backward kernel so frozen
  parameters are excluded from both gradient computation and `grad_norm`.
  """
  # When trainable_parameters_mask is empty, freeze_mask_fn is None and all parameters are trained.
  trainable_patterns = config.trainable_parameters_mask
  freeze_mask_fn = get_path_mask_fn(trainable_patterns, match_returns_true=False)
  if freeze_mask_fn is None:
    return base_opt

  has_logged = False

  def _label_params(params):
    """Labels every parameter array, and reports what the mask actually did.

    `trainable_parameters_mask` is a whitelist, so expressing "freeze only X"
    needs a negative pattern -- and a pattern that matches nothing freezes the
    whole model. In the `pre_train` loop that failure is otherwise silent
    (gradients are still computed and `grad_norm` looks normal, only the updates
    are zeroed), while `MaxTextTrainingEngine` stops gradients on frozen leaves
    up front. Log the counts once so the intent is checkable against the run log.
    """
    nonlocal has_logged
    labels = jax.tree_util.tree_map(lambda x: "frozen" if x else "trainable", freeze_mask_fn(params))
    if not has_logged:
      has_logged = True
      leaves = jax.tree_util.tree_flatten_with_path(labels)[0]
      frozen = [p for p, v in leaves if v == "frozen"]
      max_logging.log(
          f"trainable_parameters_mask={trainable_patterns}: freezing {len(frozen)}" f" of {len(leaves)} parameter arrays"
      )
      if not frozen:
        max_logging.warning("trainable_parameters_mask froze nothing -- did the pattern match everything?")
      elif len(frozen) == len(leaves):
        max_logging.warning("trainable_parameters_mask froze EVERY parameter -- training is a no-op")
      max_display = 50
      for path in frozen[:max_display]:
        max_logging.log(f"  frozen: {jax.tree_util.keystr(path, simple=True, separator='/')}")
      if len(frozen) > max_display:
        max_logging.log(f"  ... and {len(frozen) - max_display} more frozen parameter arrays")
    return labels

  # Use optax.multi_transform to explicitly map frozen parameters to a stateless set_to_zero() optimizer.
  # If we simply wrapped base_opt in optax.masked() or chained it, Optax would still allocate
  # massive states (momentum, variance) for the entire model before zeroing the updates.
  # By using multi_transform, only the trainable parameters get states allocated.
  return optax.multi_transform(
      {"trainable": base_opt, "frozen": optax.set_to_zero()},
      _label_params,
  )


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
