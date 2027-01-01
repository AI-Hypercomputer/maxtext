# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure batch-splitting, loss normalization, and step-kernel helpers for training engines."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import functools
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.m3.infra import offload as m3_offload
from maxtext.training_engine import engine_sharding
from maxtext.training_engine import engine_types
from maxtext.utils import max_utils
import numpy as np
import optax

_OVERWRITE_WITH_GRADIENT = "_overwrite_with_gradient"


def strip_metadata(payload: Any) -> Any:
  """Returns `payload` with any dataclass `metadata` field cleared to `{}`."""
  if dataclasses.is_dataclass(payload) and "metadata" in payload.__dataclass_fields__:
    return dataclasses.replace(payload, metadata={})
  return payload


def is_jax_dynamic(value: Any) -> bool:
  """Returns True if `value` can cross a `jax.jit` boundary as a traced argument.

  Dict loss inputs may mix traced arrays with non-array configuration objects and
  Python scalars. Arrays must be traced while non-array constants must be closed over,
  or `jax.jit` rejects the call outright. `jax.ShapeDtypeStruct` counts too so AOT
  compilation (`compile_kernels()`) can trace shapes without concrete arrays.
  """
  leaves = jax.tree.leaves(value)
  if not leaves:
    # An all-`None` subtree (e.g. an unset `ref_per_token_logps`) flattens to nothing. It
    # carries no data either way, so tracing it is harmless and keeps the treedef intact.
    return True
  return any(isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct, np.ndarray, np.generic)) for leaf in leaves)


def split_static_and_dynamic(batch: Any) -> tuple[Any, dict[str, Any]]:
  """Splits a loss-input batch into traced arrays and closed-over constants.

  Only dict batches can be split into named keyword arguments. Non-dict batches are
  treated as positional `data` and passed through untouched.

  Whatever lands in `static` is closed over by the compiled kernel, so `batch_signature`
  includes `static` by value and any change forces a recompile.

  Returns:
    `(dynamic, static)`. `static` is empty for non-dict batches.
  """
  if not isinstance(batch, dict):
    return batch, {}
  dynamic: dict[str, Any] = {}
  static: dict[str, Any] = {}
  for key, value in batch.items():
    # Python scalars are constants in practice (`pad_id`, `eos_id`) and are better baked
    # into the executable than traced, which would defeat constant folding in the masks
    # they build.
    if isinstance(value, (int, float, bool)) or not is_jax_dynamic(value):
      static[key] = value
    else:
      dynamic[key] = value
  return dynamic, static


def batch_signature(dynamic_batch: Any, static_batch: dict[str, Any]) -> Any:
  """Returns a key identifying everything a compiled kernel was built against.

  Two halves, for two different reasons:

  - the traced half by treedef/shape/dtype, because `in_shardings` is baked into the
    compiled callable, so a batch whose structure differs needs a fresh one.
  - the static half by value, because those entries are closed over by the compiled
    kernel and a changed constant must trigger a recompile.

  Compared with `!=` rather than hashed: the static half may hold unhashable objects
  such as `types.SimpleNamespace`.
  """
  leaves, treedef = jax.tree.flatten(dynamic_batch)
  shapes = tuple((jnp.shape(leaf), jnp.result_type(leaf)) for leaf in leaves)
  return (treedef, shapes, static_batch)


def needs_recompile(signature: Any, previous: Any) -> bool:
  """Returns whether a compiled kernel built for `previous` is stale for `signature`."""
  if previous is None:
    return True
  if previous[:2] != signature[:2]:
    return True
  try:
    return bool(previous[2] != signature[2])
  except (TypeError, ValueError) as exc:
    raise TypeError(
        "Static loss arguments could not be compared for equality "
        "(for example, a fresh container holding a JAX/NumPy array was returned as a static "
        "argument). Pass arrays as top-level batch entries so they are traced, or reuse the "
        "same config instance across steps."
    ) from exc


def xla_options(config: Any, compiler_options: dict[str, Any] | None) -> dict[str, Any] | None:
  """Returns the XLA options to compile with: the caller's, or `config.compile_xla_flags`."""
  if compiler_options is None and config.compile_xla_flags:
    return max_utils.parse_libtpu_flags_to_dict(config.compile_xla_flags)
  return compiler_options


def convert_weighted_metric(value: Any, weighted_metric_cls: type[Any]) -> Any:
  """Converts plain `WeightedMetric` instances to `weighted_metric_cls`, preserving subclasses."""
  if (
      engine_types.is_plain_weighted_metric(value)
      and type(value) is not weighted_metric_cls  # pylint: disable=unidiomatic-typecheck
  ):
    return weighted_metric_cls(
        unreduced_sum=value.unreduced_sum,
        denominator=value.denominator,
        eps=value.eps,
        min_denom=value.min_denom,
    )
  return value


def _normalize_aux_metrics(aux: Mapping[str, Any], weighted_metric_cls: type[Any]) -> dict[str, Any]:
  """Normalizes plain `WeightedMetric` entries in an aux dict recursively."""
  return {
      key: (
          _normalize_aux_metrics(value, weighted_metric_cls)
          if isinstance(value, dict)
          else convert_weighted_metric(value, weighted_metric_cls)
      )
      for key, value in aux.items()
  }


def normalize_loss_output(
    out: Any,
    has_aux: bool,
    *,
    loss_output_cls: type[Any] = engine_types.LossOutput,
    weighted_metric_cls: type[Any] = engine_types.WeightedMetric,
) -> Any:
  """Normalizes whatever a loss function returned into `loss_output_cls`.

  Shared by the training and evaluation kernels. Accepts structured `LossOutput` /
  `WeightedMetric` instances (both `engine_types` and compatible caller types) as well
  as 2-element `(loss, aux)` tuples.

  Args:
    out: The loss function's return value.
    has_aux: Whether the caller considers a 2-tuple's second element to be auxiliary
      output worth recording.
    loss_output_cls: Concrete `LossOutput` class to construct.
    weighted_metric_cls: Concrete plain `WeightedMetric` class to construct/convert to.

  Returns:
    An instance of `loss_output_cls`.

  Raises:
    TypeError: If `out` matches none of the accepted shapes.
  """
  if isinstance(out, (loss_output_cls, engine_types.LossOutput)):
    aux_metrics = (
        _normalize_aux_metrics(out.aux_metrics, weighted_metric_cls)
        if isinstance(out.aux_metrics, Mapping)
        else out.aux_metrics
    )
    return loss_output_cls(
        primary_loss=convert_weighted_metric(out.primary_loss, weighted_metric_cls),
        aux_metrics=aux_metrics,
    )
  if engine_types.is_weighted_metric(out):
    return loss_output_cls(
        primary_loss=convert_weighted_metric(out, weighted_metric_cls),
        aux_metrics={},
    )
  if isinstance(out, (tuple, list)) and len(out) == 2:
    loss_val, aux = out
    if engine_types.is_weighted_metric(loss_val):
      primary_loss = convert_weighted_metric(loss_val, weighted_metric_cls)
    elif isinstance(aux, dict) and "xent_sum" in aux and "total_weights" in aux:
      # `maxtext_train.loss_fn` (`src/maxtext/trainers/pre_train/train.py`) is shared with the
      # `pre_train` loop, where `aux["moe_lb_loss"]`, `aux["indexer_loss"]`, and
      # `aux["mtp_loss"]` must remain per-microbatch normalized means for metric logging. Scale
      # them by `total_weights` here to reconstruct the token-weighted sum for `WeightedMetric`
      # aggregation across variable-token micro-batches.
      if "aux_loss" in aux and aux["aux_loss"] is not None:
        # `CausalLM` models emit their weighted auxiliary objective in `aux["aux_loss"]` while keeping
        # `aux["moe_lb_loss"]` / `aux["mtp_loss"]` / `aux["indexer_loss"]` unweighted for logging.
        aux_loss = jnp.asarray(aux["aux_loss"], jnp.float32)
      else:
        aux_loss = sum(
            jnp.asarray(aux[key], jnp.float32)
            for key in ("moe_lb_loss", "indexer_loss", "mtp_loss")
            if aux.get(key) is not None
        )
      primary_loss = weighted_metric_cls(
          unreduced_sum=aux["xent_sum"] + aux_loss * jnp.asarray(aux["total_weights"], jnp.float32),
          denominator=aux["total_weights"],
      )
    else:
      raise TypeError(
          f"Cannot construct WeightedMetric from 2-tuple loss return with elements "
          f"of type ({type(loss_val).__name__}, {type(aux).__name__}). Expected first element to be a "
          "WeightedMetric, or second element to be a dict containing 'xent_sum' and 'total_weights'."
      )

    aux_metrics = _normalize_aux_metrics(aux, weighted_metric_cls) if (has_aux and isinstance(aux, dict)) else {}
    return loss_output_cls(
        primary_loss=primary_loss,
        aux_metrics=aux_metrics,
    )
  raise TypeError(
      f"Unsupported return type from loss function: {type(out)}. "
      "Expected LossOutput, WeightedMetric, "
      "or a 2-element tuple/list: (loss, aux_metrics)."
  )


def apply_gradient_clipping(raw_grads: Any, clipping_threshold: float) -> Any:
  """Applies global-norm gradient clipping, excluding Flax FP8 delayed-scaling stats."""
  gradient_clip_transformation = optax.clip_by_global_norm(clipping_threshold)
  if _OVERWRITE_WITH_GRADIENT in raw_grads:
    # Scales + Amax History for Delayed Tensor Scaling SHOULD NOT be clipped or affect clipping.
    fp8_stats = raw_grads.pop(_OVERWRITE_WITH_GRADIENT)
    grads, _ = gradient_clip_transformation.update(raw_grads, None, None)
    grads[_OVERWRITE_WITH_GRADIENT] = fp8_stats
    raw_grads[_OVERWRITE_WITH_GRADIENT] = fp8_stats
  else:
    grads, _ = gradient_clip_transformation.update(raw_grads, None, None)
  return grads


def fwd_bwd_kernel(
    config: Any,
    model_graphdef: Any,
    params: Any,
    rest: Any,
    batch: Any,
    *,
    loss_fn: Callable[[Any, Any], Any],
    stop_frozen_gradients: Callable[[Any], Any],
    freeze_mask: Any = None,
    reduced_params_shardings: Any = None,
    selective_grad_shardings: Any = None,
    uncast_grad_mask: Any = None,
    offload_tokens: tuple[Any, Any] = (None, None),
) -> tuple[Any, Any, Any, Any, jax.Array]:
  """Executes a single forward and backward pass on pure NNX state.

  Args:
    config: Training configuration (`grad_dtype`, selective offload settings).
    model_graphdef: `nnx.GraphDef` for the model.
    params: Pure `nnx.Param` state to differentiate against.
    rest: The model's remaining (non-parameter) pure state.
    batch: Loss-function inputs for this micro-batch.
    loss_fn: Callable `(model, batch) -> LossOutput`.
    stop_frozen_gradients: Applies `jax.lax.stop_gradient` to frozen parameter leaves.
    freeze_mask: Optional boolean freeze mask pytree for `params`.
    reduced_params_shardings: Optional `reduced`-tagged shardings for deferred data all-reduce.
    selective_grad_shardings: Optional gradient shardings for selective host offload.
    uncast_grad_mask: Optional boolean mask of leaves left in parameter dtype until accumulation.
    offload_tokens: Optional `(input_tokens, segment_ids)` pair for selective host offload.

  Returns:
    `(primary_loss, aux_metrics, new_rest, grads, denominator)`: this micro-batch's unreduced
    gradients (in `grad_dtype` except leaves in `uncast_grad_mask`, and zero for frozen params)
    and its float32 loss denominator.
  """

  def diff_wrapper(p, r, b):
    # Stop gradients on frozen parameters before tracing the backward pass so XLA omits
    # their weight-gradient ops and returns exact zeros; `update_kernel` then computes
    # `grad_norm`, clipping, and optimizer updates over trainable parameters alone.
    p = stop_frozen_gradients(p)
    mdl = nnx.merge(model_graphdef, p, r, copy=True)
    loss_out = loss_fn(mdl, b)
    # Strip ephemeral `sow` intermediates so custom losses never widen `new_r` relative to `rest`.
    nnx.pop(mdl, nnx.Intermediate)
    _, _, new_r = nnx.split(mdl, nnx.Param, ...)
    return loss_out.primary_loss.unreduced_sum, (loss_out, new_r)

  if reduced_params_shardings is not None:
    # Tag the differentiated parameters `reduced` over the data axis, so their cotangents
    # come out `unreduced` and their accumulation stays replica-local -- the
    # cross-replica all-reduce then runs once, in `update_kernel`. Deliberately outside
    # `diff_wrapper`: autodiff transposes a reshard, so the same call one line further in
    # would put an all-reduce back into every micro-batch.
    params = jax.tree.map(jax.sharding.reshard, params, reduced_params_shardings)

  # Every non-raising branch of `diff_wrapper` builds a LossOutput, so `loss_out` is always
  # one. The value returned by `value_and_grad` is the unreduced sum that was
  # differentiated, which `loss_out.primary_loss` already carries, so it is discarded here.
  selective_offload = m3_offload.is_selective_host_offload_enabled(config)
  if selective_offload:
    engine_input_tokens, engine_segment_ids = offload_tokens
    (_, (loss_out, new_rest)), micro_grads = m3_offload.engine_value_and_grad(
        diff_wrapper,
        model_graphdef,
        params,
        rest,
        batch,
        input_tokens=engine_input_tokens,
        segment_ids=engine_segment_ids,
        param_shardings=selective_grad_shardings,
        freeze_mask=freeze_mask,
    )
  else:
    grad_func = jax.value_and_grad(diff_wrapper, argnums=0, has_aux=True)
    (_, (loss_out, new_rest)), micro_grads = grad_func(params, rest, batch)

  # Summed in `grad_dtype` by `accumulate_kernel`. A float32 `grad_dtype` holds a float32
  # accumulator tree across kernel calls, and a second one while `fwd_bwd` runs, since these
  # gradients are returned in that dtype.
  to_grad_dtype = functools.partial(engine_sharding.to_grad_dtype, config)
  if uncast_grad_mask is None:
    if selective_offload and selective_grad_shardings is not None:
      micro_grads = jax.tree.map(to_grad_dtype, micro_grads, selective_grad_shardings)
    else:
      micro_grads = jax.tree.map(to_grad_dtype, micro_grads)
  else:
    # Leaves whose gradients are summed across devices by an all-reduce alone are cast as they
    # join the running sum instead: `_start_running_sum` for the first micro-batch of an update,
    # `accumulate_kernel` for the others. See `engine_sharding.all_reduced_grad_mask`.
    if selective_offload and selective_grad_shardings is not None:
      micro_grads = jax.tree.map(
          lambda g, uncast, sh: g if uncast else to_grad_dtype(g, sh),
          micro_grads,
          uncast_grad_mask,
          selective_grad_shardings,
      )
    else:
      micro_grads = jax.tree.map(lambda g, uncast: g if uncast else to_grad_dtype(g), micro_grads, uncast_grad_mask)

  # Accumulated UNREDUCED, with no `1/denominator` applied: `update_kernel` divides once
  # by the total, so the optimizer sees `sum(grads)/sum(denom)` rather than a mean of
  # per-micro-batch means, which overweights short micro-batches.
  denominator = loss_out.primary_loss.denominator.astype(jnp.float32)
  return loss_out.primary_loss, loss_out.aux_metrics, new_rest, micro_grads, denominator


def accumulate_kernel(
    acc_grads: Any,
    acc_denom: Any,
    grads: Any,
    denominator: Any,
    grad_shardings: Any = None,
) -> tuple[Any, Any]:
  """Adds one micro-batch's gradients and loss denominator to the running sums.

  Keeping accumulation separate from `fwd_bwd_kernel` avoids XLA folding the addition into
  large backward ops such as the token embedding's gradient scatter-add, which would gather
  an unsharded copy of that leaf and raise peak memory.
  """
  if m3_offload.has_host_leaves(acc_grads) or m3_offload.has_host_leaves(grads):
    if grad_shardings is not None:
      return (
          jax.tree.map(m3_offload.accumulate_grad_leaves, acc_grads, grads, grad_shardings),
          acc_denom + denominator,
      )
    return jax.tree.map(m3_offload.accumulate_grad_leaves, acc_grads, grads), acc_denom + denominator
  return jax.tree.map(lambda acc, g: acc + g.astype(acc.dtype), acc_grads, grads), acc_denom + denominator


def update_kernel(
    config: Any,
    state_graphdef: Any,
    state_pure: Any,
    accumulated_grads: Any,
    accumulated_denominator: Any,
    mean_loss: Any,
    *,
    optimizer_device_shardings: Any = None,
    zero1_params_shardings: Any = None,
    plain_grad_shardings: Any = None,
    gathered_params_shardings: Any = None,
    selective_grad_shardings: Any = None,
    selective_state_shardings: Any = None,
) -> tuple[Any, jax.Array, jax.Array | None]:
  """Applies accumulated gradients to update pure NNX train state.

  A step whose gradient norm is not finite (`skip_step_on_nan`) leaves the state unchanged.

  Returns:
    `(new_state_pure, grad_norm, is_skipped)`. `is_skipped` is None when no skip rule is on.
  """
  is_skipped_val = jnp.array(0.0, dtype=jnp.float32) if config.skip_step_on_nan or config.skip_step_on_spikes else None
  if optimizer_device_shardings is not None:
    # Move optimizer state onto device shardings before the update so optimizer arithmetic
    # runs on device arrays (`jax.device_put` is a no-op for leaves already on device);
    # `out_shardings` returns offloaded leaves to pinned host while resident leaves stay on device.
    state_pure = engine_sharding.with_optimizer_state(
        state_pure,
        jax.device_put(state_pure[engine_sharding.OPTIMIZER_STATE_KEY], optimizer_device_shardings),
    )
  # Where the gradients have to land before the optimizer can use them. Under Zero-1
  # that is the sharded layout the moments live on; otherwise the plain parameter one.
  grad_target = zero1_params_shardings
  if grad_target is None:
    grad_target = plain_grad_shardings
  if grad_target is not None:
    # Resharding away from `unreduced` -- a per-replica partial sum over this step's
    # micro-batches -- emits the single cross-replica reduction before division,
    # norm, clipping, and the optimizer run. When deferral is off and Zero-1 is on,
    # this slices onto the optimizer's layout locally.
    accumulated_grads = jax.tree.map(jax.sharding.reshard, accumulated_grads, grad_target)
  if zero1_params_shardings is not None:
    # Meet the gradients and the moments on the sharded layout. Free -- slicing a
    # replicated array is local -- and it is what makes the optimizer's arithmetic,
    # and the memory traffic under it, run on 1/N of every parameter.
    state_pure = engine_sharding.reshard_model_params(state_pure, zero1_params_shardings)
  # A zero total denominator means every micro-batch was empty; yield zeros rather than a NaN.
  has_weights = accumulated_denominator > 0
  safe_denominator = jnp.where(has_weights, accumulated_denominator, 1.0)

  def normalize(g):
    # Divide in at least float32, then cast back: bf16 holds integers exactly only up to 256,
    # so a bf16 denominator would round the token count. Elementwise, so under `jax.jit` the
    # casts fuse and no float32 copy of the tree is kept.
    wide = jnp.promote_types(g.dtype, jnp.float32)
    return jnp.where(has_weights, (g.astype(wide) / safe_denominator).astype(g.dtype), jnp.zeros_like(g))

  selective_offload = m3_offload.is_selective_host_offload_enabled(config)
  active_grad_sh = zero1_params_shardings if zero1_params_shardings is not None else selective_grad_shardings
  if selective_offload:
    inv_denom = jnp.where(has_weights, 1.0 / safe_denominator, jnp.float32(0.0))
    if active_grad_sh is not None:
      grads = jax.tree.map(
          lambda g, sh: m3_offload.scale_grad_leaf(g, inv_denom, sharding=sh), accumulated_grads, active_grad_sh
      )
    else:
      grads = jax.tree.map(lambda g: m3_offload.scale_grad_leaf(g, inv_denom), accumulated_grads)
  else:
    grads = jax.tree.map(normalize, accumulated_grads)
  # Compute global grad_norm in float32 before clipping so a sum of squares over bf16
  # does not overflow. Frozen parameters already have exact zero gradients from
  # `stop_frozen_gradients` in `fwd_bwd_kernel`, so they do not contribute to `grad_norm`.
  if selective_offload:
    grad_norm = m3_offload.l2norm_pytree(grads, shardings=active_grad_sh)
  else:
    grad_norm = max_utils.l2norm_pytree(jax.tree.map(lambda g: g.astype(jnp.float32), grads))
  if config.skip_step_on_nan:
    should_skip = jnp.logical_not(jnp.isfinite(grad_norm))
    # Zeroed, so a non-finite gradient cannot reach the optimizer's arithmetic either.
    if selective_offload:
      grads = m3_offload.zero_tree_if(should_skip, grads, shardings=active_grad_sh)
    else:
      grads = jax.tree.map(lambda g: jnp.where(should_skip, jnp.zeros_like(g), g), grads)

  if config.gradient_clipping_threshold > 0:
    if selective_offload:
      grads = m3_offload.clip_grads_by_global_norm(grads, config.gradient_clipping_threshold, shardings=active_grad_sh)
    else:
      grads = apply_gradient_clipping(grads, config.gradient_clipping_threshold)
  local_state = nnx.merge(state_graphdef, state_pure, copy=True)
  sr_seed = config.init_weights_seed if config.param_update_stochastic_rounding else None
  if selective_offload and sr_seed is not None:
    raise ValueError("selective_host_offload=True is not supported with param_update_stochastic_rounding=True.")
  with m3_offload.active_param_shardings(active_grad_sh if selective_offload else None):
    if config.skip_step_on_spikes:
      local_state.apply_gradients(grads, loss=mean_loss, grad_norm=grad_norm, stochastic_rounding_seed=sr_seed)
    else:
      local_state.apply_gradients(grads, stochastic_rounding_seed=sr_seed)
  _, new_state_pure = nnx.split(local_state)
  if config.skip_step_on_spikes and engine_sharding.OPTIMIZER_STATE_KEY in new_state_pure:
    opt_state = nnx.to_pure_dict(new_state_pure[engine_sharding.OPTIMIZER_STATE_KEY])["opt_state"]
    if isinstance(opt_state, dict) and "is_skipped" in opt_state:
      is_skipped_val = opt_state["is_skipped"].astype(jnp.float32)
  if config.skip_step_on_nan:
    if selective_offload:
      new_state_pure = m3_offload.select_tree_if(
          should_skip, state_pure, new_state_pure, shardings=selective_state_shardings
      )
    else:
      new_state_pure = jax.tree.map(lambda new, old: jnp.where(should_skip, old, new), new_state_pure, state_pure)
    is_skipped_val = jnp.where(should_skip, 1.0, is_skipped_val)

  if zero1_params_shardings is not None:
    # The one all-gather Zero-1 costs: each replica updated its own slice of every
    # parameter, and the forward pass needs all of them. The moments stay behind,
    # sharded, which is the whole point.
    new_state_pure = engine_sharding.reshard_model_params(new_state_pure, gathered_params_shardings)
  return new_state_pure, grad_norm, is_skipped_val
