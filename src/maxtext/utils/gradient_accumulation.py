# Copyright 2025-2026 Google LLC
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

"""Functions for gradient accumulation (GA)"""

import functools

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from flax import nnx

from maxtext.common.common_types import ShardMode
from maxtext.layers.moe import load_balance_updates_from_counts, resolve_vl_bias_update_rate
from maxtext.utils import max_utils
from maxtext.utils.sharding import maybe_shard_with_name


def gradient_loss_scale(config):
  """1/S, the factor the accumulated objective is scaled by before differentiation (1.0 if not applicable).

  Under manual GA the objective is the token-summed xent, so differentiating it directly seeds the backward pass with 1
  where the GA=1 loss (xent_sum / W) seeds it with 1/W: every backward cotangent is then about W times its GA=1 value.
  A static (fixed-range) fp8 calibration of the backward cotangents (e.g. bwd_quantization_calibration_method=fixed,0.01)
  is sized for the GA=1 magnitude and saturates, which distorts the gradient. Scaling the differentiated loss by 1/S,
  with S the static global-batch token capacity, gives the cotangents the GA=1 magnitude; S is folded back into the final
  division (by W / S). The accumulated gradient is mathematically unchanged: sum_i grad(L_i) / W.

  Shared by serial GA and the dual_pipe schedule so both differentiate the same scaled objective.
  """
  if getattr(config, "use_tunix_gradient_accumulation", False):
    return 1.0
  logical_batch = getattr(config, "logical_global_batch_size_to_train_on", None)
  batch_size = logical_batch if isinstance(logical_batch, int) else getattr(config, "global_batch_size_to_train_on", 0)
  token_capacity = batch_size * getattr(config, "max_target_length", 0)
  return 1.0 / float(token_capacity) if token_capacity > 0 else 1.0


def reshape_to_microbatches(data, steps):
  """[batch, ...] -> [steps, batch // steps, ...] for every leaf, with row r of microbatch m being global row r*steps+m.

  The interleaved layout (microbatch m takes every steps-th row) is the one gradient accumulation has always used.
  """

  def reshape(batch_arr):
    if batch_arr.ndim < 1 or batch_arr.shape[0] % steps:
      raise ValueError(
          f"The leading data dimension ({batch_arr.shape[:1]}) must be divisible by gradient_accumulation_steps={steps}"
      )
    reshaped = jnp.reshape(batch_arr, (batch_arr.shape[0] // steps, steps) + batch_arr.shape[1:])
    return jnp.swapaxes(reshaped, 0, 1)

  return jax.tree_util.tree_map(reshape, data)


def finalize_accumulated_loss(xent_total, total_weights, aux_totals, steps):
  """The step's loss from the sums accumulated over microbatches, as gradient accumulation reports it.

  Args:
    xent_total: cross-entropy (plus any other token-summed term) summed over microbatches.
    total_weights: valid-token count summed over microbatches.
    aux_totals: {name: value summed over microbatches} of the auxiliary losses that are per-microbatch means
      (MoE load balance, indexer, MTP).
    steps: gradient_accumulation_steps.

  Returns:
    (loss, aux_means, has_weights, denominator): the normalized loss (0 for a step with no valid token), each auxiliary
    loss averaged over microbatches (its logged value, and its weight in the loss), whether any token was valid, and the
    token-count divisor (at least 1) for the accumulated gradient.
  """
  has_weights = total_weights > 0
  denominator = jnp.maximum(total_weights, 1)
  aux_means = {name: total / steps for name, total in aux_totals.items()}
  loss = xent_total / denominator
  for mean in aux_means.values():
    loss = loss + mean
  return jnp.where(has_weights, loss, 0.0), aux_means, has_weights, denominator


def finalize_bias_update(update, config, rate=None):
  """Routed-bias update from an accumulated one: summed integer expert counts become a single full-batch step.

  RoutedMoE emits raw per-microbatch int32 expert counts when gradient_accumulation_steps > 1; summed over microbatches
  they give one rate * sign(mean load - load) update for the whole batch. Float updates (already a step) pass through.
  `rate` defaults to `routed_bias_update_rate`.
  """
  if isinstance(update, jax.Array) and jnp.issubdtype(update.dtype, jnp.integer):
    rate = config.routed_bias_update_rate if rate is None else rate
    return load_balance_updates_from_counts(update, config.num_experts, rate)
  return update


def gradient_accumulation_loss_and_grad(
    _loss_fn,
    config,
    model,
    params,
    params_shardings,
    data,
    dropout_rng,
):
  """
  Calculates gradients using gradient accumulation.

  This function computes the gradient of `_loss_fn` over multiple microbatches
  and accumulates them before returning a single, averaged gradient. It uses
  `jax.lax.scan` for efficient accumulation on device.

  It also supports a `shard_optimizer_over_data` mode (e.g., ZeRO-1) where
  parameters are cast to bf16 and sharded *before* the accumulation loop
  to perform the all-gather in lower precision.

  Args:
      _loss_fn: The loss function to differentiate. Its signature is expected
          to be: `(model, config, data, dropout_rng, params, *extra_args, is_train=True)`.
      config: Model and training configuration object. Must contain
          `gradient_accumulation_steps` and `shard_optimizer_over_data`.
      model: The model module.
      params: The model parameters (PyTree). This is only used for Linen. For NNX,
          we can get the params from the model.
      params_shardings: The sharding constraints for the parameters (PyTree).
      data: A PyTree of batched data. The leading dimension is assumed
          to be the total batch size (microbatch_size * num_accumulations).
      dropout_rng: JAX PRNGKey for dropout.

  Returns:
      A tuple containing:
      - total_loss (Array): The mean loss, averaged over all microbatches.
      - final_aux (PyTree): Auxiliary outputs, summed across microbatches.
      - raw_grads (PyTree): The accumulated and averaged gradients.
  """

  def _maybe_shard_with_name(inputs, sharding_names):
    """Wrapper of maybe_shard_with_name with fixed shard_mode"""
    if sharding_names is jax.memory.Space.Device:
      return inputs
    return maybe_shard_with_name(inputs, sharding_names, config.shard_mode, debug_sharding=config.debug_sharding)

  is_nnx = isinstance(model, nnx.Module)
  enable_lora = bool(getattr(getattr(config, "lora", None), "enable_lora", False))  # jmp-waiver: SILENT_CONFIG_FALLBACK
  train_param_type = getattr(nnx, "LoRAParam", nnx.Param) if enable_lora else nnx.Param

  if is_nnx:
    graphdef, params, rest = nnx.split(model, train_param_type, ...)
  if config.parameter_memory_host_offload:
    params_shardings = jax.tree_util.tree_map(
        lambda x: x if x is jax.memory.Space.Device else x.with_memory_kind(kind="device"),
        params_shardings,
    )
  if is_nnx and enable_lora and params_shardings is not None:
    sh_lookup = {
        p: (s.get_raw_value() if isinstance(s, nnx.Variable) else s)
        for p, s in jax.tree_util.tree_leaves_with_path(
            params_shardings,
            is_leaf=lambda x: isinstance(x, (nnx.Variable, jax.sharding.Sharding)) or x is jax.memory.Space.Device,
        )
    }
    params_shardings = jax.tree_util.tree_map_with_path(
        lambda p, leaf: (
            leaf.replace(sh_lookup.get(p, jax.memory.Space.Device))
            if isinstance(leaf, nnx.Variable)
            else sh_lookup.get(p, jax.memory.Space.Device)
        ),
        params,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

  # For ZeRO-1 + GA, read the resolved "data" axis size from the mesh rather than
  # config.ici_data_parallelism, which may be -1 (auto-fill) and resolves to 1 when
  # FSDP already consumes every device — in which case data parallelism is not active.
  mesh_leaves = [s.mesh for s in jax.tree.leaves(params_shardings) if hasattr(s, "mesh")]
  param_mesh = mesh_leaves[0] if mesh_leaves else getattr(model, "mesh", None)
  data_parallel_active = (
      config.shard_mode == ShardMode.EXPLICIT and param_mesh is not None and param_mesh.shape.get("data", 1) > 1
  )
  if data_parallel_active:
    # reduced/unreduced PartitionSpecs are rejected inside a jax.lax.scan carry: scan
    # traces its body against an AbstractMesh whose axis types are all Auto, and the
    # annotations require Explicit axes. Keep plain params_shardings in the carry and
    # apply the data-parallel all-reduce to the gradients after the scan instead.
    ga_params_shardings = params_shardings
    grad_shardings = params_shardings
  else:
    ga_params_shardings = grad_shardings = params_shardings

  if config.parameter_memory_host_offload:
    params = jax.device_put(params, params_shardings)

  # When using Zero-1 optimizer sharding, cast params to lower precision and apply sharding constraints
  # so that all-gather is done once in the lower precision before the gradient accumulation loop
  if config.shard_optimizer_over_data:

    def convert_to_bf16(param):
      if param.dtype == jnp.float32:
        return param.astype(jnp.bfloat16)
      return param

    ga_params = jax.tree_util.tree_map(convert_to_bf16, params)
  else:
    ga_params = params

  ga_params = jax.tree.map(_maybe_shard_with_name, ga_params, ga_params_shardings)

  # Under manual GA, _loss_fn returns the token-summed xent (plus aux terms scaled by the microbatch token count); scale
  # the differentiated loss by 1/S so the backward cotangents carry the GA=1 magnitude (see gradient_loss_scale), and
  # fold S back into the final division below.
  use_tunix_ga = getattr(config, "use_tunix_gradient_accumulation", False)
  loss_scale = gradient_loss_scale(config)

  # functools.wraps keeps _loss_fn's signature visible, which nnx.value_and_grad needs to resolve is_train=.
  @functools.wraps(_loss_fn)
  def _scaled_loss_fn(*args, **kwargs):
    loss, aux = _loss_fn(*args, **kwargs)
    return loss * loss_scale, aux

  if is_nnx:
    grad_func = nnx.value_and_grad(_scaled_loss_fn, argnums=nnx.DiffState(0, train_param_type), has_aux=True)
  else:
    grad_func = jax.value_and_grad(_scaled_loss_fn, argnums=4, has_aux=True)

  def accumulate_gradient(acc_grad_and_loss, data):
    ga_params = acc_grad_and_loss["ga_params"]
    loop_unroll_ctx = max_utils.model_loop_unroll_context(config)
    if is_nnx:
      # Reconstruct the model using the fixed parameters (ga_params)
      # and the advancing non-parameter state (RNGs) from the carry.
      local_model = nnx.merge(graphdef, ga_params, acc_grad_and_loss["rest_state"], copy=True)
      with loop_unroll_ctx:
        (_, aux), cur_batch_gradient = grad_func(local_model, config, data, None, None, is_train=True)
      _, _, next_rest_state = nnx.split(local_model, train_param_type, ...)
      acc_grad_and_loss["rest_state"] = next_rest_state
    else:
      rng = (
          jax.random.fold_in(dropout_rng, acc_grad_and_loss["total_weights"].astype(jnp.int32))
          if dropout_rng is not None
          else None
      )
      with loop_unroll_ctx:
        (_, aux), cur_batch_gradient = grad_func(model, config, data, rng, ga_params, is_train=True)
    acc_grad_and_loss["loss"] += aux["xent_sum"] + aux.get("dpo_loss", 0.0)
    acc_grad_and_loss["moe_lb_loss"] += aux["moe_lb_loss"]
    acc_grad_and_loss["indexer_loss"] += aux["indexer_loss"]
    acc_grad_and_loss["mtp_loss"] += aux["mtp_loss"]
    acc_grad_and_loss["grad"] = jax.tree_util.tree_map(lambda x, y: x + y, cur_batch_gradient, acc_grad_and_loss["grad"])
    acc_grad_and_loss["total_weights"] += aux["total_weights"]
    return acc_grad_and_loss, aux

  data = reshape_to_microbatches(data, config.gradient_accumulation_steps)
  init_grad = jax.tree_util.tree_map(jnp.zeros_like, ga_params)
  init_grad = jax.tree.map(_maybe_shard_with_name, init_grad, grad_shardings)
  init_grad_and_loss = {
      "loss": 0.0,  # accumulates xent_sum across microbatches
      "grad": init_grad,
      "total_weights": 0,
      "moe_lb_loss": 0.0,
      "indexer_loss": 0.0,
      "mtp_loss": 0.0,
      "ga_params": ga_params,
  }
  if is_nnx:
    init_grad_and_loss["rest_state"] = rest  # pyrefly: ignore[unbound-name]

  grad_and_loss, aux = jax.lax.scan(
      accumulate_gradient, init_grad_and_loss, data, length=config.gradient_accumulation_steps
  )
  loss, _, has_weights, denominator = finalize_accumulated_loss(
      grad_and_loss["loss"],
      grad_and_loss["total_weights"],
      {key: grad_and_loss[key] for key in ("moe_lb_loss", "indexer_loss", "mtp_loss")},
      config.gradient_accumulation_steps,
  )
  raw_grads = grad_and_loss["grad"]
  if data_parallel_active:
    # Mark the gradients unreduced over the "data" axis now that we're outside the
    # scan; this triggers the cross-replica all-reduce. The annotation can't live in
    # the scan carry (see above), so it's applied here instead.
    unreduced_shardings = jax.tree.map(
        lambda s: s if s is jax.memory.Space.Device else update_sharding_for_unreduced(s), params_shardings
    )
    raw_grads = jax.tree.map(_maybe_shard_with_name, raw_grads, unreduced_shardings)
  raw_grads = jax.tree.map(_maybe_shard_with_name, raw_grads, params_shardings)
  divisor = config.gradient_accumulation_steps if use_tunix_ga else denominator * loss_scale
  raw_grads = jax.tree_util.tree_map(
      lambda arr: jnp.where(has_weights, (arr / divisor).astype(arr.dtype), jnp.zeros_like(arr)),
      raw_grads,
  )
  scanned_aux = aux
  aux = jax.tree.map(lambda x: jnp.sum(x, axis=0), aux)  # pytype: disable=module-attr
  # The auxiliary losses are per-microbatch means; the step's value is their mean over microbatches (as in `loss`
  # above), not their sum, so the logged learning/{moe_lb,indexer,mtp}_loss match GA=1.
  for key in ("moe_lb_loss", "indexer_loss", "mtp_loss"):
    if key in aux:
      aux[key] = aux[key] / config.gradient_accumulation_steps
  text_bias_rate = float(getattr(config, "routed_bias_update_rate", 0.0))
  vl_rate = resolve_vl_bias_update_rate(config)
  if getattr(config, "routed_bias", False) and (text_bias_rate > 0.0 or vl_rate > 0.0):
    # RoutedMoE emits raw per-microbatch int32 expert counts when gradient_accumulation_steps > 1;
    # convert the counts summed across microbatches into a single full-batch sign() update.
    def finalize_bias(counts, rate=text_bias_rate):
      return finalize_bias_update(counts, config, rate)

    if text_bias_rate > 0.0:
      for key in ("moe_bias_updates", "mtp_moe_bias_updates"):
        if aux.get(key) is not None:
          aux[key] = jax.tree.map(finalize_bias, aux[key])
    if "intermediate_outputs" in aux:

      def _finalize_intermediate_leaf(path, val):
        # nnx.Intermediate sows 1-tuples (counts,), so path[-1] is SequenceKey(idx=0); inspect all dict keys on path.
        keys = {getattr(k, "key", getattr(k, "name", None)) for k in path}
        if "moe_bias_vl_updates" in keys and vl_rate > 0.0:
          return finalize_bias(val, vl_rate)
        if "moe_bias_updates" in keys and text_bias_rate > 0.0:
          return finalize_bias(val, text_bias_rate)
        return val

      aux["intermediate_outputs"] = jax.tree_util.tree_map_with_path(
          _finalize_intermediate_leaf,
          aux["intermediate_outputs"],
      )
  if "te_moe_capacity_overflow" in scanned_aux:
    aux["te_moe_capacity_overflow"] = jnp.any(scanned_aux["te_moe_capacity_overflow"], axis=0)
    aux["te_moe_max_total_recv_tokens"] = jnp.max(scanned_aux["te_moe_max_total_recv_tokens"], axis=0)
    aux["te_moe_recv_capacity_per_rank"] = jnp.min(scanned_aux["te_moe_recv_capacity_per_rank"], axis=0)
  if "moe_required_rbf" in scanned_aux:
    # log_required_ragged_buffer_factor probe: the step needs the largest factor over microbatches.
    aux["moe_required_rbf"] = jnp.max(scanned_aux["moe_required_rbf"], axis=0)
  if "moe_max_load_ratio" in scanned_aux:
    aux["moe_max_load_ratio"] = jnp.max(scanned_aux["moe_max_load_ratio"], axis=0)
    aux["moe_max_load_ratio_mean"] = jnp.mean(scanned_aux["moe_max_load_ratio_mean"], axis=0)
  if "moe_dropped_frac" in scanned_aux:
    # Per-layer fractions of equally sized microbatches: the step's fraction is their mean, not their sum.
    aux["moe_dropped_frac"] = jnp.mean(scanned_aux["moe_dropped_frac"], axis=0)

  if is_nnx:
    nnx.update(model, grad_and_loss["rest_state"])

  return loss, aux, raw_grads


# GA helper functions
def update_sharding_for_reduced(sharding: NamedSharding) -> NamedSharding:
  """
  Add reduced on data axis of given NamedSharding
  """
  return sharding.update(spec=sharding.spec.update(reduced={"data"}))


def update_sharding_for_unreduced(sharding: NamedSharding) -> NamedSharding:
  """
  Add unreduced on data axis of given NamedSharding
  """
  return sharding.update(spec=sharding.spec.update(unreduced={"data"}))
