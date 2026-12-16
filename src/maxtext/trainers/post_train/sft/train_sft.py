#  Copyright 2023-2026 Google LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#       https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""
SFT training script that calls a trainer in Tunix to run SFT on a MaxText model
using `HuggingFaceH4/ultrachat_200k` dataset. The configurations for the dataset
are defined inside `src/maxtext/configs/post_train/sft.yml`.

Example command:
Training & Evaluation:
  python3 -m maxtext.trainers.post_train.sft.train_sft src/maxtext/configs/post_train/sft.yml \
    run_name=${RUN_NAME?} base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    model_name=${MODEL_NAME?} load_parameters_path=${CHECKPOINT_PATH?} \
    hf_access_token=${HF_ACCESS_TOKEN?} tokenizer_path=${TOKENIZER_PATH?} \
    per_device_batch_size=1 max_target_length=1024 \
    eval_interval=2 eval_steps=2 steps=10 profiler=xplane

Training:
  python3 -m maxtext.trainers.post_train.sft.train_sft src/maxtext/configs/post_train/sft.yml \
    run_name=${RUN_NAME?} base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    model_name=${MODEL_NAME?} load_parameters_path=${CHECKPOINT_PATH?} \
    hf_access_token=${HF_ACCESS_TOKEN?} tokenizer_path=${TOKENIZER_PATH?} \
    per_device_batch_size=1 max_target_length=1024 \
    eval_interval=-1 steps=10 profiler=xplane
"""

from typing import Any, Sequence

from absl import app
import os
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pathwaysutils

from flax import nnx
from flax import struct as flax_struct
from flax.nnx import tracers
from flax.core.spmd import logical_axis_rules

from orbax import checkpoint as ocp

from tunix.sft import diffusion as tunix_diffusion_sft
from tunix.sft import metrics_logger, peft_trainer, profiler, utils as tunix_sft_utils

from maxtext.optimizers import optimizers
from maxtext.configs import pyconfig
from maxtext.integration.tunix import diffusion_sft as maxtext_diffusion_sft
from maxtext.trainers.pre_train.train import loss_fn
from maxtext.common.goodput import (
    GoodputEvent,
    RECORD_JOB_END_TIME,
    RECORD_JOB_START_TIME,
    create_goodput_recorder,
    maybe_monitor_goodput,
    maybe_record_goodput,
    record_goodput,
)
from maxtext.trainers.post_train.sft import hooks
from maxtext.utils import lora_utils
from maxtext.utils import max_utils
from maxtext.utils import max_logging
# Placeholder: internal
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding


def _unreduced_loss_from_aux(aux: dict[str, Any], total_weights: jax.Array) -> jax.Array:
  """Reconstructs the token-summed objective from MaxText `loss_fn` aux."""
  unreduced_loss = jnp.asarray(aux["xent_sum"], dtype=jnp.float32)
  if aux.get("aux_loss") is not None:
    aux_loss = jnp.asarray(aux["aux_loss"], dtype=jnp.float32)
  else:
    aux_terms = [
        jnp.asarray(aux[key], dtype=jnp.float32)
        for key in ("moe_lb_loss", "indexer_loss", "mtp_loss")
        if aux.get(key) is not None
    ]
    aux_loss = sum(aux_terms[1:], aux_terms[0]) if aux_terms else None
  if aux_loss is not None:
    unreduced_loss = unreduced_loss + aux_loss * total_weights
  return unreduced_loss


@flax_struct.dataclass
class _MultiHostWeightedMetric(tunix_sft_utils.WeightedMetric):
  """WeightedMetric whose host reduction handles non-addressable replicated scalars."""

  @classmethod
  def reduce(cls, values) -> float:
    """Reduces per-microbatch weighted metrics across multi-host shards."""

    def _to_float(val: Any) -> float:
      if isinstance(val, jax.Array) and not getattr(val, "is_fully_addressable", True):
        shards = val.addressable_shards
        if shards and shards[0].data.shape == val.shape:
          val = shards[0].data
      return float(np.asarray(val))

    numerator = sum(_to_float(v.unreduced_sum) for v in values)
    denominator = sum(_to_float(v.denominator) for v in values)
    return numerator / denominator if denominator else 0.0


class MaxTextPeftTrainer(peft_trainer.PeftTrainer):
  """MaxText-specific PeftTrainer that avoids nested NNX transformations.

  Tunix's default PeftTrainer._train_step creates nnx.value_and_grad inside
  nnx.jit. This nesting causes Flax NNX to assign conflicting outer_index
  values to graph nodes, resulting in:
    ValueError: The graph structure of a node added to cached_partial was
    mutated inside the transformation.

  This subclass overrides create_train_step_fn to use jax.value_and_grad
  with an explicit split/merge pattern (matching MaxText's pre-training NNX
  train_step), which avoids the nested NNX transformation issue entirely.
  """

  def __init__(
      self,
      model: nnx.Module,
      optimizer: optax.GradientTransformation,
      training_config: peft_trainer.TrainingConfig,
      *args: Any,
      token_capacity: int | None = None,
      **kwargs: Any,
  ):
    super().__init__(model, optimizer, training_config, *args, **kwargs)
    self._token_capacity = token_capacity

  def create_train_step_fn(self):
    """Creates a train step using jax.value_and_grad with explicit NNX split/merge."""
    loss_fn_ref = self.loss_fn
    has_aux = self._has_aux
    gen_fn = self.gen_model_input_fn
    is_lora_enabled = self._lora_enabled
    wrt = nnx.LoRAParam if is_lora_enabled else nnx.Param

    # Capture the graphdef once outside of JIT so that split/merge inside
    # jax.value_and_grad can use a stable (non-traced) structural descriptor.
    nnx.pop(self.model, nnx.Intermediate)
    graphdef, _, _ = nnx.split(self.model, wrt, ...)
    ga_steps = self.config.get_with_default("gradient_accumulation_steps", 1)
    max_seq_tokens_per_device = self.config.max_seq_tokens_per_device
    has_seq_packing = max_seq_tokens_per_device is not None and max_seq_tokens_per_device > 0
    _uses_gradient_accumulation = ga_steps != 1 or has_seq_packing
    # Scale the unreduced sum by a step-invariant 1 / global_token_capacity before AD so backward cotangents stay at
    # GA=1 scale without dividing by per-microbatch `total_weights` or `EPS` (which causes 1/EPS spikes or 0/0 NaNs on
    # zero-token microbatches). Keeping `loss_scale` constant across microbatches ensures it cancels in `get()` when
    # `total_weights * loss_scale` is passed as `denom`.
    if has_seq_packing:
      loss_scale = 1.0 / float(int(max_seq_tokens_per_device) * jax.device_count())
    elif self._token_capacity is not None and self._token_capacity > 0:
      loss_scale = 1.0 / float(self._token_capacity)
    else:
      loss_scale = 1.0

    def train_step(
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        grad_accumulator: Any = None,
        inputs: Any = None,
        is_update_step: Any = True,
    ):
      if inputs is None and grad_accumulator is not None:
        # In Tunix versions where train_step only receives (model, optimizer, inputs)
        inputs = grad_accumulator
        grad_accumulator = getattr(self, "grad_accumulator", None)

      inputs = gen_fn(inputs)

      # Split model into differentiable params and non-differentiable rest.
      # Using jax.value_and_grad (not nnx.value_and_grad) avoids nesting NNX
      # transforms inside nnx.jit, which would corrupt outer_index tracking.
      nnx.pop(model, nnx.Intermediate)
      _, diff_params, rest = nnx.split(model, wrt, ...)

      def loss_wrapper(diff_params, rest, **inputs_kw):
        local_model = nnx.merge(graphdef, diff_params, rest)

        # JAX AD tracing ignores non-differentiable variables (like RngCount ints).
        # They get instantiated with the base/JIT trace instead of the active
        # LinearizeTrace, causing flax.errors.TraceContextError when mutated later.
        # We manually update their trace_state to the current AD trace context.

        for _, v in nnx.iter_graph(local_model):
          if isinstance(v, nnx.Variable) and hasattr(v, "_trace_state"):
            if not v._trace_state.is_valid():  # pylint: disable=protected-access
              object.__setattr__(v, "_trace_state", tracers.TraceState())  # pylint: disable=protected-access

        out = loss_fn_ref(local_model, **inputs_kw)
        # Capture updated non-param state (e.g. RNG counters) from local_model.
        _, _, new_rest = nnx.split(local_model, wrt, ...)
        if has_aux:
          loss, aux = out
          if _uses_gradient_accumulation and isinstance(aux, dict) and "xent_sum" in aux and "total_weights" in aux:
            total_weights = jnp.asarray(aux["total_weights"], dtype=jnp.float32)
            unreduced_loss = _unreduced_loss_from_aux(aux, total_weights)
            return unreduced_loss * loss_scale, (unreduced_loss, aux, new_rest, total_weights)
          return loss, (loss, aux, new_rest, None)
        else:
          return out, (out, None, new_rest, None)

      grad_fn = jax.value_and_grad(loss_wrapper, argnums=0, has_aux=True)
      (_, (logged_loss, aux, new_rest, total_weights)), grads = grad_fn(diff_params, rest, **inputs)

      # Propagate updated non-param state (RNG counters, etc.) back to model.
      # Fix flax.errors.TraceContextError when returning from jax.value_and_grad

      for _, v in nnx.iter_graph(model):
        if isinstance(v, nnx.Variable) and hasattr(v, "_trace_state"):
          if not v._trace_state.is_valid():  # pylint: disable=protected-access
            object.__setattr__(v, "_trace_state", tracers.TraceState())  # pylint: disable=protected-access

      nnx.update(model, new_rest)
      if total_weights is not None:
        # Double-where avoids 0/0 NaNs when a microbatch has zero target tokens.
        has_weights = total_weights > 0
        safe_weights = jnp.where(has_weights, total_weights, 1.0)
        out_val = jnp.where(has_weights, logged_loss / safe_weights, 0.0)
      else:
        out_val = logged_loss

      # Handle gradient accumulation and conditional/direct optimizer update
      if not _uses_gradient_accumulation:
        if isinstance(grads, dict) and not isinstance(grads, nnx.State):
          grads = nnx.State(grads)
        optimizer.update(model, grads)
        grad_norm = optax.global_norm(jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), grads))
      else:
        if total_weights is not None:
          grad_accumulator.add(grads, denom=total_weights * loss_scale)
        else:
          grad_accumulator.add(grads)

        def apply_updates(model, optimizer, grad_accumulator):
          acc_grads = grad_accumulator.get()
          norm = optax.global_norm(jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), acc_grads))
          if isinstance(acc_grads, dict) and not isinstance(acc_grads, nnx.State):
            acc_grads = nnx.State(acc_grads)
          optimizer.update(model, acc_grads)
          grad_accumulator.reset()
          return norm

        def skip_updates(model, optimizer, grad_accumulator):
          return jnp.array(0.0, dtype=jnp.float32)

        grad_norm = nnx.cond(
            is_update_step,
            apply_updates,
            skip_updates,
            model,
            optimizer,
            grad_accumulator,
        )

      if total_weights is not None:
        aux_out = tunix_sft_utils.LossOutput(
            primary_loss=_MultiHostWeightedMetric(  # pylint: disable=unexpected-keyword-arg
                unreduced_sum=logged_loss,
                denominator=total_weights,
            ),
            aux_metrics={},
        )
      else:
        aux_out = aux if has_aux else None
      return out_val, aux_out, grad_norm

    return train_step


def get_tunix_config(mt_config, mesh=None):
  """Gets the Tunix training configurations from the MaxText config.

  Args:
    mt_config: MaxText config.
    mesh: Optional JAX device mesh used to resolve 2D input data sharding.

  Returns:
    A Tunix `TrainingConfig` object.
  """
  # Checkpointing configurations
  checkpointing_options = ocp.CheckpointManagerOptions(
      save_interval_steps=mt_config.checkpoint_period,
      enable_async_checkpointing=mt_config.async_checkpointing,
  )

  # Metrics configurations
  metrics_logging_options = metrics_logger.MetricsLoggerOptions(log_dir=mt_config.tensorboard_dir)

  # Profiler configurations
  profiler_options = None
  if mt_config.profiler:
    set_profile_options = True
    platform_version = jax.extend.backend.get_backend().platform_version.strip()
    if platform_version.startswith("Pathways"):
      max_logging.log("Pathways backend detected. Disabling setting profile options.")
      set_profile_options = False
    profiler_options = profiler.ProfilerOptions(
        log_dir=mt_config.tensorboard_dir,
        skip_first_n_steps=mt_config.skip_first_n_steps_for_profiler,
        profiler_steps=mt_config.profiler_steps,
        set_profile_options=set_profile_options,
        enable_continuous_profiling=mt_config.enable_continuous_profiling,
    )

  data_sharding_axis = sharding.get_tunix_data_sharding_axis(mt_config, mesh)
  if data_sharding_axis is None:
    data_sharding_axis = tuple(mt_config.data_sharding)

  return peft_trainer.TrainingConfig(
      eval_every_n_steps=mt_config.eval_interval,
      max_steps=mt_config.steps,
      gradient_accumulation_steps=(
          mt_config.gradient_accumulation_steps if mt_config.gradient_accumulation_steps > 1 else None
      ),
      # With checkpointing off, pass no root directory so Tunix skips its Orbax checkpoint manager. Otherwise
      # it still saves checkpoints and, on multi-host, fails because jax.distributed may be uninitialized.
      checkpoint_root_directory=mt_config.checkpoint_dir if mt_config.enable_checkpointing else None,
      checkpointing_options=checkpointing_options,
      metrics_logging_options=metrics_logging_options,
      profiler_options=profiler_options,
      data_sharding_axis=data_sharding_axis,
  )


def use_maxtext_loss_function(trainer, mt_config):
  """Configures the trainer to use MaxText's loss function.

  This function creates a wrapper around MaxText's `loss_fn` to make it
  compatible with the Tunix trainer's expected loss function signature.

  Args:
    trainer: The PeftTrainer instance.
    mt_config: MaxText config.

  Returns:
    The trainer configured with the MaxText loss function.
  """

  def make_loss_func(is_train):
    def loss_func(
        model,
        inputs,
        inputs_position,
        inputs_segmentation,
        targets,
        targets_position,
        targets_segmentation,
    ):
      data = {
          "inputs": inputs,
          "inputs_position": inputs_position,
          "inputs_segmentation": inputs_segmentation,
          "targets": targets,
          "targets_position": targets_position,
          "targets_segmentation": targets_segmentation,
      }
      return loss_fn(model, mt_config, data, dropout_rng=None, params=None, is_train=is_train)

    return loss_func

  # Tunix PeftTrainer.with_loss_fn() defaults `eval_loss_fn` to the same callable
  # as `loss_fn`. We override `eval_loss_fn` with `is_train=False` so that evaluation:
  #   - Disables dropout to ensure deterministic eval loss / perplexity.
  #   - Excludes auxiliary Multi-Token Prediction (MTP) loss from the reported eval loss.
  #   - Prevents updating running sparsity statistics (`batch_stats`) during eval.
  trainer = trainer.with_loss_fn(make_loss_func(is_train=True), has_aux=True)
  trainer.eval_loss_fn = make_loss_func(is_train=False)
  return trainer


def configure_training_objective(trainer, mt_config):
  """Configures causal or target-aligned diffusion SFT."""
  if getattr(mt_config, "training_objective", "causal_lm") != "block_diffusion":
    return use_maxtext_loss_function(trainer, mt_config)
  max_logging.log("Configuring Tunix target-aligned block-diffusion SFT adapter.")
  return tunix_diffusion_sft.configure_diffusion_sft(
      trainer,
      maxtext_diffusion_sft.create_batch_adapter(mt_config),
      maxtext_diffusion_sft.create_target_aligned_logits_fn(mt_config),
  )


def _create_trainer(model, optimizer, tunix_config, mt_config):
  """Creates the trainer implementation required by the selected objective.

  Causal SFT uses ``MaxTextPeftTrainer`` so its MaxText loss can run through
  the explicit NNX split/merge train step above. Block-diffusion SFT instead
  uses Tunix's base ``PeftTrainer`` because ``configure_diffusion_sft`` installs
  a Tunix ``LossOutput`` with an unreduced weighted loss and denominator-aware
  gradient accumulation, which the MaxText-specific train step does not handle.
  """
  if getattr(mt_config, "training_objective", "causal_lm") == "block_diffusion":
    return peft_trainer.PeftTrainer(model, optimizer, tunix_config)
  logical_batch = getattr(mt_config, "logical_global_batch_size_to_train_on", None)
  batch_size = (
      logical_batch
      if isinstance(logical_batch, int) and not isinstance(logical_batch, bool)
      else (mt_config.global_batch_size_to_train_on or 0)
  )
  token_capacity = int(batch_size) * int(mt_config.max_target_length)
  return MaxTextPeftTrainer(
      model,
      optimizer,
      tunix_config,
      token_capacity=token_capacity if token_capacity > 0 else None,
  )


def validate_config(config):
  """Validates the configuration parameters for SFT training."""
  # isinstance(..., bool) avoids false positives on mock.Mock() / SimpleNamespace fixtures in unit tests.
  use_dp_sft = getattr(config, "use_dp_sft", False)
  if isinstance(use_dp_sft, bool) and use_dp_sft:
    raise NotImplementedError(
        "use_dp_sft=True is not yet wired into train_sft.py; refusing to fall back to non-private SFT training."
    )
  if config.optimizer_memory_host_offload:
    raise ValueError(
        "optimizer_memory_host_offload=True is not supported on the post-training "
        "SFT path because the underlying Tunix PeftTrainer does not support "
        "host offloading of the optimizer state."
    )
  if getattr(config, "training_objective", "causal_lm") == "block_diffusion":
    unsupported_auxiliary_losses = {
        name: value
        for name, value in (
            ("z_loss_multiplier", getattr(config, "z_loss_multiplier", 0.0)),
            ("load_balance_loss_weight", getattr(config, "load_balance_loss_weight", 0.0)),
            ("mtp_num_layers", getattr(config, "mtp_num_layers", 0)),
            ("indexer_loss_scaling_factor", getattr(config, "indexer_loss_scaling_factor", 0.0)),
        )
        if value != 0
    }
    if unsupported_auxiliary_losses:
      settings = ", ".join(f"{name}={value!r}" for name, value in unsupported_auxiliary_losses.items())
      raise ValueError(
          "Block-diffusion SFT currently supports only weighted cross-entropy; "
          f"set unsupported auxiliary-loss settings to zero: {settings}"
      )


def setup_trainer_state(mt_config, goodput_recorder=None):
  """Set up prerequisites for training loop."""
  validate_config(mt_config)

  with maybe_record_goodput(goodput_recorder, GoodputEvent.TPU_INIT):
    model, mesh = model_creation_utils.from_pretrained(mt_config)

  tunix_config = get_tunix_config(mt_config, mesh=mesh)

  with jax.set_mesh(mesh), logical_axis_rules(mt_config.logical_axis_rules):
    if mt_config.lora.enable_lora:
      model = lora_utils.apply_lora_to_model(model, mesh, mt_config)

    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(mt_config)
    # pass in model for muon
    optimizer = optimizers.get_optimizer(mt_config, learning_rate_schedule, model)

    if mt_config.gradient_clipping_threshold > 0:
      optimizer = optax.chain(
          optax.clip_by_global_norm(max_norm=mt_config.gradient_clipping_threshold),
          optimizer,
      )

    with maybe_record_goodput(goodput_recorder, GoodputEvent.TRAINING_PREPARATION):
      training_hooks = hooks.SFTTrainingHooks(mt_config, mesh, learning_rate_schedule, goodput_recorder)
      data_hooks = hooks.SFTDataHooks(mt_config, mesh, goodput_recorder)

      nnx.pop(model, nnx.Intermediate)
      if mt_config.lora.lora_restore_path:
        lora_utils.restore_lora_from_path(model, mt_config)
      trainer = _create_trainer(model, optimizer, tunix_config, mt_config)
      trainer.with_training_hooks(training_hooks)
      trainer.with_data_hooks(data_hooks)
      trainer = configure_training_objective(trainer, mt_config)

  return trainer, mesh


def train_model(mt_config, trainer, mesh):
  """Runs the SFT training loop in Tunix."""
  with jax.set_mesh(mesh), logical_axis_rules(mt_config.logical_axis_rules):
    is_block_diffusion = getattr(mt_config, "training_objective", "causal_lm") == "block_diffusion"
    records_internal_metrics = bool(getattr(mt_config, "record_internal_nn_metrics", False))
    enable_nnx_cache = mt_config.num_experts <= 1 and not (is_block_diffusion and records_internal_metrics)

    trainer.train(
        trainer.data_hooks.train_data_iterator,
        trainer.data_hooks.eval_data_iterator,
        cache_nnx_graph=enable_nnx_cache,
    )
  return trainer


def train(mt_config, goodput_recorder=None):
  """Main method for SFT training.

  Args:
    mt_config: MaxText config.
    goodput_recorder: An optional GoodputRecorder to record performance metrics.
  """
  trainer, mesh = setup_trainer_state(mt_config, goodput_recorder)
  _job_completed_gracefully = False
  try:
    trainer = train_model(mt_config, trainer, mesh)
    _job_completed_gracefully = True
  finally:
    if _job_completed_gracefully:
      record_goodput(goodput_recorder, RECORD_JOB_END_TIME)
  return trainer, mesh


def main(argv: Sequence[str]) -> None:
  """Main function to run SFT training.

  Args:
    argv: Command-line arguments.
  """
  pathwaysutils.initialize()
  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"

  mt_config = pyconfig.initialize_pydantic(argv)
  validate_config(mt_config)
  max_utils.print_system_information()

  goodput_recorder = create_goodput_recorder(mt_config)
  record_goodput(goodput_recorder, RECORD_JOB_START_TIME)
  with maybe_monitor_goodput(mt_config):
    train(mt_config, goodput_recorder)


if __name__ == "__main__":
  app.run(main)
