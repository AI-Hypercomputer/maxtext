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

"""Distillation Trainer for MaxText + Tunix.

This script implements the "Post-Pruning Recovery" distillation process: recovering model quality
via soft distillation from a Teacher model. It leverages the Tunix Distillation library
for the training loop and loss calculation, while using MaxText for efficient
TPU model execution and data loading.

Architecture Overview:
----------------------
1. **Dual Model Loading**: Uniquely, this script initializes two distinct MaxText models:
   - Student: The model being trained (can be pruned/smaller).
   - Teacher: The frozen reference model (usually larger or same size).

2. **Configuration Isolation**: To support different architectures (e.g., a pruned Student
   vs. a full Teacher), we use `pyconfig` to generate two separate configuration objects
   derived from the same base YAML but applied with different overrides.

3. **Tunix Integration**: We wrap the MaxText models in `TunixMaxTextAdapter` to expose
   a standard interface (call signature) that the Tunix `DistillationTrainer` expects.
"""

import functools
import inspect
import itertools
import json
import shlex
from typing import Any, Callable, Iterator, Sequence
from absl import app
from etils import epath
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from jax.interpreters import pxla
import jax.numpy as jnp
import numpy as np
import optax
import re
import os
import pathwaysutils
from orbax import checkpoint
from orbax.checkpoint import v1 as ocp_v1

# MaxText Imports
from maxtext.configs import pyconfig
from maxtext.input_pipeline import tokenizer
from maxtext.input_pipeline import input_pipeline_interface
from maxtext.layers import quantizations
from maxtext.layers.learn_to_init_layer import apply_lti_model_update
from maxtext.optimizers import optimizers
from maxtext.trainers.post_train.distillation import distillation_utils, lti_utils
from maxtext.trainers.post_train.hooks import GoodputTrainingHooks
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.common.goodput import (
    GoodputEvent,
    RECORD_JOB_END_TIME,
    RECORD_JOB_START_TIME,
    create_goodput_recorder,
    maybe_monitor_goodput,
    maybe_record_goodput,
    record_goodput,
)
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding

# Tunix Imports
from tunix.sft import peft_trainer
from tunix.sft import metrics_logger
from tunix.sft import profiler


# -----------------------------------------------------------------------------
# Distillation Optimizer with cosine decay and warmup
# -----------------------------------------------------------------------------


def get_distillation_optimizer(config, max_train_steps, model=None):
  """Creates a custom optimizer for distillation that enables Learning Rate logging.

  This function constructs an optax optimizer using standard MaxText settings but
  wraps it with `optax.inject_hyperparams`. This wrapper is strictly required
  by the Tunix `PeftTrainer` to log the learning rate to TensorBoard; without it,
  the trainer cannot find the LR in the optimizer state.

  Args:
    config: The HyperParameters object containing optimizer settings (e.g.,
        `learning_rate`, `adam_b1`, `opt_type`, `gradient_clipping_threshold`).
    max_train_steps: The total number of training steps, used to calculate
        the warmup and cosine decay schedule.
    model: The student model, whose UntrainableParam weights are frozen.

  Returns:
    An optax optimizer that:
    1. Uses the optimizer type specified in `config.opt_type` (AdamW, SGD, etc.).
    2. Follows the MaxText cosine decay schedule.
    3. Applies gradient clipping if configured.
    4. Exposes the learning rate as a hyperparameter in the state for logging.
  """
  # Check for unsupported Muon optimizer
  if config.opt_type == "muon":
    raise ValueError("Muon optimizer is not currently supported in distillation mode.")

  # 1. Define Schedule
  schedule = optax.schedules.warmup_cosine_decay_schedule(
      init_value=0.0,
      peak_value=config.learning_rate,
      warmup_steps=int(config.warmup_steps_fraction * max_train_steps),
      decay_steps=max_train_steps,
      end_value=config.learning_rate_final_fraction * config.learning_rate,
  )

  # inject_hyperparams reruns the factory inside jit, so read the model once here.
  frozen_paths = optimizers.untrainable_paths(model)

  # 2. Define Factory (Required for inject_hyperparams)
  def optimizer_factory(learning_rate):
    # Reuse MaxText's standard logic to create the base optimizer.
    # We pass 'learning_rate' (which is the injected schedule) directly.
    opt = optimizers.get_optimizer(config, learning_rate, model=None, frozen_paths=frozen_paths)

    # Apply Gradient Clipping
    if config.gradient_clipping_threshold > 0:
      opt = optax.chain(
          optax.clip_by_global_norm(max_norm=config.gradient_clipping_threshold),
          opt,
      )
    return opt

  # 3. Create Injectable Optimizer
  # This wraps the factory so 'learning_rate' sits at the top level of the state
  optimizer = optax.inject_hyperparams(optimizer_factory)(learning_rate=schedule)

  return optimizer


def create_forward_fn(config: pyconfig.HyperParameters) -> Callable[..., distillation_utils.DistillationForwardOutput]:
  """Creates a forward function closure that binds the specific model configuration.

  Args:
    config: The HyperParameters object for the specific model being wrapped.

  Returns:
    A callable `model_forward_fn` that matches the signature expected by the
    Tunix `LogitStrategy` and handles the MaxText-specific forward call.
  """

  def model_forward_fn(
      model, input_tokens, positions, attention_mask, decoder_segment_ids=None, cache=None, **kwargs
  ) -> distillation_utils.DistillationForwardOutput:
    """Forward pass wrapper adapted for raw MaxText models."""
    del attention_mask  # Unused
    del cache  # Unused
    logits = model(
        decoder_input_tokens=input_tokens,
        decoder_positions=positions,
        decoder_segment_ids=decoder_segment_ids,
        enable_dropout=config.enable_dropout,
        decoder_target_tokens=kwargs.get("decoder_target_tokens", None),
        decoder_target_mask=kwargs.get("decoder_target_mask", None),
    )
    out_projection_activations = None
    features_preselected = False
    if config.distill_beta > 0.0:
      if config.scan_layers:
        out_projection_activations = maxtext_utils.get_intermediate_value(model, "out_projection_activations", clear=True)
      else:
        # Unscanned decoders sow the block-boundary activations of distill_layer_indices (or all layers if unset).
        out_projection_activations = maxtext_utils.get_intermediate_value(model, "block_boundary_activations", clear=True)
        features_preselected = config.distill_layer_indices is not None

    # Always pop nnx.Intermediate nodes (e.g. MoE `moe_has_overflow`), also when the load-balance loss is
    # disabled: leftover intermediates mutate the graph inside a cached `nnx` transformation.
    intermediate_outputs = nnx.pop(model, nnx.Intermediate)
    moe_lb_loss = None
    if config.num_experts > 1 and config.load_balance_loss_weight > 0.0:
      total_moe_lb_losses = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, "moe_lb_loss")
      if total_moe_lb_losses:
        moe_lb_loss = jnp.mean(jnp.concatenate(total_moe_lb_losses))

    retval = distillation_utils.DistillationForwardOutput(
        logits=logits,
        out_projection_activations=out_projection_activations,
        moe_lb_loss=moe_lb_loss,
        features_preselected=features_preselected,
    )
    return retval

  return model_forward_fn


def _log_config_details(config: pyconfig.HyperParameters, label: str) -> None:
  """Logs detailed architecture configuration for verification.

  Args:
    config: The HyperParameters object to inspect.
    label: A string label (e.g., 'Student', 'Teacher') for the log output.
  """
  kv_heads = getattr(config, "num_kv_heads", config.num_query_heads)
  max_logging.log(f"--- {label} Configuration ---")
  max_logging.log(f"  Model Name:      {config.model_name}")
  max_logging.log(
      f"  Dimensions:      {config.num_decoder_layers} Layers, " f"{config.emb_dim} Emb Dim, {config.head_dim} Head Dim"
  )
  max_logging.log(f"  Attention Heads: {config.num_query_heads} Query, {kv_heads} KV")
  max_logging.log(f"  Vocab Size:      {config.vocab_size}")
  max_logging.log(f"  Checkpoint:      {config.load_parameters_path}")


class ModelBundle(nnx.Module):
  """Wrapper for teacher and student modules."""

  def __init__(self, teacher_model: nnx.Module | None, student_model: nnx.Module):
    self.teacher_model = teacher_model
    self.student_model = student_model
    self.training_step = nnx.Variable(jnp.zeros((), dtype=jnp.int32))

  def __call__(self, *args, **kwargs):
    raise NotImplementedError("Use `call_student` or `call_teacher` explicitly.")

  def call_student(self, *args, **kwargs):
    return self.student_model(*args, **kwargs)

  def call_teacher(self, *args, **kwargs):
    return jax.lax.stop_gradient(self.teacher_model(*args, **kwargs))  # pyrefly: ignore[not-callable]


class MaxTextDistillationTrainer(peft_trainer.PeftTrainer):
  """Custom Trainer to preserve MaxText fields and log Teacher metrics.

  This class overrides `_prepare_inputs` to ensure MaxText-specific fields
  (positions, segment_ids) are passed to the model.
  """

  def __init__(
      self,
      model,
      strategy: distillation_utils.DistillationStrategy,
      optimizer,
      training_config,
      student_config: pyconfig.HyperParameters,
      teacher_config: pyconfig.HyperParameters | None,
      is_offline: bool = False,
      student_freeze_param_filter: Callable[[Any], bool] | None = None,
      **kwargs,
  ):
    # We pass a dummy optimizer to the base PeftTrainer temporarily to prevent PeftTrainer from eagerly
    # allocating massive optimizer states for the entire ModelBundle (including the frozen teacher) before
    # redefining the trainer optimizer here.
    dummy_optimizer = optax.set_to_zero()
    super().__init__(model=model, optimizer=dummy_optimizer, training_config=training_config, **kwargs)

    self.strategy = strategy
    self.checkpoint_manager: distillation_utils.MaxTextCheckpointManager = None  # pyrefly: ignore[bad-assignment]
    # Mesh used to shard the optimizer state before jitting the train step (see `jit_train_and_eval_step`).
    self.maxtext_mesh: jax.sharding.Mesh | None = None
    # Donate the model buffers to the jitted train step (`distill_donate_model`, see `jit_train_and_eval_step`).
    self.donate_model = getattr(student_config, "distill_donate_model", False) is True
    # Skip `optax.global_norm(grads)` in the train step (`distill_skip_grad_norm`).
    self.skip_grad_norm = getattr(student_config, "distill_skip_grad_norm", False) is True
    # Optional KL soft stop (`distill_kl_early_stop_enable`): stops training by bounding `train_iterator`.
    self.kl_soft_stop: distillation_utils.KLSoftStopMonitor | None = None
    self.kl_soft_stop_output_dir: str | None = None
    self._kl_soft_stop_micro_kls: list[float] = []
    self._kl_soft_stop_micro_nlls: list[float] = []
    if student_config.distill_kl_early_stop_enable:
      self.kl_soft_stop = distillation_utils.KLSoftStopMonitor(
          window=student_config.distill_kl_early_stop_window,
          patience=student_config.distill_kl_early_stop_patience,
          rel_tol=student_config.distill_kl_early_stop_rel_tol,
          min_step=student_config.distill_kl_early_stop_min_step,
          metric=student_config.distill_kl_early_stop_metric,
      )
      if student_config.base_output_directory and student_config.run_name:
        self.kl_soft_stop_output_dir = os.path.join(student_config.base_output_directory, student_config.run_name)
    # The bounded training iterator, set by `_train_distill_impl`; the KL soft stop ends training through it.
    self.train_iterator: distillation_utils.MaxTextToTunixIterator | None = None

    # Per-step per-device TFLOPs (constants for the run): student fwd+bwd + teacher fwd-only.
    (
        self._tflops_combined,
        self._tflops_student,
        self._tflops_teacher,
    ) = distillation_utils.calculate_distillation_tflops_per_device(student_config, teacher_config, is_offline=is_offline)
    max_logging.log(
        f"Per-step per-device TFLOPs — combined: {self._tflops_combined:.2f}, "
        f"student (fwd+bwd): {self._tflops_student:.2f}, teacher (fwd-only): {self._tflops_teacher:.2f}"
    )

    # override optimizer to only use student_model.
    if training_config.gradient_accumulation_steps is not None and training_config.gradient_accumulation_steps > 1:
      optimizer = optax.MultiSteps(optimizer, training_config.gradient_accumulation_steps)

    base_wrt = nnx.LoRAParam if getattr(self, "_lora_enabled", False) else nnx.Param
    self._student_freeze_param_filter = student_freeze_param_filter
    if student_freeze_param_filter:

      def wrt_filter(path, x):
        if not isinstance(x, base_wrt):
          return False
        return not student_freeze_param_filter(path)

      self.wrt_filter = wrt_filter
    else:
      self.wrt_filter = base_wrt

    self.optimizer = nnx.Optimizer(model.student_model, optimizer, wrt=self.wrt_filter)

    # Detect if Tunix expects _train_step to return grad_norm by inspecting the source
    self._tunix_expects_grad_norm = False
    try:
      source = inspect.getsource(peft_trainer.PeftTrainer._train_step)
      self._tunix_expects_grad_norm = "grad_norm" in source
    except (TypeError, OSError):
      # Fallback if source code is unavailable
      pass

  @property
  def iter_steps(self) -> int:
    """Number of micro-steps already consumed by the restored/current training loop."""
    return self._iter_steps

  def _shard_optimizer(self, mesh: jax.sharding.Mesh) -> None:
    """Shards optimizer state and grads like Tunix, but also reshards multi-host arrays on device.

    Tunix's `place_array_on_target` refuses to re-place a non-fully-addressable array whose sharding differs from
    the annotated target (e.g. MoE expert state created as P(None, 'fsdp', None) vs the logical P('expert', ...)),
    which aborts multi-host runs. Such arrays are resharded with a per-call identity `jax.jit`, while addressable
    arrays delegate to Tunix's `place_array_on_target` (which safely places scalars on multi-host meshes).
    """
    if mesh.empty:
      return
    resharded: list[str] = []
    reshard_fns: dict[jax.sharding.NamedSharding, Callable[[jax.Array], jax.Array]] = {}

    def _shard(path, x: Any, p: jax.sharding.PartitionSpec | None) -> Any:
      """Places or reshards one optimizer/grad leaf onto `mesh` according to `p`."""
      if not isinstance(x, (jax.Array, np.ndarray)):
        return x
      target = peft_trainer.sharding_utils.get_sharding(x, mesh, jax.sharding.PartitionSpec() if p is None else p)
      if isinstance(x, jax.Array) and not x.is_fully_addressable:
        if x.sharding.is_equivalent_to(target, x.ndim):
          return x
        resharded.append(jax.tree_util.keystr(path))
        reshard_fn = reshard_fns.get(target)
        if reshard_fn is None:
          reshard_fn = jax.jit(lambda a: a, out_shardings=target)
          reshard_fns[target] = reshard_fn
        return reshard_fn(x)
      return peft_trainer.sharding_utils.place_array_on_target(x, target)

    # Treat None and optax.MaskedNode as leaves: nnx.get_partition_spec replaces MaskedNode inside a VariableState
    # with a PartitionSpec leaf, which otherwise causes a PyTree mismatch when optax.masked freezes params.
    def _is_leaf(x: Any) -> bool:
      return x is None or isinstance(x, optax.MaskedNode)

    optimizer_state = nnx.state(self.optimizer, nnx.optimizer.OptState)
    optimizer_pspecs = nnx.get_partition_spec(optimizer_state)
    nnx.update(
        self.optimizer,
        jax.tree_util.tree_map_with_path(_shard, optimizer_state, optimizer_pspecs, is_leaf=_is_leaf),
    )
    grad_pspecs = nnx.get_partition_spec(self.grad_accumulator.grads)
    self.grad_accumulator.grads = jax.tree_util.tree_map_with_path(
        _shard, self.grad_accumulator.grads, grad_pspecs, is_leaf=_is_leaf
    )
    denom = getattr(self.grad_accumulator, "denom", None)
    if denom is not None:
      denom[...] = _shard((), denom[...], jax.sharding.PartitionSpec())
    if resharded:
      max_logging.log(f"_shard_optimizer: resharded {len(resharded)} multi-host arrays on device, e.g. {resharded[:4]}")

  def jit_train_and_eval_step(self, skip_jit: bool = False, cache_nnx_graph: bool = False):
    """Returns (train_step, eval_step), jitted once with sharded optimizer state.

    Tunix shards the optimizer state on `pxla.thread_resources.env.physical_mesh`,
    which is empty under `jax.set_mesh(...)` (how MaxText activates its mesh), so
    the optimizer state is sharded onto `maxtext_mesh` here first.

    When `distill_donate_model=True`, the model buffers are donated to the
    train step together with the optimizer and gradient-accumulator buffers so
    updated student parameters reuse their HBM buffers. With
    `distill_donate_model=False` (the default) this defers to Tunix unchanged.
    """
    if not getattr(self, "donate_model", False):
      if (
          not skip_jit
          and self._jitted_train_step_fn is None  # pylint: disable=access-member-before-definition
          and self.maxtext_mesh is not None
      ):
        self._shard_optimizer(self.maxtext_mesh)
      return super().jit_train_and_eval_step(skip_jit=skip_jit, cache_nnx_graph=cache_nnx_graph)

    train_step = self.create_train_step_fn()
    eval_step = self.create_eval_step_fn()
    if skip_jit:
      return train_step, eval_step
    if self._jitted_train_step_fn is None:  # pylint: disable=access-member-before-definition
      mesh = self.maxtext_mesh or pxla.thread_resources.env.physical_mesh
      if mesh is not None and not mesh.empty:
        self._shard_optimizer(mesh)
      donate = ("model", "optimizer", "grad_accumulator")
      max_logging.log(f"jit_train_and_eval_step: donate_argnames={donate}")
      self._jitted_train_step_fn = nnx.jit(train_step, donate_argnames=donate)
      self._jitted_eval_step_fn = nnx.jit(eval_step)

      def maybe_cache_and_partial(f, *args):
        if cache_nnx_graph:
          return functools.partial(nnx.cached_partial(f, *args))
        return functools.partial(f, *args)

      self._jitted_train_step_fn = maybe_cache_and_partial(
          self._jitted_train_step_fn, self.model, self.optimizer, self.grad_accumulator
      )
      self._jitted_eval_step_fn = maybe_cache_and_partial(self._jitted_eval_step_fn, self.model)
    return self._jitted_train_step_fn, self._jitted_eval_step_fn

  def _train_step(
      self,
      model,
      optimizer,
      grad_accumulator,
      inputs,
      is_update_step=True,
      **kwargs,
  ):  # pyrefly: ignore[bad-override]
    """Overrides the main JIT block to natively handle ModelBundle module.

    Uses jax.value_and_grad with explicit split/merge to avoid nesting
    nnx.value_and_grad inside nnx.jit, which causes Flax NNX to assign
    conflicting outer_index values and raises:
      ValueError: The graph structure of a node added to cached_partial was
      mutated inside the transformation.
    """
    batch = self.gen_model_input_fn(inputs)
    student = model.student_model
    teacher = model.teacher_model
    current_step = model.training_step[...]

    # Run teacher inference outside of value_and_grad.
    # The teacher is frozen (stop_gradient), so its output is a constant
    # from the perspective of the student gradient computation.
    if "teacher_output" in batch:
      teacher_output = batch["teacher_output"]
    else:
      teacher_output = self.strategy.teacher_forward_fn(
          model=teacher,
          input_tokens=batch["input_tokens"],
          positions=batch["positions"],
          attention_mask=batch.get("attention_mask"),
          decoder_segment_ids=batch.get("decoder_segment_ids"),
          decoder_target_tokens=batch.get("targets", None),
          decoder_target_mask=batch.get("targets_segmentation", None),
          cache=None,
      )
    teacher_output = jax.tree.map(jax.lax.stop_gradient, teacher_output)

    # Split student into differentiable params, frozen params, and non-param state (e.g. RNG counters).
    # Keeping frozen params separate from the non-param rest means they are neither differentiated nor
    # returned as updated state, so they are not rewritten every step.
    # Capture graphdef outside of jax.value_and_grad for stable graph tracking.
    student_graphdef, diff_params, frozen_params, rest = nnx.split(student, self.wrt_filter, nnx.Param, ...)

    def loss_wrapper_pure(diff_params, frozen_params, rest):
      """Computes student forward loss and updated non-param state inside `value_and_grad`."""
      local_student = nnx.merge(student_graphdef, diff_params, frozen_params, rest, copy=True)
      student_output = self.strategy.student_forward_fn(
          model=local_student,
          input_tokens=batch["input_tokens"],
          positions=batch["positions"],
          attention_mask=batch.get("attention_mask"),
          decoder_segment_ids=batch.get("decoder_segment_ids"),
          decoder_target_tokens=batch.get("targets", None),
          decoder_target_mask=batch.get("targets_segmentation", None),
          cache=None,
      )
      labels = self.strategy.create_labels(batch["targets"], targets_segmentation=batch.get("targets_segmentation", None))
      # Offline GRPO inputs are only passed when present, so strategies without GRPO support keep working.
      grpo_kwargs = {k: batch[k] for k in ("old_logprobs", "advantages") if batch.get(k) is not None}
      loss, aux = self.strategy.compute_loss(student_output, teacher_output, labels, step=current_step, **grpo_kwargs)
      # Capture updated non-param state (e.g. RNG counters) from local_student.
      _, _, _, new_rest = nnx.split(local_student, self.wrt_filter, nnx.Param, ...)
      return loss, (aux, new_rest)

    grad_fn = jax.value_and_grad(loss_wrapper_pure, argnums=0, has_aux=True)
    (loss, (aux, new_rest)), grads = grad_fn(diff_params, frozen_params, rest)

    # Propagate updated non-param state back to student.
    nnx.update(student, new_rest)

    # Compute the gradient norm before the optimizer update so `grads` need not stay live after it.
    tunix_expects_grad_norm = getattr(self, "_tunix_expects_grad_norm", True)
    if not tunix_expects_grad_norm:
      grad_norm = None
    elif getattr(self, "skip_grad_norm", False):
      grad_norm = jnp.zeros((), dtype=jnp.float32)
    else:
      grad_norm = optax.global_norm(grads)

    optimizer.update(student, grads)

    model.training_step.set_value(current_step + 1)

    if tunix_expects_grad_norm:
      return loss, aux, grad_norm
    return loss, aux

  def _eval_step(self, model, inputs):
    """Evaluation only needs the student."""
    inputs = self.gen_model_input_fn(inputs)

    student_output = self.strategy.student_forward_fn(
        model=model.student_model,
        input_tokens=inputs["input_tokens"],
        positions=inputs["positions"],
        attention_mask=inputs.get("attention_mask"),
        decoder_segment_ids=inputs.get("decoder_segment_ids"),
        cache=None,
    )
    labels = self.strategy.create_labels(inputs["targets"], targets_segmentation=inputs.get("targets_segmentation", None))
    return self.strategy.compute_eval_loss(student_output, labels)

  def _log_metrics(self, loss, step=None, additional_metrics=None, **kwargs):
    """Adds per-device TFLOPs to the standard Tunix metrics.

    `step_time_delta` is consumed via **kwargs so this override works against
    older tunix versions whose base `_log_metrics` does not accept it.
    """
    super()._log_metrics(loss=loss, step=step, additional_metrics=additional_metrics, **kwargs)
    step_time_delta = kwargs.get("step_time_delta")

    tflops_metrics = {
        "perf/per_device_tflops": self._tflops_combined,
        "perf/per_device_tflops_student": self._tflops_student,
        "perf/per_device_tflops_teacher": self._tflops_teacher,
    }
    tflops_per_sec = None
    if step_time_delta is not None and step_time_delta > 0:
      tflops_per_sec = self._tflops_combined / step_time_delta
      tflops_metrics.update(
          {
              "perf/per_device_tflops_per_sec": tflops_per_sec,
              "perf/per_device_tflops_per_sec_student": self._tflops_student / step_time_delta,
              "perf/per_device_tflops_per_sec_teacher": self._tflops_teacher / step_time_delta,
          }
      )
    for name, value in tflops_metrics.items():
      self.metrics_logger.log(self.metrics_prefix, name, value, self._mode, step)  # pyrefly: ignore[missing-attribute]

    # Console summary — keep it tight; everything else is in TensorBoard.
    if tflops_per_sec is not None and self._mode == metrics_logger.Mode.TRAIN:
      max_logging.log(
          # pyrefly: ignore[unsupported-operation]
          f"step {step} | step_time={step_time_delta:.2f}s | "
          f"TFLOPs/s/device: {tflops_per_sec:.2f} "
          f"(student={self._tflops_student / step_time_delta:.2f}, "
          f"teacher={self._tflops_teacher / step_time_delta:.2f})"
      )

  def _prepare_inputs(
      self, input_data: distillation_utils.MaxTextTrainingInput
  ) -> distillation_utils.MaxTextTrainingInput:
    """Prepares inputs for the student model and runs the teacher model.

    This function generates the "Soft Targets" (logits) from the Teacher model
    that the Student will learn to mimic.

    Args:
      input_data: The batch of data from the iterator.

    Returns:
      A new MaxTextTrainingInput containing the Teacher's outputs (logits).
    """
    if hasattr(input_data, "microbatches"):
      input_data.microbatches = [self._prepare_inputs(mb) for mb in input_data.microbatches]
      return input_data

    # 3. Return extended object so fields are available for Student training step
    # pylint: disable=unexpected-keyword-arg
    return distillation_utils.MaxTextTrainingInput(
        input_tokens=input_data.input_tokens,
        input_mask=input_data.input_mask,
        positions=input_data.positions,
        decoder_segment_ids=input_data.decoder_segment_ids,
        targets=input_data.targets,
        targets_position=input_data.targets_position,
        targets_segmentation=input_data.targets_segmentation,
        top_k_logits=input_data.top_k_logits,
        top_k_indices=input_data.top_k_indices,
        old_logprobs=input_data.old_logprobs,
        advantages=input_data.advantages,
    )

  def _post_process_train_step(self, aux: dict[str, tuple[jax.Array, jax.Array]]) -> None:
    """Buffers (sum, count) metrics from the strategy for token-weighted logging.

    `compute_loss` returns each metric as a (sum, count) pair. We store the pair
    in the metrics buffer and use `weighted_mean` as the aggregator so the final
    logged value is `sum(sums) / sum(counts)` — unbiased across hosts and across
    logging windows even when valid-token counts vary per step.
    """
    if self._buffered_train_metrics is None:
      return

    for name, value in aux.items():
      if name not in self._buffered_train_metrics.additional_metrics:
        self._buffered_train_metrics.additional_metrics[name] = (
            [],
            distillation_utils.weighted_mean,
        )

      self._buffered_train_metrics.additional_metrics[name][0].append(value)

    # Compact per-step summary: only the metrics that change run-to-run, and
    # only those that are nonzero (so MoE / feature-distill terms hide when off).
    # `aux` values are (sum, count) tuples; reduce to scalar via sum/count.
    def _scalar(v):
      s, c = v
      c = float(c)
      return float(s) / c if c > 0 else 0.0

    headline_keys = (
        distillation_utils.METRIC_TOTAL_LOSS,
        distillation_utils.METRIC_HARD_LOSS,
        distillation_utils.METRIC_SOFT_LOSS,
        distillation_utils.METRIC_KL_DIV_T1,
        distillation_utils.METRIC_STUDENT_PERPLEXITY,
        distillation_utils.METRIC_TEACHER_PERPLEXITY,
    )
    optional_keys = (
        distillation_utils.METRIC_OUT_PROJ_FEATURE_LOSS,
        distillation_utils.METRIC_MOE_LB_LOSS,
        distillation_utils.METRIC_TEACHER_MOE_LB_LOSS,
    )
    # Logged whenever present (even if zero) so logs show the term is active.
    present_keys = (distillation_utils.METRIC_GRPO_POLICY_LOSS,)
    parts = []
    scalar_cache: dict[str, float] = {}
    for k in headline_keys:
      if k in aux:
        scalar_cache[k] = _scalar(aux[k])
        parts.append(f"{k.split('/', 1)[1]}={scalar_cache[k]:.4g}")
    for k in optional_keys:
      if k in aux:
        v = _scalar(aux[k])
        if v != 0:
          parts.append(f"{k.split('/', 1)[1]}={v:.4g}")
    for k in present_keys:
      if k in aux:
        parts.append(f"{k.split('/', 1)[1]}={_scalar(aux[k]):.4g}")
    if parts:
      max_logging.log("Distillation metrics | " + " ".join(parts))

    if self.kl_soft_stop is not None:
      self._update_kl_soft_stop(aux, lambda key: scalar_cache[key] if key in scalar_cache else _scalar(aux[key]))

  def _update_kl_soft_stop(self, aux: dict[str, tuple[jax.Array, jax.Array]], get_scalar: Callable[[str], float]) -> None:
    """Feeds the KL soft-stop monitor once per optimizer step and stops the training iterator when it fires.

    Averages micro-step metrics across `gradient_accumulation_steps` so every micro-batch contributes equally.
    Assumes `aux` metrics are replicated identically across multi-host processes so all hosts stop together.
    """
    monitor = self.kl_soft_stop
    if monitor is None or distillation_utils.METRIC_KL_DIV_T1 not in aux:
      return
    grad_accum_steps = self.config.get_with_default("gradient_accumulation_steps", 1)
    # Fall back to 1.0 when teacher loss is absent so norm_kl degrades to raw_kl.
    teacher_nll = (
        get_scalar(distillation_utils.METRIC_TEACHER_LOSS) if distillation_utils.METRIC_TEACHER_LOSS in aux else 1.0
    )
    self._kl_soft_stop_micro_kls.append(get_scalar(distillation_utils.METRIC_KL_DIV_T1))
    self._kl_soft_stop_micro_nlls.append(teacher_nll)
    if self._iter_steps % grad_accum_steps != 0:
      return
    step = self._iter_steps // grad_accum_steps
    mean_step_kl = sum(self._kl_soft_stop_micro_kls) / len(self._kl_soft_stop_micro_kls)
    mean_step_nll = sum(self._kl_soft_stop_micro_nlls) / len(self._kl_soft_stop_micro_nlls)
    self._kl_soft_stop_micro_kls.clear()
    self._kl_soft_stop_micro_nlls.clear()
    record = monitor.update(step, mean_step_kl, mean_step_nll)
    if record is None:
      return
    best_ind = record["best_indicator"]
    best_str = f"{best_ind:.4f}" if best_ind is not None else "nan"
    max_logging.log(
        f"KL soft stop | step={step} mean_kl={record['mean_kl']:.4f} teacher_nll={record['teacher_nll']:.4f} "
        f"norm_kl={record['norm_kl']:.4f} {monitor.metric}: best={best_str}@{record['best_step']} "
        f"rel_improvement={record['rel_improvement']:+.2%} (tol={monitor.rel_tol:.2%}) "
        f"bad_windows={record['bad_windows']}/{monitor.patience} status={record['status']}"
    )
    self._write_kl_soft_stop_record(record)
    if monitor.should_stop and self.train_iterator is not None:
      max_logging.log(f"KL soft stop: KL stopped improving; ending training after step {step}.")
      self.train_iterator.stop_after_yielded()

  def _write_kl_soft_stop_record(self, record: dict[str, Any]) -> None:
    """Appends a KL soft-stop window record to `kl_soft_stop_history.jsonl` in the run output directory."""
    if self.kl_soft_stop_output_dir is None or jax.process_index() != 0:
      return
    try:
      out_dir = epath.Path(self.kl_soft_stop_output_dir)
      out_dir.mkdir(parents=True, exist_ok=True)
      history = out_dir / "kl_soft_stop_history.jsonl"
      # Read-modify-write because GCS/epath does not support in-place append.
      previous = history.read_text() if history.exists() else ""
      history.write_text(previous + json.dumps(record) + "\n")
    except Exception as e:  # pylint: disable=broad-exception-caught
      max_logging.log(f"Warning: could not write KL soft-stop history: {e}")

  def setup_checkpoint_manager_and_restore(self, raw_train_iter, config):
    """Configures the trainer's CheckpointManager and restores states.

    This function unconditionally replaces the default CheckpointManager with
    MaxTextCheckpointManager. This ensures consistent API availability (like
    wait_until_finished) and enables Grain checkpointing if the iterator supports it.

    Args:
      raw_train_iter: The input pipeline iterator.
      config: The MaxText HyperParameters.

    Returns:
      The iterator to use for training (restored or original).
    """
    is_grain_dataset = config.dataset_type == "grain"
    has_save_method = hasattr(raw_train_iter, "save")
    enable_checkpointing = raw_train_iter is not None and (is_grain_dataset or has_save_method)

    iterator_to_manage = raw_train_iter if enable_checkpointing else None

    if enable_checkpointing:
      max_logging.log("Input Pipeline Checkpointing: ENABLED")
      max_logging.log(f"Details: dataset_type='{config.dataset_type}', has_save={has_save_method}")
    else:
      max_logging.log("Input Pipeline Checkpointing: DISABLED")
      if raw_train_iter is None:
        max_logging.log("Reason: train_iter is None")
      else:
        max_logging.log(
            f"Reason: Iterator '{type(raw_train_iter).__name__}' is not recognized as Grain "
            f"(dataset_type='{config.dataset_type}', has_save={has_save_method})"
        )

    # 1. Ensure clean resource release of the base class's manager
    cm = self.checkpoint_manager
    if cm is not None:
      cm.close()

    # 2. Assign the specialized manager
    self.checkpoint_manager = distillation_utils.MaxTextCheckpointManager(
        raw_iterator=iterator_to_manage,
        root_directory=config.checkpoint_dir if config.enable_checkpointing else None,
        student_config=config,  # Pass the config here
        options=self.config.checkpointing_options,  # pyrefly: ignore[bad-argument-type]
        trainable_param_filter=getattr(self, "wrt_filter", None),
    )

    # 3. Restore Model & Optimizer State correctly via MaxTextCheckpointManager.
    # Detach any student Variables aliased to the teacher before an in-place checkpoint restore so
    # restoring a full student checkpoint cannot mutate the frozen teacher, then re-share afterwards.
    teacher_model = getattr(self.model, "teacher_model", None)
    student_model = getattr(self.model, "student_model", None)
    re_share_after_restore = (
        teacher_model is not None
        and student_model is not None
        and getattr(config, "distill_share_frozen_teacher_weights", False)
        and not getattr(config, "distill_save_trainable_params_only", False)
        and self.checkpoint_manager.latest_step() is not None
    )
    if re_share_after_restore:
      lti_utils.detach_shared_params(student_model, teacher_model)
    # Accessing protected variables of the base class IS allowed inside the subclass!
    self._train_steps, self._restored_custom_metadata = self.checkpoint_manager.maybe_restore(
        self.model,
        self.optimizer,
        restore_only_lora_params=getattr(self, "_lora_enabled", False),
    )
    freeze_filter = getattr(self, "_student_freeze_param_filter", None)
    if re_share_after_restore and freeze_filter is not None:
      lti_utils.share_frozen_params(student_model, teacher_model, freeze_filter)
    grad_accum_steps = self.config.get_with_default("gradient_accumulation_steps", 1)
    self._iter_steps = self._train_steps * grad_accum_steps

    # Without a restored optimizer state (e.g. `distill_skip_optimizer_checkpoint`), the optimizer step
    # counters restart at 0, which would restart the learning-rate schedule.
    if self._train_steps > 0 and not self.checkpoint_manager.restored_optimizer_state:
      _set_optimizer_step_counters(self.optimizer, self._train_steps, grad_accum_steps=grad_accum_steps)

    # 4. Restore input state (if applicable)
    if enable_checkpointing:
      restored_iter = self.checkpoint_manager.restore_iterator()
      if restored_iter is not None:
        max_logging.log("Restored input pipeline state to match model step.")
        return restored_iter

    # The input pipeline state is not checkpointed: skip the batches consumed before the checkpoint instead of
    # replaying them.
    if self._iter_steps > 0 and raw_train_iter is not None:
      next(itertools.islice(raw_train_iter, self._iter_steps, self._iter_steps), None)
      max_logging.log(f"Skipped {self._iter_steps} input batches consumed before the restored checkpoint.")

    return raw_train_iter


def _set_scalar_opt_var(var: Any, value: int) -> int:
  """Sets a scalar integer `nnx.Variable` in place to `value`, preserving sharding. Returns 1 if set."""
  if not isinstance(var, nnx.Variable):
    return 0
  raw = var.get_value()
  if not (hasattr(raw, "ndim") and raw.ndim == 0 and jnp.issubdtype(raw.dtype, jnp.integer)):
    return 0
  leaf_sharding = getattr(raw, "sharding", None)
  if leaf_sharding is not None and not getattr(leaf_sharding, "is_fully_addressable", True):
    updated = jax.jit(lambda v=value, dt=raw.dtype: jnp.asarray(v, dtype=dt), out_shardings=leaf_sharding)()
  else:
    updated = jax.device_put(jnp.asarray(value, dtype=raw.dtype), leaf_sharding)
  var.set_value(updated)
  return 1


def _set_optimizer_step_counters(optimizer: nnx.Optimizer, train_steps: int, grad_accum_steps: int = 1) -> None:
  """Sets trainer, accumulation, and schedule step counters as if `train_steps` updates had been applied.

  Used when resuming from a checkpoint without optimizer state so step-dependent schedules (e.g. learning rate)
  continue instead of restarting, while leaving moment and rolling-stat counters (such as
  `optax.ScaleByAdamState.count` and `skip_step_on_spikes["count"]`) at 0 so Adam bias correction and spike-skip
  warmup stay consistent with zero-initialized buffers.
  """
  num_set = _set_scalar_opt_var(optimizer.step, train_steps * grad_accum_steps)

  def _walk(node: Any, *, in_schedule_state: bool = False) -> None:
    nonlocal num_set
    if isinstance(node, optax.MultiStepsState):
      num_set += _set_scalar_opt_var(node.gradient_step, train_steps)
      num_set += _set_scalar_opt_var(node.mini_step, 0)
      _walk(node.inner_opt_state, in_schedule_state=False)
      return
    if isinstance(node, optax.InjectStatefulHyperparamsState):
      num_set += _set_scalar_opt_var(node.count, train_steps)
      _walk(node.hyperparams_states, in_schedule_state=True)
      _walk(node.inner_state, in_schedule_state=False)
      return
    if isinstance(node, optax.InjectHyperparamsState):
      num_set += _set_scalar_opt_var(node.count, train_steps)
      _walk(node.inner_state, in_schedule_state=False)
      return
    if isinstance(node, optax.ScaleByScheduleState):
      num_set += _set_scalar_opt_var(node.count, train_steps)
      return
    if in_schedule_state and isinstance(node, tuple) and hasattr(node, "_fields") and "count" in node._fields:
      num_set += _set_scalar_opt_var(getattr(node, "count"), train_steps)
      return
    if isinstance(node, dict):
      for v in node.values():
        _walk(v, in_schedule_state=in_schedule_state)
    elif isinstance(node, (tuple, list)):
      for v in node:
        _walk(v, in_schedule_state=in_schedule_state)

  _walk(optimizer.opt_state)
  max_logging.log(f"Optimizer state was not restored: set {num_set} optimizer step counters for step {train_steps}.")


# -----------------------------------------------------------------------------
# Offline GRPO
# -----------------------------------------------------------------------------


def _shard_row_bounds(dim_slice: Any, dim_size: int) -> tuple[int, int]:
  """Returns `(start, stop)` row bounds for a shard index entry along axis 0."""
  if isinstance(dim_slice, slice):
    start, stop, _ = dim_slice.indices(dim_size)
    return start, stop
  idx = int(dim_slice)
  return idx, idx + 1


def _local_row_offsets(indices: Sequence[tuple[Any, ...]], global_batch: int) -> tuple[dict[tuple[int, int], int], int]:
  """Maps sorted unique global axis-0 shard ranges to contiguous local host row offsets."""
  unique_ranges = sorted({_shard_row_bounds(idx[0], global_batch) for idx in indices})
  offsets: dict[tuple[int, int], int] = {}
  local_batch = 0
  for rng in unique_ranges:
    offsets[rng] = local_batch
    local_batch += rng[1] - rng[0]
  return offsets, local_batch


def _addressable_to_host(arr: Any) -> np.ndarray:
  """Copies a batch array (or this process's deduplicated addressable slice of a multi-host array) to host numpy."""
  if getattr(arr, "is_fully_addressable", True):
    return np.asarray(jax.device_get(arr))
  unique_shards = {s.index: np.asarray(s.data) for s in arr.addressable_shards}
  row_offsets, local_batch = _local_row_offsets(list(unique_shards.keys()), arr.shape[0])
  first_data = next(iter(unique_shards.values()))
  host_arr = np.empty((local_batch,) + tuple(arr.shape[1:]), dtype=first_data.dtype)
  for idx, data in unique_shards.items():
    row_start, row_stop = _shard_row_bounds(idx[0], arr.shape[0])
    local_start = row_offsets[(row_start, row_stop)]
    local_idx = (slice(local_start, local_start + (row_stop - row_start)), *idx[1:])
    host_arr[local_idx] = data
  return host_arr


def _host_to_global(
    local_arr: np.ndarray,
    global_shape: tuple[int, ...],
    arr_sharding: jax.sharding.Sharding | None,
) -> jax.Array:
  """Places a host batch array back onto devices, forming a global `jax.Array` when `arr_sharding` is multi-host."""
  if arr_sharding is None or arr_sharding.is_fully_addressable:
    return jax.device_put(local_arr, arr_sharding)
  indices_map = arr_sharding.addressable_devices_indices_map(global_shape)
  device_indices: list[tuple[Any, tuple[Any, ...]]] = []
  for device, idx in indices_map.items():
    if idx is None:
      raise ValueError(f"Expected non-None shard index for device {device} with global_shape={global_shape}.")
    device_indices.append((device, idx))
  row_offsets, _ = _local_row_offsets([idx for _, idx in device_indices], global_shape[0])
  shards = []
  for device, idx in device_indices:
    row_start, row_stop = _shard_row_bounds(idx[0], global_shape[0])
    local_start = row_offsets[(row_start, row_stop)]
    local_idx = (slice(local_start, local_start + (row_stop - row_start)), *idx[1:])
    shards.append(jax.device_put(local_arr[local_idx], device))
  return jax.make_array_from_single_device_arrays(global_shape, arr_sharding, shards)


def _contiguous_host_offset(num_items: int, num_hosts: int, host_idx: int, *, drop_remainder: bool = False) -> int:
  """Returns the starting item index for `host_idx` under contiguous host sharding."""
  base = num_items // num_hosts
  if drop_remainder:
    return host_idx * base
  return host_idx * base + min(host_idx, num_items % num_hosts)


def _host_advantage_indices(
    raw_train_iter: Any,
    num_advantages: int,
    batch_idx: int,
    global_batch: int,
    local_batch: int,
    config: Any = None,
) -> np.ndarray:
  """Returns the indices into `advantages` for this process's `local_batch` slice of batch `batch_idx`.

  Multi-host offline GRPO supports single-shard HF datasets (round-robin row sharding via `split_dataset_by_node`),
  HF datasets with `num_shards == num_hosts` (even-split contiguous shards), single-source `arrayrecord` Grain
  datasets (both default and elastic `packing=False` iterators shard round-robin across hosts), and `olmo_grain`
  (`ShardOptions(drop_remainder=True)`). Unsupported multi-host pipelines raise `ValueError`.
  """
  if local_batch <= 0 or global_batch % local_batch != 0:
    raise ValueError(
        f"Offline GRPO requires global_batch ({global_batch}) to be divisible by local_batch ({local_batch})."
    )
  num_hosts = global_batch // local_batch
  if num_hosts <= 1:
    return batch_idx * global_batch + np.arange(global_batch)
  data_source = getattr(getattr(raw_train_iter, "dataloader", None), "_data_source", None)
  host_idx = getattr(data_source, "dataloading_host_index", None)
  if host_idx is None:
    host_idx = jax.process_index()
  hf_ds = getattr(data_source, "dataset", None)
  if hf_ds is not None:
    orig_shards = getattr(hf_ds, "num_shards", getattr(hf_ds, "n_shards", None))
    if orig_shards == 1:
      return batch_idx * global_batch + np.arange(local_batch) * num_hosts + host_idx
    if orig_shards == num_hosts:
      host_offset = _contiguous_host_offset(num_advantages, num_hosts, host_idx, drop_remainder=False)
      return host_offset + batch_idx * local_batch + np.arange(local_batch)
    raise ValueError(
        f"Multi-host offline GRPO requires an HF dataset with 1 or num_hosts ({num_hosts}) shards so per-sequence "
        f"advantages align deterministically across hosts; got {orig_shards} shards."
    )
  dataset_type = getattr(config, "dataset_type", None)
  if dataset_type == "olmo_grain":
    host_offset = _contiguous_host_offset(num_advantages, num_hosts, host_idx, drop_remainder=True)
    return host_offset + batch_idx * local_batch + np.arange(local_batch)
  if dataset_type == "grain":
    grain_file_type = getattr(config, "grain_file_type", "arrayrecord")
    if grain_file_type != "arrayrecord":
      raise ValueError(
          f"Multi-host offline GRPO with dataset_type='grain' only supports grain_file_type='arrayrecord' "
          f"(got {grain_file_type!r}); file-sharded pipelines do not align rows round-robin across hosts."
      )
    is_mixture = bool(getattr(config, "grain_train_mixture_config_path", "")) or ";" in (
        getattr(config, "grain_train_files", "") or ""
    )
    if is_mixture:
      raise ValueError(
          "Multi-host offline GRPO does not support Grain dataset mixtures; use a single arrayrecord dataset."
      )
    if bool(getattr(config, "grain_use_elastic_iterator", False)) and bool(
        getattr(config, "grain_elastic_num_shards", 0)
    ):
      raise ValueError(
          "Multi-host offline GRPO with grain_use_elastic_iterator=True requires grain_elastic_num_shards=0 "
          "so ElasticIterator shards rows round-robin across hosts."
      )
    # With packing=False, both default and elastic single-source ArrayRecord Grain iterators shard round-robin.
    return batch_idx * global_batch + np.arange(local_batch) * num_hosts + host_idx
  raise ValueError(
      f"Multi-host offline GRPO does not support dataset_type={dataset_type!r}; supported multi-host dataset types "
      "are 'hf', 'olmo_grain', and single-source arrayrecord 'grain'."
  )


class _OfflineGRPOReplayIterator:
  """Host-cached replay iterator for offline GRPO with zero-transfer resume fast-forwarding."""

  def __init__(
      self,
      cached_batches: list[dict[str, np.ndarray]],
      global_shapes: dict[str, tuple[int, ...]],
      shardings: dict[str, jax.sharding.Sharding],
      shuffle_seed: int,
  ):
    self._cached_batches = cached_batches
    self._global_shapes = global_shapes
    self._shardings = shardings
    self._token_sharding = shardings.get("targets")
    self._token_global_batch = global_shapes["targets"][0]
    self._rng = np.random.default_rng(shuffle_seed)
    self._epoch = 0
    self._order = np.arange(len(cached_batches))
    self._pos = 0

  def fast_forward(self, steps: int) -> None:
    """Advances the replay position by `steps` micro-steps on host without transferring arrays to devices."""
    if steps <= 0:
      return
    num_cached = len(self._cached_batches)
    target_total = self._epoch * num_cached + self._pos + steps
    target_epoch, target_pos = divmod(target_total, num_cached)
    while self._epoch < target_epoch:
      self._epoch += 1
      self._order = self._rng.permutation(num_cached)
    self._pos = target_pos

  def __iter__(self) -> "_OfflineGRPOReplayIterator":
    return self

  def __next__(self) -> dict[str, jax.Array]:
    num_cached = len(self._cached_batches)
    if self._pos >= num_cached:
      self._epoch += 1
      self._order = self._rng.permutation(num_cached)
      self._pos = 0
    batch_idx = int(self._order[self._pos])
    self._pos += 1
    return {
        k: _host_to_global(
            v,
            self._global_shapes.get(k, (self._token_global_batch,) + v.shape[1:]),
            self._shardings.get(k, self._token_sharding),
        )
        for k, v in self._cached_batches[batch_idx].items()
    }


def _offline_grpo_batches(
    config: pyconfig.HyperParameters,
    strategy: distillation_utils.CombinedDistillationStrategy,
    student_model: nnx.Module,
    raw_train_iter: Iterator[dict[str, Any]],
) -> _OfflineGRPOReplayIterator:
  """Caches offline GRPO batches with step-0 student log-probs and per-sequence advantages.

  `distill_offline_grpo_advantages_path` is a `.npy` vector with one advantage per training sequence, in input
  pipeline order (e.g. reward minus the group mean). `len(advantages) // yielded_global_batch` batches are read from
  `raw_train_iter` (using the yielded batch's leading dimension so micro-batched Tunix gradient accumulation stays
  aligned) and the current (initial) student's log-probs of their targets are stored as `old_logprobs`. The returned
  iterator cycles through the cached batches indefinitely (in order for the first epoch, then reshuffled each epoch);
  training length is still bounded by `steps`.
  """
  with epath.Path(config.distill_offline_grpo_advantages_path).open("rb") as f:
    advantages = np.load(f, allow_pickle=False).astype(np.float32)
  if advantages.ndim != 1 or advantages.size == 0:
    raise ValueError(
        f"distill_offline_grpo_advantages_path must hold a non-empty 1-D vector, got shape {advantages.shape}."
    )
  forward_fn = strategy.student_forward_fn

  @nnx.jit
  def _old_logprobs(model, batch):
    input_mask = batch["inputs_segmentation"] != 0 if "inputs_segmentation" in batch else None
    output = forward_fn(
        model=model,
        input_tokens=batch["inputs"],
        positions=batch["inputs_position"],
        attention_mask=input_mask,
        decoder_segment_ids=batch.get("inputs_segmentation"),
        decoder_target_tokens=batch["targets"],
        decoder_target_mask=batch.get("targets_segmentation"),
        cache=None,
    )
    logprobs = strategy.target_logprobs(output, jnp.maximum(batch["targets"], 0).astype(jnp.int32))
    target_sharding = getattr(batch["targets"], "sharding", None)
    if isinstance(target_sharding, jax.sharding.NamedSharding):
      logprobs = jax.lax.with_sharding_constraint(logprobs, target_sharding)
    return logprobs

  student_model.eval()
  cached_batches = []
  shardings: dict[str, jax.sharding.Sharding] = {}
  global_shapes: dict[str, tuple[int, ...]] = {}
  try:
    try:
      first_batch = next(raw_train_iter)
    except StopIteration as e:
      cfg_batch = max(int(getattr(config, "global_batch_size_to_load", 1) or 1), 1)
      raise ValueError(
          f"Offline GRPO input iterator exhausted after 0 of {len(advantages) // cfg_batch} batches "
          f"(len(advantages)={len(advantages)}, global_batch_size_to_load={cfg_batch})."
      ) from e
    global_batch = int(first_batch["targets"].shape[0])
    if global_batch <= 0 or len(advantages) < global_batch:
      raise ValueError(
          f"distill_offline_grpo_advantages_path must hold a 1-D vector with at least one yielded batch "
          f"({global_batch}) of advantages, got shape {advantages.shape}."
      )
    num_batches = len(advantages) // global_batch
    max_logging.log(
        f"Offline GRPO: computing step-0 student log-probs for {num_batches} batches (global_batch={global_batch})..."
    )
    for i in range(num_batches):
      if i == 0:
        batch = first_batch
      else:
        try:
          batch = next(raw_train_iter)
        except StopIteration as e:
          raise ValueError(
              f"Offline GRPO input iterator exhausted after {i} of {num_batches} batches "
              f"(len(advantages)={len(advantages)}, global_batch={global_batch})."
          ) from e
        if int(batch["targets"].shape[0]) != global_batch:
          raise ValueError(
              f"Offline GRPO expected consistent batch size {global_batch}, got {batch['targets'].shape[0]} at batch {i}."
          )
      shardings = {k: v.sharding for k, v in batch.items() if hasattr(v, "sharding") and v.sharding is not None}
      global_shapes = {k: tuple(v.shape) for k, v in batch.items()}
      host_batch = {k: _addressable_to_host(v) for k, v in batch.items()}
      host_batch["old_logprobs"] = _addressable_to_host(_old_logprobs(student_model, batch)).astype(np.float32)
      local_batch, seq_len = host_batch["old_logprobs"].shape
      adv_idx = _host_advantage_indices(raw_train_iter, len(advantages), i, global_batch, local_batch, config=config)
      host_batch["advantages"] = np.repeat(advantages[adv_idx, None], seq_len, axis=1)
      cached_batches.append(host_batch)
  finally:
    student_model.train()
  max_logging.log(f"Offline GRPO: cached {len(cached_batches)} batches.")
  return _OfflineGRPOReplayIterator(cached_batches, global_shapes, shardings, config.data_shuffle_seed)


# -----------------------------------------------------------------------------
# Model Loading
# -----------------------------------------------------------------------------
def get_maxtext_model(config: pyconfig.HyperParameters, mesh: jax.sharding.Mesh) -> nnx.Module:
  """Loads a MaxText model.

  Args:
    config: The configuration object for this specific model (Student or Teacher).
    mesh: The global device mesh for sharding weights.

  Returns:
    The loaded MaxText model.
  """
  max_logging.log(f"Initializing model: {config.model_name}...")
  model = model_creation_utils.from_pretrained(config, mesh=mesh)
  return model


# -----------------------------------------------------------------------------
# Main Training Loop
# -----------------------------------------------------------------------------


_UNSUPPORTED_TEACHER_OFFLOAD_DECODER_BLOCKS = frozenset(
    {
        "gemma4_small",
        "gpt3",
        "kimi_linear",
        "deepseek41",
        "deepseek4",
        "ming",
        "hy4",
        "muse_spark",
    }
)
_SCANNED_BLOCK_FIXED_CYCLE_LENGTHS = {
    "gemma3": 6,
    "gemma4": 6,
}


def _validate_teacher_offload_layout(teacher_config) -> None:
  """Validates that the teacher model layout supports `distill_offload_unshared_teacher_params`."""
  use_m3_model = getattr(teacher_config, "use_m3_model", False)
  if isinstance(use_m3_model, bool) and use_m3_model:
    raise ValueError("distill_offload_unshared_teacher_params is not supported with use_m3_model=True.")
  using_pp = getattr(teacher_config, "using_pipeline_parallelism", False)
  if isinstance(using_pp, bool) and using_pp:
    raise ValueError("distill_offload_unshared_teacher_params is not supported with using_pipeline_parallelism=True.")
  engram_layers = getattr(teacher_config, "engram_layers", None)
  if isinstance(engram_layers, (list, tuple, set, frozenset)) and engram_layers:
    raise ValueError("distill_offload_unshared_teacher_params is not supported when teacher engram_layers is set.")
  mtp_num_layers = getattr(teacher_config, "mtp_num_layers", 0)
  if isinstance(mtp_num_layers, int) and not isinstance(mtp_num_layers, bool) and mtp_num_layers > 0:
    raise ValueError(
        "distill_offload_unshared_teacher_params is not supported when teacher mtp_num_layers > 0 "
        f"(got mtp_num_layers={mtp_num_layers})."
    )
  decoder_block = getattr(teacher_config, "decoder_block", None)
  decoder_block_val = getattr(decoder_block, "value", decoder_block)
  if isinstance(decoder_block_val, str) and decoder_block_val in _UNSUPPORTED_TEACHER_OFFLOAD_DECODER_BLOCKS:
    raise ValueError(
        f"distill_offload_unshared_teacher_params is not supported for {decoder_block_val!r} teachers "
        "(forward paths do not stage all offloaded parameters back to device)."
    )
  scan_layers = getattr(teacher_config, "scan_layers", False)
  if not (isinstance(scan_layers, bool) and scan_layers):
    return
  use_batch_split_schedule = getattr(teacher_config, "use_batch_split_schedule", False)
  if isinstance(use_batch_split_schedule, bool) and use_batch_split_schedule:
    raise ValueError(
        "distill_offload_unshared_teacher_params is not supported with scan_layers=True and "
        "use_batch_split_schedule=True (batch-split scan bypasses host-offload staging)."
    )
  param_scan_axis = getattr(teacher_config, "param_scan_axis", 0)
  if isinstance(param_scan_axis, int) and param_scan_axis != 0:
    raise ValueError(
        "distill_offload_unshared_teacher_params with scan_layers=True requires param_scan_axis=0 "
        f"(got param_scan_axis={param_scan_axis})."
    )
  cycle_len = _SCANNED_BLOCK_FIXED_CYCLE_LENGTHS.get(decoder_block_val) if isinstance(decoder_block_val, str) else None
  if cycle_len is None and decoder_block_val in ("qwen3_next", "qwen3_5"):
    cycle_len = getattr(teacher_config, "inhomogeneous_layer_cycle_interval", None)
  num_layers = getattr(teacher_config, "num_decoder_layers", None)
  if (
      isinstance(cycle_len, int)
      and cycle_len > 0
      and isinstance(num_layers, int)
      and num_layers > 0
      and num_layers % cycle_len != 0
  ):
    raise ValueError(
        f"distill_offload_unshared_teacher_params with scanned {decoder_block_val!r} requires "
        f"num_decoder_layers ({num_layers}) to be divisible by the block cycle ({cycle_len}) "
        "because remainder blocks do not stage offloaded parameters."
    )


def validate_config(student_config, teacher_config=None, is_offline: bool = False, mesh=None) -> None:
  """Validates configuration parameters for distillation training."""
  student_dp_sft = getattr(student_config, "use_dp_sft", False)
  teacher_dp_sft = (
      getattr(teacher_config, "use_dp_sft", False) if not is_offline and teacher_config is not None else False
  )
  if (isinstance(student_dp_sft, bool) and student_dp_sft) or (isinstance(teacher_dp_sft, bool) and teacher_dp_sft):
    raise ValueError(
        "use_dp_sft=True is not supported in train_distill.py; "
        "differentially private SFT is only supported on the dedicated DP-SFT path."
    )
  if student_config.gradient_accumulation_steps > 1 and not student_config.use_tunix_gradient_accumulation:
    raise ValueError(
        "train_distill accumulates gradients across Tunix micro-batches and requires "
        "use_tunix_gradient_accumulation=True when gradient_accumulation_steps > 1 "
        f"(got gradient_accumulation_steps={student_config.gradient_accumulation_steps}, "
        "use_tunix_gradient_accumulation=False)."
    )
  max_utils.check_no_load_balanced_context_parallelism(student_config, "train_distill", mesh=mesh)
  if not is_offline and teacher_config is not None:
    max_utils.check_no_load_balanced_context_parallelism(teacher_config, "train_distill (teacher)", mesh=mesh)
    student_packing = getattr(student_config, "packing", False)
    student_reset_mask = getattr(student_config, "reset_attention_mask", False)
    student_is_mmap_packed = (
        getattr(student_config, "dataset_type", None) == "grain"
        and getattr(student_config, "grain_file_type", None) in ("mmap", "mmap_npy")
        and isinstance(student_reset_mask, bool)
        and student_reset_mask
    )
    student_is_packed = (isinstance(student_packing, bool) and student_packing) or student_is_mmap_packed
    teacher_packing = getattr(teacher_config, "packing", None)
    if student_is_packed and isinstance(teacher_packing, bool) and not teacher_packing:
      raise ValueError(
          "Online distillation cannot feed packed student batches into a teacher with packing=False "
          f"(student_packing={student_packing}, student_mmap_packed={student_is_mmap_packed}, "
          "teacher_packing=False). Set packing=False (and disable Grain mmap reset_attention_mask) "
          "on the student or enable packing on the teacher."
      )
  share_frozen = getattr(student_config, "distill_share_frozen_teacher_weights", False)
  if isinstance(share_frozen, bool) and share_frozen:
    if not getattr(student_config, "student_params_to_update", None):
      raise ValueError(
          "distill_share_frozen_teacher_weights requires student_params_to_update (only frozen params are shared)."
      )
    if is_offline or getattr(student_config, "offline_data_dir", ""):
      raise ValueError("distill_share_frozen_teacher_weights requires online distillation (offline_data_dir unset).")
  offload_teacher = getattr(student_config, "distill_offload_unshared_teacher_params", False)
  if isinstance(offload_teacher, bool) and offload_teacher:
    if is_offline or getattr(student_config, "offline_data_dir", ""):
      raise ValueError("distill_offload_unshared_teacher_params requires online distillation (offline_data_dir unset).")
    if teacher_config is not None:
      _validate_teacher_offload_layout(teacher_config)
  save_trainable_only = getattr(student_config, "distill_save_trainable_params_only", False)
  if isinstance(save_trainable_only, bool) and save_trainable_only:
    if not getattr(student_config, "student_params_to_update", None):
      raise ValueError("distill_save_trainable_params_only requires student_params_to_update.")
  grpo_adv_path = getattr(student_config, "distill_offline_grpo_advantages_path", "")
  if isinstance(grpo_adv_path, str) and grpo_adv_path:
    if is_offline or getattr(student_config, "offline_data_dir", ""):
      raise ValueError("distill_offline_grpo_advantages_path requires online distillation (offline_data_dir unset).")
    packing = getattr(student_config, "packing", False)
    if isinstance(packing, bool) and packing:
      raise ValueError("distill_offline_grpo_advantages_path requires packing=False.")
    shuffling = getattr(student_config, "enable_data_shuffling", False)
    if isinstance(shuffling, bool) and shuffling:
      raise ValueError(
          "distill_offline_grpo_advantages_path requires enable_data_shuffling=False so input sequences stay aligned "
          "with the advantages vector."
      )
    dataset_type = getattr(student_config, "dataset_type", None)
    if dataset_type == "grain":
      grain_file_type = getattr(student_config, "grain_file_type", "arrayrecord")
      if isinstance(grain_file_type, str) and grain_file_type != "arrayrecord":
        raise ValueError(
            "distill_offline_grpo_advantages_path with dataset_type='grain' only supports "
            f"grain_file_type='arrayrecord' (got {grain_file_type!r})."
        )
    elif isinstance(dataset_type, str) and dataset_type not in ("hf", "olmo_grain") and jax.process_count() > 1:
      raise ValueError(
          f"Multi-host offline GRPO does not support dataset_type={dataset_type!r}; supported multi-host dataset "
          "types are 'hf', 'olmo_grain', and single-source arrayrecord 'grain'."
      )


def _lm_head_spec(config: pyconfig.HyperParameters) -> distillation_utils.LMHeadSpec:
  """Returns the tied-embedding LM head settings of a model config (used by `distill_fused_lm_head`)."""
  return distillation_utils.LMHeadSpec(
      normalize_embedding_logits=config.normalize_embedding_logits,
      final_logits_soft_cap=config.final_logits_soft_cap,
      logits_dot_in_fp32=config.logits_dot_in_fp32,
  )


def build_training_components(
    student_config: pyconfig.HyperParameters,
    teacher_config: pyconfig.HyperParameters,
    is_offline: bool = False,
    offline_data_dir: str | None = None,
    mesh=None,
    student_model: nnx.Module | None = None,
):
  """Builds and returns the strategy, optimizer, and training config objects.

  Args:
    student_config: Configuration object for the Student model.
    teacher_config: Configuration object for the Teacher model.
    student_model: The Student model, whose UntrainableParam weights the optimizer freezes.

  Returns:
    A tuple of (DistillationStrategy, Optimizer, TrainingConfig).
  """
  # 2. Load Tokenizer Info
  tok = tokenizer.build_tokenizer(
      tokenizer_path=student_config.tokenizer_path,
      tokenizer_type=student_config.tokenizer_type,
      add_bos=student_config.add_bos,
      add_eos=student_config.add_eos,
      hf_access_token=student_config.hf_access_token,
      trust_remote_code=getattr(student_config, "tokenizer_trust_remote_code", False),
  )
  pad_id = tok.pad_id if tok.pad_id is not None else 0

  # 3. Define Distillation Strategy
  if teacher_config is not None and bool(student_config.distill_fused_lm_head) != bool(
      teacher_config.distill_fused_lm_head
  ):
    raise ValueError(
        "distill_fused_lm_head must match between student and teacher configs, got "
        f"student={student_config.distill_fused_lm_head} vs teacher={teacher_config.distill_fused_lm_head}."
    )

  # Both Student and Teacher use the same forward logic via the adapter
  student_forward_fn = create_forward_fn(student_config)
  teacher_forward_fn = create_forward_fn(teacher_config if teacher_config is not None else student_config)

  use_fused_lm_head = bool(student_config.distill_fused_lm_head)
  if use_fused_lm_head and teacher_config is None:
    raise ValueError("distill_fused_lm_head requires teacher_config (online distillation).")
  student_lm_head = _lm_head_spec(student_config) if use_fused_lm_head else None
  teacher_lm_head = _lm_head_spec(teacher_config) if use_fused_lm_head and teacher_config is not None else None

  # Use Monitored strategy from Utils
  strategy = distillation_utils.CombinedDistillationStrategy(
      student_forward_fn=student_forward_fn,
      teacher_forward_fn=teacher_forward_fn,
      pad_id=pad_id,
      temperature=student_config.distill_temperature,
      alpha=student_config.distill_alpha,
      beta_feature=student_config.distill_beta,
      layer_indices=student_config.distill_layer_indices,
      feature_loss_type=student_config.distill_feature_loss_type,
      vocab_size=student_config.vocab_size,
      alpha_end=student_config.distill_alpha_end,
      alpha_schedule=student_config.distill_alpha_schedule,
      temperature_end=student_config.distill_temperature_end,
      temperature_schedule=student_config.distill_temperature_schedule,
      beta_end=student_config.distill_beta_end,
      beta_schedule=student_config.distill_beta_schedule,
      max_steps=student_config.steps,
      fused_lm_head_chunks=student_config.distill_lm_head_chunks if use_fused_lm_head else None,
      student_lm_head=student_lm_head,
      teacher_lm_head=teacher_lm_head,
      reverse_kl_weight=student_config.distill_reverse_kl_weight,
      grpo_clip_eps=student_config.distill_grpo_clip_eps,
      grpo_kl_weight=student_config.distill_grpo_kl_weight,
      grpo_pos_only_kl=student_config.distill_grpo_pos_only_kl,
      grpo_seq_norm=student_config.distill_grpo_seq_norm,
      grpo_neg_tail_tokens=student_config.distill_grpo_neg_tail_tokens,
      grpo_stop_token_ids=student_config.distill_grpo_stop_token_ids,
  )

  # Prepare optimizer
  optimizer = get_distillation_optimizer(student_config, student_config.steps, model=student_model)

  raw_ckpt_steps = getattr(student_config, "distill_checkpoint_steps", None)
  ckpt_steps = (
      sorted({int(s) for s in raw_ckpt_steps}) if isinstance(raw_ckpt_steps, (list, tuple, set, frozenset)) else []
  )
  if ckpt_steps:
    max_to_keep = student_config.max_num_checkpoints_to_keep
    if isinstance(max_to_keep, int) and 0 <= max_to_keep < len(ckpt_steps):
      max_logging.warning(
          f"max_num_checkpoints_to_keep ({max_to_keep}) is smaller than len(distill_checkpoint_steps) "
          f"({len(ckpt_steps)}); earlier step-selected checkpoints will be evicted."
      )
    preservation_policy = (
        ocp_v1.training.preservation_policies.PreserveAll()
        if max_to_keep is None
        else ocp_v1.training.preservation_policies.LatestN(n=max_to_keep)
    )
    checkpointing_options = checkpoint.CheckpointManagerOptions(
        save_decision_policy=ocp_v1.training.save_decision_policies.SpecificStepsPolicy(ckpt_steps),
        preservation_policy=preservation_policy,
        enable_async_checkpointing=student_config.async_checkpointing,
        create=True,
    )
  else:
    checkpointing_options = checkpoint.CheckpointManagerOptions(
        save_interval_steps=student_config.checkpoint_period,
        max_to_keep=student_config.max_num_checkpoints_to_keep,
        enable_async_checkpointing=student_config.async_checkpointing,
        create=True,
    )

  profiler_options = None
  if student_config.profiler == "xplane":
    profiler_options = profiler.ProfilerOptions(
        log_dir=student_config.tensorboard_dir,
        skip_first_n_steps=student_config.skip_first_n_steps_for_profiler,
        profiler_steps=student_config.profiler_steps,
        set_profile_options=False,
        enable_continuous_profiling=student_config.enable_continuous_profiling,
    )

  metrics_logging_options = metrics_logger.MetricsLoggerOptions(
      log_dir=student_config.tensorboard_dir, flush_every_n_steps=student_config.log_period
  )

  data_sharding_axis = sharding.get_tunix_data_sharding_axis(student_config, mesh)
  if data_sharding_axis is None:
    data_sharding_axis = tuple(student_config.data_sharding)

  train_config = peft_trainer.TrainingConfig(
      max_steps=student_config.steps,
      eval_every_n_steps=student_config.eval_interval,
      metrics_logging_options=metrics_logging_options,
      profiler_options=profiler_options,
      checkpoint_root_directory=None,  # Tunix should NOT checkpoint our ModelBundle. MaxTextCheckpointManager handles this.
      checkpointing_options=checkpointing_options,
      gradient_accumulation_steps=student_config.gradient_accumulation_steps,
      data_sharding_axis=data_sharding_axis,
  )

  return strategy, optimizer, train_config


def train_distill(
    student_config: pyconfig.HyperParameters,
    teacher_config: pyconfig.HyperParameters,
    is_offline: bool = False,
    offline_data_dir: str | None = None,
) -> None:
  """Main distillation training loop.

  Orchestrates the loading of both student and teacher models, configures the
  distillation strategy, and executes the training loop via the Tunix Trainer.

  Args:
    student_config: Configuration object for the Student model (learnable).
    teacher_config: Configuration object for the Teacher model (frozen).
  """
  if student_config.optimizer_device_resident_gib > 0.0:
    raise ValueError(
        "Distillation does not support optimizer_device_resident_gib > 0 "
        f"(got {student_config.optimizer_device_resident_gib}); set optimizer_device_resident_gib=0.0."
    )
  # Validate vocab size match between Student and Teacher
  if student_config.vocab_size != teacher_config.vocab_size:
    raise ValueError(
        f"Vocab size mismatch! Student: {student_config.vocab_size}, Teacher: {teacher_config.vocab_size}. "
        "Distillation requires matching vocabularies."
    )

  goodput_recorder = create_goodput_recorder(student_config)
  record_goodput(goodput_recorder, RECORD_JOB_START_TIME)
  _job_completed_gracefully = False
  try:
    with maybe_monitor_goodput(student_config):
      _train_distill_impl(student_config, teacher_config, is_offline, offline_data_dir, goodput_recorder)
      _job_completed_gracefully = True
  finally:
    if _job_completed_gracefully:
      record_goodput(goodput_recorder, RECORD_JOB_END_TIME)


def _train_distill_impl(
    student_config: pyconfig.HyperParameters,
    teacher_config: pyconfig.HyperParameters,
    is_offline: bool = False,
    offline_data_dir: str | None = None,
    goodput_recorder: Any = None,
) -> None:
  """Internal distillation training implementation."""
  with maybe_record_goodput(goodput_recorder, GoodputEvent.TPU_INIT):
    # 1. Setup Mesh
    devices = jax.devices()
    devices_array = maxtext_utils.create_device_mesh(student_config, devices)
    mesh = jax.sharding.Mesh(devices_array, student_config.mesh_axes)
    validate_config(student_config, teacher_config, is_offline=is_offline, mesh=mesh)

    # 2. Load Models
    max_logging.log("Applying logical axis rules for model initialization and training...")
    with jax.set_mesh(mesh), logical_axis_rules(student_config.logical_axis_rules):
      if is_offline:
        max_logging.log("Offline Distillation: Skipping Teacher Model loading.")
        teacher_model = None
      else:
        max_logging.log(f"Loading Teacher from {teacher_config.load_parameters_path}...")
        _log_config_details(teacher_config, "Teacher")
        teacher_model = get_maxtext_model(teacher_config, mesh)
        teacher_model.eval()

      # LTI phase needs the student initialization step to know about the teacher configuration
      student_config.get_keys()["teacher_config"] = teacher_config

      max_logging.log(f"Loading Student from {student_config.load_parameters_path}...")
      _log_config_details(student_config, "Student")
      student_model = get_maxtext_model(student_config, mesh)
      student_params_to_update = getattr(student_config, "student_params_to_update", []) or []
      student_param_update_templates = [re.compile(t) for t in student_params_to_update]

      def student_freeze_param_fn(path) -> bool:
        path_str = "/".join(str(p) for p in path)
        return not any(regex.search(path_str) for regex in student_param_update_templates)

      # Inject the teacher's frozen weights into the student model
      if teacher_model:
        lti_utils.prepare_student_weights(
            student_model,
            teacher_model,
            teacher_weights_copy_map=getattr(student_config, "distill_weights_copy_map", {}),
            student_weights_share_map=getattr(student_config, "distill_student_weights_share_map", {}),
        )

      # Prune the student's initial weights with the configured N:M sparsity (no-op if unset).
      quantizations.apply_initial_weight_sparsity(student_model, student_config)

      # Store frozen student params that are identical to the teacher's only once.
      if teacher_model and student_config.distill_share_frozen_teacher_weights:
        lti_utils.share_frozen_params(student_model, teacher_model, student_freeze_param_fn)
      if teacher_model and student_config.distill_offload_unshared_teacher_params is True:
        effective_teacher_cfg = getattr(teacher_model, "config", None)
        if effective_teacher_cfg is None:
          effective_teacher_cfg = teacher_config
        if effective_teacher_cfg is not None:
          _validate_teacher_offload_layout(effective_teacher_cfg)
        # Fused LM head multiplies directly against `token_embedder.embedding`, so keep it on device.
        skip_submodules = ("token_embedder",) if student_config.distill_fused_lm_head is True else ()
        lti_utils.offload_unshared_params(teacher_model, student_model, skip_submodules=skip_submodules)
        if effective_teacher_cfg is not None and hasattr(effective_teacher_cfg, "get_keys"):
          effective_teacher_cfg.get_keys()["parameter_memory_host_offload"] = True
        if (
            teacher_config is not None
            and teacher_config is not effective_teacher_cfg
            and hasattr(teacher_config, "get_keys")
        ):
          teacher_config.get_keys()["parameter_memory_host_offload"] = True
      student_model.train()
      model_bundle = ModelBundle(teacher_model, student_model)

  # Hardware Execution (Safe Context)
  with jax.set_mesh(mesh), logical_axis_rules(student_config.logical_axis_rules):
    with maybe_record_goodput(goodput_recorder, GoodputEvent.TRAINING_PREPARATION):
      # Build Training Components
      strategy, optimizer, train_config = build_training_components(
          student_config, teacher_config, is_offline, offline_data_dir, mesh=mesh, student_model=student_model
      )

      # 3. Initialize Trainer
      trainer = MaxTextDistillationTrainer(
          model=model_bundle,
          strategy=strategy,
          optimizer=optimizer,
          training_config=train_config,
          student_config=student_config,
          teacher_config=teacher_config,
          is_offline=is_offline,
          student_freeze_param_filter=student_freeze_param_fn if student_params_to_update else None,
      )
      trainer.maxtext_mesh = mesh
      trainer.is_managed_externally = True
      trainer._has_aux = True  # pylint: disable=protected-access

      if is_offline:
        max_logging.log("Initializing Data Iterators via MaxText pipeline...")

        # Point Grain to offline files instead of the raw text dataset
        student_config.get_keys()["grain_train_files"] = offline_data_dir

        student_config.get_keys()["eval_interval"] = 0
        student_config.get_keys()["is_offline_distillation"] = True
        student_config.get_keys()["dataset_shuffle_buffer_size"] = 0
        student_config.get_keys()["dataset_shuffle_seed"] = 0

      # For offline GRPO, pass enable_checkpointing=False to create_data_iterator so stateful/stateless
      # input pipelines (such as olmo_grain) always start at step 0 while caching step-0 reference log-probs
      # and advantages; replay position is then fast-forwarded once to trainer.iter_steps after restore.
      iter_config = (
          student_config.replace(enable_checkpointing=False)
          if student_config.distill_offline_grpo_advantages_path and hasattr(student_config, "replace")
          else student_config
      )
      raw_train_iter, raw_eval_iter = input_pipeline_interface.create_data_iterator(iter_config, mesh)

      # 5. Input Pipeline Checkpointing & Restoration
      # For offline GRPO, cache step-0 student log-probs and unshifted advantages BEFORE restoring
      # a checkpoint (so old_logprobs always reflect the initial reference policy and sequences stay
      # aligned with advantages), then fast-forward the replay iterator to the restored micro-step.
      if student_config.distill_offline_grpo_advantages_path:
        cached_grpo_iter = _offline_grpo_batches(student_config, strategy, student_model, raw_train_iter)
        trainer.setup_checkpoint_manager_and_restore(None, student_config)
        restored_iter_steps = trainer.iter_steps
        if restored_iter_steps > 0:
          cached_grpo_iter.fast_forward(restored_iter_steps)
          max_logging.log(f"Offline GRPO: fast-forwarded cached replay iterator by {restored_iter_steps} micro-steps.")
        raw_train_iter = cached_grpo_iter
      else:
        # Replace the default CheckpointManager with a Grain-aware one, which enables
        # iterator checkpointing for grain datasets.
        raw_train_iter = trainer.setup_checkpoint_manager_and_restore(raw_train_iter, student_config)

      # Sync the ModelBundle step counter with the restored training step so that
      # loss weight schedules resume from the correct position after checkpoint restore.
      # pylint: disable-next=protected-access
      model_bundle.training_step.set_value(jnp.array(trainer._train_steps, dtype=jnp.int32))

      # 6. Configure Input Mapping
      def custom_gen_model_input_fn(batch):
        inputs_dict = {
            "input_tokens": batch.input_tokens,
            "positions": batch.positions,
            "attention_mask": batch.input_mask,
            "decoder_segment_ids": batch.decoder_segment_ids,
            "targets": batch.targets,  # Passed to strategy (labels_fn)
            "targets_position": batch.targets_position,  # Passed to strategy (labels_fn)
            "targets_segmentation": batch.targets_segmentation,  # Passed to strategy (labels_fn)
            "cache": None,
        }
        # Offline GRPO (`distill_offline_grpo_advantages_path`): per-token old log-probs and advantages.
        if batch.old_logprobs is not None:
          inputs_dict["old_logprobs"] = batch.old_logprobs
          inputs_dict["advantages"] = batch.advantages
        # If we are in online mode then we exit
        if getattr(batch, "top_k_logits", None) is None:
          return inputs_dict

        inputs_dict["teacher_output"] = distillation_utils.DistillationForwardOutput(
            logits=batch.top_k_logits, out_projection_activations=None, top_k_indices=batch.top_k_indices
        )
        return inputs_dict

      trainer = trainer.with_gen_model_input_fn(custom_gen_model_input_fn)
      trainer.with_training_hooks(GoodputTrainingHooks(student_config, goodput_recorder))

      # 7. Create Iterator Wrappers (Use Utils)
      remaining_microsteps = None
      if isinstance(student_config.steps, int) and isinstance(trainer._train_steps, int):  # pylint: disable=protected-access
        grad_accum = (
            student_config.gradient_accumulation_steps
            if isinstance(student_config.gradient_accumulation_steps, int)
            else 1
        )
        # pylint: disable-next=protected-access
        remaining_microsteps = max(0, (student_config.steps - trainer._train_steps) * grad_accum)
      # The iterator itself is bounded (rather than wrapped in `itertools.islice`) so that the KL soft stop can
      # shorten training while it runs.
      trainer.train_iterator = distillation_utils.MaxTextToTunixIterator(raw_train_iter, max_steps=remaining_microsteps)
      train_iter = trainer.train_iterator

      eval_iter = None
      if raw_eval_iter is not None:
        max_logging.log("Evaluation iterator successfully initialized.")
        eval_iter = distillation_utils.MaxTextToTunixIterator(raw_eval_iter)
      elif student_config.eval_interval > 0:
        max_logging.log("Warning: eval_interval > 0 but create_data_iterator returned None for eval_iter.")

    # 8. Train
    max_logging.log("Starting Distillation Training...")
    # Pass both iterators to the trainer
    trainer.train(train_iter, eval_iter)

  if student_config.learn_to_init_mode:
    # If learn_to_init_mode is enabled, generate the final weights and update the model structure
    max_logging.log("Learn-to-init mode enabled. Finalizing student model...")
    apply_lti_model_update(student_model, student_config)

  # 9. Final Save (Conditional)
  if student_config.save_checkpoint_on_completion:
    should_save = _should_save_final_checkpoint(student_config, trainer.train_steps)

    if should_save:
      max_logging.log(f"Saving final checkpoint to {student_config.checkpoint_dir}...")
      try:
        # TODO: tmp solution for learn_to_init_mode - we need to save the changed model checkpoint,
        # force=True doesn't work and orbax can keep skip saving the most recent model
        # temporal hack is to simply bump the step number
        # you are supppsed to run regular distillation from scratch afterwards anyway
        saved = trainer.checkpoint_manager.save(
            trainer.train_steps + (1 if student_config.learn_to_init_mode else 0),
            trainer.model,
            optimizer=trainer.optimizer,
            save_only_lora_params=getattr(trainer, "_lora_enabled", False),
            force=True,
        )
        if saved:
          # Ensure underlying orbax manager finishes writing
          trainer.checkpoint_manager.wait_until_finished()
          max_logging.log("Final checkpoint saved.")

      except Exception as e:  # pylint: disable=broad-exception-caught
        max_logging.log(f"Warning: Failed to save final checkpoint: {e}")

    else:
      max_logging.log("Waiting for automatic periodic checkpoint to finish...")
      trainer.checkpoint_manager.wait_until_finished()

  trainer.close()
  max_logging.log("Distillation Complete.")


def _save_run_manifest(argv: Sequence[str], config: pyconfig.HyperParameters) -> None:
  """Writes the source YAML and a shell-pasteable command to the output dir.

  Saves `distillation.yml` (verbatim copy of the user's config file) and
  `command.sh` (the CLI overrides) so a run can be reproduced by copying the
  YAML and re-running the saved command.
  """
  if jax.process_index() != 0:
    return
  if not (config.base_output_directory and config.run_name):
    return
  if len(argv) < 2:
    return

  try:
    out_dir = epath.Path(config.base_output_directory) / config.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    source_yml = epath.Path(pyconfig.resolve_config_path(argv[1]))
    source_yml.copy(out_dir / "distillation.yml", overwrite=True)

    cli_args = shlex.join(argv[2:])
    command = "python3 -m maxtext.trainers.post_train.distillation.train_distill " f"distillation.yml {cli_args}\n"
    (out_dir / "command.sh").write_text(command)
    max_logging.log(f"Saved run manifest (distillation.yml, command.sh) to {out_dir}")
  except Exception as e:  # pylint: disable=broad-exception-caught
    max_logging.log(f"Warning: could not save run manifest: {e}")


def _should_save_final_checkpoint(student_config, train_steps: int) -> bool:
  """Returns whether the final step still needs a forced checkpoint on completion."""
  ckpt_steps = getattr(student_config, "distill_checkpoint_steps", None)
  if isinstance(ckpt_steps, (list, tuple, set, frozenset)) and ckpt_steps:
    return train_steps not in set(ckpt_steps)
  return bool(student_config.steps % student_config.checkpoint_period)


# CLI flags forwarded to the teacher config: the teacher consumes batches from the student-driven input
# pipeline and shares runtime/infra/checkpointing settings, so these flags must agree across both configs.
_TEACHER_SHARED_CLI_KEYS = frozenset(
    {
        "per_device_batch_size",
        "max_target_length",
        "max_prefill_predict_length",
        "gradient_accumulation_steps",
        "use_tunix_gradient_accumulation",
        "skip_jax_distributed_system",
        "jax_cache_dir",
        "base_output_directory",
        "checkpoint_storage_concurrent_gb",
        "checkpoint_storage_use_ocdbt",
        "enable_goodput_recording",
        "monitor_goodput",
        "enable_checkpoint_cloud_logger",
        "log_config",
    }
)


def _teacher_argv(argv: Sequence[str]) -> list[str]:
  """Returns `[script_name, (optional config_file)]` plus the CLI `key=value` flags shared with the teacher."""
  if not argv:
    return []
  prefix = [argv[0]]
  rest = argv[1:]
  if rest and "=" not in rest[0] and rest[0].lower().endswith((".yml", ".yaml")):
    prefix.append(rest[0])
    rest = rest[1:]
  return prefix + [arg for arg in rest if "=" in arg and arg.split("=", 1)[0].lstrip("-") in _TEACHER_SHARED_CLI_KEYS]


def main(argv: Sequence[str]) -> None:
  """Entry point for the script.

  Parses configuration, isolates Student and Teacher overrides, and triggers the
  training loop.

  Args:
    argv: List of command-line arguments. Expects [script_name, config_file, ...].
  """

  pathwaysutils.initialize()
  jax.config.update("jax_default_prng_impl", "unsafe_rbg")
  if "xla_tpu_spmd_rng_bit_generator_unsafe" not in os.environ.get("LIBTPU_INIT_ARGS", ""):
    os.environ["LIBTPU_INIT_ARGS"] = (
        os.environ.get("LIBTPU_INIT_ARGS", "") + " --xla_tpu_spmd_rng_bit_generator_unsafe=true"
    )

  # 1. Parse Global Config to extract Overrides
  global_config = pyconfig.initialize(argv)
  _save_run_manifest(argv, global_config)

  # 2. Initialize STUDENT Config
  # Order of precedence: YAML < CLI < kwargs (student_overrides).
  student_overrides = global_config.student_overrides
  student_config = pyconfig.initialize(argv, **student_overrides)

  is_offline = bool(global_config.offline_data_dir)

  # 3. Initialize TEACHER Config
  # We isolate the Teacher from Student CLI arguments (like pruning params).
  teacher_overrides = dict(global_config.teacher_overrides or {})
  teacher_overrides.setdefault("distill_beta", global_config.distill_beta)
  if global_config.distill_layer_indices is not None:
    teacher_overrides.setdefault("distill_layer_indices", global_config.distill_layer_indices)
  teacher_overrides.setdefault("distill_fused_lm_head", global_config.distill_fused_lm_head)
  if teacher_overrides["distill_fused_lm_head"]:
    teacher_overrides.setdefault("distill_lm_head_chunks", global_config.distill_lm_head_chunks)
  # Frozen-weight sharing, trainable-only/optimizer-free checkpointing, and offline GRPO are student-only;
  # disable on the teacher config so YAML flags do not fail when `_teacher_argv` strips student CLI overrides.
  teacher_overrides["distill_share_frozen_teacher_weights"] = False
  teacher_overrides["distill_offload_unshared_teacher_params"] = False
  teacher_overrides["distill_save_trainable_params_only"] = False
  teacher_overrides["distill_skip_optimizer_checkpoint"] = False
  teacher_overrides["distill_checkpoint_steps"] = []
  teacher_overrides["distill_donate_model"] = False
  teacher_overrides["distill_skip_grad_norm"] = False
  teacher_overrides["distill_offline_grpo_advantages_path"] = ""

  # Ensure load_parameters_path is set in overrides
  if not is_offline and not teacher_overrides.get("load_parameters_path"):
    raise ValueError(
        "Teacher model path is missing! You must provide 'teacher_overrides.load_parameters_path' "
        "in your config or arguments."
    )

  # Construct sanitized argv: [script_name, config_file] plus the CLI batch-shape flags, which the
  # teacher shares with the student input pipeline. Other CLI flags (e.g. `num_query_heads=16` or
  # sparsity settings) only affect the student.
  teacher_argv = _teacher_argv(argv)
  teacher_config = pyconfig.initialize(teacher_argv, **teacher_overrides)

  # Batch shape (per_device_batch_size / max_target_length / gradient_accumulation_steps)
  # must be set at the YAML top level — not inside *_overrides — since student and
  # teacher share the input pipeline.
  for batch_field in ("per_device_batch_size", "max_target_length", "gradient_accumulation_steps"):
    s_val = getattr(student_config, batch_field)
    t_val = getattr(teacher_config, batch_field)
    if s_val != t_val:
      raise ValueError(
          f"Distillation batch shape mismatch on '{batch_field}': "
          f"student={s_val} vs teacher={t_val}. The teacher consumes batches from the "
          f"student-driven input pipeline, so these must agree. Set '{batch_field}' at "
          f"the YAML top level (not inside *_overrides) so both configs inherit it."
      )
  if bool(student_config.use_tunix_gradient_accumulation) != bool(teacher_config.use_tunix_gradient_accumulation):
    raise ValueError(
        "Distillation batch shape mismatch on 'use_tunix_gradient_accumulation': "
        f"student={student_config.use_tunix_gradient_accumulation} vs "
        f"teacher={teacher_config.use_tunix_gradient_accumulation}. The teacher consumes batches from the "
        "student-driven input pipeline, so these must agree. Set 'use_tunix_gradient_accumulation' at "
        "the YAML top level (not inside *_overrides) so both configs inherit it."
    )
  if bool(student_config.distill_fused_lm_head) != bool(teacher_config.distill_fused_lm_head):
    raise ValueError(
        "distill_fused_lm_head must match between student and teacher configs, got "
        f"student={student_config.distill_fused_lm_head} vs teacher={teacher_config.distill_fused_lm_head}."
    )

  # Feature distillation compares the same kind of features: per-layer out-projection activations with scanned
  # layers, block-boundary activations with unscanned layers.
  if not is_offline and student_config.distill_beta > 0.0 and student_config.scan_layers != teacher_config.scan_layers:
    raise ValueError(
        "distill_beta > 0 requires the student and the teacher to use the same scan_layers setting, got "
        f"student={student_config.scan_layers}, teacher={teacher_config.scan_layers}."
    )

  # 4. Run Training
  train_distill(student_config, teacher_config, is_offline, global_config.offline_data_dir)


if __name__ == "__main__":
  app.run(main)
