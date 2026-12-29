# Copyright 2026 Google LLC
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

"""RL specialization of `BaseTrainingEngine`."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import enum
import time
from typing import Any, Optional, TypeVar

from absl import logging
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from maxtext import weights
from maxtext.common import common_types
from maxtext.configs import pyconfig
from maxtext.integration.tunix.weight_mapping import raiden_unscan
from maxtext.integration.vllm import weight_converter
from maxtext.integration.vllm.convert_utils import (
    is_verify_weights_enabled,
    resolve_prefuse_moe_weights,
    resolve_rollout_tp,
)
from maxtext.optimizers import optimizers
from maxtext.trainers.pre_train import train as maxtext_train
from maxtext.training_engine import base_engine
from maxtext.training_engine import checkpointing
from maxtext.training_engine import engine_kernels
from maxtext.training_engine import engine_sharding
from maxtext.training_engine import engine_types
from maxtext.training_engine import inflight_throttler
from maxtext.training_engine import metrics as metrics_module
from maxtext.training_engine import micro_step_profiler as profiler_module
from maxtext.utils import model_creation_utils
from maxtext.utils import train_utils
import numpy as np
from orbax.checkpoint import v1 as ocp
from tunix.rl.common import datatypes
from tunix.sft import utils as sft_utils

_RLEngineT = TypeVar("_RLEngineT", bound="RLTrainingEngine")

# `id` of the empty buffer `get_metrics` returns when no metrics have been recorded.
# Mirrors Tunix's `PeftTrainer.get_metrics`, which returns `MetricsBuffer(id=-1)` in the
# same situation. Real buffers are identified by their train step, so this cannot collide.
EMPTY_METRICS_BUFFER_ID = engine_types.EMPTY_METRICS_BUFFER_ID

# The kernels an update is made of, in the order a step runs them. `compile_kernels()` is
# keyed by these, and so is the ahead-of-time entry point in `maxtext_engine_compile`.
KERNEL_NAMES = engine_types.KERNEL_NAMES


def _normalize_loss_output(out: Any, has_aux: bool) -> sft_utils.LossOutput:
  """Normalizes whatever a loss function returned into `tunix.sft.utils.LossOutput`."""
  return engine_kernels.normalize_loss_output(
      out,
      has_aux,
      loss_output_cls=sft_utils.LossOutput,
      weighted_metric_cls=sft_utils.WeightedMetric,
  )


class _StepTimer:
  """Records elapsed monotonic durations (in seconds) for named sub-steps."""

  def __init__(self) -> None:
    self._start = time.monotonic()
    self.timings: dict[str, float] = {}

  @contextlib.contextmanager
  def measure(self, name: str):
    """Measures the wall-clock duration of a block and stores it under `name`."""
    t0 = time.monotonic()
    try:
      yield
    finally:
      self.timings[name] = time.monotonic() - t0

  def elapsed(self) -> float:
    """Returns total elapsed seconds since this timer was created."""
    return time.monotonic() - self._start


def _with_d2h_s(metadata: Sequence[Any], d2h_s: float) -> Any:
  """Attaches `d2h_s` onto `WorkUnitMetadata` items when the init field exists."""
  updated = False
  tagged: list[Any] = []
  for item in metadata:
    if (
        dataclasses.is_dataclass(item)
        and not isinstance(item, type)
        and any(f.name == "d2h_s" and f.init for f in dataclasses.fields(item))
    ):
      tagged.append(dataclasses.replace(item, d2h_s=d2h_s))
      updated = True
    else:
      tagged.append(item)
  return tagged if updated else metadata


def _parse_delta_generation(value: Any) -> int | None:
  """Returns `int(value)` when `value` is a non-bool uint64 generation (`1 <= v < 2**64`), else None."""
  if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
    return None
  gen = int(value)
  return gen if 0 < gen < (1 << 64) else None


def _extract_delta_request_key(sync_request: Any) -> tuple[int, int | None] | None:
  """Returns `(uuid, delta_base_generation)` when valid for same-step reuse, else None."""
  if sync_request is None:
    return None
  extra_config = getattr(sync_request, "extra_config", None)
  if not isinstance(extra_config, Mapping):
    return None
  req_uuid = _parse_delta_generation(extra_config.get("uuid"))
  if req_uuid is None:
    return None
  raw_base_gen = extra_config.get("delta_base_generation")
  if raw_base_gen is None:
    return (req_uuid, None)
  base_gen = _parse_delta_generation(raw_base_gen)
  if base_gen is None or base_gen == req_uuid:
    return None
  return (req_uuid, base_gen)


def _filter_aligned_patch_capacity_fn(
    patch_capacity_fn: Callable[[str, Any], int],
    rollout_mesh_shapes: Mapping[str, tuple[int, ...]],
) -> Callable[[str, Any], int]:
  """Wraps `patch_capacity_fn` to return 0 for rollout-misaligned weights.

  Delta encoding requires every rollout shard to consist of whole trainer
  shards (`trainer_shards[d] % rollout_shards[d] == 0` on every axis). Weights
  relaxed during conversion (for example 3D+ 16-bit attention KV kernels) stay
  dense instead of failing patch validation on the rollout.

  Args:
    patch_capacity_fn: Underlying `(name, array) -> capacity` selector.
    rollout_mesh_shapes: Canonicalized mapping from weight key to rollout
      per-axis shard counts.

  Returns:
    Wrapped callback returning 0 whenever an array's trainer sharding is not a
    per-axis multiple of its rollout sharding (or lacks `shard_shape`).
  """

  def _guarded(name: str, arr: Any) -> int:
    capacity = patch_capacity_fn(name, arr)
    if capacity <= 0:
      return 0
    if not rollout_mesh_shapes:
      return capacity
    rollout_mesh = rollout_mesh_shapes.get(name)
    if rollout_mesh is None:
      rollout_mesh = rollout_mesh_shapes.get(weight_converter.canonical_param_key(name))
    if rollout_mesh is None:
      return capacity
    arr_sharding = getattr(arr, "sharding", None)
    if arr_sharding is None or not hasattr(arr_sharding, "shard_shape"):
      return 0
    global_shape = tuple(int(d) for d in arr.shape)
    try:
      shard_shape = tuple(int(d) for d in arr_sharding.shard_shape(global_shape))
    except ValueError:
      return 0
    if len(global_shape) != len(rollout_mesh) or any(s <= 0 or g % s != 0 for g, s in zip(global_shape, shard_shape)):
      return 0
    trainer_shards = tuple(g // s for g, s in zip(global_shape, shard_shape))
    if not all(r > 0 and t % r == 0 for t, r in zip(trainer_shards, rollout_mesh)):
      return 0
    return capacity

  return _guarded


class RLTrainingEngine(base_engine.BaseTrainingEngine):  # pylint: disable=abstract-method
  """RL engine conforming to `tunix.rl.train.AbstractTrainer`.

  Inherits core step compilation and execution (`compile`, `compile_kernels`, `fwd_bwd`,
  `update`, `eval_context`, `eval_step`, `fwd_only`), state/accumulation properties, and
  checkpointing seam from `BaseTrainingEngine`.

  RL-specific additions:
  - Tunix payload/model integration (`TunixMaxTextAdapter`, `with_gen_model_input_fn`) and
    boundary normalization to `tunix.sft.utils.WeightedMetric`.
  - RL profiling, buffered metrics, and dispatch throttling (`MicroStepProfiler`,
    `MetricsRecorder`, `MetricsLogger`, `record_metrics`, `get_metrics`,
    `InflightThrottler`).
  - Rollout weight conversion and synchronization (`set_target_state`,
    `set_target_metadata`, `set_rollout_mesh_shapes`, `prepare_weight_sync`,
    `release_weight_sync`).
  - Raw `"nnx"` checkpoint format compatibility for existing RL workflows.
  """

  def __init__(
      self,
      training_config: pyconfig.HyperParameters,
      mesh: jax.sharding.Mesh | None = None,
      wrap_with_tunix_adapter: bool = False,
      tokenizer_pad_id: int | None = None,
      checkpoint_multiprocessing_options: ocp.options.MultiprocessingOptions | None = None,
      raiden_patch_capacity_fn: Callable[[str, Any], int] | None = None,
  ) -> None:
    """Initializes the MaxText RL trainer state and sharded model.

    Args:
      training_config: MaxText HyperParameters configuration instance.
      mesh: Optional SPMD device mesh.
      wrap_with_tunix_adapter: If True, wraps the model in `TunixMaxTextAdapter` so it accepts Tunix's
        `model(input_tokens, positions=..., attention_mask=..., cache=...)` call signature and returns
        `(logits, None)`. Required when driving this engine from a Tunix loss function.
      tokenizer_pad_id: Tokenizer pad token id, forwarded to the adapter. Required when
        `wrap_with_tunix_adapter` is True: without it the adapter has no `segment_ids` to synthesize when
        Tunix supplies none, MaxText falls back to causal-only masking, and pad positions are attended to --
        silently corrupting trainer log-probs on every batch.
      checkpoint_multiprocessing_options: Orbax multiprocessing options for every checkpoint this engine
        saves or restores (including `load_parameters_path`), e.g. to scope barriers and the primary host
        to the processes of `mesh` when they share a `jax.distributed` world with processes that never
        checkpoint. None keeps Orbax's all-process defaults.
      raiden_patch_capacity_fn: Optional callback `(name, array) -> int` returning the delta-sync patch
        capacity per tensor (0 disables delta encoding for that tensor). None disables delta weight sync.

    Raises:
      TypeError: If training_config is not a pyconfig.HyperParameters instance, or if
        `raiden_patch_capacity_fn` is neither callable nor None.
      ValueError: If training_config.model_name is not specified or empty, or if `wrap_with_tunix_adapter`
        is requested without `tokenizer_pad_id` or without a `mesh`.
      NotImplementedError: If `training_config.lora.enable_lora` is True. This engine has no LoRA
        path and would otherwise full-finetune the base model while the config claims LoRA. Also
        if `parameter_memory_host_offload` is set, or if `logical_axis_rules_for_eval` differs from
        `logical_axis_rules`.
    """
    if not isinstance(training_config, pyconfig.HyperParameters):
      raise TypeError(
          f"RLTrainingEngine requires a pyconfig.HyperParameters instance, got {type(training_config).__name__}"
      )
    if raiden_patch_capacity_fn is not None and not callable(raiden_patch_capacity_fn):
      raise TypeError(f"raiden_patch_capacity_fn must be callable or None, got {type(raiden_patch_capacity_fn).__name__}")
    if wrap_with_tunix_adapter:
      if tokenizer_pad_id is None:
        raise ValueError(
            "wrap_with_tunix_adapter=True requires tokenizer_pad_id. Without it the adapter cannot build "
            "segment_ids, so pad positions are attended to and trainer log-probs are silently wrong."
        )
      if mesh is None:
        raise ValueError("wrap_with_tunix_adapter=True requires a mesh; the adapter is built under it.")

    # This engine has no LoRA path
    if training_config.lora.enable_lora:
      raise NotImplementedError(
          "RLTrainingEngine does not support LoRA, but lora.enable_lora=True was set. "
          "This engine trains all parameters, set lora.enable_lora=False to train with this engine."
      )
    # This engine has no path that keeps the weights in host memory, so reject the flag rather
    # than silently leave every weight in HBM.
    if training_config.parameter_memory_host_offload:
      raise NotImplementedError(
          "RLTrainingEngine does not support parameter_memory_host_offload; set it to False. "
          "optimizer_memory_host_offload is supported."
      )
    # `train.py` evaluates under `logical_axis_rules_for_eval`; this engine evaluates under the
    # training rules, so reject a different eval rule set rather than silently ignore it.
    eval_rules = engine_sharding.normalize_axis_rules(training_config.logical_axis_rules_for_eval or ())
    if eval_rules and eval_rules != engine_sharding.normalize_axis_rules(training_config.logical_axis_rules):
      raise NotImplementedError(
          "RLTrainingEngine evaluates under the training logical_axis_rules and does not support separate "
          "eval rules, but logical_axis_rules_for_eval differs from them (custom_mesh_and_rule_for_eval="
          f"{training_config.custom_mesh_and_rule_for_eval.value!r}). Leave custom_mesh_and_rule_for_eval unset, "
          "or set it to the same value as custom_mesh_and_rule."
      )
    # Which parameters `trainable_parameters_mask` freezes, as a function of the parameter tree,
    # or None when it freezes none. `_freeze_mask` caches its value for the compiled kernels.
    super().__init__(
        training_config,
        mesh=mesh,
        freeze_mask_fn=optimizers.get_path_mask_fn(training_config.trainable_parameters_mask, match_returns_true=False),
    )
    self._checkpoint_multiprocessing_options = checkpoint_multiprocessing_options
    self._init_rng = jax.random.PRNGKey(training_config.init_weights_seed)
    self._gen_model_input_fn: Callable[[Any], dict[str, Any]] | None = None
    if not training_config.model_name:
      raise ValueError("training_config.model_name must be specified")
    self._model = self._build_model(wrap_with_tunix_adapter, tokenizer_pad_id)
    if self._mesh is None:
      raise ValueError("Model builder must provide or derive a device mesh.")
    # `create_training_optimizer` returns a raw optax GradientTransformation. `TrainStateNNX.apply_gradients`
    # calls `optimizer.update(model, grads)`, which is the nnx.Optimizer signature, and
    # `checkpointing.CheckpointState` expects an nnx.Optimizer too, so wrap it here. `wrt=nnx.Param`
    # covers every parameter, which is correct only because LoRA is rejected above.
    self._learning_rate_schedule, tx = train_utils.create_training_optimizer(self._config, self._model, mesh=self._mesh)
    self._optimizer = self._build_optimizer(tx)
    if self._config.use_m3_model:
      from maxtext.m3 import models as m3_models  # pylint: disable=g-import-not-at-top,import-outside-toplevel

      m3_models.configure_engine(self)

    self._checkpoint_manager = checkpointing.CheckpointManager(
        checkpoint_dir=self._checkpoint_dir(),
        config=self._config,
        multiprocessing_options=self._checkpoint_multiprocessing_options,
    )
    self._metrics_recorder = metrics_module.MetricsRecorder()
    self._eval_metrics_recorder = metrics_module.MetricsRecorder(mode=metrics_module.Mode.EVAL)
    self._metrics_logger = metrics_module.MetricsLogger(config=self._config)
    self._throttler = inflight_throttler.InflightThrottler(config=self._config, metrics_logger=self._metrics_logger)
    self._profiler = profiler_module.MicroStepProfiler(self._config)
    self._raiden_sync: Any = None
    self._raiden_patch_capacity_fn = raiden_patch_capacity_fn
    self._last_staged_step: Optional[int] = None
    self._last_staged_delta_key: tuple[int, int | None] | None = None
    self._staged_metadata: Any = None
    # Stays None unless the rollout worker calls `set_target_metadata` (or the
    # deprecated `set_target_state`); the converter reads it
    # on every sync and treats None as "no target", i.e. target-free conversion.
    self._target_state: Any = None
    self._rollout_mesh_shapes: dict[str, tuple[int, ...]] | None = None
    self._rollout_replicate_max_bytes: int = weight_converter.DEFAULT_ALIGN_REPLICATE_MAX_BYTES
    self._use_weight_converter = bool(self._config.use_weight_converter)
    self._rollout_backend = self._config.rollout_backend
    self._weight_sync_manifest_check = bool(self._config.weight_sync_manifest_check)
    self._manifest_check_skipped_logged = False
    rollout_tp = resolve_rollout_tp(self._config)
    kv_tp = self._config.kv_tp_size or rollout_tp
    moe_tp = self._config.moe_mlp_tp_size or rollout_tp
    prefuse_moe = resolve_prefuse_moe_weights(self._config)
    if self._use_weight_converter:
      self._weight_converter = weight_converter.WeightConverter(
          config=self._config,
          tp=rollout_tp,
          kv_tp_size=kv_tp,
          moe_mlp_tp_size=moe_tp,
          prefuse_moe_weights=prefuse_moe,
          rollout_backend=self._rollout_backend,
          debug=self._config.weight_sync_debug,
      )
    else:
      self._weight_converter = None

    # Settle optimizer moments up front so step-0 eval, weight sync, or deferred `compile(None)`
    # sees the final sharding and pinned-host offload layout.
    if self._config.optimizer_memory_host_offload:
      self._settle_state()

  def _build_model(self, wrap_with_tunix_adapter: bool, tokenizer_pad_id: int | None) -> Any:
    """Returns the model to train, adopting a mesh when this engine was given none."""
    # `from_pretrained` restores through the Orbax v0 API, which takes the v0 options.
    mp_options = self._checkpoint_multiprocessing_options
    mp_options = None if mp_options is None else mp_options.v0()
    # Built under the logical axis rules, which some layers check at `__init__` (Tokamax ring
    # attention validates its sequence sharding there), and with any caller's `jax.set_mesh`
    # cleared: under a set mesh, `nnx.eval_shape` in `create_nnx_abstract_model` re-derives each
    # variable's sharding from its logical names and raises on names the rules leave unmapped.
    # `from_pretrained` enters the mesh itself where it needs one.
    # `_mesh` is initialized in `BaseTrainingEngine.__init__`.
    # pylint: disable=access-member-before-definition
    with jax.set_mesh(None), logical_axis_rules(self._config.logical_axis_rules):
      model_or_model_mesh_pair = model_creation_utils.from_pretrained(
          config=self._config,
          mesh=self._mesh,
          model_mode=common_types.MODEL_MODE_TRAIN,
          rng_key=self._init_rng,
          wrap_with_tunix_adapter=wrap_with_tunix_adapter,
          tokenizer_pad_id=tokenizer_pad_id,
          multiprocessing_options=mp_options,
      )
    # `from_pretrained` returns `(model, mesh)` only when it had to derive the mesh itself. Adopt the
    # derived one so `self._model` is always a module and `compile()` can still build shardings.
    if self._mesh is not None:
      return model_or_model_mesh_pair
    # pylint: enable=access-member-before-definition
    model, self._mesh = model_or_model_mesh_pair
    return model

  # ---------------------------------------------------------------------------
  # Tunix payload adaptation & BaseTrainingEngine lifecycle hooks
  # ---------------------------------------------------------------------------

  def with_gen_model_input_fn(
      self: _RLEngineT,
      gen_model_input_fn: Callable[[Any], dict[str, Any]],
  ) -> _RLEngineT:
    """Sets the last-mile adapter mapping a payload to the loss fn's kwargs.

    Setting one also selects how the loss is invoked. With an adapter, the loss is called
    as `loss_fn(model, **gen_model_input_fn(payload))` -- Tunix's convention, and what this
    adapter's return value has always been documented to be. Without one, it is called
    MaxText's way, `loss_fn(model, config, data, dropout_rng, params, is_train=True)`,
    which is what `maxtext_train.loss_fn` expects.

    Args:
      gen_model_input_fn: Maps a payload to a dict of loss-fn keyword arguments.

    Returns:
      self, for chaining.
    """
    self._gen_model_input_fn = gen_model_input_fn
    # The adapter decides which batch entries are traced and which are baked into the
    # executable, so a compiled kernel built against the previous one is stale.
    self._compiled = False
    self._compiled_eval = None
    self._compiled_eval_signature = None
    return self

  def _default_loss_fn(self) -> Callable[..., Any]:
    """Returns MaxText's autoregressive pre-train loss as the default loss callable."""
    return maxtext_train.loss_fn

  def _invoke_loss(self, model: Any, batch: Any, *, is_train: bool) -> Any:
    """Invokes the active loss callable, unpacking kwargs when `gen_model_input_fn` is set."""
    if self._gen_model_input_fn is not None:
      if not isinstance(batch, dict):
        raise TypeError(
            f"gen_model_input_fn must return a dict of loss-fn keyword arguments, got {type(batch).__name__}."
        )
      loss_callable = self._loss_fn if self._loss_fn is not None else self._default_loss_fn()
      return loss_callable(model, **batch)
    return super()._invoke_loss(model, batch, is_train=is_train)

  def _normalize_loss_output(self, out: Any, has_aux: bool) -> sft_utils.LossOutput:
    """Normalizes loss outputs into `tunix.sft.utils.LossOutput` for Tunix RL callers."""
    return _normalize_loss_output(out, has_aux)

  def _extract_offload_tokens(self, batch: Any) -> tuple[Any, Any]:
    """Extracts offload tokens, falling back to Tunix's `input_tokens`/`segment_ids` keys."""
    input_tokens, segment_ids = super()._extract_offload_tokens(batch)
    if isinstance(batch, dict) and self._gen_model_input_fn is not None:
      if input_tokens is None:
        input_tokens = batch.get("input_tokens")
      if segment_ids is None:
        segment_ids = batch.get("segment_ids")
    return input_tokens, segment_ids

  def _resolve_dummy_data(self, dummy_data: Any) -> Any:
    """Populates routed experts on Tunix `RLTrainerPayload` before ahead-of-time compile."""
    if isinstance(dummy_data, datatypes.RLTrainerPayload):
      # Keep lazy: Tunix-free unit tests (e.g. model_sharding_test) import this module without tunix.rl.train.
      from tunix.rl.train import abstract_trainer  # pylint: disable=import-outside-toplevel

      return abstract_trainer.resolve_dummy_routed_experts(self, dummy_data)
    return dummy_data

  def _prepare_batch(self, payload: Any) -> Any:
    """Maps a payload to the inputs the loss function is called with."""
    if self._gen_model_input_fn is not None:
      return self._gen_model_input_fn(engine_kernels.strip_metadata(payload))
    return super()._prepare_batch(payload)

  @contextlib.contextmanager
  def _step_trace(self, name: str, *, control_profile: bool = False) -> Iterator[None]:
    """Activates `MicroStepProfiler` around traced steps when `control_profile` is True."""
    step_to_profile = self.total_micro_steps
    current_micro_step_count = self.micro_step_count
    if control_profile:
      self._profiler.maybe_activate(
          step_to_profile,
          current_micro_step_count,
          self.train_step,
          blocking_object=self.state,
      )
    with super()._step_trace(name):
      yield
    if control_profile:
      self._profiler.maybe_deactivate(
          step_to_profile,
          current_micro_step_count,
          self.train_step,
          blocking_object=self.state,
      )

  def _wait_for_next(self) -> None:
    """Blocks until the inflight throttler allows the next step dispatch."""
    self._throttler.wait_for_next()

  def _wait_for_all(self) -> None:
    """Drains all inflight computations on the throttler."""
    self._throttler.wait_for_all()

  def _on_step_result(self, loss: Any, aux: Any, *, is_eval: bool = False) -> None:
    """Tracks step completion on the throttler and buffers loss and auxiliary metrics."""
    mode = metrics_module.Mode.EVAL if is_eval else metrics_module.Mode.TRAIN
    self._throttler.add_computation(computation=loss, metrics=None)
    if engine_types.is_weighted_metric(loss):
      self.record_metrics("loss", loss, mode=mode)
    elif is_eval:
      logging.warning("Eval loss is not a WeightedMetric, so it will not be logged. Got %s.", type(loss).__name__)
    if isinstance(aux, dict):
      for key, value in aux.items():
        if value is not None:
          self.record_metrics(key, value, mode=mode)

  def _on_update_result(self, state: Any, grad_norm: Any, is_skipped: Any) -> None:
    """Records update metrics and attaches step metrics to the throttler."""
    if self._learning_rate_schedule is not None:
      self.record_metrics("learning_rate", self._learning_rate_schedule(self.train_step))
    if grad_norm is not None:
      self.record_metrics("gradient_norm", grad_norm)
    if is_skipped is not None:
      self.record_metrics("step_skipped", is_skipped)
    # Wait on `grad_norm` (same update executable) so the throttler never pins three donated
    # parameter trees until pop time.
    self._throttler.add_computation(
        grad_norm if grad_norm is not None else state,
        self._metrics_recorder.get_step_metrics(self.train_step),
    )

  def _on_eval_exit(self) -> None:
    """Flushes buffered evaluation metrics and clears the eval recorder."""
    for buffer in self._eval_metrics_recorder.get_metrics_history(clear_cache=True):
      logging.info("Writing buffered eval metrics for train step %d.", buffer.id)
      self._metrics_logger.write_metrics(buffer, mode=metrics_module.Mode.EVAL)
    self._eval_metrics_recorder.cleanup()

  def _on_fwd_only_result(self, out: Any) -> None:
    """Registers array outputs of `fwd_only` with the inflight throttler."""
    self._throttler.add_computation(
        computation=[leaf for leaf in jax.tree.leaves(out) if isinstance(leaf, jax.Array)],
        metrics=None,
    )

  def _on_checkpoint_restored(self) -> None:
    """Clears buffered metrics and cached weight-sync staging after a checkpoint restore."""
    self._metrics_recorder.cleanup()
    # Invalidate cached staging so prepare_weight_sync() re-stages the restored weights.
    self._clear_staged_state()

  # ---------------------------------------------------------------------------
  # Tunix-compatible buffered metrics
  # ---------------------------------------------------------------------------

  def record_metrics(
      self,
      name: str,
      metric: engine_types.WeightedMetricLike | jax.Array | float | int | dict[str, Any],
      aggregation_fn: Callable[[jax.Array], Any] | None = None,
      mode: metrics_module.Mode = metrics_module.Mode.TRAIN,
  ) -> None:
    """Records a metric into the step's buffer (host-side; concatenated once at flush time).

    Args:
      name: The name of the metric.
      metric: The metric to record.
      aggregation_fn: The aggregation function to apply to the metric.
      mode: Training or evaluation mode buffer to record into.
    """
    # `loss_fn` auxiliary outputs can contain `None` entries (disabled optional losses),
    # `"intermediate_outputs"` (sow activations/mutable collections), or tuples/lists
    # (e.g., `(total_loss, aux)`). Skip these so `buffer_metrics` only receives scalar
    # metrics, arrays, or nested metric dicts.
    if metric is None or name == "intermediate_outputs" or isinstance(metric, (tuple, list)):
      return
    if isinstance(metric, dict):
      for sub_k, sub_v in metric.items():
        if sub_v is not None:
          self.record_metrics(
              f"{name}/{sub_k}" if name else sub_k,
              sub_v,
              aggregation_fn=aggregation_fn,
              mode=mode,
          )
    else:
      metric = engine_kernels.convert_weighted_metric(metric, sft_utils.WeightedMetric)
      if mode == metrics_module.Mode.TRAIN:
        self._metrics_recorder.buffer_metrics(
            train_step=self.train_step,
            name=name,
            metric=metric,
            aggregation_fn=aggregation_fn,
        )
      else:
        self._eval_metrics_recorder.buffer_metrics(
            train_step=self.train_step,
            name=name,
            metric=metric,
            aggregation_fn=aggregation_fn,
        )

  def get_metrics(self, clear_cache: bool = True) -> engine_types.MetricsBuffer:
    """Returns the most recent step's metrics materialized on host.

    One buffer accumulates per train step. Tunix's `AbstractTrainer` declares a
    single buffer, so callers that want every step must reach for
    `MetricsRecorder.get_metrics_history` instead.

    Args:
      clear_cache: Whether to reset cached metrics after retrieval.

    Returns:
      The newest MetricsBuffer materialized to host NumPy arrays (via a single
      batched `jax.device_get`) with a plain `str` mode. When nothing has been
      recorded this is an empty buffer with `id` set to EMPTY_METRICS_BUFFER_ID,
      not None, matching Tunix's `PeftTrainer.get_metrics`. Callers detect that
      case with `buffer.id == EMPTY_METRICS_BUFFER_ID`; a real buffer's id is
      its train step, which is never negative.
    """
    history = self._metrics_recorder.get_metrics_history(clear_cache=clear_cache)
    if not history:
      return engine_types.MetricsBuffer(id=EMPTY_METRICS_BUFFER_ID)
    if len(history) > 1:
      # Returning only the newest would otherwise drop the rest without a word, which is
      # the silent-loss pattern that produced the fabricated 0.0 in the parity harness.
      logging.warning(
          "get_metrics() is returning the buffer for step %s and dropping %d older buffer(s); "
          "call get_metrics() once per update, or use MetricsRecorder.get_metrics_history() "
          "to read every step.",
          history[-1].id,
          len(history) - 1,
      )
    buf = history[-1]
    weighted_host, scalar_host = jax.device_get((dict(buf.weighted_metrics), dict(buf.scalar_metrics)))
    mode = str(buf.mode.value) if isinstance(buf.mode, enum.Enum) else str(buf.mode)
    return engine_types.MetricsBuffer(
        id=buf.id,
        weighted_metrics=weighted_host,
        scalar_metrics=scalar_host,
        aggregation_fns=dict(buf.aggregation_fns),
        mode=mode,
    )

  # ---------------------------------------------------------------------------
  # Rollout weight conversion & synchronization
  # ---------------------------------------------------------------------------

  def _get_trainable_params_state(self) -> Any:
    """Extracts pure parameter weights from the model, excluding optimizer and RNG state."""
    model = self._state.model if self._state is not None else self._model
    if isinstance(model, nnx.Module):
      return nnx.state(model, nnx.Param)
    return self.model

  def set_target_state(self, target_state: Any) -> None:
    """Stores target state shape/dtype pytree for rollout parameter conversion.

    Args:
      target_state: The target state pytree from the rollout worker.
    """
    self._target_state = target_state

  def set_target_metadata(self, metadata: Any) -> None:
    """Stores the rollout target metadata's state for rollout parameter conversion.

    Replaces `set_target_state`, which is kept for the legacy weight-mapping
    path.

    Args:
      metadata: Rollout target metadata exposing `state`, the target state
        shape/dtype pytree or `None` for target-free conversion.
    """
    self._target_state = metadata.state

  def _clear_staged_state(self) -> None:
    """Clears cached staging metadata and step/generation keys."""
    self._last_staged_step = None
    self._last_staged_delta_key = None
    self._staged_metadata = None

  def set_rollout_mesh_shapes(
      self,
      mesh_shapes: Mapping[str, Sequence[int]] | None,
      *,
      replicate_max_bytes: int = weight_converter.DEFAULT_ALIGN_REPLICATE_MAX_BYTES,
  ) -> None:
    """Configures rollout weight mesh shapes for trainer-side ICI sharding alignment.

    Must be called before the first `prepare_weight_sync()` because Raiden FFI
    locks per-shard buffer byte sizes on round 0.

    Args:
      mesh_shapes: Mapping from parameter key to rollout logical mesh shape
        (positive shards per tensor dimension), or None to disable alignment.
      replicate_max_bytes: Global tensor byte threshold below which unused
        trainer mesh axes are left replicated to match the rollout shard grid.

    Raises:
      ValueError: If `replicate_max_bytes` is invalid or `mesh_shapes` contains
        non-positive/non-integer dims or conflicting duplicate canonical keys.
      RuntimeError: If called with changed settings after the first
        `prepare_weight_sync()` has already created `_raiden_sync`.
    """
    validated_max_bytes = weight_converter.validate_replicate_max_bytes(replicate_max_bytes)
    normalized = weight_converter.normalize_rollout_mesh_shapes(mesh_shapes)
    if self._raiden_sync is not None:
      if (normalized, validated_max_bytes) != (self._rollout_mesh_shapes, self._rollout_replicate_max_bytes):
        raise RuntimeError(
            "set_rollout_mesh_shapes must be called before the first prepare_weight_sync() because Raiden locks shard"
            " sizes on round 0."
        )
      return
    self._rollout_mesh_shapes = normalized
    self._rollout_replicate_max_bytes = validated_max_bytes
    if self._use_weight_converter and self._weight_converter is not None:
      self._weight_converter.set_rollout_mesh_shapes(mesh_shapes, replicate_max_bytes=validated_max_bytes)
    elif normalized is not None:
      logging.info(
          "RLTrainingEngine: use_weight_converter is False; rollout mesh shapes will filter delta layers without"
          " trainer ICI resharding."
      )

  def _check_weight_sync_spec(self, converted_state: Any, timer: _StepTimer) -> list[str]:
    """Returns weight spec mismatches against `_target_state`, or `[]` when disabled or skipped."""
    timer.timings["manifest_check_s"] = 0.0
    if not self._weight_sync_manifest_check:
      return []
    if self._target_state is None:
      if not self._manifest_check_skipped_logged:
        logging.warning(
            "weight_sync_manifest_check is enabled, but target_state is None; skipping sampler weight spec check."
        )
        self._manifest_check_skipped_logged = True
      return []
    with timer.measure("manifest_check_s"):
      ns = weights.Names.MAXTEXT if self._rollout_backend == "maxtext" else weights.Names.HF
      return weights.spec_mismatches(
          weights.leaf_specs(converted_state, names=ns),
          weights.leaf_specs(self._target_state, names=ns),
      )

  def prepare_weight_sync(
      self,
      *,
      sync_request: Any = None,
      staging_transport: str = "raiden",
  ) -> Any:
    """Stages weights for transfer and returns access coordinates.

    Args:
      sync_request: The round's request from Tunix's `WeightSyncCoordinator`, forwarded by
        `TrainerWorker`. Forwarded to `RaidenSynchronizer.d2h` when delta weight sync is
        enabled (`raiden_patch_capacity_fn` is set) so it can read the round's generations.
      staging_transport: Weight staging transport ('raiden' or custom).

    Returns:
      Sequence of WorkUnitMetadata or synchronization endpoints.
    """
    timer = _StepTimer()
    if staging_transport == "raiden":
      try:
        from tunix.rl.weight_sync import raiden_synchronizer  # pylint: disable=g-import-not-at-top,import-outside-toplevel
      except ImportError as exc:
        # Fatal, not a warning: Raiden staging was explicitly requested and cannot be
        # provided. Returning empty metadata instead defers the failure to the caller --
        # `WeightSyncCoordinator` eventually raises "metadata collection returned an empty
        # side", which reports a count from another process and never mentions the missing
        # module, leaving the real cause in this worker's log on another host.
        raise RuntimeError(
            "staging_transport='raiden' requires tunix.rl.weight_sync."
            "raiden_synchronizer, which the installed tunix does not provide. Install a"
            " tunix build that ships it, or select a different staging_transport."
        ) from exc

      delta_key = _extract_delta_request_key(sync_request) if self._raiden_patch_capacity_fn is not None else None
      reuse_staged = (
          self._raiden_sync is not None
          and self._last_staged_step == self.train_step
          and self._staged_metadata is not None
      )
      if reuse_staged and self._raiden_patch_capacity_fn is not None:
        # A retry of the same step carries a new uuid and may carry a new base
        # generation; only reuse when both match and are valid non-zero ints.
        reuse_staged = delta_key is not None and delta_key == self._last_staged_delta_key
      if reuse_staged:
        total_variables = sum(len(m.variables) for m in self._staged_metadata)
        logging.info(
            "TRAINER_WEIGHT_SYNC_TIMING step=prepare_weight_sync train_step=%d transport=%s reused=True"
            " total_s=%.3f work_units=%d variables=%d",
            self.train_step,
            staging_transport,
            timer.elapsed(),
            len(self._staged_metadata),
            total_variables,
        )
        return _with_d2h_s(self._staged_metadata, 0.0)

      with jax.profiler.TraceAnnotation("prepare_weight_sync"):
        # 1. Drain in-flight TPU computations so the weights are fully updated, and drop the
        # previous round's converted tree before converting again, so at most one converted
        # tree is alive at a time. Async checkpoint persistence is not waited for: it overlaps
        # with the conversion and transfer.
        with timer.measure("throttler_wait_s"):
          self._throttler.wait_for_all()

        self._clear_staged_state()
        with timer.measure("purge_buffers_s"):
          self._purge_raiden_buffers()

        # 2. Extract clean trainable parameters
        with timer.measure("convert_s"):
          params_state = self._get_trainable_params_state()

          if self._use_weight_converter:
            converted_state = self._weight_converter.convert(params_state, target_state=self._target_state)
          else:
            # Cast floating-point parameters to bfloat16 before unscanning and staging.
            params_state = jax.tree_util.tree_map(
                lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
                params_state,
            )
            if self._config.scan_layers:
              converted_state = raiden_unscan.unscan_layers(
                  params_state,
                  num_layers=self._config.num_decoder_layers,
                  scan_axis=self._config.param_scan_axis,
                  cycle_interval=self._config.inhomogeneous_layer_cycle_interval,
              )
            else:
              converted_state = params_state

          del params_state

        problems = self._check_weight_sync_spec(converted_state, timer)
        if problems:
          # Drop local reference before raising so traceback frames do not pin the converted tree.
          del converted_state
          raise weights.PlanError("weight_spec_mismatch", problems)

        # 3. Bind parameters to the Raiden transport. Construct the synchronizer
        # once, matching the persistent-instance-per-cycle pattern the rebind
        # optimization depends on.
        with timer.measure("bind_s"):
          if self._raiden_sync is None:
            sync_kwargs: dict[str, Any] = {}
            if self._raiden_patch_capacity_fn is not None:
              patch_fn = self._raiden_patch_capacity_fn
              if self._rollout_mesh_shapes is not None:
                patch_fn = _filter_aligned_patch_capacity_fn(patch_fn, dict(self._rollout_mesh_shapes))
              sync_kwargs["patch_capacity_fn"] = patch_fn
            self._raiden_sync = raiden_synchronizer.RaidenSynchronizer(
                job_name="trainer",
                worker_index=jax.process_index(),
                auto_h2d=False,
                parallelism=4,
                **sync_kwargs,
            )

          self._raiden_sync.bind(converted_state)
          del converted_state

        # 4. Initiate Device-to-Host transfer to stage weights for network transfer.
        with timer.measure("d2h_s"):
          if self._raiden_sync.active:
            if self._raiden_patch_capacity_fn is not None and sync_request is not None:
              self._raiden_sync.d2h(sync_request)
            else:
              self._raiden_sync.d2h()

        timer.timings["checksum_s"] = 0.0
        if is_verify_weights_enabled():
          with timer.measure("checksum_s"):
            logging.info("Source weights checksums: %s", self._raiden_sync.checksums())

        with timer.measure("metadata_s"):
          all_metadata = self._raiden_sync.work_unit_metadata_all()
        all_metadata = _with_d2h_s(all_metadata, float(timer.timings["d2h_s"]))
        total_variables = sum(len(m.variables) for m in all_metadata)

        logging.info(
            "Trainer prepared weight sync for step %d: registered %d work unit(s) with %d variables on mesh %s",
            self.train_step,
            len(all_metadata),
            total_variables,
            all_metadata[0].mesh_axes if all_metadata else (),
        )
        logging.info(
            "TRAINER_WEIGHT_SYNC_TIMING step=prepare_weight_sync train_step=%d transport=%s"
            " throttler_wait_s=%.3f purge_buffers_s=%.3f convert_s=%.3f manifest_check_s=%.3f bind_s=%.3f d2h_s=%.3f"
            " checksum_s=%.3f metadata_s=%.3f total_s=%.3f work_units=%d variables=%d",
            self.train_step,
            staging_transport,
            timer.timings["throttler_wait_s"],
            timer.timings["purge_buffers_s"],
            timer.timings["convert_s"],
            timer.timings["manifest_check_s"],
            timer.timings["bind_s"],
            timer.timings["d2h_s"],
            timer.timings["checksum_s"],
            timer.timings["metadata_s"],
            timer.elapsed(),
            len(all_metadata),
            total_variables,
        )
        self._last_staged_step = self.train_step
        self._last_staged_delta_key = delta_key
        self._staged_metadata = all_metadata
        return all_metadata

    # Unknown transport: raise rather than return empty metadata. A typo would otherwise
    # surface only as the coordinator's "empty side" error, with nothing logged anywhere
    # naming the transport that was actually asked for.
    raise ValueError(f"unknown staging_transport {staging_transport!r}; expected 'raiden'.")

  def release_weight_sync(self, *, sync_request: Any = None) -> Any:
    """Releases staged weight buffers after transfer completion.

    Args:
      sync_request: The round's request, forwarded by Tunix's `TrainerWorker`. Unused.
    """
    del sync_request
    timer = _StepTimer()
    self._clear_staged_state()
    timer.timings["purge_buffers_s"] = 0.0
    purged_leaves = 0
    if self._raiden_sync:
      # Read while the converted tree is still bound; releasing it resets what the metrics describe.
      logging.vlog(1, "Trainer Raiden metrics: %s", self._raiden_sync.metrics())
      with timer.measure("purge_buffers_s"):
        purged_leaves = self._purge_raiden_buffers()
    logging.info(
        "TRAINER_WEIGHT_SYNC_TIMING step=release_weight_sync train_step=%d purge_buffers_s=%.3f"
        " purged_leaves=%d total_s=%.3f",
        self.train_step,
        timer.timings["purge_buffers_s"],
        purged_leaves,
        timer.elapsed(),
    )
    return True

  def _purge_raiden_buffers(self) -> int:
    """Drops the converted tree bound to the Raiden synchronizer.

    `bind()` keeps references to the converted arrays until the next `bind()`,
    so without this the previous round's tree stays alive while the next one is
    converted. Staged `jax.Array` buffers not aliased by live model parameters
    are freed directly via `.delete()` rather than running `gc.collect()`.

    Returns:
      The number of array references released.
    """
    if self._raiden_sync is None:
      return 0
    staged_arrays: list[jax.Array] = []
    for arr in self._raiden_sync.arrays:
      raw = arr.get_value() if isinstance(arr, nnx.Variable) else arr
      if isinstance(raw, jax.Array) and not raw.is_deleted():
        staged_arrays.append(raw)
    released = self._raiden_sync.release_buffers()
    if staged_arrays:
      live_ids: set[int] = set()
      for tree in (self._params_pure, self._get_trainable_params_state()):
        if tree is None:
          continue
        leaves = jax.tree_util.tree_leaves(tree, is_leaf=lambda x: isinstance(x, nnx.Variable))
        for leaf in leaves:
          val = leaf.get_value() if isinstance(leaf, nnx.Variable) else leaf
          live_ids.add(id(val))
      seen_ids: set[int] = set()
      for raw in staged_arrays:
        obj_id = id(raw)
        if obj_id in live_ids or obj_id in seen_ids:
          continue
        seen_ids.add(obj_id)
        if not raw.is_deleted():
          raw.delete()
    return released

  def close(self) -> None:
    """Closes the trainer, writes buffered metrics and final checkpoint."""
    if self._profiler is not None:
      self._profiler.close(blocking_object=self._read_state_pure() if self._state is not None else None)

    if self._raiden_sync:
      if hasattr(self._raiden_sync, "close"):
        self._raiden_sync.close()
      self._raiden_sync = None
    self._clear_staged_state()

    try:
      super().close()
    finally:
      try:
        self._throttler.cleanup()
      finally:
        try:
          self._metrics_recorder.cleanup()
        finally:
          self._metrics_logger.cleanup()
