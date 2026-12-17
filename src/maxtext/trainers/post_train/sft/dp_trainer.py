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

"""Runs Tunix ``PeftTrainer.train()`` with a record-level DP step for MaxText DP-SFT.

Wires the ``dp_sft`` contract into the production SFT loop:

1. ``build_dp_plan``: ``dp_sft.build_dp_sft_execution_plan(config, batch_axis_name="data", param_specs, mesh)``.
2. Train step: ``dp_sft.make_dp_clipped_grad_fn(graphdef, config, dp_plan)`` on every padded Poisson batch.
3. Optimizer: ``optax.chain(dp_plan.noise_addition_transform, dp_step_monitor(dp_plan), base_optimizer)``.

``MaxTextDPPeftTrainer`` keeps Tunix's loop (metrics, hooks, profiling) and fails closed instead of silently
training without DP:

* Tunix's default train step never runs; only the DP step is jitted.
* ``dp_step_monitor`` sits right after the noise transform. It refuses any update whose gradients did not come from
  the plan's clipped-gradient function (checked when the step is traced) and counts DP updates; ``train()`` raises
  unless that count equals the number of trainer steps.
* Each training batch must carry ``is_padding_example``, be the sampler's batch for the trainer's current step, and
  fall within the ``steps`` the privacy accounting covers.
* ``dp_checkpoint.DPCheckpointManager`` replaces Tunix's checkpoint manager: every checkpoint holds the LoRA weights,
  the optimizer and noise state, and the sampler key and position, and a resumed run restores all of them or refuses.
  It continues the noise and batch sequences instead of drawing them again.

Nothing computed from raw per-example values (``AuxiliaryOutput``: losses, gradient norms, token counts) leaves the
step: Tunix receives a training loss of 0 and the norm of the privatized gradient. Evaluate the trained adapter on
held-out data.
"""

from collections.abc import Mapping
import dataclasses
import os
from typing import Any, NamedTuple, Protocol, override

from flax import nnx
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.trainers.post_train.sft import dp_checkpoint
from maxtext.trainers.post_train.sft import dp_sft
from maxtext.utils import max_logging
import numpy as np
import optax
from tunix.sft import metrics_logger
from tunix.sft import peft_trainer

PADDING_KEY = "is_padding_example"
# Secret sampler key size in uint32 words (256 bits); the sampler requires at least 128 bits.
_SAMPLER_KEY_WORDS = 8
_MIN_SAMPLER_KEY_WORDS = 4


def generate_secret_key(num_words: int = _SAMPLER_KEY_WORDS) -> np.ndarray:
  """Returns ``num_words`` uint32 words of OS entropy, identical on every process.

  Process 0 reads ``os.urandom`` and broadcasts the words, so every host draws the same batches. The result is a
  secret (sampling must be hidden for privacy amplification by subsampling): never log it or derive it from config.

  Args:
    num_words: Number of 32-bit words, at least 4.

  Returns:
    A ``np.uint32`` array of shape ``(num_words,)``.
  """
  if num_words < _MIN_SAMPLER_KEY_WORDS:
    raise ValueError(f"A secret sampler key needs at least {_MIN_SAMPLER_KEY_WORDS} words, got {num_words}.")
  if jax.process_index() == 0:
    words = np.frombuffer(os.urandom(4 * num_words), dtype=np.uint32).copy()
  else:
    words = np.zeros((num_words,), dtype=np.uint32)
  if jax.process_count() > 1:
    words = np.asarray(multihost_utils.broadcast_one_to_all(words), dtype=np.uint32)
  return words


class DPStepMonitorState(NamedTuple):
  """Optimizer-chain state of ``dp_step_monitor``.

  Attributes:
    dp_steps: Number of DP updates applied so far.
    privatized_grad_norm: Global L2 norm of the last privatized gradient (post-processing of the DP output).
  """

  dp_steps: jax.Array
  privatized_grad_norm: jax.Array


@dataclasses.dataclass(frozen=True)
class ClippedGradCertificate:
  """Marks gradients returned by the per-example clipped-gradient function of ``plan``."""

  plan: Any


def dp_step_monitor(dp_plan: Any) -> optax.GradientTransformationExtraArgs:
  """Pass-through transform for the slot after ``dp_plan.noise_addition_transform`` that proves every update is DP.

  ``update(..., dp_clipped_grads=ClippedGradCertificate(dp_plan))`` returns the (already privatized) updates
  unchanged and counts the step. Without a certificate for ``dp_plan`` it raises while the step is traced, so a code
  path that feeds ordinary batch gradients into the DP optimizer cannot compile.

  Args:
    dp_plan: The execution plan whose clipped gradients this optimizer accepts.

  Returns:
    The monitor transformation.
  """

  def init_fn(params):
    del params
    return DPStepMonitorState(dp_steps=jnp.zeros((), jnp.int32), privatized_grad_norm=jnp.zeros((), jnp.float32))

  def update_fn(updates, state, params=None, *, dp_clipped_grads=None, **extra_args):
    del params, extra_args
    if not isinstance(dp_clipped_grads, ClippedGradCertificate) or dp_clipped_grads.plan is not dp_plan:
      raise ValueError(
          "The DP-SFT optimizer only accepts gradients from dp_sft.make_dp_clipped_grad_fn of its own plan; refusing"
          " an update that would bypass per-example clipping."
      )
    norm = optax.global_norm(jax.tree.map(lambda u: u.astype(jnp.float32), updates))
    return updates, DPStepMonitorState(dp_steps=state.dp_steps + 1, privatized_grad_norm=norm)

  return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def _hide_certificate(tx: optax.GradientTransformation) -> optax.GradientTransformationExtraArgs:
  """Keeps ``dp_clipped_grads`` from the base optimizer, whose transforms may pass extra arguments on to others."""
  tx = optax.with_extra_args_support(tx)

  def update_fn(updates, state, params=None, *, dp_clipped_grads=None, **extra_args):
    del dp_clipped_grads
    return tx.update(updates, state, params, **extra_args)

  return optax.GradientTransformationExtraArgs(tx.init, update_fn)


def find_monitor_state(opt_state: Any) -> DPStepMonitorState:
  """Returns the unique ``DPStepMonitorState`` in an optimizer state."""
  found = [
      node
      for node in jax.tree.leaves(opt_state, is_leaf=lambda x: isinstance(x, DPStepMonitorState))
      if isinstance(node, DPStepMonitorState)
  ]
  if len(found) != 1:
    raise ValueError(f"Expected exactly one DPStepMonitorState in the optimizer state, found {len(found)}.")
  return found[0]


def _host_scalar(value: jax.Array) -> int:
  """Fetches a replicated scalar, also when it spans non-addressable devices (multi-host)."""
  if isinstance(value, jax.Array) and not value.is_fully_addressable:
    value = value.addressable_shards[0].data
  return int(np.asarray(jax.device_get(value)))


def build_dp_plan(
    config: pyconfig.HyperParameters,
    model: nnx.Module,
    mesh: jax.sharding.Mesh,
) -> tuple[Any, dp_sft.MaxTextDPCalibration]:
  """Contract call 1: calibrates the DP plan for ``model``'s LoRA weights, with examples split over ``data``."""
  nnx.pop(model, nnx.Intermediate)
  _, lora_params, _ = nnx.split(model, nnx.LoRAParam, ...)
  if not jax.tree.leaves(lora_params):
    raise ValueError("use_dp_sft=True trains LoRA weights only, but the model has none; check lora.lora_module_path.")
  # Plain arrays, not LoRAParam variables: nnx.Optimizer hands the noise transform pure gradient trees.
  param_specs = jax.tree.map(lambda x: x.sharding.spec, nnx.as_pure(lora_params))
  dp_plan, calibration = dp_sft.build_dp_sft_execution_plan(
      config, batch_axis_name="data", param_specs=param_specs, mesh=mesh
  )
  max_logging.log(
      f"DP-SFT plan: epsilon={calibration.epsilon} (verified {calibration.verified_epsilon:.4f})"
      f" delta={calibration.delta} sigma={calibration.noise_multiplier:.4f} C={calibration.l2_clip_norm}"
      f" bands={calibration.num_bands} q={calibration.sampling_prob:.6g} E[B]={calibration.expected_batch_size}"
      f" T={calibration.iterations} adjacency={calibration.neighboring_relation}"
  )
  return dp_plan, calibration


class DPBatchSampler(Protocol):
  """What the trainer needs from the DP Poisson sampler (``hooks.SFTDataHooks.dp_sampler``)."""

  @property
  def last_step(self) -> int | None:
    """Step of the batch most recently handed out (``None`` before the first)."""

  def set_secret_key(self, key: np.ndarray) -> None:
    """Sets the secret key the batch indices are drawn from."""

  def get_state(self) -> dict[str, Any]:
    """JSON-serializable position, with ``step``: the number of batches handed out."""

  def set_state(self, state: dict[str, Any]) -> None:
    """Resumes from ``get_state`` of the run that used the same key."""


def _refuse_non_dp_train_step(*args, **kwargs):
  del args, kwargs
  raise ValueError("The non-DP Tunix train step must never run under use_dp_sft=True.")


class MaxTextDPPeftTrainer(peft_trainer.PeftTrainer):
  """Tunix ``PeftTrainer`` whose every optimizer update is a per-example clipped, noised DP-LoRA step."""

  supports_sequence_packing = False

  def __init__(
      self,
      model: nnx.Module,
      optimizer: optax.GradientTransformation,
      training_config: peft_trainer.TrainingConfig,
      mt_config: pyconfig.HyperParameters,
      dp_plan: Any,
      dp_calibration: dp_sft.MaxTextDPCalibration,
      dp_sampler: DPBatchSampler,
  ):
    """Initializes the trainer.

    Args:
      model: MaxText NNX model with LoRA applied.
      optimizer: The base optimizer (e.g. AdamW). The plan's noise transform is chained in front of it.
      training_config: Tunix training config; ``max_steps`` must equal the accounted ``steps``. With a
        ``checkpoint_root_directory``, the trainer saves DP checkpoints there and resumes from the latest one.
      mt_config: MaxText config with ``use_dp_sft=True``.
      dp_plan: Execution plan from ``build_dp_plan``.
      dp_calibration: The calibration returned with ``dp_plan``; a checkpoint only resumes a run calibrated alike.
      dp_sampler: The Poisson sampler feeding ``train()``. It receives a fresh secret key here, or the saved key and
        position when the trainer resumes from a checkpoint.
    """
    if not mt_config.use_dp_sft:
      raise ValueError("MaxTextDPPeftTrainer requires use_dp_sft=True.")
    if training_config.get_with_default("gradient_accumulation_steps", 1) not in (None, 1):
      raise ValueError("Gradient accumulation would add noise per micro-step; use dp_microbatch_size instead.")
    if training_config.max_seq_tokens_per_device is not None:
      raise ValueError("Sequence packing puts several records in one row and breaks per-example DP.")
    if training_config.max_steps != mt_config.steps:
      raise ValueError(f"Tunix max_steps={training_config.max_steps} must equal the accounted steps={mt_config.steps}.")
    if mt_config.attention != "dot_product":
      # Per-example gradients run the model on one example at a time, and the TPU flash attention kernel (which
      # "autoselected" picks on TPU for sequences of 128 tokens or more) cannot shard a batch of one example.
      raise ValueError(
          f"attention={mt_config.attention!r} is not supported under use_dp_sft=True; set attention=dot_product."
      )
    # Tunix's checkpoint manager is off: it would restore the weights apart from the noise and sampler state. The
    # sampler places every batch leaf with P("data"); matching it keeps Tunix's shard_input a no-op. Contract call 3:
    # the noise state (and the monitor's DP step count) live in the optimizer state.
    super().__init__(
        model,
        optax.chain(dp_plan.noise_addition_transform, dp_step_monitor(dp_plan), _hide_certificate(optimizer)),
        dataclasses.replace(training_config, checkpoint_root_directory=None, data_sharding_axis=("data",)),
    )
    self.mt_config = mt_config
    self.dp_plan = dp_plan
    self.dp_sampler = dp_sampler
    # A resumed run must continue the accounting of the same mechanism, and its noise state (for BandMF, the buffer of
    # past noise) only fits the same noise scale, clipping norm, normalization and strategy.
    self._mechanism = {
        "dp_event": repr(dp_plan.dp_event),
        "neighboring_relation": str(dp_plan.neighboring_relation),
        "noise_multiplier": dp_calibration.noise_multiplier,
        "l2_clip_norm": dp_calibration.l2_clip_norm,
        "expected_batch_size": dp_calibration.expected_batch_size,
        "strategy_coeffs": list(dp_calibration.strategy_coeffs),
    }
    self._dp_checkpoints = dp_checkpoint.DPCheckpointManager(training_config, self._dp_run_state)
    self.checkpoint_manager = self._dp_checkpoints
    self._sampler_key = self._restore_or_start()

  def _restore_or_start(self) -> np.ndarray:
    """Restores the latest DP checkpoint, if any, and gives the sampler its key; returns the key."""
    step = self._dp_checkpoints.latest_step()
    if step is None:
      key = generate_secret_key()
      self.dp_sampler.set_secret_key(key)
      return key
    run_state = self._dp_checkpoints.restore_dp_state(step, self.model, self.optimizer, self._mechanism)
    # The key goes in first: the sampler only accepts a position saved for the draws of this key.
    self.dp_sampler.set_secret_key(run_state.sampler_key)
    self.dp_sampler.set_state(dict(run_state.sampler_state))
    executed = self.dp_steps_executed()
    if not executed == run_state.sampler_state["step"] == step:
      raise ValueError(
          f"Refusing to resume DP-SFT from step {step}: its optimizer recorded {executed} DP updates and its sampler"
          f" {run_state.sampler_state['step']} batches."
      )
    self._train_steps = self._iter_steps = step
    max_logging.log(f"DP-SFT: resumed from the checkpoint after {step} DP updates.")
    return run_state.sampler_key

  def _dp_run_state(self, step: int) -> dp_checkpoint.DPRunState:
    """Returns the host-side DP state to checkpoint after ``step`` updates, if the run is consistent."""
    sampler_state = self.dp_sampler.get_state()
    executed = self.dp_steps_executed()
    if not executed == step == self._train_steps == sampler_state["step"]:
      raise RuntimeError(
          f"Refusing to checkpoint step {step}: the optimizer recorded {executed} DP updates, the trainer is at step"
          f" {self._train_steps} and the sampler has drawn {sampler_state['step']} batches."
      )
    return dp_checkpoint.DPRunState(self._sampler_key, sampler_state, self._mechanism)

  def dp_steps_executed(self) -> int:
    """Number of DP updates recorded in the optimizer state (synchronizes with the device)."""
    return _host_scalar(find_monitor_state(nnx.as_pure(self.optimizer.opt_state)).dp_steps)

  @override
  def _train_step(self, model, optimizer, grad_accumulator, inputs, is_update_step):
    return _refuse_non_dp_train_step()

  @override
  def create_train_step_fn(self):
    """Returns the DP train step (contract call 2) that Tunix jits; replaces the default step."""
    nnx.pop(self.model, nnx.Intermediate)
    graphdef, _, _ = nnx.split(self.model, nnx.LoRAParam, ...)
    clipped_grad_fn = dp_sft.make_dp_clipped_grad_fn(graphdef, self.mt_config, self.dp_plan)
    certificate = ClippedGradCertificate(plan=self.dp_plan)
    gen_model_input_fn = self.gen_model_input_fn

    def dp_train_step(model, optimizer, grad_accumulator, inputs, is_update_step):
      # Every DP step is an update: gradient accumulation is refused in __init__.
      del grad_accumulator, is_update_step
      batch = dict(gen_model_input_fn(inputs))
      is_padding = batch.pop(PADDING_KEY)
      nnx.pop(model, nnx.Intermediate)
      _, lora_params, rest = nnx.split(model, nnx.LoRAParam, ...)
      # The AuxiliaryOutput holds raw per-example losses and norms: discard it inside the step.
      clipped_grads, _ = clipped_grad_fn(lora_params, batch, rest, is_padding_example=is_padding)
      optimizer.update(model, clipped_grads, dp_clipped_grads=certificate)
      # Zero, not NaN: MaxText aborts on a NaN training loss.
      return jnp.zeros((), jnp.float32), None, find_monitor_state(optimizer.opt_state).privatized_grad_norm[...]

    return dp_train_step

  @override
  def _prepare_inputs(self, input_data: Any) -> Any:
    """Host-side checks before every training batch reaches the DP step."""
    if self._mode != metrics_logger.Mode.TRAIN:
      return input_data
    if not isinstance(input_data, Mapping) or PADDING_KEY not in input_data:
      raise ValueError(f"DP-SFT training batches must come from the DP Poisson sampler and carry {PADDING_KEY!r}.")
    if self._train_steps >= self.mt_config.steps:
      raise ValueError(f"DP step {self._train_steps} is beyond the {self.mt_config.steps} steps the accounting covers.")
    if self.dp_sampler.last_step != self._train_steps:
      raise ValueError(
          f"Sampler/trainer desync: the batch was drawn for step {self.dp_sampler.last_step}, the trainer is at step"
          f" {self._train_steps}."
      )
    return input_data

  @override
  def train(self, train_ds, eval_ds=None, skip_jit: bool = False, *, cache_nnx_graph: bool = True) -> None:
    """Runs Tunix's loop with the DP step, then fails closed unless every update was a DP update."""
    super().train(train_ds, eval_ds, skip_jit, cache_nnx_graph=cache_nnx_graph)
    executed = self.dp_steps_executed()
    if executed != self._train_steps:
      raise RuntimeError(
          f"The optimizer recorded {executed} DP updates but the trainer took {self._train_steps} steps: some updates"
          " did not go through the DP step."
      )
    max_logging.log(f"DP-SFT: all {executed} updates were per-example clipped and noised.")
