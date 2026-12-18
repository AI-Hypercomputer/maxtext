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

"""Trainer abstractions.

Defines the core RL trainer interface (`AbstractTrainingEngine`), re-exports
Tunix-free core types (`MetricsBuffer`, `TrainingConfig`) from `engine_types`,
and re-exports Tunix's runtime trainer data types (`WeightedMetric`,
`LossOutput`, `TrainerPayload`, `RLTrainerPayload`) through `__all__` so that
RL callers and Tunix share one class object per type.

Note: this module imports Tunix and therefore belongs to MaxText's
post-training dependency bundle (`google-tunix`, declared in
`tpu-post-train-requirements.txt`). Helpers that do not need Tunix should import
the Tunix-free types from `engine_types` instead.
"""

from __future__ import annotations

import abc
from collections.abc import Callable
from typing import Any

import jax
# `MetricsBuffer` and `TrainingConfig` live Tunix-free in `engine_types` and are
# re-exported here so `abstract_engine` callers see the same class objects.
#
# The Tunix data types below are re-exported directly from Tunix rather than
# aliased from local copies because RL training is driven by Tunix's
# TrainerWorker, whose loss functions return `tunix.sft.utils.LossOutput` and
# whose payloads arrive as `tunix.rl.common.datatypes.RLTrainerPayload`. Sharing
# Tunix's exact class objects makes `isinstance` checks pass by construction
# (`test_shared_types_are_tunix_classes`). Tunix-free callers construct
# `engine_types.WeightedMetric` / `engine_types.LossOutput`, which
# `MaxTextTrainingEngine` normalizes to `tunix.sft.utils` at the engine
# boundary.
#
# `RLTrainerPayload` is re-exported alongside `TrainerPayload` because
# `TrainerPayload` is an empty base and payload arrays live on subclasses such
# as the prompt/completion-split `RLTrainerPayload`.
#
# WeightedMetric must come from `tunix.sft.utils`, NOT from a same-named class
# elsewhere in Tunix whose `compute()` and `compute_scale()` raise
# NotImplementedError.
#
# `__all__` below declares these re-exports part of this module's public
# surface, which keeps pylint from reporting them as unused imports. Do not use
# the redundant-alias form (`X as X`) instead: MaxText's pylint config does not
# recognize that convention and reports `C0414 useless-import-alias` for every
# one of them.
from maxtext.training_engine.engine_types import MetricsBuffer
from maxtext.training_engine.engine_types import TrainingConfig
from tunix.rl.common.datatypes import RLTrainerPayload
from tunix.rl.common.datatypes import TrainerPayload
from tunix.sft.utils import LossOutput
from tunix.sft.utils import WeightedMetric

__all__ = [
    "AbstractTrainingEngine",
    "LossOutput",
    "MetricsBuffer",
    "RLTrainerPayload",
    "TrainerPayload",
    "TrainingConfig",
    "WeightedMetric",
]


class AbstractTrainingEngine(abc.ABC):
  """Core trainer interface executing model updates and checkpointing.

  The Trainer owns the model weights in accelerator HBM and executes forward/
  backward passes, weight updates, evaluation steps, and checkpoint saving/
  restoring.
  """

  @abc.abstractmethod
  def __init__(self, training_config: TrainingConfig) -> None:
    """Initializes the Trainer based on the training configuration.

    Args:
      training_config: Training hyperparameters and runtime configuration.
    """

  @abc.abstractmethod
  def with_loss_fn(self, customized_fn: Callable[..., Any], has_aux: bool = False) -> "AbstractTrainingEngine":
    """Updates the trainer's loss function.

    Args:
      customized_fn: Custom loss function callable.
      has_aux: Whether `customized_fn` returns auxiliary output alongside the loss.

    Returns:
      self, for chaining.
    """

  @abc.abstractmethod
  def with_gen_model_input_fn(self, gen_model_input_fn: Callable[[Any], dict[str, Any]]) -> "AbstractTrainingEngine":
    """Sets the last-mile adapter mapping a payload to the loss fn's kwargs.

    This adapter enables the trainer to accept arbitrary payloads (SFT, RL,
    etc.) by transforming them into kwargs for the loss function via
    `gen_model_input_fn(payload)`.
    Args:
      gen_model_input_fn: Maps a payload to a dict of loss-fn keyword arguments.

    Returns:
      self, for chaining.
    """

  @abc.abstractmethod
  def compile(self, dummy_data: TrainerPayload | None = None) -> None:
    """Triggers JAX compilation. `with_loss_fn` must be called first.

    Args:
      dummy_data: Payload with representative shapes used for JAX tracing.
    """

  @abc.abstractmethod
  def fwd_bwd(self, payload: TrainerPayload) -> jax.Array:
    """Executes forward and backward passes.

    Metrics are cached to overlap train steps.

    Args:
      payload: Packed micro-batch payload for training.

    Returns:
      An un-donated scalar on-device array tracking completion of this pass.
    """

  @abc.abstractmethod
  def update(self) -> int:
    """Executes a model weight update step using accumulated gradients.

    Returns:
      The train step count after the update.
    """

  @abc.abstractmethod
  def eval_step(self, payload: TrainerPayload) -> None:
    """Executes one evaluation step on the given payload.

    Args:
      payload: Packed micro-batch payload for evaluation.
    """

  @abc.abstractmethod
  def with_fwd_only_fn(self, fn: Callable[..., Any]) -> "AbstractTrainingEngine":
    """Sets the read-only callback `fwd_only` runs; the forward-only counterpart of `with_loss_fn`.

    Args:
      fn: Called as `fn(model, payload)` under `jax.jit`, where `model` is a
        read-only copy of the trainer model on which `model.eval()` has been
        called (setting `nnx.Dropout.deterministic=True` unless overridden by
        the model's call-time flags) and `payload` is the input payload with
        host `metadata` stripped and array leaves sharded on the engine's data
        axis. Must return a pytree of arrays.

    Returns:
      self, for chaining.
    """

  @abc.abstractmethod
  def fwd_only(self, payload: TrainerPayload) -> Any:
    """Read-only.

    Runs the registered `with_fwd_only_fn` callback on a read-only `eval()`-mode
    model copy and sharded `payload`.

    The engine owns model access, JIT compilation/caching, and sharding on its
    data axis; `fn` owns the computation and must not mutate trainer state.
    Committed `jax.Array` leaves in `payload` whose sharding differs from the
    engine's data sharding raise `ValueError` at the `jax.jit` boundary.

    Args:
      payload: The input payload to prepare and shard.

    Returns:
      The pytree of arrays returned by `fn`.

    Raises:
      ValueError: If `with_fwd_only_fn` has not been called.
    """

  @abc.abstractmethod
  def save_checkpoint(self, metadata: Any = None, *, step: int | None = None, force: bool = False) -> None:
    """Forces the trainer to serialize its state (model + optimizer).

    Args:
      metadata: Checkpoint identifier or UUID metadata pytree.
      step: Step to save under. If None, the implementation derives it.
      force: Save even if the checkpoint policy would skip this step.
    """

  @abc.abstractmethod
  def restore_checkpoint(self, *, step: int | None = None) -> Any:
    """Restores state from a checkpoint and returns the metadata pytree.

    The returned metadata (e.g., global_step) matches what was stored in
    save_checkpoint.

    Args:
      step: Checkpoint step to restore. If None, restores the latest checkpoint.

    Returns:
      The metadata PyTree stored with the checkpoint.
    """

  @abc.abstractmethod
  def get_metrics(self, clear_cache: bool = True) -> MetricsBuffer:
    """Returns cached metrics on host and optionally clears the metrics cache.

    Args:
      clear_cache: Whether to reset cached metrics after retrieval.

    Returns:
      The accumulated MetricsBuffer materialized on the host (NumPy arrays and
      a plain `str` mode) so RPC/wire callers do not need framework-specific
      device-to-host transfers.
    """

  @abc.abstractmethod
  def prepare_weight_sync(self, *, sync_request: Any = None) -> Any:
    """Stages weights for transfer and returns metadata/coordinates.

    Args:
      sync_request: The round's request from Tunix's `WeightSyncCoordinator`.

    Returns:
      Synchronization endpoints or file coordinates for weight transfer.
    """

  @abc.abstractmethod
  def release_weight_sync(self, *, sync_request: Any = None) -> Any:
    """Releases staged weight buffers after transfer completion.

    Args:
      sync_request: The round's request from Tunix's `WeightSyncCoordinator`.
    """

  @property
  @abc.abstractmethod
  def train_step(self) -> int:
    """Returns the current training step integer."""

  @abc.abstractmethod
  def close(self) -> None:
    """Cleans up engine resources and blocks until async saves complete."""
