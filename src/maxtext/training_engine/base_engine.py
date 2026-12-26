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

"""Core step-level training engine interface shared across MaxText training workflows.

Defines the three-class training engine hierarchy:

- `BaseTrainingEngine` (`base_engine.py`): core compiled step execution (`fwd_bwd`,
  `accumulate`, `update`, `eval_step`, `fwd_only`), gradient accumulation, sharding/Zero-1,
  optimizer host offload, and a thin checkpointing seam.
- `PreTrainingEngine` (`pretrain_engine.py`): pre-training specialization built on
  `BaseTrainingEngine`.
- `RLTrainingEngine` (`rl_engine.py`, subclassed by `MaxTextTrainingEngine` in
  `maxtext_engine.py`): RL specialization conforming to
  `tunix.rl.train.AbstractTrainer`, owning `TunixMaxTextAdapter`,
  `with_gen_model_input_fn`, `MicroStepProfiler`,
  `MetricsRecorder`/`MetricsLogger`/`get_metrics`, `InflightThrottler`, and rollout
  weight conversion/sync.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
from typing import Any, TypeVar

import jax
from maxtext.common import train_state_nnx

_EngineT = TypeVar("_EngineT", bound="BaseTrainingEngine")


class BaseTrainingEngine:
  """Core step engine shared by `PreTrainingEngine` and `RLTrainingEngine`.

  Owns the single compiled XLA execution path (`fwd_bwd`, `accumulate`, `update`,
  `eval_step`, `fwd_only`), NNX model/optimizer state lifecycle, gradient accumulation,
  mesh/Zero-1 sharding, optimizer host offload, and a thin Orbax checkpointing seam.
  """

  @classmethod
  def from_configs(
      cls: type[_EngineT],
      model_cfg: Any,
      train_cfg: Any,
      mesh: jax.sharding.Mesh | None = None,
  ) -> _EngineT:
    """Constructs an engine from typed Python configs (`ModelConfig`, `TrainingConfig`).

    Shared across `PreTrainingEngine`, `AbstractMaxTextEngine`, and `RLTrainingEngine`.
    Validates config compatibility against the mesh shape, derives the mesh when omitted,
    and initializes the model and optimizer without requiring a YAML config file.
    """
    raise NotImplementedError(f"{cls.__name__}.from_configs is not implemented yet.")

  # ---------------------------------------------------------------------------
  # State & accumulation properties
  # ---------------------------------------------------------------------------

  @property
  def model(self) -> Any:
    """Returns the NNX model instance."""
    raise NotImplementedError

  @model.setter
  def model(self, new_model: Any) -> None:
    """Replaces the NNX model instance and resets compiled state and accumulation."""
    raise NotImplementedError

  @property
  def optimizer(self) -> Any:
    """Returns the NNX optimizer instance."""
    raise NotImplementedError

  @optimizer.setter
  def optimizer(self, new_optimizer: Any) -> None:
    """Replaces the NNX optimizer instance and resets compiled state and accumulation."""
    raise NotImplementedError

  @property
  def state(self) -> train_state_nnx.TrainStateNNX:
    """Returns the current `TrainStateNNX`, creating it on first access."""
    raise NotImplementedError

  @state.setter
  def state(self, new_state: Any) -> None:
    """Replaces the `TrainStateNNX` (syncing `model` and `optimizer`) and resets compiled state."""
    raise NotImplementedError

  @property
  def train_step(self) -> int:
    """Returns the current optimizer step index."""
    raise NotImplementedError

  @train_step.setter
  def train_step(self, step: int) -> None:
    """Sets the current optimizer step index."""
    raise NotImplementedError

  @property
  def micro_step_count(self) -> int:
    """Returns the number of micro-batches accumulated within the current step."""
    raise NotImplementedError

  @property
  def total_micro_steps(self) -> int:
    """Returns the total number of micro-steps folded in over this engine's lifetime."""
    raise NotImplementedError

  @property
  def has_accumulated_grads(self) -> bool:
    """Returns True if gradients are currently accumulated and waiting for `update()`."""
    raise NotImplementedError

  def reset_accumulation(self) -> None:
    """Discards any gradients and per-micro-step state accumulated within the current step."""
    raise NotImplementedError

  # ---------------------------------------------------------------------------
  # Callback configuration
  # ---------------------------------------------------------------------------

  def with_loss_fn(self: _EngineT, customized_fn: Callable[..., Any], has_aux: bool = False) -> _EngineT:
    """Sets the loss callable used by `fwd_bwd` and `eval_step`, invalidating compiled kernels."""
    raise NotImplementedError

  def with_fwd_only_fn(self: _EngineT, fn: Callable[..., Any]) -> _EngineT:
    """Sets the read-only callback executed by `fwd_only`, invalidating cached forward-only JIT."""
    raise NotImplementedError

  # ---------------------------------------------------------------------------
  # Compilation & AOT
  # ---------------------------------------------------------------------------

  def compile(
      self,
      dummy_data: Any = None,
      compiler_options: dict[str, Any] | None = None,
  ) -> None:
    """Lowers and compiles step kernels ahead of time, or defers until the first batch if `dummy_data` is None."""
    raise NotImplementedError

  def compile_kernels(
      self,
      dummy_data: Any,
      compiler_options: dict[str, Any] | None = None,
  ) -> dict[str, jax.stages.Compiled]:
    """Lowers and compiles `('fwd_bwd', 'accumulate', 'update')` for `dummy_data` and returns them keyed by name."""
    raise NotImplementedError

  # ---------------------------------------------------------------------------
  # Step execution
  # ---------------------------------------------------------------------------

  def fwd_bwd(self, payload: Any) -> jax.Array:
    """Executes one forward/backward micro-step and accumulates gradients without applying an update."""
    raise NotImplementedError

  def update(self) -> int:
    """Applies the accumulated gradients as a single optimizer step and returns the new `train_step`."""
    raise NotImplementedError

  @contextlib.contextmanager
  def eval_context(self) -> Iterator[None]:
    """Context manager scoping evaluation steps without mutating training accumulation state."""
    raise NotImplementedError
    yield  # pylint: disable=unreachable  # pragma: no cover

  def eval_step(self, payload: Any) -> None:
    """Runs one evaluation forward pass on `payload` without mutating parameters or gradient buffers."""
    raise NotImplementedError

  def fwd_only(self, payload: Any) -> Any:
    """Runs the callback registered via `with_fwd_only_fn` on a read-only eval-mode model copy."""
    raise NotImplementedError

  # ---------------------------------------------------------------------------
  # Checkpointing & lifecycle
  # ---------------------------------------------------------------------------

  def save_checkpoint(
      self,
      metadata: Any = None,
      *,
      step: int | None = None,
      force: bool = False,
  ) -> None:
    """Saves a checkpoint at a step boundary (`micro_step_count == 0`)."""
    raise NotImplementedError

  def restore_checkpoint(self, *, step: int | None = None) -> Any:
    """Restores a checkpoint and returns its stored metadata, or None if unavailable."""
    raise NotImplementedError

  def close(self) -> None:
    """Flushes pending work and releases resources owned by this engine."""
    raise NotImplementedError
