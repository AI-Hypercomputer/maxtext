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
import dataclasses
import functools
from typing import Any, TypeVar

from absl import logging
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from maxtext.common import train_state_nnx
from maxtext.m3.infra import offload as m3_offload
from maxtext.training_engine import engine_sharding

_EngineT = TypeVar("_EngineT", bound="BaseTrainingEngine")


class BaseTrainingEngine:
  """Core step engine shared by `PreTrainingEngine` and `RLTrainingEngine`.

  Owns the single compiled XLA execution path (`fwd_bwd`, `accumulate`, `update`,
  `eval_step`, `fwd_only`), NNX model/optimizer state lifecycle, gradient accumulation,
  mesh/Zero-1 sharding, optimizer host offload, and a thin Orbax checkpointing seam.
  """

  def __init__(
      self,
      config: Any,
      mesh: jax.sharding.Mesh | None = None,
      *,
      freeze_mask_fn: Callable[[Any], Any] | None = None,
  ) -> None:
    """Initializes base engine state, accumulation buffers, and compilation caches."""
    self._config = config
    self._mesh: jax.sharding.Mesh | None = mesh
    self._model: Any = None
    self._optimizer: Any = None
    self._state: train_state_nnx.TrainStateNNX | None = None
    self._train_step: int = 0
    self._total_micro_steps: int = 0
    self._micro_step_count: int = 0
    self._cached_losses: list[Any] = []
    self._accumulated_grads: Any = None
    self._accumulated_denominator: Any = None
    self._compiled: bool = False
    self._compiled_fwd_bwd: Any = None
    self._compiled_accumulate: Any = None
    self._compiled_update: Any = None
    self._compiled_signature: Any = None
    self._compiled_eval: Any = None
    self._compiled_eval_signature: Any = None
    self._compiled_fwd_only: Any = None
    self._compiled_fwd_only_signature: Any = None
    self._optimizer_device_shardings: Any = None
    self._selective_grad_shardings: Any = None
    self._selective_state_shardings: Any = None
    self._model_graphdef: Any = None
    self._state_graphdef: Any = None
    self._params_pure: Any = None
    self._rest_pure: Any = None
    self._state_pure: Any = None
    self._freeze_mask_fn: Callable[[Any], Any] | None = freeze_mask_fn
    self._freeze_mask: Any = None
    self._uncast_grad_mask: Any = None
    self._cast_uncast_grads: Any = None
    self._opt_resident_logged: Any = None
    self._replicated_batch_warned: bool = False
    self._fwd_only_replicated_batch_warned: bool = False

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

  def _build_optimizer(self, tx: Any) -> Any:
    """Returns the `nnx.Optimizer` for `self._model`.

    A subclass that cannot allocate moments overrides this, and may install `self._state` and
    rebind `self._model` on the way: `__init__` does not touch either again.
    """
    if m3_offload.is_selective_host_offload_enabled(self._config):
      return m3_offload.make_optimizer(self._model, tx, self._config, wrt=nnx.Param, dense_host_grads=True)
    return nnx.Optimizer(self._model, tx, wrt=nnx.Param)

  def _checkpoint_dir(self) -> str:
    """Returns the directory this engine checkpoints through; an empty string disables Orbax entirely."""
    return self._config.checkpoint_dir if self._config.enable_checkpointing else ""

  def _reset_compiled_state(self, *, reset_model: bool) -> None:
    """Clears compiled executables, signatures, and cached pure state after a model/optimizer/state replacement."""
    self._compiled = False
    self._compiled_fwd_bwd = None
    self._compiled_accumulate = None
    self._compiled_update = None
    self._compiled_signature = None
    self._compiled_eval = None
    self._compiled_eval_signature = None
    self._optimizer_device_shardings = None
    self._selective_grad_shardings = None
    self._selective_state_shardings = None
    self._compiled_fwd_only = None
    self._compiled_fwd_only_signature = None
    if reset_model:
      self._model_graphdef = None
      self._freeze_mask = None
      self._uncast_grad_mask = None
      self._cast_uncast_grads = None
    self._state_graphdef = None
    self._invalidate_pure_state()
    self.reset_accumulation()

  @property
  def model(self) -> Any:
    """Returns the NNX model instance."""
    return self._model

  @model.setter
  def model(self, new_model: Any) -> None:
    """Replaces the NNX model instance and resets compiled state and accumulation."""
    if not isinstance(new_model, nnx.Module):
      raise TypeError(f"{type(self).__name__}.model must be an nnx.Module, got {type(new_model).__name__}")
    self._model = new_model
    self._state = None
    self._reset_compiled_state(reset_model=True)

  @property
  def optimizer(self) -> Any:
    """Returns the NNX optimizer instance."""
    return self._optimizer

  @optimizer.setter
  def optimizer(self, new_optimizer: Any) -> None:
    """Replaces the NNX optimizer instance and resets compiled state and accumulation."""
    if not isinstance(new_optimizer, nnx.Optimizer):
      raise TypeError(f"{type(self).__name__}.optimizer must be an nnx.Optimizer, got {type(new_optimizer).__name__}")
    self._optimizer = new_optimizer
    self._state = None
    self._reset_compiled_state(reset_model=False)

  @property
  def state(self) -> train_state_nnx.TrainStateNNX:
    """Returns the current `TrainStateNNX`, creating it on first access."""
    if self._state is None:
      self._state = train_state_nnx.TrainStateNNX(self._model, self._optimizer)
    return self._state

  @state.setter
  def state(self, new_state: Any) -> None:
    """Replaces the `TrainStateNNX` (syncing `model` and `optimizer`) and resets compiled state."""
    if (
        not isinstance(new_state, train_state_nnx.TrainStateNNX)
        or not isinstance(new_state.model, nnx.Module)
        or not isinstance(new_state.optimizer, nnx.Optimizer)
    ):
      raise TypeError(
          f"{type(self).__name__}.state must be a TrainStateNNX wrapping an nnx.Module and nnx.Optimizer, "
          f"got {type(new_state).__name__}"
      )
    self._state = new_state
    self._model = new_state.model
    self._optimizer = new_state.optimizer
    self._reset_compiled_state(reset_model=True)

  @property
  def train_step(self) -> int:
    """Returns the current optimizer step index."""
    return self._train_step

  @train_step.setter
  def train_step(self, step: int) -> None:
    """Sets the current optimizer step index."""
    self._train_step = step

  @property
  def micro_step_count(self) -> int:
    """Returns the number of micro-batches accumulated within the current step."""
    return self._micro_step_count

  @property
  def total_micro_steps(self) -> int:
    """Returns the total number of micro-steps folded in over this engine's lifetime."""
    return self._total_micro_steps

  @property
  def has_accumulated_grads(self) -> bool:
    """Returns True if gradients are currently accumulated and waiting for `update()`."""
    return self._accumulated_grads is not None

  def reset_accumulation(self) -> None:
    """Discards any gradients and per-micro-step state accumulated within the current step."""
    self._cached_losses.clear()
    self._accumulated_grads = None
    self._accumulated_denominator = None
    self._micro_step_count = 0

  def _live_model(self) -> nnx.Module:
    """Returns the live NNX model from the current `TrainStateNNX`."""
    model = self.state.model
    if not isinstance(model, nnx.Module):
      raise TypeError(f"{type(self).__name__} requires an NNX model (flax.nnx.Module), got {type(model).__name__}")
    return model

  # ---------------------------------------------------------------------------
  # Pure-state cache & sharding context
  # ---------------------------------------------------------------------------

  @contextlib.contextmanager
  def _sharding_ctx(self):
    """Activates the mesh and logical axis rules the MaxText layers are written against.

    The rules live in a context variable, so a kernel traced outside this context sees an
    empty rule set, every `maybe_shard_with_logical` becomes a no-op and XLA guesses the
    partitioning -- badly: 1012 ms against 581 ms for the same fwd/bwd on llama3.1-8b/fsdp=8.
    `train.py` wraps its own `jax.jit` the same way. Entered around the call since jit is lazy
    and the rules must be live when tracing happens. Note a batch that data x fsdp cannot divide
    gives NaN gradients once the constraints are real.
    """
    with jax.set_mesh(self._mesh), logical_axis_rules(self._config.logical_axis_rules):
      yield

  def _invalidate_pure_state(self) -> None:
    """Forgets the cached pure state, so the next step re-reads it from the NNX objects.

    For the three ways the live NNX variables get replaced behind the engine's back: the
    `model`/`optimizer`/`state` setters, and a checkpoint restore.
    """
    self._params_pure = None
    self._rest_pure = None
    self._state_pure = None

  def _refresh_pure_state(self) -> None:
    """Re-reads the model and train state as pure `nnx.State`, and caches both.

    Splits once per compile instead of walking the NNX module graph on every step; `fwd_bwd`
    and `update` still `nnx.update` the live objects so `self.model` and `self.state` stay
    current.
    """
    state = self.state
    nnx.pop(state.model, nnx.Intermediate)
    self._state_graphdef, self._state_pure = nnx.split(state)
    self._model_graphdef, self._params_pure, self._rest_pure = nnx.split(state.model, nnx.Param, ...)

  def _read_model_pure(self, model: Any) -> tuple[Any, Any]:
    """Returns the model's `(params, rest)` pure state, from the cache when it is live."""
    if self._params_pure is not None:
      return self._params_pure, self._rest_pure
    nnx.pop(model, nnx.Intermediate)
    self._model_graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    return params, rest

  def _read_state_pure(self) -> Any:
    """Returns the train state's pure form, from the cache when it is live."""
    if self._state_pure is not None:
      return self._state_pure
    state = self.state
    nnx.pop(state.model, nnx.Intermediate)
    self._state_graphdef, state_pure = nnx.split(state)
    return state_pure

  def _publish_model_rest(self, new_rest: Any) -> None:
    """Folds a fwd/bwd's updated non-parameter state into the cached train state.

    Required so `update()` sees the current micro-batch's RNG counters and batch statistics.
    """
    self._rest_pure = new_rest
    self._state_pure = engine_sharding.with_model_state(self._state_pure, nnx.merge_state(self._params_pure, new_rest))

  def _publish_state(self, new_state_pure: Any) -> None:
    """Adopts the update kernel's output as the cached state, re-deriving `(params, rest)`."""
    self._params_pure, self._rest_pure = nnx.split_state(new_state_pure[engine_sharding.MODEL_STATE_KEY], nnx.Param, ...)
    self._state_pure = new_state_pure

  # ---------------------------------------------------------------------------
  # Sharding, Zero-1, host offload, batch prep & freeze masks
  # ---------------------------------------------------------------------------

  def _place_leaf(self, leaf: Any, target: jax.sharding.Sharding) -> Any:
    """Returns one train-state leaf committed to `target`."""
    return engine_sharding.place_leaf(leaf, target)

  def _settle_state(self) -> None:
    """Places every train-state leaf onto its target mesh, Zero-1, and host-offload sharding in one pass."""
    placed, self._opt_resident_logged = engine_sharding.build_settled_state(
        self._config,
        self._mesh,
        self._model,
        self._read_state_pure(),
        place_leaf_fn=self._place_leaf,
        last_opt_resident_logged=self._opt_resident_logged,
    )
    if placed is None:
      return
    with self._sharding_ctx():
      nnx.update(self.state, placed)
    self._invalidate_pure_state()

  def _freeze_mask_for(self, tree: Any) -> Any:
    """Returns which leaves of `tree` `trainable_parameters_mask` freezes, or None if it freezes none."""
    if self._freeze_mask is None and self._freeze_mask_fn is not None:
      self._freeze_mask = self._freeze_mask_fn(tree)
    return self._freeze_mask

  def _stop_frozen_gradients(self, params: Any) -> Any:
    """Returns `params` with `jax.lax.stop_gradient` on every leaf `trainable_parameters_mask` freezes.

    Takes effect only inside the function being differentiated: `_fwd_bwd_kernel`'s `diff_wrapper`
    calls it on the parameters it differentiates. See the comment there for why it changes no number.
    The leaves stay in the gradient tree, as zeros, so every kernel's signature, the accumulator's
    layout and the checkpoint format are unchanged.
    """
    freeze_mask = self._freeze_mask_for(params)
    if freeze_mask is None:
      return params
    return jax.tree.map(lambda x, frozen: jax.lax.stop_gradient(x) if frozen else x, params, freeze_mask)

  def _prepare_batch(self, payload: Any) -> Any:
    """Maps a payload to the inputs the loss function is called with."""
    if dataclasses.is_dataclass(payload):
      return {
          k: getattr(payload, k)
          for k in payload.__dataclass_fields__
          if getattr(payload, k) is not None and k != "metadata"
      }
    return payload

  def _mesh_sharding(self, leaf: Any) -> jax.sharding.Sharding | None:
    """Returns `leaf`'s own sharding when it lives on this mesh, else a replicated one."""
    return engine_sharding.mesh_sharding(self._mesh, leaf)

  def _batch_axis_size(self, axis_names: Any) -> int:
    """Product of mesh dims backing one PartitionSpec entry (None -> 1)."""
    return engine_sharding.batch_axis_size(self._mesh, axis_names)

  def _warn_replicated_batch(self, batch_dim: int, axis_name: Any, axis_size: int, *, fwd_only: bool) -> None:
    """Logs once per path per engine instance when a batch dim does not divide the mesh axis."""
    warned = self._fwd_only_replicated_batch_warned if fwd_only else self._replicated_batch_warned
    if not warned:
      if fwd_only:
        self._fwd_only_replicated_batch_warned = True
        input_label = "Forward-only input"
      else:
        self._replicated_batch_warned = True
        input_label = "Loss input"
      logging.warning(
          engine_sharding.REPLICATED_BATCH_DIM_WARNING, input_label, batch_dim, axis_name, axis_size, axis_size
      )

  def _leaf_sharding_fn(self, *, fwd_only: bool = False) -> Callable[[Any], jax.sharding.NamedSharding | None]:
    """Returns a per-leaf input sharding callable for the current config and mesh."""
    data_spec = engine_sharding.input_data_spec(self._config, self._mesh)
    on_indivisible = functools.partial(self._warn_replicated_batch, fwd_only=fwd_only)
    return lambda leaf: engine_sharding.leaf_data_sharding(
        self._mesh, leaf, data_spec, axis_size_fn=self._batch_axis_size, on_indivisible_batch=on_indivisible
    )

  def _batch_data_shardings(self, dynamic_batch: Any) -> Any:
    """Builds a per-leaf sharding tree for the traced part of a training batch."""
    return jax.tree.map(self._leaf_sharding_fn(), dynamic_batch)

  def _align_batch_inputs(self, inputs: Any) -> Any:
    """Commits addressable `jax.Array` batch leaves whose sharding differs from the kernel's data sharding."""
    return engine_sharding.align_batch_inputs(inputs, self._leaf_sharding_fn())

  def _fwd_only_data_shardings(self, payload: Any) -> Any:
    """Builds per-leaf input shardings for `fwd_only`, keeping rank-0 and empty arrays replicated."""
    return engine_sharding.fwd_only_data_shardings(self._mesh, payload, self._leaf_sharding_fn(fwd_only=True))

  def _mesh_avals(self, tree: Any) -> Any:
    """Turns array leaves into `ShapeDtypeStruct`s on their mesh shardings."""
    return engine_sharding.mesh_avals(self._mesh, tree)

  def _batch_avals(self, dynamic_batch: Any) -> Any:
    """Turns dynamic batch leaves into `ShapeDtypeStruct`s on the engine's input data shardings."""
    return jax.tree.map(engine_sharding.to_aval, dynamic_batch, self._batch_data_shardings(dynamic_batch))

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
