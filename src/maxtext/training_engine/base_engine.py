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

"""Core step-level training engine interface shared across MaxText training workflows.

Defines the three-class training engine hierarchy:

- `BaseTrainingEngine` (`base_engine.py`): core compiled step execution (`fwd_bwd`,
  `accumulate`, `update`, `eval_step`, `fwd_only`), gradient accumulation, sharding/Zero-1,
  optimizer host offload, and a thin checkpointing seam.
- `PreTrainingEngine` (`pretrain_engine.py`): pre-training specialization built on
  `BaseTrainingEngine`.
- `RLTrainingEngine` (`rl_engine.py`, aliased as `MaxTextTrainingEngine` in
  `maxtext_engine.py`): RL specialization conforming to
  `tunix.rl.train.AbstractTrainer`, owning `TunixMaxTextAdapter`,
  `with_gen_model_input_fn`, `MicroStepProfiler`,
  `MetricsRecorder`/`MetricsLogger`/`get_metrics`, `InflightThrottler`, and rollout
  weight conversion/sync.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import contextlib
import dataclasses
import functools
from typing import Any, TypeVar

from absl import logging
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from maxtext.common import common_types
from maxtext.common import train_state_nnx
from maxtext.configs import pyconfig
from maxtext.m3.infra import offload as m3_offload
from maxtext.optimizers import optimizers
from maxtext.training_engine import checkpointing
from maxtext.training_engine import engine_kernels
from maxtext.training_engine import engine_sharding
from maxtext.training_engine import engine_types
from maxtext.utils import model_creation_utils
from maxtext.utils import train_utils
from orbax.checkpoint import v1 as ocp

_EngineT = TypeVar("_EngineT", bound="BaseTrainingEngine")


class BaseTrainingEngine:
  """Core step engine shared by `PreTrainingEngine` and `RLTrainingEngine`.

  Owns the single compiled XLA execution path (`fwd_bwd`, `accumulate`, `update`,
  `eval_step`, `fwd_only`), NNX model/optimizer state lifecycle, gradient accumulation,
  mesh/Zero-1 sharding, optimizer host offload, and a thin Orbax checkpointing seam.
  """

  def __init__(
      self,
      training_config: pyconfig.HyperParameters,
      mesh: jax.sharding.Mesh | None = None,
      *,
      checkpoint_multiprocessing_options: ocp.options.MultiprocessingOptions | None = None,
  ) -> None:
    """Initializes the training engine state, sharded model, optimizer, and checkpointer.

    Args:
      training_config: MaxText HyperParameters configuration instance.
      mesh: Optional SPMD device mesh.
      checkpoint_multiprocessing_options: Orbax multiprocessing options for every checkpoint
        this engine saves or restores (including `load_parameters_path`), e.g. to scope
        barriers and the primary host to the processes of `mesh`. None keeps Orbax's
        all-process defaults.

    Raises:
      TypeError: If `training_config` is not a `pyconfig.HyperParameters` instance.
      ValueError: If `training_config.model_name` is not specified or empty, or if the model
        builder neither receives nor derives a device mesh.
      NotImplementedError: If `training_config.lora.enable_lora` is True, if
        `parameter_memory_host_offload` is set, or if `logical_axis_rules_for_eval` differs
        from `logical_axis_rules`.
    """
    if not isinstance(training_config, pyconfig.HyperParameters):
      raise TypeError(
          f"{type(self).__name__} requires a pyconfig.HyperParameters instance, got {type(training_config).__name__}"
      )
    if training_config.lora.enable_lora:
      raise NotImplementedError(
          f"{type(self).__name__} does not support LoRA, but lora.enable_lora=True was set. "
          "This engine trains all parameters, set lora.enable_lora=False to train with this engine."
      )
    if training_config.parameter_memory_host_offload:
      raise NotImplementedError(
          f"{type(self).__name__} does not support parameter_memory_host_offload; set it to False. "
          "optimizer_memory_host_offload is supported."
      )
    eval_rules = engine_sharding.normalize_axis_rules(training_config.logical_axis_rules_for_eval or ())
    if eval_rules and eval_rules != engine_sharding.normalize_axis_rules(training_config.logical_axis_rules):
      raise NotImplementedError(
          f"{type(self).__name__} evaluates under the training logical_axis_rules and does not support separate "
          "eval rules, but logical_axis_rules_for_eval differs from them (custom_mesh_and_rule_for_eval="
          f"{training_config.custom_mesh_and_rule_for_eval.value!r}). Leave custom_mesh_and_rule_for_eval unset, "
          "or set it to the same value as custom_mesh_and_rule."
      )
    if not training_config.model_name:
      raise ValueError("training_config.model_name must be specified")

    self._config = training_config
    self._mesh: jax.sharding.Mesh | None = mesh
    self._checkpoint_multiprocessing_options = checkpoint_multiprocessing_options
    self._init_rng = jax.random.PRNGKey(training_config.init_weights_seed)
    self._model: Any = None
    self._optimizer: Any = None
    self._state: train_state_nnx.TrainStateNNX | None = None
    self._checkpoint_manager: Any = None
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
    # Which parameters `trainable_parameters_mask` freezes, as a function of the parameter tree,
    # or None when it freezes none. `_freeze_mask` caches its value for the compiled kernels.
    self._freeze_mask_fn: Callable[[Any], Any] | None = optimizers.get_path_mask_fn(
        training_config.trainable_parameters_mask, match_returns_true=False
    )
    self._freeze_mask: Any = None
    self._uncast_grad_mask: Any = None
    self._cast_uncast_grads: Any = None
    self._loss_fn: Callable[..., Any] | None = None
    self._fwd_only_fn: Callable[..., Any] | None = None
    # Defaults to True so a default loss returning `(loss, aux)` keeps recording aux metrics;
    # `with_loss_fn` overrides this per its own default.
    self._has_aux: bool = True
    self._reduced_params_shardings: Any = None
    self._unreduced_grad_shardings: Any = None
    self._plain_grad_shardings: Any = None
    self._zero1_params_shardings: Any = None
    self._gathered_params_shardings: Any = None
    self._zero1_warned: bool = False
    self._opt_resident_logged: Any = None
    self._replicated_batch_warned: bool = False
    self._fwd_only_replicated_batch_warned: bool = False

    self._model = self._build_model()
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
    # Settle optimizer moments up front so step-0 eval, weight sync, or deferred `compile(None)`
    # sees the final sharding and pinned-host offload layout.
    if self._config.optimizer_memory_host_offload:
      self._settle_state()

  @classmethod
  def _derive_mesh_for_configs(
      cls,
      hyperparams: pyconfig.HyperParameters,
  ) -> jax.sharding.Mesh | None:
    """Optional hook for subclasses to derive a mesh upfront in `from_configs`."""
    del hyperparams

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
    from maxtext.m3.configs import pyconfig_bridge  # pylint: disable=g-import-not-at-top,import-outside-toplevel
    from maxtext.m3.configs import training_config as m3_training_config  # pylint: disable=g-import-not-at-top,import-outside-toplevel

    pydantic_cfg = pyconfig_bridge.to_pyconfig(model_cfg, train_cfg)
    hyperparams = pyconfig.HyperParameters(pydantic_cfg)
    if mesh is None:
      mesh = cls._derive_mesh_for_configs(hyperparams)
    m3_training_config.validate_training_config(
        model_cfg,
        train_cfg,
        mesh_shape=dict(mesh.shape) if mesh is not None else None,
    )
    engine = cls(hyperparams, mesh=mesh)
    if mesh is None:
      validated = False
      try:
        m3_training_config.validate_training_config(
            model_cfg,
            train_cfg,
            mesh_shape=dict(engine._mesh.shape),  # pylint: disable=protected-access
        )
        validated = True
      finally:
        if not validated:
          engine._close_resources()  # pylint: disable=protected-access
    return engine

  # ---------------------------------------------------------------------------
  # State & accumulation properties
  # ---------------------------------------------------------------------------

  def _build_model(self) -> Any:
    """Returns the model to train, adopting a mesh when this engine was given none."""
    # `from_pretrained` restores through the Orbax v0 API, which takes the v0 options.
    mp_options = self._checkpoint_multiprocessing_options
    mp_options = None if mp_options is None else mp_options.v0()
    # Built under the logical axis rules, which some layers check at `__init__` (Tokamax ring
    # attention validates its sequence sharding there), and with any caller's `jax.set_mesh`
    # cleared: under a set mesh, `nnx.eval_shape` in `create_nnx_abstract_model` re-derives each
    # variable's sharding from its logical names and raises on names the rules leave unmapped.
    # `from_pretrained` enters the mesh itself where it needs one.
    with jax.set_mesh(None), logical_axis_rules(self._config.logical_axis_rules):
      model_or_model_mesh_pair = model_creation_utils.from_pretrained(
          config=self._config,
          mesh=self._mesh,
          model_mode=common_types.MODEL_MODE_TRAIN,
          rng_key=self._init_rng,
          wrap_with_tunix_adapter=False,
          multiprocessing_options=mp_options,
      )
    # `from_pretrained` returns `(model, mesh)` only when it had to derive the mesh itself. Adopt the
    # derived one so `self._model` is always a module and `compile()` can still build shardings.
    if self._mesh is not None:
      return model_or_model_mesh_pair
    model, self._mesh = model_or_model_mesh_pair
    return model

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
  def mesh(self) -> jax.sharding.Mesh:
    """Returns the device mesh this engine executes on."""
    return self._mesh

  @property
  def learning_rate_schedule(self) -> Callable[[Any], Any] | None:
    """Returns the learning-rate schedule callable built with the optimizer."""
    return self._learning_rate_schedule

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
  # Callback configuration & loss hooks
  # ---------------------------------------------------------------------------

  def with_loss_fn(self: _EngineT, customized_fn: Callable[..., Any], has_aux: bool = False) -> _EngineT:
    """Sets the loss callable used by `fwd_bwd` and `eval_step`, invalidating compiled kernels.

    Args:
      customized_fn: Custom loss callable matching the MaxText loss signature.
      has_aux: Whether `customized_fn` returns auxiliary output alongside the loss, i.e.
        the `(loss, aux)` tuple form. When False, an aux returned that way is not recorded
        as metrics -- though it is still read when the primary loss must be derived from
        its `xent_sum`/`total_weights`. Structured returns (`LossOutput`, `WeightedMetric`)
        carry their aux intrinsically rather than alongside, so they are unaffected.

    Returns:
      self, for chaining.
    """
    self._loss_fn = customized_fn
    self._has_aux = has_aux
    self._compiled = False
    self._compiled_eval = None
    self._compiled_eval_signature = None
    return self

  def with_fwd_only_fn(self: _EngineT, fn: Callable[..., Any]) -> _EngineT:
    """Sets the read-only callback `fwd_only` runs; the forward-only counterpart of `with_loss_fn`.

    Invalidates any cached forward-only JIT executable.

    Args:
      fn: Called as `fn(model, payload)` under `jax.jit`, where `model` is a
        read-only copy of the trainer model (`nnx.merge(..., copy=True)` and
        `mdl.eval()`) and `payload` is the sharded input payload. Must return a
        pytree of arrays.

    Returns:
      self, for chaining.
    """

    def fwd_only(graphdef: Any, params: Any, rest: Any, payload: Any) -> Any:
      mdl = nnx.merge(graphdef, params, rest, copy=True)
      mdl.eval()
      return fn(mdl, payload)

    self._fwd_only_fn = fwd_only
    self._compiled_fwd_only = None
    self._compiled_fwd_only_signature = None
    return self

  def _default_loss_fn(self) -> Callable[..., Any]:
    """Returns MaxText's autoregressive pre-train loss as the default loss callable."""
    from maxtext.trainers.pre_train import train as maxtext_train  # pylint: disable=g-import-not-at-top,import-outside-toplevel

    return maxtext_train.loss_fn

  def _invoke_loss(self, model: Any, batch: Any, *, is_train: bool) -> Any:
    """Invokes the active loss callable on `model` and `batch`."""
    loss_callable = self._loss_fn if self._loss_fn is not None else self._default_loss_fn()
    return loss_callable(model, self._config, batch, None, None, is_train=is_train)

  def _normalize_loss_output(self, out: Any, has_aux: bool) -> Any:
    """Normalizes a raw loss return value into a `LossOutput` instance."""
    return engine_kernels.normalize_loss_output(out, has_aux)

  def _compute_loss(self, model: Any, batch: Any, *, is_train: bool) -> Any:
    """Invokes the active loss callable and normalizes its output into a `LossOutput`."""
    return self._normalize_loss_output(self._invoke_loss(model, batch, is_train=is_train), self._has_aux)

  def _extract_offload_tokens(self, batch: Any) -> tuple[Any, Any]:
    """Extracts `(input_tokens, segment_ids)` from `batch` for selective host offload."""
    if isinstance(batch, dict):
      return batch.get("inputs"), batch.get("inputs_segmentation")
    return None, None

  def _resolve_dummy_data(self, dummy_data: Any) -> Any:
    """Hook for subclasses to normalize `dummy_data` before AOT compilation in `compile()`."""
    return dummy_data

  # ---------------------------------------------------------------------------
  # Step kernels & compilation
  # ---------------------------------------------------------------------------

  def _fwd_bwd_kernel(self, params, rest, batch):
    """Executes a single forward and backward pass."""
    return engine_kernels.fwd_bwd_kernel(
        self._config,
        self._model_graphdef,
        params,
        rest,
        batch,
        loss_fn=lambda mdl, b: self._compute_loss(mdl, b, is_train=True),
        stop_frozen_gradients=self._stop_frozen_gradients,
        freeze_mask=self._freeze_mask_for(params),
        reduced_params_shardings=self._reduced_params_shardings,
        selective_grad_shardings=self._selective_grad_shardings,
        uncast_grad_mask=self._uncast_grad_mask,
        offload_tokens=self._extract_offload_tokens(batch),
    )

  def _accumulate_kernel(self, acc_grads, acc_denom, grads, denominator):
    """Adds one micro-step's gradients and denominator into the running accumulation."""
    return engine_kernels.accumulate_kernel(
        acc_grads, acc_denom, grads, denominator, grad_shardings=self._selective_grad_shardings
    )

  def _update_kernel(
      self, state_pure, accumulated_grads, accumulated_denominator, mean_loss, optimizer_device_shardings=None
  ):
    """Applies accumulated gradients to update the NNX model state."""
    return engine_kernels.update_kernel(
        self._config,
        self._state_graphdef,
        state_pure,
        accumulated_grads,
        accumulated_denominator,
        mean_loss,
        optimizer_device_shardings=optimizer_device_shardings,
        zero1_params_shardings=self._zero1_params_shardings,
        plain_grad_shardings=self._plain_grad_shardings,
        gathered_params_shardings=self._gathered_params_shardings,
        selective_grad_shardings=self._selective_grad_shardings,
        selective_state_shardings=self._selective_state_shardings,
    )

  def _eval_kernel(self, params, rest, batch):
    """Executes a single forward pass, returning `(primary_loss, aux_metrics)`."""
    mdl = nnx.merge(self._model_graphdef, params, rest, copy=True)
    loss_out = self._compute_loss(mdl, batch, is_train=False)
    return loss_out.primary_loss, loss_out.aux_metrics

  def _build_jitted_kernels(self, dynamic_batch: Any, static_batch: dict[str, Any]) -> dict[str, Any]:
    """Builds the sharded `jax.jit` wrappers for one batch structure and populates dispatch shardings."""
    self._settle_state()
    self._refresh_pure_state()
    state_pure = self._read_state_pure()
    params_pure, rest_pure = self._read_model_pure(self._live_model())
    self._freeze_mask_for(params_pure)

    def fwd_bwd(params, rest, dynamic):
      batch = {**dynamic, **static_batch} if isinstance(dynamic, dict) else dynamic
      return self._fwd_bwd_kernel(params, rest, batch)

    def accumulate(acc_grads, acc_denom, grads, denominator):
      return self._accumulate_kernel(acc_grads, acc_denom, grads, denominator)

    def update(state_pure, accumulated_grads, accumulated_denominator, mean_loss):
      return self._update_kernel(
          state_pure, accumulated_grads, accumulated_denominator, mean_loss, self._optimizer_device_shardings
      )

    replicated = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
    state_mesh_shardings = jax.tree.map(self._mesh_sharding, state_pure)
    params_shardings = jax.tree.map(self._mesh_sharding, params_pure)
    rest_shardings = jax.tree.map(self._mesh_sharding, rest_pure)
    batch_shardings = self._batch_data_shardings(dynamic_batch)
    # Defer cross-replica gradient reduction to `_update_kernel` under pure data parallelism.
    self._reduced_params_shardings, self._unreduced_grad_shardings = engine_sharding.deferred_all_reduce_shardings(
        self._config, self._mesh, params_shardings
    )
    self._zero1_params_shardings, declined = engine_sharding.zero1_shardings_for(
        self._config, self._mesh, params_pure, params_shardings
    )
    if declined is not None and self._config.shard_optimizer_over_data and not self._zero1_warned:
      self._zero1_warned = True
      logging.warning(engine_sharding.ZERO1_DECLINED_WARNING, declined)
    self._gathered_params_shardings = params_shardings if self._zero1_params_shardings is not None else None
    grad_shardings = self._unreduced_grad_shardings
    if grad_shardings is None:
      grad_shardings = params_shardings
      self._plain_grad_shardings = None
    else:
      self._plain_grad_shardings = params_shardings
    self._selective_grad_shardings = grad_shardings
    if self._zero1_params_shardings is not None and engine_sharding.MODEL_STATE_KEY in state_mesh_shardings:
      _, rest_model_sh = nnx.split_state(state_mesh_shardings[engine_sharding.MODEL_STATE_KEY], nnx.Param, ...)
      self._selective_state_shardings = engine_sharding.with_model_state(
          state_mesh_shardings, nnx.merge_state(self._zero1_params_shardings, rest_model_sh)
      )
    else:
      self._selective_state_shardings = state_mesh_shardings
    self._uncast_grad_mask = engine_sharding.all_reduced_grad_mask(self._config, self._mesh, grad_shardings, params_pure)
    self._cast_uncast_grads = None
    if self._uncast_grad_mask is not None:
      uncast_shardings = [
          leaf_sharding
          for leaf_sharding, uncast in zip(jax.tree.leaves(grad_shardings), jax.tree.leaves(self._uncast_grad_mask))
          if uncast
      ]
      to_grad_dtype = functools.partial(engine_sharding.to_grad_dtype, self._config)
      self._cast_uncast_grads = jax.jit(
          lambda leaves: [to_grad_dtype(g, sh) for g, sh in zip(leaves, uncast_shardings)],
          in_shardings=(uncast_shardings,),
          out_shardings=uncast_shardings,
      )
    self._optimizer_device_shardings = None
    if self._config.optimizer_memory_host_offload and not m3_offload.is_selective_host_offload_enabled(self._config):
      self._optimizer_device_shardings = jax.tree.map(
          lambda s: s.with_memory_kind(engine_sharding.DEVICE_MEMORY_KIND),
          state_mesh_shardings[engine_sharding.OPTIMIZER_STATE_KEY],
      )

    # `fwd_bwd` keeps `params` non-donated (same shard-shape would alias weights into gradients);
    # `accumulate` donates running sums; `update` donates `state_pure` (rebound from output).
    accumulate_out_shardings = (grad_shardings, replicated)
    return {
        "fwd_bwd": jax.jit(
            fwd_bwd,
            in_shardings=(params_shardings, rest_shardings, batch_shardings),
            out_shardings=(None, None, rest_shardings, grad_shardings, replicated),
        ),
        "accumulate": jax.jit(
            accumulate,
            in_shardings=accumulate_out_shardings * 2,
            out_shardings=accumulate_out_shardings,
            donate_argnums=(0, 1),
        ),
        "update": jax.jit(
            update,
            in_shardings=(state_mesh_shardings, grad_shardings, replicated, None),
            out_shardings=(state_mesh_shardings, None, None),
            donate_argnums=(0,),
        ),
    }

  def _lower_kernels_for_batch(self, dynamic_batch: Any, static_batch: dict[str, Any]) -> dict[str, jax.stages.Lowered]:
    """Builds and lowers `fwd_bwd`, `accumulate`, and `update` from input avals."""
    jitted = self._build_jitted_kernels(dynamic_batch, static_batch)
    state_aval = self._mesh_avals(self._read_state_pure())
    params_pure, rest_pure = self._read_model_pure(self._live_model())
    params_aval = self._mesh_avals(params_pure)
    rest_aval = self._mesh_avals(rest_pure)
    batch_aval = self._batch_avals(dynamic_batch)
    mean_loss_aval = jax.ShapeDtypeStruct((), jnp.float32) if self._config.skip_step_on_spikes else None

    with self._sharding_ctx():
      fwd_bwd_traced = jitted["fwd_bwd"].trace(params_aval, rest_aval, batch_aval)
      # Read gradient avals from `Traced.out_info` so `unreduced` specs survive lowering.
      _, _, _, grads_aval, denominator_aval = fwd_bwd_traced.out_info
      fwd_bwd = fwd_bwd_traced.lower()
      acc_grads_aval = jax.tree.map(functools.partial(engine_sharding.to_grad_dtype, self._config), grads_aval)
      return {
          "fwd_bwd": fwd_bwd,
          "accumulate": jitted["accumulate"].lower(acc_grads_aval, denominator_aval, grads_aval, denominator_aval),
          "update": jitted["update"].lower(state_aval, acc_grads_aval, denominator_aval, mean_loss_aval),
      }

  def _compile_for_batch(
      self,
      dynamic_batch: Any,
      static_batch: dict[str, Any],
      compiler_options: dict[str, Any] | None = None,
  ) -> None:
    """Lowers and compiles `fwd_bwd`, `accumulate`, and `update` for one batch structure."""
    options = engine_kernels.xla_options(self._config, compiler_options)
    lowered = self._lower_kernels_for_batch(dynamic_batch, static_batch)
    with self._sharding_ctx():
      compiled = {name: lowered[name].compile(compiler_options=options) for name in engine_types.KERNEL_NAMES}
    self._compiled_fwd_bwd = compiled["fwd_bwd"]
    self._compiled_accumulate = compiled["accumulate"]
    self._compiled_update = compiled["update"]
    self._compiled_signature = engine_kernels.batch_signature(dynamic_batch, static_batch)
    self._compiled = True

  def _compile_eval_for_batch(
      self,
      dynamic_batch: Any,
      static_batch: dict[str, Any],
      compiler_options: dict[str, Any] | None = None,
  ) -> None:
    """Lowers and compiles the forward-only eval kernel for one batch structure."""
    self._settle_state()
    params_pure, rest_pure = self._read_model_pure(self._live_model())
    selective_offload = m3_offload.is_selective_host_offload_enabled(self._config)

    params_shardings = jax.tree.map(self._mesh_sharding, params_pure)
    rest_shardings = jax.tree.map(self._mesh_sharding, rest_pure)

    def kernel(params, rest, dynamic):
      batch = {**dynamic, **static_batch} if isinstance(dynamic, dict) else dynamic
      with m3_offload.active_param_shardings(params_shardings if selective_offload else None):
        return self._eval_kernel(params, rest, batch)

    jitted = jax.jit(
        kernel,
        in_shardings=(params_shardings, rest_shardings, self._batch_data_shardings(dynamic_batch)),
        out_shardings=(None, None),
    )
    with self._sharding_ctx():
      self._compiled_eval = jitted.lower(
          self._mesh_avals(params_pure),
          self._mesh_avals(rest_pure),
          self._batch_avals(dynamic_batch),
      ).compile(compiler_options=engine_kernels.xla_options(self._config, compiler_options))
    self._compiled_eval_signature = engine_kernels.batch_signature(dynamic_batch, static_batch)

  def _compile_fwd_only_for_batch(self, model: nnx.Module, payload: Any, signature: Any) -> None:
    """JIT-compiles the forward-only kernel for a single payload signature."""
    assert self._fwd_only_fn is not None
    self._settle_state()
    params_pure, rest_pure = self._read_model_pure(model)
    params_shardings = jax.tree.map(self._mesh_sharding, params_pure)
    rest_shardings = jax.tree.map(self._mesh_sharding, rest_pure)
    selective_offload = m3_offload.is_selective_host_offload_enabled(self._config)
    if selective_offload:
      raw_fwd_only_fn = self._fwd_only_fn

      @functools.wraps(raw_fwd_only_fn)
      def fwd_only(graphdef, params, rest, pld):
        with m3_offload.active_param_shardings(params_shardings):
          return raw_fwd_only_fn(graphdef, params, rest, pld)

      fn_to_jit = fwd_only
    else:
      fn_to_jit = self._fwd_only_fn

    self._compiled_fwd_only = jax.jit(
        fn_to_jit,
        in_shardings=(
            None,
            params_shardings,
            rest_shardings,
            self._fwd_only_data_shardings(payload),
        ),
        donate_argnums=(),
    )
    self._compiled_fwd_only_signature = signature

  def compile(
      self,
      dummy_data: Any = None,
      compiler_options: dict[str, Any] | None = None,
  ) -> None:
    """Precompiles `fwd_bwd`, `accumulate`, `update`, and `eval` ahead of time when `dummy_data` is given.

    When `dummy_data` is `None`, compilation is deferred until the first `fwd_bwd` / `eval_step`
    provides real batch shapes and types.
    """
    if self._compiled:
      return
    if dummy_data is None:
      logging.info(
          "%s.compile() was called without dummy_data; compiling against the first fwd_bwd payload instead.",
          type(self).__name__,
      )
      return

    dummy_data = self._resolve_dummy_data(dummy_data)
    dynamic_batch, static_batch = engine_kernels.split_static_and_dynamic(self._prepare_batch(dummy_data))
    self._compile_for_batch(dynamic_batch, static_batch, compiler_options)
    self._compile_eval_for_batch(dynamic_batch, static_batch, compiler_options)

  def compile_kernels(
      self,
      dummy_data: Any,
      compiler_options: dict[str, Any] | None = None,
  ) -> dict[str, jax.stages.Compiled]:
    """Lowers and compiles every kernel, returning the executables without installing them."""
    options = engine_kernels.xla_options(self._config, compiler_options)
    lowered = self._lower_kernels(dummy_data)
    with self._sharding_ctx():
      return {name: lowered[name].compile(compiler_options=options) for name in engine_types.KERNEL_NAMES}

  def _lower_kernels(self, dummy_data: Any) -> dict[str, jax.stages.Lowered]:
    """Lowers `fwd_bwd`, `accumulate`, and `update` from a sample payload without running XLA."""
    if dummy_data is None:
      raise ValueError(
          "compile_kernels() needs a dummy payload -- unlike compile(), it cannot defer to the first real batch."
      )
    dynamic_batch, static_batch = engine_kernels.split_static_and_dynamic(self._prepare_batch(dummy_data))
    return self._lower_kernels_for_batch(dynamic_batch, static_batch)

  def _start_running_sum(self, grads: Any) -> Any:
    """Returns the first micro-batch's gradients as the running sum, every leaf in `grad_dtype`.

    Only the leaves `fwd_bwd` returned uncast (`_uncast_grad_mask`) need converting, and they go
    through one jitted call rather than one dispatch each; the rest pass through untouched.
    """
    if self._uncast_grad_mask is None:
      return grads
    leaves, treedef = jax.tree.flatten(grads)
    uncast = jax.tree.leaves(self._uncast_grad_mask)
    cast = iter(self._cast_uncast_grads([g for g, is_uncast in zip(leaves, uncast) if is_uncast]))
    return treedef.unflatten([next(cast) if is_uncast else g for g, is_uncast in zip(leaves, uncast)])

  # ---------------------------------------------------------------------------
  # Step lifecycle hooks (overridden by subclasses for throttling/metrics/profiling)
  # ---------------------------------------------------------------------------

  @contextlib.contextmanager
  def _step_trace(self, name: str, *, control_profile: bool = False) -> Iterator[None]:
    """Scopes a step in a JAX profiler trace annotation (subclasses may add profiler controls)."""
    del control_profile
    with jax.profiler.StepTraceAnnotation(name, step_num=self.train_step):
      yield

  def _wait_for_next(self) -> None:
    """Hook called before dispatching a compiled computation to bound inflight work."""

  def _wait_for_all(self) -> None:
    """Hook called before eval/checkpoint boundaries to drain inflight work."""

  def _on_step_result(self, loss: Any, aux: Any, *, is_eval: bool = False) -> None:
    """Hook called after `fwd_bwd` or `eval_step` with its normalized loss and aux outputs."""
    del loss, aux, is_eval

  def _on_update_result(self, state: Any, grad_norm: Any, is_skipped: Any) -> None:
    """Hook called after `update()` publishes the new state, before `train_step` increments."""
    del state, grad_norm, is_skipped

  def _on_eval_exit(self) -> None:
    """Hook called on `eval_context()` exit to flush any buffered eval metrics."""

  def _on_fwd_only_result(self, out: Any) -> None:
    """Hook called after `fwd_only()` dispatches its computation."""
    del out

  def _on_checkpoint_restored(self) -> None:
    """Hook called after `restore_checkpoint()` restores a step boundary."""

  # ---------------------------------------------------------------------------
  # Step execution
  # ---------------------------------------------------------------------------

  def fwd_bwd(self, payload: Any) -> jax.Array:
    """Executes a micro-batch forward-backward pass and accumulates gradients.

    Args:
      payload: Packed micro-batch training input.

    Returns:
      An un-donated scalar on-device array tracking completion of this pass.
    """
    with self._step_trace("fwd_bwd", control_profile=True):
      model = self._live_model()
      batch = self._prepare_batch(payload)
      dynamic_batch, static_batch = engine_kernels.split_static_and_dynamic(batch)

      # Wait for previous computations to finish before dispatching the next one to TPU.
      self._wait_for_next()

      signature = engine_kernels.batch_signature(dynamic_batch, static_batch)
      if not self._compiled or engine_kernels.needs_recompile(signature, self._compiled_signature):
        self._compile_for_batch(dynamic_batch, static_batch)

      # Read cached pure state after any compile so it reflects the settled/split graph.
      params, rest = self._read_model_pure(model)
      with self._sharding_ctx():
        inputs = self._align_batch_inputs(dynamic_batch)
        loss, aux, new_rest, grads, denominator = self._compiled_fwd_bwd(params, rest, inputs)
        if self._accumulated_grads is None:
          acc_grads, acc_denom = self._start_running_sum(grads), denominator
        else:
          acc_grads, acc_denom = self._compiled_accumulate(
              self._accumulated_grads, self._accumulated_denominator, grads, denominator
          )
      nnx.update(model, new_rest)
      self._publish_model_rest(new_rest)

      self._on_step_result(loss, aux)

      self._cached_losses.append(loss)
      self._accumulated_grads = acc_grads
      self._accumulated_denominator = acc_denom
      self._micro_step_count += 1
      self._total_micro_steps += 1
      return loss.unreduced_sum if engine_types.is_weighted_metric(loss) else loss

  def update(self) -> int:
    """Applies accumulated gradients to update NNX model weights in HBM.

    Returns:
      The train step count after this update. Unchanged when there is nothing to apply.
    """
    with self._step_trace("update"):
      if self._accumulated_grads is None:
        return self.train_step

      # Wait for previous computations to finish before dispatching the update step to TPU.
      self._wait_for_next()

      state = self.state
      state_pure = self._read_state_pure()

      # `_update_kernel` reads `mean_loss` only under `skip_step_on_spikes`, so skip reducing
      # cached losses otherwise to avoid host-device syncs.
      if not self._config.skip_step_on_spikes:
        mean_loss = None
      elif self._cached_losses:
        loss_values = [l.compute() if engine_types.is_weighted_metric(l) else l for l in self._cached_losses]
        mean_loss = jnp.mean(jnp.stack(loss_values)) if len(loss_values) > 1 else loss_values[0]
      else:
        mean_loss = jnp.array(0.0)
      # `state_pure` is donated, so keep this call and `nnx.update(state, ...)` adjacent.
      with self._sharding_ctx():
        new_state_pure, grad_norm, is_skipped = self._compiled_update(
            state_pure, self._accumulated_grads, self._accumulated_denominator, mean_loss
        )
      nnx.update(state, new_state_pure)
      self._publish_state(new_state_pure)

      self._on_update_result(state, grad_norm, is_skipped)

      self.reset_accumulation()
      self._train_step += 1

      return self.train_step

  @contextlib.contextmanager
  def eval_context(self) -> Iterator[None]:
    """Brackets a sequence of `eval_step` calls and flushes eval metrics on exit."""
    logging.info("Running evaluation on train step %d.", self.train_step)
    # Drain the training queue so that eval metrics are logged after all training metrics for this step.
    self._wait_for_all()
    try:
      yield
    finally:
      self._on_eval_exit()

  def eval_step(self, payload: Any) -> None:
    """Prepares inputs, runs one evaluation forward pass, and forwards eval outputs."""
    model = self._live_model()
    self._wait_for_next()

    batch = self._prepare_batch(payload)
    dynamic_batch, static_batch = engine_kernels.split_static_and_dynamic(batch)
    signature = engine_kernels.batch_signature(dynamic_batch, static_batch)
    if self._compiled_eval is None or engine_kernels.needs_recompile(signature, self._compiled_eval_signature):
      self._compile_eval_for_batch(dynamic_batch, static_batch)
    params, rest = self._read_model_pure(model)
    with self._sharding_ctx():
      loss, aux = self._compiled_eval(params, rest, self._align_batch_inputs(dynamic_batch))

    self._on_step_result(loss, aux, is_eval=True)

  def fwd_only(self, payload: Any) -> Any:
    """Read-only: runs the registered `with_fwd_only_fn` callback on `payload`.

    Strips host `metadata` from `payload`, shards array leaves onto the engine's data
    axis (replicating rank-0 and empty arrays), and executes the callback inside
    `jax.jit(..., donate_argnums=())` on a read-only `eval()`-mode model copy without
    touching gradients, accumulators, or metrics.

    Args:
      payload: Input payload to prepare and shard.

    Returns:
      The pytree of arrays returned by the callback.

    Raises:
      ValueError: If `with_fwd_only_fn` has not been called.
      TypeError: If the engine's model is not an NNX module.
    """
    if self._fwd_only_fn is None:
      raise ValueError(f"{type(self).__name__}.fwd_only needs a callback: call with_fwd_only_fn() first.")
    model = self._live_model()
    payload = engine_kernels.strip_metadata(payload)
    signature = engine_kernels.batch_signature(payload, {})

    self._wait_for_next()

    with self._sharding_ctx():
      if self._compiled_fwd_only is None or engine_kernels.needs_recompile(signature, self._compiled_fwd_only_signature):
        self._compile_fwd_only_for_batch(model, payload, signature)
      assert self._compiled_fwd_only is not None
      params, rest = self._read_model_pure(model)
      out = self._compiled_fwd_only(self._model_graphdef, params, rest, payload)

    self._on_fwd_only_result(out)
    return out

  # ---------------------------------------------------------------------------
  # Checkpointing & lifecycle
  # ---------------------------------------------------------------------------

  def _require_checkpoint_manager(self) -> Any:
    """Returns `_checkpoint_manager`, raising if checkpointing is enabled without one."""
    if self._checkpoint_manager is None:
      raise RuntimeError(
          f"{type(self).__name__} has checkpointing enabled ({self._checkpoint_dir()!r}) "
          "but no CheckpointManager is configured."
      )
    return self._checkpoint_manager

  def save_checkpoint(
      self,
      metadata: Any = None,
      *,
      step: int | None = None,
      force: bool = False,
  ) -> None:
    """Saves a checkpoint at a step boundary via Orbax.

    Args:
      metadata: Optional checkpoint metadata payload.
      step: Step to save under. Defaults to `metadata["step"]`, then to the current step.
      force: Save even if Orbax's save-interval policy would skip this step.

    Raises:
      ValueError: If called mid-step, with micro-batches accumulated that `update()` has not
        applied yet. Checkpoints are taken between optimizer steps only.
      RuntimeError: If checkpointing is enabled in config without a configured checkpoint manager.
    """
    with jax.profiler.TraceAnnotation("save_checkpoint"):
      if self._micro_step_count > 0:
        raise ValueError(
            f"Mid-step checkpointing is not supported; micro_step_count must be 0, got {self._micro_step_count}."
        )
      if not self._checkpoint_dir():
        logging.info("Checkpointing is disabled in config; skipping save_checkpoint.")
        return
      checkpoint_manager = self._require_checkpoint_manager()

      if step is None and isinstance(metadata, Mapping):
        step = metadata.get("step")
      if step is None:
        step = self.train_step
      if not checkpoint_manager.should_save(step, force=force):
        return

      # Drain all inflight computations and log pending metrics before checkpointing.
      self._wait_for_all()
      if not self._compiled:
        self._settle_state()

      logging.info("Saving checkpoint at step %d.", step)

      custom_metadata = {}
      # Metadata from the caller is a black box: stored as given, so falsy values such as
      # `{}` or `0` round-trip too.
      if metadata is not None:
        custom_metadata["additional_metadata"] = metadata

      ckpt_saved = checkpoint_manager.save_checkpoint(
          step=step,
          checkpoint_state=checkpointing.CheckpointState(model=self.model, optimizer=self.optimizer),
          custom_metadata=custom_metadata,
          force=True,
      )
      if ckpt_saved:
        logging.info("Checkpoint saved at step %d.", step)

  def restore_checkpoint(self, *, step: int | None = None) -> Any:
    """Restores a checkpoint via Orbax and returns its metadata.

    Args:
      step: Checkpoint step to restore. If None, restores the latest checkpoint.

    Returns:
      The metadata PyTree of the restored checkpoint, or `{"step": restored_step}` if saved
      without custom metadata, or None if checkpointing is disabled or there is no checkpoint
      to restore.

    Raises:
      RuntimeError: If checkpointing is enabled in config without a configured checkpoint manager.
    """
    if not self._checkpoint_dir():
      return None
    checkpoint_manager = self._require_checkpoint_manager()
    # Finalize any in-flight async save before resolving latest step or reading disk.
    checkpoint_manager.wait_until_finished()
    if step is None:
      step = checkpoint_manager.get_latest_step()
    if step is None:
      return None

    # Drain in-flight device computations before mutating model and optimizer in place.
    self._wait_for_all()
    # Settle the state before restoring so Orbax sees target mesh/Zero-1/host-offload shardings.
    self._settle_state()
    restored_step, restored_metadata = checkpoint_manager.restore_checkpoint(
        checkpoint_state=checkpointing.CheckpointState(model=self.model, optimizer=self.optimizer),
        step=step,
        wait_for_pending_save=False,
    )
    if restored_step is None:
      return None

    logging.info("Checkpoint restored from step %d.", restored_step)
    # Re-settle restored arrays and refresh the pure-state cache if compiled.
    self._invalidate_pure_state()
    self._compiled_fwd_only = None
    self._compiled_fwd_only_signature = None
    self._settle_state()
    if self._compiled:
      self._refresh_pure_state()
    self._train_step = restored_step
    # Whatever this engine accumulated before the restore belongs to a different run: the
    # checkpoint is at a step boundary, so the restored step starts with nothing accumulated.
    self._on_checkpoint_restored()
    self.reset_accumulation()
    if restored_metadata and "additional_metadata" in restored_metadata:
      return restored_metadata["additional_metadata"]
    return {"step": restored_step}

  def _close_resources(self) -> None:
    """Releases owned runtime resources without writing a final checkpoint."""
    if self._checkpoint_manager is not None:
      self._checkpoint_manager.close()

  def close(self) -> None:
    """Writes a final checkpoint if configured and closes the checkpoint manager."""
    if self._checkpoint_dir():
      checkpoint_manager = self._require_checkpoint_manager()
      try:
        if self._config.save_checkpoint_on_completion:
          if self._micro_step_count > 0:
            # Checkpoints are taken between optimizer steps only; the partial step is lost.
            logging.warning(
                "Closing mid-step (micro_step_count=%d); skipping the final checkpoint.", self._micro_step_count
            )
          else:
            self.save_checkpoint(metadata={"step": self.train_step}, force=True)
      finally:
        checkpoint_manager.close()
