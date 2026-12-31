# Copyright 2023–2025 Google LLC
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

# pylint: disable=bare-except, consider-using-generator
"""Utils that are only interesting for training in MaxText."""

import subprocess
import threading
import time
import jax
import numpy as np
import optax
import functools
import orbax.checkpoint.pathways as ocp_pathways

from jax.experimental import multihost_utils

from flax import nnx
from flax.core.spmd import logical_axis_rules

from maxtext.common import checkpointing
from maxtext.common import emergency_checkpointing
from maxtext.common import train_state_nnx
from maxtext.common.data_loader import create_dataloader
from maxtext.common.goodput import GoodputEvent, maybe_record_goodput
from maxtext.input_pipeline import multihost_dataloading
from maxtext.optimizers import optimizers
from maxtext.trainers.diloco import diloco
from maxtext.utils import diloco_sharding
from maxtext.utils import elastic_utils
from maxtext.utils import lora_utils
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding
from maxtext.utils.rampup_batch import create_rampup_manager


def prepare_before_run_start(
    config,
    state,
    learning_rate_schedule,
    start_step,
    mesh,
    data_loader,
    shaped_batch,
    shaped_eval_batch=None,
):
  """Optional setup that runs before init_stop/run_start and never touches the dataset.

  MLPerf starts the clock before any part of the system touches the dataset, so everything here uses only the
  model state, the config and synthetic (all-zero) inputs. The flags are independent.
  """
  timings = []

  if config.warm_input_reshard_before_run_start:
    # The loader builds each host batch as a global array sharded over all mesh axes
    # (multihost_dataloading._form_global_array) and then places it with sharding.device_put_batch, which on one host
    # compiles an on-device reshard program on first use. Warm that path with an all-zero synthetic batch (no training
    # data).
    t = time.perf_counter()
    local_rows = config.global_batch_size_to_load // jax.process_count()

    def _synthetic_global(leaf):
      local = np.zeros((local_rows,) + tuple(leaf.shape[1:]), dtype=leaf.dtype)
      return multihost_dataloading._form_global_array((), local, mesh)  # pylint: disable=protected-access

    warm_shardings = sharding.get_input_batch_sharding(config, data_loader.input_data_shardings, shaped_batch.keys())
    warm = sharding.device_put_batch(jax.tree.map(_synthetic_global, shaped_batch), warm_shardings)
    jax.block_until_ready(warm)
    del warm
    timings.append(f"input reshard warm {time.perf_counter() - t:.3f} s")

  if config.warm_eval_input_reshard_before_run_start and shaped_eval_batch is not None:
    # The eval loop forms each host batch as a global array over all mesh axes
    # (MultiHostDataLoadIterator._get_next_batch_sharded -> _form_global_array) and then places it with
    # sharding.device_put_batch on the eval input sharding (train.py eval loop). Warm that path with an all-zero synthetic
    # eval batch (no eval data).
    t = time.perf_counter()
    local_rows_eval = config.global_batch_size_to_load_eval // jax.process_count()

    def _synthetic_global_eval(leaf):
      local = np.zeros((local_rows_eval,) + tuple(leaf.shape[1:]), dtype=leaf.dtype)
      return multihost_dataloading._form_global_array((), local, mesh)  # pylint: disable=protected-access

    eval_input_sharding = sharding.get_input_batch_sharding(
        config,
        sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules_for_eval),
        shaped_eval_batch.keys(),
    )
    warm_eval = sharding.device_put_batch(jax.tree.map(_synthetic_global_eval, shaped_eval_batch), eval_input_sharding)
    jax.block_until_ready(warm_eval)
    del warm_eval
    timings.append(f"eval input reshard warm {time.perf_counter() - t:.3f} s")

  if config.block_state_before_run_start:
    # Wait for the restored/initialized train state so it is not paid for inside step 0.
    t = time.perf_counter()
    jax.block_until_ready(state)
    timings.append(f"state ready {time.perf_counter() - t:.3f} s")
    # The metric logger evaluates learning_rate_schedule(step) eagerly after every step; the first call compiles a
    # handful of tiny eager ops. Do it once here so step 0 does not pay for it.
    t = time.perf_counter()
    jax.block_until_ready(learning_rate_schedule(start_step))
    timings.append(f"lr schedule warm {time.perf_counter() - t:.3f} s")
    # Make all hosts log run_start together instead of process 0 starting the clock while others are still in init.
    t = time.perf_counter()
    multihost_utils.sync_global_devices("pre_run_start")
    timings.append(f"barrier {time.perf_counter() - t:.3f} s")

  if timings:
    max_logging.log("Pre-run_start setup: " + ", ".join(timings))


def start_eval_cache_prefill(eval_data_iterator):
  """eval_cache_prefill_in_background: iterate the eval tf.data pipeline once on a daemon thread.

  The c4_mlperf eval dataset ends in `.cache()`; tf.data's in-memory cache belongs to the dataset object and is
  shared by every iterator created from it, but it is only committed by an iterator that reads the dataset to the
  end. Doing that full pass here (right after run_start, overlapped with the first training steps) means the
  first eval's `reset()` iterator reads from memory instead of paying the per-host eval file reads serially.
  Returns the thread (joined before the first eval) or None when the loader is not a tf.data pipeline.
  """
  # Unwrap view wrappers (e.g. _ReorderedDataIterator.data_iterator) down to the MultiHostDataLoadIterator, whose
  # `.dataloader` is the tf.data Dataset. Hosts that load no real eval data hold a PlaceHolderDataIterator: skip.
  inner = eval_data_iterator
  for _ in range(8):
    if hasattr(inner, "dataloader") or not hasattr(inner, "data_iterator"):
      break
    inner = inner.data_iterator
  ds = getattr(inner, "dataloader", None)
  if ds is None or not hasattr(ds, "as_numpy_iterator"):
    max_logging.log(
        f"eval_cache_prefill_in_background: eval loader {type(eval_data_iterator).__name__} -> {type(inner).__name__} "
        "is not a tf.data pipeline; skipped"
    )
    return None

  def _run():
    t = time.perf_counter()
    n = 0
    try:
      for _ in ds.as_numpy_iterator():
        n += 1
      max_logging.log(f"eval cache prefill: {n} batches in {time.perf_counter() - t:.3f} s")
    except Exception as e:  # pylint: disable=broad-except
      max_logging.log(f"eval cache prefill failed ({e!r}); the first eval will read the eval files itself")

  thread = threading.Thread(target=_run, name="eval_cache_prefill", daemon=True)
  thread.start()
  return thread


def get_first_step_from_state(state) -> int:
  """Returns the 0-indexed starting step from an NNX, nnx.State, dict, or DiLoCo state."""
  if hasattr(state, "inner_state"):  # DiLoCoTrainState (NNX DiLoCo)
    step_node = state.step
  elif isinstance(state, dict) or (isinstance(state, nnx.State) and "optimizer" in state):
    step_node = state["optimizer"]["step"]
  else:
    step_node = state.optimizer.step
  step_val = step_node.get_value() if hasattr(step_node, "get_value") else step_node
  return int(step_val)


def create_training_optimizer(config, model, mesh=None):
  """Creates the optimizer and learning rate schedule."""
  learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)
  # pass in model for muon
  tx = optimizers.get_optimizer(config, learning_rate_schedule, model, mesh=mesh)
  return learning_rate_schedule, tx


def create_checkpoint_manager(config, mesh, init_state_fn):
  """Creates the init_rng, optimizer, learning rate schedule, and checkpoint manager."""
  # pass in model for muon
  # Orbax checkpoint Cloud Logger (None unless `enable_checkpoint_cloud_logger`),
  # used by ML Goodput to measure checkpoint save/restore badput.
  logger = checkpointing.setup_checkpoint_logger(config)
  if config.enable_multi_tier_checkpointing:
    checkpoint_manager = emergency_checkpointing.create_replicator_checkpoint_manager(
        config.local_checkpoint_directory,
        config.local_checkpoint_period,
        mesh,
        config.colocated_python_checkpointing,
    )
  elif config.enable_emergency_checkpoint:
    abstract_state, _, _ = maxtext_utils.get_abstract_state(config, mesh, init_state_fn, is_training=True)
    checkpoint_manager = emergency_checkpointing.create_emergency_checkpoint_manager(
        config.local_checkpoint_directory,
        config.checkpoint_dir,
        mesh,
        abstract_state,
        config.local_checkpoint_period,
        config.checkpoint_period,
        logger,
    )
  else:
    # TODO(b/368121306): Remove this once zarr3 support is plumbed on the backend
    use_ocdbt = config.checkpoint_storage_use_ocdbt
    use_zarr3 = config.checkpoint_storage_use_zarr3
    if config.enable_single_controller and not config.colocated_python_checkpointing:
      use_ocdbt, use_zarr3 = False, False

    checkpoint_dir = ""
    if config.enable_checkpointing:
      checkpoint_dir = config.checkpoint_dir
    checkpoint_manager = checkpointing.create_orbax_checkpoint_manager(
        checkpoint_dir,
        config.enable_checkpointing,
        config.async_checkpointing,
        config.checkpoint_period,
        config.dataset_type,
        logger,
        use_ocdbt,
        use_zarr3,
        config.enable_continuous_checkpointing,
        config.max_num_checkpoints_to_keep,
        config.checkpoint_storage_concurrent_gb,
        config.enable_autocheckpoint,
        config.checkpoint_todelete_subdir,
        config.checkpoint_todelete_full_path,
        config.checkpoint_storage_target_data_file_size_bytes,
        colocated_python_checkpointing=config.enable_single_controller and config.colocated_python_checkpointing,
        async_checkpointing_timeout_secs=config.async_checkpointing_timeout_secs,
    )

  # Use Colocated Python checkpointing dispatchers optimization (Single Controller only).
  if checkpoint_manager is not None and config.enable_single_controller and config.colocated_python_checkpointing:
    max_logging.log("Registering colocated python array handler")
    checkpointing_impl = ocp_pathways.CheckpointingImpl.from_options(
        use_colocated_python=True,
    )
    ocp_pathways.register_type_handlers(
        use_single_replica_array_handler=config.enable_single_replica_ckpt_restoring,
        checkpointing_impl=checkpointing_impl,
    )

  return checkpoint_manager


def _jit_batch_sharding(config, data_sharding):
  """Returns `None` for unserialized DS4.1 multimodal jit steps unless a dict sharding is provided.

  DS4.1 multimodal batches arrive already sharded per key by DataLoader,
  SyntheticDataIterator, warmup, or get_shaped_batch, and their keys vary across
  text-only, multimodal, image_masks, and router-replay steps. Letting jax.jit
  inherit per-array shardings avoids a fixed 7-key pytree structure check on
  `in_shardings[1]` while preserving `data_sharding` for serialized AOT loads.
  """
  if config.compiled_trainstep_file == "" and sharding.is_ds41_multimodal(config) and not isinstance(data_sharding, dict):
    return None
  return data_sharding


def jit_train_step(
    config,
    model,
    state,
    state_mesh_shardings,
    data_sharding,
    train_step,
    params_shardings,
    mesh=None,
):
  """Returns a JIT-compiled train step function, which is loaded from a file if specified in the config."""
  batch_data_sharding = _jit_batch_sharding(config, data_sharding)
  if config.enable_diloco:
    functional_train = train_step
    batch_sharding = sharding.get_input_batch_sharding(config, batch_data_sharding)
    in_shardings = (state_mesh_shardings, batch_sharding, None)  # State, batch, rng
    out_shardings = (state_mesh_shardings, None)  # State, metrics
    static_argnums = ()  # We partial out the static argnums of model and config
    donate_argnums = 0  # This is the index of the state - we allow the compiler to make use of this memory.
  else:
    (
        functional_train,
        in_shardings,
        out_shardings,
        static_argnums,
        donate_argnums,
    ) = maxtext_utils.get_functional_train_with_signature(
        train_step,
        batch_data_sharding,
        state_mesh_shardings,
        model,
        config,
        params_shardings,
    )

  # Define the compilation of functional_train, either by loading the compiled version or wrapping a new one in a jit
  if config.compiled_trainstep_file != "":
    max_logging.log("Loading the compiled function...")
    # For NNX, model is the GraphDef (no .mesh); use the mesh passed explicitly instead.
    execution_mesh = mesh if mesh is not None else model.mesh
    execution_devices = execution_mesh.devices.flatten().tolist()
    # Need to pass train signature and state to determine i/o shapes of train_state for now.
    with (
        jax.set_mesh(execution_mesh),
        logical_axis_rules(config.logical_axis_rules),
    ):
      p_train_step = maxtext_utils.load_compiled(
          config,
          functional_train,
          state,
          execution_devices,
          data_sharding=data_sharding,
      )
    max_logging.log("Loaded compiled function!")
  else:
    compiler_options = max_utils.parse_libtpu_flags_to_dict(getattr(config, "compile_xla_flags", ""))
    p_train_step = jax.jit(
        functional_train,
        in_shardings=in_shardings,
        out_shardings=out_shardings,
        static_argnums=static_argnums,
        donate_argnums=donate_argnums,
        # Keep overwritten state leaves (e.g. Qwix FP8 statistics) eligible for donation.
        # Pruning their unused inputs forces fresh output buffers and can fragment device memory.
        keep_unused=True,
        compiler_options=compiler_options or None,
    )

  return p_train_step


def jit_eval_step(config, model, state_mesh_shardings, data_sharding, eval_step):
  """Returns a JIT-compiled eval step function."""
  batch_data_sharding = _jit_batch_sharding(config, data_sharding)
  (
      functional_eval,
      in_shardings,
      out_shardings,
      static_argnums,
      donate_argnums,
  ) = maxtext_utils.get_functional_eval_with_signature(
      eval_step, batch_data_sharding, state_mesh_shardings, model, config
  )

  p_eval_step = None
  if config.compiled_trainstep_file == "":
    compiler_options = max_utils.parse_libtpu_flags_to_dict(getattr(config, "compile_xla_flags", ""))
    p_eval_step = jax.jit(
        functional_eval,
        in_shardings=in_shardings,
        out_shardings=out_shardings,
        static_argnums=static_argnums,
        donate_argnums=donate_argnums,
        compiler_options=compiler_options or None,
    )

  return p_eval_step


def aot_compile_step(p_step, lower_args, compiler_options=None, prefix=""):
  """Lowers and compiles p_step ahead of time (warms the executable cache) and prints its memory stats."""
  jit_compiler_options = getattr(getattr(p_step, "_jit_info", None), "compiler_options_kvs", ())
  compile_options = None if (not compiler_options or jit_compiler_options) else compiler_options
  lowered = p_step.lower(*lower_args)
  cur_mesh = jax.sharding.get_abstract_mesh()
  explicit_axes = tuple(
      name
      for name, axis_type in zip(cur_mesh.axis_names, cur_mesh.axis_types)
      if axis_type == jax.sharding.AxisType.Explicit
  )
  if explicit_axes:
    # Lowering already captured explicit shardings. During compile(), JAX runs `custom_partitioning`
    # callbacks (e.g. Transformer Engine fused attention) under the ambient abstract mesh; leaving
    # Explicit axes active wraps callback ops in `Sharding` custom calls that survive past SPMD and
    # fail at codegen. Relax only Explicit axes to Auto while keeping `axis_names` intact (TE reads
    # `get_abstract_mesh().axis_names`). Lazy compiles bypassing `aot_compile_step` (such as
    # `jax_enable_pgle=True` or direct `jax.jit` calls inside `jax.set_mesh(explicit_mesh)`) are not
    # covered here.
    auto_mesh = cur_mesh.update_axis_types({name: jax.sharding.AxisType.Auto for name in explicit_axes})
    with jax.sharding.use_abstract_mesh(auto_mesh):
      compiled = lowered.compile(compiler_options=compile_options)
  else:
    compiled = lowered.compile(compiler_options=compile_options)
  max_utils.print_compiled_memory_stats(compiled.memory_analysis(), prefix=prefix)
  return compiled


def maybe_update_diloco_params_sharding_with_opt(
    config,
    state_mesh_shardings: diloco.DiLoCoTrainState,
) -> tuple[nnx.State, diloco.DiLoCoTrainState]:
  """Applies the Zero-1 optimizer sharding overlay to a `DiLoCoTrainState` sharding tree.

  Strips the leading `diloco` axis from `state_mesh_shardings.inner_state`, runs
  `sharding.maybe_update_params_sharding_with_opt`, and re-wraps the updated single-replica
  shardings into `DiLoCoTrainState` (updating `inner_state`, outer `params`, and
  `outer_opt_state`) so runtime training matches AOT compilation in `train_compile.py`.

  Args:
    config: MaxText configuration object.
    state_mesh_shardings: DiLoCo state mesh shardings before the Zero-1 overlay.

  Returns:
    A tuple of `(prev_params_shardings, updated_state_mesh_shardings)` where
    `prev_params_shardings` is the pre-Zero-1 single-replica `nnx.State` param sharding
    expected by inner `train_step`.
  """
  if not isinstance(state_mesh_shardings, diloco.DiLoCoTrainState):
    raise TypeError(
        f"enable_diloco requires state_mesh_shardings to be a DiLoCoTrainState, got {type(state_mesh_shardings)}."
    )
  single_replica_shardings = diloco_sharding.remove_diloco_from_sharding(state_mesh_shardings.inner_state)
  prev_params_shardings, updated_single_replica = sharding.maybe_update_params_sharding_with_opt(
      config, single_replica_shardings
  )
  if not config.shard_optimizer_over_data:
    return prev_params_shardings, state_mesh_shardings

  _, outer_params_sharding_state, _ = nnx.split(updated_single_replica.model, nnx.Param, ...)
  outer_params_sharding = outer_params_sharding_state.to_pure_dict()  # pyrefly: ignore[missing-attribute]
  outer_opt_state_sharding = (
      optax.TraceState(trace=outer_params_sharding),
      optax.EmptyState(),
  )
  updated_diloco_shardings = diloco.DiLoCoTrainState(
      inner_state=diloco_sharding.add_diloco_to_sharding(updated_single_replica),
      params=outer_params_sharding,
      outer_opt_state=outer_opt_state_sharding,
      step=state_mesh_shardings.step,
  )
  return prev_params_shardings, updated_diloco_shardings


def jit_train_and_eval_step(
    config,
    model,
    mesh,
    state,
    state_mesh_shardings,
    train_step,
    eval_step=None,
    eval_data_iterator=None,
    params_shardings=None,
):
  """Returns a JIT-compiled train and eval step function."""
  if config.enable_diloco:
    if not isinstance(state_mesh_shardings, diloco.DiLoCoTrainState):
      raise TypeError(
          f"enable_diloco requires state_mesh_shardings to be a DiLoCoTrainState, got {type(state_mesh_shardings)}."
      )
    # Inner train_step runs inside drjax.map_fn on a single replica, so it expects
    # single-replica nnx.State shardings without the leading 'diloco' axis.
    inner_state_mesh_shardings = diloco_sharding.remove_diloco_from_sharding(state_mesh_shardings.inner_state)
    if params_shardings is None:
      params_shardings, _ = sharding.maybe_update_params_sharding_with_opt(config, inner_state_mesh_shardings)
    train_step_partial = functools.partial(train_step, model, config, inner_state_mesh_shardings, params_shardings)
    train_step = diloco.build_diloco_train_step(
        config,
        train_step_partial,
        mesh=mesh,
        outer_params_shardings=state_mesh_shardings.params,
    )
  data_sharding_for_train = sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules)
  data_sharding_for_eval = sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules_for_eval)
  p_train_step = jit_train_step(
      config,
      model,
      state,
      state_mesh_shardings,
      data_sharding_for_train,
      train_step,
      params_shardings,
      mesh=mesh,
  )
  p_eval_step = None
  if eval_data_iterator:
    p_eval_step = jit_eval_step(config, model, state_mesh_shardings, data_sharding_for_eval, eval_step)

  return p_train_step, p_eval_step


class _ReorderedDataIterator:
  """Applies a reorder function to each batch."""

  def __init__(self, reorder_fn, data_iterator):
    self.reorder_fn = reorder_fn
    self.data_iterator = data_iterator

  def __iter__(self):
    return self

  def __next__(self):
    return self.reorder_fn(next(self.data_iterator))

  def reset(self):
    self.data_iterator.reset()


def _reorder_data_iterator_for_loader(reorder_fn, data_iterator):
  """Wraps the data iterator, or each element of an iterator list, with the reorder view."""
  if isinstance(data_iterator, list):
    return [_ReorderedDataIterator(reorder_fn, iterator) for iterator in data_iterator]
  return _ReorderedDataIterator(reorder_fn, data_iterator)


def setup_train_loop(config, recorder, devices=None, elastic_retry_cache=None, mesh=None):
  """Set up prerequisites for the training loop -

      checkpoint_manager, PRNG keys, Mesh, Model and optimizer.
      Set up data iterator and tokenizer, initialize the model.

  Args:
    config: The training config.
    recorder: Goodput recorder.
    devices: Devices to build the mesh from; defaults to all devices.
    elastic_retry_cache: Optional `elastic_utils.RetryCache`. An elastic retry on the same slices reuses the mesh and
      abstract model cached in it instead of building them again. In snapshot mode its `snapshotter` holds the
      in-memory snapshot of the previous attempt, which the train state is restored from.
    mesh: A prebuilt mesh to train on instead of the one derived from `config` (e.g. a submesh of the devices).

  Returns:
    init_rng:
    checkpoint_manager: Orbax checkpointer
    state_mesh_annotations: the mesh annotations for the train state
    model:
    mesh:
    learning_rate_schedule:
    data_iterator:
    data_loader:
    rampup_manager: the class managing rampup batch sizes
    train_state: the initialized train state. For NNX, this is a TrainStateNNX instance
  """
  # pylint: disable=import-outside-toplevel
  from maxtext.input_pipeline.input_pipeline_interface import create_data_iterator

  with maybe_record_goodput(recorder, GoodputEvent.TPU_INIT):
    init_rng = jax.random.PRNGKey(config.init_weights_seed)
    if mesh is None:
      # Build the mesh, or take the one from the previous elastic attempt if it ran on the same slices.
      # `elastic_retry_cache` is None outside elastic training, in which case the mesh is simply built.
      mesh = elastic_utils.get_or_build(
          elastic_retry_cache,
          "mesh",
          functools.partial(maxtext_utils.get_mesh_from_config, config, devices),
      )
    context_parallel_size = mesh.shape.get(config.context_sharding, 1)
    # Create abstract NNX model. Like the mesh, it is reused across elastic attempts on the same slices: it holds
    # only shapes and the graphdef, no device arrays, so it survives the cleanup after an elastic event.
    _create_model_partial, model = elastic_utils.get_or_build(
        elastic_retry_cache,
        "abstract_model",
        functools.partial(model_creation_utils.create_nnx_abstract_model, config, mesh, devices),
    )
    learning_rate_schedule, tx = create_training_optimizer(config, model, mesh=mesh)

    # The train state is wrapped in the TrainStateNNX module.
    def create_train_state_fn():
      model = _create_model_partial()
      wrt = (
          getattr(nnx, "LoRAParam", nnx.Param)
          if getattr(getattr(config, "lora", None), "enable_lora", False)
          else nnx.Param
      )
      if bool(getattr(config, "selective_host_offload", False)):
        from maxtext.m3.infra import offload as m3_offload  # pylint: disable=import-outside-toplevel

        optimizer = m3_offload.make_optimizer(model, tx, config, wrt=wrt)
      else:
        optimizer = nnx.Optimizer(model, tx, wrt=wrt)
      return train_state_nnx.TrainStateNNX(model, optimizer)

    init_state_fn = create_train_state_fn
    checkpoint_manager = create_checkpoint_manager(config, mesh, init_state_fn)
    if checkpoint_manager is not None:
      checkpoint_step = checkpointing.latest_step(checkpoint_manager)
      if checkpoint_step is not None:
        validate_completed_steps(checkpoint_step + 1, config.steps)

  with maybe_record_goodput(recorder, GoodputEvent.TRAINING_PREPARATION):
    data_iterator, eval_data_iterator = create_data_iterator(config, mesh)
    # Validate context parallelism with packing configuration
    context_parallel_strategy = config.context_parallel_strategy.lower()
    if context_parallel_size > 1 and config.packing:
      if context_parallel_strategy not in (
          "all_gather",
          "ring",
          "ulysses",
          "usp",
      ):
        raise ValueError(
            "Context parallelism with sequence packing supports context_parallel_strategy='all_gather', 'ring', "
            "'ulysses', or 'usp'."
        )
      if (
          config.hardware in ("gpu", "gpu_multiprocess")
          and config.attention == "cudnn_flash_te"
          and not (context_parallel_strategy == "ring" and config.context_parallel_load_balance)
      ):
        raise ValueError("Packing is only supported for load balanced ring attention with context parallelism for GPU.")

    shaped_batch = maxtext_utils.get_shaped_batch(config)
    max_utils.maybe_bootstrap_te_moe(config, mesh, shaped_batch)

    # In snapshot mode the retry cache carries the snapshotter across attempts; the state is restored from its
    # latest snapshot when that is at least as recent as the latest checkpoint.
    if elastic_retry_cache is None:
      snapshotter = None
    else:
      snapshotter = elastic_retry_cache.snapshotter
    state, _, state_mesh_shardings, data_iterator, was_restored = maxtext_utils.setup_training_state(
        data_iterator,
        config,
        mesh,
        checkpoint_manager,
        init_state_fn,
        snapshotter=snapshotter,
    )
    if getattr(getattr(config, "lora", None), "enable_lora", False) and getattr(config.lora, "lora_restore_path", None):
      # Restore standalone LoRA adapter weights onto the base model state after initialization.
      target_model_state = (
          state["model"]
          if (isinstance(state, (nnx.State, dict)) and "model" in state)
          else getattr(state, "model", state)
      )
      # pyrefly: ignore[bad-argument-type]
      lora_utils.restore_lora_from_path(target_model_state, config, mesh=mesh)
      _, _, state_mesh_shardings = maxtext_utils.get_abstract_state_nnx(config, mesh, init_state_fn, True)
    with logical_axis_rules(config.logical_axis_rules):
      # We only need the graphdef here; it's merged with state below. Avoid
      # nnx.get_abstract_model: it eagerly builds a NamedSharding for every variable
      # under jax.set_mesh(mesh) and rejects any logical name missing from
      # logical_axis_rules (e.g. concat_embed on the MTP kernel). Tracing shapes
      # without a mesh skips sharding resolution, so it avoids the crash.
      state_graphdef = nnx.graphdef(nnx.eval_shape(init_state_fn))

    if isinstance(state, diloco.DiLoCoTrainState):
      state_params = state.params
      if hasattr(state_mesh_shardings, "model"):
        _, state_mesh_shardings_params, _ = nnx.split(state_mesh_shardings.model, nnx.Param, ...)
      else:
        state_mesh_shardings_params = state_mesh_shardings.params
    else:
      with logical_axis_rules(config.logical_axis_rules):
        _, state_params, _ = nnx.split(state.model, nnx.Param, ...)
        _, state_mesh_shardings_params, _ = nnx.split(state_mesh_shardings.model, nnx.Param, ...)

    if config.enable_diloco:
      with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
        outer_params_sharding = (
            state_mesh_shardings_params.to_pure_dict()  # pyrefly: ignore[missing-attribute]
            if isinstance(state_mesh_shardings_params, nnx.State)
            else state_mesh_shardings_params
        )
        if not isinstance(state, diloco.DiLoCoTrainState):
          state, outer_opt_state_sharding = diloco.build_diloco_state(config, lambda: state, mesh=mesh)
        else:
          outer_opt_state_sharding = (
              optax.TraceState(trace=outer_params_sharding),
              optax.EmptyState(),
          )

        # create state_mesh_shardings for the DilocoState
        step_mesh = state_mesh_shardings.optimizer.step.mesh
        inner_state_shardings = diloco_sharding.add_diloco_to_sharding(state_mesh_shardings)
        state_mesh_shardings = diloco.DiLoCoTrainState(
            inner_state_shardings,
            # Match the outer params' pure-dict structure (build_diloco_state stores
            # outer_params via to_pure_dict), so the sharding tree matches the state tree.
            outer_params_sharding,
            outer_opt_state_sharding,
            jax.sharding.NamedSharding(  # pyrefly: ignore[bad-argument-type]
                mesh=step_mesh, spec=jax.sharding.PartitionSpec()
            ),
        )

    # Apply reordering wrapper to data iterators if context parallelism is enabled.
    # `reordered_cp_size` is the single source of truth for the permutation the
    # batch carries; consumers that assume it (the LoadBalanced* Splash masks,
    # MTP's shift-by-one) read the same helper rather than re-deriving it.
    data_iterator_for_loader = data_iterator
    reorder_cp_size = max_utils.reordered_cp_size(config, mesh)
    with jax.set_mesh(mesh):
      if reorder_cp_size > 1:
        # Determine load balancing reorder strategy (resolves AUTO).
        reorder_strategy = max_utils.resolve_reorder_strategy(config)
        reorder_fn = maxtext_utils.get_reorder_callable(
            reorder_cp_size,
            config.shard_mode,
            reorder_strategy,
            config.hardware,
        )
        # data_iterator itself stays unwrapped because checkpointing dispatches on
        # its concrete type; only batch consumers receive the reordered view.
        data_iterator_for_loader = _reorder_data_iterator_for_loader(reorder_fn, data_iterator)
        if eval_data_iterator:
          eval_data_iterator = _ReorderedDataIterator(reorder_fn, eval_data_iterator)

    # Reconcile rampup batch manager against the restored training step (covering
    # external `load_full_state_path` restores where `checkpoint_manager` is empty).
    completed_steps = get_first_step_from_state(state) if config.enable_rampup_batch_size else 0
    rampup_manager = create_rampup_manager(config, completed_steps)

    # Create data_loader AFTER reordering wrapper and rampup reconciliation are applied
    data_loader = create_dataloader(config, mesh, data_iterator_for_loader, recorder, rampup_manager)

    # TODO: support sharding in vit for multimodal
    if not config.using_pipeline_parallelism and not config.use_multimodal:
      # The vocab tensor(s) of shape [vocab, embed] (and transpose) are not sharded by stage
      sharding.assert_params_sufficiently_sharded(state_params, mesh, config.sharding_tolerance)

    # print weights sharding info under debug sharding mode
    if config.debug_sharding:
      # TODO: Study how to get logical annotations of NNX module. Because of eager sharding, we
      # probably already lost the logical partition info at this moment.
      logical_annotations_params = None

      max_utils.print_non_trivial_mesh_axis(model.mesh)  # pyrefly: ignore[missing-attribute]
      maxtext_utils.print_shardings_params(
          state_params,
          state_mesh_shardings_params,
          mesh,
          logical_annotations_params,
      )

  if config.enable_diloco:
    # Don't merge the DiLoCoTrainState into the plain-model graphdef. The inner
    # train step needs that graphdef as jit_model; the wrapper passes through as state.
    train_state = state
    if was_restored:  # pyrefly: ignore[unbound-name]
      # DiLoCo keeps the global weights outside the model; the hook gets a copy of the abstract model that holds them.
      restored_model = nnx.clone(model)  # pyrefly: ignore[unbound-name]
      nnx.update(restored_model, state.params)
      model_creation_utils.validate_loaded_weights(restored_model)
    model = state_graphdef  # pyrefly: ignore[unbound-name]
  else:
    train_state = nnx.merge(state_graphdef, state)  # pyrefly: ignore[unbound-name]
    model = train_state.model
    if was_restored:  # pyrefly: ignore[unbound-name]
      model_creation_utils.validate_loaded_weights(model)

  return (
      init_rng,
      checkpoint_manager,
      state_mesh_shardings,
      model,
      mesh,
      learning_rate_schedule,
      data_iterator,
      data_loader,
      rampup_manager,
      eval_data_iterator,
      train_state,
  )


def validate_train_config(config):
  """Validates the configuration is set correctly for 'train.py'."""

  if getattr(config, "use_dpo", False):
    raise ValueError("Legacy DPO implementation in train.py is removed. Please use post-training train_dpo.py instead.")

  assert config.run_name, "Erroring out, need a real run_name"
  if config.dataset_path and not config.dataset_path.startswith("gs://"):
    max_logging.log("WARNING: 'dataset_path' might be pointing your local file system")
  if not config.base_output_directory.startswith("gs://"):
    max_logging.log("WARNING: 'base_output_directory' might be pointing your local file" " system")
  assert config.steps > 0, "You must set steps or learning_rate_schedule_steps to a positive integer."

  if config.quantization in ("fp8", "nanoo_fp8"):
    # pylint: disable=line-too-long
    assert config.gradient_accumulation_steps == 1, (
        "fp8 can't be used with gradient_accumulation_steps right now. Please"
        " use other quantization or set gradient_accumulation_steps to 1"
    )

  if config.packing and config.dataset_type == "synthetic" and config.max_segments_per_seq < 2:
    max_logging.log(
        "WARNING: Sequence packing is essentially ignored for synthetic data when "
        "max_segments_per_seq < 2. Set max_segments_per_seq >= 2 or use a real "
        "dataset to use sequence packing."
    )


def validate_completed_steps(completed_steps: int, config_steps: int):
  """Raises RuntimeError if training has already completed up to config_steps."""
  if completed_steps >= config_steps:
    raise RuntimeError(
        f"Requested training up to step {config_steps}, but a checkpoint already exists at step {completed_steps - 1} "
        f"(which means {completed_steps} steps have been completed). "
        f"Did you mean to continue training past step {completed_steps} (you should set steps > {completed_steps}) "
        f"or to not load the checkpoint (use enable_checkpointing=False?)"
    )


def maybe_apply_dcn_throttling(config):
  """Applies programmatic traffic control (tc) bandwidth limit if configured."""
  if not config.dcn_bandwidth_limit:
    return

  interface = config.dcn_bandwidth_interface

  # Always clean up any existing traffic control rule on the interface first.
  try:
    subprocess.run(
        ["tc", "qdisc", "del", "dev", interface, "root"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    max_logging.error(f"Failed to clean up existing traffic control on {interface}: {e}")

  rate = config.dcn_bandwidth_limit
  burst = config.dcn_bandwidth_burst
  latency = config.dcn_bandwidth_latency

  max_logging.log(f"Applying tc egress limit of {rate} (burst: {burst}, latency: {latency}) on {interface}...")
  try:
    cmd = [
        "tc",
        "qdisc",
        "add",
        "dev",
        interface,
        "root",
        "tbf",
        "rate",
        rate,
        "burst",
        burst,
        "latency",
        latency,
    ]
    subprocess.run(cmd, check=True)
    max_logging.log("DCN Bandwidth throttling applied successfully.")
  except Exception as e:  # pylint: disable=broad-exception-caught
    max_logging.error(f"Failed to apply DCN bandwidth throttling: {e}")


def maybe_cleanup_dcn_throttling(config):
  """Cleans up traffic control (tc) rules."""
  if not config.dcn_bandwidth_limit:
    return

  interface = config.dcn_bandwidth_interface
  max_logging.log(f"Cleaning up tc egress limit on {interface}...")
  try:
    subprocess.run(
        ["tc", "qdisc", "del", "dev", interface, "root"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    max_logging.log("DCN Bandwidth throttling cleaned up successfully.")
  except Exception as e:  # pylint: disable=broad-exception-caught
    max_logging.error(f"Failed to clean up DCN bandwidth throttling: {e}")
