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

"""Save a Cross Ahead of Time Compiled (XAOT) version of train.py's train step

Generates shaped versions of state and data without ever constructing them, so
its possible
to compile with target hardware (e.g. hundreds/thousands of chips), without
using the hardware.
This helpfully detects if your configuration would run into memory problems
(OOM) on the target hardware,
before having to use the target hardware - you will see the same OOM error
message during this compilation
as you would on the target hardware.
"""

import contextlib
import functools
import os
from typing import Sequence

from absl import app
from flax import nnx
from flax.core.spmd import logical_axis_rules as axis_rules
import jax
from jax.experimental.serialize_executable import serialize
from jax.experimental.topologies import get_topology_desc
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh
from maxtext.common import train_state_nnx
from maxtext.common.common_types import ShardMode
from maxtext.configs import pyconfig
from maxtext.m3.core.interfaces import CausalLM
from maxtext.optimizers import optimizers
from maxtext.trainers.diloco import diloco
from maxtext.trainers.pre_train import train
from maxtext.utils import accelerator_to_spec_map
from maxtext.utils import gcs_utils
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import memory_report
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding

# pylint: disable=too-many-positional-arguments


def validate_config(config):
  """Validates the config is is setup correctly to compile, returning a useful error message if not."""
  assert config.compile_topology != "", (
      "You must pass your desired target hardware in compile_topology, e.g." " compile_topology=v5e-256"
  )
  assert config.compile_topology_num_slices > 0, "You must set compile_topology_num_slices to a positive integer"


@contextlib.contextmanager
def transformer_engine_mesh_context(config):
  """Sets TransformerEngine's global mesh resource for GPU compiles, as `train.py` does for training.

  TE's custom partitioners and its MoE bootstrap read the mesh resource while tracing and lowering. Unlike
  `max_utils.maybe_get_transformer_engine_context`, compile errors raised in the body propagate unchanged.
  """
  if config.hardware not in ("gpu", "gpu_multiprocess"):
    yield
    return
  try:
    from transformer_engine.jax.sharding import MeshResource, global_shard_guard  # pylint: disable=import-outside-toplevel
  except ImportError:
    yield
    return
  mesh_resource = MeshResource(  # pytype: disable=wrong-arg-types
      dp_resource="data",
      tp_resource="tensor",
      tpsp_resource="tensor_sequence",
      fsdp_resource="fsdp",
      pp_resource=None,  # pyrefly: ignore[bad-argument-type]
      cp_resource="context",
      ep_resource="expert",
  )
  with global_shard_guard(mesh_resource):
    yield


def get_topology_mesh(config):
  """Get the target hardware devices, and create configured mesh with them"""
  if config.internal_compile:
    topology_devices = get_topology_desc(
        platform="tpu",
        topology_name=config.compile_topology,
        num_slices=config.compile_topology_num_slices,
    ).devices
  else:
    target_hardware = accelerator_to_spec_map.get_system_characteristics(config.compile_topology)
    if target_hardware.platform == "gpu":
      # Disable sharded autotuning. This is an optimization to distribute
      # autotuning across the fleet, but can cause hangs with AoT compilation.
      os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_shard_autotuning=false"
      jax.config.update("mock_num_gpu_processes", config.compile_topology_num_slices)
      topology_devices = jax.devices()
    else:
      topology_devices = get_topology_desc(
          platform=target_hardware.platform,
          topology_name=target_hardware.topology_name,
          chip_config_name=target_hardware.chip_config_name,
          chips_per_host_bounds=target_hardware.chips_per_host_bounds,
          num_slices=config.compile_topology_num_slices,
          wrap=target_hardware.wrap,
      ).devices
  jax.config.update("jax_use_shardy_partitioner", config.shardy)
  jax.config.update(
      "jax_remove_size_one_mesh_axis_from_type",
      config.remove_size_one_mesh_axis_from_type,
  )
  topology_device_mesh = maxtext_utils.create_device_mesh(config, topology_devices)
  mesh_axis_type = AxisType.Explicit if config.shard_mode == ShardMode.EXPLICIT else AxisType.Auto
  topology_mesh = Mesh(
      topology_device_mesh,
      config.mesh_axes,
      axis_types=(mesh_axis_type,) * len(config.mesh_axes),
  )
  return topology_mesh


def _collect_nnx_activation_shardings(create_model_fn, config, mesh):
  """Runs an abstract NNX forward pass to populate `_ACTIVATION_SHARDINGS_DUMP`.

  `get_abstract_state_nnx_with_graphdef` only traces `__init__`; activation shardings need
  a forward pass to be collected.
  """
  input_shape = (config.micro_batch_size_to_train_on, config.max_target_length)
  abstract_input = jax.ShapeDtypeStruct(input_shape, jnp.int32)

  def _nnx_forward(decoder_input_tokens, decoder_positions, decoder_segment_ids):
    model_instance = create_model_fn()
    # TODO(m3): Remove this CausalLM bridge once use_m3_model=true AOT compilation migrates off
    # legacy `train_compile.py` onto `M3Trainer.compile_aot()`.
    if isinstance(model_instance, CausalLM):
      return model_instance(decoder_input_tokens, decoder_positions, decoder_segment_ids)
    return model_instance(
        decoder_input_tokens=decoder_input_tokens,
        decoder_positions=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        enable_dropout=False,
    )

  with jax.set_mesh(mesh), axis_rules(config.logical_axis_rules):
    jax.eval_shape(_nnx_forward, abstract_input, abstract_input, abstract_input)


def get_shaped_inputs(topology_mesh, config):
  """Get shaped abstractions of inputs to train_step: state, batch and rng"""
  # Construct the model and optimizer to get shaped versions of the state
  _create_model_partial, model = model_creation_utils.create_nnx_abstract_model(config, topology_mesh)
  # The learning_rate_schedule is baked into the compiled object.
  learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)
  # pass in model for muon
  tx = optimizers.get_optimizer(config, learning_rate_schedule, model, mesh=topology_mesh)

  def create_train_state_fn():
    nnx_model = _create_model_partial()
    wrt = (
        getattr(nnx, "LoRAParam", nnx.Param)
        if getattr(getattr(config, "lora", None), "enable_lora", False)
        else nnx.Param
    )
    if bool(getattr(config, "selective_host_offload", False)):
      from maxtext.m3.infra import offload as m3_offload  # pylint: disable=import-outside-toplevel

      optimizer = m3_offload.make_optimizer(nnx_model, tx, config, wrt=wrt)
    else:
      optimizer = nnx.Optimizer(nnx_model, tx, wrt=wrt)
    return train_state_nnx.TrainStateNNX(nnx_model, optimizer)

  init_state_fn = create_train_state_fn

  # Shaped state + NNX graphdef (for get_functional_train_with_signature) in a single eval_shape trace.
  abstract_state, logical_annotations, state_mesh_shardings, model = maxtext_utils.get_abstract_state_nnx_with_graphdef(
      config, topology_mesh, init_state_fn, True
  )

  # Shaped batch
  data_sharding = sharding.get_input_data_sharding(config, topology_mesh)
  shaped_batch = maxtext_utils.get_shaped_batch(config, batch_sharding=data_sharding)

  shaped_train_args = (
      abstract_state,
      shaped_batch,
  )  # NNX doesn't use dropout_rng
  shaped_train_kwargs = {}

  # Collect NNX activation shardings via an abstract forward pass (must run
  # after get_abstract_state_nnx_with_graphdef, which only traces __init__).
  if config.debug_sharding:
    _collect_nnx_activation_shardings(_create_model_partial, config, topology_mesh)

  return (
      shaped_train_args,
      shaped_train_kwargs,
      state_mesh_shardings,
      logical_annotations,
      model,
  )


def maybe_record_te_moe_capacity(config, topology_mesh, shaped_batch):
  """Records the TE MoE EP receive capacities for compilation without creating an NCCL EP group.

  The MoE layers read the bootstrapped receive capacity while tracing; an ahead-of-time compile has no live EP
  group to bootstrap, so only the sizing is recorded.
  """
  if getattr(config, "te_moe_block", False):
    max_utils.maybe_bootstrap_te_moe(config, topology_mesh, shaped_batch, compile_only=True)


def _check_compiled_trainstep_file_not_te_compile_only(config, topology_mesh) -> None:
  """Rejects serializing compile-only TE MoE AoT executables whose NCCL-EP stages are zero placeholders."""
  if (
      getattr(config, "compiled_trainstep_file", "") != ""
      and max_utils.is_te_moe_compile_only()
      and topology_mesh.shape.get("expert", 1) > 1
  ):
    raise ValueError(
        "Cannot serialize compiled_trainstep_file under compile-only TE MoE AoT at EP > 1: "
        "NCCL-EP dispatch/combine stages are replaced by zero placeholders for compile and memory "
        "analysis only. Leave compiled_trainstep_file empty for AoT analysis, or compile on live GPUs."
    )


def jit_and_compile(
    func,
    func_input_args,
    func_input_kwargs,
    mesh,
    in_shardings,
    out_shardings,
    static_argnums,
    donate_argnums,
    config,
    logical_axis_rules,
):
  """Jit, lower, and compile func."""
  # `with mesh:` is only needed for drjax (enable_diloco); omit it otherwise to match train.py.
  mesh_ctx = mesh if config.enable_diloco else contextlib.nullcontext()
  with jax.set_mesh(mesh), mesh_ctx, logical_axis_rules:
    jitted = jax.jit(
        func,
        in_shardings=in_shardings,
        out_shardings=out_shardings,
        static_argnums=static_argnums,
        donate_argnums=donate_argnums,
        # Match jit_train_step: retain overwritten state inputs so their buffers can be donated.
        keep_unused=True,
    )
    maxtext_utils.maybe_dump_jaxpr(config, jitted, func_input_args)
    lowered = jitted.lower(*func_input_args, **func_input_kwargs)
  # Import libtpu flags as compiler options. Defaults to empty dict if string is empty.
  compiler_options = max_utils.parse_libtpu_flags_to_dict(config.compile_xla_flags)
  compiled = lowered.compile(compiler_options=compiler_options)
  return compiled


def save_compiled(compiled, save_name):
  """Serialize and save the compiled function."""
  serialized, _, _ = serialize(compiled)
  with open(save_name, "wb") as f:
    f.write(serialized)


def is_oom(argv: Sequence[str]) -> bool:
  """Function returns a boolean indicating whether OOM happens"""
  # Parse and validate configuration
  config = pyconfig.initialize(argv)
  validate_config(config)

  # Create target mesh
  topology_mesh = get_topology_mesh(config)

  # Print system information after building the compile topology to avoid
  # prematurely initializing the backend.
  max_utils.print_system_information()

  with transformer_engine_mesh_context(config):
    # Get shaped inputs
    (
        shaped_train_args,
        shaped_train_kwargs,
        state_mesh_shardings,
        _,
        model,
    ) = get_shaped_inputs(topology_mesh, config)
    maybe_record_te_moe_capacity(config, topology_mesh, shaped_train_args[1])

    # Update params_shardings when shard_optimizer_over_data is enabled (Zero-1)
    params_shardings, state_mesh_shardings = sharding.maybe_update_params_sharding_with_opt(config, state_mesh_shardings)

    input_state_mesh_shardings = sharding.build_zero1_input_state_mesh_shardings(
        config, state_mesh_shardings, params_shardings
    )

    # Get data sharding
    data_sharding = sharding.get_batch_sharding_for_batch(
        config,
        sharding.get_input_data_sharding(config, topology_mesh),
        shaped_train_args[1],
    )

    # Get function to compile and shardings
    (
        func_to_compile,
        in_shard,
        out_shard,
        static_argnums,
        donate_argnums,
    ) = maxtext_utils.get_functional_train_with_signature(
        train.train_step,
        data_sharding,
        input_state_mesh_shardings,
        model,
        config,
        params_shardings,
    )

    try:
      _ = jit_and_compile(
          func_to_compile,
          shaped_train_args,
          shaped_train_kwargs,
          topology_mesh,
          in_shard,
          out_shard,
          static_argnums,
          donate_argnums,
          config,
          axis_rules(config.logical_axis_rules),
      )
      return False
    except Exception as e:
      # return true if OOM error happens
      # OOM error looks like
      # Check failed: entries[i] <= std::numeric_limits<uint32_t>::max()
      # jax.errors.JaxRuntimeError: RESOURCE_EXHAUSTED: Allocation ...
      # jax.errors.JaxRuntimeError: INTERNAL: RET_CHECK failure ...
      message = str(e).lower()
      if "resource_exhausted" in message or "hbm" in message:
        return True
      raise e


def main(argv: Sequence[str]) -> None:
  jax.config.update("jax_default_prng_impl", "unsafe_rbg")
  os.environ["LIBTPU_INIT_ARGS"] = (
      os.environ.get("LIBTPU_INIT_ARGS", "") + " --xla_tpu_spmd_rng_bit_generator_unsafe=true"
  )
  print("Starting train_compile.py...", flush=True)

  # Parse and validate configuration
  config = pyconfig.initialize(argv)
  jax.config.update("jax_default_prng_impl", config.prng_impl)
  jax.config.update("jax_use_shardy_partitioner", config.shardy)
  validate_config(config)

  # Create target mesh
  topology_mesh = get_topology_mesh(config)

  # Print system information after building the compile topology to avoid
  # prematurely initializing the backend.
  max_utils.print_system_information()

  with transformer_engine_mesh_context(config):
    # Get shaped inputs
    (
        shaped_train_args,
        shaped_train_kwargs,
        state_mesh_shardings,
        logical_annotations,
        model,
    ) = get_shaped_inputs(topology_mesh, config)
    maybe_record_te_moe_capacity(config, topology_mesh, shaped_train_args[1])
    _check_compiled_trainstep_file_not_te_compile_only(config, topology_mesh)

    # Update params_shardings when shard_optimizer_over_data is enabled (Zero-1)
    params_shardings, state_mesh_shardings = sharding.maybe_update_params_sharding_with_opt(config, state_mesh_shardings)

    input_state_mesh_shardings = sharding.build_zero1_input_state_mesh_shardings(
        config, state_mesh_shardings, params_shardings
    )

    # Get data sharding
    data_sharding = sharding.get_batch_sharding_for_batch(
        config,
        sharding.get_input_data_sharding(config, topology_mesh),
        shaped_train_args[1],
    )
    if config.enable_diloco:
      # Build abstract DiLoCo state and shardings for AOT compilation.
      # Keep the single-replica shardings for inner train_step, which runs inside drjax.map_fn.
      single_replica_state_shardings = state_mesh_shardings
      abstract_state = shaped_train_args[0]
      diloco_state, state_mesh_shardings, _ = diloco.build_abstract_diloco_state(
          config, abstract_state, single_replica_state_shardings, topology_mesh
      )
      # For NNX, shaped_train_args has 2 elements (state, batch) — no rng; pass None for prng.
      shaped_rng_arg = shaped_train_args[2] if len(shaped_train_args) > 2 else None
      shaped_train_args = (diloco_state, shaped_train_args[1], shaped_rng_arg)

      # Wrap train_step with diloco
      train_step_partial = functools.partial(
          train.train_step, model, config, single_replica_state_shardings, params_shardings
      )
      train_step_fn = diloco.build_diloco_train_step(
          config,
          train_step_partial,
          outer_params_shardings=state_mesh_shardings.params,
      )

      # For DiLoCo, the train_step_fn is already fully wrapped and takes (state, batch, prng)
      func_to_compile = train_step_fn
      func_to_compile.__name__ = "train_step"
      in_shard = (state_mesh_shardings, data_sharding, None)  # State, batch, rng
      out_shard = (state_mesh_shardings, None)  # State, metrics
      static_argnums = ()
      donate_argnums = 0
    else:
      # Get function to compile and shardings
      (
          func_to_compile,
          in_shard,
          out_shard,
          static_argnums,
          donate_argnums,
      ) = maxtext_utils.get_functional_train_with_signature(
          train.train_step,
          data_sharding,
          input_state_mesh_shardings,
          model,
          config,
          params_shardings,
      )

    # print weights sharding info under debug sharding mode
    if config.debug_sharding:
      max_utils.print_non_trivial_mesh_axis(topology_mesh)
      maxtext_utils.print_shardings_params(
          shaped_train_args[0],
          state_mesh_shardings,
          topology_mesh,
          logical_annotations,
      )

    # Compile
    print("Jitting and compiling train step...", flush=True)
    compiled = jit_and_compile(
        func_to_compile,
        shaped_train_args,
        shaped_train_kwargs,
        topology_mesh,
        in_shard,
        out_shard,
        static_argnums,
        donate_argnums,
        config,
        axis_rules(config.logical_axis_rules),
    )
    print("Jitting and compilation complete!", flush=True)

    # Serialize and save the compiled object
    if config.compiled_trainstep_file != "":
      _check_compiled_trainstep_file_not_te_compile_only(config, topology_mesh)
      print("Saving compiled object...")
      save_compiled(compiled, config.compiled_trainstep_file)
      print("Successfully saved compiled object as" f" {config.compiled_trainstep_file}")
    print("Finished train_compile.py successfully!", flush=True)
    print(f"Cost analysis: {compiled.cost_analysis()}")
    memory_analysis = compiled.memory_analysis()
    print(f"Memory analysis: {memory_analysis}")
    # arg + out + temp - alias overstates HBM use; the compiler's peak is the number to compare against HBM capacity.
    peak_bytes = getattr(memory_analysis, "peak_memory_in_bytes", None)
    if peak_bytes:
      print(f"Peak memory: {peak_bytes / 2**30:.2f} GiB")
    if memory_analysis is not None:
      print(
          memory_report.format_memory_report(memory_report.memory_report({"update": compiled}, {})),
          flush=True,
      )

    # Dump HLO if requested
    if config.dump_hlo:
      gcs_utils.upload_dump(
          config.dump_hlo_local_dir,
          config.dump_hlo_gcs_dir,
          module_name=config.dump_hlo_module_name,
          delete_local_after=config.dump_hlo_delete_local_after,
          all_host_upload=config.dump_hlo_upload_all,
      )


if __name__ == "__main__":
  app.run(main)
