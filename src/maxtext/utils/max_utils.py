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

"""Common Max Utils needed by multiple modules.
All the functions include MaxText modules, such as Pyconfig, should be moved to MaxText utils file.
"""

import collections
from collections.abc import Mapping, Sequence
import functools
import inspect
from functools import partial
import math
import os
import socket
import re
import subprocess
import time
from typing import Any

from packaging.version import Version

from etils import epath
import flax
from flax.core.spmd import get_logical_axis_rules
import jax
from jax.core import Tracer
from pathlib import Path
from contextlib import contextmanager, nullcontext
from jax.experimental import mesh_utils
from jax.experimental.xla_metadata import set_xla_metadata
from jax.sharding import PartitionSpec as P
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from orbax.checkpoint.experimental.emergency.multi_tier_checkpointing import initialization
import psutil

from maxtext.utils import elastic_utils
from maxtext.common.gcloud_stub import is_decoupled
from maxtext.common.gcloud_stub import writer, _TENSORBOARDX_AVAILABLE, StubSummaryWriter
from maxtext.utils import max_logging
from maxtext.common.common_types import MODEL_MODE_PREFILL, MODEL_MODE_AUTOREGRESSIVE, MODEL_MODE_TRAIN, ReorderStrategy

initialize_multi_tier_checkpointing = initialization.initialize_multi_tier_checkpointing
HYBRID_RING_64X4 = "hybrid_ring_64x4"
HYBRID_RING_32X8 = "hybrid_ring_32x8"
TPU7X_TORUS_YX_ZCORE = "tpu7x_torus_yx_zcore"
SINGLE_TC_SNAKE_Y_XZ = "single_tc_snake_y_xz"

# pylint: disable=too-many-positional-arguments


def parse_libtpu_flags_to_dict(flags_str: str) -> dict:
  """
  Parses a string of XLA flags into a dictionary of compilation options.
  This function is only for compilation usage.
  """
  if not flags_str or not flags_str.strip():
    return {}

  # Clean the string by removing line-continuation backslashes
  cleaned_str = flags_str.replace("\\", " ")

  # Split by any whitespace (handles single spaces, multiple spaces, newlines)
  tokens = cleaned_str.split()

  options_dict = {}

  # Regex to strictly match '--key=value' for an isolated token
  # Key assumes alphanumeric + underscores. Value is anything after the '='.
  token_pattern = re.compile(r"^--([a-zA-Z0-9_]+)=(.+)$")

  for token in tokens:
    match = token_pattern.match(token)
    if not match:
      # Throw an error immediately if any token fails the strict format
      raise ValueError(f"Invalid flag format detected: '{token}'. Expected format: '--key=value'")

    key, value = match.groups()

    # Optional: Catch duplicate flags
    if key in options_dict:
      raise ValueError(f"Duplicate flag detected: '--{key}'")

    options_dict[key] = value

  return options_dict


def xla_strips_optimization_barriers(compile_xla_flags: str = "") -> bool:
  """Returns whether --xla_tpu_aggressive_opt_barrier_removal is set to a value that strips barriers in the compile.

  libtpu removes optimization barriers before scheduling when the flag is true or ENABLED; false, DISABLED and the
  default keep them. Values are compared case-insensitively, and 1 counts as true. `compile_xla_flags` reaches the
  compiler as per-compile options, which override LIBTPU_INIT_ARGS and XLA_FLAGS, so the environment is read only
  when `compile_xla_flags` does not set the flag. The environment may repeat a flag, which
  `parse_libtpu_flags_to_dict` rejects, so it is scanned token by token and its last setting wins. Flags set only on
  a remote compile server, such as Pathways workers, are not visible here.
  """
  flag = "xla_tpu_aggressive_opt_barrier_removal"
  value = parse_libtpu_flags_to_dict(compile_xla_flags).get(flag)
  if value is None:
    env_flags = f"{os.environ.get('LIBTPU_INIT_ARGS', '')} {os.environ.get('XLA_FLAGS', '')}".split()
    env_values = [token.split("=", 1)[1] for token in env_flags if token.startswith(f"--{flag}=")]
    value = env_values[-1] if env_values else None
  return value is not None and value.lower() in ("true", "1", "enabled")


def _apply_layout_constraint(x: jax.Array, major_to_minor: tuple[int, ...]) -> jax.Array:
  """Applies an XLA `major_to_minor` layout constraint when `x` is a JAX tracer."""
  try:
    from jax.experimental.layout import Layout, with_layout_constraint  # pylint: disable=import-outside-toplevel
  except ImportError:
    return x
  if not isinstance(x, Tracer):
    return x
  return with_layout_constraint(x, Layout(major_to_minor=major_to_minor))


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def forward_layout_constraint(x: jax.Array, major_to_minor: tuple[int, ...]) -> jax.Array:
  """Constrains `x` to `major_to_minor` in the forward pass only, leaving its backward cotangent unconstrained."""
  return _apply_layout_constraint(x, major_to_minor)


def _forward_layout_constraint_fwd(x: jax.Array, major_to_minor: tuple[int, ...]):
  return _apply_layout_constraint(x, major_to_minor), None


def _forward_layout_constraint_bwd(_major_to_minor, _res, cotangent):
  return (cotangent,)


forward_layout_constraint.defvjp(_forward_layout_constraint_fwd, _forward_layout_constraint_bwd)


def forward_row_major(x: jax.Array) -> jax.Array:
  """Returns `x` unchanged, constrained to row-major layout in memory in the forward pass only."""
  return forward_layout_constraint(x, tuple(range(x.ndim)))


def with_memory_kind(t, memory_kind):
  return jax.tree_util.tree_map(lambda x: x.with_memory_kind(kind=memory_kind), t)


def cast_dtype_from_to(nest, src, dst):
  """All items in nest with dtype src are casted to dtype dst."""
  return jax.tree_util.tree_map(lambda t: t.astype(dst) if t.dtype == src else t, nest)


def find_nans_and_infs(pytree):
  def finder(x):
    return jnp.any(jnp.isinf(x) | jnp.isnan(x))

  bad_pytree = jax.tree_util.tree_map(finder, pytree)
  return jax.tree_util.tree_flatten(bad_pytree)


def l2norm_pytree(x):
  """L2 norm of a pytree of arrays."""
  return jnp.sqrt(jax.tree_util.tree_reduce(lambda x, y: x + jnp.sum(jnp.square(y)), x, initializer=0.0))


def calculate_num_params_from_pytree(params):
  params_sizes = jax.tree_util.tree_map(jax.numpy.size, params)
  total_parameters = jax.tree_util.tree_reduce(lambda x, y: x + y, params_sizes)
  assert total_parameters >= 0
  return total_parameters


def device_space():
  """Version guard for jax.memory.Space.Device."""
  # See b/436565838 for more.
  if Version(jax.__version__) >= Version("0.7.1"):
    return jax.memory.Space.Device  # pytype: disable=module-attr
  else:
    return jax._src.sharding_impls.TransferToMemoryKind("device")  # pylint: disable=protected-access # pytype: disable=module-attr


def calculate_total_params_per_chip(params):
  """Calculate total params per chip."""

  def calculate_leaf_params_per_chip(arr):
    shard = arr.addressable_shards[0]
    return np.prod(shard.data.shape)

  params_sizes_per_chip = jax.tree_util.tree_map(calculate_leaf_params_per_chip, params)
  total_parameters_per_chip = jax.tree_util.tree_reduce(lambda x, y: x + y, params_sizes_per_chip)
  return total_parameters_per_chip


def _bytes_of(x):
  """Return the number of bytes used by a single leaf in a pytree.
  Handles concrete arrays (NumPy/JAX), abstract shapes, scalars, and None.
  Unknown types default to 0.
  """
  # Abstract JAX values: compute bytes from shape × dtype size.
  if isinstance(x, jax.ShapeDtypeStruct):
    # jnp.dtype() normalizes to a consistent dtype object (e.g., handles bfloat16)
    return int(np.prod(x.shape)) * int(jnp.dtype(x.dtype).itemsize)

  # Concrete arrays (NumPy, JAX): rely on their native nbytes property.
  if hasattr(x, "nbytes"):
    return int(x.nbytes)

  # Python scalars (int, float, bool): convert to a NumPy array to measure size.
  if isinstance(x, (int, float, bool)):
    return int(np.array(x).nbytes)

  # None or unsupported leaf types: count as zero bytes.
  if x is not None:
    max_logging.log(f"Unsupported leaf type in calculate_bytes_from_pytree: {type(x)}")

  return 0


def calculate_bytes_from_pytree(params):
  """Return the total memory footprint (in bytes) of all leaves in a pytree.

  Each leaf is measured using `_bytes_of`. Non-array or unsupported types
  contribute 0 unless they are scalars.
  """
  return sum(map(_bytes_of, jax.tree_util.tree_leaves(params)))


def summarize_size_from_pytree(params):
  num_params = calculate_num_params_from_pytree(params)
  num_bytes = calculate_bytes_from_pytree(params)
  return num_params, num_bytes, num_bytes / num_params


def initialize_summary_writer(tensorboard_dir, run_name, enable_tensorboard=True):
  """Return a tensorboardX SummaryWriter or a no-op stub.

  In decoupled mode (no Google Cloud), this prefers a repo-local
  ``local_tensorboard`` directory when tensorboardX is available.
  """
  if jax.process_index() != 0:
    return None

  if not enable_tensorboard:
    max_logging.log("TensorBoard disabled; using no-op SummaryWriter.")
    return StubSummaryWriter()

  if not _TENSORBOARDX_AVAILABLE:
    max_logging.log("tensorboardX not available; using no-op SummaryWriter.")
    return writer.SummaryWriter()

  if is_decoupled():
    # decoupled and tensorboardX is available -> write to repo-local 'local_tensorboard'
    try:
      repo_tb = Path(__file__).resolve().parents[2] / "local_tensorboard"
      repo_tb.mkdir(parents=True, exist_ok=True)
      summary_writer_path = str(repo_tb / run_name) if run_name else str(repo_tb)
      max_logging.log(f"Decoupled: using local tensorboard dir {summary_writer_path}")
      return writer.SummaryWriter(summary_writer_path)
    except Exception as e:  # pylint: disable=broad-exception-caught
      max_logging.log(f"Decoupled: failed to use local tensorboard dir: {e}; using no-op SummaryWriter.")
      return writer.SummaryWriter()

  # Check if dir or run_name exists!
  if not tensorboard_dir or not run_name:
    max_logging.log("tensorboard_dir or run_name missing; using no-op SummaryWriter to avoid crash.")
    return writer.SummaryWriter()

  summary_writer_path = os.path.join(tensorboard_dir, run_name)
  return writer.SummaryWriter(summary_writer_path)


def close_summary_writer(summary_writer):
  if jax.process_index() == 0:
    summary_writer.close()


def add_text_to_summary_writer(key, value, summary_writer):
  """Writes given key-value pair to tensorboard as text/summary."""
  if jax.process_index() == 0:
    summary_writer.add_text(key, value)


def _uses_checkpoints(raw_keys):
  """Returns True if the run saves or loads checkpoints, which needs the distributed system on multi-host."""
  return bool(
      raw_keys["enable_checkpointing"]
      or raw_keys.get("load_parameters_path")
      or raw_keys.get("load_full_state_path")
      or raw_keys.get("source_checkpoint_layout") == "safetensors_dynamic"
  )


def maybe_initialize_jax_distributed_system(raw_keys):
  """The best recipe to initialize the Jax Distributed System has varied over time. We keep a layer of
  indirection in MaxText to avoid breaking the call sites unnecessarily.

  Currently jax.distributed.initialize() fully works as expected!

  For CPUs, we force the JAX platform to 'cpu' before any backend initialization and call
  jax.distributed.initialize() explicitly, with the specified arguments.
  """
  if is_cpu_backend(raw_keys):
    jax.config.update("jax_platforms", "cpu")

  # Early exit for cases where we don't need to initialize the jax distributed system.
  if raw_keys["skip_jax_distributed_system"]:
    max_logging.log("Skipping jax distributed system due to skip_jax_distributed_system=True flag.")
    return
  if raw_keys["enable_single_controller"]:
    max_logging.log("Skipping jax distributed system since its not needed for single controller.")
    if raw_keys["enable_multi_tier_checkpointing"]:
      max_logging.log("Initializing multi-tier checkpointing for single controller...")
      mtc_init_kwargs = elastic_utils.single_controller_mtc_init_kwargs(raw_keys)
      initialize_multi_tier_checkpointing(
          local_checkpoint_directory=raw_keys["local_checkpoint_directory"],
          backup_interval_minutes=raw_keys["multi_tier_checkpointing_backup_interval_minutes"],
          backup_interval_steps=raw_keys["multi_tier_checkpointing_backup_interval_steps"],
          run_name=raw_keys["run_name"],
          jax_initialization_timeout_seconds=raw_keys["jax_distributed_initialization_timeout"],
          use_colocated_python=True,
          **mtc_init_kwargs,
      )
    return
  if jax.distributed.is_initialized():
    max_logging.log("Jax distributed system is already initialized.")
    return
  if raw_keys["inference_benchmark_test"] or raw_keys["compile_topology"]:
    max_logging.log("Skipping jax distributed system initialization.")
    return

  # Initialization for gpu backend
  if is_gpu_backend(raw_keys):
    max_logging.log("Attempting to initialize the jax distributed system for GPU backend...")
    initialize_jax_for_gpu(raw_keys)
    max_logging.log("Jax distributed system initialized on GPU!")
    return

  # Initialization for cpu backend
  if is_cpu_backend(raw_keys):
    max_logging.log("Attempting to initialize the jax distributed system for CPU backend...")
    initialize_jax_for_cpu(raw_keys)
    max_logging.log("Jax distributed system initialized on CPUs!")
    return

  # Initialization for gpu_multiprocess hardware
  if raw_keys["hardware"] == "gpu_multiprocess":
    max_logging.log("Attempting to initialize the jax distributed system for gpu_multiprocess hardware...")
    if not raw_keys["enable_emergency_checkpoint"]:
      jax.distributed.initialize(initialization_timeout=raw_keys["jax_distributed_initialization_timeout"])
    else:
      max_logging.log("Initializing jax distributed to support local checkpointing with GPUs...")
      jax.distributed.initialize(initialization_timeout=raw_keys["jax_distributed_initialization_timeout"])
      ocp.multihost.initialize_runtime_to_distributed_ids()
      ocp.multihost.initialize_distributed_to_device_ids()
      max_logging.log("Jax distributed system initialized!")
    return

  # Initialization for tpu backend
  max_logging.log("Attempting to initialize the jax distributed system for TPU backend...")
  if raw_keys["enable_multi_tier_checkpointing"]:
    initialize_multi_tier_checkpointing(
        local_checkpoint_directory=raw_keys["local_checkpoint_directory"],
        backup_interval_minutes=raw_keys["multi_tier_checkpointing_backup_interval_minutes"],
        backup_interval_steps=raw_keys["multi_tier_checkpointing_backup_interval_steps"],
        run_name=raw_keys["run_name"],
        jax_initialization_timeout_seconds=raw_keys["jax_distributed_initialization_timeout"],
        data_parallelism=raw_keys["mtc_data_parallelism"],
        num_slices=raw_keys["num_slices"],
    )
    max_logging.log("Jax distributed system initialized on TPUs for multi-tier checkpointing!")
  elif _uses_checkpoints(raw_keys) and raw_keys["compile_topology_num_slices"] == -1:
    if not raw_keys["enable_emergency_checkpoint"]:
      jax.distributed.initialize(initialization_timeout=raw_keys["jax_distributed_initialization_timeout"])
    else:
      initialize_jax_for_tpu_with_emergency_checkpointing(raw_keys)
    max_logging.log("Jax distributed system initialized on TPUs!")


def initialize_jax_for_gpu(raw_keys):
  """Jax distributed initialize for GPUs."""
  if os.environ.get("JAX_COORDINATOR_IP") is not None:
    coordinator_ip = str(os.getenv("JAX_COORDINATOR_IP"))
    coordinator_port = str(os.getenv("JAX_COORDINATOR_PORT"))
    env_var_list = ["CUDA_VISIBLE_DEVICES", "SLURM_STEP_GPUS"]
    for env_var in env_var_list:
      devices = os.getenv(env_var)
      if devices is not None:
        max_logging.log(f"Using {env_var} to initialize JAX distributed system: {devices}")
        break
    if devices is None:
      jax.config.update("jax_cuda_visible_devices", "all")
      jax.config.update("jax_rocm_visible_devices", "all")

    if devices is not None:
      try:
        devices = [int(x) for x in devices.split(",")]
      except (ValueError, TypeError) as e:
        max_logging.log(f"Error parsing {env_var}: {e}")
        devices = None

    jax.distributed.initialize(
        coordinator_address=f"{coordinator_ip}:{coordinator_port}",
        num_processes=int(os.getenv("NNODES")),  # pyrefly: ignore[bad-argument-type]
        process_id=int(os.getenv("NODE_RANK")),  # pyrefly: ignore[bad-argument-type]
        initialization_timeout=raw_keys["jax_distributed_initialization_timeout"],
        local_device_ids=devices,
    )
    max_logging.log(f"JAX global devices: {jax.devices()}")


def initialize_jax_for_cpu(raw_keys):
  """Jax distributed initialize for CPUs. Includes retries until the coordinator is ready."""
  coordinator_ip_address = get_coordinator_ip_address()
  coordinator_address = coordinator_ip_address + ":1234"  # JAX coordinator port (the port XPK exposes for CPU workloads)
  # These env variables must be set by the launcher (XPK sets them for CPU workloads)
  job_index = int(os.environ.get("JOB_INDEX"))  # pyrefly: ignore[bad-argument-type]
  job_completion_index = int(os.environ.get("JOB_COMPLETION_INDEX"))  # pyrefly: ignore[bad-argument-type]
  processes_in_job = int(os.environ.get("PROCESSES_IN_JOB"))  # pyrefly: ignore[bad-argument-type]
  pid = job_index * processes_in_job + job_completion_index
  max_logging.log(f" Jax process id is {pid} ")
  # Explicit initialize is needed only for CPUs
  jax.distributed.initialize(
      coordinator_address=coordinator_address,
      process_id=pid,
      num_processes=int(os.environ.get("JAX_PROCESS_COUNT")),  # pyrefly: ignore[bad-argument-type]
      initialization_timeout=raw_keys["jax_distributed_initialization_timeout"],
  )


def initialize_jax_for_tpu_with_emergency_checkpointing(raw_keys):
  """Initialize JAX distributed runtime for TPUs when emergency checkpointing is used.
  The information required to initialize JAX distributed runtime will be written by GKE to
  the local checkpoint directory. This function retrieves that information and initializes
  JAX distributed runtime.
  """
  process_id, coordinator_address = _retrieve_jax_init_info(raw_keys)

  if process_id != "" and coordinator_address != "":
    max_logging.log(
        f"Using {process_id} as the process_id and {coordinator_address} as the"
        " coordinator_address to initialize JAX distributed runtime..."
    )
    jax.distributed.initialize(
        coordinator_address=coordinator_address,
        process_id=int(process_id),
        initialization_timeout=raw_keys["jax_distributed_initialization_timeout"],
    )

    ocp.multihost.initialize_runtime_to_distributed_ids()
    ocp.multihost.initialize_distributed_to_device_ids()


def _retrieve_jax_init_info(raw_keys):
  """Retrieve JAX init info from a local file."""
  JAX_INIT_INFO_FILE = "jax-init-info.txt"
  local_jax_init_info_file = epath.Path(raw_keys["local_checkpoint_directory"]) / JAX_INIT_INFO_FILE
  # Allow time for the JAX init info file to be populated by GKE. This is needed because the file is
  # only populated when the worker with process id of 0 is determined. After a disruption, although some
  # workers might be up and running, the init info file won't be populated until the node with process id
  # of 0 is known and this could take time. Using 900 seconds for now and it needs to be increased if the
  # "repair" time is longer.
  for i in range(900):
    if local_jax_init_info_file.exists():
      return local_jax_init_info_file.read_text().split("\n")[:2]
    max_logging.log(f"Unable to locate {JAX_INIT_INFO_FILE} after {i} seconds, sleeping for 1 second before retrying...")
    time.sleep(1)
  max_logging.log(
      f"Unable to locate {JAX_INIT_INFO_FILE} after 900 seconds," "returning empty process id and coordinator address."
  )
  return "", ""


def get_num_slices(raw_keys, config=None):
  """Calculate num_slices based on number of devices."""
  if raw_keys.get("num_slices", -1) != -1:
    max_logging.log(f"Using num_slices={raw_keys['num_slices']} per user request.")
    return raw_keys["num_slices"]
  if getattr(raw_keys, "hardware", None) == "cpu":
    max_logging.log(" Setting num_slices=1 for CPU hardware type")
    return 1
  if int(raw_keys["compile_topology_num_slices"]) > 0:
    return raw_keys["compile_topology_num_slices"]
  else:
    try:
      return len(elastic_utils.live_slice_indices(config))
    except (ValueError, AttributeError):
      return 1


def is_cpu_backend(raw_keys):
  """Determine whether Maxtext is intended to run on a CPU backend."""
  return raw_keys.get("hardware") == "cpu"


def is_gpu_backend(raw_keys):
  """Determine whether Maxtext is intended to run on a GPU backend."""
  return raw_keys.get("hardware") == "gpu"


def model_loop_unroll_context(config):
  """Returns a context that marks the model's loops traced inside it for double buffering.

  `_xla_loop_unroll_strategy` is only read by XLA:GPU (https://github.com/openxla/xla/pull/43468);
  enable it with JAX_OPTIMIZATION_LEVEL=O1 and
  XLA_FLAGS="--xla_gpu_enable_while_loop_unrolling=WHILE_LOOP_UNROLLING_MANUAL_UNROLL". The other
  unrolling modes ignore it. Enter it around the model's forward and backward pass only, so that it
  scopes the model's scans and not an enclosing loop such as the gradient accumulation scan.
  On TPU/CPU it is a no-op: `set_xla_metadata` pre-populates frontend attributes on every traced op,
  causing XLA's CallInliner to drop `_xla_compute_type` from `compute_on("device")` calls and
  XLA:TPU to auto-offload those collectives to SparseCore.
  """
  if getattr(config, "hardware", "tpu") in ("gpu", "gpu_multiprocess"):
    return set_xla_metadata(_xla_loop_unroll_strategy="double-buffer")
  return nullcontext()


def get_coordinator_ip_address():
  """Get coordinator IP Address with retries"""
  coordinator_address = ""
  coordinator_ip_address = ""
  if os.environ.get("JAX_COORDINATOR_ADDRESS") is not None:
    coordinator_address = os.environ.get("JAX_COORDINATOR_ADDRESS")
    coordinator_found = False
    lookup_attempt = 1
    max_coordinator_lookups = 50
    while not coordinator_found and lookup_attempt <= max_coordinator_lookups:
      try:
        coordinator_ip_address = socket.gethostbyname(coordinator_address)  # pyrefly: ignore[bad-argument-type]
        coordinator_found = True
      except socket.gaierror:
        max_logging.log(
            f"Failed to recognize coordinator address {coordinator_address} on attempt {lookup_attempt}, retrying..."
        )
        lookup_attempt += 1
        time.sleep(5)
  max_logging.log(f"Coordinator IP address: {coordinator_ip_address}")
  return coordinator_ip_address


def fill_unspecified_mesh_axes(parallelism_vals, target_product, parallelism_type):
  """Evaluates unspecified DCN/ICI parallelism values"""
  if -1 in parallelism_vals:
    assert (
        parallelism_vals.count(-1) == 1
    ), f"Found unspecified values (-1) for more than one {parallelism_type}\
      parallelism axis. At most one axis can be unspecified."

    determined_val = target_product / np.prod(parallelism_vals) * -1

    assert (
        determined_val >= 1 and determined_val.is_integer()
    ), f"Unspecified value unable to be determined with the given\
      {parallelism_type} parallelism values"

    parallelism_vals[parallelism_vals.index(-1)] = int(determined_val)

  target_type = "slices" if parallelism_type == "DCN" else "devices per slice"
  assert np.prod(parallelism_vals) == target_product, (
      f"Number of {target_type} {target_product} does not match"
      f" the product of the {parallelism_type} parallelism {np.prod(parallelism_vals)}"
  )

  return parallelism_vals


def create_ring_axis_device_mesh(ici_parallelism, mesh_axes, devices, ring_axis):
  """Creates an ICI device mesh with `ring_axis` groups arranged as physical TPU rings."""
  axis = list(mesh_axes).index(ring_axis)
  ring = ici_parallelism[axis]
  if ring % 2:
    raise ValueError(f"mesh_ring_axis={ring_axis} needs an even parallelism, got {ring}")

  coords = np.array([d.coords for d in devices])
  num_chips = len({tuple(coord) for coord in coords})
  if num_chips != len(devices):
    raise ValueError(
        f"mesh_ring_axis needs one device per chip; got {len(devices)} devices on {num_chips} chip coordinates."
        " TPUs that expose several cores per chip as separate devices (e.g. TPU7x, v2, v3) are not supported."
    )
  origin, extent = coords.min(axis=0), coords.max(axis=0) - coords.min(axis=0) + 1
  physical = np.full(tuple(extent), None, dtype=object)
  for device, coord in zip(devices, coords):
    physical[tuple(coord - origin)] = device
  physical = physical.reshape([dim for dim in extent if dim > 1])
  if physical.ndim != 2:
    raise ValueError(f"mesh_ring_axis needs a 2D slice of the torus, got physical shape {tuple(extent)}")
  if None in physical:
    raise ValueError("The physical device grid is not fully populated (contains missing devices/coordinates).")
  ring_height, ring_width = ring // 2, 2
  # Determine if transposing is needed/preferred to allow valid tiling and logical axis alignment.
  can_tile_normal = (physical.shape[0] % ring_height == 0) and (physical.shape[1] % ring_width == 0)
  can_tile_transposed = (physical.shape[1] % ring_height == 0) and (physical.shape[0] % ring_width == 0)

  other_axes = [size for i, size in enumerate(ici_parallelism) if i != axis]
  non_trivial_other_axes = [size for size in other_axes if size > 1]
  if len(non_trivial_other_axes) == 2:
    target_shape = tuple(non_trivial_other_axes)
    normal_ring_shape = (physical.shape[0] // ring_height, physical.shape[1] // ring_width)
    transposed_ring_shape = (physical.shape[1] // ring_height, physical.shape[0] // ring_width)
    if can_tile_transposed and transposed_ring_shape == target_shape:
      physical = physical.T
    elif can_tile_normal and normal_ring_shape == target_shape:
      pass
    elif not can_tile_normal and can_tile_transposed:
      physical = physical.T
    elif can_tile_normal and can_tile_transposed and physical.shape[0] > physical.shape[1]:
      physical = physical.T
  else:
    if not can_tile_normal and can_tile_transposed:
      physical = physical.T
    elif can_tile_normal and can_tile_transposed and physical.shape[0] > physical.shape[1]:
      physical = physical.T
  if physical.shape[0] % ring_height or physical.shape[1] % ring_width:
    raise ValueError(
        f"mesh_ring_axis={ring_axis} of size {ring} needs a {ring_height}x{ring_width} block to tile the"
        f" physical mesh {physical.shape}"
    )

  rings = []
  for i in range(physical.shape[0] // ring_height):
    for j in range(physical.shape[1] // ring_width):
      left = list(physical[i * ring_height : (i + 1) * ring_height, ring_width * j])
      right = list(physical[i * ring_height : (i + 1) * ring_height, ring_width * j + 1])
      rings.append(left + right[::-1])

  mesh = np.array(rings, dtype=object)
  mesh = np.moveaxis(mesh.reshape([*other_axes, ring]), -1, axis)
  max_logging.log(
      f"Laid the '{ring_axis}' mesh axis out as {len(rings)} {ring_height}x{ring_width} physical rings on the"
      f" {physical.shape} chip grid; the other mesh axes {dict(zip(mesh_axes, ici_parallelism))} stride over the rings."
  )
  return mesh


def reshape_mesh_to_rings(a, strategy):
  """Reshape device mesh to rings for 64x4 or 32x8 mesh shape"""
  b = []
  if strategy == HYBRID_RING_64X4:
    for i in range(8):
      b.append([])
      for j in range(8):
        a_i = i * 2
        a_j = j * 2
        # forms a ring of size 4
        b[i].append([a[a_i, a_j], a[a_i, a_j + 1], a[a_i + 1, a_j + 1], a[a_i + 1, a_j]])
    b = np.array(b)
    b = np.reshape(b, (64, 4))
  elif strategy == HYBRID_RING_32X8:
    for i in range(8):
      b.append([])
      for j in range(4):
        a_i = i * 2
        a_j = j * 4
        # forms a ring of size 8
        b[i].append(
            [
                a[a_i, a_j],
                a[a_i, a_j + 1],
                a[a_i, a_j + 2],
                a[a_i, a_j + 3],
                a[a_i + 1, a_j + 3],
                a[a_i + 1, a_j + 2],
                a[a_i + 1, a_j + 1],
                a[a_i + 1, a_j],
            ]
        )
    b = np.array(b)
    b = np.reshape(b, (32, 8))
  else:
    raise ValueError(f"The strategy {strategy} to reshape the mesh is not implemented.")
  return b


def verify_single_tc_snake_rings(
    ring_2d: np.ndarray,
    grid_dims: tuple[int, int, int],
    min_coords: tuple[int, int, int] = (0, 0, 0),
) -> dict[str, Any]:
  """Computes raw no-wrap 3D L1 hop statistics across every cyclic edge of a single-core `(outer, inner)` mesh."""
  outer_sz, inner_sz = ring_2d.shape

  def _raw_edge_hops(d0: Any, d1: Any) -> tuple[int, bool]:
    c0 = tuple(int(d0.coords[i]) - min_coords[i] for i in range(3))
    c1 = tuple(int(d1.coords[i]) - min_coords[i] for i in range(3))
    hops = sum(abs(c0[idx] - c1[idx]) for idx in range(3))
    return hops, hops != 1

  outer_hops: list[int] = []
  outer_diag = 0
  if outer_sz > 1:
    for i in range(outer_sz):
      for j in range(inner_sz):
        h, diag = _raw_edge_hops(ring_2d[i, j], ring_2d[(i + 1) % outer_sz, j])
        outer_hops.append(h)
        outer_diag += int(diag)

  inner_hops: list[int] = []
  inner_diag = 0
  if inner_sz > 1:
    for i in range(outer_sz):
      for j in range(inner_sz):
        h, diag = _raw_edge_hops(ring_2d[i, j], ring_2d[i, (j + 1) % inner_sz])
        inner_hops.append(h)
        inner_diag += int(diag)

  return {
      "grid": grid_dims,
      "ring_shape": (outer_sz, inner_sz),
      "outer_max_hops": max(outer_hops, default=0),
      "inner_max_hops": max(inner_hops, default=0),
      "outer_diag_jumps": outer_diag,
      "inner_diag_jumps": inner_diag,
  }


def _build_single_slice_single_tc_snake_rings(
    granule: Sequence[Any],
    outer_sz: int,
    inner_sz: int,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Arranges one single-core 3D slice `(X, Y, Z)` into closed no-wrap 1-hop Hamiltonian `(Y, snake(X, Z))` rings.

  Requires `outer_sz == Y == 2` (1-hop no-wrap outer edges), `inner_sz == X * Z`, even `X >= 2`, and `Z >= 2`.
  """
  if not granule or not all(hasattr(d, "coords") and len(d.coords) == 3 for d in granule):
    raise ValueError(f"custom_mesh={SINGLE_TC_SNAKE_Y_XZ!r} requires 3D `coords` on every device; got {granule[:1]!r}.")
  min_c = (
      min(int(d.coords[0]) for d in granule),
      min(int(d.coords[1]) for d in granule),
      min(int(d.coords[2]) for d in granule),
  )
  dim_x = max(int(d.coords[0]) for d in granule) - min_c[0] + 1
  dim_y = max(int(d.coords[1]) for d in granule) - min_c[1] + 1
  dim_z = max(int(d.coords[2]) for d in granule) - min_c[2] + 1
  if dim_x * dim_y * dim_z != len(granule):
    raise ValueError(
        f"custom_mesh={SINGLE_TC_SNAKE_Y_XZ!r} requires a single-core 3D grid `X*Y*Z == {len(granule)}`; "
        f"got grid=({dim_x}, {dim_y}, {dim_z}) for {len(granule)} devices."
    )
  if outer_sz != dim_y or dim_y != 2 or inner_sz != dim_x * dim_z or dim_x < 2 or dim_x % 2 != 0 or dim_z < 2:
    raise ValueError(
        f"custom_mesh={SINGLE_TC_SNAKE_Y_XZ!r} requires outer==Y==2, inner==X*Z, even X>=2, Z>=2; "
        f"got non-unit ICI ({outer_sz}, {inner_sz}) on grid=({dim_x}, {dim_y}, {dim_z})."
    )
  grid = np.empty((dim_x, dim_y, dim_z), dtype=object)
  for dev in granule:
    cx = int(dev.coords[0]) - min_c[0]
    cy = int(dev.coords[1]) - min_c[1]
    cz = int(dev.coords[2]) - min_c[2]
    if grid[cx, cy, cz] is not None:
      raise ValueError(f"Duplicate 3D device coordinate ({cx}, {cy}, {cz}) for device {dev!r}.")
    grid[cx, cy, cz] = dev

  # Closed no-wrap 1-hop Hamiltonian cycle on even-X x Z (X >= 2, Z >= 2):
  # (0, 0..Z-1) -> (1, Z-1..1) -> (2, 1..Z-1) -> ... -> (X-1, Z-1..0) -> (X-2..1, 0) -> (0, 0).
  cycle_xz: list[tuple[int, int]] = [(0, z) for z in range(dim_z)]
  for x in range(1, dim_x - 1):
    z_range = range(dim_z - 1, 0, -1) if (x % 2 == 1) else range(1, dim_z)
    cycle_xz.extend((x, z) for z in z_range)
  cycle_xz.extend((dim_x - 1, z) for z in range(dim_z - 1, -1, -1))
  cycle_xz.extend((x, 0) for x in range(dim_x - 2, 0, -1))

  ring_2d = np.empty((outer_sz, inner_sz), dtype=object)
  for y in range(dim_y):
    for idx, (cx, cz) in enumerate(cycle_xz):
      ring_2d[y, idx] = grid[cx, y, cz]

  stats = verify_single_tc_snake_rings(ring_2d, (dim_x, dim_y, dim_z), min_c)
  if stats["outer_max_hops"] > 1 or stats["inner_max_hops"] > 1 or stats["outer_diag_jumps"] or stats["inner_diag_jumps"]:
    raise ValueError(f"custom_mesh={SINGLE_TC_SNAKE_Y_XZ!r} failed raw no-wrap 1-hop verification: {stats}")
  return ring_2d, stats


def build_single_tc_snake_device_mesh(
    ici_shape: Sequence[int],
    dcn_shape: Sequence[int] | None,
    devices: Sequence[Any],
    *,
    process_is_granule: bool = False,
    should_sort_granules_by_key: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Builds a single- or multi-slice `single_tc_snake_y_xz` device array and returns `(device_array, ring_stats)`."""
  ici_tuple = tuple(int(dim) for dim in ici_shape)
  non_unit = [dim for dim in ici_tuple if dim != 1]
  if len(non_unit) != 2:
    raise ValueError(
        f"custom_mesh={SINGLE_TC_SNAKE_Y_XZ!r} requires exactly 2 non-unit ICI mesh axes, got ici_shape={ici_tuple}."
    )
  outer_sz, inner_sz = non_unit
  dcn_tuple = tuple(int(d) for d in dcn_shape) if dcn_shape is not None else (1,) * len(ici_tuple)
  num_dcn = math.prod(dcn_tuple)
  attr = "process_index" if process_is_granule else "slice_index"
  if num_dcn > 1 and any(not hasattr(d, attr) for d in devices):
    raise ValueError(f"Device {devices[0]!r} is missing `{attr}` required for multi-slice custom_mesh.")

  if num_dcn > 1:
    granule_dict: dict[Any, list[Any]] = collections.defaultdict(list)
    for dev in devices:
      granule_dict[getattr(dev, attr)].append(dev)
    keys = sorted(granule_dict.keys()) if should_sort_granules_by_key else list(granule_dict.keys())
    granules = [granule_dict[k] for k in keys]
  else:
    granules = [list(devices)]
  if num_dcn != len(granules):
    raise ValueError(f"Number of slices ({len(granules)}) must equal product of dcn_shape {dcn_tuple}.")

  per_granule: list[np.ndarray] = []
  agg_stats: dict[str, Any] = {}
  for granule in granules:
    ring_2d, s = _build_single_slice_single_tc_snake_rings(granule, outer_sz, inner_sz)
    per_granule.append(ring_2d.reshape(ici_tuple))
    if not agg_stats:
      agg_stats = dict(s)
    else:
      agg_stats["outer_max_hops"] = max(agg_stats["outer_max_hops"], s["outer_max_hops"])
      agg_stats["inner_max_hops"] = max(agg_stats["inner_max_hops"], s["inner_max_hops"])
      agg_stats["outer_diag_jumps"] += s["outer_diag_jumps"]
      agg_stats["inner_diag_jumps"] += s["inner_diag_jumps"]

  if len(per_granule) == 1:
    return per_granule[0], agg_stats

  ndim = len(ici_tuple)
  stacked = np.stack(per_granule, axis=0)
  interleaved = stacked.reshape(*dcn_tuple, *ici_tuple).transpose(
      tuple(val for i in range(ndim) for val in (i, i + ndim))
  )
  return interleaved.reshape(tuple(d * m for d, m in zip(dcn_tuple, ici_tuple))), agg_stats


def create_custom_device_mesh(
    mesh_shape: Sequence[int],
    dcn_mesh_shape: Sequence[int],
    devices: Sequence[Any],
    custom_strategy: str,
    process_is_granule: bool = False,
    should_sort_granules_by_key: bool = True,
) -> np.ndarray:
  """Creates a custom device mesh for the requested strategy."""
  if custom_strategy == SINGLE_TC_SNAKE_Y_XZ:
    device_mesh, stats = build_single_tc_snake_device_mesh(
        mesh_shape,
        dcn_mesh_shape,
        devices,
        process_is_granule=process_is_granule,
        should_sort_granules_by_key=should_sort_granules_by_key,
    )
    max_logging.log(
        f"custom_mesh={SINGLE_TC_SNAKE_Y_XZ} grid={stats['grid']} ring={stats['ring_shape']} "
        f"raw_nowrap_hops=(outer={stats['outer_max_hops']}, inner={stats['inner_max_hops']}) "
        f"diag_jumps=(outer={stats['outer_diag_jumps']}, inner={stats['inner_diag_jumps']})"
    )
    return device_mesh

  assert len(devices) % 256 == 0, f"This custom mesh is not valid for {len(devices)} devices"
  attr = "process_index" if process_is_granule else "slice_index"
  if not hasattr(devices[0], attr):
    raise ValueError(f"Device {devices[0]} does not have attribute {attr}. See" " `process_is_granule` option.")
  granule_dict = collections.defaultdict(list)
  for dev in devices:
    granule_dict[getattr(dev, attr)].append(dev)
  granules = (
      [granule_dict[key] for key in sorted(granule_dict.keys())] if should_sort_granules_by_key else granule_dict.values()
  )
  if np.prod(dcn_mesh_shape) != len(granules):
    raise ValueError(f"Number of slices {len(granules)} must equal the product of " f"dcn_mesh_shape {dcn_mesh_shape}")
  per_granule_meshes = [
      mesh_utils.create_device_mesh(
          [16, 16],
          granule,
          allow_split_physical_axes=False,
      )
      for granule in granules
  ]

  per_granule_meshes = [np.reshape(reshape_mesh_to_rings(x, custom_strategy), mesh_shape) for x in per_granule_meshes]
  # TODO: handle non-uniform DCN topologies
  granule_mesh = np.arange(len(granules)).reshape(dcn_mesh_shape)
  blocks = np.vectorize(lambda i: per_granule_meshes[i], otypes=[object])(granule_mesh)
  device_mesh = np.block(blocks.tolist())
  return device_mesh


def is_valid_custom_mesh(ici_parallelism, strategy):
  """Checks if the given strategy and ICI parallelism are valid."""
  if not strategy:
    return False

  if strategy == SINGLE_TC_SNAKE_Y_XZ:
    non_unit = [int(dim) for dim in ici_parallelism if int(dim) != 1]
    if len(non_unit) == 2 and non_unit[0] == 2:
      return True
    raise ValueError(
        f"Invalid custom_mesh:{strategy} chosen for ICI mesh shape {ici_parallelism}; "
        "expected exactly 2 non-unit axes with outer==2."
    )

  valid_strategies = {
      HYBRID_RING_64X4: [1, 4, 64],
      HYBRID_RING_32X8: [1, 8, 32],
  }

  if strategy in valid_strategies:
    if sorted(set(ici_parallelism)) == valid_strategies[strategy]:
      return True
    else:
      raise ValueError(f"Invalid custom_mesh:{strategy} chosen for ICI mesh shape {ici_parallelism}")
  else:
    raise ValueError(f"The strategy {strategy} to reshape the mesh is invalid.")


def optimize_mesh_for_tpu_v6e(mesh, devices):
  """Apply transformations to the mesh to optimize for TPU v6e"""
  if devices[0].device_kind != "TPU v6 lite":
    return mesh
  num_devices = len(devices)
  mesh_is_1d_ring = num_devices in mesh.shape
  if not mesh_is_1d_ring:
    return mesh
  # check that the physical topology is 2x4
  device_coords = [d.coords for d in devices]
  coord_size = len(device_coords[0])
  max_coords = tuple(max(dc[i] for dc in device_coords) for i in range(coord_size))
  min_coords = tuple(min(dc[i] for dc in device_coords) for i in range(coord_size))
  dims = tuple(h - l + 1 for (h, l) in zip(max_coords, min_coords))
  if dims != (2, 4, 1):
    return mesh
  axis_idx = mesh.shape.index(num_devices)
  new_mesh = np.moveaxis(mesh, axis_idx, 0)
  new_mesh[4:] = new_mesh[-1:3:-1]
  new_mesh = np.moveaxis(new_mesh, 0, axis_idx)
  max_logging.log("Optimized the mesh for TPU v6e")
  return new_mesh


def unbox_logicallypartioned(boxed_pytree):
  """Unboxes the flax.LogicallyPartitioned pieces

  Args:
    boxed_pytree: a pytree that includes LogicallyPartitioned
      leaves.
  Returns:
    a pytree where all all LogicallyPartitioned leaves have been unboxed.
  """
  return jax.tree_util.tree_map(
      lambda x: x.unbox() if isinstance(x, flax.linen.spmd.LogicallyPartitioned) else x,
      boxed_pytree,
      is_leaf=lambda k: isinstance(k, flax.linen.spmd.LogicallyPartitioned),
  )


def tie_cotangents(*args):
  """Returns args unchanged; in the backward pass, their cotangents are released together.

  Pass an op's inputs through it and apply the op to the results, e.g. `y, w = tie_cotangents(y, w)`.
  The optimization barrier makes each cotangent available only once all of them are computed, so XLA
  cannot defer computing one of them (e.g. a weight gradient) and keep the large output cotangent it
  consumes alive across the rest of the backward pass. Only cotangents flowing through the returned
  values are tied, so use them only in that op.
  """

  @jax.custom_vjp
  def tied(*a):
    return a

  def tied_fwd(*a):
    return a, None

  def tied_bwd(_, cts):
    return jax.lax.optimization_barrier(cts)

  tied.defvjp(tied_fwd, tied_bwd)
  outputs = tied(*args)
  return outputs[0] if len(args) == 1 else outputs


# Cross entropy implementation is taken from original T5X codebase:
# https://github.com/google-research/t5x/blob/ace831eea1e2742b4299cd1a9af7e4f302038351/t5x/losses.py#L25-L101
@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def cross_entropy_with_logits(
    logits: jnp.ndarray,
    targets: jnp.ndarray,
    z_loss: float = 0.0,
    residual_dtype: Any = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Computes cross entropy loss with stable custom gradient.
  Computes a stabilized-gradient version of:
    -jnp.sum(targets * nn.log_softmax(logits), axis=-1)
  If z_loss > 0, then an auxiliary loss equal to z_loss*log(z)^2
  will be added to the cross entropy loss (z = softmax normalization constant).
  The two uses of z_loss are:
  1. To keep the logits from drifting too far from zero, which can cause
     unacceptable roundoff errors in bfloat16.
  2. To encourage the logits to be normalized log-probabilities.
  Args:
    logits: [batch, length, num_classes] float array.
    targets: categorical one-hot targets [batch, length, num_classes] float
      array.
    z_loss: coefficient for auxiliary z-loss loss term.
    residual_dtype: static. None saves exp(logits - max) for the backward. Otherwise the float32 logits are saved as
      `logits.astype(residual_dtype)` (plus the per-row max) and exp(logits - max) is recomputed in the backward.
      Bitwise exact when the logits are exactly representable in `residual_dtype`.
  Returns:
    tuple with the total loss and the z_loss, both
    float arrays with shape [batch, length].
  """
  del residual_dtype  # Only changes what the backward saves.
  logits_sum = jax.scipy.special.logsumexp(logits, axis=-1, keepdims=True)
  log_softmax = logits - logits_sum
  loss = -jnp.sum(targets * log_softmax, axis=-1)
  # Add auxiliary z-loss term.
  log_z = jnp.squeeze(logits_sum, axis=-1)
  total_z_loss = z_loss * jax.lax.square(log_z)
  loss += total_z_loss
  return loss, total_z_loss


def _cross_entropy_with_logits_fwd(
    logits: jnp.ndarray, targets: jnp.ndarray, z_loss: float = 0.0, residual_dtype: Any = None
) -> tuple[tuple[jnp.ndarray, jnp.ndarray], tuple[Any, ...]]:
  """Forward-mode of `cross_entropy_with_logits`."""
  if residual_dtype is not None and logits.dtype != jnp.float32:
    raise ValueError(f"cross_entropy_with_logits with residual_dtype expects float32 logits, got {logits.dtype}.")
  max_logit = logits.max(axis=-1, keepdims=True)
  shifted = logits - max_logit
  exp_shifted = jnp.exp(shifted)
  sum_exp = jnp.sum(exp_shifted, axis=-1, keepdims=True)
  log_softmax = shifted - jnp.log(sum_exp)
  loss = -jnp.sum(targets * log_softmax, axis=-1)
  # Add auxiliary z-loss term.
  log_z = jnp.squeeze(jnp.log(sum_exp) + max_logit, axis=-1)
  total_z_loss = z_loss * jax.lax.square(log_z)
  loss += total_z_loss
  saved = exp_shifted if residual_dtype is None else (logits.astype(residual_dtype), max_logit)
  return (loss, total_z_loss), (targets, z_loss, saved, sum_exp, log_z)  # pyrefly: ignore[bad-return]


def _cross_entropy_with_logits_bwd(
    residual_dtype: Any,
    res: tuple[Any, ...],
    g: tuple[jnp.ndarray, jnp.ndarray],
) -> tuple[jnp.ndarray, None, None]:
  """Backward-mode of `cross_entropy_with_logits`."""
  g = g[0]  # Ignore z_loss component as that is only used for logging.  # pyrefly: ignore[bad-assignment]
  targets, z_loss, saved, sum_exp, log_z = res
  if residual_dtype is None:
    exp_shifted = saved
  else:
    # The optimization barrier keeps this recompute distinct from the forward's exp(logits - max): without it XLA
    # CSEs the two and keeps the forward's float32 [batch, length, num_classes] exp alive until the backward.
    saved_logits, max_logit = jax.lax.optimization_barrier(saved)
    exp_shifted = jnp.exp(saved_logits.astype(jnp.float32) - max_logit)
  # z-loss term adds the (2 * z_loss * log_z) factor.
  deriv = jnp.expand_dims(1 + 2 * z_loss * log_z, -1) * exp_shifted / sum_exp - targets
  g_logits = jnp.expand_dims(g, axis=-1) * deriv  # pyrefly: ignore[bad-argument-type]

  return (
      jnp.asarray(g_logits, exp_shifted.dtype),  # exp_shifted has the logits' dtype
      None,  # we don't need gradients on targets
      None,  # we don't need gradients on z_loss
  )  # sets z-loss coeff gradient to 0


cross_entropy_with_logits.defvjp(_cross_entropy_with_logits_fwd, _cross_entropy_with_logits_bwd)


def print_pytree_shape(print_str, ptree):
  print("\n")
  print(print_str)
  print(jax.tree_util.tree_map(lambda x: x.shape, ptree))


def print_model_vars(print_str, model_vars):
  for k in model_vars:
    print(f"{print_str} key{k}:")
    print(f"\t {model_vars[k]}")


def get_project():
  """Get project"""
  if is_decoupled():
    return os.environ.get("LOCAL_GCLOUD_PROJECT", "local-maxtext-project")
  try:
    completed_command = subprocess.run(["gcloud", "config", "get", "project"], check=True, capture_output=True)
    project_outputs = completed_command.stdout.decode().strip().split("\n")
    if len(project_outputs) < 1 or project_outputs[-1] == "":
      max_logging.log("You must specify config.vertex_tensorboard_project or set 'gcloud config set project <project>'")
      return None
    return project_outputs[-1]
  except (FileNotFoundError, subprocess.CalledProcessError) as ex:
    max_logging.log(f"Unable to retrieve gcloud project (decoupled={is_decoupled()}): {ex}")
    return None


def delete_pytree(p):
  def delete_leaf(leaf):
    if isinstance(leaf, jax.Array):
      leaf.delete()
    del leaf

  jax.tree_util.tree_map(delete_leaf, p)


def summarize_pytree_data(params, name="Params", raw=False):
  """Generate basic metrics of a given Pytree."""
  num_params, total_param_size, avg_param_size = summarize_size_from_pytree(params)
  if not raw:
    num_params_in_billions = num_params / 1e9
    total_param_size_in_gb = total_param_size / 1e9
    print(
        f"{name} stats: \n"
        f"\tTotal number of params: {num_params_in_billions:.3f} billion \n"
        f"\tTotal memory usage: {total_param_size_in_gb:.3f} GB \n"
        f"\tAvg size: {avg_param_size:.3f} bytes\n"
    )
  else:
    print(
        f"{name} stats: \n"
        f"\tTotal number of params: {num_params:.3f} \n"
        f"\tTotal memory usage: {total_param_size:.3f} bytes \n"
        f"\tAvg size: {avg_param_size:.3f} bytes\n"
    )
  return num_params, total_param_size, avg_param_size


def print_mem_stats(label: str):
  max_logging.log(f"\nMemstats: {label}:")
  try:
    for d in jax.local_devices():
      stats = d.memory_stats()
      used = round(stats["bytes_in_use"] / 2**30, 2)
      limit = round(stats["bytes_limit"] / 2**30, 2)
      max_logging.log(f"\tUsing (GB) {used} / {limit} ({used/limit:%}) on {d}")
  except (RuntimeError, KeyError, TypeError) as ex:
    max_logging.log(f"\tMemstats unavailable, error: {ex}")


def print_cpu_ram_stats(label: str):
  """Print stats of CPU RAM usage/availability."""
  max_logging.log(f"\nRAMstats: {label}:")
  try:
    ram = psutil.virtual_memory()

    total = round(ram.total / 2**30, 2)
    available = round(ram.available / 2**30, 2)
    used = round(ram.used / 2**30, 2)

    max_logging.log(f"\tUsing (GB) {used} / {total} ({used/total:%}) -->  Available:{available}")
  except (RuntimeError, KeyError, TypeError) as ex:
    max_logging.log(f"\tRAM stats unavailable, error: {ex}")


def print_compiled_memory_stats(compiled_stats, prefix: str = ""):
  """Prints a summary of the compiled memory statistics."""
  if compiled_stats is None:
    return

  prefix_str = f"[{prefix}] " if prefix else ""

  def bytes_to_gb(num_bytes):
    return num_bytes / (1024**3)

  output_gb = bytes_to_gb(compiled_stats.output_size_in_bytes)
  temp_gb = bytes_to_gb(compiled_stats.temp_size_in_bytes)
  argument_gb = bytes_to_gb(compiled_stats.argument_size_in_bytes)
  alias_gb = bytes_to_gb(compiled_stats.alias_size_in_bytes)
  host_temp_gb = bytes_to_gb(compiled_stats.host_temp_size_in_bytes)
  total_gb = output_gb + temp_gb + argument_gb - alias_gb

  max_logging.log(
      f"{prefix_str}Total estimated memory size: {total_gb:.1f} GB, estimated output"
      f" size: {output_gb:.1f} GB, estimated temp size: {temp_gb:.1f} GB, "
      f"estimated argument size: {argument_gb:.1f} GB, Estimated host temp"
      f" size: {host_temp_gb:.1f} GB."
  )
  max_logging.log(f"{prefix_str}Note that compiler could over-estimate the HBM usage.")


def print_system_information():
  """Print system information of the current environment.
  Note that this will initialize the JAX backend."""
  max_logging.log(f"System Information: Jax Version: {jax.__version__}")
  max_logging.log(f"System Information: Jaxlib Version: {jax.lib.__version__}")
  max_logging.log(f"System Information: Jax Backend: {jax.extend.backend.get_backend().platform_version}")


def permute_to_match_maxtext_rope(arr):
  """Permutes the Huggingface Rope to match the MaxText logic."""
  assert arr.shape[-1] % 2 == 0, "The last dimension for rope has to be even."
  evens, odds = np.split(arr, 2, axis=arr.ndim - 1)  # pylint: disable=W0632
  x = np.empty_like(arr)
  x[..., ::2] = evens
  x[..., 1::2] = odds
  return x


def unpermute_from_match_maxtext_rope(arr, model_size):
  """
  Function to get the RoPE values in correct ordering
  """
  if model_size[:8] != "llama3.1":
    return arr
  evens = arr[..., ::2]
  odds = arr[..., 1::2]
  return jax.numpy.concatenate((evens, odds), axis=arr.ndim - 1)


@partial(jax.jit, static_argnames=("cp_size", "seq_dim", "to_contiguous"))
def reorder_sequence(tensor, cp_size: int, seq_dim: int = 1, to_contiguous: bool = False):
  """Reorders the sequence of the tensor. For example, with cp_size=2,
  [0, 1, 2, 3, 4, 5, 6, 7] -> [0, 1, 6, 7, 2, 3, 4, 5]
  and backward
  [0, 1, 6, 7, 2, 3, 4, 5] -> [0, 1, 2, 3, 4, 5, 6, 7]
  """

  if tensor is None:
    return tensor

  seq_len = tensor.shape[seq_dim]
  group_size = seq_len // (2 * cp_size)

  if cp_size % 2 != 0:
    raise ValueError(f"{cp_size=} must be a multiple of 2.")

  # Need to ensure we have 2 pairs to swap for balancing between cp ranks
  if seq_len % (cp_size * 2) != 0:
    raise ValueError(f"{tensor.shape=} is not a multiple of {cp_size*2=}")

  seq_dim = seq_dim % tensor.ndim
  ori_tensor_shape = tensor.shape

  # Generic transformation: Isolates the target sequence dimension into `2 * cp_size` discrete chunks.
  # Note: The shape walkthrough below uses [b, s, h, d] with seq_dim=1 as an illustrative example,
  # but actual dimensions depend on the input tensor (e.g., [s, b, h, d], [b, t, d], etc.):
  # [b, s, h, d] -> [b, 2*cp_size, group_size, h, d]
  reshaped = tensor.reshape(
      *ori_tensor_shape[:seq_dim],
      2 * cp_size,
      group_size,
      *ori_tensor_shape[seq_dim + 1 :],
  )

  # Swap target seq_dim with axis 0 to perform slicing/concat easily:
  # e.g., [b, 2*cp_size, group_size, h, d] -> [2*cp_size, b, group_size, h, d]
  swapped = jnp.swapaxes(reshaped, 0, seq_dim)

  if not to_contiguous:
    # Split along axis 0 into halves: each [cp_size, b, group_size, h, d]
    first_half, second_half = jnp.split(swapped, 2, axis=0)
    second_half_reversed = second_half[::-1, ...]
    # Stack along axis 1 to interleave: [cp_size, 2, b, group_size, h, d]
    stacked = jnp.stack([first_half, second_half_reversed], axis=1)
    # Reshape squashes the [cp_size, 2] pair dimensions back into [2*cp_size]: [2*cp_size, b, group_size, h, d]
    permuted = stacked.reshape(2 * cp_size, *swapped.shape[1:])
  else:
    # Reshape into [cp_size, 2, ...] to extract interleaved chunks contiguously
    # without strided slicing (which causes XLA backward adjoint interior padding).
    reshaped_swapped = swapped.reshape(cp_size, 2, *swapped.shape[1:])
    first_half = reshaped_swapped[:, 0, ...]
    second_half_reversed = reshaped_swapped[:, 1, ...]
    second_half = second_half_reversed[::-1, ...]
    # Concatenate along axis 0: [2*cp_size, b, group_size, h, d]
    permuted = jnp.concatenate([first_half, second_half], axis=0)

  # Swap axis 0 back to seq_dim: e.g., [b, 2*cp_size, group_size, h, d]
  reordered = jnp.swapaxes(permuted, 0, seq_dim)
  # Restore original tensor shape: e.g., [b, s, h, d]
  return reordered.reshape(ori_tensor_shape)


@partial(jax.jit, static_argnums=(1, 2, 3))
def reorder_causal_load_balanced(batch, cp_size, reorder_strategy, hardware="tpu"):
  """Reorders the example batch sequences using a hardware-appropriate backend.

  On GPU (hardware="gpu" or "gpu_multiprocess"), uses Transformer Engine's
  reorder_causal_load_balancing which supports both DUAL_CHUNK_SWAP and STRIPED strategies.
  On TPU/CPU, falls back to the pure-JAX reorder_sequence (DUAL_CHUNK_SWAP only).

  Args:
    batch: The batch to reorder.
    cp_size: The size of the compute parallelism.
    reorder_strategy: The ReorderStrategy enum value (DUAL_CHUNK_SWAP or STRIPED).
    hardware: The hardware type string ("tpu", "gpu", "gpu_multiprocess", "cpu").

  Returns:
    The reordered batch.

  Reorder Strategy:
  - DUAL_CHUNK_SWAP: This strategy splits each query into two chunks and do the mirror swap between
    GPUs. This is currently used for non-THD load balance. It requires the max_seqlens be the
    multiple of 2 * cp_size.
    Examples:
    - Before reorder: GPU0: [0, 1, 2, 3]; GPU1: [4, 5, 6, 7]; GPU2: [8, 9, 10, 11]; GPU3: [12, 13, 14, 15];
    - After reorder: GPU0: [0, 1, 14, 15]; GPU1: [4, 5, 10, 11]; GPU2: [8, 9, 6, 7]; GPU3: [12, 13, 2, 3]

  - STRIPED: This strategy distributes the tokens in a striped (interleaved) manner across
    the sequence. This is currently used for THD load balance.
    Example: Consider 4 GPUs with seqlens=16.
    - Before reorder: GPU0: [0, 1, 2, 3]; GPU1: [4, 5, 6, 7]; ...; GPU3: [12, 13, 14, 15]
    - After reorder: GPU0: [0, 4, 8, 12]; GPU1: [1, 5, 9, 13]; ...; GPU3: [3, 7, 11, 15]

  See: https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/jax/attention.py
  """
  # pylint: disable=import-outside-toplevel
  _reorder_keys = {
      "inputs",
      "targets",
      "inputs_position",
      "targets_position",
      "inputs_segmentation",
      "targets_segmentation",
      "completion_mask",
      "corruption_mask",
      "targets_loss_mask",
  }

  if hardware in ("gpu", "gpu_multiprocess"):
    from transformer_engine.jax.attention import ReorderStrategy as TE_ReorderStrategy
    from transformer_engine.jax.attention import reorder_causal_load_balancing

    reorder_strategy_map = {
        ReorderStrategy.DUAL_CHUNK_SWAP: TE_ReorderStrategy.DualChunkSwap,
        ReorderStrategy.STRIPED: TE_ReorderStrategy.Striped,
    }

    return {
        key: reorder_causal_load_balancing(
            value,
            reorder_strategy_map[reorder_strategy],
            cp_size=cp_size,
            seq_dim=1,
        )
        if key in _reorder_keys
        else value
        for key, value in batch.items()
    }
  else:
    if reorder_strategy == ReorderStrategy.STRIPED:
      raise ValueError(
          f"STRIPED reorder strategy requires Transformer Engine and is only supported on GPU, got hardware={hardware!r}."
      )
    return {
        key: reorder_sequence(
            value,
            cp_size=cp_size,
        )
        if key in _reorder_keys
        else value
        for key, value in batch.items()
    }


def reordered_cp_size(config, mesh) -> int:
  """The cp_size the input pipeline reordered the batch with; 1 if it did not.

  `setup_train_loop` wraps the data iterators once, at setup, using
  ``mesh.shape[config.context_sharding]`` resolved against the *train*
  `logical_axis_rules`. Everything that assumes the batch carries that
  DUAL_CHUNK_SWAP permutation - the ``LoadBalanced*`` Splash masks, the
  contiguous-order restore of K/V in `wrap_flash_attention`, MTP's
  shift-by-one - has to key off this number and not off whatever shard count
  the ambient rules imply. The two can differ: the eval step runs under
  `logical_axis_rules_for_eval` when `custom_mesh_and_rule_for_eval` is set,
  so a train mesh with no CP can hand the kernel a 4-way sharded query over a
  batch that was never reordered.

  Returns 1 whenever the batch is in natural token order, i.e. load balancing
  is off or the CP axis is absent from the mesh / of size 1.
  """
  if mesh is None or not getattr(config, "context_parallel_load_balance", False):
    return 1
  return mesh.shape.get(config.context_sharding, 1)


def check_no_load_balanced_context_parallelism(config, entrypoint_name: str, mesh=None) -> None:
  """Raises ValueError if load-balanced CP is active on an entrypoint whose input pipeline does not reorder batches."""
  load_balance = getattr(config, "context_parallel_load_balance", False)
  if not isinstance(load_balance, bool) or not load_balance:
    return

  if mesh is not None and isinstance(getattr(mesh, "shape", None), Mapping):
    cp_size = reordered_cp_size(config, mesh)
    if isinstance(cp_size, int) and not isinstance(cp_size, bool) and cp_size > 1:
      raise ValueError(
          f"{entrypoint_name} does not reorder batches for load-balanced context parallelism "
          f"(mesh axis {getattr(config, 'context_sharding', 'context')!r} has size {cp_size} with "
          "context_parallel_load_balance=True). Set context_parallel_load_balance=False."
      )
    return

  ici_cp = getattr(config, "ici_context_parallelism", 1)
  dcn_cp = getattr(config, "dcn_context_parallelism", 1)
  if (
      isinstance(ici_cp, int)
      and not isinstance(ici_cp, bool)
      and isinstance(dcn_cp, int)
      and not isinstance(dcn_cp, bool)
      and (ici_cp > 1 or dcn_cp > 1)
  ):
    raise ValueError(
        f"{entrypoint_name} does not reorder batches for load-balanced context parallelism "
        f"(ici_context_parallelism={ici_cp}, dcn_context_parallelism={dcn_cp} with "
        "context_parallel_load_balance=True). Set context_parallel_load_balance=False."
    )


def resolve_reorder_strategy(config):
  """The permutation the input pipeline applies when `reordered_cp_size(config, mesh) > 1`.

  Resolves `context_parallel_reorder_strategy=AUTO` the way `setup_train_loop` does: STRIPED
  (a Transformer Engine feature) for packed ring attention on GPU, DUAL_CHUNK_SWAP otherwise.

  Returns:
    A `ReorderStrategy` other than AUTO.
  """
  strategy = getattr(config, "context_parallel_reorder_strategy", None)
  if strategy is None:
    # Configs that predate the field only have the DUAL_CHUNK_SWAP permutation.
    return ReorderStrategy.DUAL_CHUNK_SWAP
  if strategy != ReorderStrategy.AUTO:
    return strategy
  if (
      config.packing
      and config.context_parallel_strategy.lower() == "ring"
      and config.hardware in ("gpu", "gpu_multiprocess")
  ):
    return ReorderStrategy.STRIPED
  return ReorderStrategy.DUAL_CHUNK_SWAP


@staticmethod
def reorder_mask_load_balancing(tensor, cp_size: int, seq_dim: int):
  """
  Reorders a tensor for load balancing the compute of causal attention.
  This function works on numpy arrays instead of jax.numpy arrays.
  This is needed because we need the mask to be statically computable.
  So, we need to redefine the same logic as reorder_causal_load_balancing.
  We are still doing [0, 1, 2, 3, 4, 5, 6, 7] -> [0, 1, 6, 7, 2, 3, 4, 5]

  Args:
    tensor: The tensor to reorder.
    cp_size: The size of the compute parallelism.
    seq_dim: The dimension of the sequence.
  """

  seq_len = tensor.shape[seq_dim]
  group_size = seq_len // (2 * cp_size)

  if cp_size % 2 != 0:
    raise ValueError(f"{cp_size=} must be a multiple of 2.")

  # Need to ensure we have 2 pairs to swap for balancing between cp ranks
  if seq_len % (cp_size * 2) != 0:
    raise ValueError(f"{tensor.shape=} is not a multiple of {cp_size*2=}")

  # [B, S, H, D]: [B, 2*cp_size, S/2*cp_size, H, D] -> [B, 2, S/2*cp_size, H, D]
  # [S, B, H, D]: [2*cp_size, S/2*cp_size, B, H, D] -> [2, S/2*cp_size, B, H, D]
  ori_tensor_shape = tensor.shape
  reshaped = tensor.reshape(
      *ori_tensor_shape[:seq_dim],
      2 * cp_size,
      group_size,
      *ori_tensor_shape[seq_dim + 1 :],
  )

  # Create first and second halves
  first_half = np.arange(cp_size)
  second_half = np.arange(2 * cp_size - 1, cp_size - 1, -1)

  # Stack and reshape to interleave
  src_indices = np.stack([first_half, second_half], axis=1).reshape(-1)

  # One gather and one reshape
  reordered = np.take(reshaped, src_indices, axis=seq_dim)

  # Reshape back to original dimensions
  return reordered.reshape(ori_tensor_shape)


def parse_custom_args(argv):
  """Load multiple YAML config files from command line arguments."""
  configs = []
  current_argv = []
  python_script = argv[0]
  for arg in argv[1:]:
    if arg.endswith((".yaml", ".yml")):
      if current_argv:
        configs.append(current_argv)
      current_argv = [python_script, arg]
    else:
      current_argv.append(arg)
  if current_argv:
    configs.append(current_argv)
  return configs


def unscan_train_state_params(params, sharding, mesh, scan_axis, layer_groups):
  """
  Unrolls scanned parameter groups into per-layer entries.

  Args:
    train_state: training state with scanned `params`
    mesh: the mesh to use for sharding output
    scan_axis: axis along which scanning was applied (usually 0)
    layer_groups: list of tuples like:
      [("dense_layers", 4), ("moe_layers", 12)]
  """
  params_copy = params.unfreeze() if hasattr(params, "unfreeze") else params
  decoder = params_copy["params"]["decoder"]
  sharding_decoder = sharding["params"]["decoder"]

  # Helper function to remove the scan axis from a PartitionSpec
  def strip_scan_axis(pspec: P) -> P:
    """Removes the element at `scan_axis` from a PartitionSpec tuple."""
    spec_tuple = tuple(pspec)
    return P(*(spec_tuple[:scan_axis] + spec_tuple[scan_axis + 1 :]))

  for layer_name, num_layers in layer_groups:
    scanned_layers = decoder[layer_name]
    scanned_sharding = sharding_decoder[layer_name]

    # 1. Compute the target sharding for a single, unscanned layer.
    # This is done once per layer group, with no expensive compilation.
    unscanned_sharding_spec = jax.tree_util.tree_map(
        strip_scan_axis, jax.tree_util.tree_map(lambda x: x.spec, scanned_sharding)
    )
    unscanned_sharding = jax.tree_util.tree_map(lambda ps: jax.sharding.NamedSharding(mesh, ps), unscanned_sharding_spec)

    # 2. Create a list of PyTrees, one for each layer, by slicing the original.
    # This is more direct than repeatedly calling a JIT'd function.
    layer_pytrees = [
        jax.tree_util.tree_map(functools.partial(jnp.take, indices=i, axis=scan_axis), scanned_layers)
        for i in range(num_layers)
    ]

    # 3. Reshard each layer's PyTree and assign it to the new key.
    for i, layer_params in enumerate(layer_pytrees):
      resharded_params = jax.device_put(layer_params, unscanned_sharding)
      decoder[f"{layer_name}_{i}"] = resharded_params

    # 4. Clean up the original scanned parameter to free up memory.
    del decoder[layer_name]


def rescan_train_state_params(params, source_shardings, scan_axis, layer_groups):
  """
  Reconstruct scanned layers from per-layer entries using minimal HBM.

  Args:
    train_state: training state with unrolled {layer_name}_{i} entries
    scan_axis: axis to scan over
    layer_groups: list of (layer_name, num_layers)
    mesh: jax.sharding.Mesh for out_shardings
  """
  decoder = params["params"]["decoder"]
  sharding = source_shardings["params"]["decoder"]

  for layer_name, num_layers in layer_groups:

    def stack_layers(*layers):
      return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=scan_axis), *layers)

    # Create a wrapper that allows pjit + donation
    compiled_stack = jax.jit(
        stack_layers,
        out_shardings=sharding[layer_name],
        # donate_argnums=tuple(range(num_layers)),
    )

    # Collect per-layer entries for stacking
    layer_list = [decoder.pop(f"{layer_name}_{i}") for i in range(num_layers)]

    # Stack them with donation
    scanned = compiled_stack(*layer_list)

    # Store result and clear temporary memory
    decoder[layer_name] = scanned


def get_batch_seq_len_for_mode(config, model_mode):
  """
  Resolves the batch size and sequence length based on the model's operational mode.

  Args:
    config: A configuration object with model parameters.
    model_mode: The current operational mode
                (e.g., PREFILL, AUTOREGRESSIVE, TRAIN).

  Returns:
    A tuple of (batch_size, seq_len).
  """
  if model_mode == MODEL_MODE_PREFILL:
    # Prefill mode: Process one full-length prompt.
    batch_size = 1
    seq_len = config.max_prefill_predict_length

  elif model_mode == MODEL_MODE_AUTOREGRESSIVE:
    # Autoregressive/decode mode: Generate one token at a time for a batch.
    batch_size = config.micro_batch_size_to_train_on
    seq_len = 1

  elif model_mode == MODEL_MODE_TRAIN:
    # Training mode: Process a full batch of full-length sequences.
    batch_size = config.micro_batch_size_to_train_on
    seq_len = config.max_target_length

  else:
    # Explicitly handle unknown modes instead of falling back to a default.
    raise ValueError(f"Unknown model_mode: {model_mode}")

  return batch_size, seq_len


def print_non_trivial_mesh_axis(mesh):
  """Print mesh axis if its axis size is larger than one."""
  for mesh_axis, axis_size in mesh.shape.items():
    if axis_size > 1:
      print(f"{mesh_axis}: {axis_size}", flush=True)


def bootstrap_transformer_engine_cgemm(config):
  """Potentially initialize NCCL communicators for Collective GEMM operations if
  the environment is distributed and has the appropriate config."""
  import transformer_engine.jax.cpp_extensions as tex  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

  tsp_size = config.ici_tensor_sequence_parallelism * config.dcn_tensor_sequence_parallelism

  # Setup NCCL buffers for GPU Collective GEMM operations
  tex.collective_gemm_bootstrap(
      jax.device_count(),
      jax.local_device_count(),
      jax.process_index(),
      tsp_size,
  )


@contextmanager
def maybe_get_transformer_engine_context(config):
  """Runs a transformer engine context engine manager for GPUs only."""
  if config.hardware in ["gpu", "gpu_multiprocess"]:
    with transformer_engine_context():
      yield
  else:
    with dummy_context_manager():
      yield


@contextmanager
def dummy_context_manager():
  """A context manager that does nothing."""
  yield


@contextmanager
def transformer_engine_context():
  """If TransformerEngine is available, this context manager will provide
  the library with MaxText-specific details needed for correcct operation."""
  try:
    from transformer_engine.jax.sharding import global_shard_guard, MeshResource  # pylint: disable=import-outside-toplevel
    # Inform TransformerEngine of MaxText's physical mesh resources.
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
  except Exception:  # pylint: disable=broad-exception-caught
    yield


_te_moe_bootstrap_signature = None
# True when the signature above came from `maybe_bootstrap_te_moe(..., compile_only=True)` (no NCCL EP).
_te_moe_compile_only = False
# True when `maybe_bootstrap_te_moe` halved per-call batch sizing for batch-split microbatches.
_te_moe_halved_for_batch_split = False


def get_te_moe_recv_capacity_per_rank():
  """Return the exact receive capacity used by the process-local TE bootstrap."""
  if _te_moe_bootstrap_signature is None:
    raise RuntimeError("TE MoE EP has not been bootstrapped yet.")
  return _te_moe_bootstrap_signature[5]


def get_te_moe_max_tokens_per_rank():
  """Return the per-rank token bound used by the process-local TE bootstrap."""
  if _te_moe_bootstrap_signature is None:
    raise RuntimeError("TE MoE EP has not been bootstrapped yet.")
  return _te_moe_bootstrap_signature[4]


def is_te_moe_compile_only() -> bool:
  """True after `maybe_bootstrap_te_moe(..., compile_only=True)` recorded EP capacities without NCCL EP."""
  return _te_moe_compile_only


def is_te_moe_bootstrapped_for_batch_split() -> bool:
  """True when the active TE MoE bootstrap sized per-rank capacities for halved batch-split microbatches."""
  return _te_moe_halved_for_batch_split


def _te_ep_uses_borrowed_comm() -> bool:
  """Returns True when TE EP supports multi-GPU-per-process via XLA borrowed comms."""
  try:
    from transformer_engine.jax.cpp_extensions import ep as tex_ep  # pylint: disable=import-outside-toplevel
  except ImportError:
    return False
  fn = getattr(tex_ep, "use_nccl_comm_from_xla", None)
  return bool(callable(fn) and fn())


def _te_moe_batch_split_halves_batch(config, train_batch_size: int, dp_ep_size: int) -> bool:
  """Returns True when config-level batch-split guards halve each TE MoE invocation batch size."""
  from maxtext.layers import batch_split_auto  # pylint: disable=import-outside-toplevel

  if not batch_split_auto.config_enables_batch_split(config):
    return False
  return train_batch_size > 0 and train_batch_size % 2 == 0 and (train_batch_size // 2) % dp_ep_size == 0


def _set_te_local_ep_config(
    *,
    world_size: int,
    rank: int,
    ep_size: int,
    num_ep_groups: int,
    num_experts: int,
    num_topk: int,
    max_tokens_per_rank: int,
    recv_capacity_per_rank: int,
    hidden_dim: int,
) -> None:
  """Sets TE's host-side EpConfig without running device collectives or NCCL init (compile-only EP=1)."""
  try:
    from transformer_engine.jax.cpp_extensions import ep as tex_ep  # pylint: disable=import-outside-toplevel
  except ImportError:
    return
  ep_config_cls = getattr(tex_ep, "EpConfig", None)
  set_ep_config = getattr(tex_ep, "set_ep_config", None)
  if ep_config_cls is None or not callable(set_ep_config):
    return
  ep_cfg_kwargs = {
      "world_size": world_size,
      "rank": rank,
      "ep_size": ep_size,
      "num_ep_groups": num_ep_groups,
      "num_experts": num_experts,
      "num_local_experts": num_experts // ep_size,
      "max_tokens_per_rank": max_tokens_per_rank,
      "recv_capacity_per_rank": recv_capacity_per_rank,
      "hidden_dim": hidden_dim,
      "num_topk": num_topk,
  }
  ep_cfg_params = inspect.signature(ep_config_cls).parameters
  ep_cfg_kwargs = {k: v for k, v in ep_cfg_kwargs.items() if k in ep_cfg_params}
  set_ep_config(ep_config_cls(**ep_cfg_kwargs))


def maybe_bootstrap_te_moe(config, mesh, shaped_batch, *, compile_only: bool = False):
  """Eagerly initialize TransformerEngine NCCL EP for the fused MoEBlock path.

  With `compile_only=True` (ahead-of-time compilation on hosts whose devices cannot execute collectives on
  the target topology mesh), only the exact per-rank token bound and receive capacity are computed and
  recorded (plus TE's host-side local `EpConfig` at EP=1), without invoking `ep_bootstrap` or initializing
  NCCL EP.
  """
  if not getattr(config, "te_moe_block", False):
    return

  local_devices = jax.local_device_count()
  if not compile_only and local_devices != 1 and not _te_ep_uses_borrowed_comm():
    raise ValueError(
        "te_moe_block=True requires one local device per process. Run MaxText with "
        "`test-maxtext.sh --multiprocess` or an equivalent one-GPU-per-process launcher."
    )

  try:
    from transformer_engine.jax.ep import ep_bootstrap  # pylint: disable=import-outside-toplevel
    from transformer_engine.jax.moe import (  # pylint: disable=import-outside-toplevel
        get_moe_recv_capacity_per_rank,
        record_ep_bootstrap_signature_for_moe,
    )
  except ImportError as exc:
    raise ImportError("te_moe_block=True requires TransformerEngine with JAX EP MoE support.") from exc

  data_axis = "data"
  ep_axis = "expert"
  fsdp_axis = "fsdp"
  data_size = mesh.shape.get(data_axis, 1)
  ep_size = mesh.shape.get(ep_axis, 1)
  fsdp_size = mesh.shape.get(fsdp_axis, 1)
  dp_ep_size = data_size * fsdp_size * ep_size

  loaded_batch_size, sequence_length = shaped_batch["inputs"].shape[:2]
  ga_steps = config.gradient_accumulation_steps
  if loaded_batch_size % ga_steps != 0:
    raise ValueError(f"TE MoE EP loaded batch size ({loaded_batch_size}) must be divisible by GA steps ({ga_steps}).")
  # Bootstrap for one model invocation, not the full accumulated batch.
  # Cover both the loaded microbatch and the model-initialization batch.
  train_batch_size = max(loaded_batch_size // ga_steps, config.micro_batch_size_to_train_on)
  halved_for_batch_split = _te_moe_batch_split_halves_batch(config, train_batch_size, dp_ep_size)
  if halved_for_batch_split:
    train_batch_size //= 2
  batch_size = train_batch_size
  if config.eval_interval > 0:
    batch_size = max(batch_size, config.micro_batch_size_to_eval_on)
  if batch_size <= 0 or batch_size % dp_ep_size != 0:
    divisor_label = "DATA * FSDP * EP" if data_size > 1 else "FSDP * EP"
    raise ValueError(
        f"TE MoE EP per-call batch size ({batch_size}) must be positive and divisible by "
        f"{divisor_label} ({dp_ep_size})."
    )
  if config.num_experts % ep_size != 0:
    raise ValueError(f"num_experts={config.num_experts} must be divisible by EP size={ep_size}.")

  max_tokens_per_rank = (batch_size // dp_ep_size) * sequence_length
  use_cudnn_fusion = not bool(getattr(config, "te_moe_disable_cudnn_gmm_fusion", False))
  cap_extra_kwargs = (
      {"use_cudnn_fusion": use_cudnn_fusion}
      if "use_cudnn_fusion" in inspect.signature(get_moe_recv_capacity_per_rank).parameters
      else {}
  )
  worst_case_recv_capacity_per_rank = get_moe_recv_capacity_per_rank(
      num_experts=config.num_experts,
      num_experts_per_tok=config.num_experts_per_tok,
      max_tokens_per_rank=max_tokens_per_rank,
      ep_size=ep_size,
      **cap_extra_kwargs,
  )
  recv_capacity_factor = None if config.ragged_buffer_factor <= 0 else config.ragged_buffer_factor
  recv_capacity_per_rank = get_moe_recv_capacity_per_rank(
      num_experts=config.num_experts,
      num_experts_per_tok=config.num_experts_per_tok,
      max_tokens_per_rank=max_tokens_per_rank,
      ep_size=ep_size,
      recv_capacity_factor=recv_capacity_factor,
      **cap_extra_kwargs,
  )
  drop_on_overflow = recv_capacity_per_rank < worst_case_recv_capacity_per_rank
  hidden_dim = config.moe_expert_input_dim if config.moe_expert_input_dim > 0 else config.emb_dim
  if compile_only:
    world_size = int(np.prod(list(mesh.shape.values())))
    rank = 0
  else:
    # TE ep_bootstrap requires `world_size` == mesh device count in both modes. On the
    # borrowed-comm path (`local_devices > 1`), TE ignores `rank` for comm init (each
    # device gets its identity from its mesh position) and uses `jax.process_index()` as
    # the default `EpConfig.rank`.
    world_size = jax.process_count() if local_devices == 1 else jax.device_count()
    rank = jax.process_index()

  signature = (
      world_size,
      rank,
      ep_size,
      config.num_experts,
      max_tokens_per_rank,
      recv_capacity_per_rank,
      hidden_dim,
      drop_on_overflow,
  )
  global _te_moe_bootstrap_signature, _te_moe_compile_only, _te_moe_halved_for_batch_split
  if _te_moe_compile_only and (not compile_only or _te_moe_bootstrap_signature != signature):
    # A compile-only record never initialized NCCL EP; allow replacing it for subsequent
    # compile-only calls (e.g. estimator.py sweeping batch sizes via train_compile.is_oom)
    # or a real live bootstrap.
    _te_moe_bootstrap_signature = None
    _te_moe_compile_only = False
    _te_moe_halved_for_batch_split = False
  if _te_moe_bootstrap_signature == signature:
    return
  if _te_moe_bootstrap_signature is not None:
    raise ValueError(
        f"TE MoE EP was already bootstrapped with {_te_moe_bootstrap_signature}, but this run needs {signature}."
    )

  if compile_only:
    max_logging.log(
        "Recording TE MoE EP capacities for compile-only AoT (NCCL EP not initialized): "
        f"world={world_size} ep={ep_size} num_experts={config.num_experts} "
        f"max_tokens_per_rank={max_tokens_per_rank} recv_capacity_per_rank={recv_capacity_per_rank} "
        f"hidden_dim={hidden_dim} drop_on_overflow={drop_on_overflow}"
    )
    if ep_size == 1:
      _set_te_local_ep_config(
          world_size=world_size,
          rank=rank,
          ep_size=ep_size,
          num_ep_groups=data_size * fsdp_size,
          num_experts=config.num_experts,
          num_topk=config.num_experts_per_tok,
          max_tokens_per_rank=max_tokens_per_rank,
          recv_capacity_per_rank=recv_capacity_per_rank,
          hidden_dim=hidden_dim,
      )
    record_ep_bootstrap_signature_for_moe(
        num_experts=config.num_experts,
        max_tokens_per_rank=max_tokens_per_rank,
        recv_capacity_per_rank=recv_capacity_per_rank,
        hidden_dim=hidden_dim,
        ep_size=ep_size,
    )
    _te_moe_bootstrap_signature = signature
    _te_moe_compile_only = True
    _te_moe_halved_for_batch_split = halved_for_batch_split
    return

  # TE ep_bootstrap internally calls shard_map on a replicated dummy array, which
  # rejects AxisType.Explicit meshes; mirror the exact device layout as Auto.
  bootstrap_mesh = mesh
  if isinstance(mesh, jax.sharding.Mesh) and any(
      ax_type == jax.sharding.AxisType.Explicit for ax_type in getattr(mesh, "axis_types", ())
  ):
    bootstrap_mesh = jax.sharding.Mesh(mesh.devices, mesh.axis_names)

  bootstrap_extra_kwargs = (
      {"num_topk": config.num_experts_per_tok} if "num_topk" in inspect.signature(ep_bootstrap).parameters else {}
  )

  # Enter both set_mesh and the concrete physical mesh context: TE's _get_mesh()
  # reads the physical mesh context first and falls back to AbstractMesh (which
  # lacks .devices and fails under self-hosted ep_bootstrap).
  with jax.set_mesh(bootstrap_mesh), bootstrap_mesh:
    max_logging.log(
        "Bootstrapping TE MoE EP: "
        f"world={world_size} rank={rank} ep={ep_size} "
        f"num_experts={config.num_experts} max_tokens_per_rank={max_tokens_per_rank} "
        f"recv_capacity_per_rank={recv_capacity_per_rank} hidden_dim={hidden_dim} "
        f"recv_capacity_factor={recv_capacity_factor} drop_on_overflow={drop_on_overflow}"
    )
    ep_bootstrap(
        world_size=world_size,
        rank=rank,
        num_experts=config.num_experts,
        max_tokens_per_rank=max_tokens_per_rank,
        recv_capacity_per_rank=recv_capacity_per_rank,
        hidden_dim=hidden_dim,
        max_token_dtype=config.dtype,
        drop_on_overflow=drop_on_overflow,
        **bootstrap_extra_kwargs,
    )
    record_ep_bootstrap_signature_for_moe(
        num_experts=config.num_experts,
        max_tokens_per_rank=max_tokens_per_rank,
        recv_capacity_per_rank=recv_capacity_per_rank,
        hidden_dim=hidden_dim,
        ep_size=ep_size,
    )
  _te_moe_bootstrap_signature = signature
  _te_moe_compile_only = compile_only
  _te_moe_halved_for_batch_split = halved_for_batch_split


def maybe_pad(inputs, tile_size):
  """Pads the inputs leading dimension to be divisible by tile_size."""
  inputs_dim = inputs.shape[0]
  padding_amount = 0
  if inputs_dim % tile_size:
    padding_amount = tile_size - inputs_dim % tile_size
    inputs = jax.lax.pad(
        inputs,
        jnp.array(0.0, dtype=inputs.dtype),
        [(0, padding_amount, 0)] + [(0, 0, 0)] * (inputs.ndim - 1),
    )
  return inputs, padding_amount


def is_eval(config) -> bool:
  """Returns True when evaluation-specific kernel tile sizes (`eval_*`) should be used.

  Evaluation tile sizes (`eval_*`) take effect when evaluation runs under a
  custom logical mesh/sharding rule (`logical_axis_rules_for_eval !=
  logical_axis_rules`). Because `eval_step` executes inside
  `logical_axis_rules(config.logical_axis_rules_for_eval)`, comparing the
  active logical axis rules against `logical_axis_rules_for_eval` reliably
  distinguishes evaluation from training without relying on batch size or
  tensor sharding.

  Args:
    config: MaxText config object.

  Returns:
    True if executing under evaluation logical axis rules.
  """
  eval_rules = getattr(config, "logical_axis_rules_for_eval", None)
  train_rules = getattr(config, "logical_axis_rules", None)
  return bool(eval_rules and eval_rules != train_rules and get_logical_axis_rules() == eval_rules)
