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

"""Checkpointing utilities for MaxText training engine."""

import copy
import dataclasses
import os
import re
from typing import Any

from absl import logging
from flax import nnx
import jax
from maxtext.common import checkpoint_context
from maxtext.configs import pyconfig
from orbax.checkpoint import v1 as ocp


@dataclasses.dataclass
class CheckpointState:
  """Container for the model and optimizer to checkpoint.

  Checkpoints are taken only between optimizer steps, so there is no partially accumulated
  gradient or metric state to carry.
  """

  model: nnx.Module
  optimizer: nnx.optimizer.Optimizer | None = None


class CheckpointRestoreError(RuntimeError):
  """A checkpoint exists but cannot be restored by this engine."""


# Handler that dispatches writes from the TPU workers directly to storage. Anything else means
# Orbax would use the controller-side handler, which stages every shard through host RAM.
_PATHWAYS_PERSISTENCE_HANDLERS = ("CloudPathwaysArrayHandler",)

# The mount table consulted to tell a shared FUSE mount from a node-local directory.
_MOUNTS_FILE = "/proc/mounts"


class PathwaysCheckpointingUnavailableError(RuntimeError):
  """Pathways persistence or colocated Python checkpointing was requested but is not available."""


def _pathways_persistence_requested() -> bool:
  """Returns whether ENABLE_PATHWAYS_PERSISTENCE=1 asks for Pathways persistence checkpointing."""
  # Upstream Orbax reads the same environment variable in
  # `orbax.checkpoint._src.multihost.multihost.is_cloud_pathways_persistence_enabled()`,
  # called from `orbax.checkpoint._src.serialization.pathways_handler_registry`.
  return os.environ.get("ENABLE_PATHWAYS_PERSISTENCE", "") == "1"


def _is_on_fuse_mount(path: str) -> bool:
  """Returns whether `path` sits on a FUSE filesystem (e.g. a GCSFuse mount) per `_MOUNTS_FILE`."""
  path = os.path.realpath(path)
  best_mount_point, best_fs_type = "", ""
  try:
    with open(_MOUNTS_FILE, encoding="utf-8") as f:
      for line in f:
        fields = line.split()
        if len(fields) < 3:
          continue
        # The kernel writes space, tab, newline and backslash in a mount point as octal escapes.
        mount_point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[1])
        # `>=` lets a later mount over the same mount point win, as it hides the earlier one.
        if os.path.commonpath([path, mount_point]) == mount_point and len(mount_point) >= len(best_mount_point):
          best_mount_point, best_fs_type = mount_point, fields[2]
  except OSError:
    return False
  return best_fs_type == "fuse" or best_fs_type.startswith("fuse.")


def _resolve_array_handler(context: ocp.Context) -> Any:
  """Returns the array handler Orbax will save and restore `jax.Array` leaves with under `context`."""
  # pylint: disable-next=g-import-not-at-top,import-outside-toplevel
  from orbax.checkpoint.experimental.v1._src.serialization import registration

  return registration.get_array_handler(context)


def _verify_pathways_persistence(context: ocp.Context) -> None:
  """Checks that `context` resolves to a Pathways persistence array handler.

  With ENABLE_PATHWAYS_PERSISTENCE=1, checkpoint writes go from the TPU workers directly to
  storage (GCS), bypassing host RAM staging. Orbax picks the array handler from the context when
  it saves; off a Pathways backend it silently uses the controller-side handler instead.

  Setting the environment variable is an explicit request, so a handler that cannot be resolved,
  or is not a persistence handler, raises here, at construction, rather than degrading. The
  silent fallback is controller-side host staging, which can exhaust the controller's memory for
  large models, and it would surface only once the first save is attempted -- long after the run
  looks healthy.

  Args:
    context: The Orbax context the checkpointer saves and restores with.

  Raises:
    PathwaysCheckpointingUnavailableError: If `context` does not resolve to a Pathways
      persistence handler.
  """
  try:
    handler = _resolve_array_handler(context)
  except (ImportError, AttributeError, NotImplementedError) as e:
    raise PathwaysCheckpointingUnavailableError(
        "ENABLE_PATHWAYS_PERSISTENCE=1 requires a Pathways persistence array handler, but "
        f"resolving it failed ({type(e).__name__}: {e})."
    ) from e

  handler_name = type(handler).__name__
  if handler_name not in _PATHWAYS_PERSISTENCE_HANDLERS:
    raise PathwaysCheckpointingUnavailableError(
        "ENABLE_PATHWAYS_PERSISTENCE=1 requires a Pathways persistence array handler "
        f"({_PATHWAYS_PERSISTENCE_HANDLERS}), got {handler_name}."
    )

  store = getattr(handler, "_array_metadata_store", None)
  logging.info(
      "Using Pathways persistence array handler (%s, store=%s); TPUs will write directly to storage.",
      handler_name,
      type(store).__name__,
  )


def _verify_colocated_python(context: ocp.Context) -> None:
  """Checks that `context` resolves to an array handler with a colocated Python dispatcher.

  With `colocated_python_checkpointing=True`, the colocated Python sidecar on each worker host
  writes and reads the arrays. Off a Pathways backend, Orbax silently uses the controller-side
  handler instead, which has no dispatcher and stages every shard through controller memory.

  Args:
    context: The Orbax context the checkpointer saves and restores with.

  Raises:
    PathwaysCheckpointingUnavailableError: If `context` does not resolve to an array handler
      with a dispatcher.
  """
  try:
    handler = _resolve_array_handler(context)
    has_dispatcher = handler.has_dispatcher()
  except (ImportError, AttributeError, NotImplementedError, ValueError, TypeError) as e:
    raise PathwaysCheckpointingUnavailableError(
        "colocated_python_checkpointing=True requires a colocated Python array handler, but "
        f"resolving it failed ({type(e).__name__}: {e})."
    ) from e

  if not has_dispatcher:
    raise PathwaysCheckpointingUnavailableError(
        "colocated_python_checkpointing=True requires an array handler with a colocated Python "
        f"dispatcher, got {type(handler).__name__} without one."
    )

  logging.info("Using colocated Python array handler (%s).", type(handler).__name__)


def _require_shared_storage(checkpoint_dir: str, writer: str) -> None:
  """Raises if the workers would write `checkpoint_dir` to a node-local disk.

  Args:
    checkpoint_dir: The root directory for saving checkpoints.
    writer: The setting that makes the workers write the checkpoint, for the error message.

  Raises:
    ValueError: If `checkpoint_dir` is neither a gs:// URI nor on a FUSE mount.
  """
  # A node-local path would have every worker fill its own disk; a FUSE mount is shared storage.
  if str(checkpoint_dir).startswith("gs://") or _is_on_fuse_mount(str(checkpoint_dir)):
    return
  raise ValueError(
      f"{writer} writes the checkpoint from every worker host; checkpoint_dir must be a "
      f"gs:// URI or a path on a FUSE mount present on every worker, got {checkpoint_dir!r}."
  )


class CheckpointManager:
  """Orbax `training.Checkpointer` wrapper for MaxText training engine."""

  def __init__(
      self,
      checkpoint_dir: str,
      config: pyconfig.HyperParameters,
      multiprocessing_options: ocp.options.MultiprocessingOptions | None = None,
  ) -> None:
    """Initializes the CheckpointManager.

    Args:
      checkpoint_dir: The root directory for saving checkpoints. Empty disables checkpointing.
      config: The training configuration.
      multiprocessing_options: Orbax multiprocessing options for every save and restore, e.g. to
        checkpoint from a subset of the JAX processes (`active_processes`) when they share a
        `jax.distributed` world with processes that never checkpoint. None keeps Orbax's defaults.

    Raises:
      ValueError: If the workers write the checkpoint (ENABLE_PATHWAYS_PERSISTENCE=1 or
        `colocated_python_checkpointing`) and `checkpoint_dir` is neither a gs:// URI nor on a
        FUSE mount; or if Pathways persistence is used with `checkpoint_storage_use_ocdbt` or
        `checkpoint_storage_use_zarr3`.
      PathwaysCheckpointingUnavailableError: If Pathways persistence or colocated Python
        checkpointing is requested but its array handler is not available.
    """
    self._checkpoint_manager: ocp.training.Checkpointer | None = None
    self._use_async = bool(config.async_checkpointing)
    # The step of the save most recently handed to Orbax, so a failure that surfaces later can
    # be attributed to it.
    self._in_flight_step: int | None = None
    # Non-Param leaves pinned until the in-flight async save finishes so fwd_bwd replacements do not stall DeleteRefs.
    self._in_flight_non_param_refs: list[Any] = []
    self._uses_colocated_python = False
    if not checkpoint_dir:
      return

    colocated_python = bool(config.colocated_python_checkpointing)
    self._uses_colocated_python = colocated_python
    if colocated_python and config.checkpoint_storage_device_host_concurrent_gb is not None:
      # With a transfer budget Orbax copies the arrays to host in the background, after the next
      # optimizer step may have donated them, so the save has to finish before it returns.
      if self._use_async:
        logging.warning(
            "colocated_python_checkpointing with checkpoint_storage_device_host_concurrent_gb=%s "
            "saves synchronously; async_checkpointing is ignored.",
            config.checkpoint_storage_device_host_concurrent_gb,
        )
      self._use_async = False
    # Colocated Python takes precedence over Pathways persistence when both are requested.
    enable_pathways_persistence = _pathways_persistence_requested() and not colocated_python
    if enable_pathways_persistence:
      if config.checkpoint_storage_use_ocdbt or config.checkpoint_storage_use_zarr3:
        raise ValueError(
            "ENABLE_PATHWAYS_PERSISTENCE=1 is incompatible with OCDBT and Zarr3; set "
            "checkpoint_storage_use_ocdbt=False and checkpoint_storage_use_zarr3=False, got "
            f"use_ocdbt={config.checkpoint_storage_use_ocdbt}, "
            f"use_zarr3={config.checkpoint_storage_use_zarr3}."
        )
    if colocated_python:
      _require_shared_storage(checkpoint_dir, "colocated_python_checkpointing=True")
    elif enable_pathways_persistence:
      _require_shared_storage(checkpoint_dir, "ENABLE_PATHWAYS_PERSISTENCE=1")
    context = checkpoint_context.build_context(
        use_ocdbt=config.checkpoint_storage_use_ocdbt,
        use_zarr3=config.checkpoint_storage_use_zarr3,
        checkpoint_storage_device_host_concurrent_gb=config.checkpoint_storage_device_host_concurrent_gb,
        # Deadline for the background half of a save (storage writes and finalization).
        async_checkpointing_timeout_secs=config.async_checkpointing_timeout_secs,
        colocated_python_checkpointing=colocated_python,
        enable_pathways_persistence=enable_pathways_persistence,
    )
    if multiprocessing_options is not None:
      if multiprocessing_options.active_processes is not None:
        if not multiprocessing_options.active_processes:
          raise ValueError("active_processes must be non-empty.")
        if (
            multiprocessing_options.primary_host is not None
            and multiprocessing_options.primary_host not in multiprocessing_options.active_processes
        ):
          raise ValueError(
              f"primary_host={multiprocessing_options.primary_host} must be in"
              f" active_processes={sorted(multiprocessing_options.active_processes)}."
          )
      for field in dataclasses.fields(multiprocessing_options):
        setattr(context.multiprocessing, field.name, getattr(multiprocessing_options, field.name))
    if colocated_python:
      _verify_colocated_python(context)
    elif enable_pathways_persistence:
      _verify_pathways_persistence(context)
    policies = ocp.training.save_decision_policies
    save_policies = [
        policies.FixedIntervalPolicy(config.checkpoint_period),
        policies.PreemptionCheckpointingPolicy(),
    ]
    if config.save_checkpoint_on_start:
      save_policies.append(policies.InitialSavePolicy())
    self._checkpoint_manager = ocp.training.Checkpointer(
        checkpoint_dir,
        context=context,
        # Saves every `checkpoint_period` steps, on a step where Orbax has detected a preemption,
        # and (when `save_checkpoint_on_start` is True) on the first step of a run with no checkpoint.
        save_decision_policy=policies.AnySavePolicy(save_policies),
        preservation_policy=checkpoint_context.build_preservation_policy(
            max_to_keep=config.max_num_checkpoints_to_keep,
        ),
    )

  def get_latest_step(self) -> int | None:
    """Returns the latest checkpoint step."""
    if self._checkpoint_manager is None:
      return None
    latest = self._checkpoint_manager.latest
    return latest.step if latest is not None else None

  def wait_until_finished(self) -> None:
    """Waits for any ongoing async checkpoint save, attributing any failure to its step."""
    if self._checkpoint_manager is None:
      return
    step = self._in_flight_step
    try:
      self._checkpoint_manager.wait()
    except Exception as e:
      if step is not None:
        logging.error(
            "The background half of the checkpoint save at step %s failed with %s: %s; re-raising it.",
            step,
            type(e).__name__,
            e,
        )
      raise
    finally:
      self._in_flight_step = None
      refs = self._in_flight_non_param_refs
      self._in_flight_non_param_refs = []
      refs.clear()

  def should_save(self, step: int, force: bool = False) -> bool:
    """Returns whether `step` should be checkpointed under the current save policy."""
    if self._checkpoint_manager is None:
      logging.info("Checkpointing is disabled, skipping save.")
      return False
    return force or self._checkpoint_manager.should_save(step)

  def save_checkpoint(
      self,
      step: int,
      checkpoint_state: CheckpointState,
      custom_metadata: Any = None,
      force: bool = False,
  ) -> bool:
    """Saves the model and optimizer state for the given step.

    Args:
      step: The step to save the params for.
      checkpoint_state: CheckpointState object containing model and optimizer.
      custom_metadata: Custom metadata to save with the checkpoint.
      force: Save even if the save-interval policy would skip this step.

    Returns:
      Whether the checkpoint was saved (or, for an async save, started).
    """
    # Decide before anything else whether this step is saved at all, so a step the interval
    # policy declines neither blocks on the in-flight save nor waits for the state to be ready.
    if not self.should_save(step, force=force):
      return False
    # Surfaces a failed previous save before this one starts, and finalizes it so the step
    # listing below includes it.
    self.wait_until_finished()
    # Checkpoints are taken between steps only, so one already saved at this step holds the
    # same state. This includes a step before the latest, e.g. after resuming from it.
    if any(checkpoint.step == step for checkpoint in self._checkpoint_manager.checkpoints):
      logging.info("Checkpoint already saved at step %d, skipping save.", step)
      return False

    params = nnx.state(checkpoint_state.model)
    jax.block_until_ready(params)
    checkpointables: dict[str, Any] = {"model_params": params}
    if checkpoint_state.optimizer is not None:
      optimizer_state = nnx.state(checkpoint_state.optimizer, nnx.optimizer.OptState)
      jax.block_until_ready(optimizer_state)
      checkpointables["optimizer_state"] = optimizer_state

    custom_metadata_payload = copy.deepcopy(custom_metadata)
    if self._use_async:
      response = self._checkpoint_manager.save_checkpointables_async(
          step, checkpointables, custom_metadata=custom_metadata_payload, force=True
      )
      saved = response is not None
      if saved:
        self._in_flight_step = step
        _, non_params = nnx.split_state(params, nnx.Param, ...)
        non_param_refs = jax.tree.leaves(non_params)
        if non_param_refs:
          # Bind a per-save list so a late completion callback cannot clear a subsequent save's refs.
          self._in_flight_non_param_refs = non_param_refs
          response.on_complete(lambda _saved, refs=non_param_refs: refs.clear())
    else:
      saved = self._checkpoint_manager.save_checkpointables(
          step, checkpointables, custom_metadata=custom_metadata_payload, force=True
      )
    return saved

  def restore_checkpoint(
      self,
      checkpoint_state: CheckpointState,
      step: int | None = None,
      *,
      wait_for_pending_save: bool = True,
  ) -> tuple[int | None, Any]:
    """Restores items from the checkpoint at the given step into `checkpoint_state`.

    Args:
      checkpoint_state: CheckpointState object containing model and optimizer, mutated in place.
      step: Optional step index to restore from.
      wait_for_pending_save: Whether to drain any in-flight async save before resolving or loading.

    Returns:
      A tuple of (step, custom metadata), or (None, None) when checkpointing is disabled or no
      checkpoint exists.

    Raises:
      CheckpointRestoreError: If a checkpoint exists at `step` but cannot be restored, or when
        an optimizer is supplied but the checkpoint holds no optimizer state.
    """
    if self._checkpoint_manager is None:
      logging.info("Checkpointing is disabled, skipping restore.")
      return None, None

    if wait_for_pending_save:
      # Finalize any in-flight async save before querying latest step or reading disk.
      self.wait_until_finished()

    if step is None:
      step = self.get_latest_step()
      if step is None:
        logging.info("No checkpoint found, skipping restore.")
        return None, None

    try:
      metadata = self._checkpoint_manager.checkpointables_metadata(step)
    except Exception as e:
      raise CheckpointRestoreError(
          f"Checkpoint at step {step} exists but its metadata could not be read; refusing to silently "
          f"start a fresh run over it. {type(e).__name__}: {e}"
      ) from e
    # The names of the checkpointables saved at `step`, e.g. "model_params" and "optimizer_state".
    saved_checkpointables = metadata.metadata or {}

    if checkpoint_state.optimizer is not None and "optimizer_state" not in saved_checkpointables:
      # Resuming training with a freshly initialized optimizer would silently change the run.
      raise CheckpointRestoreError(
          f"Checkpoint at step {step} has no optimizer state; restore it with optimizer=None, or "
          "resume from a step that has the optimizer state."
      )

    # Each target leaf carries the shape, dtype and sharding the restored array is placed with.
    abstract_checkpointables: dict[str, Any] = {"model_params": nnx.state(checkpoint_state.model)}
    if checkpoint_state.optimizer is not None:
      optimizer_state = nnx.state(checkpoint_state.optimizer, nnx.optimizer.OptState)

      # The Pathways array handler ignores `memory_kind="pinned_host"` for physical placement
      # (allocating restored buffers in device HBM) while keeping `pinned_host` on the returned
      # array's sharding metadata. Request `device` placement explicitly so the restored sharding
      # matches physical placement; the engine moves host-offloaded state back after restoring.
      def _device_restore_target(leaf: Any) -> Any:
        sharding = getattr(leaf, "sharding", None)
        if getattr(sharding, "memory_kind", None) == "pinned_host":
          return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding.with_memory_kind("device"))
        return leaf

      # Colocated Python restores `pinned_host` leaves into host memory, so they keep their target.
      if not self._uses_colocated_python:
        optimizer_state = jax.tree.map(_device_restore_target, optimizer_state)
      abstract_checkpointables["optimizer_state"] = optimizer_state

    try:
      restored_items = self._checkpoint_manager.load_checkpointables(step, abstract_checkpointables)
    except Exception as e:
      # Returning "no checkpoint" here would make the caller start a fresh run from the base
      # weights while the checkpoint it failed to read is still on disk.
      raise CheckpointRestoreError(
          f"Checkpoint at step {step} exists but could not be restored; refusing to silently start a "
          f"fresh run over it. {type(e).__name__}: {e}"
      ) from e

    # Orbax stores a PRNG key array as its raw key data, which has one more trailing dimension
    # than the key itself, and can restore the key with that data's sharding (e.g. `P(None,)` on
    # a scalar key). `jax.jit` rejects such a sharding, so put each key back on its target's.
    def _key_on_target_sharding(restored: Any, target: Any) -> Any:
      target_sharding = getattr(target, "sharding", None)
      if (
          isinstance(restored, jax.Array)
          and jax.dtypes.issubdtype(restored.dtype, jax.dtypes.prng_key)
          and target_sharding is not None
          and restored.sharding != target_sharding
      ):
        return jax.device_put(restored, target_sharding)
      return restored

    restored_model = jax.tree.map(
        _key_on_target_sharding, restored_items["model_params"], abstract_checkpointables["model_params"]
    )
    nnx.update(checkpoint_state.model, restored_model)
    if checkpoint_state.optimizer is not None:
      nnx.update(checkpoint_state.optimizer, restored_items["optimizer_state"])

    return step, metadata.custom_metadata

  def close(self) -> None:
    """Closes the checkpoint manager once the in-flight save, if any, has finished."""
    if self._checkpoint_manager is None:
      return
    try:
      self.wait_until_finished()
    finally:
      self._checkpoint_manager.close()
