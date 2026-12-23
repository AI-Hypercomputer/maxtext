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

"""Shared Orbax v1 checkpoint manager for MaxText pre-training and post-training.

Supports two on-disk Orbax checkpointable layouts (auto-detected on restore):
  - `"train_state"`: `train.py`-compatible bundle storing weights, optimizer state,
    and aux state under `"items"` (plus optional Grain cursor under `"iter"`).
  - `"nnx"`: raw Flax NNX state trees stored as separate `"model_params"` and
    `"optimizer_state"` checkpointables (used by `training_engine`).
"""

from collections.abc import Mapping
import copy
import dataclasses
import os
import re
from typing import Any, Literal

from absl import logging
from flax import nnx
import jax
from maxtext.common import checkpoint_context
from maxtext.common import grain_utility
from maxtext.common import train_state_nnx
from maxtext.configs import pyconfig
from maxtext.input_pipeline import synthetic_data_processing
from orbax.checkpoint import v1 as ocp

CheckpointFormat = Literal["train_state", "nnx"]
_VALID_CHECKPOINT_FORMATS = ("train_state", "nnx")


@dataclasses.dataclass
class CheckpointState:
  """Container for the model and optimizer to checkpoint.

  Checkpoints are taken only between optimizer steps, so there is no partially accumulated
  gradient or metric state to carry.
  """

  model: nnx.Module
  optimizer: nnx.optimizer.Optimizer | None = None


class CheckpointRestoreError(RuntimeError):
  """A checkpoint exists but cannot be restored by this manager."""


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
  """Checks that `context` resolves to a Pathways persistence array handler."""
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
  """Checks that `context` resolves to an array handler with a colocated Python dispatcher."""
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
  """Raises if the workers would write `checkpoint_dir` to a node-local disk."""
  if str(checkpoint_dir).startswith("gs://") or _is_on_fuse_mount(str(checkpoint_dir)):
    return
  raise ValueError(
      f"{writer} writes the checkpoint from every worker host; checkpoint_dir must be a "
      f"gs:// URI or a path on a FUSE mount present on every worker, got {checkpoint_dir!r}."
  )


def _log_async_failure(step: int | None, error: Exception) -> None:
  """Logs the step associated with a failed background checkpoint save."""
  if step is not None:
    logging.error(
        "The background half of the checkpoint save at step %s failed with %s: %s; re-raising it.",
        step,
        type(error).__name__,
        error,
    )


def _unwrap_data_iterator(data_iterator: Any) -> Any:
  """Returns the underlying iterator when wrapped by an adapter exposing `.unwrap()`."""
  unwrap = getattr(data_iterator, "unwrap", None)
  return unwrap() if callable(unwrap) else data_iterator


def _is_placeholder_iterator(data_iterator: Any) -> bool:
  """Returns whether `data_iterator` is a `PlaceHolderDataIterator` (carries no cursor state)."""
  return isinstance(data_iterator, synthetic_data_processing.PlaceHolderDataIterator)


def _to_abstract_leaf(leaf: Any, *, device_for_pinned_host: bool = False) -> Any:
  """Converts a `jax.Array` leaf into a `ShapeDtypeStruct` restore target.

  The Pathways array handler ignores `memory_kind="pinned_host"` for physical placement
  (allocating restored buffers in device HBM) while keeping `pinned_host` on the returned
  array's sharding metadata. Requesting `device` placement keeps sharding metadata aligned
  with physical placement; the engine moves host-offloaded state back after restoring.
  Using `ShapeDtypeStruct` also ensures `partial_load=True` leaves missing weights
  unmaterialized so we can detect and reject them instead of silently keeping init values.
  """
  if not isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct)):
    return leaf
  sharding = getattr(leaf, "sharding", None)
  if device_for_pinned_host and getattr(sharding, "memory_kind", None) == "pinned_host":
    sharding = sharding.with_memory_kind("device")
  return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)


def _key_on_target_sharding(restored: Any, target: Any) -> Any:
  """Restores the expected sharding on PRNG key leaves whose key-data sharding changed on load."""
  target_sharding = getattr(target, "sharding", None)
  if (
      isinstance(restored, jax.Array)
      and jax.dtypes.issubdtype(restored.dtype, jax.dtypes.prng_key)
      and target_sharding is not None
      and restored.sharding != target_sharding
  ):
    return jax.device_put(restored, target_sharding)
  return restored


def _find_missing_or_mismatched(expected: Any, restored: Any, prefix: tuple[Any, ...] = ()) -> list[str]:
  """Returns human-readable descriptions of leaves missing, unmaterialized, or wrong-shaped."""
  if isinstance(expected, Mapping):
    if not isinstance(restored, Mapping):
      return [f"'{'/'.join(str(p) for p in prefix)}': expected mapping, got {type(restored).__name__}"]
    problems: list[str] = []
    for key, exp_val in expected.items():
      path = prefix + (key,)
      if key not in restored:
        problems.append(f"'{'/'.join(str(p) for p in path)}': missing from checkpoint")
      else:
        problems.extend(_find_missing_or_mismatched(exp_val, restored[key], path))
    return problems
  if isinstance(expected, jax.ShapeDtypeStruct):
    # Orbax restores a previously masked optimizer moment as None, not an abstract leaf.
    if restored is None or isinstance(restored, jax.ShapeDtypeStruct):
      return [f"'{'/'.join(str(p) for p in prefix)}': missing from checkpoint"]
    if isinstance(restored, jax.Array) and restored.shape != expected.shape:
      return [f"'{'/'.join(str(p) for p in prefix)}': shape mismatch (expected {expected.shape}, got {restored.shape})"]
  return []


def _strip_unmaterialized_leaves(tree: Any) -> Any:
  """Drops unmaterialized `ShapeDtypeStruct` entries from a restored `nnx_aux` mapping."""
  if isinstance(tree, Mapping):
    out = {}
    for key, value in tree.items():
      cleaned = _strip_unmaterialized_leaves(value)
      if cleaned is None:
        continue
      out[key] = cleaned
    return out or None
  if isinstance(tree, jax.ShapeDtypeStruct):
    return None
  return tree


def _match_nnx_state_layout(state: nnx.State, meta: Any) -> nnx.State:
  """Renames unscanned decoder layer keys on an `nnx.State` to match `meta` when needed."""
  if not isinstance(meta, Mapping):
    return state
  matched = train_state_nnx.match_checkpoint_layer_names(state, meta)
  return matched if isinstance(matched, nnx.State) else nnx.State(matched)


def _restore_nnx_state_layout(restored: Any, reference: nnx.State) -> Any:
  """Renames restored unscanned decoder layer keys back to match `reference` when needed."""
  aligned = train_state_nnx.from_legacy_layer_names(restored, reference)
  if aligned is restored:
    return restored
  # Rebuild against fresh `reference` containers so nested `State` vs. `dict` nodes match
  # `reference` identically for downstream `jax.tree.map` and `nnx.update`.
  rebuilt = jax.tree.map(lambda x: x, reference)
  pure = nnx.to_pure_dict(aligned if isinstance(aligned, nnx.State) else nnx.State(aligned))
  nnx.replace_by_pure_dict(rebuilt, pure)
  return rebuilt


class CheckpointManager:
  """Shared Orbax `training.Checkpointer` wrapper supporting `"train_state"` and `"nnx"` formats.

  Only one format is written per run:
    * `"train_state"`: writes `{"items": train_state_nnx.to_checkpoint_dict_for_save(...)}`
      (plus `"iter"` when a non-placeholder Grain `data_iterator` is supplied), compatible with
      `train.py` (`common/checkpointing.py`) and older unmodified binaries via canonical
      `decoder/layers_<i>` keys for unscanned layers.
    * `"nnx"`: writes `{"model_params": ..., "optimizer_state": ...}` (no dataloader cursor).

  On restore, peeks `checkpointables_metadata(step)` before reading array shards to
  auto-detect `"items"` vs. `"model_params"`, allows weights-only restores when
  `optimizer is None` or `allow_weights_only=True`, translates all three unscanned decoder
  layer shapes across `params`, `opt_state`, and `nnx_aux`, and restores `"iter"` if present.
  """

  def __init__(
      self,
      checkpoint_dir: str,
      config: pyconfig.HyperParameters,
      multiprocessing_options: ocp.options.MultiprocessingOptions | None = None,
      *,
      checkpoint_format: CheckpointFormat = "nnx",
  ) -> None:
    """Initializes the CheckpointManager.

    Args:
      checkpoint_dir: Root directory for saving checkpoints. Empty disables checkpointing.
      config: The training configuration.
      multiprocessing_options: Optional Orbax multiprocessing options (e.g. `active_processes`).
      checkpoint_format: On-disk save format (`"train_state"` or `"nnx"`). Restore always
        auto-detects the checkpoint's format from metadata.

    Raises:
      ValueError: If `checkpoint_format` is unsupported, if Pathways/colocated workers target
        node-local storage, if Pathways persistence is combined with OCDBT/Zarr3, or if
        `multiprocessing_options.active_processes` is invalid.
      PathwaysCheckpointingUnavailableError: If Pathways persistence or colocated Python
        checkpointing is requested but its array handler is unavailable.
    """
    if checkpoint_format not in _VALID_CHECKPOINT_FORMATS:
      raise ValueError(
          f"Unsupported checkpoint_format={checkpoint_format!r}; expected one of {_VALID_CHECKPOINT_FORMATS}."
      )
    self._checkpoint_format: CheckpointFormat = checkpoint_format
    self._checkpoint_manager: ocp.training.Checkpointer | None = None
    self._use_async = bool(config.async_checkpointing)
    self._in_flight_step: int | None = None
    # Non-Param leaves pinned until the in-flight async save finishes so fwd_bwd replacements
    # do not stall DeleteRefs.
    self._in_flight_non_param_refs: list[Any] = []
    # Each save waits for the preceding one, so only one Orbax response needs joining.
    self._pending_async_response: ocp.AsyncResponse[bool] | None = None
    self._uses_colocated_python = False
    if not checkpoint_dir:
      return

    colocated_python = bool(config.colocated_python_checkpointing)
    self._uses_colocated_python = colocated_python
    if colocated_python and config.checkpoint_storage_device_host_concurrent_gb is not None:
      if self._use_async:
        logging.warning(
            "colocated_python_checkpointing with checkpoint_storage_device_host_concurrent_gb=%s "
            "saves synchronously; async_checkpointing is ignored.",
            config.checkpoint_storage_device_host_concurrent_gb,
        )
      self._use_async = False

    # Colocated Python takes precedence over Pathways persistence when both are requested.
    enable_pathways_persistence = _pathways_persistence_requested() and not colocated_python
    if enable_pathways_persistence and (config.checkpoint_storage_use_ocdbt or config.checkpoint_storage_use_zarr3):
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
        async_checkpointing_timeout_secs=config.async_checkpointing_timeout_secs,
        colocated_python_checkpointing=colocated_python,
        enable_pathways_persistence=enable_pathways_persistence,
        partial_load=True,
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

    # `items` needs partial loads for weights-only and optional aux state. Raw NNX checkpoints
    # must match each requested tree exactly, including any extra layers or optimizer slots.
    self._nnx_context = ocp.Context(context)
    self._nnx_context.pytree.loading.partial_load = False
    self._checkpoint_manager = ocp.training.Checkpointer(
        checkpoint_dir,
        context=context,
        save_decision_policy=checkpoint_context.build_save_decision_policy(
            save_interval_steps=config.checkpoint_period,
            enable_autocheckpoint=True,
            save_checkpoint_on_start=bool(config.save_checkpoint_on_start),
        ),
        preservation_policy=checkpoint_context.build_preservation_policy(
            max_to_keep=config.max_num_checkpoints_to_keep,
        ),
    )

  @property
  def checkpointer(self) -> ocp.training.Checkpointer | None:
    """Returns the underlying Orbax v1 `Checkpointer`, or `None` when disabled."""
    return self._checkpoint_manager

  @property
  def checkpoint_format(self) -> CheckpointFormat:
    """Returns the configured save format (`"train_state"` or `"nnx"`)."""
    return self._checkpoint_format

  def get_latest_step(self) -> int | None:
    """Returns the latest checkpoint step."""
    if self._checkpoint_manager is None:
      return None
    latest = self._checkpoint_manager.latest
    return latest.step if latest is not None else None

  def wait_until_finished(self) -> None:
    """Waits for any ongoing async checkpoint save, reaping its response thread."""
    if self._checkpoint_manager is None:
      return
    response = self._pending_async_response
    try:
      self._checkpoint_manager.wait()
    except Exception as e:
      # Join the response thread without masking the original wait failure.
      if response is not None:
        try:
          response.result()
        except Exception as secondary:  # pylint: disable=broad-exception-caught
          logging.info("Ignoring secondary async response error: %s", secondary)
      _log_async_failure(self._in_flight_step, e)
      raise
    else:
      if response is not None:
        try:
          response.result()
        except Exception as e:
          _log_async_failure(self._in_flight_step, e)
          raise
    finally:
      self._pending_async_response = None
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
      *,
      data_iterator: Any = None,
      expansion_factor_real_data: float = -1.0,
  ) -> bool:
    """Saves the model, optional optimizer, and optional Grain iterator at `step`.

    Args:
      step: The step index to save.
      checkpoint_state: Container holding `model` and optional `optimizer`.
      custom_metadata: Optional JSON-serializable custom metadata copied before saving.
      force: Save even if the save-decision policy would skip `step`.
      data_iterator: Optional Grain data iterator (or adapter exposing `.unwrap()` around one)
        saved as `"iter"` when `checkpoint_format == "train_state"`. `PlaceHolderDataIterator`
        instances carry no cursor state and are skipped.
      expansion_factor_real_data: Real-data expansion factor forwarded to `grain_utility.for_save`.

    Returns:
      Whether the checkpoint was saved (or, for an async save, started).

    Raises:
      ValueError: If `data_iterator` is passed when `checkpoint_format == "nnx"`.
    """
    if data_iterator is not None and self._checkpoint_format == "nnx":
      raise ValueError("data_iterator checkpointing is only supported with checkpoint_format='train_state'.")
    # Consult the save policy before waiting on any in-flight save or device computation.
    if not self.should_save(step, force=force):
      return False
    assert self._checkpoint_manager is not None
    self.wait_until_finished()
    if any(checkpoint.step == step for checkpoint in self._checkpoint_manager.checkpoints):
      logging.info("Checkpoint already saved at step %d, skipping save.", step)
      return False

    model_state = nnx.state(checkpoint_state.model)
    if self._checkpoint_format == "train_state":
      train_state = train_state_nnx.TrainStateNNX(checkpoint_state.model, checkpoint_state.optimizer)
      items = train_state_nnx.to_checkpoint_dict_for_save(nnx.state(train_state))
      jax.block_until_ready(items)
      checkpointables: dict[str, Any] = {"items": items}
      if data_iterator is not None:
        raw_iterator = _unwrap_data_iterator(data_iterator)
        if not _is_placeholder_iterator(raw_iterator):
          checkpointables["iter"] = grain_utility.for_save(raw_iterator, expansion_factor_real_data)
    else:
      jax.block_until_ready(model_state)
      checkpointables = {"model_params": model_state}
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
        self._pending_async_response = response
        _, non_params = nnx.split_state(model_state, nnx.Param, ...)
        non_param_refs = jax.tree.leaves(non_params)
        if non_param_refs:
          # Bind a per-save list so a late completion callback cannot clear a subsequent save's refs.
          self._in_flight_non_param_refs = non_param_refs
          response.on_complete(lambda _saved, refs=non_param_refs: refs.clear())
      return saved

    return self._checkpoint_manager.save_checkpointables(
        step, checkpointables, custom_metadata=custom_metadata_payload, force=True
    )

  def _load_or_raise(self, step: int, abstract_checkpointables: dict[str, Any]) -> dict[str, Any]:
    """Loads `abstract_checkpointables` for `step`, wrapping errors in `CheckpointRestoreError`."""
    assert self._checkpoint_manager is not None
    try:
      return self._checkpoint_manager.load_checkpointables(step, abstract_checkpointables)
    except Exception as e:
      raise CheckpointRestoreError(
          f"Checkpoint at step {step} exists but could not be restored; refusing to silently start a "
          f"fresh run over it. {type(e).__name__}: {e}"
      ) from e

  def _resolve_restore_optimizer(
      self,
      step: int,
      checkpoint_state: CheckpointState,
      has_optimizer_state: bool,
      allow_weights_only: bool,
  ) -> bool:
    """Decides whether to restore optimizer state or fail when absent on disk."""
    if checkpoint_state.optimizer is None:
      return False
    if has_optimizer_state:
      return True
    if allow_weights_only:
      logging.warning("Checkpoint at step %d has no optimizer state; restoring weights only.", step)
      return False
    raise CheckpointRestoreError(
        f"Checkpoint at step {step} has no optimizer state; restore it with optimizer=None or "
        "allow_weights_only=True, or resume from a step that has the optimizer state."
    )

  def _restore_train_state(
      self,
      step: int,
      checkpoint_state: CheckpointState,
      saved_checkpointables: Mapping[str, Any],
      *,
      data_iterator: Any,
      expansion_factor_real_data: float,
      allow_weights_only: bool,
  ) -> None:
    """Restores an `items` (+ optional `iter`) checkpoint into `checkpoint_state`."""
    assert self._checkpoint_manager is not None
    items_meta = saved_checkpointables["items"]
    # Constant-rate SGD only stores `step`. Params-only exports can also include `step`,
    # so it is sufficient only if this optimizer has no slots to restore.
    has_optimizer = isinstance(items_meta, Mapping) and (
        bool(items_meta.get("opt_state"))
        or (
            "step" in items_meta
            and checkpoint_state.optimizer is not None
            and "opt_state" not in nnx.state(checkpoint_state.optimizer)
        )
    )
    restore_optimizer = self._resolve_restore_optimizer(step, checkpoint_state, has_optimizer, allow_weights_only)

    target_ts = train_state_nnx.TrainStateNNX(
        checkpoint_state.model, checkpoint_state.optimizer if restore_optimizer else None
    )
    full_state = nnx.state(target_ts)
    linen_state, aux_state, _ = train_state_nnx.split_for_checkpoint(full_state)

    abstract_model = jax.tree.map(_to_abstract_leaf, full_state["model"])
    abstract_parts: dict[str, Any] = {"model": abstract_model}
    if restore_optimizer:
      abstract_parts["optimizer"] = jax.tree.map(
          lambda leaf: _to_abstract_leaf(leaf, device_for_pinned_host=not self._uses_colocated_python),
          full_state["optimizer"],
      )
    abstract_state = nnx.State(abstract_parts)
    # Keep immutable ShapeDtypeStruct shardings separate because `replace_by_pure_dict` mutates
    # `linen_state` and `aux_state` leaves in place.
    abstract_linen, abstract_aux, _ = train_state_nnx.split_for_checkpoint(abstract_state)
    items_target = train_state_nnx.to_checkpoint_dict(abstract_state)
    if "nnx_aux" in items_target and (not isinstance(items_meta, Mapping) or "nnx_aux" not in items_meta):
      del items_target["nnx_aux"]

    # Record expected leaves before rewriting layer names so we validate against the model's layout.
    expected_unpacked = train_state_nnx.from_linen_checkpoint_dict(items_target)
    if isinstance(items_meta, Mapping):
      items_target = train_state_nnx.match_checkpoint_layer_names(items_target, items_meta)

    abstract_checkpointables: dict[str, Any] = {"items": items_target}
    if data_iterator is not None and "iter" in saved_checkpointables:
      raw_iterator = _unwrap_data_iterator(data_iterator)
      if not _is_placeholder_iterator(raw_iterator):
        abstract_checkpointables["iter"] = grain_utility.for_restore(
            self._checkpoint_manager, step, raw_iterator, expansion_factor_real_data
        )

    restored_bundle = self._load_or_raise(step, abstract_checkpointables)
    restored_items = train_state_nnx.from_legacy_layer_names(restored_bundle["items"], full_state)
    unpacked = train_state_nnx.from_linen_checkpoint_dict(restored_items)

    problems = _find_missing_or_mismatched(expected_unpacked.get("model", {}), unpacked.get("model", {}), ("model",))
    if restore_optimizer:
      problems.extend(
          _find_missing_or_mismatched(
              expected_unpacked.get("optimizer", {}), unpacked.get("optimizer", {}), ("optimizer",)
          )
      )
    if problems:
      details = "; ".join(problems[:20])
      raise CheckpointRestoreError(f"Checkpoint at step {step} does not match the model/optimizer: {details}")

    if "model" in unpacked and "model" in linen_state:
      nnx.replace_by_pure_dict(linen_state, {"model": unpacked["model"]})
      restored_model_part = jax.tree.map(_key_on_target_sharding, linen_state["model"], abstract_linen["model"])
      nnx.update(checkpoint_state.model, restored_model_part)

    nnx_aux = restored_items.get("nnx_aux")
    if nnx_aux and "model" in aux_state:
      materialized_aux = _strip_unmaterialized_leaves(nnx_aux)
      if materialized_aux:
        train_state_nnx.apply_checkpoint_aux(aux_state, materialized_aux)
        restored_aux_part = jax.tree.map(_key_on_target_sharding, aux_state["model"], abstract_aux["model"])
        nnx.update(checkpoint_state.model, restored_aux_part)

    if restore_optimizer and "optimizer" in unpacked:
      assert checkpoint_state.optimizer is not None
      nnx.replace_by_pure_dict(linen_state, {"optimizer": unpacked["optimizer"]})
      nnx.update(checkpoint_state.optimizer, linen_state["optimizer"])

  def _restore_nnx(
      self,
      step: int,
      checkpoint_state: CheckpointState,
      saved_checkpointables: Mapping[str, Any],
      *,
      allow_weights_only: bool,
  ) -> None:
    """Restores a `model_params` (+ optional `optimizer_state`) checkpoint into `checkpoint_state`."""
    has_optimizer = "optimizer_state" in saved_checkpointables
    restore_optimizer = self._resolve_restore_optimizer(step, checkpoint_state, has_optimizer, allow_weights_only)

    orig_model_state = nnx.state(checkpoint_state.model)
    model_target = jax.tree.map(_to_abstract_leaf, orig_model_state)
    matched_model_target = _match_nnx_state_layout(model_target, saved_checkpointables["model_params"])
    abstract_checkpointables: dict[str, Any] = {"model_params": matched_model_target}

    orig_opt_state: nnx.State | None = None
    opt_target: nnx.State | None = None
    if restore_optimizer:
      assert checkpoint_state.optimizer is not None
      orig_opt_state = nnx.state(checkpoint_state.optimizer, nnx.optimizer.OptState)
      opt_target = jax.tree.map(
          lambda leaf: _to_abstract_leaf(leaf, device_for_pinned_host=not self._uses_colocated_python),
          orig_opt_state,
      )
      abstract_checkpointables["optimizer_state"] = _match_nnx_state_layout(
          opt_target, saved_checkpointables["optimizer_state"]
      )

    with self._nnx_context:
      restored_items = self._load_or_raise(step, abstract_checkpointables)
    restored_model = _restore_nnx_state_layout(restored_items["model_params"], orig_model_state)
    problems = _find_missing_or_mismatched(
        model_target.to_pure_dict(),
        restored_model.to_pure_dict() if isinstance(restored_model, nnx.State) else restored_model,
        ("model_params",),
    )
    restored_opt = None
    if restore_optimizer:
      assert orig_opt_state is not None and opt_target is not None
      restored_opt = _restore_nnx_state_layout(restored_items["optimizer_state"], orig_opt_state)
      problems.extend(
          _find_missing_or_mismatched(
              opt_target.to_pure_dict(),
              restored_opt.to_pure_dict() if isinstance(restored_opt, nnx.State) else restored_opt,
              ("optimizer_state",),
          )
      )
    if problems:
      details = "; ".join(problems[:20])
      raise CheckpointRestoreError(f"Checkpoint at step {step} does not match the model/optimizer: {details}")

    restored_model = jax.tree.map(_key_on_target_sharding, restored_model, model_target)
    nnx.update(checkpoint_state.model, restored_model)
    if restore_optimizer:
      assert checkpoint_state.optimizer is not None
      nnx.update(checkpoint_state.optimizer, restored_opt)

  def restore_checkpoint(
      self,
      checkpoint_state: CheckpointState,
      step: int | None = None,
      *,
      data_iterator: Any = None,
      expansion_factor_real_data: float = -1.0,
      allow_weights_only: bool = False,
  ) -> tuple[int | None, Any]:
    """Restores a checkpoint into `checkpoint_state` (and optional `data_iterator`) in place.

    Peeks `checkpointables_metadata(step)` before reading array shards to auto-detect
    `"items"` (`"train_state"`) vs. `"model_params"` (`"nnx"`).

    Args:
      checkpoint_state: Container holding `model` and optional `optimizer`, mutated in place.
      step: Optional step index to restore from; defaults to the latest step.
      data_iterator: Optional Grain data iterator (or adapter exposing `.unwrap()` around one).
        Restored in place when `"iter"` is present in a `"train_state"` checkpoint.
      expansion_factor_real_data: Real-data expansion factor forwarded to `grain_utility.for_restore`.
      allow_weights_only: When `True`, restore only model weights if the checkpoint contains no
        optimizer state even when `checkpoint_state.optimizer` is provided.

    Returns:
      `(step, custom_metadata)`, or `(None, None)` when disabled or no checkpoint exists.

    Raises:
      CheckpointRestoreError: If the checkpoint metadata/payload cannot be read, lacks both
        `"items"` and `"model_params"`, has missing/mismatched weights, or lacks optimizer state
        when `checkpoint_state.optimizer is not None` and `allow_weights_only=False`.
    """
    if self._checkpoint_manager is None:
      logging.info("Checkpointing is disabled, skipping restore.")
      return None, None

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
    saved_checkpointables = metadata.metadata or {}

    if "items" in saved_checkpointables:
      self._restore_train_state(
          step,
          checkpoint_state,
          saved_checkpointables,
          data_iterator=data_iterator,
          expansion_factor_real_data=expansion_factor_real_data,
          allow_weights_only=allow_weights_only,
      )
    elif "model_params" in saved_checkpointables:
      self._restore_nnx(
          step,
          checkpoint_state,
          saved_checkpointables,
          allow_weights_only=allow_weights_only,
      )
    else:
      raise CheckpointRestoreError(
          f"Checkpoint at step {step} contains neither 'items' nor 'model_params' "
          f"(found: {sorted(saved_checkpointables)})."
      )

    return step, metadata.custom_metadata

  def close(self) -> None:
    """Closes the checkpoint manager once any in-flight save has finished."""
    if self._checkpoint_manager is None:
      return
    try:
      self.wait_until_finished()
    finally:
      self._checkpoint_manager.close()
