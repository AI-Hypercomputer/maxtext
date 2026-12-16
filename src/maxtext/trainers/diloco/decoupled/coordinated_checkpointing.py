# Copyright 2023-2026 Google LLC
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

"""Coordinated Orbax checkpoints of a Decoupled DiLoCo run: the outer syncer's snapshots and every learner's state.

Each participant saves its own steps, with its own MaxText Orbax `Checkpointer`, under one checkpoint directory:

  <checkpoint_dir>/outer/<S>/items          {"params": {"params": outer params}, "outer_opt_state": trace, "step": S}
  <checkpoint_dir>/outer/<S>/replay_log     the snapshot's logged in-flight fragments, if it has any
  <checkpoint_dir>/learner_<i>/<S>/items    learner i's train state, saved by `checkpointing.save_checkpoint`
  <checkpoint_dir>/learner_<i>/<S>/iter     learner i's Grain iterator

So every directory has one writer and learners never share a file, although in one controller every learner's Grain
iterator file is `process_0-of-1.json`. The snapshot's metadata (`snapshot.CausalSnapshot` without its arrays) and the
learner checkpoint contract's values (`LearnerCheckpointMeta`) live in each step's Orbax custom metadata under
`METADATA_KEY`, committed with the step.

Nothing depends on the mesh shape. `outer/<S>` is a standard MaxText parameter checkpoint: the outer parameters are
reassembled from their fragments into the full Linen-layout tree, independent of `num_diloco_fragments`, so eval,
decode and `load_parameters_path` read it with `checkpointing.load_params_from_path`. The logged fragments are saved as
the fragmenter's flat fragments (parameter-shaped slices), so a restart on another topology replays them in its own
layout. A warm start needs nothing more: every learner of the new run loads `load_parameters_path` in
`setup_train_loop`, and learner 0's startup handshake seeds the outer state from it with a zero outer momentum trace.

A step counts once Orbax finalized it (renamed its temporary directory, or wrote its commit marker on GCS), and a step
is consistent once it is finalized in `outer/` and in the directory of every learner its snapshot did not omit. With
`async_checkpointing`, saves return once their arrays are copied to host memory and finish in the background. Learners
save a step before its snapshot completes, so no participant deletes old steps on its own: the outer checkpointer
deletes, in every directory, the steps older than the newest `max_num_checkpoints_to_keep` consistent steps. The
syncer and learner threads may save and restore concurrently under `orbax_process_lock`. A restarted run calls
`prepare_restart` before any participant saves, then restores every participant from the step it returns.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import contextlib
import dataclasses
import threading
from typing import Any, TypedDict, cast

from etils import epath
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from orbax.checkpoint import v1 as ocp
from orbax.checkpoint.path import step as orbax_step

from maxtext.common import checkpoint_context
from maxtext.common import checkpointing
from maxtext.common import grain_utility
from maxtext.input_pipeline.multihost_dataloading import MultiHostDataLoadIterator
from maxtext.input_pipeline.synthetic_data_processing import SyntheticDataIterator
from maxtext.trainers.diloco.decoupled import snapshot as snapshot_lib
from maxtext.trainers.diloco.decoupled.deferred_message import MaterializedMessage
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, CompositeTimestampDict
from maxtext.trainers.diloco.utils.fragment_transfer import FragmentTransfer, TransferFragment, move_fragment
from maxtext.utils import max_logging
from maxtext.utils import train_utils

METADATA_KEY = "decoupled_diloco"  # This module's entry in a step's Orbax custom metadata.
OUTER_DIRECTORY = "outer"
_REPLAY_LOG = "replay_log"
_STEP_FORMAT = ocp.path.step.standard_name_format()
# Orbax is not thread safe: concurrent calls from several threads, loads included, corrupt or deadlock each other's
# saves even on different checkpointers and directories (orbax-checkpoint 0.12.8). Reentrant, so that a caller holding
# it may still use this module.
_ORBAX_LOCK = threading.RLock()

OuterFragments = Mapping[int, TransferFragment]  # Fragment id -> outer parameters (or trace) of that fragment.
# A learner's data iterator as `setup_train_loop` returns it. Under Grain its position is checkpointed: MaxText's
# iterator, or a bare Grain iterator (an Orbax `StatefulCheckpointable`). Other dataset types checkpoint no position.
DataIterator = MultiHostDataLoadIterator | SyntheticDataIterator | ocp.StatefulCheckpointable | None


@contextlib.contextmanager
def orbax_process_lock() -> Iterator[None]:
  """Holds the process-wide Orbax lock.

  In a process where several threads use Orbax (threaded DiLoCo's syncer and learners), every Orbax call must hold it:
  saves and loads alike, MaxText's included (e.g. `setup_train_loop`'s `load_parameters_path` warm start through
  `checkpointing.load_state_if_possible`). Hold it for the call only, never while waiting for a background save, which
  would stall every other thread's calls. This module takes it itself; an async save releases it after its
  device-to-host copy, so the background writes still overlap.
  """
  with _ORBAX_LOCK:
    yield


def learner_directory_name(learner_id: int) -> str:
  return f"learner_{learner_id}"


def _participant_directories(checkpoint_dir: str, num_learners: int) -> list[epath.Path]:
  """`outer/`, then every learner's directory."""
  root = epath.Path(checkpoint_dir)
  return [root / OUTER_DIRECTORY] + [root / learner_directory_name(i) for i in range(num_learners)]


def _finalized_steps(directory: epath.Path) -> list[int]:
  """Ascending steps that Orbax finalized in `directory`; it never lists an unfinalized (temporary) step directory."""
  if not directory.exists():
    return []
  with orbax_process_lock():
    return sorted(metadata.step for metadata in _STEP_FORMAT.find_all(directory))


def _check_single_controller() -> None:
  # Deleting from several processes would race; threaded DiLoCo runs in one controller anyway.
  if jax.process_count() != 1:
    raise ValueError(f"Coordinated checkpoint cleanup needs a single controller, got {jax.process_count()} processes.")


def _step_metadata(directory: epath.Path, step: int) -> dict[str, Any]:
  """The `METADATA_KEY` entry of a finalized step."""
  path = directory / _STEP_FORMAT.build_name(step)
  with orbax_process_lock():
    custom_metadata = ocp.checkpointables_metadata(path).custom_metadata
  if not custom_metadata or METADATA_KEY not in custom_metadata:  # Orbax reads a step without metadata as empty.
    raise ValueError(
        f"{path} is a finalized checkpoint step without readable Decoupled DiLoCo metadata, e.g. left by an"
        " interrupted deletion; delete it."
    )
  return custom_metadata[METADATA_KEY]


def _delete_steps(directory: epath.Path, steps: list[int], config) -> None:
  """Deletes finalized steps with the deletion options of MaxText's checkpointers (e.g. GCS soft deletion)."""
  for step in steps:
    path = directory / _STEP_FORMAT.build_name(step)
    max_logging.log(f"Decoupled DiLoCo: deleting checkpoint step {path}.")
    context = checkpoint_context.build_context(
        todelete_full_path=config.checkpoint_todelete_full_path, todelete_subdir=config.checkpoint_todelete_subdir
    )
    with orbax_process_lock(), context:
      ocp.delete(path)


class _OuterMetadata(TypedDict):
  """`METADATA_KEY` entry of an `outer/<S>` step: its `CausalSnapshot` without arrays (JSON keys are strings)."""

  num_fragments: int
  syncer_ts: CompositeTimestampDict
  inflight_log: dict[str, list[snapshot_lib.LoggedInflightUpdateDict]]  # Every learner, in consumption order.
  ack_order_keys: dict[str, int]
  failed_learners: list[int]
  unacked_at_flush: list[int]


def _outer_metadata(outer_directory: epath.Path, step: int) -> _OuterMetadata:
  return cast(_OuterMetadata, _step_metadata(outer_directory, step))


def _consistent_steps(checkpoint_dir: str, num_learners: int) -> list[int]:
  """Ascending steps finalized in `outer/` and in every learner's directory but those its snapshot omitted."""
  outer_directory, *learner_directories = _participant_directories(checkpoint_dir, num_learners)
  learner_steps = [set(_finalized_steps(directory)) for directory in learner_directories]
  consistent = []
  for step in _finalized_steps(outer_directory):
    metadata = _outer_metadata(outer_directory, step)
    if len(metadata["inflight_log"]) != num_learners:
      raise ValueError(f"Outer step {step} has {len(metadata['inflight_log'])} learners, expected {num_learners}.")
    omitted = set(metadata["failed_learners"])
    if all(step in steps for i, steps in enumerate(learner_steps) if i not in omitted):
      consistent.append(step)
  return consistent


def discover_consistent_step(checkpoint_dir: str, num_learners: int) -> int | None:
  """The newest consistent step (see the module docstring), or None. Read-only.

  An omitted (failed) learner restores through peer recovery, so its own checkpoint is not needed.

  Raises:
    ValueError: A finalized outer step was saved by a run with another number of learners, or is unreadable.
  """
  consistent = _consistent_steps(checkpoint_dir, num_learners)
  return consistent[-1] if consistent else None


def omitted_learners(checkpoint_dir: str, step: int) -> frozenset[int]:
  """The learners that the snapshot at `step` omitted, which restore through peer recovery, not their own checkpoint.

  Their own directory may still hold `step` (e.g. a learner that failed after saving it but before its ack arrived).
  """
  return frozenset(_outer_metadata(epath.Path(checkpoint_dir) / OUTER_DIRECTORY, step)["failed_learners"])


def snapshot_syncer_timestamp(checkpoint_dir: str, step: int) -> CompositeTimestamp:
  """The exact syncer timestamp of the snapshot at `step`, read from the metadata of `outer/<step>` alone."""
  return CompositeTimestamp.from_dict(_outer_metadata(epath.Path(checkpoint_dir) / OUTER_DIRECTORY, step)["syncer_ts"])


def finalized_learner_steps(checkpoint_dir: str, learner_id: int) -> list[int]:
  """Ascending steps of learner `learner_id` that Orbax finalized."""
  return _finalized_steps(epath.Path(checkpoint_dir) / learner_directory_name(learner_id))


def learner_checkpoint_meta(checkpoint_dir: str, learner_id: int, step: int) -> LearnerCheckpointMeta:
  """The `LearnerCheckpointMeta` of learner `learner_id`'s checkpoint at `step`, read without its train state."""
  directory = epath.Path(checkpoint_dir) / learner_directory_name(learner_id)
  return LearnerCheckpointMeta.from_dict(cast(LearnerCheckpointMetaDict, _step_metadata(directory, step)))


def clean_up_incomplete_steps(checkpoint_dir: str, num_learners: int) -> list[epath.Path]:
  """Deletes every participant's unfinalized step directories, which interrupted saves leave behind; returns them.

  Uses Orbax's own test for an unfinalized step (a temporary directory name, or no commit marker on GCS), so it never
  deletes a finalized step. Call it only while no participant is saving.
  """
  _check_single_controller()
  deleted = []
  for directory in _participant_directories(checkpoint_dir, num_learners):
    with orbax_process_lock():
      temporary_paths = [temporary.get() for temporary in orbax_step.all_temporary_paths(directory)]
    for path in temporary_paths:
      max_logging.log(f"Decoupled DiLoCo: deleting the unfinalized checkpoint step {path}.")
      path.rmtree()
      deleted.append(path)
  return deleted


def prepare_restart(checkpoint_dir: str, num_learners: int, config) -> int | None:
  """Readies `checkpoint_dir` for a (re)started run and returns the step to restore from, or None to start fresh.

  Call it once, before creating the participants' checkpointers. It deletes unfinalized step directories
  (`clean_up_incomplete_steps`) and the learner steps above the newest consistent step (`discover_consistent_step`),
  which no outer step can make consistent and which the resumed run saves again (Orbax refuses while they exist).

  Raises:
    RuntimeError: Some finalized outer step is newer than every consistent step, e.g. a learner crashed before its
      checkpoint was finalized. Nothing is deleted then: those steps may only be resumed through peer recovery.
  """
  clean_up_incomplete_steps(checkpoint_dir, num_learners)
  consistent = _consistent_steps(checkpoint_dir, num_learners)
  restore_step = consistent[-1] if consistent else None
  outer_directory, *learner_directories = _participant_directories(checkpoint_dir, num_learners)
  stranded = [step for step in _finalized_steps(outer_directory) if restore_step is None or step > restore_step]
  if stranded:
    newest = "no step is consistent" if restore_step is None else f"the newest consistent step is {restore_step}"
    raise RuntimeError(
        f"Outer steps {stranded} in {outer_directory} are finalized, but a learner their snapshot did not omit has no"
        f" finalized checkpoint for them, and {newest}. Nothing was deleted: delete those outer steps to resume from"
        f" {'scratch' if restore_step is None else f'step {restore_step}'}."
    )
  # No outer step is above `restore_step`, so every learner step above it is the learner's alone.
  for directory in learner_directories:
    _delete_steps(directory, [s for s in _finalized_steps(directory) if restore_step is None or s > restore_step], config)
  return restore_step


def _create_checkpointer(config, directory: epath.Path) -> ocp.training.Checkpointer:
  """MaxText's Orbax v1 `Checkpointer` in `directory`, with the storage options of `config`."""
  if config.enable_emergency_checkpoint or config.enable_multi_tier_checkpointing:
    raise ValueError("Decoupled DiLoCo checkpoints need the Orbax v1 Checkpointer, not emergency checkpointing.")
  # Every save passes `force`, so the save interval does not matter; the mesh is only read by emergency checkpointing.
  # Every step is kept: `OuterSyncerCheckpointer` deletes old steps of all participants together.
  updates = {"checkpoint_dir": str(directory), "enable_checkpointing": True, "max_num_checkpoints_to_keep": None}
  return train_utils.create_checkpoint_manager(config.replace(**updates), mesh=None, init_state_fn=None)


class _ParticipantCheckpointer:
  """One participant's Orbax `Checkpointer`, used by one thread at a time.

  `close` it, or use it as a context manager, to finish pending saves.
  """

  def __init__(self, config, directory: epath.Path):
    self.directory = directory
    with orbax_process_lock():
      self._manager = _create_checkpointer(config, directory)

  def wait_until_finished(self) -> None:
    """Blocks until every pending save is finalized; raises the error of a failed background save."""
    checkpointing.wait_until_finished(self._manager)

  def close(self) -> None:
    try:
      self.wait_until_finished()  # Outside the lock, which other threads' calls need meanwhile.
    finally:
      with orbax_process_lock():
        self._manager.close()

  def __enter__(self):
    return self

  def __exit__(self, *exc_info) -> None:
    self.close()


class LearnerCheckpointMetaDict(TypedDict):
  """JSON form of `LearnerCheckpointMeta`."""

  timestamp: CompositeTimestampDict
  syncer_seen_learner_step: int
  last_sent_order_key: int
  local_step: int


@dataclasses.dataclass(frozen=True)
class LearnerCheckpointMeta:
  """What a learner's checkpoint at step S stores besides its train state (see the contract in `snapshot`).

  Attributes:
    timestamp: The learner's timestamp after applying the syncer updates through S, before applying any later one.
    syncer_seen_learner_step: The newest step of this learner that the syncer had merged, as of the same updates.
    last_sent_order_key: Order key of the last envelope sent before the checkpoint (`UNINITIALIZED_STEP` if none).
    local_step: Train steps completed, i.e. the step the restored learner runs next.
  """

  timestamp: CompositeTimestamp
  syncer_seen_learner_step: int
  last_sent_order_key: int
  local_step: int

  def to_dict(self) -> LearnerCheckpointMetaDict:
    return {
        "timestamp": self.timestamp.to_dict(),
        "syncer_seen_learner_step": int(self.syncer_seen_learner_step),
        "last_sent_order_key": int(self.last_sent_order_key),
        "local_step": int(self.local_step),
    }

  @classmethod
  def from_dict(cls, data: LearnerCheckpointMetaDict) -> LearnerCheckpointMeta:
    return cls(
        timestamp=CompositeTimestamp.from_dict(data["timestamp"]),
        syncer_seen_learner_step=int(data["syncer_seen_learner_step"]),
        last_sent_order_key=int(data["last_sent_order_key"]),
        local_step=int(data["local_step"]),
    )


class LearnerCheckpointer(_ParticipantCheckpointer):
  """Saves and restores one learner's train state, Grain iterator and `LearnerCheckpointMeta` in `learner_<i>/`.

  Goes through MaxText's train-state checkpoint path (`checkpointing.save_checkpoint`, `load_state_if_possible`), so
  the items have the layout of a single-slice MaxText checkpoint.

  Args:
    checkpoint_dir: Root directory of the coordinated checkpoint.
    learner_id: The learner.
    config: The learner's config (`threaded_diloco.make_learner_config`); its own checkpointing stays disabled.
  """

  def __init__(self, checkpoint_dir: str, learner_id: int, config):
    if config.enable_diloco:
      raise ValueError("LearnerCheckpointer needs a learner's config (make_learner_config), not the DiLoCo run's.")
    super().__init__(config, epath.Path(checkpoint_dir) / learner_directory_name(learner_id))
    self._config = config

  def save(self, step: int, state: nnx.State, data_iterator: DataIterator, meta: LearnerCheckpointMeta) -> None:
    """Saves `state`, and the position of a Grain `data_iterator`, at `step`.

    Raises:
      FileExistsError: `step` is already saved, e.g. by an abandoned run that `prepare_restart` did not clean up.
    """
    # Waited for outside the lock, which other threads' saves need meanwhile: this checkpointer's previous save (which
    # Orbax would otherwise wait for under the lock) and the learner's dispatched steps. The lock covers the copy only.
    self.wait_until_finished()
    jax.block_until_ready(state)
    with orbax_process_lock():
      saved = checkpointing.save_checkpoint(
          self._manager,
          step,
          state,
          config=self._config,
          data_iterator=data_iterator,
          force=True,
          custom_metadata={METADATA_KEY: meta.to_dict()},
      )
    if not saved:  # `save_checkpoint` only logs a step that already exists.
      raise FileExistsError(f"Learner checkpoint {self.directory / _STEP_FORMAT.build_name(step)} already exists.")

  def restore(
      self, step: int, abstract_state: nnx.State, data_iterator: DataIterator
  ) -> tuple[nnx.State, LearnerCheckpointMeta]:
    """Returns the train state and meta saved at `step`, and moves a Grain `data_iterator` to its saved position."""
    with orbax_process_lock():
      restored, _ = checkpointing.load_state_if_possible(
          self._manager,
          data_iterator,
          load_parameters_from_path="",
          load_full_state_from_path="",
          checkpoint_storage_concurrent_gb=self._config.checkpoint_storage_concurrent_gb,
          abstract_unboxed_pre_state=abstract_state,
          dataset_type=self._config.dataset_type,
          step=step,
          expansion_factor_real_data=self._config.expansion_factor_real_data,
          maxtext_config=self._config,
      )
    meta = cast(LearnerCheckpointMetaDict, _step_metadata(self.directory, step))
    return restored["items"], LearnerCheckpointMeta.from_dict(meta)

  def restore_data_iterator(self, step: int, data_iterator: DataIterator) -> bool:
    """Moves a Grain `data_iterator` to its position saved at `step`, without reading the train state.

    E.g. for a learner that resumes from a peer's state rather than its own, but keeps its own data shard.

    Returns:
      Whether a position was restored: False unless the data is Grain's and the step saved its iterator.
    """
    if self._config.dataset_type != "grain" or not (self.directory / str(step) / "iter").exists():
      return False
    with orbax_process_lock():
      checkpointable = grain_utility.for_restore(
          self._manager, step, data_iterator, self._config.expansion_factor_real_data
      )
      self._manager.load_checkpointables(step, {"iter": checkpointable})
    return True


@dataclasses.dataclass(frozen=True)
class RestoredOuterState:
  """The syncer's state at step `s_ckpt`, read back from `outer/<s_ckpt>`; its fragments are on the checkpointer's mesh.

  The logged payloads are `MaterializedMessage`s that whoever injects them owns (`replay_schedule`).
  """

  s_ckpt: int
  syncer_ts: CompositeTimestamp  # Exact: it drives the token and step budgets.
  outer_params: dict[int, TransferFragment]
  outer_trace: dict[int, TransferFragment]
  inflight_log: Mapping[int, tuple[snapshot_lib.LoggedInflightUpdate[MaterializedMessage], ...]]  # Every learner.
  ack_order_keys: Mapping[int, int]
  failed_learners: frozenset[int]  # Restore these through peer recovery, not from their own checkpoints.
  unacked_at_flush: frozenset[int]

  def replay_schedule(
      self, learner_id: int, last_sent_order_key: int
  ) -> list[snapshot_lib.ReplayItem[MaterializedMessage]]:
    """`snapshot.replay_schedule` of a learner restored from its own checkpoint (see there for the injection rules).

    Args:
      learner_id: A learner the snapshot did not omit.
      last_sent_order_key: `LearnerCheckpointMeta.last_sent_order_key` of its checkpoint at `s_ckpt`.
    """
    if learner_id in self.failed_learners:
      raise ValueError(f"Learner {learner_id} was omitted from snapshot {self.s_ckpt}: restore it through peer recovery.")
    ack_order_key = None if learner_id in self.unacked_at_flush else self.ack_order_keys[learner_id]
    return snapshot_lib.replay_schedule(
        self.s_ckpt, learner_id, self.inflight_log[learner_id], ack_order_key, last_sent_order_key
    )


class OuterSyncerCheckpointer(_ParticipantCheckpointer):
  """Saves the syncer's `CausalSnapshot`s to `outer/`, restores them, and deletes every participant's old steps.

  The outer parameters and trace are transfer fragments on the syncer's CPU devices. A `FragmentTransfer` with the
  learners' layout, on `mesh`, writes them into one full parameter tree for saving, and extracts them again on restore.

  Args:
    checkpoint_dir: Root directory of the coordinated checkpoint.
    num_learners: Number of learners of the run.
    config: The run's config: checkpoint storage options, and `max_num_checkpoints_to_keep` consistent steps to keep
      (None keeps every step).
    transfer: A learner's `FragmentTransfer`; its fragmenter is reused and its layout is checked.
    params: That learner's parameters (concrete, or abstract with NamedShardings); only their structure, shapes, dtypes
      and PartitionSpecs are read. The outer trace has the same tree and dtypes.
    mesh: The syncer's CPU devices that hold the outer state, with the learner mesh's axis names and shape.
  """

  def __init__(
      self, checkpoint_dir: str, num_learners: int, config, transfer: FragmentTransfer, params: nnx.State, mesh: Mesh
  ):
    leaves, self._treedef = jax.tree.flatten(params)
    self._abstract_leaves = [
        jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=NamedSharding(mesh, x.sharding.spec)) for x in leaves
    ]
    self._mesh = mesh
    # alpha = 0: `apply` overwrites a fragment rather than interpolating with the tree's current value.
    self._transfer = FragmentTransfer(transfer.manipulator, self._abstract())
    if not self._transfer.same_layout_as(transfer):
      raise ValueError("Fragments on the syncer mesh would not have the learners' transfer layout.")
    if config.max_num_checkpoints_to_keep is not None and config.max_num_checkpoints_to_keep < 1:
      raise ValueError(f"max_num_checkpoints_to_keep must be None or >= 1, got {config.max_num_checkpoints_to_keep}.")
    self._checkpoint_dir = checkpoint_dir
    self._num_learners = num_learners
    self._config = config
    super().__init__(config, epath.Path(checkpoint_dir) / OUTER_DIRECTORY)  # Last: nothing to close if a check fails.

  def _abstract(self) -> nnx.State:
    """A new abstract parameter tree on `mesh` (`nnx.replace_by_pure_dict` fills it in place)."""
    return jax.tree.unflatten(self._treedef, self._abstract_leaves)

  def _layout(self, fragment_id: int):
    """Sorted entries of a fragment; fragment 0 and the layer fragments have different entries."""
    return self._transfer.layouts[1 if fragment_id > 0 else 0]

  def _assemble(self, fragments: OuterFragments) -> nnx.State:
    """The full parameter tree on `mesh`, written from every fragment (`FragmentTransfer.apply` checks their layout)."""
    num_fragments = self._transfer.num_fragments
    if sorted(fragments) != list(range(num_fragments)):
      raise ValueError(f"The outer state needs fragments 0..{num_fragments - 1}, got {sorted(fragments)}.")
    # Not jitted: a jitted `zeros` has no input to take its sharding from. The fragments cover every element once.
    tree = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype, device=a.sharding), self._abstract())
    with jax.set_mesh(self._mesh):  # The transfer's jits reject another context mesh.
      for f in range(num_fragments):
        tree = self._transfer.apply(tree, f, move_fragment(fragments[f], self._mesh))  # Donates `tree` only.
    return tree

  def _fragments(self, pure_tree: dict[str, Any]) -> dict[int, TransferFragment]:
    """Every fragment, on `mesh`, of a restored parameter tree in pure-dict form."""
    tree = self._abstract()
    nnx.replace_by_pure_dict(tree, pure_tree)
    with jax.set_mesh(self._mesh):
      return {f: self._transfer.extract(tree, f) for f in range(self._transfer.num_fragments)}

  def _flat_payload(self, update: snapshot_lib.LoggedInflightUpdate[TransferFragment]) -> list[jax.Array]:
    """A logged fragment as its flat fragment's entries, in layout order: unlike its 1-D order, mesh independent."""
    # Payloads should be copies already on the syncer's devices, which a learner failing later cannot take down.
    with jax.set_mesh(self._mesh):
      flat = self._transfer.to_flat_fragment(update.fragment_id, move_fragment(update.payload, self._mesh))
    return [flat[leaf.key] for leaf in self._layout(update.fragment_id)]

  def _collect_garbage(self) -> None:
    """Deletes, in every directory, the steps older than the newest `max_num_checkpoints_to_keep` consistent steps."""
    keep = self._config.max_num_checkpoints_to_keep
    if keep is None:
      return
    consistent = _consistent_steps(self._checkpoint_dir, self._num_learners)
    if len(consistent) <= keep:
      return
    oldest_kept = consistent[-keep]
    for directory in _participant_directories(self._checkpoint_dir, self._num_learners):  # Outer steps first.
      _delete_steps(directory, [step for step in _finalized_steps(directory) if step < oldest_kept], self._config)

  def save(self, snap: snapshot_lib.CausalSnapshot[TransferFragment, OuterFragments]) -> None:
    """Saves `snap` to `outer/<s_ckpt>`, then releases it, even if the save fails.

    First waits for the previous outer save, then deletes the steps no longer kept. With `async_checkpointing` it
    returns once the arrays are copied to host memory; the step counts once finalized.

    A learner still pending at the end of training (`unacked_at_flush`) whose checkpoint at `s_ckpt` is not finalized
    yet is saved as omitted, its log dropped: the same cut as that learner failing at `s_ckpt`. So save flushed
    snapshots once the learners' final saves are finalized.

    Raises:
      FileExistsError: The step is already saved.
      ValueError: A fragment does not have the learners' transfer layout.
    """
    try:
      self.wait_until_finished()  # Outside the lock (see `LearnerCheckpointer.save`).
      self._collect_garbage()
      root = epath.Path(self._checkpoint_dir)
      downgraded = {
          i for i in snap.unacked_at_flush if snap.s_ckpt not in _finalized_steps(root / learner_directory_name(i))
      }
      inflight_log = {i: () if i in downgraded else updates for i, updates in snap.inflight_log.items()}
      replay_log = {
          str(i): [self._flat_payload(update) for update in updates] for i, updates in inflight_log.items() if updates
      }
      checkpointables = {
          "items": {
              "params": {"params": nnx.to_pure_dict(self._assemble(snap.outer_params))},
              "outer_opt_state": nnx.to_pure_dict(self._assemble(snap.outer_trace)),
              "step": snap.s_ckpt,
          }
      }
      if replay_log:
        checkpointables[_REPLAY_LOG] = replay_log
      metadata: _OuterMetadata = {
          "num_fragments": self._transfer.num_fragments,
          "syncer_ts": snap.syncer_ts.to_dict(),
          "inflight_log": {str(i): [u.to_dict() for u in updates] for i, updates in inflight_log.items()},
          "ack_order_keys": {str(i): int(key) for i, key in snap.ack_order_keys.items()},
          "failed_learners": sorted(snap.failed_learners | downgraded),
          "unacked_at_flush": sorted(snap.unacked_at_flush - downgraded),
      }
      max_logging.log(
          f"Decoupled DiLoCo: saving outer step {snap.s_ckpt} with replay counts"
          f" {[len(inflight_log[i]) for i in sorted(inflight_log)]}, omitting {metadata['failed_learners']}."
      )
      save = self._manager.save_checkpointables_async if self._manager.use_async else self._manager.save_checkpointables
      jax.block_until_ready(checkpointables)  # Assembled before taking the lock, which then covers the copy only.
      with orbax_process_lock():
        save(snap.s_ckpt, checkpointables, force=True, custom_metadata={METADATA_KEY: metadata})
    finally:
      snap.release()

  def close(self) -> None:
    """Finishes the pending save, deletes the steps no longer kept, and releases the checkpointer."""
    try:
      self.wait_until_finished()
      self._collect_garbage()
    finally:
      super().close()

  def restore(self, step: int) -> RestoredOuterState:
    """Reads `outer/<step>` back: its fragments on `mesh`, the exact syncer timestamp and the replay log.

    Raises:
      ValueError: The step was saved with another number of fragments (its log and timestamps are per fragment).
    """
    metadata = _outer_metadata(self.directory, step)
    if metadata["num_fragments"] != self._transfer.num_fragments:
      raise ValueError(
          f"Outer step {step} has {metadata['num_fragments']} fragments, not {self._transfer.num_fragments}."
      )
    pure = nnx.to_pure_dict(self._abstract())
    with orbax_process_lock():
      items = self._manager.load_checkpointables(
          step, {"items": {"params": {"params": pure}, "outer_opt_state": pure, "step": 0}}
      )["items"]
    outer_params = self._fragments(items["params"]["params"])
    return RestoredOuterState(
        s_ckpt=step,
        syncer_ts=CompositeTimestamp.from_dict(metadata["syncer_ts"]),
        outer_params=outer_params,
        outer_trace=self._fragments(items["outer_opt_state"]),
        inflight_log=self._load_replay_log(step, metadata["inflight_log"], outer_params),
        ack_order_keys={int(i): int(key) for i, key in metadata["ack_order_keys"].items()},
        failed_learners=frozenset(metadata["failed_learners"]),
        unacked_at_flush=frozenset(metadata["unacked_at_flush"]),
    )

  def _load_replay_log(
      self,
      step: int,
      entries: dict[str, list[snapshot_lib.LoggedInflightUpdateDict]],
      outer_params: dict[int, TransferFragment],
  ) -> dict[int, tuple[snapshot_lib.LoggedInflightUpdate[MaterializedMessage], ...]]:
    """Every learner's logged updates, with their payloads loaded onto `mesh` in this run's transfer layout."""

    def abstract_payload(fragment_id: int) -> list[jax.ShapeDtypeStruct]:
      dtypes = outer_params[fragment_id]  # A logged fragment has the dtypes of the outer one.
      return [
          jax.ShapeDtypeStruct(
              leaf.shape,
              dtypes[leaf.key].dtype,
              sharding=NamedSharding(self._mesh, PartitionSpec() if leaf.spec is None else leaf.spec),
          )
          for leaf in self._layout(fragment_id)
      ]

    def message(fragment_id: int, arrays: list[jax.Array]) -> MaterializedMessage:
      flat = {leaf.key: array for leaf, array in zip(self._layout(fragment_id), arrays, strict=True)}
      with jax.set_mesh(self._mesh):
        return MaterializedMessage(fragment_id, self._transfer.from_flat_fragment(fragment_id, flat))

    abstract_log = {
        i: [abstract_payload(entry["fragment_id"]) for entry in learner_entries]
        for i, learner_entries in entries.items()
        if learner_entries
    }
    payloads = {}
    if abstract_log:
      with orbax_process_lock():
        payloads = self._manager.load_checkpointables(step, {_REPLAY_LOG: abstract_log})[_REPLAY_LOG]
    return {
        int(i): tuple(
            snapshot_lib.LoggedInflightUpdate.from_dict(entry, message(entry["fragment_id"], arrays))
            for entry, arrays in zip(learner_entries, payloads[i] if learner_entries else [], strict=True)
        )
        for i, learner_entries in entries.items()
    }
