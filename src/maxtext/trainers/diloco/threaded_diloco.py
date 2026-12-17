# Copyright 2023-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Threaded (non-SPMD) streaming DiLoCo.

One Python thread per learner drives that learner's slice of the `diloco` mesh axis with the regular MaxText train
step, and a syncer runs the outer optimizer on devices of its own (see below). Every `steps_between_syncs`
steps each learner hands the syncer its parameters for one fragment; tau (`num_communication_overlapping_steps`)
steps later, or as soon as it arrives, it applies the synced fragment. Transfers and the outer step run off the
accelerators' critical path, so the train step only pays for the extract (or host copy) and apply kernels.

Learners and syncer coordinate through the Decoupled DiLoCo policy layer, over the watermarked mailboxes of an
`InterThreadChannel`. `diloco_policy` selects the policy (`select_policy`):

* `streaming`: lockstep streaming DiLoCo. Every outer step merges every learner with uniform weights.
* `minimum_ready`: the quorum policy of Decoupled DiLoCo. An outer step merges the learners that are ready (at least
  `diloco_min_ready_learners`, after an adaptive grace window) with their policy weights. The outer step keeps arity K
  (a missing learner's slot holds the outer fragment with weight 0), so changing quorums never recompile. A learner
  applies every update as it arrives, catching up from the newest P after falling behind.
* `replay`: replays a tape of the virtual-time simulator (`decoupled.replay_policy`): every outer step merges the
  learner steps it recorded with its recorded weights, and learners apply updates, lose their state and rejoin from a
  peer's state where it recorded, whatever the timing. See "Replaying a simulator tape" below.

`diloco_endpoint_mode` selects how a learner hands over its parameters: `push` sends the fragment the lockstep schedule
merges; `pull` (required by `minimum_ready` and `replay`, whose learners cannot know which fragment will merge a send)
stages the parameters on the learner's CPU devices and the syncer pulls the fragment it merges.

Either way a learner stops once the syncer has completed its budget, never on its own step count. Under
`minimum_ready` a fast learner therefore runs past `steps` (its learning rate holds its final value), and a learner
that exhausts a finite dataset (`exceptions.OutOfTrainingData`) goes offline for good, dropping its unmerged sends,
while the others go on (`Learner.retire`). The run ends gracefully before the budget instead if too few learners would
remain for a quorum or none online, as it always does under `streaming` and `replay`, and on any other `StopTraining`
(e.g. `target_eval_loss` reached).

Startup: every learner, once set up, sends a handshake lending its initial parameters and waits. The syncer seeds the
outer state from the lowest-id learner whose handshake arrived once the policy's minimum quorum is ready (every learner
under `streaming`), waiting a little longer for lower ids (`select_init_learner`); that is learner 0 unless it is slow.
As SPMD DiLoCo broadcasts one outer state, every target starts from that learner's parameters, while each learner
trains from its own (all learners initialize alike). Learners start stepping once the syncer has seeded, after
checking their transfer layout against the seed learner's (`TransferLayoutCheck`). A learner that finishes setting up
later starts then, and catches up from the newest P updates if it missed more than a sync cycle
(`policy.startup_learner_timestamp`); like every learner, it runs its learning rate schedule from its own step 0.

Where the syncer runs (`diloco_syncer_device_type`, see `build_placement`):

* `colocated_cpu`: on the learners' colocated CPU devices. With `threaded_diloco_replicate_outer_step`, every learner's
  CPU devices run the same deterministic outer step, so each learner receives its result without a cross-host copy;
  otherwise learner 0's do. A failure of learner 0's slice takes the syncer down.
* `tpu` or `cpu`: on dedicated slices, disjoint from every learner (the learners' mesh leaves them out), so a learner's
  failure cannot take the outer state down. The process-wide default device is then a syncer device, so that no eager
  work of the syncer depends on learner 0's devices; each learner keeps its own eager work on its devices. A single
  slice runs the outer step for every learner. One cell per learner (stacked, `syncer_mesh`) runs one stacked outer
  step across the cells, with a single cross-cell all-reduce: a learner's fragment only moves to its own cell, a
  missing learner's slot holds its cell's replica of the outer fragment (nothing crosses cells for it), and each
  learner receives its cell's replica of the result. Under `streaming` the stacked mean equals the single-mesh one up
  to float rounding (the order of the cross-cell sum), not bit for bit. A compact syncer cell, smaller than a learner
  (`diloco_syncer_mesh_shape`), gets fragments collapsed on the learner's side, and its results are scattered back over
  the learner's mesh (`SyncerLink`).

A failure in any thread aborts the shared channel, which stops every other thread within about a second; the
failure that caused the abort is the one re-raised.

Checkpoints (`enable_checkpointing`): coordinated Chandy-Lamport snapshots (`decoupled.snapshot`) every
`checkpoint_period` outer steps (but those a slow learner makes skip, see `SyncerSnapshots`), saved by
`decoupled.coordinated_checkpointing`. Each learner saves every snapshot step it crosses, as of that step, in
`learner_<i>/`; the syncer saves the outer state and the updates in flight at the step in `outer/` once the snapshot
completes, and at the end of the budget once the learners' last saves are finalized.
`outer/<step>` is a standard parameter checkpoint of the outer parameters (e.g. for eval or `load_parameters_path`).
A restarted run resumes from the newest consistent step (`prepare_restart`): the syncer from its outer state and
timestamp there, its policy replaying the logged updates at the quorums that merged them; each learner from its own
checkpoint, or from a peer's state if the snapshot omitted it (`minimum_ready` only). A run whose checkpoint already
completes the budget ends at once.

Recovery (`minimum_ready` only: a lockstep learner cannot rejoin, so under `streaming` every failure stops the run,
which `elastic_retry` may restart). With `elastic_enabled`, a slice-down of a learner's own devices
(`elastic_learner.is_recoverable_slice_down_error`, at most `elastic_max_retries` times) quarantines that learner
alone: it stops offering its state to peers, goes offline (quorums stop waiting for it) and drops its unmerged sends,
while the other learners and the syncer keep going. It waits until the smallest allowed count of its slices is healthy
(`LearnerElasticManager`; all of them unless `diloco_learner_allowed_slice_counts` allows fewer), copies the train
state of the most up-to-date healthy peer (`peer_recovery.PeerRecoveryCoordinator`) onto its mesh over the largest
allowed count of them, and rejoins with that peer's step count and a timestamp above everything the syncer merged from
it. On an unchanged mesh it keeps its compiled steps and its own controller-side data iterator, so it never repeats
data; on a resized one they are built again and its data reads on from the iterator's position (see below). The
batches of its lost, unmerged steps are skipped. A learner whose mailbox can no longer bring it up to date
(`needs_peer_recovery`), or that the syncer took offline, recovers from a peer the same way, without waiting for
slices. Every healthy learner serves recoveries at its step boundaries. If the syncer cannot read a participant's
fragment because the participant went offline or its host went down, it merges without it and takes it offline; the
syncer clock (which stays monotonic) still counts the dropped envelope as merged, so the budget counts up to one sync
period of lost work per drop. A slice-down while a learner sets up takes it offline too: it waits for all of its
slices and sets up again, offline until its handshake, as a learner that sets up late (`Learner._set_up`). Not
recovered: a failure during the setup of a learner restored from its own checkpoint, every learner down at once, and a
colocated syncer's loss, i.e. of the CPUs of learner 0 (or, with `threaded_diloco_replicate_outer_step`, of any
learner), which takes the outer state down; a dedicated syncer outlives every learner.

Elastic resize (`diloco_learner_allowed_slice_counts`, with per-learner elasticity): a slice-down that leaves a
learner an allowed count of healthy slices shrinks it in place. It goes on training on them with its own state,
timestamp and staged sends, carried over from its kept slices, so it stays online as the same incarnation. That needs
what it holds to be intact on its kept slices: true of a loss it notices between steps or while idle at its overlap
bound. A slice lost during a step usually also loses the step's input (donated to it), and whatever it held sharded over
or only on the lost slices is gone: it then recovers from a peer onto its kept slices instead. Its batch, and so its
steps' tokens (its token weights and the iso_tokens budget), follow its share of its slices; its Grain `ElasticIterator`
reads on from its position. Once its slices return it grows back at a step boundary, resharding its own state. Its
fragments keep the 1-D order of its full-size mesh on the wire (`FragmentTransfer.wire_layout`), so they merge bit for
bit with its full-size peers'. The syncer may still pull a send the learner staged before the loss from the lost hosts,
before the learner moved it: it then takes the learner offline, which recovers from a peer. A colocated syncer on the
lost hosts' CPUs (learner 0's, or any learner's with `threaded_diloco_replicate_outer_step`, the default) still loses
the outer state, as above.

The run's outputs with fixed file names or process-wide state (metrics file, GCS metrics, wandb, ML diagnostics,
profiles and goodput) are written by one learner at a time (`RunOutputs`): learner 0 unless it is recovering. The
syncer's telemetry (`OuterTelemetry`) adds, per outer step, the token-weighted loss of its participants (each learner
attaches its step's loss to its sends), the realized quorum M / K, the grace wait, the participants' fragment
staleness and the merged and cumulative tokens, as `outer/*` scalars by outer step in the run's own TensorBoard
directory; it reads the losses on a thread of its own, so neither the syncer nor a learner waits for them.

Replaying a simulator tape (`replay`, arXiv:2604.21428 §3.3): a few learners train on exactly the sequence of merges
a simulated large cluster made under failures. Simulate with the run's K, P, steps between syncs (H) and tau, one pod
per learner and full batches, and save the tape:

    policy_cfg = MinimumReadyConfig(num_learners=K, num_fragments=P, steps_between_syncs=H, overlap_steps=tau, ...)
    sim_cfg = simulator.SimulatorConfig(total_chips=K * 8192, interruptions_per_pod_per_day=1.33, ...)
    result = simulator.simulate(sim_cfg, policy_cfg)
    simulator.save_tape_jsonl(result.tape_header, result.tape, "/tmp/tape.jsonl")

then train with `diloco_policy=replay diloco_replay_tape_path=/tmp/tape.jsonl diloco_endpoint_mode=pull` (alpha = 0,
no checkpointing). `select_policy` reads and checks the tape once; the syncer and the learners share it. The run ends
after the tape's last outer step (`steps` only sets the learning rate horizon), and its telemetry's token counts are
the tape's (`OuterTelemetry`). A learner whose tape loses its state drops its unmerged sends but keeps its updates, goes
offline, and rejoins from the copy of its donor's state the donor handed over as it passed through it
(`PeerRecoveryCoordinator.hand_over`), with the tape's step count and timestamp. Not replayable, and refused before any
thread starts: tapes whose learners train on part of their batch (elastic downsizes, `learner_token_fractions`), and
checkpointing. Failures the tape does not record stop the run, as under `streaming`.

All learners and the syncer live in one process, i.e. this needs a single controller such as Pathways.
"""

import collections
import concurrent.futures
import contextlib
import dataclasses
import datetime
import fractions
import functools
import math
import threading
import time
import traceback
from typing import Any, Callable, NamedTuple, Sequence

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.experimental import colocated_python
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jaxtyping import PyTree
import numpy as np
from pathwaysutils.elastic import elastic as pw_elastic

from maxtext.common import metric_logger
from maxtext.common.data_loader import DataLoader
from maxtext.common import profiler
from maxtext.common.goodput import GoodputEvent, RECORD_JOB_END_TIME, maybe_record_goodput, record_goodput
from maxtext.configs.types import ProfilerType
from maxtext.trainers.diloco.decoupled import coordinated_checkpointing
from maxtext.trainers.diloco.decoupled import outer_step
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled import simulator
from maxtext.trainers.diloco.decoupled import snapshot as snapshot_lib
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.diloco.decoupled import weighted_metrics
from maxtext.trainers.diloco.decoupled.deferred_message import EndpointMode, HostSnapshotStore, MaterializedMessage
from maxtext.trainers.diloco.decoupled.deferred_message import SnapshotReleasedError, StepMetrics
from maxtext.trainers.diloco.decoupled.elastic_learner import LearnerElasticManager, RecoveryTimeoutError
from maxtext.trainers.diloco.decoupled.elastic_learner import is_recoverable_slice_down_error, move_to_resized_mesh
from maxtext.trainers.diloco.decoupled.elastic_learner import shardings_on_mesh
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, MailboxAborted
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadyLearnerPolicy
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.peer_recovery import PeerRecoveryCoordinator, PeerRecoveryResult
from maxtext.trainers.diloco.decoupled.replay_policy import ReplayConfig, ReplayLearnerPolicy, ReplaySyncerPolicy
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingConfig, StreamingLearnerPolicy
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingSyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, INITIAL_STEP, UNINITIALIZED_STEP
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator, get_streaming_schedule
from maxtext.utils import diloco_sharding
from maxtext.utils import elastic_utils
from maxtext.utils import exceptions
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils import train_utils

# Config fields that scale with the number of devices and must be divided among the learners.
_PER_LEARNER_FIELDS = (
    "global_batch_size_to_train_on",
    "global_batch_size_to_load",
    "micro_batch_size_to_train_on",
    "global_batch_size_to_eval_on",
    "global_batch_size_to_load_eval",
    "micro_batch_size_to_eval_on",
    "num_target_devices",
)
# Syncer threads running outer steps. Different fragments can be in flight at once (a fragment's outer step can
# still be running when the next sync's fragments arrive); outer steps of one fragment never overlap.
_OUTER_STEP_WORKERS = 4
# Logging tasks a learner may queue before it waits for the logging thread to catch up.
_MAX_PENDING_LOG_TASKS = 64
# How often a thread blocked on another thread (rather than on a mailbox) re-checks for an abort or a stop.
_POLL_SECONDS = 0.1
# Longest a learner blocked at its overlap bound goes without serving peer recoveries.
_SERVE_SECONDS = 1.0
# Longest a snapshot save waits between two looks at whether the learners' checkpoints of its step are finalized.
_MAX_FINALIZE_POLL_SECONDS = 1.0


# A learner's own logger writes its TensorBoard run (named after `run_name`) and the console; the outputs with fixed
# file names or process-wide state are the run's (`RunOutputs`).
_NO_RUN_OUTPUTS = {
    "profiler": ProfilerType.NONE,
    "gcs_metrics": False,
    "metrics_file": "",
    "enable_wandb": False,
    "managed_mldiagnostics": False,
}


def make_learner_config(config, learner_idx: int, slice_fraction: fractions.Fraction = fractions.Fraction(1)):
  """Returns the config a learner uses to train on its own slice, without the `diloco` mesh axis.

  `config.replace` does not re-run validation, so every field derived from the stripped `diloco` axis is updated
  here. The DiLoCo fragmentation fields (`num_diloco_fragments`, `diloco_bucketize_non_scanned`) are kept although
  `enable_streaming_diloco` is False: the learner builds its fragmenter from them.

  Args:
    config: The run's config.
    learner_idx: The learner.
    slice_fraction: The share of its slices it trains on (`diloco_learner_allowed_slice_counts`), which its batch and
      device count follow.

  Raises:
    ValueError: A per-learner field is not divisible by the number of learners, or its share by `slice_fraction`.
  """
  num_learners = config.num_diloco_replicas
  updates = {}
  for field in _PER_LEARNER_FIELDS:
    value = getattr(config, field)
    if not value:
      continue
    if value % num_learners:
      raise ValueError(f"Threaded DiLoCo splits {field}={value} among {num_learners} learners; it must be divisible.")
    share = fractions.Fraction(value, num_learners) * slice_fraction
    if share.denominator != 1:
      raise ValueError(
          f"A threaded DiLoCo learner on {slice_fraction} of its slices trains on {share} of {field}={value}; it must"
          " be an integer (diloco_learner_allowed_slice_counts)."
      )
    updates[field] = int(share)
  keep = [axis != "diloco" for axis in config.mesh_axes]
  updates.update(
      mesh_axes=[axis for axis, k in zip(config.mesh_axes, keep) if k],
      ici_parallelism=[p for p, k in zip(config.ici_parallelism, keep) if k],
      dcn_parallelism=[p for p, k in zip(config.dcn_parallelism, keep) if k],
      logical_axis_rules=diloco_sharding.remove_mesh_axis_from_rules(config.logical_axis_rules),
      logical_axis_rules_for_eval=diloco_sharding.remove_mesh_axis_from_rules(config.logical_axis_rules_for_eval),
      enable_diloco=False,
      enable_streaming_diloco=False,
      # The run's coordinated checkpoints save every learner (`coordinated_checkpointing.LearnerCheckpointer`), not
      # setup_train_loop's checkpointer, which would race the other learners' in one directory.
      enable_checkpointing=False,
      num_data_replicas_per_process=num_learners,
      data_replica_index=learner_idx,
      run_name=f"{config.run_name}_learner_{learner_idx}",
      **_NO_RUN_OUTPUTS,
  )
  if elastic_utils.per_learner_elastic(config):
    updates.update(elastic_enabled=False)  # The learner's own `LearnerElasticManager` follows its slices.
  return config.replace(**updates)


class SyncerLink:
  """Carries one learner's transfer fragments to the syncer, and the syncer's results back to the learner.

  Fragments leave from the learner's colocated CPU devices (`cpu_mesh`), where it stages pushes and pull snapshots;
  results arrive on its training mesh (`mesh`). When its syncer cell is compact, i.e. collapses some learner mesh axes
  to size 1 (`diloco_syncer_mesh_shape`, e.g. without the replicated "data" axis), only the learner's devices at index 0
  of those axes (`syncer_mesh.compact_submesh`) exchange fragments with the syncer, so only unique shards cross to it.
  A fragment is first collapsed onto those CPU devices, and a result is scattered from those accelerator devices over
  the learner's whole mesh with explicit shardings, which re-split any collapsed axis the fragment is sharded over.
  These devices lie in one slice of the learner only if every collapsed axis is within a slice: a collapsed DCN axis
  (e.g. a "data" axis across the learner's slices) puts them in its first slice, and the scatter crosses DCN.
  """

  def __init__(self, mesh: Mesh, cpu_mesh: Mesh, syncer_cell: Mesh, *, use_pathways: bool):
    self.mesh = mesh
    self.cpu_mesh = cpu_mesh
    self._syncer_cell = syncer_cell
    self.collapsed_axes = tuple(a for a in mesh.axis_names if syncer_cell.shape[a] == 1 < mesh.shape[a])
    self._cpu_staging = syncer_mesh.compact_submesh(cpu_mesh, self.collapsed_axes)
    self._staging = syncer_mesh.compact_submesh(mesh, self.collapsed_axes)
    # Cloud Pathways scatters with cached resharding plans (not yet run on Cloud Pathways); elsewhere `device_put` does.
    self._use_pathways = use_pathways

  def resized(self, mesh: Mesh) -> "SyncerLink":
    """The learner's link once it trains on `mesh` (an elastic resize): the same syncer cell, unless it is colocated."""
    cpu_mesh = colocated_python.colocated_cpu_devices(mesh)
    cell = cpu_mesh if self._syncer_cell == self.cpu_mesh else self._syncer_cell
    return SyncerLink(mesh, cpu_mesh, cell, use_pathways=self._use_pathways)

  def to_syncer(self, fragment: fragment_transfer.TransferFragment, mesh: Mesh) -> fragment_transfer.TransferFragment:
    """Copies `fragment`, on the learner's CPU devices, onto syncer `mesh` (another mesh: new buffers).

    Asynchronous: it runs on the syncer's decision thread, once per participant of an outer step.
    """
    if self.collapsed_axes:
      # `device_put` rather than the Pathways reshard, whose result blocks; for axes the fragment is replicated over,
      # it only selects shards already on the staging devices.
      staging = {key: NamedSharding(self._cpu_staging, value.sharding.spec) for key, value in fragment.items()}
      fragment = jax.device_put(fragment, staging)
    return fragment_transfer.move_fragment(fragment, mesh)

  def to_learner(self, fragment: fragment_transfer.TransferFragment) -> fragment_transfer.TransferFragment:
    """Copies a syncer result onto the learner's mesh, with the PartitionSpecs of its transfer layout.

    Runs on the learner's prefetch thread, which may block on the scatter.
    """
    if not self.collapsed_axes:
      return fragment_transfer.move_fragment(fragment, self.mesh)
    staged = fragment_transfer.move_fragment(fragment, self._staging)
    targets = {key: NamedSharding(self.mesh, value.sharding.spec) for key, value in staged.items()}
    return syncer_mesh.reshard_tree_explicit(staged, targets, use_pathways=self._use_pathways)


def build_placement(config) -> tuple[list[SyncerLink], syncer_mesh.SyncerPlacement | None]:
  """Each learner's `SyncerLink` (its meshes) and the placement of a dedicated syncer (None: colocated).

  A dedicated syncer's slices are left out of the learners' mesh, which `num_slices` and `num_target_devices` then
  describe (the config excludes dedicated TPU slices from both), and must be disjoint from every learner's devices
  and colocated CPU devices.

  Raises:
    ValueError: If a syncer slice is unknown, or the syncer shares a device with a learner.
  """
  device_type = config.diloco_syncer_device_type
  devices, slice_devices = jax.devices(), None
  if device_type != "colocated_cpu":
    slice_devices = syncer_mesh.tpu_devices_by_slice() if device_type == "tpu" else syncer_mesh.cpu_devices_by_slice()
    unknown = sorted(set(config.diloco_syncer_slice_indices) - set(slice_devices))
    if unknown:
      raise ValueError(f"Syncer slices {unknown} are not among the {device_type} slices {sorted(slice_devices)}.")
    syncer_devices = {d for index in config.diloco_syncer_slice_indices for d in slice_devices[index]}
    devices = [d for d in devices if d not in syncer_devices]
  mesh_config = config
  if elastic_utils.per_learner_elastic(config):
    # An elastic mesh would cover every live device instead of `devices`, the dedicated syncer's included.
    mesh_config = config.replace(elastic_enabled=False)
  meshes = diloco_sharding.split_mesh_along_axis(maxtext_utils.get_mesh_from_config(mesh_config, devices), "diloco")
  cpu_meshes = [colocated_python.colocated_cpu_devices(mesh) for mesh in meshes]
  if device_type == "colocated_cpu":
    return [SyncerLink(mesh, cpu, cpu, use_pathways=False) for mesh, cpu in zip(meshes, cpu_meshes)], None
  placement = syncer_mesh.build_syncer_placement(  # Checks the syncer against the learners' own devices.
      meshes,
      device_type,
      config.diloco_syncer_slice_indices,
      config.diloco_syncer_mesh_shape,
      slice_devices=slice_devices,
  )
  learner_cpus = {d for mesh in cpu_meshes for d in mesh.devices.flat}
  shared = [d for cell in placement.per_learner_syncer_meshes for d in cell.devices.flat if d in learner_cpus]
  if shared:
    raise ValueError(f"Dedicated syncer devices {shared} are colocated CPU devices of learners; they must be disjoint.")
  links = [
      SyncerLink(mesh, cpu_mesh, placement.target_mesh_for_learner(i), use_pathways=config.enable_single_controller)
      for i, (mesh, cpu_mesh) in enumerate(zip(meshes, cpu_meshes))
  ]
  return links, placement


@contextlib.contextmanager
def _process_default_device(device: jax.Device):
  """Sets the process-wide (not thread-local) default device for the duration; threads may still set their own."""
  previous = jax.config.jax_default_device
  jax.config.update("jax_default_device", device)
  try:
    yield
  finally:
    jax.config.update("jax_default_device", previous)


class Policy(NamedTuple):
  """The coordination policy `diloco_policy` selects; the syncer and every learner build their sides from it."""

  cfg: StreamingConfig | MinimumReadyConfig | ReplayConfig
  syncer_cls: type[policy_lib.SyncerPolicyBase]
  learner_cls: type[policy_lib.LearnerPolicyBase]

  @property
  def lockstep(self) -> bool:
    """Every outer step merges every learner with equal weights, and a learner knows which fragment each send carries."""
    return isinstance(self.cfg, StreamingConfig)

  @property
  def replay(self) -> bool:
    """The policy replays a tape: its learners lose their state and rejoin where the tape says (`replay_policy`)."""
    return isinstance(self.cfg, ReplayConfig)

  def syncer(self, channel: InterThreadChannel) -> policy_lib.SyncerPolicyBase:
    return self.syncer_cls(self.cfg, channel)

  def learner(self, learner_idx: int, channel: InterThreadChannel) -> policy_lib.LearnerPolicyBase:
    return self.learner_cls(learner_idx, self.cfg, channel)


def select_policy(config) -> Policy:
  """The policy of `diloco_policy`, sending on the SPMD streaming DiLoCo schedule (`get_streaming_schedule`).

  Call it once per run and share the result: under `replay` it reads and checks the whole tape.

  Raises:
    ValueError: Under `replay`, the tape does not fit the run (`ReplayConfig.from_tape`), or trains a learner on part
      of its batch.
  """
  steps_between_syncs, _ = get_streaming_schedule(config)
  if config.diloco_policy == "minimum_ready":
    cfg = MinimumReadyConfig.from_config(config, steps_between_syncs)
    return Policy(cfg, MinimumReadySyncerPolicy, MinimumReadyLearnerPolicy)
  if config.diloco_policy == "replay":
    header, tape = simulator.load_tape_jsonl(config.diloco_replay_tape_path)
    cfg = ReplayConfig.from_tape(
        header,
        tape,
        config.num_diloco_replicas,
        config.num_diloco_fragments,
        steps_between_syncs,
        config.num_communication_overlapping_steps,
    )
    _check_full_batches(cfg)
    return Policy(cfg, ReplaySyncerPolicy, ReplayLearnerPolicy)
  return Policy(StreamingConfig.from_config(config, steps_between_syncs), StreamingSyncerPolicy, StreamingLearnerPolicy)


def _check_full_batches(cfg: ReplayConfig) -> None:
  """Raises ValueError if the tape trains a learner on part of its batch, which a learner here cannot do.

  A learner's train step has a fixed batch, so it cannot replay the simulator's elastic downsizes (a learner on fewer
  pods steps on a proportionally smaller batch) or static token fractions; it would train on more tokens than the tape.
  """
  for learner_id, lives in enumerate(cfg.lives):
    for life in lives:
      partial = [f for f in (life.start_fraction, *life.fractions) if not math.isclose(f, 1.0, rel_tol=1e-9)]
      if partial:
        raise ValueError(
            f"The tape trains learner {learner_id} on token fractions {partial} of its batch, which threaded DiLoCo"
            " cannot replay (a learner's train step has a fixed batch). Simulate one pod per learner"
            " (total_chips = num_learners * chips_per_pod) without learner_token_fractions."
        )


@dataclasses.dataclass(frozen=True)
class RestorePoint:
  """The coordinated checkpoint a restarted run resumes from, as read before any of its threads starts.

  Attributes:
    step: The snapshot step S.
    syncer_ts: The syncer's timestamp after outer step S.
    omitted: The learners the snapshot omitted; they resume from a peer's state.
    learner_metas: Every other learner's `LearnerCheckpointMeta` at S.
  """

  step: int
  syncer_ts: CompositeTimestamp
  omitted: frozenset[int]
  learner_metas: dict[int, coordinated_checkpointing.LearnerCheckpointMeta]


def prepare_restart(config, policy: Policy) -> RestorePoint | None:
  """Readies `checkpoint_dir` for the run (`coordinated_checkpointing.prepare_restart`); returns where it resumes.

  Raises:
    RuntimeError: The checkpoint omits learners that cannot resume from a peer's state: under a lockstep policy, or
      when it omits every learner.
  """
  directory, num_learners = config.checkpoint_dir, config.num_diloco_replicas
  step = coordinated_checkpointing.prepare_restart(directory, num_learners, config)
  if step is None:
    return None
  omitted = coordinated_checkpointing.omitted_learners(directory, step)
  if omitted and (policy.lockstep or len(omitted) == num_learners):
    reason = "no learner can rejoin under diloco_policy='streaming'" if policy.lockstep else "no learner is left to serve"
    raise RuntimeError(
        f"The checkpoint at outer step {step} in {directory} omits learners {sorted(omitted)}, which can only resume"
        f" from a peer's state, but {reason}. Delete outer step {step} to resume from an earlier one."
    )
  return RestorePoint(
      step,
      coordinated_checkpointing.snapshot_syncer_timestamp(directory, step),
      omitted,
      {
          i: coordinated_checkpointing.learner_checkpoint_meta(directory, i, step)
          for i in range(num_learners)
          if i not in omitted
      },
  )


class Handshake:
  """A learner's startup message (key `INITIAL_STEP`): its merge plans, transfer and a lazy handle on its parameters.

  Only the seed learner's parameters are ever read: the syncer extracts its fragments while that learner waits for the
  seed (`TransferLayoutCheck.wait_for_seed`), before its first train step donates them. No other learner copies its
  parameters for its handshake. Each learner releases its handshake once the seed is published (as does the mailbox
  that drops its envelope), so a handshake never keeps parameters alive, however late its learner arrives.
  """

  def __init__(
      self,
      transfer: fragment_transfer.FragmentTransfer,
      merge_plans: tuple[outer_step.MergePlan, ...],
      params,
  ):
    self.transfer = transfer  # Every learner's layout must match the seed learner's.
    self.merge_plans = merge_plans  # Per fragment (`outer_step.resolve_merge_plan`).
    self._params = params  # The learner's live parameters, borrowed until released.

  def materialize(self, fragment_id: int, target_mesh: jax.sharding.Mesh) -> fragment_transfer.TransferFragment:
    """Extracts fragment `fragment_id` of the learner's parameters and copies it onto `target_mesh`.

    Raises:
      SnapshotReleasedError: The handshake was released.
    """
    params = self._params  # Read once: `release` may run on the learner's thread.
    if params is None:
      raise SnapshotReleasedError(f"Cannot materialize fragment {fragment_id}: the handshake was released.")
    with jax.set_mesh(self.transfer.mesh):  # The extraction jit needs the learner's mesh as the context mesh.
      fragment = self.transfer.extract(params, fragment_id)
    return fragment_transfer.move_fragment(fragment, target_mesh)

  def abstract_params(self):
    """The learner's parameters as abstract arrays with their shardings, e.g. to lay out a checkpoint of them.

    Raises:
      SnapshotReleasedError: The handshake was released.
    """
    params = self._params
    if params is None:
      raise SnapshotReleasedError("Cannot read the parameters' layout: the handshake was released.")
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), params)

  def release(self) -> None:
    """Drops the borrowed parameters. Idempotent."""
    self._params = None


def wait_timeout(config) -> float | None:
  """`threaded_diloco_transport_timeout_seconds` as a wait timeout: None (no deadline) beyond what a wait can take.

  A thread wait accepts at most `threading.TIMEOUT_MAX` seconds, so e.g. `inf` means waiting without a deadline.
  """
  timeout = config.threaded_diloco_transport_timeout_seconds
  return None if timeout > threading.TIMEOUT_MAX else timeout


def _zeros_like(fragment: fragment_transfer.TransferFragment) -> fragment_transfer.TransferFragment:
  # Not jitted: a jitted `zeros_like` has no data dependency and lands on a single default device.
  return {k: jnp.zeros(v.shape, v.dtype, device=v.sharding) for k, v in fragment.items()}


def _copy_onto(fragment: fragment_transfer.TransferFragment, mesh: Mesh) -> fragment_transfer.TransferFragment:
  """`fragment` on `mesh` in new buffers, which may be donated without affecting `fragment` (or vice versa).

  A move to another sharding may alias whatever `may_alias` says (e.g. from a stacked target to its cell, or between
  meshes of the same devices); a copy within one sharding never does.
  """
  moved = fragment_transfer.move_fragment(fragment, mesh)
  return jax.device_put(moved, {key: value.sharding for key, value in moved.items()}, may_alias=False)


def _abort(channel: InterThreadChannel, cause: BaseException) -> None:
  """Stops every thread of the run. Only the first cause is kept and logged: every later failure follows from it."""
  if channel.abort(cause):
    details = "".join(traceback.format_exception(cause)).rstrip()
    max_logging.log(f"Threaded DiLoCo: stopping every thread because of {type(cause).__name__}: {cause}\n{details}")


class TransferLayoutCheck:
  """The seed learner's `FragmentTransfer`, against which every learner checks its own before its first step.

  The syncer averages the learners' transfer fragments element by element and sends every learner the result, so a
  learner with another layout would silently average and apply permuted values: `FragmentTransfer.apply` can only
  check a fragment's sharding, not the layout it was flattened under. The layouts compared are the wire layouts
  (`FragmentTransfer.wire_layout`): a learner whose mesh was resized keeps its full-size one. Once the syncer has
  seeded the outer state it publishes the seed learner's transfer here (`set_seed`); each learner, however late it
  finishes setting up, waits for it after its handshake (`wait_for_seed`), so it starts only from a seeded outer state
  and never sends a fragment of another layout. Shared by the threads of the process: a message in the learners'
  mailboxes would be evicted after the first sync cycle, before a late learner could read it.
  """

  def __init__(self):
    self._cv = threading.Condition()
    self._seed: tuple[int, fragment_transfer.FragmentTransfer] | None = None

  def set_seed(self, learner_idx: int, transfer: fragment_transfer.FragmentTransfer) -> None:
    """Publishes the transfer of the learner whose initial parameters seeded the outer state."""
    with self._cv:
      self._seed = (learner_idx, transfer)
      self._cv.notify_all()

  def wait_for_seed(
      self,
      learner_idx: int,
      transfer: fragment_transfer.FragmentTransfer,
      channel: InterThreadChannel,
      timeout: float | None,
  ) -> None:
    """Blocks until the syncer has seeded the outer state, then checks `transfer` against the seed learner's.

    Raises:
      TimeoutError: The syncer did not seed within `timeout` seconds of the channel's clock (None: no deadline).
      ValueError: `transfer` does not have the seed learner's layout.
      MailboxAborted: The run stopped while waiting.
    """
    deadline = None if timeout is None else channel.clock_fn() + timeout
    with self._cv:
      while self._seed is None:
        channel.raise_if_aborted()
        remaining = None if deadline is None else deadline - channel.clock_fn()
        if remaining is not None and remaining <= 0:
          raise TimeoutError(f"Learner {learner_idx} waited {timeout} s for the syncer to seed the outer state.")
        self._cv.wait(_POLL_SECONDS if remaining is None else min(_POLL_SECONDS, remaining))
      seed_idx, seed = self._seed
    if learner_idx != seed_idx and not transfer.same_layout_as(seed):
      raise ValueError(
          f"Learner {learner_idx}'s fragment transfer layout (mesh {dict(transfer.wire_layout.axis_sizes)}) differs"
          f" from that of learner {seed_idx}, which seeded the outer state (mesh {dict(seed.wire_layout.axis_sizes)});"
          " their fragments cannot be averaged."
      )


class _RunMetricLogger(metric_logger.MetricLogger):
  """Writes the run-level metric outputs only: the learners' own loggers write the console."""

  def log_metrics(self, metrics, step, metric_type):
    del metrics, step, metric_type


class RunOutputs:
  """The run's outputs with fixed file names or process-wide state, and the learner that writes them.

  One logger writes the run's metrics file, GCS metrics, wandb and ML diagnostics, and one profiler its profiles; the
  learner holding the role drives them and records goodput. The role goes to the lowest-id healthy learner (learner 0
  unless it is recovering), and is handed over, never shared: a holder releases it once it goes down or is no longer
  the lowest, at a step boundary and after its pending writes, ending a profile trace it started; only then may the next
  learner claim it. The holder numbers the run's steps (run steps, one per step it starts), so the run-level step
  numbers are monotonic and gapless whichever learner writes them, except for the steps a learner lost. Thread-safe.

  The syncer's telemetry (`OuterTelemetry`) goes, by outer step, to the run's own TensorBoard directory
  (`tensorboard_dir/run_name`, which the learners' loggers leave to it) and every `log_period` outer steps to the
  console. It stays out of the metrics file, GCS metrics and wandb, whose steps are run steps.

  Args:
    config: The run's config.
    num_learners: K.
  """

  def __init__(self, config, num_learners: int):
    # The outer telemetry's writer, opened by its first write.
    self._outer_writer_args = (config.tensorboard_dir, config.run_name, config.enable_tensorboard)
    self._outer_writer = None
    self._log_period = config.log_period
    # The learners' own loggers write TensorBoard and report to GCP workload monitoring.
    config = config.replace(
        enable_tensorboard=False,
        report_heartbeat_metric_for_gcp_monitoring=False,
        report_performance_metric_for_gcp_monitoring=False,
    )
    self.profiler = profiler.Profiler(config)  # Validates the profiler options before any learner sets up.
    self._logger = _RunMetricLogger(config, learning_rate_schedule=None)
    self._lock = threading.Lock()  # Guards the fields below.
    self._healthy = set(range(num_learners))
    self._holder: int | None = None
    self._next_run_step = 0

  def set_healthy(self, learner_idx: int, healthy: bool) -> None:
    with self._lock:
      if healthy:
        self._healthy.add(learner_idx)
      else:
        self._healthy.discard(learner_idx)

  def must_release(self, learner_idx: int) -> bool:
    """Whether learner `learner_idx` holds the role and must release it: it is no longer the lowest healthy learner."""
    with self._lock:
      return self._holder == learner_idx != min(self._healthy, default=None)

  def claim(self, learner_idx: int) -> int | None:
    """At a step boundary of learner `learner_idx`: the run step of its next step if it holds the role, else None.

    It takes the role over if the role is free and it is the lowest healthy learner.
    """
    with self._lock:
      if self._holder is None and learner_idx == min(self._healthy, default=None):
        self._holder = learner_idx
      if self._holder != learner_idx:
        return None
      self._next_run_step += 1
      return self._next_run_step - 1

  def release(self, learner_idx: int) -> None:
    """Frees the role if learner `learner_idx` holds it; call it once the learner's writes are done.

    Ends the profile trace the holder started, without waiting for its devices, which may be lost.
    """
    with self._lock:
      if self._holder != learner_idx:
        return
    if self.profiler.xplane_trace_active:
      self.profiler.deactivate()
    with self._lock:
      self._holder = None

  def write(self, metrics, run_step: int) -> None:
    """Writes one step's train metrics, ready on the host, to the run-level outputs; called by the role holder."""
    self._logger.write_metrics(metrics, run_step)

  def write_outer_step(
      self, telemetry: weighted_metrics.OuterStepTelemetry, learner_merged_tokens: float | None = None
  ) -> None:
    """Writes one outer step's telemetry as `outer/*` scalars by outer step; called by the telemetry thread only.

    Args:
      telemetry: The outer step's telemetry.
      learner_merged_tokens: Under a replay, the tokens the participants' envelopes counted on the fragment (the
        telemetry's token counts are the tape's); None otherwise.
    """
    scalars = {
        "outer/fragment_id": telemetry.fragment_id,
        "outer/wall_clock_seconds": telemetry.wall_clock_seconds,
        "outer/quorum_ratio": telemetry.realized_quorum_ratio,
        "outer/grace_wait_seconds": telemetry.grace_wait_seconds,
        "outer/merged_tokens": telemetry.merged_tokens,
        "outer/cumulative_syncer_tokens": telemetry.cumulative_syncer_tokens,
    }
    if telemetry.fragment_staleness_steps:  # Every participant can be dropped from a decision (`_merging_only`).
      scalars["outer/max_fragment_staleness_steps"] = telemetry.max_fragment_staleness_steps
      scalars["outer/mean_fragment_staleness_steps"] = telemetry.mean_fragment_staleness_steps
    if telemetry.weighted_loss is not None:
      scalars["outer/weighted_loss"] = telemetry.weighted_loss
    if learner_merged_tokens is not None:
      scalars["outer/learner_merged_tokens"] = learner_merged_tokens
    if self._outer_writer is None:
      self._outer_writer = max_utils.initialize_summary_writer(*self._outer_writer_args)
    for name, value in scalars.items():
      self._outer_writer.add_scalar(name, value, telemetry.syncer_step)
    if telemetry.syncer_step % self._log_period == 0:
      values = ", ".join(f"{name.removeprefix('outer/')}={value:.6g}" for name, value in scalars.items())
      max_logging.log(f"Threaded DiLoCo outer step {telemetry.syncer_step}: {values}")

  def close(self) -> None:
    """Ends a profile trace still running and flushes the run-level outputs, once every learner is done."""
    if self.profiler.xplane_trace_active:
      self.profiler.deactivate()
    self._logger.flush_metrics_and_cleanup()
    if self._outer_writer is not None:
      max_utils.close_summary_writer(self._outer_writer)


class OuterTelemetry:
  """Writes every outer step's sync telemetry (`weighted_metrics.outer_step_telemetry`) through the run's outputs.

  The syncer's decision thread queues each outer step's telemetry in decision order (`record`), and the outer step
  hands over its decision as merged, i.e. without the participants whose fragments were lost (`OuterSyncer._drain`).
  A thread of its own then waits for the participants' losses, which their learners attach to their sends still on
  device (`FragmentMessage.metrics`), so neither the syncer nor a learner waits for a step to finish. Each merged
  envelope then reports its sender's loss at the merged step, and the token-weighted loss weighs them by the decision's
  merge weights. A decision lacking a participant's loss (an update replayed from a checkpoint, or a participant whose
  host was lost) has none. Outer steps are written in order. The outer-delta RMS is not measured (it would need a device
  reduction per outer step).

  Under `diloco_policy="replay"` a decision's token counts are the tape's, in simulated units: the tokens the
  participants' envelopes counted are written as well.

  Args:
    run_outputs: The run's outputs (`RunOutputs.write_outer_step`).
    num_fragments: P.
    channel: The run's channel; a failure of the telemetry thread aborts it, and nothing is written once it is aborted.
    replay: Whether the run replays a tape.
  """

  def __init__(self, run_outputs: RunOutputs, num_fragments: int, channel: InterThreadChannel, *, replay: bool):
    self._run_outputs = run_outputs
    self._num_fragments = num_fragments
    self._channel = channel
    self._replay = replay
    self._writer = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="diloco_telemetry")

  def record(self, wall_clock_seconds: float) -> concurrent.futures.Future:
    """Queues the telemetry of the next outer step, decided `wall_clock_seconds` after the outer state was seeded.

    Returns:
      A future to resolve with the outer step's decision as merged (`set_result`), or to cancel if it never runs.
      Outer steps are written in the order they were recorded.
    """
    merged = concurrent.futures.Future()
    self._writer.submit(self._write_or_abort, merged, wall_clock_seconds)
    return merged

  def close(self) -> None:
    """Finishes the queued writes."""
    self._writer.shutdown()

  def _write_or_abort(self, merged: concurrent.futures.Future, wall_clock_seconds: float) -> None:
    try:
      while not merged.done():  # Its outer step has not run yet.
        if self._channel.abort_cause is not None:
          return
        concurrent.futures.wait([merged], timeout=_POLL_SECONDS)
      if self._channel.abort_cause is None and not merged.cancelled():
        self._write(merged.result(), wall_clock_seconds)
    except BaseException as e:  # pylint: disable=broad-exception-caught
      _abort(self._channel, e)

  def _write(self, decision: policy_lib.QuorumDecision, wall_clock_seconds: float) -> None:
    telemetry = weighted_metrics.outer_step_telemetry(
        self._with_losses(decision), wall_clock_seconds, self._num_fragments
    )
    learner_tokens = None
    if self._replay:
      envelopes = decision.participating_envelopes.values()
      learner_tokens = math.fsum(e.timestamp.fragment_tokens[decision.fragment_id] for e in envelopes)
    self._run_outputs.write_outer_step(telemetry, learner_tokens)

  def _with_losses(self, decision: policy_lib.QuorumDecision) -> policy_lib.QuorumDecision:
    """`decision` whose merged envelopes report their senders' losses on the host, if every one of them has one."""
    envelopes = decision.participating_envelopes
    losses = {
        i: e.payload.metrics[weighted_metrics.LOSS_METRIC] for i, e in envelopes.items() if e.payload.metrics is not None
    }
    if not envelopes or len(losses) < len(envelopes):
      return decision
    try:
      host = jax.device_get(losses)  # One batch of copies, not one round trip per learner.
    except jax.errors.JaxRuntimeError as e:
      if not is_recoverable_slice_down_error(e):
        raise
      max_logging.log(f"Threaded DiLoCo: outer step {decision.syncer_step} has no weighted loss: {e}")
      return decision
    reported = {
        i: dataclasses.replace(
            e, timestamp=dataclasses.replace(e.timestamp, metrics={weighted_metrics.LOSS_METRIC: float(host[i])})
        )
        for i, e in envelopes.items()
    }
    return dataclasses.replace(decision, participating_envelopes=reported)


def _merging_only(decision: policy_lib.QuorumDecision, participants: Sequence[int]) -> policy_lib.QuorumDecision:
  """`decision` without the participants not in `participants`, whose slots then get weight 0 like non-participants.

  Its syncer timestamp is unchanged: the clock stays monotonic and still counts a dropped envelope's steps and tokens
  as merged, so the budget counts up to one sync period of the dropped learner's lost work.
  """
  weights = np.where(np.isin(np.arange(len(decision.weights)), participants), decision.weights, 0).astype(np.float32)
  weights.flags.writeable = False
  dropped = [e for i, e in decision.participating_envelopes.items() if i not in participants]
  return dataclasses.replace(
      decision,
      participating_envelopes={i: e for i, e in decision.participating_envelopes.items() if i in participants},
      weights=weights,
      merged_tokens=decision.merged_tokens - sum(e.timestamp.fragment_tokens[decision.fragment_id] for e in dropped),
  )


class _OuterCopies:
  """Per fragment, a copy of the outer parameters (or of the momentum trace) for one snapshot, filled in when due.

  A fragment's copy is taken right after its last outer step at or before the snapshot step, before its next outer step
  donates the trace. The snapshot manager releases it (a mailbox `Releasable`) once no snapshot holds it.
  """

  def __init__(self, num_fragments: int):
    self._num_fragments = num_fragments
    self._cv = threading.Condition()
    self._fragments: dict[int, fragment_transfer.TransferFragment] | None = {}  # None once released.

  def fill(self, fragment_idx: int, fragment: fragment_transfer.TransferFragment) -> None:
    with self._cv:
      if self._fragments is not None:
        self._fragments[fragment_idx] = fragment
        self._cv.notify_all()

  def wait(self, channel: InterThreadChannel) -> dict[int, fragment_transfer.TransferFragment]:
    """Every fragment's copy, once all are in.

    Raises:
      MailboxAborted: The run stopped meanwhile.
    """
    with self._cv:
      while self._fragments is not None and len(self._fragments) < self._num_fragments:
        channel.raise_if_aborted()
        self._cv.wait(_POLL_SECONDS)
      if self._fragments is None:
        raise ValueError("The snapshot's outer copies were released.")
      return dict(self._fragments)

  def release(self) -> None:
    with self._cv:
      self._fragments = None
      self._cv.notify_all()


class SyncerSnapshots:
  """The syncer's side of the coordinated checkpoints: its causal snapshots and their saves to `outer/`.

  The snapshot manager (`snapshot.CausalSnapshotManager`) is not thread-safe and takes the syncer's events in syncer
  step order, so a lock serializes the syncer's decision thread and the recovery seams (`OuterSyncer.take_offline`, as a
  learner is quarantined or its host is lost, and `Learner._rejoin`), which report every peer recovery as a failure and
  a rejoin. Recoveries no seam reported are caught from the decisions' membership epochs
  (`policy.QuorumDecision.membership_epochs`). Completed snapshots are saved one at a time, in order, on a thread of
  their own once their outer copies are in and the learners' checkpoints of their step are finalized, so that saves
  never hold up a decision.

  A snapshot holds a copy of the outer parameters and trace until every learner it waits for has acked. A learner that
  keeps up acks within P + 1 outer steps (a lockstep learner, whose overlap tau < P * H, within ceil((tau + 1) / H)),
  but a slow or silent one (e.g. one still setting up) can put it off for any number of checkpoint periods. So while
  the oldest snapshot in progress is older than that, checkpointable steps are skipped, and the learners save no
  checkpoint of them: at most 1 + (P + 1) // checkpoint_period snapshots are in progress.

  Args:
    num_learners: K.
    num_fragments: P.
    checkpoint_period: The snapshot period, in outer steps.
    checkpoint_dir: Where the learners save their checkpoints.
    channel: The run's channel; saves stop waiting once it is aborted.
  """

  def __init__(
      self,
      num_learners: int,
      num_fragments: int,
      checkpoint_period: int,
      checkpoint_dir: str,
      channel: InterThreadChannel,
  ):
    self._manager = snapshot_lib.CausalSnapshotManager(num_learners, checkpoint_period)
    self._ack_window = num_fragments + 1  # Outer steps within which a learner that keeps up acks a snapshot.
    self._checkpoint_dir = checkpoint_dir
    self._channel = channel
    self._lock = threading.Lock()  # Guards the manager and the fields below.
    self._offline: set[int] = set()  # Reported failed and not rejoined yet.
    self._epochs = [0] * num_learners  # The membership epoch of each learner's incarnation the manager tracks.
    self._ended = False  # Flushed or closed: the manager takes no more events.
    self._skipped: set[int] = set()  # Checkpointable steps reached while an overdue snapshot was in progress.
    self._flushed: list[snapshot_lib.CausalSnapshot] = []
    self._saver = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="diloco_snapshot_saver")
    self.checkpointer: coordinated_checkpointing.OuterSyncerCheckpointer | None = None  # Set by the seed.

  def skipped(self, syncer_step: int) -> bool:
    """Whether the syncer took no snapshot at checkpointable step `syncer_step`; thread-safe.

    Known before the outer step is delivered, so before any learner crosses the step.
    """
    with self._lock:
      return syncer_step in self._skipped

  def on_decision(
      self,
      decision: policy_lib.QuorumDecision,
      fragments: dict[int, fragment_transfer.TransferFragment],
      take_copies: Callable[[], tuple[_OuterCopies, _OuterCopies]],
  ) -> None:
    """Records a decision's merged envelopes; after a checkpointable step, starts its snapshot unless one is overdue.

    Args:
      decision: The decision as merged.
      fragments: Learner -> its merged fragment, pulled onto the syncer: logged for the snapshots that need it.
      take_copies: Returns copies of the outer parameters and trace as of the decision, for its snapshot.
    """
    completed = []
    with self._lock:
      arrivals = {}
      for learner, envelope in sorted(decision.participating_envelopes.items()):
        epoch = decision.membership_epochs[learner]
        if learner in self._offline or epoch < self._epochs[learner]:
          continue  # Sent by an incarnation that failed since: omitted from every snapshot it had not acked.
        if epoch > self._epochs[learner]:  # A peer recovery that no seam reported.
          completed += self._manager.mark_learner_failed(learner)
          self._manager.mark_learner_rejoined(learner)
          self._epochs[learner] = epoch
        arrivals[learner] = envelope
      logged = {learner: fragments[learner] for learner in self._manager.copies_needed(arrivals)}
      completed += self._manager.record_quorum(decision.syncer_step, decision.fragment_id, arrivals, logged)
      if self._manager.is_checkpointable_step(decision.syncer_step):
        oldest = self._manager.in_progress_steps[:1]  # After `record_quorum`, which may complete it.
        if oldest and decision.syncer_step - oldest[0] > self._ack_window:
          self._manager.skip_snapshot(decision.syncer_step)
          self._skipped.add(decision.syncer_step)
          max_logging.log(
              f"Threaded DiLoCo: no snapshot at outer step {decision.syncer_step}: the snapshot of outer step"
              f" {oldest[0]} still waits for learners {sorted(self._manager.pending_acks(oldest[0]))}."
          )
        else:  # `take_copies` takes the syncer's lock, which is never held while taking this one.
          completed += self._manager.start_snapshot(decision.syncer_ts, *take_copies())
    self._save(completed)

  def learner_failed(self, learner_idx: int) -> None:
    """Omits a learner from every snapshot it has not acked, before it adopts a peer's state."""
    with self._lock:
      if self._ended or learner_idx in self._offline:
        return
      self._offline.add(learner_idx)
      completed = self._manager.mark_learner_failed(learner_idx)
    self._save(completed)

  def learner_rejoined(self, learner_idx: int, epoch: int) -> None:
    """Tracks a learner that recovered, in membership epoch `epoch`, in the snapshots that start from now on."""
    with self._lock:
      if self._ended or learner_idx not in self._offline:
        return
      self._manager.mark_learner_rejoined(learner_idx)
      self._offline.discard(learner_idx)
      self._epochs[learner_idx] = epoch

  def flush(self) -> None:
    """Finalizes the snapshots in progress once the budget is complete; `save_flushed` saves them."""
    with self._lock:
      self._ended = True
      self._flushed = self._manager.flush_at_end_of_training()

  def save_flushed(self) -> None:
    """Saves the flushed snapshots. Call it once every learner's saves are finalized: a flushed snapshot omits a
    learner it still waits for whose checkpoint is not (`OuterSyncerCheckpointer.save`)."""
    with self._lock:
      flushed, self._flushed = self._flushed, []
    for future in [self._saver.submit(self._save_one, snap) for snap in flushed]:
      future.result()

  def close(self) -> None:
    """Discards the snapshots in progress or never saved, finishes the pending saves, and closes the checkpointer."""
    with self._lock:
      self._ended = True
      self._manager.discard_in_progress()
      unsaved, self._flushed = self._flushed, []
    try:
      for snap in unsaved:
        snap.release()
      self._saver.shutdown()
    finally:
      if self.checkpointer is not None:
        self.checkpointer.close()

  def _save(self, completed: list[snapshot_lib.CausalSnapshot]) -> None:
    for snap in completed:
      self._saver.submit(self._save_or_abort, snap)

  def _save_or_abort(self, snap: snapshot_lib.CausalSnapshot) -> None:
    try:
      self._save_one(snap)
    except BaseException as e:  # pylint: disable=broad-exception-caught
      _abort(self._channel, e)

  def _save_one(self, snap: snapshot_lib.CausalSnapshot) -> None:
    """Saves `snap` once its outer copies are in and its learners' checkpoints are finalized, and releases it."""
    try:
      params, trace = snap.outer_params.wait(self._channel), snap.outer_trace.wait(self._channel)
      kept = self._without_lost_logs(snap)
      self._wait_for_learner_checkpoints(kept)
    except BaseException:
      snap.release()
      raise
    self.checkpointer.save(dataclasses.replace(kept, outer_params=params, outer_trace=trace))  # Releases `snap`.

  def _without_lost_logs(self, snap: snapshot_lib.CausalSnapshot) -> snapshot_lib.CausalSnapshot:
    """`snap` omitting every learner whose logged fragments were lost with its host, as if it failed at the step.

    Pulls are asynchronous: a host's loss shows once its fragment is waited for, and the outer step then merges without
    it (`OuterSyncer._without_lost_fragments`), possibly after the snapshot completed. The learner, taken offline,
    recovers from a peer, as a restart from the snapshot then has it do.
    """
    lost = set()
    for learner, updates in snap.inflight_log.items():
      try:
        jax.block_until_ready([update.payload for update in updates])
      except jax.errors.JaxRuntimeError as e:
        if not is_recoverable_slice_down_error(e):
          raise
        lost.add(learner)
    if not lost:
      return snap
    max_logging.log(f"Threaded DiLoCo: snapshot {snap.s_ckpt} omits learners {sorted(lost)}, whose host was lost.")
    return dataclasses.replace(
        snap,
        inflight_log={i: () if i in lost else updates for i, updates in snap.inflight_log.items()},
        ack_order_keys={i: key for i, key in snap.ack_order_keys.items() if i not in lost},
        failed_learners=snap.failed_learners | lost,
        unacked_at_flush=snap.unacked_at_flush - lost,
    )

  def _wait_for_learner_checkpoints(self, snap: snapshot_lib.CausalSnapshot) -> None:
    """Waits until every learner that acked `snap` has finalized its checkpoint at the snapshot step.

    Saved before them, `outer/<S>` could be finalized first, and a crash in between would leave an outer step that no
    restart resumes from (`coordinated_checkpointing.prepare_restart` refuses it). Learners the snapshot omits need no
    checkpoint; nor do those it still waited for at the end of training, whose saves `save_flushed` follows anyway.

    Raises:
      MailboxAborted: The run stopped meanwhile.
    """
    pending, delay = sorted(snap.ack_order_keys), _POLL_SECONDS / 2
    while True:
      pending = [
          i
          for i in pending
          if snap.s_ckpt not in coordinated_checkpointing.finalized_learner_steps(self._checkpoint_dir, i)
      ]
      if not pending:
        return
      self._channel.raise_if_aborted()
      time.sleep(delay)
      delay = min(2 * delay, _MAX_FINALIZE_POLL_SECONDS)


class OuterSyncer:
  """Runs the outer steps its policy decides: the Nesterov outer step on its target meshes.

  Every target mesh holds a copy of the outer state and runs its own outer step: the learners' colocated CPU meshes
  (every learner's with `threaded_diloco_replicate_outer_step`, else learner 0's), the mesh of a single dedicated
  syncer slice, or the stacked mesh of a dedicated syncer's cells, which runs one stacked outer step across them.

  It first seeds the outer state of every target from the startup handshake of the learner the policy picks, and takes
  that learner's merge plans. The policy then decides each outer step from the learners' messages. The syncer
  pulls the participants' fragments onto every target, releases their envelopes and hands the outer step to a worker,
  which updates the fragment's outer state on every target and sends every learner its result. Outer steps
  of one fragment run in order while those of different fragments may overlap, and each learner receives the results
  in outer-step order, as its policy reads them.

  With checkpointing, it reports every decision to its `SyncerSnapshots` and starts a snapshot after each
  checkpointable outer step, with copies of target 0's outer state (cell 0's on a stacked target). With `telemetry`, it
  hands every decision, as its outer step merged it, to it.
  """

  def __init__(
      self,
      config,
      policy: Policy,
      links: Sequence[SyncerLink],
      placement: syncer_mesh.SyncerPlacement | None,
      channel: InterThreadChannel,
      layout_check: TransferLayoutCheck,
      restore: RestorePoint | None = None,
      telemetry: OuterTelemetry | None = None,
  ):
    self.config = config
    self.links = list(links)  # A learner swaps its own in once resized (`replace_link`).
    self.channel = channel
    self.layout_check = layout_check  # Learners start once it holds the seed learner's transfer.
    self.num_learners = len(links)
    self.placement = placement  # None: colocated.
    self.stacked = placement is not None and placement.is_stacked
    # Per target, the learners it delivers to (a stacked target delivers cell i's result to learner i).
    if placement is None and config.threaded_diloco_replicate_outer_step:
      self.target_meshes, self._receivers = [link.cpu_mesh for link in links], [[i] for i in range(len(links))]
    elif placement is None:
      self.target_meshes, self._receivers = [links[0].cpu_mesh], [list(range(len(links)))]
    else:
      self.target_meshes = [placement.stacked_syncer_mesh if self.stacked else placement.per_learner_syncer_meshes[0]]
      self._receivers = [list(range(len(links)))]
    self.lockstep = policy.lockstep
    self.num_fragments = policy.cfg.num_fragments
    self.policy = policy.syncer(channel)
    self.timeout_seconds = wait_timeout(config)
    self._outer = {}  # (fragment_idx, target) -> TransferFragment on target_meshes[target].
    self._trace = {}
    self._merge_plans: tuple[outer_step.MergePlan, ...] = ()  # Per fragment, from the handshake.
    # fragment_idx -> (decision, per-target learner fragments, its telemetry's future or None) of the outer steps
    # waiting for that fragment's lock.
    self._ready = collections.defaultdict(collections.deque)
    self._undelivered = [{} for _ in links]  # learner -> {syncer_step: envelope} waiting for an earlier result.
    self._next_delivery = [0] * self.num_learners
    self._lock = threading.Lock()
    self._delivered = threading.Condition(self._lock)  # Notified whenever `_next_delivery` advances.
    self._fragment_locks = {f: threading.Lock() for f in range(config.num_diloco_fragments)}
    self._latest_ts = policy_lib.initial_syncer_timestamp(self.num_learners)  # Guarded by `_lock`.
    self._offline_counts = [0] * self.num_learners  # Times each learner went offline; guarded by `_lock`.
    self._retired: set[int] = set()  # Learners offline for good (`retire`); guarded by `_lock`.
    # Per-learner elasticity: a participant whose fragment is lost with its host recovers from a peer.
    self._drops_lost_fragments = elastic_utils.per_learner_elastic(config)
    self._error: BaseException | None = None
    self._workers = concurrent.futures.ThreadPoolExecutor(_OUTER_STEP_WORKERS, thread_name_prefix="diloco_syncer")
    self.snapshots: SyncerSnapshots | None = None  # Without checkpointing.
    # Snapshot copies: per fragment, its newest decided outer step (decision thread only), its newest outer step run,
    # and the copies due right after a given outer step of it (both guarded by `_lock`).
    self._last_decided: dict[int, int] = {}
    self._outer_done: dict[int, int] = {}
    self._copy_requests = collections.defaultdict(list)
    # Where the checkpointer assembles the outer state; it has the learner mesh's shape (the config rejects compact
    # syncer cells with checkpointing).
    self._checkpoint_mesh = placement.per_learner_syncer_meshes[0] if self.stacked else self.target_meshes[0]
    if config.enable_checkpointing:
      self.snapshots = SyncerSnapshots(
          self.num_learners, self.num_fragments, config.checkpoint_period, config.checkpoint_dir, channel
      )
    self._restore = restore  # None: the outer state is seeded from a learner's handshake.
    self.telemetry = telemetry
    self._seeded_at = 0.0  # Per the channel's clock; telemetry times outer steps from it.
    # The outer parameters at the restored step, for learners restored from checkpoints saved before a catch-up, until
    # every restored learner has started (`done_with_restored_outer`). Guarded by `_lock`.
    self.restored_outer: dict[int, fragment_transfer.TransferFragment] | None = None
    self._restored_outer_readers = set() if restore is None else set(restore.learner_metas)
    if restore is not None:
      self._latest_ts = restore.syncer_ts
      self._next_delivery = [restore.step + 1] * self.num_learners
      for learner in restore.omitted:  # Out of the quorums and snapshots until they recover from a peer.
        self.take_offline(learner)

  def run(self) -> None:
    """Blocks until every outer step of the policy's budget has been delivered; re-raises the first failure.

    Raises:
      TimeoutError: The learners' messages for the next outer step did not all arrive within the transport timeout.
    """
    with self._workers:
      try:
        self._seed()
        syncer_ts = self.latest_syncer_ts()  # The restored timestamp, if any.
        while not self.policy.is_complete(syncer_ts):
          self._wait_for_delivery_slot(policy_lib.completed_steps(syncer_ts.vector_ts.syncer_step))
          with self._lock:  # Before deciding: a participant that goes offline after the decision is told apart.
            offline_counts = tuple(self._offline_counts)
          decision = self.policy.select_next_quorum(syncer_ts, timeout=self.timeout_seconds)
          decided_at = self.channel.clock_fn()
          if decision is None:
            raise TimeoutError(
                f"The syncer got no fragment for outer step {syncer_ts.vector_ts.syncer_step + 1} from learners"
                f" {self._silent_learners(syncer_ts)} within {self.timeout_seconds} s."
            )
          with self._lock:
            self._latest_ts = decision.syncer_ts
          # Pulled before the next decision, which evicts (and so releases) this decision's envelopes.
          decision, pulled = self._pull(decision, offline_counts)
          self.policy.release_consumed(decision)
          if self.snapshots is not None:  # Before its outer step can deliver it, which may lead to rejoins.
            self._report(decision, pulled[0])
          # Queued in decision order; the outer step hands over the decision without the participants it drops.
          merged = None if self.telemetry is None else self.telemetry.record(decided_at - self._seeded_at)
          with self._lock:
            self._ready[decision.fragment_id].append((decision, pulled, merged))
          self._workers.submit(self._drain, decision.fragment_id)
          syncer_ts = decision.syncer_ts
        if self.snapshots is not None:
          self.snapshots.flush()
      except BaseException as e:  # pylint: disable=broad-exception-caught
        self._fail(e)
    if self._error is not None:
      raise self._error

  def latest_syncer_ts(self) -> CompositeTimestamp:
    """The timestamp after the newest outer step decided, published before its delivery. Thread-safe.

    A learner that recovers from a peer rejoins above everything it says the syncer merged from that learner.
    """
    with self._lock:
      return self._latest_ts

  def _report(
      self, decision: policy_lib.QuorumDecision, fragments: dict[int, fragment_transfer.TransferFragment]
  ) -> None:
    """Reports a decision to the snapshots, which may start a snapshot after a checkpointable outer step."""
    self._last_decided[decision.fragment_id] = decision.syncer_step
    self.snapshots.on_decision(decision, fragments, self._snapshot_copies)

  def _snapshot_copies(self) -> tuple[_OuterCopies, _OuterCopies]:
    """Copies of target 0's outer parameters and trace as of the newest decision, for its snapshot; decision thread."""
    copies = (_OuterCopies(self.num_fragments), _OuterCopies(self.num_fragments))
    due = []
    with self._lock:
      for f in range(self.num_fragments):
        last = self._last_decided.get(f)
        if last is None or self._outer_done.get(f) == last:
          due.append(f)
        else:  # Its worker copies it right after that outer step (`_copy_when_due`).
          self._copy_requests[f].append((last, copies))
    for f in due:  # Its outer steps so far have run, and no later one can until this thread decides it.
      self._copy_outer_state(f, copies)
    return copies

  def done_with_restored_outer(self, learner_idx: int) -> None:
    """Drops the restored outer parameters once every restored learner has started from its checkpoint. Thread-safe."""
    with self._lock:
      self._restored_outer_readers.discard(learner_idx)
      if not self._restored_outer_readers:
        self.restored_outer = None

  def _copy_when_due(self, fragment_idx: int, syncer_step: int) -> None:
    """After outer step `syncer_step` of the fragment, copies it for the snapshots that need it as of that step."""
    with self._lock:
      self._outer_done[fragment_idx] = syncer_step
      requests = self._copy_requests[fragment_idx]
      due = [copies for after, copies in requests if after == syncer_step]
      self._copy_requests[fragment_idx] = [(after, copies) for after, copies in requests if after != syncer_step]
    for copies in due:
      self._copy_outer_state(fragment_idx, copies)

  def _copy_outer_state(self, fragment_idx: int, copies: tuple[_OuterCopies, _OuterCopies]) -> None:
    """Fills target 0's outer parameters and trace of the fragment into a snapshot's copies, on the checkpoint mesh."""
    # Copies: the fragment's next outer step donates the trace, and the save may donate what it assembles from them.
    copies[0].fill(fragment_idx, _copy_onto(self._outer[(fragment_idx, 0)], self._checkpoint_mesh))
    copies[1].fill(fragment_idx, _copy_onto(self._trace[(fragment_idx, 0)], self._checkpoint_mesh))

  def replace_link(self, learner_idx: int, link: SyncerLink) -> None:
    """Carries learner `learner_idx`'s fragments over `link` from now on, once its mesh was resized; thread-safe.

    Its sends staged before still materialize from its snapshot store, which it relocated (`HostSnapshotStore`).
    """
    with self._lock:
      self.links[learner_idx] = link

  def take_offline(self, learner_idx: int) -> None:
    """Excludes learner `learner_idx` from quorums until it is marked online again, and from the snapshots it has not
    acked until it rejoins (`SyncerSnapshots.learner_rejoined`); thread-safe."""
    with self._lock:
      self._offline_counts[learner_idx] += 1
    self.policy.mark_learner_offline(learner_idx)
    if self.snapshots is not None:
      self.snapshots.learner_failed(learner_idx)

  def retire(self, learner_idx: int, min_quorum: int) -> bool:
    """Takes learner `learner_idx` offline for good, if the others can go on without it; thread-safe.

    They cannot if fewer of them remain than a quorum of `min_quorum` learners (0: any) needs, or none of them is
    online (those offline to recover need a peer to copy).

    Returns:
      Whether it took the learner offline.
    """
    offline = self.policy.offline_learners
    with self._lock:
      remaining = set(range(self.num_learners)) - self._retired - {learner_idx}
      if len(remaining) < max(1, min_quorum) or remaining <= offline:
        return False
      self._retired.add(learner_idx)
    self.take_offline(learner_idx)
    return True

  def _lost_with_host(self, learner: int, error: jax.errors.JaxRuntimeError) -> bool:
    """With per-learner elasticity, whether reading learner `learner`'s fragment failed as its host went down.

    The learner is then taken offline, and recovers from a peer once it notices (`_TrainLoop._receive`).
    """
    if not (self._drops_lost_fragments and is_recoverable_slice_down_error(error)):
      return False
    self.take_offline(learner)
    max_logging.log(f"Threaded DiLoCo: an outer step merges without learner {learner}, whose host is lost: {error}")
    return True

  def _fail(self, error: BaseException) -> None:
    with self._lock:
      if self._error is None:
        self._error = error
    _abort(self.channel, error)

  def _wait_for_delivery_slot(self, syncer_step: int) -> None:
    """Blocks until outer step `syncer_step` may be decided: until fewer than P earlier ones are still undelivered.

    Deciding outer step n evicts the results below n - P + 1 from the learners' mailboxes (each keeps one sync cycle
    for catch-up), so those must all have been delivered, or their delivery fails. A lockstep schedule guarantees it
    (a learner sends for outer step n only after applying them); a quorum can be decided faster than outer steps run.
    """
    with self._delivered:
      while min(self._next_delivery) < syncer_step - self.num_fragments + 1:
        self.channel.raise_if_aborted()
        self._delivered.wait(_POLL_SECONDS)

  def _silent_learners(self, syncer_ts: CompositeTimestamp) -> list[int]:
    """Learners that have no message the syncer has not merged yet."""
    merged = [max(syncer_ts.vector_ts.learner_step(i), INITIAL_STEP) for i in range(self.num_learners)]
    return [i for i in range(self.num_learners) if not self.channel.to_syncer[i].peek_all_since(merged[i])]

  def _seed(self) -> None:
    """Seeds every target's outer state from the initial fragments of the learner `select_init_learner` picks.

    A restarted run restores it from the checkpoint instead, taking only that learner's merge plans and layout. Then
    releases the handshakes and lets the learners start.

    Raises:
      TimeoutError: Too few learners sent their handshake to seed within the transport timeout.
    """
    decision = self.policy.select_init_learner(timeout=self.timeout_seconds)
    if decision is None:
      missing = sorted(set(range(self.num_learners)) - set(self.policy.startup_handshakes()))
      raise TimeoutError(
          f"The syncer got no startup handshake from learners {missing} within {self.timeout_seconds} s, too few to"
          " seed the outer state."
      )
    seed = decision.seed_learner
    handshake: Handshake = decision.handshakes[seed].payload
    self._merge_plans = handshake.merge_plans
    if self.snapshots is not None:  # Laid out as the seed learner's parameters, which every learner's match.
      self.snapshots.checkpointer = coordinated_checkpointing.OuterSyncerCheckpointer(
          self.config.checkpoint_dir,
          self.num_learners,
          self.config,
          handshake.transfer,
          handshake.abstract_params(),
          self._checkpoint_mesh,
      )
    if self._restore is not None:
      self._restore_outer_state()
    else:
      for fragment_idx in range(self.num_fragments):
        local = handshake.materialize(fragment_idx, self.links[seed].cpu_mesh)
        for target, mesh in enumerate(self.target_meshes):  # A stacked target holds one replica per cell.
          outer = self._onto(self.links[seed], local, mesh)
          self._outer[(fragment_idx, target)] = outer
          self._trace[(fragment_idx, target)] = _zeros_like(outer)
    # The seed learner's first train step, which starts once the seed is published, donates the parameters just read.
    jax.block_until_ready(self._outer)
    self.policy.release_handshakes(decision)
    self._seeded_at = self.channel.clock_fn()
    self.layout_check.set_seed(seed, handshake.transfer)
    source = f"learner {seed}" if self._restore is None else f"the checkpoint at outer step {self._restore.step}"
    max_logging.log(f"Threaded DiLoCo: outer state seeded from {source} (ready: {sorted(decision.handshakes)}).")

  def _restore_outer_state(self) -> None:
    """Restores every target's outer state, and has the policy replay the updates the checkpoint logged."""
    restore = self._restore
    restored = self.snapshots.checkpointer.restore(restore.step)
    for fragment_idx in range(self.num_fragments):
      for target, mesh in enumerate(self.target_meshes):  # A stacked target holds one replica per cell.
        self._outer[(fragment_idx, target)] = fragment_transfer.move_fragment(restored.outer_params[fragment_idx], mesh)
        # Each target's outer step donates its own trace.
        self._trace[(fragment_idx, target)] = _copy_onto(restored.outer_trace[fragment_idx], mesh)
    self.restored_outer = restored.outer_params
    replays = {i: restored.replay_schedule(i, meta.last_sent_order_key) for i, meta in restore.learner_metas.items()}
    self.policy.restore(restored.syncer_ts, replays)  # Before the first quorum, on the fresh channel.

  def _pull(
      self, decision: policy_lib.QuorumDecision, offline_counts: Sequence[int]
  ) -> tuple[policy_lib.QuorumDecision, list[dict[int, fragment_transfer.TransferFragment]]]:
    """The decision as merged, and per target the participants' fragments by learner (in lockstep, every learner).

    On a target that runs its own outer step, every fragment is on the target's mesh; on a stacked target, each
    learner's fragment is on its own cell. Each fragment is materialized once, on its learner's CPU devices (a pull
    extracts it from the staged snapshot there), and copied to where the targets need it. Not owned: on its learner's
    own colocated target it may be the learner's buffer, so nothing here may donate it (the outer step donates only its
    momentum trace, and stacking copies its inputs); the copies are new buffers.

    The decision merges without a participant whose fragment is lost: one that went offline after the decision (per
    `offline_counts`, the learners' `take_offline` counts before it) and released its envelope, or whose host went
    down (`_lost_with_host`).
    """
    pulled = [{} for _ in self.target_meshes]
    for learner, envelope in decision.participating_envelopes.items():
      try:
        link = self.links[learner]  # Read once: the learner swaps in another once resized.
        local = envelope.payload.materialize(decision.fragment_id, link.cpu_mesh, owned=False)
        copies = [
            self._onto(link, local, self.placement.target_mesh_for_learner(learner) if self.stacked else mesh)
            for mesh in self.target_meshes
        ]
      except SnapshotReleasedError:
        with self._lock:
          went_offline = self._offline_counts[learner] != offline_counts[learner]
        if not (went_offline or learner in self.policy.offline_learners):
          raise
        max_logging.log(f"Threaded DiLoCo: an outer step merges without learner {learner}, which went offline.")
        continue
      except jax.errors.JaxRuntimeError as e:
        if not self._lost_with_host(learner, e):
          raise
        continue
      for fragments, copy in zip(pulled, copies):
        fragments[learner] = copy
    if len(pulled[0]) < len(decision.participating_envelopes):
      decision = _merging_only(decision, list(pulled[0]))
    return decision, pulled

  @staticmethod
  def _onto(
      link: SyncerLink, fragment: fragment_transfer.TransferFragment, mesh: Mesh
  ) -> fragment_transfer.TransferFragment:
    """`fragment`, on the CPU devices of a learner's `link`, on syncer `mesh`: itself if already there, else a copy."""
    return fragment if mesh == link.cpu_mesh else link.to_syncer(fragment, mesh)

  def _drain(self, fragment_idx: int) -> None:
    """Runs fragment `fragment_idx`'s oldest pending outer step; its lock keeps the fragment's outer steps in order.

    Hands the decision as merged to its telemetry.
    """
    merged = None
    try:
      with self._fragment_locks[fragment_idx]:
        with self._lock:
          decision, pulled, merged = self._ready[fragment_idx].popleft()
        self.channel.raise_if_aborted()  # Skip the queued outer steps once the run has stopped.
        if self._drops_lost_fragments:
          decision, pulled = self._without_lost_fragments(decision, pulled)
        if merged is not None:
          merged.set_result(decision)
        self._outer_step(decision, pulled)  # Even without participants: it takes the snapshot copies due after it.
    except BaseException as e:  # pylint: disable=broad-exception-caught
      if merged is not None and not merged.done():
        merged.cancel()
      self._fail(e)

  def _without_lost_fragments(
      self, decision: policy_lib.QuorumDecision, pulled: list[dict[int, fragment_transfer.TransferFragment]]
  ) -> tuple[policy_lib.QuorumDecision, list[dict[int, fragment_transfer.TransferFragment]]]:
    """`decision` and `pulled` without the participants whose fragment failed to arrive because their host went down.

    Pulls are asynchronous, so a lost host shows when its fragments are waited for: here, off the decision thread.
    """
    lost = []
    for learner in decision.participating_envelopes:
      try:
        jax.block_until_ready([fragments[learner] for fragments in pulled])
      except jax.errors.JaxRuntimeError as e:
        if not self._lost_with_host(learner, e):
          raise
        lost.append(learner)
    if not lost:
      return decision, pulled
    kept = [learner for learner in decision.participating_envelopes if learner not in lost]
    return _merging_only(decision, kept), [{i: f for i, f in fragments.items() if i in kept} for fragments in pulled]

  def _outer_step(
      self, decision: policy_lib.QuorumDecision, pulled: list[dict[int, fragment_transfer.TransferFragment]]
  ) -> None:
    """Updates the decision's fragment on every target and sends the result to the learners."""
    for target, fragments in enumerate(pulled):
      key = (decision.fragment_id, target)
      step = self._stacked_step if self.stacked else self._tuple_step
      if decision.participating_envelopes:  # Else every participant went offline: the outer fragment stays as it is.
        self._outer[key], self._trace[key] = step(decision, self._outer[key], self._trace[key], fragments)
      if self.stacked:  # Learner i gets cell i's replica of the result: a view, no copy.
        results = enumerate(syncer_mesh.unstack_fragment_from_syncer_mesh(self._outer[key], self.placement))
      else:
        results = [(learner, self._outer[key]) for learner in self._receivers[target]]
      for learner, result in results:  # A plain fragment, not a mailbox `Releasable`: several mailboxes may hold it.
        self._deliver(learner, decision.envelope_for(learner, result))
    if self.snapshots is not None:
      self._copy_when_due(decision.fragment_id, decision.syncer_step)

  def _tuple_step(
      self,
      decision: policy_lib.QuorumDecision,
      outer: fragment_transfer.TransferFragment,
      trace: fragment_transfer.TransferFragment,
      fragments: dict[int, fragment_transfer.TransferFragment],
  ) -> tuple[fragment_transfer.TransferFragment, fragment_transfer.TransferFragment]:
    """The outer step of one target whose mesh holds every learner fragment."""
    lr, momentum = self.config.diloco_outer_lr, self.config.diloco_outer_momentum
    if self.lockstep:  # Kept apart: the weighted step's mean differs in the last bit for K not a power of two.
      learner_fragments = [fragments[i] for i in range(self.num_learners)]
      return fragment_transfer.nesterov_outer_step(outer, trace, learner_fragments, learning_rate=lr, momentum=momentum)
    # Arity K whatever the quorum: a missing learner's slot has weight 0 and holds the target's outer fragment (any value
    # on the right devices would do), so changing quorums reuse one executable.
    slots = [fragments[i] if i in fragments else outer for i in range(self.num_learners)]
    plan = self._merge_plans[decision.fragment_id]
    return outer_step.weighted_nesterov_outer_step(
        outer, trace, slots, decision.weights, learning_rate=lr, momentum=momentum, plan=plan
    )

  def _stacked_step(
      self,
      decision: policy_lib.QuorumDecision,
      outer: fragment_transfer.TransferFragment,
      trace: fragment_transfer.TransferFragment,
      fragments: dict[int, fragment_transfer.TransferFragment],
  ) -> tuple[fragment_transfer.TransferFragment, fragment_transfer.TransferFragment]:
    """The outer step across the cells of a stacked target, which hold learner i's fragment on cell i.

    As in the tuple step, a missing learner's slot has weight 0; it holds cell i's own replica of the outer fragment, so
    nothing crosses cells for it. The lockstep policy (uniform weights) takes this step too: the plain mean would need
    every fragment on every cell.
    """
    # Views of `outer`, which the step does not donate (it donates `trace`, of which no view exists); stacking copies.
    views = syncer_mesh.unstack_fragment_from_syncer_mesh(outer, self.placement)
    slots = [fragments[i] if i in fragments else views[i] for i in range(self.num_learners)]
    stacked = syncer_mesh.stack_fragments_on_syncer_mesh(slots, self.placement)
    return outer_step.stacked_weighted_nesterov_outer_step(
        outer,
        trace,
        stacked,
        decision.weights,
        learning_rate=self.config.diloco_outer_lr,
        momentum=self.config.diloco_outer_momentum,
        plan=self._merge_plans[decision.fragment_id],
    )

  def _deliver(self, learner_idx: int, envelope: Envelope) -> None:
    """Puts `envelope` in the learner's mailbox once every earlier outer step's result is there.

    Outer steps of different fragments can finish out of order, but a learner policy reads its updates in order.
    """
    with self._lock:
      undelivered = self._undelivered[learner_idx]
      undelivered[envelope.order_key] = envelope
      while (syncer_step := self._next_delivery[learner_idx]) in undelivered:
        if not self.channel.to_learner[learner_idx].put(undelivered.pop(syncer_step)):
          raise RuntimeError(f"Learner {learner_idx}'s mailbox evicted outer step {syncer_step} before its delivery.")
        self._next_delivery[learner_idx] += 1
        self._delivered.notify_all()


class _PeerRecoveryNeeded(Exception):
  """A learner's mailbox can no longer bring it up to date (`LearnerRecvResult.needs_peer_recovery`)."""


class _RunComplete(Exception):
  """The syncer decided its last outer step while a learner was recovering: the learner is done."""


class _ResizeDue(Exception):
  """At a step boundary of a downsized learner: enough of its slices are back for it to grow (`Learner._upsize`)."""


def learner_elastic_manager(config, learner_idx: int, mesh: Mesh) -> LearnerElasticManager | None:
  """Learner `learner_idx`'s elasticity over the slices of `mesh` with per-learner elasticity, else None.

  It trains on all of its slices, or on any count of them in `diloco_learner_allowed_slice_counts`.

  Raises:
    ValueError: An allowed count exceeds its slices, or does not divide its slice axis or batch.
  """
  if not elastic_utils.per_learner_elastic(config):
    return None
  slice_to_devices = pw_elastic.get_slice_to_devices(list(mesh.devices.flat))
  total = len(slice_to_devices)
  manager = LearnerElasticManager(
      learner_idx,
      mesh,
      slice_to_devices,
      config.diloco_learner_slice_axis,
      allowed_slice_counts={*config.diloco_learner_allowed_slice_counts, total},
      max_recoveries=config.elastic_max_retries,
      poll_interval_seconds=config.diloco_learner_slice_poll_seconds,
  )
  for count in manager.allowed_slice_counts:
    if mesh.shape[config.diloco_learner_slice_axis] * count % total:
      raise ValueError(
          f"Learner {learner_idx}'s {total} slices split its {config.diloco_learner_slice_axis!r} axis of size"
          f" {mesh.shape[config.diloco_learner_slice_axis]} unevenly: it cannot train on {count} of them."
      )
    make_learner_config(config, learner_idx, fractions.Fraction(count, total))  # Raises unless its batch divides.
  return manager


# A learner's jitted train step, `(state, batch) -> (state, metrics)`, and eval step, `(state, batch) -> metrics`.
TrainStep = Callable[[nnx.State, PyTree], tuple[nnx.State, PyTree]]
EvalStep = Callable[[nnx.State, PyTree], PyTree]


class _LoopParts(NamedTuple):
  """What a learner's train loops share until its mesh changes."""

  p_train_step: TrainStep
  p_eval_step: EvalStep | None
  transfer: fragment_transfer.FragmentTransfer
  data_iterator: coordinated_checkpointing.DataIterator
  data_loader: DataLoader
  eval_iterator: coordinated_checkpointing.DataIterator


def resize_train_data(
    config,
    mesh: Mesh,
    data_iterator: coordinated_checkpointing.DataIterator,
    eval_iterator: coordinated_checkpointing.DataIterator,
) -> tuple[coordinated_checkpointing.DataIterator, coordinated_checkpointing.DataIterator, DataLoader]:
  """`(data_iterator, eval_iterator, data_loader)` of a learner resized onto `mesh`, reading on from `data_iterator`.

  `config` is its resized config, with its batch. A Grain `ElasticIterator`'s position is one example index, valid for
  any batch (its checkpoint contract): the new iterator reads its data shard on from where `data_iterator` stopped,
  repeating and skipping nothing, and the old iterators are closed. Synthetic data has no position.
  """
  new_iterator, new_eval_iterator, data_loader, _ = train_utils.create_train_data(config, mesh, None, None)
  if config.dataset_type == "grain":  # The config allows only its ElasticIterator over one position with resizes.
    new_iterator.dataloader.set_state(data_iterator.dataloader.get_state())
    data_iterator.close()
    if eval_iterator is not None:
      eval_iterator.close()
  return new_iterator, new_eval_iterator, data_loader


class Learner:
  """Trains one DiLoCo replica on its slice; its policy decides when it sends, applies syncer updates and stops.

  Under `minimum_ready` it recovers from a peer, while the other learners keep going, after a slice-down of its own
  devices (with `elastic_enabled`), once its mailbox can no longer bring it up to date, or once the syncer took it
  offline (see the module docstring). Under `replay` it follows the replay protocol of `replay_policy` instead: it
  loses its state and rejoins from the donor state where its tape says, and hands its own state over where the tape
  has a peer rejoin from it.

  With `diloco_learner_allowed_slice_counts`, a slice-down that leaves it an allowed count of healthy slices shrinks
  it in place instead (`_downsize`), and it grows back at a step boundary once they return (`_upsize`): it stays
  online, with its own state and timestamp, on a mesh with a smaller `diloco_learner_slice_axis` and the batch to
  match, so that its steps' tokens (its token weights and the iso-tokens budget) follow its share of its slices.
  """

  def __init__(
      self,
      learner_idx: int,
      config,
      policy: Policy,
      link: SyncerLink,
      channel: InterThreadChannel,
      recorder: Any,
      train_step: Callable[..., Any],
      eval_step: Callable[..., Any],
      init_lock: threading.Lock,
      layout_check: TransferLayoutCheck,
      syncer: OuterSyncer,
      run_outputs: RunOutputs,
      coordinator: PeerRecoveryCoordinator | None,
      restore: RestorePoint | None,
  ):
    self.learner_idx = learner_idx
    self._run_config = config
    self.config = make_learner_config(config, learner_idx)
    self.link = link  # The learner's meshes, and how its fragments reach the syncer.
    self.mesh = link.mesh
    self._full_mesh = link.mesh  # Over all of its slices; an elastic resize changes `mesh`.
    self.channel = channel
    self.policy_config = policy.cfg
    self.policy = policy.learner(learner_idx, channel)
    # It loses its state and rejoins where its tape says (`replay_policy`), never on its own; whatever its own
    # failures, it does not recover (`elastic` is None).
    self.replay = policy.replay
    self.endpoint_mode = EndpointMode(config.diloco_endpoint_mode)
    self.timeout_seconds = wait_timeout(config)
    self.goodput_recorder = recorder  # The job's; recorded with by the learner that holds the run's outputs.
    self.train_step = train_step
    self.eval_step = eval_step
    self.init_lock = init_lock
    self.layout_check = layout_check
    self.syncer = syncer  # Takes this learner out of quorums and back; bounds the timestamp it rejoins with.
    self.run_outputs = run_outputs
    self.coordinator = coordinator  # None under a lockstep policy, whose learners cannot rejoin.
    self.elastic = learner_elastic_manager(config, learner_idx, link.mesh)  # None: a slice-down stops the run.
    self._offline = False  # Quarantined, until it rejoins.
    # Once set up: its train state's shardings on its mesh (a peer's state is copied onto them), its train step's state
    # and parameter shardings, and the 1-D order of its fragments on the wire, which a resize keeps.
    self._state_shardings = None
    self._jit_shardings = None
    self._wire: fragment_transfer.TransferLayout | None = None
    # Its jitted steps and transfer on its full mesh, which it uses again once it grows back.
    self._full_size_steps: tuple[TrainStep, EvalStep | None, fragment_transfer.FragmentTransfer] | None = None
    # With checkpointing, the run's checkpoint directory, its coordinated checkpointer while it runs, and the newest
    # snapshot step it saved (in any incarnation: a learner that recovers from a peer behind it crosses some of its
    # saved steps again).
    self.checkpoint_dir = config.checkpoint_dir if config.enable_checkpointing else None
    self.checkpointer: coordinated_checkpointing.LearnerCheckpointer | None = None
    self.saved_through = UNINITIALIZED_STEP if restore is None else restore.step
    self.restore = restore  # None: a new run.

  @property
  def tokens_per_step(self) -> int:
    """A step's tokens, which drive token weights and the iso_tokens budget: this learner's share of the global batch.

    Padding included (counting real tokens would sync every step's batch to the host); with batch rampup (which
    threaded DiLoCo rejects) it would overcount the early steps. On a resized mesh, its share of its slices' batch.
    """
    return self.config.global_batch_size_to_train_on * self.config.max_target_length

  @contextlib.contextmanager
  def on_mesh(self, rules=None):
    """Mesh and logical-axis-rule context for dispatching work on this learner's slice."""
    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(rules or self.config.logical_axis_rules):
      yield

  @contextlib.contextmanager
  def device_scope(self):
    """Makes a device of this learner's current mesh the calling thread's default device, for its eager work.

    Thread-local, whatever the process-wide default device: each of the learner's threads enters it (jit inside it).
    """
    with jax.default_device(self.mesh.devices.flat[0]):
      yield

  def may_recover(self, error: BaseException) -> bool:
    """Whether `error` may be a slice-down this learner recovers from (`admit_recovery` decides); counts nothing."""
    return self.elastic is not None and is_recoverable_slice_down_error(error)

  def admit_recovery(self, error: BaseException) -> bool:
    """Whether this learner recovers from `error`, one of at most `elastic_max_retries` slice-downs of its own."""
    return self.elastic is not None and self.elastic.admit_recovery(error)

  def may_downsize(self, error: BaseException) -> bool:
    """Whether, after `error` (one it recovers from), this learner first tries to go on in place on fewer slices."""
    if self.elastic is None or isinstance(error, _PeerRecoveryNeeded):
      return False
    return min(self.elastic.allowed_slice_counts) < len(self.elastic.active_slices)

  def may_upsize(self, returned: frozenset[int] | None = None) -> bool:
    """Whether this learner would train on a larger allowed count with its inactive slices `returned` (None: all) back."""
    if self.elastic is None:
      return False
    active = len(self.elastic.active_slices)
    back = self.elastic.total_slices - active if returned is None else len(returned)
    return max(n for n in self.elastic.allowed_slice_counts if n <= active + back) > active

  def withdraw(self) -> None:
    """Stops offering this learner's state to recovering peers, once it failed or finished."""
    if self.coordinator is not None:
      self.coordinator.withdraw(self.learner_idx)

  def quarantine(self, cause: BaseException) -> None:
    """Takes this learner out of the run until it recovers, without stopping the others.

    Called right after `withdraw`: then quorums stop waiting for it, and its unmerged sends are dropped (a decision
    that still merges one does without it, see `OuterSyncer._pull`); its mailbox keeps its watermark. Under a replay
    its updates stay in its mailbox, as it applies them after rejoining, and its sends are dropped first: the replay
    syncer, which merges the tape's envelopes by key, counts the failure only once its old life's envelopes are gone.
    """
    max_logging.log(f"Threaded DiLoCo: learner {self.learner_idx} goes offline to recover from {type(cause).__name__}.")
    self._offline = True
    if self.replay:
      self.channel.to_syncer[self.learner_idx].reset()
      self.syncer.take_offline(self.learner_idx)
    else:
      self.syncer.take_offline(self.learner_idx)
      self.channel.reset_participant(self.learner_idx)
    self.run_outputs.set_healthy(self.learner_idx, False)  # It releases the role once its loop has stopped.

  def retire(self, cause: exceptions.OutOfTrainingData) -> bool:
    """Takes this learner, out of training data, out of the run for good, if the others can go on without it.

    Under `minimum_ready` only (a lockstep or replayed learner cannot go offline), and only if enough learners remain
    (`OuterSyncer.retire`). Called right after `withdraw`: it goes offline as `quarantine` does, never to rejoin.

    Returns:
      Whether it retired; if not, `cause` ends the run.
    """
    if self.coordinator is None or self.replay:
      return False
    if not self.syncer.retire(self.learner_idx, self.policy_config.min_ready_learners):
      return False
    max_logging.log(f"Threaded DiLoCo: learner {self.learner_idx} goes offline for good, out of training data: {cause}")
    self.channel.reset_participant(self.learner_idx)  # Drops its unmerged sends.
    return True

  def _rejoin(self) -> None:
    self._offline = False
    self.syncer.policy.mark_learner_online(self.learner_idx)
    self.run_outputs.set_healthy(self.learner_idx, True)
    if self.syncer.snapshots is not None:
      self.syncer.snapshots.learner_rejoined(self.learner_idx, self.syncer.policy.membership_epochs[self.learner_idx])

  def _raise_if_stopped(self) -> None:
    """Ends a recovery: raises once the run is aborted, is complete, or has no learner left to recover from.

    Raises:
      MailboxAborted: The run was aborted.
      _RunComplete: The syncer decided its last outer step.
      RecoveryTimeoutError: Every learner is offline, so none can serve a peer recovery.
    """
    self.channel.raise_if_aborted()
    if self.syncer.policy.is_complete(self.syncer.latest_syncer_ts()):
      raise _RunComplete()
    if len(self.syncer.policy.offline_learners) == self.policy_config.num_learners:
      raise RecoveryTimeoutError(f"Learner {self.learner_idx} cannot recover: every learner is down.")

  def run(self) -> None:
    """Initializes the learner, then trains until the syncer completes its budget, recovering where it may.

    Any failure it does not recover from aborts the channel. With checkpointing, its coordinated checkpointer finishes
    its pending saves before it returns: the syncer saves its last snapshots once every learner's saves are finalized.
    """
    try:
      try:
        if self.checkpoint_dir is not None:
          self.checkpointer = coordinated_checkpointing.LearnerCheckpointer(
              self.checkpoint_dir, self.learner_idx, self.config
          )
        with self.device_scope():  # Entered again whenever the mesh changes.
          self._run()
      finally:
        if self.checkpointer is not None:
          self.checkpointer.close()
    except BaseException as e:
      _abort(self.channel, e)
      raise

  def _run(self) -> None:
    """Body of `run`: sets up this learner, then runs its train loop, and a new one after each recovery."""
    try:
      loop = self._set_up()
    except _RunComplete:
      return
    if self.restore is not None and self.learner_idx in self.restore.omitted:
      failure = _PeerRecoveryNeeded(f"Learner {self.learner_idx} was omitted from the checkpoint it restarts from.")
      self.quarantine(failure)  # Already offline; drops its handshake and its mailboxes' contents.
    else:
      failure = loop.run()
    while failure is not None:
      # Outside the `except` clause that caught `failure`, so that a failure of the recovery is not raised from it.
      try:
        loop = self._next_loop(loop, failure)
      except _RunComplete:
        loop.logger.flush_metrics_and_cleanup()  # Closes its TensorBoard writer.
        return
      except BaseException as e:  # pylint: disable=broad-exception-caught
        if not self.admit_recovery(e):  # E.g. its slices went down again while it recovered: it recovers again.
          raise
        failure = e
        continue
      failure = loop.run()

  def _next_loop(self, loop: "_TrainLoop", failure: BaseException) -> "_TrainLoop":
    """This learner's train loop after `loop` stopped for `failure`: resized in place, or recovered from a peer.

    A learner still online (it failed in its train loop, or while it resized in place) shrinks in place if it may and
    can, and else goes offline to recover.

    Raises:
      _RunComplete: The syncer decided its last outer step meanwhile.
    """
    if isinstance(failure, _ResizeDue):
      return self._upsize(loop)
    if not self._offline:
      resized = self._downsize(loop) if self.may_downsize(failure) else None
      if resized is not None:
        return resized
      self.quarantine(failure)
    return self._recover(loop, failure)

  def _set_up(self) -> "_TrainLoop":
    """`_start`, again after each slice-down of this learner's own devices it recovers from (`admit_recovery`).

    It goes offline (`quarantine`), waits until all of its slices are healthy (set up on fewer, its fragments would not
    have its full-size wire layout) and sets up again, still offline while it builds its state and compiles, so that
    quorums and the seed do not wait for it. It comes back right before its startup handshake (`_start`), as a learner
    that sets up late, which catches up from the newest P updates, or recovers from a peer if its mailbox reset dropped
    updates. One the restored snapshot omitted comes back through its peer recovery instead. A learner restored from its
    own checkpoint does not retry: the syncer replays its in-flight updates, which going offline would lose.

    Raises:
      _RunComplete: The syncer decided its last outer step while it waited for its slices.
    """
    retry = False
    while True:
      try:
        return self._start(retry)
      except BaseException as e:  # pylint: disable=broad-exception-caught
        restored = self.restore is not None and self.learner_idx not in self.restore.omitted
        if restored or not self.admit_recovery(e):
          raise
        failure = e
      # Outside the `except` clause that caught `failure`, so that a failure of the recovery is not raised from it.
      self.quarantine(failure)
      self.elastic.wait_for_slices(
          timeout=float(self.config.elastic_timeout_seconds),
          raise_if_aborted=self._raise_if_stopped,
          slice_counts=(self.elastic.total_slices,),
      )
      retry = True

  def _start(self, retry: bool = False) -> "_TrainLoop":
    """Sets up this learner's state, steps, transfers and logger; returns its train loop once the syncer has seeded.

    A restarted learner restores its train state and data iterator from its checkpoint, unless the snapshot omitted it.
    On a `retry` after a slice-down during its setup (`_set_up`), it is offline until right before its handshake.
    """
    config = self.config
    restored = self.restore is not None and self.learner_idx not in self.restore.omitted
    with self.on_mesh(), contextlib.ExitStack() as close_on_failure:
      # setup_train_loop is not safe to run concurrently; its Orbax loads (a warm start, LoRA adapters) take the
      # process-wide Orbax lock, as the other threads' coordinated checkpoints do. Held for the whole setup, as those
      # loads are deep inside it: a learner that sets up late (minimum_ready), or again after a slice-down, holds the
      # others' saves meanwhile.
      with self.init_lock, coordinated_checkpointing.orbax_process_lock():
        # Goodput of the setup is recorded once per job, by learner 0 on its first setup; its data loader's follows the
        # run's outputs.
        recorder = self.goodput_recorder if self.learner_idx == 0 and not retry else None
        setup = train_utils.setup_train_loop(config, recorder, mesh=self.mesh)
      _, _, state_mesh_shardings, _, _, lr_schedule, data_iterator, data_loader, rampup_manager, eval_iterator, state = (
          setup
      )
      # A setup that fails from here on closes them (e.g. Grain's workers): a retry builds new ones.
      close_on_failure.callback(train_utils.close_data_iterators, data_iterator, eval_iterator)
      params_shardings, state_mesh_shardings = sharding.maybe_update_params_sharding_with_opt(
          config, state_mesh_shardings
      )
      graphdef, state = nnx.split(state)
      p_train_step, p_eval_step = train_utils.jit_train_and_eval_step(
          config,
          graphdef,
          self.mesh,
          state,
          state_mesh_shardings,
          self.train_step,
          self.eval_step,
          eval_iterator,
          params_shardings,
      )
      if config.shard_optimizer_over_data:
        # Zero-1: move the state to the layout the train step was compiled for, as train_loop does. This must come
        # before FragmentTransfer is built, because it pins its apply outputs to the params' layout at build time.
        state = jax.device_put(state, state_mesh_shardings)
      meta = None  # Of the checkpoint it restores, if any.
      if restored:
        abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), state)
        state, meta = self.checkpointer.restore(self.restore.step, abstract, data_iterator)
      elif self.restore is not None:  # Omitted: its state comes from a peer, its data position from its own saves.
        self._restore_data_position(data_iterator)
      self._state_shardings = jax.tree.map(lambda x: x.sharding, state)
      self._jit_shardings = (state_mesh_shardings, params_shardings)
      self._check_slice_counts(state)
      params = nnx.state(state.model, nnx.Param)
      manipulator = FragmentedTreeManipulator.create(params, config)
      transfer = fragment_transfer.FragmentTransfer(manipulator, params, alpha=config.communication_overlapping_alpha)
      self._wire = transfer.wire_layout
      self._full_size_steps = (p_train_step, p_eval_step, transfer)
      snapshots = self._snapshot_store(transfer, params)
      if retry and self.restore is None:
        # Back online once it is all but set up, before its handshake: the seed may need it, if no other learner is up.
        self._rejoin()
      start_ts = self._handshake(params, manipulator, transfer)
      start_step, start_seen, start_last_sent = 0, INITIAL_STEP, UNINITIALIZED_STEP
      if meta is not None:
        start = self._resume(meta, state, manipulator)
        start_ts, start_seen = start.timestamp, start.syncer_seen_learner_step
        start_step, start_last_sent = meta.local_step, meta.last_sent_order_key
      logger = metric_logger.MetricLogger(config=config, learning_rate_schedule=lr_schedule)
      logger.write_setup_info_to_tensorboard(params)
      del params
      close_on_failure.pop_all()

    return _TrainLoop(
        self,
        state,
        p_train_step,
        p_eval_step,
        transfer,
        snapshots,
        data_iterator,
        data_loader,
        rampup_manager,
        eval_iterator,
        logger,
        start_ts,
        start_step=start_step,
        start_seen=start_seen,
        start_last_sent=start_last_sent,
    )

  def _resume(
      self, meta: coordinated_checkpointing.LearnerCheckpointMeta, state, manipulator: FragmentedTreeManipulator
  ) -> policy_lib.LearnerState:
    """Where this learner, restored from its checkpoint, starts once the syncer restored its outer state.

    A checkpoint saved before a catch-up is behind the restored step: the learner first overwrites every fragment with
    the restored outer parameters, which is the catch-up it skipped (`policy.restored_learner_state`).
    """
    saved = policy_lib.LearnerState(meta.timestamp, meta.syncer_seen_learner_step)
    start, overwrite = policy_lib.restored_learner_state(saved, self.learner_idx, self.restore.syncer_ts)
    if overwrite:
      params = nnx.state(state.model, nnx.Param)
      transfer = fragment_transfer.FragmentTransfer(manipulator, params)  # alpha = 0: an update replaces its fragment.
      for fragment_idx, fragment in self.syncer.restored_outer.items():
        # A copy: the syncer's outer state may share it, and the learner's steps donate what `apply` returns. (Syncer
        # cells that would need `SyncerLink.to_learner` to scatter results have no coordinated checkpoints.)
        params = transfer.apply(params, fragment_idx, _copy_onto(fragment, self.mesh))
      nnx.update(state.model, params)
    self.syncer.done_with_restored_outer(self.learner_idx)
    return start

  def _restore_data_position(self, data_iterator) -> None:
    """Moves the data iterator of a learner the restored snapshot omitted to its newest saved position.

    It resumes from a peer's state but keeps its own data shard, so it goes on from where its last checkpoint (at or
    before the restored step, e.g. one saved before it failed to ack) left its iterator, rather than from the start.
    """
    # `prepare_restart` deleted its steps after the restored one.
    steps = coordinated_checkpointing.finalized_learner_steps(self.checkpoint_dir, self.learner_idx)
    if steps and self.checkpointer.restore_data_iterator(steps[-1], data_iterator):
      max_logging.log(f"Threaded DiLoCo: learner {self.learner_idx} reads its data on from its checkpoint {steps[-1]}.")
    elif self.config.dataset_type == "grain":  # Only Grain iterators have a saved position.
      max_logging.warning(
          f"Threaded DiLoCo: learner {self.learner_idx}, omitted from the checkpoint at outer step"
          f" {self.restore.step}, has no saved data position at or before it: it reads its shard from the start again."
      )

  def _snapshot_store(self, transfer: fragment_transfer.FragmentTransfer, params) -> HostSnapshotStore | None:
    """In pull mode, a store for this learner's parameter snapshots on its CPU devices; None in push mode.

    The syncer pulls the fragment it merges from them; the policy's overlap bound caps the live copies.
    """
    if self.endpoint_mode is EndpointMode.PUSH:
      return None
    return HostSnapshotStore(transfer, params, self.link.cpu_mesh, self.policy_config.max_live_learner_messages)

  def _recover(self, loop: "_TrainLoop", failure: BaseException) -> "_TrainLoop":
    """Brings this quarantined learner back after `failure`; returns its next train loop.

    After a slice-down it waits until its smallest allowed count of slices is healthy (all of them by default), and
    trains on the largest allowed count of them: with all of its slices, its mesh, hence its compiled steps and
    transfer, are unchanged (as for an `elastic_retry` on the same slices); else they are built for its resized mesh.
    It copies the state of the most up-to-date healthy peer onto its mesh and rejoins from it: its train step count,
    and a timestamp above everything the syncer merged from it. It keeps its data position and logger; its snapshot
    store and prefetch thread are new.

    Under a replay it rejoins from the donor state of its tape instead (`_replayed_recovery`).

    Raises:
      _RunComplete: The syncer decided its last outer step meanwhile.
      RecoveryTimeoutError: Its slices or a donor did not come back in time.
    """
    if self.replay:
      result = self._replayed_recovery()
    else:
      if not isinstance(failure, _PeerRecoveryNeeded):
        timeout = float(self.config.elastic_timeout_seconds)
        self.elastic.wait_for_slices(timeout=timeout, raise_if_aborted=self._raise_if_stopped)
      if self.elastic is not None:
        self._adopt_mesh(self.elastic.mesh)
      with self.device_scope(), self.on_mesh():
        result = self.coordinator.recover(
            self.policy,
            self._state_shardings,
            self.syncer.latest_syncer_ts,
            timeout=self.timeout_seconds,
            raise_if_aborted=self._raise_if_stopped,
        )
    state = result.snapshot.train_state
    with self.device_scope(), self.on_mesh():
      parts = self._parts_on_mesh(loop, state)  # A replay learner has no elasticity: its mesh is unchanged.
      snapshots = self._snapshot_store(parts.transfer, nnx.state(state.model, nnx.Param))
    self._rejoin()
    max_logging.log(
        f"Threaded DiLoCo: learner {self.learner_idx} rejoins from learner {result.snapshot.donor_id}'s state at its"
        f" step {result.snapshot.step} (outer step {result.timestamp.vector_ts.syncer_step}) on mesh"
        f" {dict(self.mesh.shape)}."
    )
    return _TrainLoop(
        self,
        state,
        parts.p_train_step,
        parts.p_eval_step,
        parts.transfer,
        snapshots,
        parts.data_iterator,
        parts.data_loader,
        loop.rampup_manager,
        parts.eval_iterator,
        loop.logger,
        result.timestamp,
        start_step=result.snapshot.step,
        start_seen=result.syncer_seen_learner_step,
        start_last_sent=UNINITIALIZED_STEP,  # A new incarnation, whose order keys restart.
    )

  def _replayed_recovery(self) -> PeerRecoveryResult:
    """Under a replay: the donor state the tape rejoins this learner from, once its donor handed it over.

    A learner the tape never rejoins waits for the end of training instead. Unlike a live recovery, it needs no healthy
    peer meanwhile: its donor handed (or will hand) its state over as it passed through it.

    Raises:
      _RunComplete: The syncer decided its last outer step.
      MailboxAborted: The run was aborted.
      RecoveryTimeoutError: The copy of the donor's state did not arrive within the transport timeout.
    """

    def raise_if_stopped():
      self.channel.raise_if_aborted()
      if self.syncer.policy.is_complete(self.syncer.latest_syncer_ts()):
        raise _RunComplete()

    recovery = self.policy.scheduled_recovery
    while recovery is None:  # The tape never rejoins it: it is done once training completes.
      raise_if_stopped()
      time.sleep(_POLL_SECONDS)
    with self.on_mesh():
      # No deadline on the wait for the donor, which trains up to the recorded state for as long as the recorded
      # outage lasts; its own waits, bounded by the transport timeout, abort the run if it stalls.
      snapshot = self.coordinator.take_hand_over(
          recovery,
          self.learner_idx,
          self._state_shardings,
          copy_timeout=self.timeout_seconds,
          raise_if_aborted=raise_if_stopped,
      )
    timestamp, seen = self.policy.rejoin(snapshot.donor_ts)
    return PeerRecoveryResult(snapshot, timestamp, seen)

  def _downsize(self, loop: "_TrainLoop") -> "_TrainLoop | None":
    """Goes on in place on the largest allowed count of this learner's healthy slices, after a slice-down of its own.

    It keeps everything it holds, from its kept slices (`move_to_resized_mesh`): its state and timestamp as of its last
    step boundary (the step that failed is lost, and its batch skipped), and its staged sends, which the syncer may
    still merge. So it stays online, as the same incarnation, and its quorums and snapshots see no failure.

    Returns:
      Its next train loop, or None if it cannot (the syncer took it offline, no slice is down, fewer than its smallest
      allowed count are healthy, or something it holds was sharded over or lost with its lost slices): it then
      recovers from a peer.

    Raises:
      _RunComplete: The syncer decided its last outer step meanwhile.
    """
    before = self.elastic.active_slices
    if loop.state is None or self.learner_idx in self.syncer.policy.offline_learners:
      return None  # Its state moved in a resize that failed since, or the syncer took it offline.
    try:
      if not self.elastic.wait_for_slices(timeout=0.0, raise_if_aborted=self._raise_if_stopped) < before:
        return None
    except RecoveryTimeoutError:
      return None
    state = move_to_resized_mesh(loop.state, self.elastic.mesh, use_pathways=self._run_config.enable_single_controller)
    if state is None:
      return None
    loop.state = None  # Its buffers on the lost slices are freed with it.
    return self._resized_loop(loop, state)

  def _upsize(self, loop: "_TrainLoop") -> "_TrainLoop":
    """Grows this learner in place onto the largest allowed count of its healthy slices, at a step boundary.

    Its slices that came back join its mesh: it reshards its own state onto it, without going offline.

    Raises:
      _RunComplete: The syncer decided its last outer step meanwhile.
    """
    try:
      self.elastic.wait_for_slices(timeout=0.0, raise_if_aborted=self._raise_if_stopped)
    except RecoveryTimeoutError:  # One of its slices went down too: it notices it in its next step.
      pass
    state = move_to_resized_mesh(loop.state, self.elastic.mesh, use_pathways=self._run_config.enable_single_controller)
    if state is not None:
      loop.state = None  # Its old buffers are freed once copied.
    resized = None if state is None else self._resized_loop(loop, state)
    if resized is None:  # It lost a slice meanwhile, with a shard of its state or of a staged send.
      failure = _PeerRecoveryNeeded(f"Learner {self.learner_idx} lost a slice while it grew.")
      self.quarantine(failure)
      return self._recover(loop, failure)
    return resized

  def _resized_loop(self, loop: "_TrainLoop", state) -> "_TrainLoop | None":
    """The train loop going on from `loop` with `state`, already on the manager's (resized) mesh.

    Its staged sends move first, and the syncer reads them over its new link right after: until then a pull reads a
    send from where it was staged, e.g. from a lost host, which takes the learner offline.

    Returns None if its staged sends cannot move there.
    """
    mesh = self.elastic.mesh
    link = self.link if mesh == self.mesh else self.link.resized(mesh)
    if loop.snapshots is not None:
      move = functools.partial(move_to_resized_mesh, use_pathways=self._run_config.enable_single_controller)
      with jax.default_device(mesh.devices.flat[0]), jax.set_mesh(mesh):
        if not loop.snapshots.relocate(nnx.state(state.model, nnx.Param), link.cpu_mesh, move):
          return None
    self._adopt_mesh(mesh, link)
    with self.device_scope(), self.on_mesh():
      parts = self._parts_on_mesh(loop, state)
    max_logging.log(
        f"Threaded DiLoCo: learner {self.learner_idx} trains on slices {sorted(self.elastic.active_slices)} (mesh"
        f" {dict(self.mesh.shape)}, token fraction {self.elastic.token_fraction}) from its step {loop.steps_run}."
    )
    return _TrainLoop(
        self,
        state,
        parts.p_train_step,
        parts.p_eval_step,
        parts.transfer,
        loop.snapshots,
        parts.data_iterator,
        parts.data_loader,
        loop.rampup_manager,
        parts.eval_iterator,
        loop.logger,
        loop.ts,
        start_step=loop.steps_run,
        start_seen=loop.seen,
        start_last_sent=loop.last_sent,
    )

  def _adopt_mesh(self, mesh: Mesh, link: SyncerLink | None = None) -> None:
    """Trains on `mesh`, a resize of its full mesh along its slice axis, from now on: its batch and `link` follow.

    `link` (None: built here) carries its fragments to the syncer from now on.
    """
    if mesh == self.mesh:
      return
    axis = self._run_config.diloco_learner_slice_axis
    fraction = fractions.Fraction(mesh.shape[axis], self._full_mesh.shape[axis])
    self.config = make_learner_config(self._run_config, self.learner_idx, fraction)
    self.mesh = mesh
    self._state_shardings = shardings_on_mesh(self._state_shardings, mesh)
    self.link = self.link.resized(mesh) if link is None else link
    self.syncer.replace_link(self.learner_idx, self.link)

  def _parts_on_mesh(self, loop: "_TrainLoop", state) -> "_LoopParts":
    """`loop`'s jitted steps, transfer and train data, built again if this learner's mesh is no longer `loop`'s.

    The model holds its mesh, so its graphdef is built again (abstractly) from `state` (concrete or abstract, on the
    learner's mesh); back on its full mesh, its first compiled steps and transfer serve again. The fragmenter is kept,
    so fragments keep their entries, and the transfer keeps the learner's full-size wire layout. The train data goes on
    from `loop`'s position (`resize_train_data`).
    """
    if self.mesh == loop.transfer.mesh:
      return _LoopParts(
          loop.p_train_step, loop.p_eval_step, loop.transfer, loop.data_iterator, loop.data_loader, loop.eval_iterator
      )
    config, mesh = self.config, self.mesh
    # Under the setup lock: like setup_train_loop, which another learner may be running, this is not thread-safe.
    with self.init_lock:
      data_iterator, eval_iterator, data_loader = resize_train_data(config, mesh, loop.data_iterator, loop.eval_iterator)
      if mesh == self._full_mesh:
        p_train_step, p_eval_step, transfer = self._full_size_steps
      else:
        init_state_fn, _ = train_utils.create_init_state_fn(config, mesh)
        graphdef = nnx.graphdef(nnx.eval_shape(init_state_fn))
        shardings = (s if s is None else shardings_on_mesh(s, mesh) for s in self._jit_shardings)
        state_shardings, params_shardings = shardings
        p_train_step, p_eval_step = train_utils.jit_train_and_eval_step(
            config,
            graphdef,
            mesh,
            state,
            state_shardings,
            self.train_step,
            self.eval_step,
            eval_iterator,
            params_shardings,
        )
        params = nnx.state(state.model, nnx.Param)
        transfer = fragment_transfer.FragmentTransfer(
            loop.transfer.manipulator, params, alpha=config.communication_overlapping_alpha, wire=self._wire
        )
    return _LoopParts(p_train_step, p_eval_step, transfer, data_iterator, data_loader, eval_iterator)

  def _check_slice_counts(self, state) -> None:
    """Fails fast unless every state dimension sharded over the slice axis divides on each allowed count of slices.

    Raises:
      ValueError: A dimension does not divide.
    """
    if self.elastic is None:
      return
    axis = self.config.diloco_learner_slice_axis
    for count in self.elastic.allowed_slice_counts:
      sizes = {**self.mesh.shape, axis: self.mesh.shape[axis] * count // self.elastic.total_slices}
      for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]:
        for dim, entry in zip(leaf.shape, leaf.sharding.spec):
          axes = (entry,) if isinstance(entry, str) else entry if isinstance(entry, tuple) else ()
          if axis in axes and dim % math.prod(sizes[a] for a in axes):
            raise ValueError(
                f"Learner {self.learner_idx} cannot train on {count} of its slices: {jax.tree_util.keystr(path)} has"
                f" shape {leaf.shape} with sharding {leaf.sharding.spec}, which then splits its size {dim} unevenly"
                " (diloco_learner_allowed_slice_counts)."
            )

  def _handshake(
      self, params, manipulator: FragmentedTreeManipulator, transfer: fragment_transfer.FragmentTransfer
  ) -> CompositeTimestamp:
    """Sends this learner's startup handshake and waits until the syncer has seeded the outer state.

    Any learner may seed it, so each lends its parameters (`Handshake`) and sends the merge plans, which every learner
    resolves alike: their layouts match.

    Returns:
      The timestamp the learner starts from: that of a learner the syncer acknowledged at startup.
    """
    num_fragments = self.policy_config.num_fragments
    # A plan depends only on the fragment's keys, which an abstract evaluation gives without extracting anything.
    plans = tuple(
        outer_step.resolve_merge_plan(
            self.config, manipulator, jax.eval_shape(functools.partial(transfer.extract, fragment_idx=f), params)
        )
        for f in range(num_fragments)
    )
    timestamp = policy_lib.initial_learner_timestamp(self.policy_config.num_learners, self.learner_idx, num_fragments)
    handshake = Handshake(transfer, plans, params)
    self.channel.to_syncer[self.learner_idx].put(Envelope(self.learner_idx, INITIAL_STEP, timestamp, handshake))
    try:
      self.layout_check.wait_for_seed(self.learner_idx, transfer, self.channel, self.timeout_seconds)
    finally:
      handshake.release()  # The syncer read it, if this learner seeds, before publishing the seed.
    return policy_lib.startup_learner_timestamp(self.policy_config.num_learners, self.learner_idx, num_fragments)


class _UpdatePrefetcher:
  """Moves a learner's syncer updates onto its devices as they arrive, ahead of their apply, until stopped.

  Reads the learner's mailbox in key order and holds at most `capacity` moved updates. An update evicted before it was
  read is skipped: a learner that fell more than a sync cycle behind applies only the newest P updates (see
  `policy.LearnerPolicyBase`). `take` drops the held updates the learner skips, and copies an update itself if the
  mailbox evicted it after the learner policy handed it out but before this thread read it.

  Args:
    channel: The run's channel.
    learner_idx: The learner.
    move: Copies an update onto the learner's devices.
    capacity: Most moved updates held.
    start_key: The last outer step the learner applied before it started (or rejoined); the thread reads past it.
    may_recover: Whether the learner may recover from a failure of this thread, which then only hands it over.
  """

  def __init__(
      self,
      channel: InterThreadChannel,
      learner_idx: int,
      move: Callable[[fragment_transfer.TransferFragment], fragment_transfer.TransferFragment],
      capacity: int,
      *,
      start_key: int,
      may_recover: Callable[[BaseException], bool],
  ):
    self._channel = channel
    self._mailbox = channel.to_learner[learner_idx]
    self._move = move
    self._capacity = capacity
    self._may_recover = may_recover
    self._cv = threading.Condition()
    self._held: dict[int, fragment_transfer.TransferFragment] = {}  # Outer step -> its result, moved.
    self._last_read = start_key  # The newest outer step read from the mailbox; only this thread writes it.
    self._stop = threading.Event()

  def stop(self) -> None:
    """Ends `run` within `_POLL_SECONDS`."""
    self._stop.set()

  def run(self) -> None:
    """Body of the prefetch thread; a failure aborts the channel, unless the learner may recover from it.

    The learner thread raises the failure (`take`, or at its next step boundary) and recovers or aborts.
    """
    try:
      while not self._stop.is_set():
        with self._cv:  # Room first, then read: the mailbox may evict while this thread waits for the learner.
          while len(self._held) >= self._capacity:
            if self._stop.is_set():
              return
            self._channel.raise_if_aborted()
            self._cv.wait(_POLL_SECONDS)
        if not self._mailbox.wait_for_key(self._last_read, timeout=_POLL_SECONDS):
          continue
        pending = self._mailbox.peek_all_since(self._last_read)
        if not pending:  # Evicted since the wait.
          continue
        fragment = self._move(pending[0].payload)
        with self._cv:
          self._held[pending[0].order_key] = fragment
          self._last_read = pending[0].order_key
          self._cv.notify_all()
    except BaseException as e:
      if not self._may_recover(e):
        _abort(self._channel, e)
      raise

  def take(self, envelope: Envelope, prefetch_future: concurrent.futures.Future) -> fragment_transfer.TransferFragment:
    """The update `envelope` carries, on the learner's devices. Updates are taken in ascending order.

    Raises:
      BaseException: The prefetch thread's failure, or `MailboxAborted` once the run stops.
    """
    key = envelope.order_key
    with self._cv:
      while True:
        for skipped in [k for k in self._held if k < key]:
          del self._held[skipped]
        self._cv.notify_all()
        if self._last_read >= key:
          break
        if prefetch_future.done():
          raise prefetch_future.exception() or RuntimeError("The prefetch thread ended early.")
        self._channel.raise_if_aborted()
        self._cv.wait(_POLL_SECONDS)
      fragment = self._held.pop(key, None)
    if fragment is None:  # Read past by the prefetch thread: evicted after the policy handed it out.
      fragment = self._move(envelope.payload)
    return fragment


class _TrainLoop:
  """One learner's training loop, with a prefetch thread for syncer updates and a metrics-logging thread.

  A learner runs one from its start, and a new one after each recovery (`Learner._recover`) or resize, from
  `start_step` steps, timestamp `start_ts`, `start_seen` (`LearnerRecvResult.syncer_seen_learner_step`) and
  `start_last_sent`, the order key of the last envelope it sent (`UNINITIALIZED_STEP` if none). While the learner trains
  on fewer slices than it may, a helper thread checks whether its other slices are back.

  With checkpointing, it saves the coordinated checkpoint of every snapshot step it crosses, as of that step
  (`policy.LearnerCheckpointSchedule`), with the position of its data iterator.
  """

  def __init__(
      self,
      learner: Learner,
      state,
      p_train_step,
      p_eval_step,
      transfer: fragment_transfer.FragmentTransfer,
      snapshots: HostSnapshotStore | None,
      data_iterator: coordinated_checkpointing.DataIterator,
      data_loader,
      rampup_manager,
      eval_iterator,
      logger: metric_logger.MetricLogger,
      start_ts: CompositeTimestamp,
      *,
      start_step: int,
      start_seen: int,
      start_last_sent: int,
  ):
    self.learner = learner
    self.config = learner.config
    self.state = state
    self.p_train_step = p_train_step
    self.p_eval_step = p_eval_step
    self.transfer = transfer
    self.snapshots = snapshots  # None: push mode, the learner sends the fragment its send is merged for.
    self.data_iterator = data_iterator  # What `data_loader` reads; its position is checkpointed.
    self.data_loader = data_loader
    self.rampup_manager = rampup_manager
    self.eval_iterator = eval_iterator
    self.logger = logger
    self.start_ts, self.start_step, self.start_seen = start_ts, start_step, start_seen
    self.start_last_sent = self.last_sent = start_last_sent
    self.schedule = None  # Without checkpointing.
    if learner.checkpointer is not None:
      self.schedule = policy_lib.LearnerCheckpointSchedule(learner.config.checkpoint_period, start_last_sent)
    # Holds up to tau syncer updates, already on the learner's devices, until they are applied.
    capacity = max(1, learner.policy_config.overlap_steps)
    self.prefetcher = _UpdatePrefetcher(
        learner.channel,
        learner.learner_idx,
        learner.link.to_learner,
        capacity,
        start_key=max(start_ts.vector_ts.syncer_step, INITIAL_STEP),
        may_recover=learner.may_recover,
    )
    self.log_futures = collections.deque()
    # is_training -> (completion time, step) of the last logged step; only touched on the logging thread.
    self._last_completion: dict[bool, tuple[datetime.datetime, int]] = {}
    # Each pool starts its thread on the first submit.
    name = f"diloco_learner_{learner.learner_idx}"
    self.log_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"{name}_log")
    self.prefetch_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"{name}_prefetch")
    self.probe_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"{name}_probe")
    self._probe: concurrent.futures.Future | None = None  # Of the learner's inactive slices' health.
    self._next_probe = -math.inf  # When the next one may start, per the channel's clock.

  def run(self) -> BaseException | None:
    """Trains until the syncer completes its budget or the learner retires (returns None), or until a failure the
    learner recovers from.

    That failure, an admitted slice-down of the learner's own devices or `_PeerRecoveryNeeded`, is returned once the
    learner is quarantined (unless it may first go on in place on fewer slices, `Learner.may_downsize`) and its helper
    threads are stopped; so is `_ResizeDue`, once enough of its slices are back. A learner out of training data
    retires if it may (`Learner.retire`). Any other failure aborts the channel so that the other threads stop. Either
    way the learner then releases the run's outputs if it holds them.
    """
    learner, failure = self.learner, None
    with self.log_pool, self.prefetch_pool, learner.device_scope():
      prefetch_future = self.prefetch_pool.submit(self._prefetch)
      try:
        self._train(prefetch_future)
      except BaseException as e:  # pylint: disable=broad-exception-caught
        learner.withdraw()  # At once: no peer may copy its state from now on.
        if isinstance(e, exceptions.OutOfTrainingData) and learner.retire(e):
          pass  # It is done, as at the end of the budget; the others go on.
        elif not (isinstance(e, (_PeerRecoveryNeeded, _ResizeDue)) or learner.admit_recovery(e)):
          _abort(learner.channel, e)
          raise
        else:
          if not (isinstance(e, _ResizeDue) or learner.may_downsize(e)):
            learner.quarantine(e)
          failure = e
      finally:
        learner.withdraw()
        self.prefetcher.stop()
        self.probe_pool.shutdown(wait=False, cancel_futures=True)  # A health check still running ends on its own.
        if failure is None:
          self._log(self.logger.flush_metrics_and_cleanup)
        elif not isinstance(failure, (_PeerRecoveryNeeded, _ResizeDue)):  # Else its devices are healthy.
          self._log(self._drop_buffered_metrics)
    if failure is None:
      self._check_logging(wait=True)
      learner.run_outputs.set_healthy(learner.learner_idx, False)  # It writes nothing more.
    else:
      self._raise_unexplained_logging_failure()
    learner.run_outputs.release(learner.learner_idx)
    return failure

  def _raise_unexplained_logging_failure(self) -> None:
    """Raises a failure of the logging thread that a slice-down of the learner's own devices does not explain."""
    errors = [future.exception() for future in self.log_futures]
    self.log_futures.clear()
    for error in errors:
      if error is not None and not self.learner.may_recover(error):
        raise error

  def _prefetch(self) -> None:
    with self.learner.device_scope():  # The prefetch thread does not inherit the learner thread's.
      self.prefetcher.run()

  def _drop_buffered_metrics(self) -> None:
    """Drops the metrics the logger holds back (on devices the learner may have lost); it logs again once recovered."""
    self.logger.buffered_metrics.clear()
    self.logger.reset_eval_metrics()

  def _params(self):
    return nnx.state(self.state.model, nnx.Param)

  def _train(self, prefetch_future: concurrent.futures.Future) -> None:
    """Train steps, each followed by its send and the syncer updates due after it, as the learner policy schedules.

    The policy decides whether another step may run and when training ends: once the syncer has completed its budget,
    never on a local step count. Steps are counted by this loop rather than read from the optimizer's step count
    (which SPMD DiLoCo uses); the two agree because every train step advances the optimizer by one, and a recovered
    learner starts from its donor's count. The policy's clock entry of the learner, from which its sends are scheduled,
    restarts from the syncer's record instead (`policy.rejoin_from_peer`).

    While the learner holds the run's outputs (`RunOutputs`), it drives the run's profiler, records goodput and writes
    its run-level metrics, by run step.
    """
    config, learner = self.config, self.learner
    profiler_ = learner.run_outputs.profiler
    # Coordination state of this thread: the learner's timestamp, the latest of its steps the syncer merged, how many
    # fragments it sent and how many steps its state holds.
    # Its sends so far (a push learner's k-th send carries the fragment of outer step k): those before its checkpoint.
    sbs = learner.policy_config.steps_between_syncs
    sent = 0 if self.start_last_sent < 0 else (self.start_last_sent + 1) // sbs
    self.ts, self.seen, self.num_sent = self.start_ts, self.start_seen, sent
    step = self.steps_run = self.start_step
    self._log(self._reset_step_timer, True, step - 1)
    with learner.on_mesh():
      result = self._receive(prefetch_future)
    while result.may_start_next_step:
      learner.channel.raise_if_aborted()
      self._raise_helper_failure(prefetch_future)
      if self._upsize_due():
        raise _ResizeDue()
      run_step = self._claim_run_outputs()  # None unless it holds the run's outputs.
      recorder = None if run_step is None else learner.goodput_recorder
      if run_step is not None:
        profiler_.maybe_activate_profiler(run_step, self.state)
      with jax.profiler.StepTraceAnnotation(f"train_learner_{learner.learner_idx}", step_num=step):
        batch = self.data_loader.load_next_batch(rampup_manager=self.rampup_manager)
        with maybe_record_goodput(recorder, GoodputEvent.STEP, run_step), learner.on_mesh():
          self.state, metrics = self.p_train_step(self.state, batch)
      # Still on device: the syncer's telemetry reads it (`OuterTelemetry`). Taken before the logging thread moves the
      # step's metrics to the host in place.
      step_metrics = {weighted_metrics.LOSS_METRIC: metrics["scalar"][weighted_metrics.LOSS_METRIC]}
      self.ts = policy_lib.after_learner_step(self.ts, learner.learner_idx, learner.tokens_per_step)
      # Every step, as in train_loop: the logger applies `log_period` itself and checks every loss for NaN/Inf. Logged
      # before the receive, which may wait long, e.g. after the last lockstep step for the syncer's budget.
      self._log(self._write_metrics, metrics, step, True, run_step)
      self._check_logging()

      self.steps_run = step + 1
      with learner.on_mesh():
        if learner.policy.should_send_after_step(self.ts.vector_ts.learner_step(learner.learner_idx)):
          self._send(step_metrics)
        result = self._receive(prefetch_future)

      # The same eval cadence as train_loop.
      if config.eval_interval > 0 and step >= config.eval_start_step:
        if (step - config.eval_start_step) % config.eval_interval == 0:
          self._eval()
      if run_step is not None:
        profiler_.maybe_deactivate_profiler(run_step, self.state)
      step += 1

  def _claim_run_outputs(self) -> int | None:
    """Hands the run's outputs over at this step boundary (`RunOutputs`); the run step of the next step if it holds them.

    Its data loader records the goodput of data loading while it holds them.
    """
    learner = self.learner
    if learner.run_outputs.must_release(learner.learner_idx):
      self._check_logging(wait=True)  # Its writes of earlier run steps come before the next holder's.
      learner.run_outputs.release(learner.learner_idx)
    run_step = learner.run_outputs.claim(learner.learner_idx)
    self.data_loader.goodput_recorder = None if run_step is None else learner.goodput_recorder
    return run_step

  def _upsize_due(self) -> bool:
    """At a step boundary: whether slices of this downsized learner came back, so that it may grow.

    The health checks (`LearnerElasticManager.probe_inactive_slices`) run off the learner thread, one at a time and at
    most every `diloco_learner_slice_poll_seconds`.
    """
    learner = self.learner
    if not learner.may_upsize():
      return False
    if self._probe is not None and self._probe.done():
      probe, self._probe = self._probe, None
      try:
        returned = probe.result()
      except jax.errors.JaxRuntimeError as e:  # The check itself hit a slice still down: none is back.
        if not is_recoverable_slice_down_error(e):
          raise
        returned = frozenset()
      if learner.may_upsize(returned):
        return True
    now = learner.channel.clock_fn()
    if self._probe is None and now >= self._next_probe:
      self._next_probe = now + self.config.diloco_learner_slice_poll_seconds
      self._probe = self.probe_pool.submit(learner.elastic.probe_inactive_slices)
    return False

  def _raise_helper_failure(self, prefetch_future: concurrent.futures.Future) -> None:
    """Raises a failure of the prefetch thread (e.g. a slice-down of the learner's devices) or of the logging thread."""
    if prefetch_future.done():
      raise prefetch_future.exception() or RuntimeError("The prefetch thread ended early.")
    self._check_logging()

  def _serve(self) -> None:
    """Offers the learner's state, which its timestamp describes, to recovering peers (`PeerRecoveryCoordinator`).

    Under a replay, hands it over to each peer its tape rejoins from this state instead; the policy holds the learner
    here (no step, no update) until then.
    """
    learner = self.learner
    if learner.replay:
      for recovery in learner.policy.donations_due(self.ts):
        learner.coordinator.hand_over(
            recovery, learner.learner_idx, self.ts, self.steps_run, self.state, learner.link.cpu_mesh
        )
        learner.policy.donation_complete(recovery)
    elif learner.coordinator is not None:
      learner.coordinator.serve(learner.learner_idx, self.ts, self.steps_run, self.state, learner.link.cpu_mesh)

  def _send(self, step_metrics: StepMetrics) -> None:
    """Posts the learner's parameters and `step_metrics` for the step it just ran, stamped with its timestamp after it.

    Push (lockstep only): every learner's k-th send is merged by outer step k, so the learner sends that step's
    fragment. Pull: it stages a copy of its parameters, from which the syncer pulls the fragment of whichever outer step
    merges this send; the copy is dispatched before the next train step donates the parameters.
    """
    learner = self.learner
    if self.snapshots is None:
      f = policy_lib.fragment_for_syncer_step(self.num_sent, learner.policy_config.num_fragments)
      fragment = fragment_transfer.move_fragment(self.transfer.extract(self._params(), f), learner.link.cpu_mesh)
      payload = MaterializedMessage(f, fragment, step_metrics)
    else:
      payload = self.snapshots.stage(self.ts.vector_ts.learner_step(learner.learner_idx), self._params(), step_metrics)
    envelope = policy_lib.learner_envelope(learner.learner_idx, self.ts, payload)
    if not learner.channel.to_syncer[learner.learner_idx].put(envelope):
      raise RuntimeError(
          f"Learner {learner.learner_idx}'s send for its step {envelope.order_key} is below its mailbox's watermark."
      )
    self.num_sent += 1
    self.last_sent = envelope.order_key
    if self.schedule is not None:
      self.schedule.record_send(envelope)

  def _receive(self, prefetch_future: concurrent.futures.Future) -> policy_lib.LearnerRecvResult:
    """Applies the syncer updates the learner policy hands out, in order, until the next step may run or training ends.

    Blocks while a due update has not arrived, while the learner is at its overlap bound, and after its last lockstep
    step until the syncer completes its budget.

    Once its updates are applied it serves recovering peers, also every `_SERVE_SECONDS` while it waits, when it also
    checks its helper threads, so that it notices a slice-down of its own devices.

    Raises:
      TimeoutError: No syncer update arrived within the transport timeout while waiting.
      _PeerRecoveryNeeded: The mailbox can no longer bring the learner up to date (it was cleared), or the syncer took
        the learner offline (it could not read the learner's fragment).
    """
    learner = self.learner
    clock, timeout = learner.channel.clock_fn, learner.timeout_seconds
    result = learner.policy.recv_syncer_updates(self.ts, self.seen)
    idle_since = clock()
    while True:
      # Only for a cleared mailbox: a learner that starts late catches up (`policy.startup_learner_timestamp`).
      if result.needs_peer_recovery:
        if learner.coordinator is None:
          raise RuntimeError(f"Learner {learner.learner_idx} needs peer recovery, which a lockstep policy cannot do.")
        raise _PeerRecoveryNeeded(f"Learner {learner.learner_idx} needs peer recovery.")
      if learner.coordinator is not None and learner.learner_idx in learner.syncer.policy.offline_learners:
        raise _PeerRecoveryNeeded(f"The syncer took learner {learner.learner_idx} offline.")
      self._apply_all(result, prefetch_future)
      self.ts, self.seen = result.updated_ts, result.syncer_seen_learner_step
      if result.training_complete:
        return result
      self._serve()
      if result.may_start_next_step:
        return result
      if result.updates_to_apply:
        idle_since = clock()
      elif timeout is not None and clock() - idle_since >= timeout:
        raise TimeoutError(f"Learner {learner.learner_idx} got no syncer update within {timeout} s.")
      self._raise_helper_failure(prefetch_future)
      wait = _SERVE_SECONDS if timeout is None else max(0.0, min(_SERVE_SECONDS, idle_since + timeout - clock()))
      result = learner.policy.wait_for_overlap_bound(self.ts, self.seen, timeout=wait)

  def _apply_all(self, result: policy_lib.LearnerRecvResult, prefetch_future: concurrent.futures.Future) -> None:
    """Applies a receive result's updates in order, saving the coordinated checkpoints it crosses in between."""
    applied = 0
    for save in () if self.schedule is None else self.schedule.saves(result):
      for envelope in result.updates_to_apply[applied : save.num_applied]:
        self._apply(envelope, prefetch_future)
      applied = save.num_applied
      self._save(save)
    for envelope in result.updates_to_apply[applied:]:
      self._apply(envelope, prefetch_future)

  def _save(self, save: policy_lib.CheckpointSave) -> None:
    """Saves the learner's coordinated checkpoint for snapshot step `save.syncer_step`, as of that step."""
    learner = self.learner
    # Saved in an earlier incarnation: the snapshot keeps that checkpoint, or omits the learner, whose recovered state
    # never passed through the step. Or the syncer took no snapshot at the step.
    if save.syncer_step <= learner.saved_through or learner.syncer.snapshots.skipped(save.syncer_step):
      return
    meta = coordinated_checkpointing.LearnerCheckpointMeta(
        save.state.timestamp, save.state.syncer_seen_learner_step, save.last_sent_order_key, self.steps_run
    )
    learner.checkpointer.save(save.syncer_step, self.state, self.data_iterator, meta)
    learner.saved_through = save.syncer_step

  def _apply(self, envelope: Envelope, prefetch_future: concurrent.futures.Future) -> None:
    """Applies a syncer update to its fragment, normally from the copy the prefetch thread moved onto the devices."""
    fragment = self.prefetcher.take(envelope, prefetch_future)
    nnx.update(self.state.model, self.transfer.apply(self._params(), envelope.timestamp.fragment_id, fragment))

  def _log(self, fn, *args) -> None:
    """Runs `fn` on the logging thread; its failures surface in the training loop."""
    self.log_futures.append(self.log_pool.submit(fn, *args))
    while len(self.log_futures) > _MAX_PENDING_LOG_TASKS:
      self.log_futures.popleft().result()

  def _check_logging(self, wait: bool = False) -> None:
    while self.log_futures and (wait or self.log_futures[0].done()):
      self.log_futures.popleft().result()

  def _reset_step_timer(self, is_training: bool, last_step: int = -1) -> None:
    self._last_completion[is_training] = (datetime.datetime.now(), last_step)

  def _write_metrics(self, metrics, step: int, is_training: bool, run_step: int | None = None) -> None:
    """Writes one step's metrics, timing the step by when its results are ready; also as run step `run_step`, if any.

    Steps are dispatched asynchronously and metrics are synced on this thread rather than in the train loop, so the
    time between dispatches says nothing about step time; the time between completions does.
    """
    jax.block_until_ready(metrics)
    now = datetime.datetime.now()
    last_time, last_step = self._last_completion[is_training]
    self._last_completion[is_training] = (now, step)
    step_time = (now - last_time) / (step - last_step)  # Averaged over the steps since the last logged one.
    # The logger evaluates the LR schedule eagerly; keep that op on this learner's own devices.
    with jax.default_device(self.learner.mesh.devices.flat[0]), jax.set_mesh(self.learner.mesh):
      self.logger.buffer_and_write_metrics(metrics, step, step_time_delta=step_time, is_training=is_training)
    if run_step is not None:  # With the step time and learning rate the logger added.
      self.learner.run_outputs.write(metrics, run_step)

  def _eval(self) -> None:
    """Evaluates this learner's current (inner) parameters on its share of the eval data."""
    config = self.config
    if hasattr(self.eval_iterator, "reset"):
      self.eval_iterator.reset()
    self._log(self.logger.reset_eval_metrics)
    self._log(self._reset_step_timer, False)
    data_sharding = sharding.get_input_data_sharding(config, self.learner.mesh, rules=config.logical_axis_rules_for_eval)
    for eval_step, batch in enumerate(self.eval_iterator):
      if 0 < config.eval_steps <= eval_step:
        break
      with self.learner.on_mesh(config.logical_axis_rules_for_eval):
        metrics = self.p_eval_step(self.state, jax.device_put(batch, data_sharding))
      self._log(self._write_metrics, metrics, eval_step, False)


def _root_cause(channel: InterThreadChannel, errors: list[tuple[str, BaseException]]) -> BaseException:
  """The failure that started the abort; every `MailboxAborted` is a consequence of it."""
  if channel.abort_cause is not None:
    return channel.abort_cause
  return next((e for _, e in errors if not isinstance(e, MailboxAborted)), errors[0][1])


def run_threaded_diloco(config, recorder: Any, train_step: Callable[..., Any], eval_step: Callable[..., Any]) -> None:
  """Runs threaded streaming DiLoCo: one learner thread per `diloco` slice plus the outer syncer, under `diloco_policy`.

  Raises:
    BaseException: The failure that stopped the run (the root cause, not another thread's `MailboxAborted`).
      `exceptions.StopTraining` is not raised: as in train_loop, it ends the run gracefully.
  """
  if jax.process_count() != 1:
    raise ValueError(f"Threaded DiLoCo needs a single controller (e.g. Pathways), got {jax.process_count()} processes.")
  policy = select_policy(config)
  restore = prepare_restart(config, policy) if config.enable_checkpointing else None
  if restore is not None and policy.cfg.budget.is_complete(restore.syncer_ts):
    # No outer step follows it: its learners would wait for one until the transport timeout.
    max_logging.log(f"Threaded DiLoCo: the checkpoint at outer step {restore.step} completes the budget already.")
    record_goodput(recorder, RECORD_JOB_END_TIME)
    return
  links, placement = build_placement(config)
  # Learner -> syncer payloads: a `Handshake`, then a `MaterializedMessage` (push) or a staged `DeferredMessage` (pull)
  # per send. Syncer -> learner payloads: outer fragments.
  channel = InterThreadChannel(len(links))
  layout_check = TransferLayoutCheck()
  run_outputs = RunOutputs(config, len(links))
  telemetry = OuterTelemetry(run_outputs, policy.cfg.num_fragments, channel, replay=policy.replay)
  syncer = OuterSyncer(config, policy, links, placement, channel, layout_check, restore, telemetry)
  init_lock = threading.Lock()
  # A learner under a lockstep policy cannot rejoin (it would break the send schedule every learner follows).
  coordinator = (
      None if syncer.lockstep else PeerRecoveryCoordinator(len(links), use_pathways=config.enable_single_controller)
  )
  # Built before any thread starts, so that an invalid learner config fails without starting the others.
  learners = [
      Learner(
          i,
          config,
          policy,
          link,
          channel,
          recorder,
          train_step,
          eval_step,
          init_lock,
          layout_check,
          syncer,
          run_outputs,
          coordinator,
          restore,
      )
      for i, link in enumerate(links)
  ]
  max_logging.log(
      f"Threaded DiLoCo: {len(links)} learners; outer step on {config.diloco_syncer_device_type} meshes"
      f" {[dict(mesh.shape) for mesh in syncer.target_meshes]}{' (stacked)' if syncer.stacked else ''}."
  )
  # A dedicated syncer outlives the learners' slices, so the process-wide default device (of eager work that has no
  # device of its own) is one of its devices rather than learner 0's, `jax.devices()[0]`.
  default_device = (
      contextlib.nullcontext()
      if placement is None
      else _process_default_device(placement.per_learner_syncer_meshes[0].devices.flat[0])
  )

  errors: list[tuple[str, BaseException]] = []
  train_utils.maybe_apply_dcn_throttling(config)
  try:
    with default_device, concurrent.futures.ThreadPoolExecutor(len(links), thread_name_prefix="diloco_learner") as pool:
      try:
        futures = [pool.submit(learner.run) for learner in learners]
        try:
          syncer.run()
        except BaseException as e:  # pylint: disable=broad-exception-caught
          _abort(channel, e)  # A no-op after a syncer failure; needed if e.g. the wait was interrupted.
          errors.append(("syncer", e))
        concurrent.futures.wait(futures)
        for i, f in enumerate(futures):
          if (error := f.exception()) is not None:
            errors.append((f"learner {i}", error))
        if not errors and syncer.snapshots is not None:
          syncer.snapshots.save_flushed()  # The learners have finalized their last saves.
      except BaseException as e:
        _abort(channel, e)  # E.g. a KeyboardInterrupt in this thread: stop the learners before joining them.
        raise
  finally:
    telemetry.close()  # Before the run's outputs close.
    if syncer.snapshots is not None:
      syncer.snapshots.close()
    train_utils.maybe_cleanup_dcn_throttling(config)
  if not errors and channel.abort_cause is not None:
    # Every thread ended well, but a helper thread failed once they were done, e.g. the telemetry of the last outer step.
    errors.append(("a helper thread", channel.abort_cause))

  if not errors:
    run_outputs.close()
    record_goodput(recorder, RECORD_JOB_END_TIME)
    max_logging.log("Threaded DiLoCo: finished.")
    return
  root = _root_cause(channel, errors)
  per_thread = [(name, type(error).__name__) for name, error in errors]
  max_logging.log(f"Threaded DiLoCo: stopped by {type(root).__name__}; per thread: {per_thread}.")
  for name, error in errors:
    if error is not root and not isinstance(error, MailboxAborted):
      details = "".join(traceback.format_exception(error)).rstrip()
      max_logging.log(f"Threaded DiLoCo: {name} also failed:\n{details}")
  if isinstance(root, exceptions.StopTraining):
    max_logging.log(f"Training stopped: {root}")
    run_outputs.close()
    record_goodput(recorder, RECORD_JOB_END_TIME)
    return
  raise root
