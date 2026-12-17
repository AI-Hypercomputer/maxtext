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

"""Live peer recovery of a Decoupled DiLoCo learner from a healthy peer (arXiv:2604.21428 §3.3, App. E.3).

A learner that lost its state (its slices went down and came back, see `elastic_learner`), or that its mailbox can no
longer bring up to date (`LearnerRecvResult.needs_peer_recovery`), copies the train state of a healthy peer, the donor,
while the other learners and the syncer keep going. `PeerRecoveryCoordinator` runs the handshake:

  1. Every healthy learner calls `serve` at each of its step boundaries: wherever its train state and timestamp agree
     (after applying syncer updates, before its next train step), including between waits at its overlap bound. That
     publishes its timestamp and serves the requests addressed to it.
  2. The recovering learner (`recover`) picks as donor the most up-to-date learner (highest syncer step) among the
     published ones whose state its mailbox can bring up to date, as its own policy judges it: the donor must have
     applied every update that the learner's mailbox reset dropped. Until one qualifies, it waits.
  3. At its next step boundary the donor stages a copy of its train state on its own colocated host CPUs, as a PULL
     learner stages its parameters (`deferred_message.HostSnapshotStore`): dispatched before its next train step
     donates the buffers, which then waits only for that copy. The donor never touches the recovering learner's
     devices, so a slice of the recovering learner that fails again cannot stall or fail it; a failure of its own
     devices or hosts is raised in its own thread, and its requests go back to their learners.
  4. The recovering learner copies the staged state onto its own mesh with explicit target shardings
     (`syncer_mesh.reshard_tree_explicit`, so a mesh shrunk by a downsize works too) on its own thread, then releases
     the staged copy. It takes the timestamp of `policy.rejoin_from_peer` with the newest syncer timestamp: the donor's
     clock and token totals, its own entry continuing from what the syncer merged from it, and zero fragment counters.
     Its policy then applies the updates newer than the donor's state from its mailbox (or catches up from the newest
     P), like after any step; the mailbox keeps them since the reset only cleared it.

A request that is never served (timeout, abort) is taken back, and a copy staged for it is released.

A recovery scheduled in advance, e.g. by a replayed tape (`replay_policy`), names its donor and the donor's state:
the donor stages that state as it reaches it (`hand_over`), and the recovering learner copies it whenever it gets to
it (`take_hand_over`), as in steps 3 and 4.

Data: a learner keeps its own controller-side iterator by default. It reads a disjoint shard and outlives the
learner's slices, so taking the donor's position would only skip or repeat data. A learner without an iterator (e.g.
built from scratch) asks for the donor's grain `ElasticIterator` cursor instead (`copy_data_cursor=True`).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
import dataclasses
import math
import threading
import time
from typing import TypedDict

import jax
from jax.sharding import Mesh, NamedSharding
from jaxtyping import PyTree

from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.elastic_learner import RecoveryTimeoutError
from maxtext.trainers.diloco.decoupled.mailbox import ClockFn
from maxtext.trainers.diloco.decoupled.syncer_mesh import reshard_tree_explicit
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp

# How often a waiting learner re-checks whether the run was aborted or its copy completed (nothing notifies either).
_POLL_SECONDS = 0.1


class DataCursor(TypedDict):
  """The state of grain's `ElasticIterator`: one global example position, valid for any shard."""

  global_next_index: int


@dataclasses.dataclass(frozen=True)
class PeerStateSnapshot:
  """A donor's train state at one of its step boundaries, copied onto a recovering learner's devices.

  Attributes:
    donor_id: The donor.
    donor_ts: The donor's timestamp at that boundary: which syncer updates and inner steps the state holds.
    step: Train steps the donor had run, which its optimizer step count in `train_state` agrees with.
    train_state: The donor's train state (e.g. a `TrainStateNNX` `nnx.State`: parameters, inner optimizer state and
      step) on the recovering learner's target shardings.
    data_cursor: The donor's data cursor, if the recovering learner asked for it.
  """

  donor_id: int
  donor_ts: CompositeTimestamp
  step: int
  train_state: PyTree
  data_cursor: DataCursor | None


@dataclasses.dataclass(frozen=True)
class PeerRecoveryResult:
  """What a recovered learner adopts before it rejoins.

  Attributes:
    snapshot: The donor's state, ready on the recovering learner's devices.
    timestamp: The learner's timestamp (`policy.rejoin_from_peer`).
    syncer_seen_learner_step: Where its overlap bound counts from.
  """

  snapshot: PeerStateSnapshot
  timestamp: CompositeTimestamp
  syncer_seen_learner_step: int


@dataclasses.dataclass(eq=False)
class _Request:
  """One recovery request to one donor. Fields after `copy_data_cursor` are guarded by the coordinator's lock.

  `done` without `staged` or `error` means the donor withdrew or failed; `cancelled` means the recovering learner gave
  up, so whoever holds a staged copy then releases it.
  """

  copy_data_cursor: bool
  done: bool = False
  cancelled: bool = False
  staged: PeerStateSnapshot | None = None  # Its `train_state` is on the donor's host CPUs.
  error: ValueError | None = None


def _stage_on_host(train_state: PyTree, host_mesh: Mesh) -> PyTree:
  """A copy of `train_state` on `host_mesh` with the same PartitionSpecs, as `HostSnapshotStore.stage` makes it."""
  leaves, treedef = jax.tree.flatten(train_state)
  shardings = [NamedSharding(host_mesh, leaf.sharding.spec) for leaf in leaves]
  # `may_alias=False` forces a copy where `host_mesh` holds the leaves' own devices (a CPU-only backend); otherwise the
  # donor's next train step would donate the "copy".
  return jax.tree.unflatten(treedef, jax.device_put(leaves, shardings, may_alias=False))


def _release(snapshot: PeerStateSnapshot | None) -> None:
  """Frees a staged copy's host memory; a transfer still reading it completes first."""
  if snapshot is not None:
    for leaf in jax.tree.leaves(snapshot.train_state):
      leaf.delete()


def _is_ready(leaf: jax.Array) -> bool:
  # A typed PRNG key array (e.g. the dropout key of a MaxText train state) has no `is_ready`; its key data has.
  if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
    leaf = jax.random.key_data(leaf)
  return leaf.is_ready()


def _devices(tree: PyTree) -> set[jax.Device]:
  """The devices of the leaves (arrays or shardings) of `tree`."""
  shardings = {leaf if isinstance(leaf, NamedSharding) else leaf.sharding for leaf in jax.tree.leaves(tree)}
  return set().union(*(sharding.device_set for sharding in shardings))


class PeerRecoveryCoordinator:
  """The donor/recovering-learner handshake of live peer recovery, shared by the learner threads of one process.

  Args:
    num_learners: K.
    use_pathways: Copy with Cloud Pathways' reshard (see `reshard_tree_explicit`) rather than `jax.device_put`.
    clock_fn: Measures recovery timeouts.
  """

  def __init__(self, num_learners: int, *, use_pathways: bool, clock_fn: ClockFn = time.monotonic):
    if num_learners < 2:
      raise ValueError(f"Peer recovery needs at least 2 learners, got {num_learners}.")
    self._num_learners = num_learners
    self._use_pathways = use_pathways
    self._clock_fn = clock_fn
    self._cv = threading.Condition()  # Guards the fields below and requests' mutable fields; notified on changes.
    self._version = 0  # Counts publications and withdrawals, so a waiting learner never misses one.
    self._published: dict[int, tuple[CompositeTimestamp, int]] = {}  # Learner -> (timestamp, step) at its last boundary.
    self._requests: dict[int, list[_Request]] = {}  # Donor -> requests it has not taken yet.
    self._handed_over: dict[Hashable, PeerStateSnapshot] = {}  # Scheduled recovery -> its staged donor state.

  def _check_learner_id(self, learner_id: int) -> None:
    if not 0 <= learner_id < self._num_learners:
      raise ValueError(f"learner_id={learner_id} is out of range for num_learners={self._num_learners}.")

  def serve(
      self,
      learner_id: int,
      timestamp: CompositeTimestamp,
      step: int,
      train_state: PyTree,
      host_mesh: Mesh,
      data_cursor_fn: Callable[[], DataCursor] | None = None,
  ) -> int:
    """Publishes a healthy learner's step boundary and serves the recovery requests addressed to it.

    Call it from the learner's thread whenever `train_state` holds exactly what `timestamp` says, before the next train
    step donates its buffers. Without requests it only takes a lock; with requests it dispatches one host copy of
    `train_state` per request and returns without waiting for them.

    Args:
      learner_id: The healthy learner.
      timestamp: Its timestamp.
      step: Train steps it has run.
      train_state: Its train state, e.g. the `nnx.State` it passes to its train step; NamedSharded leaves.
      host_mesh: CPU devices that share the learner's fate, normally `colocated_python.colocated_cpu_devices` of its
        mesh, with the axis names and shape of its mesh.
      data_cursor_fn: Returns its data cursor (e.g. its `ElasticIterator`'s `get_state`); None if it has none.

    Returns:
      How many requests it served.

    Raises:
      Exception: A failure staging the copy on the learner's own devices or hosts. The requests it did not serve go
        back to their learners, which pick another donor.
    """
    self._check_learner_id(learner_id)
    with self._cv:
      self._published[learner_id] = (timestamp, step)
      self._version += 1
      requests = self._requests.pop(learner_id, [])
      self._cv.notify_all()
    try:
      for request in requests:
        staged, error = None, None
        if request.copy_data_cursor and data_cursor_fn is None:
          error = ValueError(f"Learner {learner_id} has no data cursor to copy.")
        else:
          cursor = data_cursor_fn() if request.copy_data_cursor else None
          staged = PeerStateSnapshot(learner_id, timestamp, step, _stage_on_host(train_state, host_mesh), cursor)
        with self._cv:
          if request.cancelled:  # Its learner gave up meanwhile.
            to_release = staged
          else:
            to_release, request.staged, request.error, request.done = None, staged, error, True
            self._cv.notify_all()
        _release(to_release)
    finally:
      with self._cv:  # After a failure, hand back the requests not served yet.
        for request in requests:
          request.done = True
        self._cv.notify_all()
    return len(requests)

  def hand_over(
      self,
      key: Hashable,
      learner_id: int,
      timestamp: CompositeTimestamp,
      step: int,
      train_state: PyTree,
      host_mesh: Mesh,
  ) -> None:
    """Stages learner `learner_id`'s train state for the scheduled recovery `key`, which `take_hand_over` collects.

    Call it from the donor's thread as `serve` (same arguments), at the step boundary whose state the recovery names.
    It returns without waiting for the copy, and the donor may move on at once.

    Raises:
      ValueError: If a state was already handed over for `key`.
    """
    self._check_learner_id(learner_id)
    staged = PeerStateSnapshot(learner_id, timestamp, step, _stage_on_host(train_state, host_mesh), None)
    with self._cv:
      duplicate = key in self._handed_over
      if not duplicate:
        self._handed_over[key] = staged
        self._cv.notify_all()
    if duplicate:
      _release(staged)
      raise ValueError(f"A state was already handed over for {key}.")

  def take_hand_over(
      self,
      key: Hashable,
      learner_id: int,
      target_shardings: PyTree,
      *,
      copy_timeout: float | None,
      raise_if_aborted: Callable[[], None],
  ) -> PeerStateSnapshot:
    """The state handed over for the scheduled recovery `key`, copied onto learner `learner_id`'s devices.

    Waits for `hand_over(key, ...)` however long it takes: the donor hands its state over only once it has trained up
    to it, which takes as long as the recovery's schedule says (e.g. a long recorded outage). `raise_if_aborted` ends
    the wait (e.g. once the run is aborted or complete). Then copies and releases the staged state as `recover` does.

    Args:
      key: The recovery.
      learner_id: The recovering learner.
      target_shardings: As in `recover`.
      copy_timeout: Longest wait in seconds for the copy to arrive once handed over, per `clock_fn`; None waits however
        long it takes.
      raise_if_aborted: As in `recover`; called at least every `_POLL_SECONDS` while waiting.

    Raises:
      RecoveryTimeoutError: If the copy did not arrive within `copy_timeout`.
      ValueError: If the target shardings share devices with the staged copy.
      Exception: A failure of the copy onto the learner's devices, or of `raise_if_aborted`.
    """
    self._deadline(copy_timeout)  # Validated before waiting.
    self._wait(lambda: key in self._handed_over, None, raise_if_aborted)
    with self._cv:
      staged = self._handed_over.pop(key)
    deadline = self._deadline(copy_timeout)
    return self._copy_staged(staged, learner_id, target_shardings, deadline, raise_if_aborted, copy_timeout)

  def withdraw(self, learner_id: int) -> None:
    """Stops offering learner `learner_id` as a donor, e.g. once it failed or finished.

    Its untaken requests are handed back, and their learners pick another donor.
    """
    self._check_learner_id(learner_id)
    with self._cv:
      self._published.pop(learner_id, None)
      self._version += 1
      for request in self._requests.pop(learner_id, []):
        request.done = True
      self._cv.notify_all()

  def recover(
      self,
      policy: policy_lib.LearnerPolicyBase,
      target_shardings: PyTree,
      latest_syncer_ts: Callable[[], CompositeTimestamp],
      *,
      timeout: float | None,
      raise_if_aborted: Callable[[], None],
      copy_data_cursor: bool = False,
  ) -> PeerRecoveryResult:
    """Copies the state of the most up-to-date suitable donor onto the calling learner's devices.

    Call it from the recovering learner's thread while the learner is offline, with its mailboxes reset. It is
    withdrawn as a donor first.

    Args:
      policy: The recovering learner's policy, which reads its mailbox to judge donors.
      target_shardings: NamedShardings of the learner's train state on its current mesh (e.g. `shardings_on_mesh`),
        on devices disjoint from the donors' host CPUs.
      latest_syncer_ts: The syncer's newest timestamp, including an outer step that is not delivered yet: the rejoined
        clock and token total of the learner must cover everything the syncer merged from it.
      timeout: Longest wait in seconds for a donor to qualify and for its state to arrive, per `clock_fn`; None waits
        however long it takes.
      raise_if_aborted: Raises once the run stops (e.g. the channel's `raise_if_aborted`); called at least every
        `_POLL_SECONDS` while waiting.
      copy_data_cursor: Also copy the donor's data cursor.

    Raises:
      RecoveryTimeoutError: If no donor qualified, served and arrived within `timeout`.
      ValueError: If the target shardings share devices with the donor's staged copy, or the donor has no data cursor.
      Exception: A failure of the copy onto the learner's devices, e.g. one of its slices going down again.
    """
    learner_id = policy.learner_id
    deadline = self._deadline(timeout)
    self.withdraw(learner_id)
    while True:
      donor_id = self._wait_for_donor(policy, latest_syncer_ts, deadline, raise_if_aborted, timeout)
      request = _Request(copy_data_cursor)
      with self._cv:
        if donor_id not in self._published:  # It withdrew since.
          continue
        self._requests.setdefault(donor_id, []).append(request)
      try:
        served = self._wait(lambda: request.done, deadline, raise_if_aborted)
      except BaseException:
        self._cancel(donor_id, request)
        raise
      if not served:
        self._cancel(donor_id, request)
        raise RecoveryTimeoutError(f"Donor {donor_id} did not serve learner {learner_id} within {timeout} s.")
      if request.error is not None:
        raise request.error
      if request.staged is not None:
        break
    snapshot = self._copy_staged(request.staged, learner_id, target_shardings, deadline, raise_if_aborted, timeout)
    timestamp, seen = policy_lib.rejoin_from_peer(snapshot.donor_ts, learner_id, latest_syncer_ts())
    return PeerRecoveryResult(snapshot, timestamp, seen)

  def _deadline(self, timeout: float | None) -> float | None:
    if timeout is not None and not (math.isfinite(timeout) and timeout >= 0):
      raise ValueError(f"timeout must be None (wait forever) or a finite number >= 0, got {timeout!r}.")
    return None if timeout is None else self._clock_fn() + timeout

  def _copy_staged(
      self,
      staged: PeerStateSnapshot,
      learner_id: int,
      target_shardings: PyTree,
      deadline: float | None,
      raise_if_aborted: Callable[[], None],
      timeout: float | None,
  ) -> PeerStateSnapshot:
    """`staged`, a donor's state on its host CPUs, copied onto the recovering learner's devices; releases `staged`."""
    donor_id = staged.donor_id
    try:
      overlap = _devices(staged.train_state) & _devices(target_shardings)
      if overlap:  # The copy could share buffers with the staged state, which is released below.
        raise ValueError(f"Learner {learner_id}'s target shardings share devices {overlap} with donor {donor_id}'s copy.")
      train_state = reshard_tree_explicit(staged.train_state, target_shardings, use_pathways=self._use_pathways)
      leaves = jax.tree.leaves(train_state)
      if not self._poll(lambda: all(_is_ready(leaf) for leaf in leaves), deadline, raise_if_aborted):
        raise RecoveryTimeoutError(f"The copy from donor {donor_id} to learner {learner_id} took over {timeout} s.")
      jax.block_until_ready(train_state)  # Returns at once; raises if the transfer failed.
    finally:
      _release(staged)
    return dataclasses.replace(staged, train_state=train_state)

  def _cancel(self, donor_id: int, request: _Request) -> None:
    """Gives up on `request`: takes it back if untaken, and releases a copy already staged for it."""
    with self._cv:
      request.cancelled = True
      if request in self._requests.get(donor_id, []):
        self._requests[donor_id].remove(request)
      staged, request.staged = request.staged, None
    _release(staged)

  def _wait_for_donor(
      self,
      policy: policy_lib.LearnerPolicyBase,
      latest_syncer_ts: Callable[[], CompositeTimestamp],
      deadline: float | None,
      raise_if_aborted: Callable[[], None],
      timeout: float | None,
  ) -> int:
    """The most up-to-date published learner the recovering learner can catch up from; waits until there is one."""
    learner_id = policy.learner_id
    while True:
      with self._cv:
        observed, published = self._version, dict(self._published)
      syncer_ts = latest_syncer_ts()
      suitable = []
      for donor_id, (donor_ts, _) in published.items():
        if donor_id == learner_id:
          continue
        timestamp, seen = policy_lib.rejoin_from_peer(donor_ts, learner_id, syncer_ts)
        # The policy's own test: from a donor older than an update the mailbox reset dropped, it would need peer
        # recovery again.
        if not policy.recv_syncer_updates(timestamp, seen).needs_peer_recovery:
          suitable.append(donor_id)
      if suitable:
        return max(suitable, key=lambda j: (published[j][0].vector_ts.syncer_step, -j))
      if not self._wait(lambda: self._version != observed, deadline, raise_if_aborted):
        syncer_steps = {j: ts.vector_ts.syncer_step for j, (ts, _) in published.items()}
        raise RecoveryTimeoutError(
            f"No peer could bring learner {learner_id} up to date within {timeout} s; syncer steps of the published"
            f" learners: {syncer_steps}."
        )

  def _wait(self, predicate: Callable[[], bool], deadline: float | None, raise_if_aborted: Callable[[], None]) -> bool:
    """Waits until `predicate()`, evaluated under the lock, holds (True) or `deadline` passes (False)."""
    with self._cv:
      return self._poll(predicate, deadline, raise_if_aborted, wait=self._cv.wait)

  def _poll(
      self,
      predicate: Callable[[], bool],
      deadline: float | None,
      raise_if_aborted: Callable[[], None],
      wait: Callable[[float], object] = time.sleep,
  ) -> bool:
    """Checks `predicate()` until it holds (True) or `deadline` passes (False), waiting at most `_POLL_SECONDS`."""
    while not predicate():
      raise_if_aborted()
      wait_seconds = _POLL_SECONDS
      if deadline is not None:
        remaining = deadline - self._clock_fn()
        if remaining <= 0:
          return False
        wait_seconds = min(wait_seconds, remaining)
      wait(wait_seconds)
    return True
