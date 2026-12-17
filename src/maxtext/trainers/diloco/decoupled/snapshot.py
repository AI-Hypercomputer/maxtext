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

"""Chandy-Lamport causal snapshots of the Decoupled DiLoCo outer syncer and its in-flight learner updates.

Stdlib only (no JAX, no Orbax, no I/O), so the syncer, the tests and the virtual-time simulator drive the same state
machine. Payloads are opaque (None in metadata-only runs); persisting and restoring them is the checkpointing layer's
job.

Protocol (arXiv:2604.21428, App. E.2). Learners stamp every message with the latest syncer step they have applied,
so syncer steps double as snapshot markers and no marker messages are sent:
  1. Right after completing a checkpointable step `s_ckpt`, the syncer starts a snapshot with copies of its outer
     parameters and outer optimizer trace, and keeps training.
  2. A learner checkpoints `s_ckpt` when it crosses it, before sending anything stamped `>= s_ckpt` (see the contract
     below). Its first message stamped `>= s_ckpt` is therefore its implicit ack, sent after its checkpoint.
  3. A message the syncer consumes from a learner after `s_ckpt` and before that learner's ack was sent before the
     learner's checkpoint, so the restored learner will not send it again. It is logged with a materialized copy of
     its fragment and replayed on restore. The ack itself is recorded as metadata only (its order key) because the
     restored learner sends it again.
  4. The snapshot completes once every learner that was online at `s_ckpt` has acked or failed.

Learner checkpoint contract (the trainer and the restore path rely on it):
  * A learner checkpoints every step `s_ckpt` returned by `learner_checkpoint_steps_crossed`, after applying the syncer
    updates through `s_ckpt` and before applying any later syncer update or sending any message stamped `>= s_ckpt`.
  * The checkpoint stores the learner's timestamp and `syncer_seen_learner_step` as of `s_ckpt`, not merged with later
    syncer updates; otherwise the restored learner ignores the re-broadcast syncer steps after `s_ckpt`. It also stores
    `last_sent_order_key`, the order key of the last envelope the learner sent before checkpointing
    (`UNINITIALIZED_STEP` if none), which `replay_schedule` checks against the log. `policy.LearnerCheckpointSchedule`
    implements this rule. A learner catching up from the newest updates after evictions never holds the state as of a
    step the catch-up skips: it saves such a step with its state before the catch-up, which the restore brings to
    `s_ckpt` (`policy.restored_learner_state`).
  * Every peer recovery, after a crash or not (including a straggler's `needs_peer_recovery`), is reported as
    `mark_learner_failed` before the learner adopts the donor's state and `mark_learner_rejoined` after; the save rule
    is not applied across the recovery jump. The syncer runs `start_snapshot(s)` (or `skip_snapshot(s)`) before
    processing any rejoin that follows quorum `s`. Otherwise a message stamped from donor state would count as an ack
    without a checkpoint.
  * On global completion, a learner applies the final syncer update, checkpoints the steps it crosses, then exits.

Decisions:
  * Overlapping snapshots are supported: a snapshot may start while older ones still wait for acks. A consumed message
    is logged in every snapshot that still waits for its sender and for which it is not the ack. Snapshots completed by
    one event are returned in `s_ckpt` order. The syncer may instead skip a checkpointable step (`skip_snapshot`), e.g.
    to bound the outer-state copies held by snapshots in progress; no learner needs a checkpoint of a skipped step.
  * Failed learners are omitted, as in the paper. A learner that fails before acking (or is offline when the snapshot
    starts) is listed in `failed_learners` and its partial log is dropped; on restore it goes through peer recovery
    instead of loading its own checkpoint. A learner that rejoins stays omitted from snapshots that started before it
    rejoined, because its recovered state never passed through their `s_ckpt`. Later snapshots track it normally.
  * Within one learner incarnation, consumed order keys must strictly increase and stamps must not decrease, otherwise
    `ValueError`. A repeated key means one update was consumed twice, which a mailbox replay (a same-key put replaces)
    cannot reproduce. A lower key or stamp means a peer recovery or reset was not reported as fail plus rejoin.
    Duplicates created by a restore never reach the manager: a mailbox keeps one envelope per key, and the policy only
    consumes keys above its last one.
  * `flush_at_end_of_training` finalizes every pending snapshot in `s_ckpt` order and lists the learners that are still
    pending in `unacked_at_flush`. Their logs are complete because the syncer consumes nothing more, and they checkpoint
    `s_ckpt` when they apply the final syncer update. Persistence may downgrade any covered learner whose checkpoint for
    `s_ckpt` never committed to omitted (drop its log, restore it through peer recovery): that is the same cut as the
    learner failing at `s_ckpt`.
  * Payload ownership: a mailbox owns its envelopes' payloads (e.g. deferred handles to learner host snapshots) and
    releases them when a watermark evicts them, so the manager never keeps an `Envelope.payload`. The syncer passes
    materialized copies that it owns separately (`logged_payloads`, taken before any buffer donation) for exactly the
    arrivals in `copies_needed`, and the manager rejects a `Releasable` payload that is the envelope's own. Overlapping
    snapshots share logged payloads. A `Releasable` logged payload or outer copy is released once no in-progress or
    unreleased finalized snapshot holds it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import threading
from typing import Generic, TypedDict, TypeVar

from maxtext.trainers.diloco.decoupled.mailbox import Envelope, Releasable
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, CompositeTimestampDict

PayloadT = TypeVar("PayloadT")  # Materialized learner fragment kept for replay.
OuterStateT = TypeVar("OuterStateT")  # Copy of the outer parameters or outer trace taken at `s_ckpt`.
ArrivalT = TypeVar("ArrivalT")  # Payload type of consumed envelopes; never stored.


def _check_period(checkpoint_syncer_period: int) -> None:
  if checkpoint_syncer_period < 1:
    raise ValueError(f"checkpoint_syncer_period must be >= 1, got {checkpoint_syncer_period}.")


def is_checkpointable_step(syncer_step: int, checkpoint_syncer_period: int) -> bool:
  """Whether the syncer snapshots right after completing `syncer_step`: positive multiples of the period."""
  _check_period(checkpoint_syncer_period)
  return syncer_step > 0 and syncer_step % checkpoint_syncer_period == 0


def learner_checkpoint_steps_crossed(
    prev_syncer_step: int, curr_syncer_step: int, checkpoint_syncer_period: int
) -> list[int]:
  """Learner save rule: the checkpointable steps in `(prev_syncer_step, curr_syncer_step]`, ascending.

  A straggler catching up can cross several at once. Each returned step is checkpointed as the module docstring's
  learner contract requires: after applying the syncer updates through it, before applying later ones or sending.
  """
  _check_period(checkpoint_syncer_period)
  if curr_syncer_step < prev_syncer_step:
    raise ValueError(f"The syncer step seen by a learner cannot decrease ({prev_syncer_step} -> {curr_syncer_step}).")
  first = (max(prev_syncer_step, 0) // checkpoint_syncer_period + 1) * checkpoint_syncer_period
  return list(range(first, curr_syncer_step + 1, checkpoint_syncer_period))


class LoggedInflightUpdateDict(TypedDict):
  """JSON form of `LoggedInflightUpdate` without its payload, which is persisted separately."""

  learner_id: int
  order_key: int
  consumed_at_syncer_step: int
  fragment_id: int
  timestamp: CompositeTimestampDict


@dataclasses.dataclass(frozen=True)
class LoggedInflightUpdate(Generic[PayloadT]):
  """One learner update the syncer consumed after `s_ckpt` that the restored learner will not send again."""

  learner_id: int
  order_key: int  # Order key of the consumed envelope (the learner step it was sent at).
  consumed_at_syncer_step: int  # The quorum that consumed it; a replay must feed it to the same quorum.
  fragment_id: int  # The fragment that quorum synced; `payload` holds only this fragment.
  timestamp: CompositeTimestamp
  payload: PayloadT  # Materialized copy, never the envelope's own (mailbox-owned) payload.

  def to_dict(self) -> LoggedInflightUpdateDict:
    # int() turns NumPy integers (e.g. from the simulator) into JSON-serializable Python ints.
    return {
        "learner_id": int(self.learner_id),
        "order_key": int(self.order_key),
        "consumed_at_syncer_step": int(self.consumed_at_syncer_step),
        "fragment_id": int(self.fragment_id),
        "timestamp": self.timestamp.to_dict(),
    }

  @classmethod
  def from_dict(cls, data: LoggedInflightUpdateDict, payload: PayloadT) -> LoggedInflightUpdate[PayloadT]:
    return cls(
        learner_id=int(data["learner_id"]),
        order_key=int(data["order_key"]),
        consumed_at_syncer_step=int(data["consumed_at_syncer_step"]),
        fragment_id=int(data["fragment_id"]),
        timestamp=CompositeTimestamp.from_dict(data["timestamp"]),
        payload=payload,
    )


def _run_all(actions: Iterable[Callable[[], None]]) -> None:
  """Runs every action even if some raise, then re-raises the first error (like the mailbox's payload release)."""
  errors: list[Exception] = []
  for action in actions:
    try:
      action()
    except Exception as e:  # pylint: disable=broad-exception-caught
      errors.append(e)  # Re-raised below, after every other action got its chance to run.
  if errors:
    for error in errors[1:]:
      errors[0].add_note(f"Another release also failed: {error!r}")
    raise errors[0]


class _PayloadRefCounts:
  """Counts snapshot references to `Releasable` payloads and releases each one when its count drops to zero.

  The lock exists because a finalized snapshot may be released from a checkpoint-commit thread while the syncer
  thread logs new updates. `release()` runs after the lock is dropped, so it may take other locks.
  """

  def __init__(self) -> None:
    self._lock = threading.Lock()
    # id(payload) -> (payload, count). Holding the payload keeps its id from being reused while it is counted.
    self._counts: dict[int, tuple[Releasable, int]] = {}

  def acquire(self, payload: object) -> None:
    if not isinstance(payload, Releasable):
      return
    with self._lock:
      count = self._counts[id(payload)][1] if id(payload) in self._counts else 0
      self._counts[id(payload)] = (payload, count + 1)

  def drop(self, payloads: Iterable[object]) -> None:
    """Drops one reference per payload; attempts every due release, then re-raises the first error."""
    to_release: list[Releasable] = []
    with self._lock:
      for payload in payloads:
        if not isinstance(payload, Releasable):
          continue
        held, count = self._counts[id(payload)]
        if count == 1:
          del self._counts[id(payload)]
          to_release.append(held)
        else:
          self._counts[id(payload)] = (held, count - 1)
    _run_all(payload.release for payload in to_release)


class _Lease:
  """A finalized snapshot's references to its payloads, dropped exactly once even under concurrent `release()`."""

  def __init__(self, refs: _PayloadRefCounts, payloads: list[object]):
    self._lock = threading.Lock()
    self._refs = refs
    self._payloads: list[object] | None = payloads

  def drop(self) -> None:
    with self._lock:
      if self._payloads is None:
        raise ValueError("This snapshot was already released.")
      payloads, self._payloads = self._payloads, None
    self._refs.drop(payloads)


@dataclasses.dataclass(frozen=True, eq=False)
class CausalSnapshot(Generic[PayloadT, OuterStateT]):
  """A finalized snapshot at syncer step `s_ckpt`, holding everything persistence and restore need.

  It holds references to its outer copies and logged payloads until `release()`, which its owner calls once they are
  persisted or no longer needed (from any thread). Payloads must not be used after that.
  """

  s_ckpt: int
  syncer_ts: CompositeTimestamp
  outer_params: OuterStateT
  outer_trace: OuterStateT
  # learner_id -> updates to replay, in consumption order (ascending order key), with an entry for every learner.
  inflight_log: Mapping[int, tuple[LoggedInflightUpdate[PayloadT], ...]]
  ack_order_keys: Mapping[int, int]  # learner_id -> order key of its implicit ack (never logged nor replayed).
  # Omitted learners: restore them through peer recovery, never from their own checkpoint for `s_ckpt`.
  failed_learners: frozenset[int]
  # Still pending at end of training: restored from their own checkpoint like acked learners.
  unacked_at_flush: frozenset[int]
  _lease: _Lease = dataclasses.field(repr=False)

  def release(self) -> None:
    """Drops this snapshot's references, releasing `Releasable` payloads that no other snapshot holds."""
    self._lease.drop()


@dataclasses.dataclass
class _InProgressSnapshot(Generic[PayloadT, OuterStateT]):
  """Mutable state of a snapshot that still waits for acks; holds one payload reference per entry of `payloads()`."""

  s_ckpt: int
  syncer_ts: CompositeTimestamp
  outer_params: OuterStateT
  outer_trace: OuterStateT
  pending: set[int]
  failed: set[int]
  ack_order_keys: dict[int, int]
  logs: dict[int, list[LoggedInflightUpdate[PayloadT]]]

  def payloads(self) -> list[object]:
    return [self.outer_params, self.outer_trace] + [u.payload for log in self.logs.values() for u in log]


class CausalSnapshotManager(Generic[PayloadT, OuterStateT]):
  """Runs overlapping Chandy-Lamport snapshots on the outer syncer (see the module docstring for the protocol).

  Driven by the syncer thread (or the single-threaded simulator), which reports, in syncer step order:
    * every consumed quorum, through `record_quorum`, before starting a snapshot at the same step;
    * each snapshot start, through `start_snapshot` (or `skip_snapshot`), right after completing a checkpointable step;
    * learner failures and rejoins (including every peer recovery), through `mark_learner_failed` and
      `mark_learner_rejoined`;
    * the end of training, through `flush_at_end_of_training`, or an abnormal shutdown, through `discard_in_progress`.
  Event methods return the snapshots they completed. The manager is not thread-safe; only
  `CausalSnapshot.release()` may run on another thread.
  """

  def __init__(self, num_learners: int, checkpoint_syncer_period: int):
    if num_learners < 1:
      raise ValueError(f"num_learners must be >= 1, got {num_learners}.")
    _check_period(checkpoint_syncer_period)
    self._num_learners = num_learners
    self._period = checkpoint_syncer_period
    self._in_progress: dict[int, _InProgressSnapshot[PayloadT, OuterStateT]] = {}  # Ascending `s_ckpt`.
    self._offline: set[int] = set()
    # learner_id -> (order key, stamp) of its last consumed envelope in its current incarnation.
    self._last_consumed: dict[int, tuple[int, int]] = {}
    self._syncer_step: int | None = None  # Latest syncer step reported by any event.
    self._last_started: int | None = None  # The newest checkpointable step whose snapshot was started or skipped.
    self._closed = False
    self._refs = _PayloadRefCounts()

  def is_checkpointable_step(self, syncer_step: int) -> bool:
    return is_checkpointable_step(syncer_step, self._period)

  @property
  def in_progress_steps(self) -> tuple[int, ...]:
    return tuple(self._in_progress)

  def pending_acks(self, s_ckpt: int) -> frozenset[int]:
    if s_ckpt not in self._in_progress:
      raise ValueError(f"No snapshot in progress at syncer step {s_ckpt}; in progress: {self.in_progress_steps}.")
    return frozenset(self._in_progress[s_ckpt].pending)

  def copies_needed(self, arrivals: Mapping[int, Envelope[ArrivalT]]) -> frozenset[int]:
    """The arrivals that `record_quorum` must receive a materialized copy for.

    An arrival needs one if some in-progress snapshot still waits for its sender and it is not that snapshot's ack
    (stamped below `s_ckpt`). Acks never need copies.
    """
    return frozenset(
        learner_id
        for learner_id, envelope in arrivals.items()
        if any(
            learner_id in snap.pending and envelope.timestamp.vector_ts.syncer_step < snap.s_ckpt
            for snap in self._in_progress.values()
        )
    )

  def start_snapshot(
      self, syncer_ts: CompositeTimestamp, outer_params: OuterStateT, outer_trace: OuterStateT
  ) -> list[CausalSnapshot[PayloadT, OuterStateT]]:
    """Starts the snapshot for the step `syncer_ts` just completed. Returns it right away if no learner is online.

    `outer_params` and `outer_trace` must be copies that later outer steps neither mutate nor donate; the snapshot
    owns them from now on.
    """
    self._check_open()
    s_ckpt = syncer_ts.vector_ts.syncer_step
    if syncer_ts.vector_ts.num_learners != self._num_learners:
      raise ValueError(f"syncer_ts has {syncer_ts.vector_ts.num_learners} learners, expected {self._num_learners}.")
    self._claim_snapshot_step(s_ckpt)
    snap = _InProgressSnapshot(
        s_ckpt=s_ckpt,
        syncer_ts=syncer_ts,
        outer_params=outer_params,
        outer_trace=outer_trace,
        pending=set(range(self._num_learners)) - self._offline,
        failed=set(self._offline),
        ack_order_keys={},
        logs={i: [] for i in range(self._num_learners)},
    )
    self._refs.acquire(outer_params)
    self._refs.acquire(outer_trace)
    if not snap.pending:
      return [self._finalize(snap, unacked=frozenset())]
    self._in_progress[s_ckpt] = snap
    return []

  def skip_snapshot(self, s_ckpt: int) -> None:
    """Takes no snapshot at the checkpointable step `s_ckpt` the syncer just completed, in place of `start_snapshot`.

    No learner needs a checkpoint of `s_ckpt` then, and the rejoins that follow it may be processed.
    """
    self._check_open()
    self._claim_snapshot_step(s_ckpt)

  def _claim_snapshot_step(self, s_ckpt: int) -> None:
    """Checks that the snapshot of `s_ckpt` may start (or be skipped) now, and records it as the newest one."""
    if not self.is_checkpointable_step(s_ckpt):
      raise ValueError(f"Syncer step {s_ckpt} is not checkpointable with period {self._period}.")
    if self._syncer_step is not None and s_ckpt < self._syncer_step:
      raise ValueError(f"Cannot start a snapshot at step {s_ckpt} after syncer step {self._syncer_step}.")
    if self._last_started is not None and s_ckpt <= self._last_started:
      raise ValueError(f"A snapshot was already started at step {self._last_started} (>= {s_ckpt}).")
    self._syncer_step = s_ckpt
    self._last_started = s_ckpt

  def record_quorum(
      self,
      syncer_step: int,
      fragment_id: int,
      arrivals: Mapping[int, Envelope[ArrivalT]],
      logged_payloads: Mapping[int, PayloadT],
  ) -> list[CausalSnapshot[PayloadT, OuterStateT]]:
    """Records the real learner updates consumed by quorum `syncer_step` and returns the snapshots it completed.

    Args:
      syncer_step: The step this quorum produces; it must exceed every previously reported step.
      fragment_id: The fragment the quorum syncs.
      arrivals: learner_id -> consumed envelope. Missing-learner placeholder slots are not messages: leave them out.
      logged_payloads: learner_id -> materialized copy of that learner's fragment, for exactly `copies_needed(arrivals)`
        (usually empty). Each copy must outlive buffer donation and must not be the envelope's own `Releasable`
        payload, which its mailbox releases on eviction.

    Raises:
      ValueError: on an inconsistent quorum; the manager is left unchanged.
    """
    self._check_open()
    if self._syncer_step is not None and syncer_step <= self._syncer_step:
      raise ValueError(f"Quorum step {syncer_step} is not after the latest reported syncer step {self._syncer_step}.")
    for learner_id, envelope in arrivals.items():
      self._check_arrival(syncer_step, learner_id, envelope)
    needs_copy = self.copies_needed(arrivals)
    if logged_payloads.keys() != needs_copy:
      raise ValueError(
          f"logged_payloads must cover exactly copies_needed(arrivals) = {sorted(needs_copy)}, got "
          f"{sorted(logged_payloads)}."
      )
    for learner_id in needs_copy:
      payload = logged_payloads[learner_id]
      if isinstance(payload, Releasable) and payload is arrivals[learner_id].payload:
        raise ValueError(
            f"The logged payload of learner {learner_id} is its envelope's own payload, which the mailbox releases on "
            "eviction; log a separately owned materialized copy."
        )

    self._syncer_step = syncer_step
    for learner_id, envelope in arrivals.items():
      self._last_consumed[learner_id] = (envelope.order_key, envelope.timestamp.vector_ts.syncer_step)
    updates = {
        learner_id: LoggedInflightUpdate(
            learner_id=learner_id,
            order_key=arrivals[learner_id].order_key,
            consumed_at_syncer_step=syncer_step,
            fragment_id=fragment_id,
            timestamp=arrivals[learner_id].timestamp,
            payload=logged_payloads[learner_id],
        )
        for learner_id in sorted(needs_copy)
    }
    completed = []
    for snap in list(self._in_progress.values()):
      for learner_id in sorted(arrivals.keys() & snap.pending):
        envelope = arrivals[learner_id]
        if envelope.timestamp.vector_ts.syncer_step >= snap.s_ckpt:
          # The implicit ack: sent after the learner's checkpoint, so the restored learner sends it again.
          snap.pending.remove(learner_id)
          snap.ack_order_keys[learner_id] = envelope.order_key
        else:
          snap.logs[learner_id].append(updates[learner_id])
          self._refs.acquire(updates[learner_id].payload)
      if not snap.pending:
        completed.append(self._finalize(self._in_progress.pop(snap.s_ckpt), unacked=frozenset()))
    return completed

  def mark_learner_failed(self, learner_id: int) -> list[CausalSnapshot[PayloadT, OuterStateT]]:
    """Omits a failed learner from every snapshot it has not acked yet; returns the snapshots that completed.

    Report every peer recovery this way too, before the learner adopts the donor's state. Its partial logs in those
    snapshots are dropped; snapshots it already acked keep its log and its checkpoint. If releasing a dropped payload
    raises, the snapshots this call completed are released as well (the caller never receives them), every release is
    attempted, and the first error is re-raised.
    """
    self._check_open()
    self._check_learner_id(learner_id)
    if learner_id in self._offline:
      raise ValueError(f"Learner {learner_id} is already marked failed.")
    self._offline.add(learner_id)
    completed = []
    dropped: list[LoggedInflightUpdate[PayloadT]] = []
    for snap in list(self._in_progress.values()):
      if learner_id not in snap.pending:
        continue
      snap.pending.remove(learner_id)
      snap.failed.add(learner_id)
      dropped += snap.logs[learner_id]
      snap.logs[learner_id] = []
      if not snap.pending:
        completed.append(self._finalize(self._in_progress.pop(snap.s_ckpt), unacked=frozenset()))
    try:
      self._refs.drop(update.payload for update in dropped)
    except Exception as e:
      try:
        _run_all(snap.release for snap in completed)
      except Exception as release_error:  # pylint: disable=broad-exception-caught
        e.add_note(f"Releasing the snapshots this call completed also failed: {release_error!r}")
      raise
    return completed

  def mark_learner_rejoined(self, learner_id: int) -> None:
    """Starts tracking a recovered learner as a new incarnation whose order keys and stamps may restart.

    It stays omitted from the snapshots already in progress and is tracked by snapshots started from now on.
    """
    self._check_open()
    self._check_learner_id(learner_id)
    if learner_id not in self._offline:
      raise ValueError(f"Learner {learner_id} was not marked failed, so it cannot rejoin.")
    if (
        self._syncer_step is not None
        and self.is_checkpointable_step(self._syncer_step)
        and self._last_started != self._syncer_step
    ):
      # A learner rejoining with donor state at or past this step would be pending in its snapshot without having
      # checkpointed it.
      raise ValueError(
          f"Start the snapshot for step {self._syncer_step} before processing learner {learner_id}'s rejoin, or skip"
          " it."
      )
    self._offline.remove(learner_id)
    if learner_id in self._last_consumed:
      del self._last_consumed[learner_id]

  def flush_at_end_of_training(self) -> list[CausalSnapshot[PayloadT, OuterStateT]]:
    """Finalizes every in-progress snapshot in `s_ckpt` order once the syncer reaches its global budget.

    Learners that are still pending are listed in `unacked_at_flush`. The manager accepts no further events.
    """
    self._check_open()
    self._closed = True
    flushed = [self._finalize(snap, unacked=frozenset(snap.pending)) for snap in self._in_progress.values()]
    self._in_progress.clear()
    return flushed

  def discard_in_progress(self) -> list[int]:
    """Drops every in-progress snapshot unfinalized and returns their steps; for abnormal syncer shutdown.

    Releases the payloads that no finalized snapshot still holds and closes the manager. Safe to call from a
    `finally` block, including after `flush_at_end_of_training`.
    """
    self._closed = True
    discarded = list(self._in_progress)
    snaps = list(self._in_progress.values())
    self._in_progress.clear()
    self._refs.drop(payload for snap in snaps for payload in snap.payloads())
    return discarded

  def _finalize(
      self, snap: _InProgressSnapshot[PayloadT, OuterStateT], unacked: frozenset[int]
  ) -> CausalSnapshot[PayloadT, OuterStateT]:
    return CausalSnapshot(
        s_ckpt=snap.s_ckpt,
        syncer_ts=snap.syncer_ts,
        outer_params=snap.outer_params,
        outer_trace=snap.outer_trace,
        inflight_log={i: tuple(log) for i, log in snap.logs.items()},
        ack_order_keys=dict(snap.ack_order_keys),
        failed_learners=frozenset(snap.failed),
        unacked_at_flush=unacked,
        _lease=_Lease(self._refs, snap.payloads()),
    )

  def _check_open(self) -> None:
    if self._closed:
      raise ValueError("The snapshot manager was flushed or discarded and accepts no further events.")

  def _check_learner_id(self, learner_id: int) -> None:
    if not 0 <= learner_id < self._num_learners:
      raise ValueError(f"learner_id={learner_id} is out of range for num_learners={self._num_learners}.")

  def _check_arrival(self, syncer_step: int, learner_id: int, envelope: Envelope[ArrivalT]) -> None:
    """Validates one consumed envelope without changing any state."""
    self._check_learner_id(learner_id)
    if envelope.sender_id != learner_id:
      raise ValueError(f"Envelope from sender {envelope.sender_id} arrived in learner {learner_id}'s slot.")
    if learner_id in self._offline:
      raise ValueError(f"Learner {learner_id} is marked failed; report mark_learner_rejoined before consuming from it.")
    if envelope.timestamp.vector_ts.num_learners != self._num_learners:
      raise ValueError(f"Learner {learner_id}'s timestamp has {envelope.timestamp.vector_ts.num_learners} learners.")
    stamp = envelope.timestamp.vector_ts.syncer_step
    if stamp >= syncer_step:
      raise ValueError(f"Learner {learner_id} stamped syncer step {stamp}, which quorum {syncer_step} has not produced.")
    if learner_id in self._last_consumed:
      last_key, last_stamp = self._last_consumed[learner_id]
      if envelope.order_key <= last_key:
        raise ValueError(
            f"Learner {learner_id} order key {envelope.order_key} is not above its last consumed key {last_key}: an "
            "update consumed twice, or a reset not reported as fail plus rejoin."
        )
      if stamp < last_stamp:
        raise ValueError(
            f"Learner {learner_id} stamp {stamp} is below its last consumed stamp {last_stamp}: a peer recovery not "
            "reported as fail plus rejoin."
        )


@dataclasses.dataclass(frozen=True)
class ReplayItem(Generic[PayloadT]):
  """One logged update to re-deliver on restore, with the quorum that must consume it."""

  consumed_at_syncer_step: int  # Inject and consume `envelope` in this quorum, not earlier or later.
  fragment_id: int  # The fragment that quorum syncs; `envelope.payload` holds only this fragment.
  envelope: Envelope[PayloadT]


def replay_schedule(
    s_ckpt: int,
    learner_id: int,
    inflight_log: Sequence[LoggedInflightUpdate[PayloadT]],
    ack_order_key: int | None,
    last_sent_order_key: int,
) -> list[ReplayItem[PayloadT]]:
  """Returns, in consumption order, the logged updates of one learner to re-deliver on restore.

  Every logged update is replayed: under the learner checkpoint contract it was sent before the learner's checkpoint,
  and the restored learner sends only what follows it, starting with its ack again. `ack_order_key` (None for a learner
  in `unacked_at_flush`) and `last_sent_order_key` (from the learner's checkpoint) only validate the cut:
  `last logged key <= last_sent_order_key < ack_order_key`. A learner whose last pre-checkpoint send was superseded
  in its mailbox (never consumed) has `last_sent_order_key` above its last logged key, which is valid.

  The restore path must deliver each item's envelope to quorum `consumed_at_syncer_step`, which syncs `fragment_id`:
  pass every learner's schedule to `policy.SyncerPolicyBase.restore`, which injects the envelopes into a fresh channel
  and has each quorum merge its items. Injecting every item up front without it lets a latest-wins policy skip earlier
  items, and lets any policy feed a fragment's data to a quorum that syncs another fragment. The envelopes own their
  payloads once injected, so build the log from payloads loaded at restore (`LoggedInflightUpdate.from_dict`), not
  from a live `CausalSnapshot` that would release them too.

  Raises:
    ValueError: if the log is not one learner's replay log in consumption order, or the cut violates the learner
      checkpoint contract (e.g. the learner sent its ack or later messages before checkpointing, which the restored
      run would lose).
  """
  for idx, update in enumerate(inflight_log):
    if update.learner_id != learner_id:
      raise ValueError(f"Logged update of learner {update.learner_id} found in the log of learner {learner_id}.")
    if update.timestamp.vector_ts.syncer_step >= s_ckpt:
      raise ValueError(
          f"Learner {learner_id}'s log holds key {update.order_key} stamped >= {s_ckpt}: acks are never logged."
      )
    if update.consumed_at_syncer_step <= s_ckpt:
      raise ValueError(f"Learner {learner_id}'s key {update.order_key} was consumed at or before step {s_ckpt}.")
    if idx > 0 and (
        update.order_key <= inflight_log[idx - 1].order_key
        or update.consumed_at_syncer_step <= inflight_log[idx - 1].consumed_at_syncer_step
    ):
      raise ValueError(f"Learner {learner_id}'s log is not in consumption order at key {update.order_key}.")
  if ack_order_key is not None:
    if inflight_log and inflight_log[-1].order_key >= ack_order_key:
      raise ValueError(f"Learner {learner_id}'s log reaches its ack key {ack_order_key}.")
    if last_sent_order_key >= ack_order_key:
      raise ValueError(
          f"Learner {learner_id} sent key {last_sent_order_key} before checkpointing step {s_ckpt}, at or after its "
          f"ack key {ack_order_key}: those messages are neither logged nor sent again by the restored learner."
      )
  if inflight_log and inflight_log[-1].order_key > last_sent_order_key:
    raise ValueError(
        f"Learner {learner_id}'s checkpoint (last sent key {last_sent_order_key}) predates logged key "
        f"{inflight_log[-1].order_key}, which it sent before crossing step {s_ckpt}."
    )
  return [
      ReplayItem(
          consumed_at_syncer_step=u.consumed_at_syncer_step,
          fragment_id=u.fragment_id,
          envelope=Envelope(sender_id=learner_id, order_key=u.order_key, timestamp=u.timestamp, payload=u.payload),
      )
      for u in inflight_log
  ]
