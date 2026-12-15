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

Protocol (arXiv:2604.21428, App. E.2). Learners stamp every message with the latest syncer step they have seen, so
syncer steps double as snapshot markers and no marker messages are sent:
  1. Right after completing a checkpointable step `s_ckpt`, the syncer starts a snapshot with copies of its outer
     parameters and outer optimizer trace, and keeps training.
  2. A learner treats the first syncer update with `syncer_step >= s_ckpt` as the marker and checkpoints, so its first
     message stamped `>= s_ckpt` is its implicit ack.
  3. Every message the syncer consumes from a learner after `s_ckpt`, up to and including that learner's ack, is
     logged. The ack is logged because a learner that sends before it checkpoints has already passed it; at restore,
     `replay_envelopes` keeps exactly the logged messages the restored learner will not send again.
  4. The snapshot completes once every learner that was active at `s_ckpt` has acked or failed.

Decisions:
  * Overlapping snapshots are supported: a snapshot may start while older ones still wait for acks. A consumed message
    is logged in every snapshot still waiting for its sender, and snapshots completed by one event are returned in
    `s_ckpt` order.
  * Failed learners are omitted, as in the paper. A learner that fails before acking (or is offline when the snapshot
    starts) is listed in `failed_learners` and its partial log is dropped; on restore it goes through peer recovery
    instead of loading its own checkpoint. A learner that rejoins stays omitted from snapshots that started before it
    rejoined, because its recovered state never passed through their `s_ckpt`. Later snapshots track it normally.
  * Within one learner incarnation, consumed order keys must strictly increase, otherwise `ValueError`. A repeated key
    means one update was consumed twice, which a mailbox replay (a same-key put replaces) cannot reproduce. A lower key
    means a participant reset was not reported through `mark_learner_rejoined`. Duplicates created by a restore never
    reach the manager: a mailbox keeps one envelope per key, and the policy only consumes keys above its last one.
  * `flush_at_end_of_training` finalizes every pending snapshot in `s_ckpt` order and lists the learners that are
    still pending in `unacked_at_flush`. Their logs are complete because the syncer consumes nothing more, and they
    checkpoint `s_ckpt` when they receive the final syncer update.
  * Payload ownership: a mailbox owns its envelopes' payloads (e.g. deferred handles to learner host snapshots) and
    releases them when a watermark evicts them, so the manager never keeps an `Envelope.payload`. The syncer passes
    materialized copies that it owns separately (`logged_payloads`, taken before any buffer donation), and the manager
    rejects a `Releasable` payload that is the envelope's own. Overlapping snapshots share logged payloads. A
    `Releasable` logged payload or outer copy is released once no in-progress or unreleased finalized snapshot holds
    it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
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

  A straggler catching up can cross several at once. For each returned step it must checkpoint after applying the
  syncer updates through that step and before applying later ones; otherwise its checkpoint reflects syncer updates
  that the snapshot's outer state does not contain. Do not apply this rule across a peer-recovery jump: the recovered
  state never passed through the skipped steps.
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
  """One learner update the syncer consumed after `s_ckpt`, recorded for replay on restore."""

  learner_id: int
  order_key: int  # Order key of the consumed envelope (the learner step it was sent at).
  consumed_at_syncer_step: int  # The quorum that consumed it; a replay must feed it to the same step.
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
    first_error: Exception | None = None
    for payload in to_release:
      try:
        payload.release()
      except Exception as e:  # pylint: disable=broad-exception-caught
        # Their counts are already gone, so a payload skipped here would never be released; re-raised below.
        first_error = first_error or e
    if first_error is not None:
      raise first_error


class _Lease:
  """A finalized snapshot's references to its payloads, dropped exactly once."""

  def __init__(self, refs: _PayloadRefCounts, payloads: list[object]):
    self._refs = refs
    self._payloads: list[object] | None = payloads

  def drop(self) -> None:
    if self._payloads is None:
      raise ValueError("This snapshot was already released.")
    payloads, self._payloads = self._payloads, None
    self._refs.drop(payloads)


@dataclasses.dataclass(frozen=True, eq=False)
class CausalSnapshot(Generic[PayloadT, OuterStateT]):
  """A finalized snapshot at syncer step `s_ckpt`, holding everything persistence and restore need.

  It holds references to its outer copies and logged payloads until `release()`, which its owner calls once they are
  persisted or no longer needed. Payloads must not be used after that.
  """

  s_ckpt: int
  syncer_ts: CompositeTimestamp
  outer_params: OuterStateT
  outer_trace: OuterStateT
  # learner_id -> logged updates in consumption order (ascending order key), with an entry for every learner.
  inflight_log: Mapping[int, tuple[LoggedInflightUpdate[PayloadT], ...]]
  ack_order_keys: Mapping[int, int]  # learner_id -> order key of its implicit ack.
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
    * each snapshot start, through `start_snapshot`, right after completing a checkpointable step;
    * learner failures and rejoins, through `mark_learner_failed` and `mark_learner_rejoined`;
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
    self._last_order_key: dict[int, int] = {}  # Per learner, for its current incarnation.
    self._syncer_step: int | None = None  # Latest syncer step reported by any event.
    self._last_started: int | None = None
    self._closed = False
    self._refs = _PayloadRefCounts()

  def is_checkpointable_step(self, syncer_step: int) -> bool:
    return is_checkpointable_step(syncer_step, self._period)

  @property
  def in_progress_steps(self) -> tuple[int, ...]:
    return tuple(self._in_progress)

  @property
  def pending_learners(self) -> frozenset[int]:
    """Learners some in-progress snapshot still waits for: exactly the arrivals that need a logged copy."""
    return frozenset().union(*(snap.pending for snap in self._in_progress.values()))

  def pending_acks(self, s_ckpt: int) -> frozenset[int]:
    if s_ckpt not in self._in_progress:
      raise ValueError(f"No snapshot in progress at syncer step {s_ckpt}; in progress: {self.in_progress_steps}.")
    return frozenset(self._in_progress[s_ckpt].pending)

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
    if not self.is_checkpointable_step(s_ckpt):
      raise ValueError(f"Syncer step {s_ckpt} is not checkpointable with period {self._period}.")
    if self._syncer_step is not None and s_ckpt < self._syncer_step:
      raise ValueError(f"Cannot start a snapshot at step {s_ckpt} after syncer step {self._syncer_step}.")
    if self._last_started is not None and s_ckpt <= self._last_started:
      raise ValueError(f"A snapshot was already started at step {self._last_started} (>= {s_ckpt}).")
    self._syncer_step = s_ckpt
    self._last_started = s_ckpt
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
      logged_payloads: learner_id -> materialized copy of that learner's fragment, for exactly the arrivals in
        `pending_learners` (empty when no snapshot is in progress). Each copy must outlive buffer donation and must
        not be the envelope's own `Releasable` payload, which its mailbox releases on eviction.

    Raises:
      ValueError: on an inconsistent quorum; the manager is left unchanged.
    """
    self._check_open()
    if self._syncer_step is not None and syncer_step <= self._syncer_step:
      raise ValueError(f"Quorum step {syncer_step} is not after the latest reported syncer step {self._syncer_step}.")
    for learner_id, envelope in arrivals.items():
      self._check_arrival(syncer_step, learner_id, envelope)
    needs_log = arrivals.keys() & self.pending_learners
    if logged_payloads.keys() != needs_log:
      raise ValueError(
          f"logged_payloads must cover exactly the pending arrivals {sorted(needs_log)}, got {sorted(logged_payloads)}."
      )
    for learner_id in needs_log:
      if (
          isinstance(logged_payloads[learner_id], Releasable)
          and logged_payloads[learner_id] is arrivals[learner_id].payload
      ):
        raise ValueError(
            f"The logged payload of learner {learner_id} is its envelope's own payload, which the mailbox releases on "
            "eviction; log a separately owned materialized copy."
        )

    self._syncer_step = syncer_step
    for learner_id, envelope in arrivals.items():
      self._last_order_key[learner_id] = envelope.order_key
    updates = [
        LoggedInflightUpdate(
            learner_id=learner_id,
            order_key=arrivals[learner_id].order_key,
            consumed_at_syncer_step=syncer_step,
            fragment_id=fragment_id,
            timestamp=arrivals[learner_id].timestamp,
            payload=logged_payloads[learner_id],
        )
        for learner_id in sorted(needs_log)
    ]
    completed = []
    for snap in list(self._in_progress.values()):
      for update in updates:
        if update.learner_id not in snap.pending:
          continue  # Acked: a restored learner sends its later messages again. Omitted: it is recovered instead.
        snap.logs[update.learner_id].append(update)
        self._refs.acquire(update.payload)
        if update.timestamp.vector_ts.syncer_step >= snap.s_ckpt:  # The implicit ack is logged too.
          snap.pending.remove(update.learner_id)
          snap.ack_order_keys[update.learner_id] = update.order_key
      if not snap.pending:
        completed.append(self._finalize(self._in_progress.pop(snap.s_ckpt), unacked=frozenset()))
    return completed

  def mark_learner_failed(self, learner_id: int) -> list[CausalSnapshot[PayloadT, OuterStateT]]:
    """Omits a failed learner from every snapshot it has not acked yet; returns the snapshots that completed.

    Its partial logs there are dropped. Snapshots it already acked keep its log and its checkpoint.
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
    self._refs.drop(update.payload for update in dropped)
    return completed

  def mark_learner_rejoined(self, learner_id: int) -> None:
    """Starts tracking a recovered learner as a new incarnation whose order keys may restart.

    It stays omitted from the snapshots already in progress and is tracked by snapshots started from now on.
    """
    self._check_open()
    self._check_learner_id(learner_id)
    if learner_id not in self._offline:
      raise ValueError(f"Learner {learner_id} was not marked failed, so it cannot rejoin.")
    self._offline.remove(learner_id)
    if learner_id in self._last_order_key:
      del self._last_order_key[learner_id]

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
    if learner_id in self._last_order_key and envelope.order_key <= self._last_order_key[learner_id]:
      raise ValueError(
          f"Learner {learner_id} order key {envelope.order_key} is not above its last consumed key "
          f"{self._last_order_key[learner_id]}: an update consumed twice, or a reset not reported as a rejoin."
      )
    if envelope.timestamp.vector_ts.num_learners != self._num_learners:
      raise ValueError(f"Learner {learner_id}'s timestamp has {envelope.timestamp.vector_ts.num_learners} learners.")
    stamp = envelope.timestamp.vector_ts.syncer_step
    if stamp >= syncer_step:
      raise ValueError(f"Learner {learner_id} stamped syncer step {stamp}, which quorum {syncer_step} has not produced.")


def replay_envelopes(
    s_ckpt: int,
    learner_id: int,
    inflight_log: Sequence[LoggedInflightUpdate[PayloadT]],
    last_sent_order_key: int,
) -> list[Envelope[PayloadT]]:
  """Converts one learner's logged updates into the envelopes to re-inject into `to_syncer[learner_id]` on restore.

  `last_sent_order_key` is the order key of the last envelope the learner sent before its checkpoint for `s_ckpt`
  (record it in the learner checkpoint; `UNINITIALIZED_STEP` if it had sent none). Updates up to that key are
  replayed, since the restored learner has already passed them. The only logged update allowed after it is the
  implicit ack of a learner that checkpointed before sending it. That ack is not replayed because the restored learner
  sends it again, and a replayed copy could reflect syncer updates after `s_ckpt` and be consumed before the restored
  syncer reproduces them.

  Pass the result to `channel.inject_replay_messages(learner_id, envelopes)` on a fresh or reset mailbox. The
  envelopes then own their payloads, so build the log from payloads loaded at restore (`LoggedInflightUpdate.from_dict`)
  rather than from a live `CausalSnapshot` that would release them too. Each envelope must be consumed by the quorum
  at its update's `consumed_at_syncer_step`: a policy that only consumes the latest buffered envelope would skip
  earlier replayed ones, so it must drain replayed envelopes oldest first.

  Raises:
    ValueError: if the log is not one learner's log in consumption order, or does not match a learner checkpoint
      taken for `s_ckpt`.
  """
  replayed = []
  for idx, update in enumerate(inflight_log):
    if update.learner_id != learner_id:
      raise ValueError(f"Logged update of learner {update.learner_id} found in the log of learner {learner_id}.")
    if idx > 0 and update.order_key <= inflight_log[idx - 1].order_key:
      raise ValueError(f"Learner {learner_id}'s log is not in ascending order-key order at key {update.order_key}.")
    stamp = update.timestamp.vector_ts.syncer_step
    if stamp >= s_ckpt and idx != len(inflight_log) - 1:
      raise ValueError(f"Learner {learner_id}'s log continues after its ack (order key {update.order_key}).")
    if update.order_key <= last_sent_order_key:
      if stamp > s_ckpt:
        raise ValueError(
            f"Learner {learner_id} had seen syncer step {stamp} before its checkpoint, so that checkpoint is not the "
            f"one for step {s_ckpt}."
        )
      replayed.append(
          Envelope(sender_id=learner_id, order_key=update.order_key, timestamp=update.timestamp, payload=update.payload)
      )
    elif stamp < s_ckpt:
      raise ValueError(
          f"Learner {learner_id}'s checkpoint (last sent key {last_sent_order_key}) predates order key "
          f"{update.order_key}, which it sent before crossing step {s_ckpt}."
      )
  return replayed
