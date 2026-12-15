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

"""Unit tests for the Decoupled DiLoCo Chandy-Lamport snapshot state machine."""

import ast
import collections
import heapq
import itertools
import json
import os
import pathlib
import random
import subprocess
import sys

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.trainers.diloco.decoupled import snapshot as snapshot_lib
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, SingleThreadChannel
from maxtext.trainers.diloco.decoupled.snapshot import (
    CausalSnapshotManager,
    LoggedInflightUpdate,
    is_checkpointable_step,
    learner_checkpoint_steps_crossed,
    replay_envelopes,
)
from maxtext.trainers.diloco.decoupled.timestamps import (
    CompositeTimestamp,
    INITIAL_STEP,
    UNINITIALIZED_STEP,
    VectorTimestamp,
)

_DECOUPLED_DIR = pathlib.Path(snapshot_lib.__file__).parent
_SRC_ROOT = _DECOUPLED_DIR.parents[3]  # decoupled -> diloco -> trainers -> maxtext -> src

_ALL_KEYS = UNINITIALIZED_STEP - 1  # `peek_all_since(_ALL_KEYS)` returns every buffered envelope.


def _ts(seen_syncer_step, num_learners, learner_id=None, learner_step=0):
  """Timestamp whose syncer entry is `seen_syncer_step` (for a learner: the latest syncer step it has seen)."""
  vector = [UNINITIALIZED_STEP] * (num_learners + 1)
  if learner_id is not None:
    vector[learner_id] = learner_step
  vector[num_learners] = seen_syncer_step
  return CompositeTimestamp(VectorTimestamp(tuple(vector)))


def _msg(num_learners, learner_id, order_key, seen, payload=None):
  return Envelope(learner_id, order_key, _ts(seen, num_learners, learner_id, order_key), payload)


def _keys(log):
  return [update.order_key for update in log]


class _Payload:
  """Releasable payload that counts its releases."""

  def __init__(self, name):
    self.name = name
    self.release_count = 0

  def release(self):
    self.release_count += 1

  def __repr__(self):
    return f"_Payload({self.name!r}, released={self.release_count})"


class _Driver:
  """Drives a manager like the syncer does: logs a copy for exactly the arrivals that are pending somewhere."""

  def __init__(self, num_learners, period, releasable=False):
    self.k = num_learners
    self.manager = CausalSnapshotManager(num_learners, period)
    self.releasable = releasable
    self.copies = {}  # (learner_id, order_key) -> logged payload.

  def msg(self, learner_id, order_key, seen, payload=None):
    return _msg(self.k, learner_id, order_key, seen, payload)

  def quorum(self, step, *messages):
    arrivals = {m.sender_id: m for m in messages}
    payloads = {}
    for i in arrivals.keys() & self.manager.pending_learners:
      payloads[i] = _Payload(f"copy-{i}-{arrivals[i].order_key}") if self.releasable else None
      self.copies[(i, arrivals[i].order_key)] = payloads[i]
    return self.manager.record_quorum(step, step % 3, arrivals, payloads)

  def start(self, step, outer=None, trace=None):
    return self.manager.start_snapshot(_ts(step, self.k), outer, trace)


class CheckpointScheduleTest(parameterized.TestCase):

  def test_checkpointable_steps_are_positive_multiples_of_the_period(self):
    self.assertEqual([s for s in range(-2, 10) if is_checkpointable_step(s, 3)], [3, 6, 9])
    manager = CausalSnapshotManager(num_learners=2, checkpoint_syncer_period=4)
    self.assertEqual([s for s in range(0, 13) if manager.is_checkpointable_step(s)], [4, 8, 12])

  @parameterized.parameters(
      (INITIAL_STEP, 0, 4, []),
      (INITIAL_STEP, 4, 4, [4]),
      (3, 4, 4, [4]),
      (4, 7, 4, []),
      (4, 8, 4, [8]),
      (1, 13, 4, [4, 8, 12]),  # A straggler catching up crosses several checkpointable steps at once.
      (5, 5, 4, []),
      (UNINITIALIZED_STEP, 2, 1, [1, 2]),
  )
  def test_learner_checkpoint_steps_crossed(self, prev, curr, period, expected):
    self.assertEqual(learner_checkpoint_steps_crossed(prev, curr, period), expected)

  def test_invalid_schedule_arguments_raise(self):
    with self.assertRaisesRegex(ValueError, "checkpoint_syncer_period"):
      learner_checkpoint_steps_crossed(0, 4, 0)
    with self.assertRaisesRegex(ValueError, "checkpoint_syncer_period"):
      CausalSnapshotManager(num_learners=2, checkpoint_syncer_period=0)
    with self.assertRaisesRegex(ValueError, "num_learners"):
      CausalSnapshotManager(num_learners=0, checkpoint_syncer_period=2)
    with self.assertRaisesRegex(ValueError, "cannot decrease"):
      learner_checkpoint_steps_crossed(5, 4, 2)


class CausalSnapshotManagerTest(parameterized.TestCase):

  def test_logs_exact_inflight_messages_under_out_of_order_arrivals(self):
    d = _Driver(num_learners=3, period=4)
    # Consumed before the snapshot: part of the outer state at step 4, never logged.
    d.quorum(1, d.msg(0, 0, -1), d.msg(1, 0, -1))
    d.quorum(2, d.msg(2, 0, -1))
    d.quorum(3, d.msg(1, 1, 1), d.msg(0, 1, 2))
    d.quorum(4, d.msg(0, 2, 3))
    self.assertEqual(d.start(4), [])

    self.assertEqual(d.quorum(5, d.msg(2, 1, 1), d.msg(0, 3, 3)), [])
    self.assertEqual(d.manager.pending_acks(4), {0, 1, 2})
    self.assertEqual(d.quorum(6, d.msg(1, 2, 3), d.msg(0, 4, 5)), [])  # Learner 0 acks with a stamp past 4.
    self.assertEqual(d.manager.pending_acks(4), {1, 2})
    self.assertEqual(d.quorum(7, d.msg(0, 5, 6), d.msg(2, 2, 4)), [])  # 0 is acked: key 5 is not logged.
    self.assertEqual(d.manager.pending_acks(4), {1})
    (snap,) = d.quorum(8, d.msg(1, 3, 4))

    self.assertEqual(snap.s_ckpt, 4)
    self.assertEqual(d.manager.in_progress_steps, ())
    logged = {
        i: [(u.order_key, u.consumed_at_syncer_step, u.fragment_id) for u in log] for i, log in snap.inflight_log.items()
    }
    self.assertEqual(logged, {0: [(3, 5, 2), (4, 6, 0)], 1: [(2, 6, 0), (3, 8, 2)], 2: [(1, 5, 2), (2, 7, 1)]})
    self.assertEqual(dict(snap.ack_order_keys), {0: 4, 1: 3, 2: 2})
    self.assertEqual(snap.inflight_log[2][0].timestamp, _ts(1, 3, 2, 1))
    self.assertEqual(snap.failed_learners, frozenset())
    self.assertEqual(snap.unacked_at_flush, frozenset())

  @parameterized.parameters(4, 6)
  def test_first_ack_is_logged_and_nothing_after_it(self, ack_stamp):
    d = _Driver(num_learners=2, period=4)
    d.start(4)
    d.quorum(5, d.msg(0, 10, 3))
    d.quorum(8, d.msg(0, 11, ack_stamp))
    self.assertEqual(d.manager.pending_acks(4), {1})
    self.assertEqual(d.manager.pending_learners, {1})
    with self.assertRaisesRegex(ValueError, "exactly the pending arrivals"):  # Acked: a copy would be wasted.
      d.manager.record_quorum(9, 0, {0: d.msg(0, 12, 7)}, {0: None})
    d.quorum(9, d.msg(0, 12, 7), d.msg(1, 20, 3))
    (snap,) = d.quorum(10, d.msg(0, 13, 9), d.msg(1, 21, 9))
    self.assertEqual(_keys(snap.inflight_log[0]), [10, 11])
    self.assertEqual(_keys(snap.inflight_log[1]), [20, 21])
    self.assertEqual(dict(snap.ack_order_keys), {0: 11, 1: 21})

  def test_placeholder_slots_are_neither_logged_nor_acks(self):
    d = _Driver(num_learners=3, period=2)
    d.start(2)
    ack0 = d.msg(0, 5, 2)
    # Learners 1 and 2 are missing from this quorum (zero-weight placeholder slots), so they have no envelope.
    with self.assertRaisesRegex(ValueError, "exactly the pending arrivals"):
      d.manager.record_quorum(3, 0, {0: ack0}, {0: None, 1: None})
    with self.assertRaisesRegex(ValueError, "exactly the pending arrivals"):
      d.manager.record_quorum(3, 0, {0: ack0}, {})
    self.assertEqual(d.manager.pending_acks(2), {0, 1, 2})  # Rejected calls changed nothing.
    d.quorum(3, ack0)
    self.assertEqual(d.manager.pending_acks(2), {1, 2})
    (snap,) = d.quorum(4, d.msg(1, 0, 3), d.msg(2, 0, 3))
    self.assertEqual({i: _keys(log) for i, log in snap.inflight_log.items()}, {0: [5], 1: [0], 2: [0]})

  def test_failed_learner_does_not_block_completion(self):
    d = _Driver(num_learners=3, period=2, releasable=True)
    outer, trace = _Payload("outer"), _Payload("trace")
    d.start(2, outer, trace)
    d.quorum(3, d.msg(2, 0, 1), d.msg(0, 0, 2))
    d.quorum(4, d.msg(1, 0, 3))
    self.assertEqual(d.manager.pending_acks(2), {2})
    self.assertEqual(d.manager.mark_learner_failed(0), [])  # Already acked: its log and checkpoint stay.
    (snap,) = d.manager.mark_learner_failed(2)

    self.assertEqual(snap.failed_learners, {2})
    self.assertEqual(snap.inflight_log[2], ())  # Omitted: restored through peer recovery, nothing replayed.
    self.assertEqual(dict(snap.ack_order_keys), {0: 0, 1: 0})
    self.assertEqual(_keys(snap.inflight_log[0]), [0])
    self.assertEqual(d.copies[(2, 0)].release_count, 1)  # The dropped partial log is released right away.
    self.assertEqual([d.copies[(0, 0)].release_count, d.copies[(1, 0)].release_count, outer.release_count], [0, 0, 0])
    with self.assertRaisesRegex(ValueError, "marked failed"):
      d.quorum(5, d.msg(2, 1, 4))
    snap.release()
    self.assertEqual([p.release_count for p in d.copies.values()], [1, 1, 1])
    self.assertEqual([outer.release_count, trace.release_count], [1, 1])

  def test_learners_offline_at_start_are_omitted(self):
    d = _Driver(num_learners=3, period=2)
    d.manager.mark_learner_failed(1)
    d.start(2)
    self.assertEqual(d.manager.pending_acks(2), {0, 2})
    (snap,) = d.quorum(3, d.msg(0, 0, 2), d.msg(2, 0, 2))
    self.assertEqual(snap.failed_learners, {1})

  def test_snapshot_with_no_online_learner_completes_at_start(self):
    d = _Driver(num_learners=2, period=2)
    d.manager.mark_learner_failed(0)
    d.manager.mark_learner_failed(1)
    (snap,) = d.start(2)
    self.assertEqual((snap.s_ckpt, snap.failed_learners), (2, {0, 1}))
    self.assertEqual(d.manager.in_progress_steps, ())

  def test_rejoined_learner_stays_omitted_from_running_snapshot(self):
    d = _Driver(num_learners=3, period=2)
    d.quorum(1, d.msg(1, 7, -1))
    d.quorum(2, d.msg(0, 0, 1))
    d.start(2)
    d.quorum(3, d.msg(1, 8, 1))
    d.manager.mark_learner_failed(1)
    d.manager.mark_learner_rejoined(1)
    # The recovered incarnation restarts its order keys and already stamps a step past 2, but it never passed through
    # step 2, so this is not an ack and is not logged.
    d.quorum(4, d.msg(1, 0, 3))
    self.assertEqual(d.manager.pending_acks(2), {0, 2})
    d.start(4)
    self.assertEqual(d.manager.pending_acks(4), {0, 1, 2})  # Snapshots started after the rejoin track it.
    (snap2,) = d.quorum(5, d.msg(0, 1, 4), d.msg(2, 0, 4))
    (snap4,) = d.quorum(6, d.msg(1, 1, 5))
    self.assertEqual((snap2.failed_learners, snap2.inflight_log[1]), ({1}, ()))
    self.assertEqual((snap4.failed_learners, _keys(snap4.inflight_log[1])), (frozenset(), [1]))

  def test_overlapping_snapshots_share_messages_and_complete_in_order(self):
    d = _Driver(num_learners=2, period=2)
    d.quorum(1, d.msg(0, 0, -1), d.msg(1, 0, -1))
    d.quorum(2, d.msg(0, 1, 1))
    d.start(2)
    d.quorum(3, d.msg(0, 2, 1))
    d.quorum(4, d.msg(0, 3, 2))  # Learner 0 acks 2.
    d.start(4)
    self.assertEqual(d.manager.in_progress_steps, (2, 4))
    d.quorum(5, d.msg(0, 4, 4))  # Acks 4; not logged in 2, which 0 already acked.
    d.quorum(6, d.msg(1, 1, 0))  # A straggler's message is in flight for both snapshots.
    self.assertEqual(d.manager.pending_learners, {1})
    snap2, snap4 = d.quorum(7, d.msg(1, 2, 5))  # One message acks both.

    self.assertEqual((snap2.s_ckpt, snap4.s_ckpt), (2, 4))
    self.assertEqual({i: _keys(log) for i, log in snap2.inflight_log.items()}, {0: [2, 3], 1: [1, 2]})
    self.assertEqual({i: _keys(log) for i, log in snap4.inflight_log.items()}, {0: [4], 1: [1, 2]})
    self.assertIs(snap2.inflight_log[1][0], snap4.inflight_log[1][0])
    self.assertEqual((dict(snap2.ack_order_keys), dict(snap4.ack_order_keys)), ({0: 3, 1: 2}, {0: 4, 1: 2}))

  def test_end_of_training_flush_finalizes_pending_snapshots_in_order(self):
    d = _Driver(num_learners=3, period=2)
    d.start(2)
    d.quorum(3, d.msg(0, 0, 2), d.msg(1, 0, 1))
    d.quorum(4, d.msg(2, 0, 3))
    d.start(4)
    snap2, snap4 = d.manager.flush_at_end_of_training()

    self.assertEqual((snap2.s_ckpt, snap2.unacked_at_flush, dict(snap2.ack_order_keys)), (2, {1}, {0: 0, 2: 0}))
    self.assertEqual(_keys(snap2.inflight_log[1]), [0])  # Complete: the syncer consumes nothing more.
    self.assertEqual((snap4.s_ckpt, snap4.unacked_at_flush), (4, {0, 1, 2}))
    with self.assertRaisesRegex(ValueError, "accepts no further events"):
      d.quorum(5, d.msg(0, 1, 4))
    with self.assertRaisesRegex(ValueError, "accepts no further events"):
      d.start(6)
    with self.assertRaisesRegex(ValueError, "accepts no further events"):
      d.manager.mark_learner_failed(0)
    self.assertEqual(d.manager.discard_in_progress(), [])  # Still safe from a `finally` block.

  @parameterized.named_parameters(("duplicate", 0), ("regression", -1))
  def test_non_increasing_order_keys_raise_and_change_nothing(self, key_offset):
    d = _Driver(num_learners=2, period=2)
    d.start(2)
    d.quorum(3, d.msg(0, 5, 1))
    with self.assertRaisesRegex(ValueError, "not above its last consumed key 5"):
      d.quorum(4, d.msg(0, 5 + key_offset, 1))
    d.quorum(4, d.msg(0, 6, 3))  # Step 4 and the logs were untouched by the rejected call.
    (snap,) = d.quorum(5, d.msg(1, 5, 4))  # The same key from another learner is unrelated.
    self.assertEqual(_keys(snap.inflight_log[0]), [5, 6])

  @parameterized.named_parameters(
      ("sender_mismatch", None, lambda m: m.record_quorum(1, 0, {0: _msg(2, 1, 0, -1)}, {}), "in learner 0's slot"),
      ("learner_out_of_range", None, lambda m: m.record_quorum(1, 0, {2: _msg(2, 2, 0, -1)}, {}), "out of range"),
      ("stamp_from_the_future", None, lambda m: m.record_quorum(3, 0, {0: _msg(2, 0, 0, 3)}, {}), "has not produced"),
      ("wrong_vector_length", None, lambda m: m.record_quorum(1, 0, {0: _msg(3, 0, 0, -1)}, {}), "has 3 learners"),
      (
          "quorum_at_started_step",
          lambda m: m.start_snapshot(_ts(2, 2), None, None),
          lambda m: m.record_quorum(2, 0, {}, {}),
          "not after",
      ),
      ("not_checkpointable", None, lambda m: m.start_snapshot(_ts(3, 2), None, None), "not checkpointable"),
      (
          "started_twice",
          lambda m: m.start_snapshot(_ts(2, 2), None, None),
          lambda m: m.start_snapshot(_ts(2, 2), None, None),
          "already started",
      ),
      (
          "start_behind_syncer",
          lambda m: m.record_quorum(5, 0, {}, {}),
          lambda m: m.start_snapshot(_ts(4, 2), None, None),
          "after syncer step 5",
      ),
      ("syncer_ts_length", None, lambda m: m.start_snapshot(_ts(2, 3), None, None), "syncer_ts has 3 learners"),
      ("failed_twice", lambda m: m.mark_learner_failed(1), lambda m: m.mark_learner_failed(1), "already marked failed"),
      ("rejoin_without_failure", None, lambda m: m.mark_learner_rejoined(1), "cannot rejoin"),
      ("unknown_snapshot", None, lambda m: m.pending_acks(2), "No snapshot in progress"),
  )
  def test_inconsistent_events_raise(self, setup, action, regex):
    manager = CausalSnapshotManager(num_learners=2, checkpoint_syncer_period=2)
    if setup is not None:
      setup(manager)
    with self.assertRaisesRegex(ValueError, regex):
      action(manager)


class PayloadLifetimeTest(parameterized.TestCase):

  def _overlapping(self):
    """Snapshot 2 (finalized, unreleased) and snapshot 4 (still waiting for learner 1) share learner 1's key 1."""
    d = _Driver(num_learners=2, period=2, releasable=True)
    outers = {s: (_Payload(f"outer-{s}"), _Payload(f"trace-{s}")) for s in (2, 4)}
    d.start(2, *outers[2])
    d.quorum(3, d.msg(0, 0, 2))
    d.quorum(4, d.msg(1, 0, 1))
    d.start(4, *outers[4])
    (snap2,) = d.quorum(5, d.msg(0, 1, 4), d.msg(1, 1, 2))  # Learner 1 acks 2 with key 1; still pending for 4.
    self.assertEqual(d.manager.pending_acks(4), {1})
    return d, outers, snap2

  def test_shared_payload_is_released_once_after_the_last_snapshot_release(self):
    d, outers, snap2 = self._overlapping()
    d.quorum(6, d.msg(1, 2, 3))  # Logged for 4 only.
    (snap4,) = d.quorum(7, d.msg(1, 3, 6))
    shared = d.copies[(1, 1)]
    self.assertIs(snap2.inflight_log[1][-1].payload, shared)
    self.assertIs(snap4.inflight_log[1][0].payload, shared)
    snap4.release()
    self.assertEqual(shared.release_count, 0)  # Snapshot 2 still holds it.
    self.assertEqual([p.release_count for p in outers[4]], [1, 1])
    released_with_4 = [(0, 1), (1, 2), (1, 3)]
    self.assertEqual(
        {key: p.release_count for key, p in d.copies.items()}, {key: int(key in released_with_4) for key in d.copies}
    )
    self.assertEqual([p.release_count for p in outers[2]], [0, 0])
    snap2.release()
    self.assertEqual({key: p.release_count for key, p in d.copies.items()}, {key: 1 for key in d.copies})
    self.assertEqual([p.release_count for p in outers[2]], [1, 1])
    with self.assertRaisesRegex(ValueError, "already released"):
      snap2.release()

  def test_failed_learner_log_is_released_unless_an_acked_snapshot_keeps_it(self):
    d, _, snap2 = self._overlapping()
    (snap4,) = d.manager.mark_learner_failed(1)
    shared = d.copies[(1, 1)]
    self.assertEqual((snap4.failed_learners, snap4.inflight_log[1]), ({1}, ()))
    self.assertEqual(shared.release_count, 0)  # Snapshot 2, which learner 1 acked, keeps it.
    self.assertEqual(_keys(snap2.inflight_log[1]), [0, 1])
    snap2.release()
    self.assertEqual(shared.release_count, 1)
    snap4.release()

  def test_discard_releases_only_payloads_no_finalized_snapshot_holds(self):
    d, outers, snap2 = self._overlapping()
    d.quorum(6, d.msg(1, 2, 3))
    self.assertEqual(d.manager.discard_in_progress(), [4])
    self.assertEqual([p.release_count for p in outers[4]], [1, 1])
    self.assertEqual([d.copies[key].release_count for key in [(0, 1), (1, 2), (1, 1)]], [1, 1, 0])
    with self.assertRaisesRegex(ValueError, "accepts no further events"):
      d.quorum(7, d.msg(1, 3, 6))
    snap2.release()
    self.assertEqual({key: p.release_count for key, p in d.copies.items()}, {key: 1 for key in d.copies})
    self.assertEqual([p.release_count for p in outers[2]], [1, 1])

  def test_rejects_logging_the_mailbox_owned_payload(self):
    d = _Driver(num_learners=1, period=2)
    d.start(2)
    deferred = _Payload("deferred")
    with self.assertRaisesRegex(ValueError, "separately owned materialized copy"):
      d.manager.record_quorum(3, 0, {0: d.msg(0, 0, 1, deferred)}, {0: deferred})

  def test_logged_copies_outlive_mailbox_eviction_of_deferred_handles(self):
    k = 2
    channel = InterThreadChannel(k)
    manager = CausalSnapshotManager(k, checkpoint_syncer_period=2)
    deferred = {}
    copies = {}  # (learner_id, order_key) -> logged copy.

    def put(i, key, seen):
      deferred[(i, key)] = _Payload(f"deferred-{i}-{key}")
      channel.to_syncer[i].put(_msg(k, i, key, seen, deferred[(i, key)]))

    def consume(step, learners):
      # Latest-wins policy: consume the newest envelope and evict older ones, releasing their deferred handles.
      arrivals = {i: channel.to_syncer[i].peek_latest() for i in learners}
      logged = {i: _Payload(f"copy-{i}-{arrivals[i].order_key}") for i in arrivals.keys() & manager.pending_learners}
      copies.update({(i, arrivals[i].order_key): payload for i, payload in logged.items()})
      done = manager.record_quorum(step, step % 3, arrivals, logged)
      for i, envelope in arrivals.items():
        channel.to_syncer[i].advance_watermark(envelope.order_key)
      return done

    put(0, 0, -1)
    put(1, 0, -1)
    consume(1, [0, 1])
    put(0, 1, 1)
    put(1, 1, 1)
    consume(2, [0, 1])
    manager.start_snapshot(_ts(2, k), None, None)
    put(1, 2, 1)  # In flight across step 2.
    consume(3, [1])
    put(0, 2, 2)
    put(1, 3, 3)
    (snap,) = consume(4, [0, 1])

    self.assertEqual(deferred[(1, 2)].release_count, 1)  # Evicted by the watermark...
    self.assertEqual(copies[(1, 2)].release_count, 0)  # ...while the snapshot's own copy stays valid.
    self.assertIs(snap.inflight_log[1][0].payload, copies[(1, 2)])
    self.assertFalse(any(u.payload in deferred.values() for log in snap.inflight_log.values() for u in log))

    # Persist (metadata + payloads), release the snapshot, then restore and replay into a fresh channel.
    persisted = {i: [(json.dumps(u.to_dict()), u.order_key) for u in log] for i, log in snap.inflight_log.items()}
    snap.release()
    self.assertEqual({key: c.release_count for key, c in copies.items()}, {(1, 2): 1, (0, 2): 1, (1, 3): 1})
    restored_payloads = {}
    restarted = InterThreadChannel(k)
    last_sent = {0: 1, 1: 2}  # Both checkpointed when they saw step >= 2, before sending their acks.
    for i, entries in persisted.items():
      log = []
      for meta, key in entries:
        restored_payloads[(i, key)] = _Payload(f"restored-{i}-{key}")
        log.append(LoggedInflightUpdate.from_dict(json.loads(meta), restored_payloads[(i, key)]))
      restarted.inject_replay_messages(i, replay_envelopes(snap.s_ckpt, i, log, last_sent[i]))
    self.assertEqual(restarted.to_syncer[0].peek_all_since(_ALL_KEYS), [])
    (replayed,) = restarted.to_syncer[1].peek_all_since(_ALL_KEYS)
    self.assertEqual((replayed.order_key, replayed.timestamp), (2, _ts(1, k, 1, 2)))
    self.assertIs(replayed.payload, restored_payloads[(1, 2)])


class ReplayTest(parameterized.TestCase):

  def _snapshot(self):
    """The out-of-order scenario: acks are 0 -> key 4 (stamp 5), 1 -> key 3 (stamp 4), 2 -> key 2 (stamp 4)."""
    d = _Driver(num_learners=3, period=4)
    d.start(4)
    d.quorum(5, d.msg(2, 1, 1), d.msg(0, 3, 3))
    d.quorum(6, d.msg(1, 2, 3), d.msg(0, 4, 5))
    d.quorum(7, d.msg(0, 5, 6), d.msg(2, 2, 4))
    (snap,) = d.quorum(8, d.msg(1, 3, 4))
    return snap

  @parameterized.named_parameters(("single_thread", SingleThreadChannel), ("inter_thread", InterThreadChannel))
  def test_replay_round_trips_through_channel_in_consumption_order(self, make_channel):
    snap = self._snapshot()
    # Learners 0 and 1 checkpointed before sending their acks; learner 2 sent its ack (stamped exactly 4) first.
    last_sent = {0: 3, 1: 2, 2: 2}
    channel = make_channel(3)
    for i in range(3):
      restored = [LoggedInflightUpdate.from_dict(u.to_dict(), payload=(i, u.order_key)) for u in snap.inflight_log[i]]
      channel.inject_replay_messages(i, replay_envelopes(snap.s_ckpt, i, restored, last_sent[i]))
    buffered = {i: channel.to_syncer[i].peek_all_since(_ALL_KEYS) for i in range(3)}
    self.assertEqual({i: [e.order_key for e in envs] for i, envs in buffered.items()}, {0: [3], 1: [2], 2: [1, 2]})
    for i, envs in buffered.items():
      for envelope in envs:
        self.assertEqual(envelope.sender_id, i)
        self.assertEqual(envelope.payload, (i, envelope.order_key))
        (original,) = [u for u in snap.inflight_log[i] if u.order_key == envelope.order_key]
        self.assertEqual(envelope.timestamp, original.timestamp)

  @parameterized.named_parameters(
      ("checkpointed_before_ack", 1, [0]),
      ("sent_ack_before_checkpoint", 2, [0, 2]),
      ("later_key", 9, [0, 2]),
  )
  def test_ack_is_replayed_only_if_sent_before_the_checkpoint(self, last_sent, expected_keys):
    d = _Driver(num_learners=1, period=2)
    d.start(2)
    d.quorum(3, d.msg(0, 0, 1))
    (snap,) = d.quorum(4, d.msg(0, 2, 2))
    envelopes = replay_envelopes(2, 0, snap.inflight_log[0], last_sent)
    self.assertEqual([e.order_key for e in envelopes], expected_keys)

  def test_replay_rejects_logs_that_do_not_match_the_checkpoint(self):
    snap = self._snapshot()
    log0 = list(snap.inflight_log[0])  # Keys 3 (stamp 3) and 4 (ack, stamp 5).
    cases = [
        ("predates order key 3", lambda: replay_envelopes(4, 0, log0, 2)),
        ("had seen syncer step 5", lambda: replay_envelopes(4, 0, log0, 4)),
        ("found in the log of learner 1", lambda: replay_envelopes(4, 1, log0, 3)),
        ("not in ascending order-key order", lambda: replay_envelopes(4, 0, [log0[0], log0[0]], 4)),
        ("continues after its ack", lambda: replay_envelopes(4, 0, log0 + [log0[1]], 9)),
    ]
    for regex, action in cases:
      with self.subTest(regex), self.assertRaisesRegex(ValueError, regex):
        action()

  def test_logged_update_dict_round_trip(self):
    update = self._snapshot().inflight_log[2][1]
    restored = LoggedInflightUpdate.from_dict(json.loads(json.dumps(update.to_dict())), payload=None)
    self.assertEqual(restored, update)


class _ProtocolSim:
  """Discrete-event run of K learners and a quorum syncer over a `SingleThreadChannel`, recording ground truth.

  Learners send at every boundary, stamped with the latest syncer step they have seen, and checkpoint each crossed
  checkpointable step after applying syncer updates through it. Messages reach the syncer's mailbox after a random
  per-learner FIFO delay, so the syncer can pass a checkpointable step while messages are still in flight.
  `ordering` places the checkpoint relative to the send:
    * "recv_save_send": checkpoint, then send (the paper's protocol; the ack is sent after the checkpoint).
    * "send_recv_save": send, then receive and checkpoint (the ack is sent at the next boundary).
    * "recv_send_save": receive, send, then checkpoint (the ack is sent before the checkpoint).
  """

  def __init__(self, seed, ordering, consume_oldest, with_failures):
    self.rng = random.Random(seed)
    self.k = self.rng.randint(2, 5)
    self.period = self.rng.randint(1, 3)
    self.num_steps = self.rng.randint(8, 30)
    self.min_ready = self.rng.randint(1, self.k)
    self.speeds = [self.rng.uniform(1.0, 4.0) for _ in range(self.k)]
    self.ordering = ordering
    self.consume_oldest = consume_oldest
    self.with_failures = with_failures
    self.channel = SingleThreadChannel(self.k)
    self.manager = CausalSnapshotManager(self.k, self.period)
    self.syncer_step = INITIAL_STEP
    self.last_consumed = [UNINITIALIZED_STEP] * self.k
    self.alive = [True] * self.k
    self.incarnation = [0] * self.k
    self.next_key = [0] * self.k
    self.seen = [INITIAL_STEP] * self.k
    self.last_sent = [UNINITIALIZED_STEP] * self.k
    self.sent = collections.defaultdict(list)  # (learner, incarnation) -> envelopes in send order.
    self.saves = {}  # (learner, s_ckpt) -> (incarnation, last sent order key).
    self.consumed = []  # (syncer_step, learner, incarnation, envelope).
    self.finalized = []
    self.logged_copies = []
    self.outer_copies = []
    self.max_overlap = 0
    self.now = 0.0
    self.last_delivery = [0.0] * self.k
    self._events = []
    self._seq = itertools.count()  # Tie-breaker, so envelopes are never compared.

  def _push(self, t, i, kind, envelope=None):
    heapq.heappush(self._events, (t, next(self._seq), i, kind, envelope))

  def _push_boundary(self, i):
    self._push(self.now + self.speeds[i] * self.rng.uniform(0.5, 1.5), i, "step")

  def run(self):
    """Runs until the syncer reaches its step budget, then lets learners checkpoint and flushes the manager."""
    for i in range(self.k):
      self._push_boundary(i)
    while self.syncer_step + 1 < self.num_steps:
      self.now, _, i, kind, envelope = heapq.heappop(self._events)
      if kind == "deliver":
        if envelope.payload.incarnation == self.incarnation[i]:  # A reset drops the old incarnation's messages.
          self.channel.to_syncer[i].put(envelope)
      elif kind == "rejoin":
        self._rejoin(i)
        self._push_boundary(i)
      elif self.with_failures and i != 0 and self.rng.random() < 0.06:
        self.alive[i] = False
        self.finalized += self.manager.mark_learner_failed(i)
        self._push(self.now + self.rng.uniform(3.0, 15.0), i, "rejoin")
      else:
        self._boundary(i)
        self._push_boundary(i)
      self._maybe_quorum()
    for i in range(self.k):
      if self.alive[i]:
        self._recv_and_save(i, send_before_first_save=False)  # Learners checkpoint on the final update, then exit.
    self.finalized += self.manager.flush_at_end_of_training()

  def _boundary(self, i):
    if self.ordering == "recv_save_send":
      self._recv_and_save(i, send_before_first_save=False)
      self._send(i)
    elif self.ordering == "send_recv_save":
      self._send(i)
      self._recv_and_save(i, send_before_first_save=False)
    else:
      self._recv_and_save(i, send_before_first_save=True)

  def _recv_and_save(self, i, send_before_first_save):
    """Applies syncer updates, checkpointing at each crossed step before applying later updates."""
    sent = False
    for s_ckpt in learner_checkpoint_steps_crossed(self.seen[i], self.syncer_step, self.period):
      self.seen[i] = s_ckpt  # Syncer updates applied through s_ckpt only.
      if send_before_first_save and not sent:
        self._send(i)
        sent = True
      self.saves[(i, s_ckpt)] = (self.incarnation[i], self.last_sent[i])
    self.seen[i] = self.syncer_step
    if send_before_first_save and not sent:
      self._send(i)

  def _send(self, i):
    key = self.next_key[i]
    self.next_key[i] += 1
    envelope = _msg(self.k, i, key, self.seen[i], payload=_Payload(f"deferred-{i}-{self.incarnation[i]}-{key}"))
    envelope.payload.incarnation = self.incarnation[i]
    self.sent[(i, self.incarnation[i])].append(envelope)
    self.last_sent[i] = key
    self.last_delivery[i] = max(self.last_delivery[i], self.now + self.rng.uniform(0.0, 3.0))  # FIFO per learner.
    self._push(self.last_delivery[i], i, "deliver", envelope)

  def _rejoin(self, i):
    self.channel.reset_participant(i)
    self.manager.mark_learner_rejoined(i)
    self.alive[i] = True
    self.incarnation[i] += 1
    self.last_consumed[i] = UNINITIALIZED_STEP
    self.next_key[i] = self.rng.randint(0, 3)  # A recovered learner's order keys may restart.
    self.seen[i] = self.syncer_step  # Peer recovery adopts the current step; no checkpoints across the jump.
    self.last_sent[i] = UNINITIALIZED_STEP
    self.last_delivery[i] = self.now

  def _maybe_quorum(self):
    """Forms one quorum from the delivered, unconsumed messages of online learners, as the syncer policy would."""
    online = [i for i in range(self.k) if self.alive[i]]
    ready = {}
    for i in online:
      unconsumed = self.channel.to_syncer[i].peek_all_since(self.last_consumed[i])
      if unconsumed:
        ready[i] = unconsumed[0] if self.consume_oldest else unconsumed[-1]
    if not ready or len(ready) < min(self.min_ready, len(online)):
      return
    if len(ready) < len(online) and self.rng.random() < 0.5:
      return  # Still inside the grace window.
    step = self.syncer_step + 1
    copies = {i: _Payload(f"copy-{i}-{ready[i].order_key}") for i in ready.keys() & self.manager.pending_learners}
    self.logged_copies += copies.values()
    self.finalized += self.manager.record_quorum(step, step % 3, ready, copies)
    for i, envelope in ready.items():
      self.consumed.append((step, i, envelope.payload.incarnation, envelope))
      self.last_consumed[i] = envelope.order_key
      self.channel.to_syncer[i].advance_watermark(envelope.order_key)
    self.syncer_step = step
    if self.manager.is_checkpointable_step(step):
      outer = (_Payload(f"outer-{step}"), _Payload(f"trace-{step}"))
      self.outer_copies += outer
      self.finalized += self.manager.start_snapshot(_ts(step, self.k), *outer)
    self.max_overlap = max(self.max_overlap, len(self.manager.in_progress_steps))

  def check(self, test, stats):
    """Asserts the restore invariant for every finalized snapshot, then releases them in random order."""
    test.assertEqual([snap.s_ckpt for snap in self.finalized], sorted({snap.s_ckpt for snap in self.finalized}))
    for snap in self.finalized:
      self._check_snapshot(test, snap, stats)
    stats["snapshots"] += len(self.finalized)
    stats["overlapping_runs"] += self.max_overlap >= 2
    for snap in self.rng.sample(self.finalized, len(self.finalized)):
      held = [snap.outer_params, snap.outer_trace] + [u.payload for log in snap.inflight_log.values() for u in log]
      test.assertEqual([p.release_count for p in held], [0] * len(held))
      snap.release()
    test.assertEqual(
        {p.name: p.release_count for p in self.logged_copies + self.outer_copies},
        {p.name: 1 for p in self.logged_copies + self.outer_copies},
    )

  def _check_snapshot(self, test, snap, stats):
    """Checks one finalized snapshot's log and replay against the recorded sends and consumptions."""
    s_ckpt = snap.s_ckpt
    for i in range(self.k):
      log = snap.inflight_log[i]
      if i in snap.failed_learners:
        test.assertEqual((log, i in snap.ack_order_keys), ((), False))
        stats["omitted"] += 1
        continue
      test.assertIn((i, s_ckpt), self.saves)  # Every learner the snapshot covers checkpointed s_ckpt.
      incarnation, last_sent = self.saves[(i, s_ckpt)]
      mine = [(s, env) for s, j, inc, env in self.consumed if j == i and inc == incarnation]
      before = [env for s, env in mine if s <= s_ckpt]
      after = [(s, env) for s, env in mine if s > s_ckpt]

      # The log is exactly what was consumed after s_ckpt, up to and including the first message stamped >= s_ckpt.
      expected = []
      for s, env in after:
        expected.append((env.order_key, env.timestamp, s))
        if env.timestamp.vector_ts.syncer_step >= s_ckpt:
          break
      test.assertEqual([(u.order_key, u.timestamp, u.consumed_at_syncer_step) for u in log], expected)
      if i in snap.ack_order_keys:
        test.assertEqual(snap.ack_order_keys[i], log[-1].order_key)
      else:
        test.assertIn(i, snap.unacked_at_flush)
        stats["unacked_at_flush"] += 1

      # Restore: the replayed log plus what the restored learner sends again (everything after its checkpoint)
      # reproduces exactly the sequence the syncer consumed from it after s_ckpt, with nothing delivered twice.
      replay = replay_envelopes(s_ckpt, i, log, last_sent)
      resent = [env for env in self.sent[(i, incarnation)] if env.order_key > last_sent]
      test.assertFalse({e.order_key for e in replay} & {e.order_key for e in resent})
      stream = {e.order_key: e.timestamp for e in replay + resent}
      consumed_after = [(env.order_key, env.timestamp) for _, env in after]
      test.assertEqual([(key, stream[key]) for key, _ in consumed_after if key in stream], consumed_after)
      test.assertEqual([e.order_key for e in replay], [key for key, _ in consumed_after if key <= last_sent])
      # Nothing already folded into the outer state at s_ckpt is sent again.
      test.assertTrue(all(env.order_key <= last_sent for env in before))
      stats["replayed"] += len(replay)
      if i in snap.ack_order_keys:
        ack_replayed = bool(replay) and replay[-1].order_key == snap.ack_order_keys[i]
        stats["acks_replayed" if ack_replayed else "acks_resent"] += 1


class RandomizedProtocolTest(parameterized.TestCase):

  @parameterized.product(
      ordering=["recv_save_send", "send_recv_save", "recv_send_save"],
      consume_oldest=[True, False],
      with_failures=[False, True],
  )
  def test_restored_states_plus_replay_reproduce_consumed_messages(self, ordering, consume_oldest, with_failures):
    stats = collections.Counter()
    for seed in range(40):
      sim = _ProtocolSim(seed, ordering, consume_oldest, with_failures)
      sim.run()
      with self.subTest(seed=seed):
        sim.check(self, stats)
    # Guard against a vacuous run: the interesting cases must actually occur.
    self.assertGreater(stats["snapshots"], 100)
    self.assertGreater(stats["replayed"], 20)
    self.assertGreater(stats["overlapping_runs"], 5)
    self.assertGreater(stats["unacked_at_flush"], 0)
    self.assertGreater(stats["acks_replayed" if ordering == "recv_send_save" else "acks_resent"], 20)
    if ordering != "recv_send_save":
      self.assertEqual(stats["acks_replayed"], 0)
    if with_failures:
      self.assertGreater(stats["omitted"], 5)


class ZeroJaxPurityTest(absltest.TestCase):

  def test_module_imports_without_jax(self):
    code = "\n".join(
        (
            "import sys",
            "import maxtext.trainers.diloco.decoupled.snapshot",
            "leaked = sorted(m for m in sys.modules if m.split('.')[0] in ('jax', 'jaxlib', 'orbax'))",
            "assert not leaked, leaked",
        )
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(_SRC_ROOT)},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    self.assertEqual(result.returncode, 0, result.stderr)

  def test_source_uses_only_stdlib_state_machine_imports(self):
    tree = ast.parse((_DECOUPLED_DIR / "snapshot.py").read_text(encoding="utf-8"))
    imported_roots = set()
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        imported_roots.update(alias.name.split(".")[0] for alias in node.names)
      elif isinstance(node, ast.ImportFrom):
        imported_roots.add(node.module.split(".")[0])
      elif isinstance(node, ast.Name):
        self.assertNotIn(node.id, ("open", "__import__"), f"snapshot.py:{node.lineno} uses {node.id}")
      elif isinstance(node, ast.Attribute):
        self.assertNotEqual(node.attr, "sleep", f"snapshot.py:{node.lineno} accesses .sleep")
    # No jax, orbax, time, os or importlib: no device runtime, no I/O, no clock.
    self.assertEqual(imported_roots, {"__future__", "collections", "dataclasses", "threading", "typing", "maxtext"})


if __name__ == "__main__":
  absltest.main()
