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
import threading

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.trainers.diloco.decoupled import snapshot as snapshot_lib
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, SingleThreadChannel
from maxtext.trainers.diloco.decoupled.snapshot import (
    CausalSnapshotManager,
    LoggedInflightUpdate,
    is_checkpointable_step,
    learner_checkpoint_steps_crossed,
    replay_schedule,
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
_JOIN_TIMEOUT_S = 5.0  # Only reached when a test is about to fail.


def _ts(seen_syncer_step, num_learners, learner_id=None, learner_step=0):
  """Timestamp whose syncer entry is `seen_syncer_step` (for a learner: the latest syncer step it has applied)."""
  vector = [UNINITIALIZED_STEP] * (num_learners + 1)
  if learner_id is not None:
    vector[learner_id] = learner_step
  vector[num_learners] = seen_syncer_step
  return CompositeTimestamp(VectorTimestamp(tuple(vector)))


def _msg(num_learners, learner_id, order_key, seen, payload=None):
  return Envelope(learner_id, order_key, _ts(seen, num_learners, learner_id, order_key), payload)


def _keys(log):
  return [update.order_key for update in log]


def _one(items):
  """Asserts that `items` holds exactly one element and returns it."""
  items = list(items)
  if len(items) != 1:
    raise AssertionError(f"Expected exactly one item, got {items!r}.")
  return items[0]


def _pair(items):
  """Asserts that `items` holds exactly two elements and returns them."""
  items = list(items)
  if len(items) != 2:
    raise AssertionError(f"Expected exactly two items, got {items!r}.")
  return items[0], items[1]


def _release_after_barrier(snap, barrier, errors):
  barrier.wait(_JOIN_TIMEOUT_S)
  try:
    snap.release()
  except ValueError as e:
    errors.append(e)  # Asserted on by the main thread.


def _ack_key(snap, learner_id):
  return snap.ack_order_keys[learner_id] if learner_id in snap.ack_order_keys else None


class _Payload:
  """Releasable payload that counts its releases."""

  def __init__(self, name):
    self.name = name
    self.release_count = 0

  def release(self):
    self.release_count += 1

  def __repr__(self):
    return f"_Payload({self.name!r}, released={self.release_count})"


class _FailingPayload(_Payload):
  """Releasable payload whose release raises (after counting)."""

  def release(self):
    super().release()
    raise RuntimeError(f"cannot release {self.name}")


class _Driver:
  """Drives a manager like the syncer does: logs a copy for exactly the arrivals in `copies_needed`."""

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
    for i in self.manager.copies_needed(arrivals):
      payloads[i] = _Payload(f"copy-{i}-{arrivals[i].order_key}") if self.releasable else None
      self.copies[(i, arrivals[i].order_key)] = payloads[i]
    return self.manager.record_quorum(step, step % 3, arrivals, payloads)

  def start(self, step, outer=None, trace=None):
    return self.manager.start_snapshot(_ts(step, self.k), outer, trace)


def _out_of_order_snapshot():
  """K=3, snapshot at 4 with arrivals interleaved across learners.

  Logged (key@consumed step, fragment): 0 -> [3@5 f2], 1 -> [2@6 f0], 2 -> [1@5 f2, 2@6 f0]. Acks: 0 -> key 4
  (stamped 5), 1 -> key 3 (stamped 4), 2 -> key 3 (stamped 4); learner 0's key 5 after its ack is ignored.
  """
  d = _Driver(num_learners=3, period=4)
  # Consumed before the snapshot: part of the outer state at step 4, never logged.
  d.quorum(1, d.msg(0, 0, -1), d.msg(1, 0, -1))
  d.quorum(2, d.msg(2, 0, -1))
  d.quorum(3, d.msg(1, 1, 1), d.msg(0, 1, 2))
  d.quorum(4, d.msg(0, 2, 3))
  d.start(4)
  d.quorum(5, d.msg(2, 1, 1), d.msg(0, 3, 3))
  d.quorum(6, d.msg(1, 2, 3), d.msg(0, 4, 5), d.msg(2, 2, 3))
  d.quorum(7, d.msg(0, 5, 6), d.msg(2, 3, 4))
  return d, _one(d.quorum(8, d.msg(1, 3, 4)))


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
    d, snap = _out_of_order_snapshot()
    self.assertEqual(snap.s_ckpt, 4)
    self.assertEqual(d.manager.in_progress_steps, ())
    logged = {
        i: [(u.order_key, u.consumed_at_syncer_step, u.fragment_id) for u in log] for i, log in snap.inflight_log.items()
    }
    self.assertEqual(logged, {0: [(3, 5, 2)], 1: [(2, 6, 0)], 2: [(1, 5, 2), (2, 6, 0)]})
    self.assertEqual(dict(snap.ack_order_keys), {0: 4, 1: 3, 2: 3})
    self.assertEqual(snap.inflight_log[2][0].timestamp, _ts(1, 3, 2, 1))
    self.assertEqual((snap.failed_learners, snap.unacked_at_flush), (frozenset(), frozenset()))
    self.assertEqual(sorted(d.copies), [(0, 3), (1, 2), (2, 1), (2, 2)])  # Acks never get a copy.

  @parameterized.parameters(4, 6)
  def test_ack_is_metadata_only_and_nothing_after_it_is_logged(self, ack_stamp):
    d = _Driver(num_learners=2, period=4)
    d.start(4)
    d.quorum(5, d.msg(0, 10, 3))
    ack = d.msg(0, 11, ack_stamp)
    self.assertEqual(d.manager.copies_needed({0: ack}), frozenset())
    d.quorum(8, ack)
    self.assertEqual(d.manager.pending_acks(4), {1})
    with self.assertRaisesRegex(ValueError, "copies_needed"):  # Acked: a copy would be wasted.
      d.manager.record_quorum(9, 0, {0: d.msg(0, 12, 7)}, {0: None})
    d.quorum(9, d.msg(0, 12, 7), d.msg(1, 20, 3))
    snap = _one(d.quorum(10, d.msg(0, 13, 9), d.msg(1, 21, 9)))
    self.assertEqual({i: _keys(log) for i, log in snap.inflight_log.items()}, {0: [10], 1: [20]})
    self.assertEqual(dict(snap.ack_order_keys), {0: 11, 1: 21})

  def test_placeholder_slots_are_neither_logged_nor_acks(self):
    d = _Driver(num_learners=3, period=2)
    d.start(2)
    inflight0 = d.msg(0, 5, 1)
    # Learners 1 and 2 are missing from this quorum (zero-weight placeholder slots), so they have no envelope.
    with self.assertRaisesRegex(ValueError, "copies_needed"):
      d.manager.record_quorum(3, 0, {0: inflight0}, {0: None, 1: None})
    with self.assertRaisesRegex(ValueError, "copies_needed"):
      d.manager.record_quorum(3, 0, {0: inflight0}, {})
    self.assertEqual(d.manager.pending_acks(2), {0, 1, 2})  # Rejected calls changed nothing.
    d.quorum(3, inflight0)
    self.assertEqual(d.manager.pending_acks(2), {0, 1, 2})
    snap = _one(d.quorum(4, d.msg(0, 6, 3), d.msg(1, 0, 3), d.msg(2, 0, 3)))
    self.assertEqual({i: _keys(log) for i, log in snap.inflight_log.items()}, {0: [5], 1: [], 2: []})

  def test_failed_learner_does_not_block_completion(self):
    d = _Driver(num_learners=3, period=2, releasable=True)
    outer, trace = _Payload("outer"), _Payload("trace")
    d.start(2, outer, trace)
    d.quorum(3, d.msg(2, 0, 1), d.msg(0, 0, 1))
    d.quorum(4, d.msg(0, 1, 3), d.msg(1, 0, 3))
    self.assertEqual(d.manager.pending_acks(2), {2})
    self.assertEqual(d.manager.mark_learner_failed(0), [])  # Already acked: its log and checkpoint stay.
    snap = _one(d.manager.mark_learner_failed(2))

    self.assertEqual(snap.failed_learners, {2})
    self.assertEqual(snap.inflight_log[2], ())  # Omitted: restored through peer recovery, nothing replayed.
    self.assertEqual(dict(snap.ack_order_keys), {0: 1, 1: 0})
    self.assertEqual(_keys(snap.inflight_log[0]), [0])
    self.assertEqual(d.copies[(2, 0)].release_count, 1)  # The dropped partial log is released right away.
    self.assertEqual([d.copies[(0, 0)].release_count, outer.release_count], [0, 0])
    with self.assertRaisesRegex(ValueError, "marked failed"):
      d.quorum(5, d.msg(2, 1, 4))
    snap.release()
    self.assertEqual([p.release_count for p in d.copies.values()], [1, 1])
    self.assertEqual([outer.release_count, trace.release_count], [1, 1])

  def test_learners_offline_at_start_are_omitted(self):
    d = _Driver(num_learners=3, period=2)
    d.manager.mark_learner_failed(1)
    d.start(2)
    self.assertEqual(d.manager.pending_acks(2), {0, 2})
    snap = _one(d.quorum(3, d.msg(0, 0, 2), d.msg(2, 0, 2)))
    self.assertEqual(snap.failed_learners, {1})

  def test_snapshot_with_no_online_learner_completes_at_start(self):
    d = _Driver(num_learners=2, period=2)
    d.manager.mark_learner_failed(0)
    d.manager.mark_learner_failed(1)
    snap = _one(d.start(2))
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
    # The recovered incarnation restarts its order keys and stamps a step past 2 from donor state, but it never
    # checkpointed step 2, so this is not an ack.
    d.quorum(4, d.msg(1, 0, 3))
    self.assertEqual(d.manager.pending_acks(2), {0, 2})
    d.start(4)
    self.assertEqual(d.manager.pending_acks(4), {0, 1, 2})  # Snapshots started after the rejoin track it.
    snap2 = _one(d.quorum(5, d.msg(0, 1, 4), d.msg(2, 0, 4)))
    snap4 = _one(d.quorum(6, d.msg(1, 1, 5)))
    self.assertEqual((snap2.failed_learners, snap2.inflight_log[1]), ({1}, ()))
    self.assertEqual((snap4.failed_learners, dict(snap4.ack_order_keys)), (frozenset(), {0: 1, 1: 1, 2: 0}))

  def test_rejoin_must_wait_for_the_snapshot_start(self):
    d = _Driver(num_learners=2, period=2)
    d.manager.mark_learner_failed(1)
    d.quorum(1, d.msg(0, 0, -1))
    d.manager.mark_learner_rejoined(1)  # Step 1 is not checkpointable.
    d.manager.mark_learner_failed(1)
    d.quorum(2, d.msg(0, 1, 1))
    with self.assertRaisesRegex(ValueError, "Start the snapshot for step 2 before"):
      d.manager.mark_learner_rejoined(1)
    d.start(2)
    d.manager.mark_learner_rejoined(1)
    snap = _one(d.quorum(3, d.msg(0, 2, 2), d.msg(1, 0, 2)))
    self.assertEqual(snap.failed_learners, {1})

  def test_overlapping_snapshots_share_messages_and_complete_in_order(self):
    d = _Driver(num_learners=2, period=2)
    d.quorum(1, d.msg(0, 0, -1), d.msg(1, 0, -1))
    d.quorum(2, d.msg(0, 1, 1))
    d.start(2)
    d.quorum(3, d.msg(0, 2, 1))
    d.quorum(4, d.msg(0, 3, 2))  # Learner 0 acks 2.
    d.start(4)
    self.assertEqual(d.manager.in_progress_steps, (2, 4))
    d.quorum(5, d.msg(0, 4, 4))  # Acks 4.
    d.quorum(6, d.msg(1, 1, 0))  # A straggler's message is in flight for both snapshots.
    snap2, snap4 = _pair(d.quorum(7, d.msg(1, 2, 5)))  # One message acks both.

    self.assertEqual((snap2.s_ckpt, snap4.s_ckpt), (2, 4))
    self.assertEqual({i: _keys(log) for i, log in snap2.inflight_log.items()}, {0: [2], 1: [1]})
    self.assertEqual({i: _keys(log) for i, log in snap4.inflight_log.items()}, {0: [], 1: [1]})
    self.assertIs(snap2.inflight_log[1][0], snap4.inflight_log[1][0])
    self.assertEqual((dict(snap2.ack_order_keys), dict(snap4.ack_order_keys)), ({0: 3, 1: 2}, {0: 4, 1: 2}))

  def test_end_of_training_flush_finalizes_pending_snapshots_in_order(self):
    d = _Driver(num_learners=3, period=2)
    d.start(2)
    d.quorum(3, d.msg(0, 0, 2), d.msg(1, 0, 1))
    d.quorum(4, d.msg(2, 0, 3))
    d.start(4)
    snap2, snap4 = _pair(d.manager.flush_at_end_of_training())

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
    snap = _one(d.quorum(5, d.msg(1, 5, 4)))  # The same key from another learner is unrelated.
    self.assertEqual(_keys(snap.inflight_log[0]), [5])

  def test_decreasing_stamp_raises_until_reported_as_rejoin(self):
    d = _Driver(num_learners=2, period=2)
    d.quorum(1, d.msg(0, 0, 0))
    d.quorum(2, d.msg(0, 1, 1))
    with self.assertRaisesRegex(ValueError, "stamp 0 is below its last consumed stamp 1"):
      d.quorum(3, d.msg(0, 2, 0))
    d.start(2)
    d.manager.mark_learner_failed(0)
    d.manager.mark_learner_rejoined(0)
    d.quorum(3, d.msg(0, 2, 0))  # A new incarnation may restart from an older state.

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
    """Snapshot 2 (finalized, unreleased) and 4 (waiting for learner 1) both logged learner 1's key 1."""
    d = _Driver(num_learners=2, period=2, releasable=True)
    outers = {s: (_Payload(f"outer-{s}"), _Payload(f"trace-{s}")) for s in (2, 4)}
    d.start(2, *outers[2])
    d.quorum(3, d.msg(0, 0, 2))
    d.quorum(4, d.msg(1, 0, 1))
    d.start(4, *outers[4])
    d.quorum(5, d.msg(0, 1, 4), d.msg(1, 1, 1))  # Learner 1's key 1 is in flight for both snapshots.
    snap2 = _one(d.quorum(6, d.msg(1, 2, 3)))  # Acks 2; logged for 4.
    self.assertEqual(d.manager.pending_acks(4), {1})
    return d, outers, snap2

  def test_shared_payload_is_released_once_after_the_last_snapshot_release(self):
    d, outers, snap2 = self._overlapping()
    snap4 = _one(d.quorum(7, d.msg(1, 3, 6)))
    shared = d.copies[(1, 1)]
    self.assertIs(snap2.inflight_log[1][-1].payload, shared)
    self.assertIs(snap4.inflight_log[1][0].payload, shared)
    snap4.release()
    self.assertEqual(shared.release_count, 0)  # Snapshot 2 still holds it.
    self.assertEqual([p.release_count for p in outers[4]], [1, 1])
    self.assertEqual({key: p.release_count for key, p in d.copies.items()}, {(1, 0): 0, (1, 1): 0, (1, 2): 1})
    self.assertEqual([p.release_count for p in outers[2]], [0, 0])
    snap2.release()
    self.assertEqual({key: p.release_count for key, p in d.copies.items()}, {key: 1 for key in d.copies})
    self.assertEqual([p.release_count for p in outers[2]], [1, 1])
    with self.assertRaisesRegex(ValueError, "already released"):
      snap2.release()

  def test_failed_learner_log_is_released_unless_an_acked_snapshot_keeps_it(self):
    d, _, snap2 = self._overlapping()
    snap4 = _one(d.manager.mark_learner_failed(1))
    self.assertEqual((snap4.failed_learners, snap4.inflight_log[1]), ({1}, ()))
    self.assertEqual(d.copies[(1, 2)].release_count, 1)  # Only snapshot 4 held it.
    self.assertEqual(d.copies[(1, 1)].release_count, 0)  # Snapshot 2, which learner 1 acked, keeps it.
    self.assertEqual(_keys(snap2.inflight_log[1]), [0, 1])
    snap2.release()
    self.assertEqual(d.copies[(1, 1)].release_count, 1)
    snap4.release()

  def test_discard_releases_only_payloads_no_finalized_snapshot_holds(self):
    d, outers, snap2 = self._overlapping()
    self.assertEqual(d.manager.discard_in_progress(), [4])
    self.assertEqual([p.release_count for p in outers[4]], [1, 1])
    self.assertEqual([d.copies[key].release_count for key in [(1, 2), (1, 1)]], [1, 0])
    with self.assertRaisesRegex(ValueError, "accepts no further events"):
      d.quorum(7, d.msg(1, 3, 6))
    snap2.release()
    self.assertEqual({key: p.release_count for key, p in d.copies.items()}, {key: 1 for key in d.copies})
    self.assertEqual([p.release_count for p in outers[2]], [1, 1])

  def test_concurrent_releases_from_other_threads_release_each_payload_once(self):
    for _ in range(20):
      d, outers, snap2 = self._overlapping()
      snap4 = _one(d.quorum(7, d.msg(1, 3, 6)))
      # Two threads release the overlapping snapshots, and two more race to release snapshot 4 a second time.
      barrier = threading.Barrier(4)
      errors = []
      threads = [
          threading.Thread(target=_release_after_barrier, args=(snap, barrier, errors))
          for snap in (snap2, snap4, snap4, snap4)
      ]
      for thread in threads:
        thread.start()
      for thread in threads:
        thread.join(_JOIN_TIMEOUT_S)
      self.assertFalse(any(thread.is_alive() for thread in threads))
      self.assertLen(errors, 2)
      self.assertTrue(all("already released" in str(e) for e in errors))
      self.assertEqual({key: p.release_count for key, p in d.copies.items()}, {key: 1 for key in d.copies})
      self.assertEqual([p.release_count for pair in outers.values() for p in pair], [1, 1, 1, 1])

  def test_release_error_in_mark_learner_failed_releases_the_completed_snapshot(self):
    manager = CausalSnapshotManager(num_learners=2, checkpoint_syncer_period=2)
    outer, trace = _Payload("outer"), _Payload("trace")
    failing = _FailingPayload("copy-1-0")
    manager.start_snapshot(_ts(2, 2), outer, trace)
    manager.record_quorum(3, 0, {0: _msg(2, 0, 0, 2), 1: _msg(2, 1, 0, 1)}, {1: failing})
    with self.assertRaisesRegex(RuntimeError, "cannot release copy-1-0"):
      manager.mark_learner_failed(1)  # Completes snapshot 2, which the caller then never receives.
    self.assertEqual([failing.release_count, outer.release_count, trace.release_count], [1, 1, 1])
    self.assertEqual(manager.in_progress_steps, ())

  def test_rejects_logging_the_mailbox_owned_payload(self):
    d = _Driver(num_learners=1, period=2)
    d.start(2)
    deferred = _Payload("deferred")
    with self.assertRaisesRegex(ValueError, "separately owned materialized copy"):
      d.manager.record_quorum(3, 0, {0: d.msg(0, 0, 1, deferred)}, {0: deferred})
    self.assertEqual(deferred.release_count, 0)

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
      logged = {i: _Payload(f"copy-{i}-{arrivals[i].order_key}") for i in manager.copies_needed(arrivals)}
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
    put(0, 2, 2)  # Acks, sent after checkpointing step 2: no copies.
    put(1, 3, 3)
    snap = _one(consume(4, [0, 1]))

    self.assertEqual(list(copies), [(1, 2)])
    self.assertEqual(deferred[(1, 2)].release_count, 1)  # Evicted by the watermark...
    self.assertEqual(copies[(1, 2)].release_count, 0)  # ...while the snapshot's own copy stays valid.
    self.assertIs(snap.inflight_log[1][0].payload, copies[(1, 2)])

    # Persist (metadata + payloads), release the snapshot, then restore and replay into a fresh channel.
    persisted = {i: [json.dumps(u.to_dict()) for u in log] for i, log in snap.inflight_log.items()}
    acks = dict(snap.ack_order_keys)
    snap.release()
    self.assertEqual(copies[(1, 2)].release_count, 1)
    restarted = InterThreadChannel(k)
    last_sent = {0: 1, 1: 2}  # Both checkpointed step 2 before sending their acks.
    restored_payload = _Payload("restored-1-2")
    for i, entries in persisted.items():
      log = [LoggedInflightUpdate.from_dict(json.loads(meta), restored_payload) for meta in entries]
      items = replay_schedule(2, i, log, acks[i], last_sent[i])
      restarted.inject_replay_messages(i, [item.envelope for item in items])
    self.assertEqual(restarted.to_syncer[0].peek_all_since(_ALL_KEYS), [])
    replayed = _one(restarted.to_syncer[1].peek_all_since(_ALL_KEYS))
    self.assertEqual((replayed.order_key, replayed.timestamp), (2, _ts(1, k, 1, 2)))
    self.assertIs(replayed.payload, restored_payload)


class ReplayScheduleTest(parameterized.TestCase):

  @parameterized.named_parameters(("single_thread", SingleThreadChannel), ("inter_thread", InterThreadChannel))
  def test_replay_delivers_each_update_to_its_recorded_quorum_and_fragment(self, make_channel):
    _, snap = _out_of_order_snapshot()
    last_sent = {0: 3, 1: 2, 2: 2}
    schedules = {}
    for i in range(3):
      restored = [LoggedInflightUpdate.from_dict(u.to_dict(), payload=(i, u.order_key)) for u in snap.inflight_log[i]]
      schedules[i] = replay_schedule(snap.s_ckpt, i, restored, snap.ack_order_keys[i], last_sent[i])
    self.assertEqual(
        {
            i: [(item.consumed_at_syncer_step, item.fragment_id, item.envelope.order_key) for item in s]
            for i, s in schedules.items()
        },
        {0: [(5, 2, 3)], 1: [(6, 0, 2)], 2: [(5, 2, 1), (6, 0, 2)]},
    )

    # Restore: inject each item right before its quorum, and let a latest-wins syncer consume it there.
    channel = make_channel(3)
    consumed = collections.defaultdict(list)
    for step in (5, 6):
      for i, schedule in schedules.items():
        channel.inject_replay_messages(i, [item.envelope for item in schedule if item.consumed_at_syncer_step == step])
      for i in range(3):
        envelope = channel.to_syncer[i].peek_latest()
        if envelope is not None and (not consumed[i] or envelope.order_key > consumed[i][-1][2]):
          consumed[i].append((step, step % 3, envelope.order_key, envelope.payload, envelope.timestamp))
          channel.to_syncer[i].advance_watermark(envelope.order_key)
    expected = {
        i: [(u.consumed_at_syncer_step, u.fragment_id, u.order_key, (i, u.order_key), u.timestamp) for u in log]
        for i, log in snap.inflight_log.items()
    }
    self.assertEqual(dict(consumed), expected)

  def test_superseded_pre_checkpoint_send_is_a_valid_cut(self):
    d = _Driver(num_learners=1, period=2)
    d.start(2)
    d.quorum(3, d.msg(0, 4, 1))
    # Key 5 (stamped 1) was sent before the checkpoint but superseded in the mailbox by the ack, key 6.
    snap = _one(d.quorum(4, d.msg(0, 6, 3)))
    items = replay_schedule(2, 0, snap.inflight_log[0], snap.ack_order_keys[0], last_sent_order_key=5)
    self.assertEqual([item.envelope.order_key for item in items], [4])

  @parameterized.named_parameters(
      ("lazy_sent_past_ack", 6),  # Applied 2, sent the ack (5) and key 6, then checkpointed.
      ("sent_ack_before_checkpoint", 5),
  )
  def test_learner_sending_at_or_after_its_ack_before_checkpointing_is_rejected(self, last_sent):
    d = _Driver(num_learners=2, period=2)
    d.quorum(2, d.msg(0, 4, 1), d.msg(1, 4, 1))
    d.start(2)
    snap = _one(d.quorum(3, d.msg(0, 5, 2), d.msg(1, 5, 2)))
    d.quorum(4, d.msg(0, 6, 2))  # Consumed after the ack: neither logged nor sent again by the restored learner.
    with self.assertRaisesRegex(ValueError, "at or after its ack key 5"):
      replay_schedule(2, 0, snap.inflight_log[0], snap.ack_order_keys[0], last_sent)

  def test_unacked_learner_replays_its_whole_log(self):
    d = _Driver(num_learners=1, period=2)
    d.start(2)
    d.quorum(3, d.msg(0, 1, 1))
    d.quorum(4, d.msg(0, 2, 1))
    snap = _one(d.manager.flush_at_end_of_training())
    items = replay_schedule(2, 0, snap.inflight_log[0], None, last_sent_order_key=3)
    self.assertEqual([(item.consumed_at_syncer_step, item.envelope.order_key) for item in items], [(3, 1), (4, 2)])

  def test_replay_rejects_logs_that_do_not_match_the_checkpoint(self):
    _, snap = _out_of_order_snapshot()
    log2 = list(snap.inflight_log[2])  # Keys 1@5 and 2@6, ack key 3.
    stamped_ack = LoggedInflightUpdate(2, 3, 7, 1, _ts(4, 3, 2, 3), None)
    early = LoggedInflightUpdate(2, 0, 4, 1, _ts(1, 3, 2, 0), None)
    cases = [
        ("predates logged key 2", lambda: replay_schedule(4, 2, log2, 3, 1)),
        ("found in the log of learner 1", lambda: replay_schedule(4, 1, log2, 3, 2)),
        ("not in consumption order", lambda: replay_schedule(4, 2, [log2[0], log2[0]], 3, 2)),
        ("acks are never logged", lambda: replay_schedule(4, 2, log2 + [stamped_ack], 4, 3)),
        ("consumed at or before step 4", lambda: replay_schedule(4, 2, [early] + log2, 3, 2)),
        ("reaches its ack key 2", lambda: replay_schedule(4, 2, log2, 2, 2)),
    ]
    for regex, action in cases:
      with self.subTest(regex), self.assertRaisesRegex(ValueError, regex):
        action()

  def test_logged_update_dict_round_trip(self):
    update = _out_of_order_snapshot()[1].inflight_log[2][1]
    restored = LoggedInflightUpdate.from_dict(json.loads(json.dumps(update.to_dict())), payload=None)
    self.assertEqual(restored, update)


class _ProtocolSim:
  """Discrete-event run of K learners and a quorum syncer over a `SingleThreadChannel`, recording ground truth.

  Learners send at every boundary, stamped with the latest syncer step they have applied, and checkpoint each crossed
  checkpointable step after applying syncer updates through it. Messages reach the syncer's mailbox after a random
  per-learner FIFO delay, so the syncer can pass a checkpointable step while messages are still in flight.
  `ordering` places the checkpoint relative to the send:
    * "recv_save_send": checkpoint, then send (the paper's protocol).
    * "send_recv_save": send, then receive and checkpoint (the ack is sent at the next boundary).
    * "recv_send_save": receive, send, then checkpoint. This breaks the learner checkpoint contract: the first message
      stamped >= s_ckpt precedes the checkpoint, and restore must reject the cut whenever the syncer consumed it.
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
    copies = {i: _Payload(f"copy-{i}-{ready[i].order_key}") for i in self.manager.copies_needed(ready)}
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

      # The log is exactly what was consumed after s_ckpt before the first message stamped >= s_ckpt (the ack).
      expected, ack = [], None
      for s, env in after:
        if env.timestamp.vector_ts.syncer_step >= s_ckpt:
          ack = env.order_key
          break
        expected.append((env.order_key, env.timestamp, s, s % 3))
      test.assertEqual([(u.order_key, u.timestamp, u.consumed_at_syncer_step, u.fragment_id) for u in log], expected)
      test.assertEqual(_ack_key(snap, i), ack)
      test.assertEqual(i in snap.unacked_at_flush, ack is None)
      stats["unacked_at_flush"] += ack is None

      try:
        items = replay_schedule(s_ckpt, i, log, ack, last_sent)
      except ValueError:
        test.assertEqual(self.ordering, "recv_send_save")  # Only a contract violation may be rejected.
        test.assertEqual(last_sent, ack)
        stats["rejected"] += 1
        continue
      # Restore: the replayed log plus what the restored learner sends again (everything after its checkpoint)
      # reproduces exactly the sequence the syncer consumed from it after s_ckpt, with nothing delivered twice.
      replay = [item.envelope for item in items]
      test.assertEqual([(item.consumed_at_syncer_step, item.fragment_id) for item in items], [e[2:] for e in expected])
      resent = [env for env in self.sent[(i, incarnation)] if env.order_key > last_sent]
      test.assertFalse({e.order_key for e in replay} & {e.order_key for e in resent})
      stream = {e.order_key: e.timestamp for e in replay + resent}
      consumed_after = [(env.order_key, env.timestamp) for _, env in after]
      test.assertEqual([(key, stream[key]) for key, _ in consumed_after if key in stream], consumed_after)
      # Nothing already folded into the outer state at s_ckpt is sent again.
      test.assertTrue(all(env.order_key <= last_sent for env in before))
      stats["replayed"] += len(replay)
      stats["acks_resent"] += ack is not None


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
    self.assertGreater(stats["acks_resent"], 20)
    self.assertGreater(stats["overlapping_runs"], 5)
    self.assertGreater(stats["unacked_at_flush"], 0)
    if ordering == "recv_send_save":
      self.assertGreater(stats["rejected"], 20)
    if with_failures:
      self.assertGreater(stats["omitted"], 5)


class _CutSim:
  """Independent model of an original run, checked for exact reproducibility of the post-snapshot schedule.

  Ported from an adversarial review. A latest-wins syncer (`peek_latest` + `advance_watermark`) forms M_min-of-K
  quorums with a random grace window; both directions have random FIFO delays (a learner sees a syncer step only after
  its broadcast delay); learners fail and rejoin. Each learner incarnation keeps an event log of
  ("recv", q) / ("send", key, stamp) / ("ckpt", s_ckpt, last_sent, applied) events. Orderings:
    * "paper": apply, checkpoint, send; "send_first": send, apply, checkpoint. Both follow the learner contract.
    * "recv_send_ckpt": the first message stamped >= s_ckpt is sent before the checkpoint.
    * "lazy": the checkpoint is deferred to the next syncer update, after any number of sends.
  """

  def __init__(self, seed, ordering, failures):
    self.rng = random.Random(seed)
    self.k = self.rng.randint(2, 5)
    self.period = self.rng.randint(1, 3)
    self.num_steps = self.rng.randint(10, 40)
    self.num_fragments = self.rng.randint(1, 4)
    self.min_ready = self.rng.randint(1, self.k)
    self.speed = [self.rng.uniform(1, 5) for _ in range(self.k)]
    self.ordering = ordering
    self.failures = failures
    self.channel = SingleThreadChannel(self.k)
    self.manager = CausalSnapshotManager(self.k, self.period)
    self.step = INITIAL_STEP
    self.alive = [True] * self.k
    self.inc = [0] * self.k
    self.key = [0] * self.k
    self.applied = [INITIAL_STEP] * self.k
    self.deferred = [[] for _ in range(self.k)]  # "lazy": crossed steps applied but not yet checkpointed.
    self.last_sent = [UNINITIALIZED_STEP] * self.k
    self.last_consumed = [UNINITIALIZED_STEP] * self.k
    self.events = collections.defaultdict(list)  # (learner, incarnation) -> event log.
    self.quorums = {}  # q -> {learner: (incarnation, key)}.
    self.visible_at = [[] for _ in range(self.k)]  # Per learner: (time visible, syncer step).
    self.last_visible = [0.0] * self.k
    self.last_delivery = [0.0] * self.k
    self.fail_marks = []  # (syncer step at the failure, learner).
    self.finalized = []
    self.now = 0.0
    self.heap = []
    self.seq = itertools.count()

  def push(self, t, i, kind, envelope=None):
    heapq.heappush(self.heap, (t, next(self.seq), i, kind, envelope))

  def boundary_later(self, i):
    self.push(self.now + self.speed[i] * self.rng.uniform(0.5, 1.5), i, "step")

  def visible(self, i):
    return max((q for t, q in self.visible_at[i] if t <= self.now), default=INITIAL_STEP)

  def log(self, i, event):
    self.events[(i, self.inc[i])].append(event)

  def flush_deferred(self, i):
    for s_ckpt in self.deferred[i]:
      self.log(i, ("ckpt", s_ckpt, self.last_sent[i], self.applied[i]))
    self.deferred[i] = []

  def apply_through(self, i, target, send_at_first_cross=False):
    """Applies broadcasts (applied, target], checkpointing crossed steps per the ordering; returns whether it sent."""
    sent = False
    crossed = learner_checkpoint_steps_crossed(self.applied[i], target, self.period) if target > self.applied[i] else []
    for q in range(self.applied[i] + 1, target + 1):
      if self.ordering == "lazy":
        self.flush_deferred(i)
      self.applied[i] = q
      self.log(i, ("recv", q))
      if q in crossed:
        if send_at_first_cross and not sent:
          self.send(i)
          sent = True
        if self.ordering == "lazy":
          self.deferred[i].append(q)
        else:
          self.log(i, ("ckpt", q, self.last_sent[i], self.applied[i]))
    return sent

  def send(self, i):
    key = self.key[i]
    self.key[i] += 1
    self.log(i, ("send", key, self.applied[i]))
    self.last_sent[i] = key
    self.last_delivery[i] = max(self.last_delivery[i], self.now + self.rng.uniform(0, 3))
    self.push(self.last_delivery[i], i, "deliver", _msg(self.k, i, key, self.applied[i], payload=self.inc[i]))

  def boundary(self, i):
    target = self.visible(i)
    if self.ordering in ("paper", "lazy"):
      self.apply_through(i, target)
      self.send(i)
    elif self.ordering == "send_first":
      self.send(i)
      self.apply_through(i, target)
    elif not self.apply_through(i, target, send_at_first_cross=True):
      self.send(i)

  def rejoin(self, i):
    """Peer recovery as a new incarnation: donor state at the current syncer step, order keys restart."""
    self.channel.reset_participant(i)
    self.manager.mark_learner_rejoined(i)
    self.alive[i] = True
    self.inc[i] += 1
    self.key[i] = self.rng.randint(0, 3)
    self.applied[i] = self.step  # Donor state; no checkpoints across the jump.
    self.deferred[i] = []
    self.last_sent[i] = UNINITIALIZED_STEP
    self.last_consumed[i] = UNINITIALIZED_STEP
    self.last_delivery[i] = self.now

  def try_quorum(self):
    """Forms one latest-wins quorum if enough learners are ready, then maybe starts a snapshot."""
    online = [i for i in range(self.k) if self.alive[i]]
    ready = {}
    for i in online:
      latest = self.channel.to_syncer[i].peek_latest()
      if latest is not None and latest.order_key > self.last_consumed[i]:
        ready[i] = latest
    if not ready or len(ready) < min(self.min_ready, len(online)):
      return
    if len(ready) < len(online) and self.rng.random() < 0.5:
      return
    q = self.step + 1
    copies = {i: None for i in self.manager.copies_needed(ready)}
    self.finalized += self.manager.record_quorum(q, q % self.num_fragments, ready, copies)
    self.quorums[q] = {i: (envelope.payload, envelope.order_key) for i, envelope in ready.items()}
    for i, envelope in ready.items():
      self.last_consumed[i] = envelope.order_key
      self.channel.to_syncer[i].advance_watermark(envelope.order_key)
    self.step = q
    for i in range(self.k):
      self.last_visible[i] = max(self.last_visible[i], self.now + self.rng.uniform(0, 4))
      self.visible_at[i].append((self.last_visible[i], q))
    if self.manager.is_checkpointable_step(q):
      self.finalized += self.manager.start_snapshot(_ts(q, self.k), None, None)

  def run(self):
    """Runs to the step budget; then live learners apply the final update, checkpoint crossings and exit."""
    for i in range(self.k):
      self.boundary_later(i)
    while self.step + 1 < self.num_steps:
      self.now, _, i, kind, envelope = heapq.heappop(self.heap)
      if kind == "deliver":
        if envelope.payload == self.inc[i]:
          self.channel.to_syncer[i].put(envelope)
      elif kind == "rejoin":
        self.rejoin(i)
        self.boundary_later(i)
      elif self.alive[i]:
        if self.failures and i != 0 and self.rng.random() < 0.05:
          self.alive[i] = False
          self.fail_marks.append((self.step, i))
          self.finalized += self.manager.mark_learner_failed(i)
          self.push(self.now + self.rng.uniform(3, 15), i, "rejoin")
        else:
          self.boundary(i)
          self.boundary_later(i)
      self.try_quorum()
    for i in range(self.k):
      if self.alive[i]:
        self.flush_deferred(i)
        self.apply_through(i, self.step)
        self.flush_deferred(i)
    self.finalized += self.manager.flush_at_end_of_training()


def _has_cycle(prereqs):
  """Kahn's algorithm over `node -> set of prerequisite nodes`; True if some nodes can never be scheduled."""
  nodes = set(prereqs) | {p for ps in prereqs.values() for p in ps}
  dependents = collections.defaultdict(list)
  remaining = {n: len(prereqs[n]) if n in prereqs else 0 for n in nodes}
  for node, ps in prereqs.items():
    for p in ps:
      dependents[p].append(node)
  ready = [n for n, count in remaining.items() if count == 0]
  scheduled = 0
  while ready:
    node = ready.pop()
    scheduled += 1
    for dependent in dependents[node]:
      remaining[dependent] -= 1
      if remaining[dependent] == 0:
        ready.append(dependent)
  return scheduled != len(nodes)


def _check_cut(sim, snap):
  """Returns (violations, rejected) for one finalized snapshot of a `_CutSim` run.

  `rejected` means the restore path refuses the cut: `replay_schedule` raised, or a covered learner has no checkpoint
  for `s_ckpt` (it cannot be loaded). Otherwise the restored world (syncer after quorum `s_ckpt`, covered learners right
  after their checkpoint, mailboxes fed from `replay_schedule`) must reproduce the original post-snapshot schedule up to
  the first failure of a covered learner: every message consumed after `s_ckpt` is replayed at its original quorum or
  sent again (not both), nothing consumed at or before `s_ckpt` comes back, checkpoints reflect exactly `s_ckpt`, and
  the dependency graph has no cycle (no state that depends on a syncer step after `s_ckpt`).
  """
  s_ckpt = snap.s_ckpt
  violations = []
  rejected = False
  ends = [step for step, i in sim.fail_marks if step >= s_ckpt and i not in snap.failed_learners]
  window = min(ends) if ends else sim.step
  checkpoints = {}
  for i in range(sim.k):
    if i in snap.failed_learners:
      continue
    found = [
        (inc, idx, event)
        for (j, inc), events in sim.events.items()
        if j == i
        for idx, event in enumerate(events)
        if event[0] == "ckpt" and event[1] == s_ckpt
    ]
    if not found:
      rejected = True
      continue
    if len(found) > 1:
      violations.append(f"learner {i} has {len(found)} checkpoints for {s_ckpt}")
    inc, idx, event = found[0]
    if event[3] != s_ckpt:
      violations.append(f"learner {i} checkpointed {s_ckpt} after applying syncer step {event[3]}")
    checkpoints[i] = (inc, idx, event[2])

  prereqs = collections.defaultdict(set)
  for q in range(s_ckpt + 2, window + 1):
    prereqs[("Q", q)].add(("Q", q - 1))
  for i, (inc, idx, last_sent) in checkpoints.items():
    try:
      items = replay_schedule(s_ckpt, i, snap.inflight_log[i], _ack_key(snap, i), last_sent)
    except ValueError:
      rejected = True
      continue
    replayed = {item.envelope.order_key: item.consumed_at_syncer_step for item in items}
    for item in items:
      if item.fragment_id != item.consumed_at_syncer_step % sim.num_fragments:
        violations.append(f"learner {i} key {item.envelope.order_key} has the wrong fragment")
    after = sim.events[(i, inc)][idx + 1 :]
    resent = {event[1] for event in after if event[0] == "send"}
    for q, members in sorted(sim.quorums.items()):
      if i not in members or members[i][0] != inc:
        continue
      key = members[i][1]
      if q <= s_ckpt:
        if key in replayed or key in resent:
          violations.append(f"learner {i} key {key} consumed at {q} <= {s_ckpt} comes back")
      elif q <= window:
        if (key in replayed) == (key in resent):
          violations.append(f"learner {i} key {key} consumed at {q}: replayed={key in replayed} resent={key in resent}")
        elif key in replayed and replayed[key] != q:
          violations.append(f"learner {i} key {key} replays at {replayed[key]}, consumed at {q}")
        if key in resent:
          prereqs[("Q", q)].add(("send", i, key))
    previous = None
    for event in after:
      if event[0] == "recv":
        if event[1] <= s_ckpt:
          violations.append(f"learner {i} applies syncer step {event[1]} after checkpointing {s_ckpt}")
        if event[1] > window:
          break
        node = ("recv", i, event[1])
        prereqs[node].add(("Q", event[1]))
      else:
        node = (event[0], i, event[1])
      if previous is not None:
        prereqs[node].add(previous)
      previous = node
  if _has_cycle(prereqs):
    violations.append("causal cycle: restored state depends on a syncer step after the snapshot")
  return violations, rejected


class IndependentCutReproductionTest(parameterized.TestCase):

  @parameterized.product(ordering=["paper", "send_first", "recv_send_ckpt", "lazy"], failures=[False, True])
  def test_every_cut_is_reproducible_or_rejected_at_restore(self, ordering, failures):
    follows_contract = ordering in ("paper", "send_first")
    snapshots = rejected = 0
    for seed in range(40):
      sim = _CutSim(seed, ordering, failures)
      sim.run()
      for snap in sim.finalized:
        snapshots += 1
        violations, refused = _check_cut(sim, snap)
        with self.subTest(seed=seed, s_ckpt=snap.s_ckpt):
          if refused:
            self.assertFalse(follows_contract)
            rejected += 1
          else:
            self.assertEqual(violations, [])
    self.assertGreater(snapshots, 300)
    if follows_contract:
      self.assertEqual(rejected, 0)
    else:
      self.assertGreater(rejected, 30)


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
