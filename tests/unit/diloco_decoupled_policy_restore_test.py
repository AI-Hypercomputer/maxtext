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

"""Coordinated-checkpoint tests of the Decoupled DiLoCo policies (zero JAX).

A run drives the production policies and a `CausalSnapshotManager` over a `SingleThreadChannel`, with learners that
checkpoint as `LearnerCheckpointSchedule` says.

A restored run starts from one of its snapshots as the trainer will: `SyncerPolicyBase.restore` with the snapshot's
syncer timestamp and every learner's `replay_schedule`, learners from their checkpoints through
`restored_learner_state`, on a fresh channel and snapshot manager.
"""

import functools
import heapq

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, SingleThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadyLearnerPolicy
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, LearnerState, QuorumDecision
from maxtext.trainers.diloco.decoupled.policy import WeightingMode
from maxtext.trainers.diloco.decoupled.snapshot import CausalSnapshotManager, LoggedInflightUpdate, ReplayItem
from maxtext.trainers.diloco.decoupled.snapshot import replay_schedule
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingConfig, StreamingLearnerPolicy
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingSyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, INITIAL_STEP, VectorTimestamp
from tests.utils import diloco_policy_test_utils as harness


def _payload(decision):
  """A deterministic stand-in for the merged fragment, so that a restored run can reproduce the original's."""
  return (decision.syncer_step, decision.fragment_id)


def _policies(syncer_cls, learner_cls, cfg):
  """Factories of a run's syncer policy (from its channel) and of its learners' (from a learner id and the channel)."""
  return functools.partial(syncer_cls, cfg), lambda i, channel: learner_cls(i, cfg, channel)


def _quorum_config(**overrides):
  """K = 4 (learner 3 offline), quorums of 2 with no grace window, token-quality weights."""
  fields = {
      "num_learners": 4,
      "min_ready_learners": 2,
      "num_fragments": 3,
      "steps_between_syncs": 1,
      "overlap_steps": 2,
      "weighting_mode": WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP,
      "budget": ContinuationBudget(CompletionMode.LEARNER_STEPS, 90),
      "min_grace_window_seconds": 0.0,
      "max_grace_window_seconds": 0.0,
      "grace_slack_fraction": 0.5,
      "ema_alpha": 0.5,
  }
  return MinimumReadyConfig(**{**fields, **overrides})


def _learner_ts(num_learners, learner_id, num_fragments, num_steps, tokens=harness.TOKENS_PER_STEP):
  ts = policy_lib.initial_learner_timestamp(num_learners, learner_id, num_fragments)
  for _ in range(num_steps):
    ts = policy_lib.after_learner_step(ts, learner_id, tokens)
  return ts


def _syncer_ts(syncer_step, merged_steps, num_fragments):
  """The syncer's timestamp after outer step `syncer_step`, having merged learner i's step `merged_steps[i]`."""
  return CompositeTimestamp(
      VectorTimestamp(tuple(merged_steps) + (syncer_step,)),
      fragment_id=policy_lib.fragment_for_syncer_step(syncer_step, num_fragments),
      total_tokens=tuple(harness.TOKENS_PER_STEP * (step + 1) for step in merged_steps),
  )


def _update(syncer_step, merged_steps, num_fragments):
  ts = _syncer_ts(syncer_step, merged_steps, num_fragments)
  return Envelope(len(merged_steps), syncer_step, ts, payload=syncer_step)


class LearnerCheckpointTest(parameterized.TestCase):
  """Per-update learner states, the save rule, and where a restored learner starts."""

  _P = 4

  def _receive(self, updates, ts, seen=INITIAL_STEP, evict_below=None, **overrides):
    channel = SingleThreadChannel(1)
    for update in updates:
      channel.to_learner[0].put(update)
    if evict_below is not None:
      channel.to_learner[0].advance_watermark(evict_below)
    fields = {"num_learners": 1, "min_ready_learners": 1, "num_fragments": self._P, "overlap_steps": 10, **overrides}
    return MinimumReadyLearnerPolicy(0, _quorum_config(**fields), channel).recv_syncer_updates(ts, seen)

  def test_each_save_holds_the_state_as_of_its_step(self):
    ts = _learner_ts(1, 0, self._P, num_steps=8)
    updates = [_update(s, [s], self._P) for s in range(6)]  # Outer step s merged the learner's step s.
    result = self._receive(updates, ts)
    for j in range(6):  # The state after update j is that of a learner that only received updates 0..j.
      reference = self._receive(updates[: j + 1], ts)
      self.assertEqual(
          result.states_after_updates[j], LearnerState(reference.updated_ts, reference.syncer_seen_learner_step)
      )
    schedule = policy_lib.LearnerCheckpointSchedule(2, last_sent_order_key=7)
    self.assertEqual(
        [(s.syncer_step, s.num_applied, s.state, s.last_sent_order_key) for s in schedule.saves(result)],
        [(2, 3, result.states_after_updates[2], 7), (4, 5, result.states_after_updates[4], 7)],
    )
    self.assertEqual(result.states_after_updates[-1], LearnerState(result.updated_ts, result.syncer_seen_learner_step))
    self.assertNotEqual(result.states_after_updates[2], result.states_after_updates[-1])

  def test_steps_a_catch_up_skips_are_saved_before_it_and_caught_up_on_restore(self):
    start_ts = self._receive([_update(0, [0], self._P)], _learner_ts(1, 0, self._P, num_steps=9)).updated_ts
    updates = [_update(s, [s], self._P) for s in range(9)]
    result = self._receive(updates, start_ts, seen=0, evict_below=5)  # Updates 1..4 were evicted.
    self.assertEqual([u.order_key for u in result.updates_to_apply], [5, 6, 7, 8])
    self.assertEqual(result.states_after_updates[:3], (None, None, None))
    start = LearnerState(start_ts, 0)
    saves = policy_lib.LearnerCheckpointSchedule(2).saves(result)
    # Steps 2 and 4 were evicted and 6 is mid catch-up: saved before it. Step 8 completes the newest P.
    self.assertEqual(
        [(s.syncer_step, s.num_applied, s.state) for s in saves],
        [(2, 0, start), (4, 0, start), (6, 0, start), (8, 4, result.states_after_updates[3])],
    )

    syncer_ts = _syncer_ts(6, [6], self._P)
    state, overwrite = policy_lib.restored_learner_state(saves[2].state, 0, syncer_ts)
    self.assertTrue(overwrite)
    self.assertEqual(state.timestamp.vector_ts.vector, (9 - 1, 6))
    self.assertEqual(state.timestamp.fragment_tokens, (0.0,) * self._P)
    self.assertEqual((state.timestamp.total_tokens, state.syncer_seen_learner_step), (start_ts.total_tokens, 6))
    # The restored run's updates follow on: no gap, no recovery. Unrestored, the saved state would be a contract error.
    resumed = self._receive([_update(s, [s], self._P) for s in (7, 8)], state.timestamp, state.syncer_seen_learner_step)
    self.assertEqual(([u.order_key for u in resumed.updates_to_apply], resumed.needs_peer_recovery), ([7, 8], False))
    with self.assertRaisesRegex(ValueError, "expected syncer step 1, got 7"):
      self._receive([_update(s, [s], self._P) for s in (7, 8)], start_ts, 0)

  def test_learner_that_stops_instead_of_catching_up_saves_the_steps_it_skips(self):
    start_ts = self._receive([_update(0, [0], self._P)], _learner_ts(1, 0, self._P, num_steps=9)).updated_ts
    updates = [_update(s, [s], self._P) for s in range(9)]
    budget = ContinuationBudget(CompletionMode.LEARNER_STEPS, 9)  # Completed by outer step 8, which merged step 8.
    result = self._receive(updates, start_ts, seen=0, evict_below=5, budget=budget)
    self.assertEqual((result.training_complete, result.updates_to_apply, result.latest_syncer_key), (True, (), 8))
    saves = policy_lib.LearnerCheckpointSchedule(3).saves(result)
    start = LearnerState(start_ts, 0)
    self.assertEqual([(s.syncer_step, s.num_applied, s.state) for s in saves], [(3, 0, start), (6, 0, start)])

  def test_restored_learner_state_of_a_checkpoint_as_of_the_snapshot_is_unchanged(self):
    saved = LearnerState(
        self._receive([_update(s, [s], self._P) for s in range(3)], _learner_ts(1, 0, self._P, 4)).updated_ts, 2
    )
    self.assertEqual(policy_lib.restored_learner_state(saved, 0, _syncer_ts(2, [2], self._P)), (saved, False))
    with self.assertRaisesRegex(ValueError, "past step 1"):
      policy_lib.restored_learner_state(saved, 0, _syncer_ts(1, [1], self._P))

  def test_schedule_rejects_a_send_that_does_not_follow_the_last_one(self):
    schedule = policy_lib.LearnerCheckpointSchedule(2, last_sent_order_key=3)
    with self.assertRaisesRegex(ValueError, "does not follow the last one sent, 3"):
      schedule.record_send(policy_lib.learner_envelope(0, _learner_ts(1, 0, self._P, num_steps=4)))
    with self.assertRaisesRegex(ValueError, "must be >= 1"):
      policy_lib.LearnerCheckpointSchedule(0)


class _Run:
  """The syncer and learners of one run, and the restore of a new run from one of its snapshots."""

  def __init__(self, syncer, learners, num_fragments, period):
    self.syncer = syncer
    self.learners = learners  # learner_id -> harness.Learner, for the learners that run.
    self.num_fragments = num_fragments
    self.period = period

  @classmethod
  def fresh(cls, syncer_policy, learner_policy, num_learners, num_fragments, period, token_fractions, offline=()):
    """A new run; the learners in `offline` never start, and every snapshot omits them."""
    channel = SingleThreadChannel(num_learners)
    policy = syncer_policy(channel)
    manager = CausalSnapshotManager(num_learners, period)
    for i in offline:  # Offline from the start: every snapshot omits them.
      policy.mark_learner_offline(i)
      manager.mark_learner_failed(i)
    syncer = harness.Syncer(policy, channel, manager=manager, payload_fn=_payload)
    learners = {
        i: harness.Learner(
            learner_policy(i, channel), channel, num_fragments, token_fractions[i], checkpoint_period=period
        )
        for i in range(num_learners)
        if i not in offline
    }
    return cls(syncer, learners, num_fragments, period)

  def snapshot(self, s_ckpt):
    (snap,) = [snap for snap in self.syncer.snapshots if snap.s_ckpt == s_ckpt]
    return snap

  def restore(self, s_ckpt, syncer_policy, learner_policy, token_fractions, replay=True):
    """A run restored from the snapshot at `s_ckpt`, and the replay schedules it was given."""
    snap = self.snapshot(s_ckpt)
    num_learners = len(snap.inflight_log)
    channel = SingleThreadChannel(num_learners)
    policy = syncer_policy(channel)
    manager = CausalSnapshotManager(num_learners, self.period)
    for i in snap.failed_learners:  # Omitted: they would rejoin through peer recovery; here they stay offline.
      policy.mark_learner_offline(i)
      manager.mark_learner_failed(i)
    checkpoints = {
        i: learner.checkpoints[s_ckpt] for i, learner in self.learners.items() if i not in snap.failed_learners
    }
    schedules = _replay_schedules(snap, checkpoints)
    if replay:
      policy.restore(snap.syncer_ts, schedules)
    else:  # The naive restore: every logged envelope injected up front, with no replay plan.
      for i, items in schedules.items():
        channel.inject_replay_messages(i, [item.envelope for item in items])
    syncer = harness.Syncer(policy, channel, manager=manager, payload_fn=_payload)
    syncer.ts = snap.syncer_ts
    outer = self.syncer.reference_fragments(self.num_fragments, s_ckpt)
    learners = {
        i: harness.Learner.restored(
            learner_policy(i, channel), channel, checkpoint, snap.syncer_ts, outer, self.period, token_fractions[i]
        )
        for i, checkpoint in checkpoints.items()
    }
    return type(self)(syncer, learners, self.num_fragments, self.period), schedules

  def finish(self):
    self.syncer.snapshots += self.syncer.manager.flush_at_end_of_training()


class _LockstepRun(_Run):
  """Learner i takes a turn (receive, then step and send) every `periods[i]` ticks; the syncer polls after each tick."""

  def run(self, periods):
    for tick in range(10_000):
      if self.syncer.policy.is_complete(self.syncer.ts) and all(learner.done for learner in self.learners.values()):
        self.finish()
        return
      for i, learner in self.learners.items():
        if tick % periods[i] == 0 and not learner.done:
          learner.iterate()
      self.syncer.poll(float(tick))
    raise AssertionError("The lockstep run did not finish.")


_STREAMING = StreamingConfig(num_learners=3, num_fragments=3, steps_between_syncs=1, overlap_steps=2, num_inner_steps=21)


class EndOfTrainingCheckpointTest(absltest.TestCase):
  """A learner that stops before applying the last syncer updates still saves their snapshot steps."""

  def test_every_lockstep_snapshot_stays_restorable(self):
    cfg = _STREAMING  # tau = 2: the results of outer steps 19 and 20 would apply after the last learner step, 20.
    syncer_policy, learner_policy = _policies(StreamingSyncerPolicy, StreamingLearnerPolicy, cfg)
    run = _LockstepRun.fresh(syncer_policy, learner_policy, 3, cfg.num_fragments, 1, [1.0] * 3)
    run.run(periods=[1, 2, 3])
    self.assertEqual([snap.s_ckpt for snap in run.syncer.snapshots], list(range(1, 21)))
    for snap in run.syncer.snapshots:
      self.assertEqual(snap.failed_learners, frozenset())
      for i, learner in run.learners.items():
        with self.subTest(s_ckpt=snap.s_ckpt, learner=i):
          # Persistence omits a covered learner without a checkpoint; with none left, lockstep cannot resume.
          checkpoint = learner.checkpoints[snap.s_ckpt]
          ack = None if i in snap.unacked_at_flush else snap.ack_order_keys[i]
          replay_schedule(snap.s_ckpt, i, snap.inflight_log[i], ack, checkpoint.save.last_sent_order_key)
          state, overwrite = policy_lib.restored_learner_state(checkpoint.save.state, i, snap.syncer_ts)
          self.assertEqual((state.timestamp.vector_ts.syncer_step, overwrite), (snap.s_ckpt, snap.s_ckpt > 18))


_K, _P = 2, 3


class MembershipEpochTest(parameterized.TestCase):
  """The decision's membership epochs let the syncer report a peer recovery that no poll saw to the snapshot manager."""

  def test_epochs_count_offline_transitions(self):
    policy = MinimumReadySyncerPolicy(_quorum_config(num_learners=_K, num_fragments=_P), SingleThreadChannel(_K))
    policy.mark_learner_offline(1)
    policy.mark_learner_offline(1)
    policy.mark_learner_online(1)
    self.assertEqual(policy.membership_epochs, (0, 1))
    policy.mark_learner_offline(1)
    self.assertEqual(policy.membership_epochs, (0, 2))

  @parameterized.named_parameters(("between_polls", False), ("while_the_poll_reads_mailboxes", True))
  def test_recovery_no_poll_saw_is_reported_before_the_quorum(self, during_poll):
    channel = SingleThreadChannel(_K)
    cfg = _quorum_config(num_learners=_K, min_ready_learners=1, num_fragments=_P)
    policy = MinimumReadySyncerPolicy(cfg, channel)
    learners = [harness.Learner(MinimumReadyLearnerPolicy(i, cfg, channel), channel, _P) for i in range(_K)]
    managers = {"epochs": CausalSnapshotManager(_K, 2), "polls_only": CausalSnapshotManager(_K, 2)}
    reported, failed = [0] * _K, set()  # What the "epochs" manager was told: the epoch of each learner, its failures.
    ts = policy_lib.initial_syncer_timestamp(_K)

    def decide():
      nonlocal ts
      decision = policy.try_form_quorum(ts, 0.0)
      policy.release_consumed(decision)
      for i in decision.participating_envelopes:  # The contract of `QuorumDecision.membership_epochs`.
        if decision.membership_epochs[i] != reported[i] and i not in failed:
          managers["epochs"].mark_learner_failed(i)
          failed.add(i)
        if i in failed:
          managers["epochs"].mark_learner_rejoined(i)
          failed.remove(i)
          reported[i] = decision.membership_epochs[i]
      completed = []
      for manager in managers.values():
        arrivals = decision.participating_envelopes
        completed += manager.record_quorum(decision.syncer_step, decision.fragment_id, arrivals, {})
        if manager.is_checkpointable_step(decision.syncer_step):
          manager.start_snapshot(decision.syncer_ts, None, None)
      ts = decision.syncer_ts
      for learner in learners:
        channel.to_learner[learner.id].put(decision.envelope_for(learner.id))
        learner.absorb(learner.policy.recv_syncer_updates(learner.ts, learner.seen))
      return decision, completed

    def recover_learner_1():  # It fails and copies learner 0's state, which applied outer step 2.
      policy.mark_learner_offline(1)
      channel.reset_participant(1)
      learners[1].ts, learners[1].seen = policy_lib.rejoin_from_peer(learners[0].ts, 1, ts)
      policy.mark_learner_online(1)
      learners[1].run_step()  # Stamped 2 from the donor's state, though learner 1 never checkpointed step 2.

    for learner in learners:
      learner.run_step()
    decide()  # Outer step 0 merges both learners' step 0.
    for _ in range(2):
      learners[0].run_step()
      decide()  # Outer steps 1 and 2 merge learner 0 alone; the snapshot at 2 waits for both acks.
    learners[0].run_step()  # Learner 0's ack.
    if during_poll:  # The recovery lands after the poll read the membership, before it reads learner 1's mailbox.
      mailbox = channel.to_syncer[1]
      peek_latest = mailbox.peek_latest

      def peek_after_recovery():
        mailbox.peek_latest = peek_latest
        recover_learner_1()
        return peek_latest()

      mailbox.peek_latest = peek_after_recovery
    else:
      recover_learner_1()
    decision, (snap, snap_polls_only) = decide()
    self.assertEqual(decision.membership_epochs, (0, 1))
    self.assertEqual((snap.failed_learners, dict(snap.ack_order_keys)), ({1}, {0: 3}))
    # Without the epochs, the donor-state message passes for learner 1's ack: a cut it never checkpointed.
    self.assertEqual((snap_polls_only.failed_learners, dict(snap_polls_only.ack_order_keys)), (frozenset(), {0: 3, 1: 1}))


def _view(decision):
  """Everything a decision decides, payloads aside."""
  participants = {i: (e.order_key, e.timestamp) for i, e in decision.participating_envelopes.items()}
  return (decision.syncer_step, decision.fragment_id, participants, decision.weights.tolist(), decision.syncer_ts)


def _snapshot_view(snap):
  logs = {
      i: [(u.order_key, u.consumed_at_syncer_step, u.fragment_id, u.timestamp) for u in log]
      for i, log in snap.inflight_log.items()
  }
  return (snap.s_ckpt, snap.syncer_ts, logs, dict(snap.ack_order_keys), snap.failed_learners, snap.unacked_at_flush)


def _replay_schedules(snap, checkpoints):
  """Every covered learner's replay, its payloads marked as loaded from disk, as the restore path builds it."""
  schedules = {}
  for i, checkpoint in checkpoints.items():
    log = [LoggedInflightUpdate.from_dict(u.to_dict(), payload=("logged", i, u.order_key)) for u in snap.inflight_log[i]]
    ack = None if i in snap.unacked_at_flush else snap.ack_order_keys[i]
    schedules[i] = replay_schedule(snap.s_ckpt, i, log, ack, checkpoint.save.last_sent_order_key)
  return schedules


def _assert_restored_run_matches(test, original, restored, s_ckpt):
  """The restored run decides, applies, sends and snapshots after `s_ckpt` exactly as the original did."""
  test.assertEqual(
      [_view(d) for d in restored.syncer.decisions],
      [_view(d) for d in original.syncer.decisions if d.syncer_step > s_ckpt],
  )
  test.assertTrue(restored.syncer.policy.is_complete(restored.syncer.ts))
  for i, learner in restored.learners.items():
    with test.subTest(learner=i):
      reference, checkpoint = original.learners[i], original.learners[i].checkpoints[s_ckpt]
      test.assertEqual(learner.recoveries, 0)
      # A checkpoint saved before a catch-up gets the updates through S from the outer parameters instead.
      later = [entry for entry in reference.applied[checkpoint.num_applied :] if entry[1] > s_ckpt]
      test.assertEqual(learner.applied, later)
      test.assertEqual(learner.sent, reference.sent[checkpoint.num_sent :])
      test.assertEqual((learner.ts, learner.seen, learner.fragments), (reference.ts, reference.seen, reference.fragments))
      test.assertEqual((learner.done, learner.done_at_syncer_step), (True, reference.done_at_syncer_step))
  test.assertEqual(
      [_snapshot_view(s) for s in restored.syncer.snapshots],
      [_snapshot_view(s) for s in original.syncer.snapshots if s.s_ckpt > s_ckpt],
  )


def _replay_placement(restored, schedules):
  """Per learner, what the restored run merged from it up to its last replayed quorum, and what its replay planned.

  Each entry is (quorum, its fragment, the merged envelope): the plan's envelopes carry their logged payloads.
  """
  decisions = {d.syncer_step: d for d in restored.syncer.decisions}
  merged, planned = {}, {}
  for i, items in schedules.items():
    if not items:
      continue
    last = items[-1].consumed_at_syncer_step
    merged[i] = [
        (step, d.fragment_id, d.participating_envelopes[i])
        for step, d in sorted(decisions.items())
        if step <= last and i in d.participating_envelopes
    ]
    planned[i] = [(item.consumed_at_syncer_step, item.fragment_id, item.envelope) for item in items]
  return merged, planned


class LockstepRestoreTest(parameterized.TestCase):
  """Lockstep runs are deterministic: a restored run matches the original whatever its timing."""

  @parameterized.parameters(4, 8, 12)
  def test_restored_run_matches_the_uninterrupted_one(self, s_ckpt):
    cfg, fractions = _STREAMING, [1.0, 1.0, 1.0]
    syncer_policy, learner_policy = _policies(StreamingSyncerPolicy, StreamingLearnerPolicy, cfg)
    original = _LockstepRun.fresh(syncer_policy, learner_policy, 3, cfg.num_fragments, 4, fractions)
    original.run(periods=[1, 2, 3])
    restored, schedules = original.restore(s_ckpt, syncer_policy, learner_policy, fractions)
    # With tau = 2 every learner sent keys S + 1 and S + 2 before applying S: both are in flight at the snapshot.
    self.assertEqual(
        {i: [item.consumed_at_syncer_step for item in s] for i, s in schedules.items()},
        {i: [s_ckpt + 1, s_ckpt + 2] for i in range(3)},
    )
    restored.run(periods=[3, 1, 2])  # Another timing than the original's.
    _assert_restored_run_matches(self, original, restored, s_ckpt)
    merged, planned = _replay_placement(restored, schedules)
    self.assertEqual(merged, planned)

  def test_restore_from_the_last_snapshots_finishes_the_run(self):
    cfg, fractions = _STREAMING, [1.0] * 3
    syncer_policy, learner_policy = _policies(StreamingSyncerPolicy, StreamingLearnerPolicy, cfg)
    original = _LockstepRun.fresh(syncer_policy, learner_policy, 3, cfg.num_fragments, 1, fractions)
    original.run(periods=[1, 2, 3])
    # Snapshot 20 completes the budget, so a restore from it ends at once (see the `policy` module docstring).
    self.assertTrue(original.syncer.policy.is_complete(original.snapshot(20).syncer_ts))
    # Learners saved snapshot 19 as of step 18, before the update they never apply, and replay their last send.
    restored, schedules = original.restore(19, syncer_policy, learner_policy, fractions)
    self.assertEqual(
        {i: [item.consumed_at_syncer_step for item in s] for i, s in schedules.items()}, {i: [20] for i in range(3)}
    )
    restored.run(periods=[3, 1, 2])
    self.assertEqual([_view(d) for d in restored.syncer.decisions], [_view(original.syncer.decisions[-1])])
    self.assertEqual([_snapshot_view(s) for s in restored.syncer.snapshots], [_snapshot_view(original.snapshot(20))])
    for learner in restored.learners.values():
      self.assertEqual((learner.done, learner.recoveries, learner.ts.vector_ts.syncer_step), (True, 0, 19))

  def test_replay_off_the_lockstep_schedule_is_rejected(self):
    cfg = _STREAMING
    syncer_policy, learner_policy = _policies(StreamingSyncerPolicy, StreamingLearnerPolicy, cfg)
    original = _LockstepRun.fresh(syncer_policy, learner_policy, 3, cfg.num_fragments, 4, [1.0] * 3)
    original.run(periods=[1, 1, 1])
    snap = original.snapshot(4)
    schedules = _replay_schedules(snap, {i: learner.checkpoints[4] for i, learner in original.learners.items()})
    schedules[1] = schedules[1][1:]  # Its first replayed key would be merged by outer step 5, not 6.
    channel = SingleThreadChannel(3)
    with self.assertRaisesRegex(ValueError, "off the lockstep schedule"):
      StreamingSyncerPolicy(cfg, channel).restore(snap.syncer_ts, schedules)
    self.assertEqual([len(mailbox.peek_all_since(harness.ANY_KEY)) for mailbox in channel.to_syncer], [0, 0, 0])


class _TimedRun(_Run):
  """minimum_ready in virtual time, in the threaded trainer's order: at the end of its step a learner sends, then
  receives; the syncer decides right after, and each outer step reaches the learners `outer_seconds` later.

  Events of one instant run in a fixed order (deliveries, resumes, step ends, scheduled polls), so two runs with the
  same timing interleave alike. With `polls_at`, the syncer decides only at those times, one outer step each.
  """

  _DELIVER, _RESUME, _STEP, _POLL = range(4)

  def run(self, start_times, step_times, outer_seconds, polls_at=None):
    """Runs until every learner is done; learner i receives first at `start_times[i]`."""
    self.decision_times, self.checkpoint_times, self.gaps = {}, {}, 0
    events, blocked = [], set()

    def receive(i, now):
      learner = self.learners[i]
      saved = set(learner.checkpoints)
      result = learner.policy.recv_syncer_updates(learner.ts, learner.seen)
      if result.needs_peer_recovery:
        raise AssertionError(f"Learner {i} needs peer recovery at {now}.")
      if result.updates_to_apply and result.updates_to_apply[0].order_key != learner.ts.vector_ts.syncer_step + 1:
        self.gaps += 1  # Caught up from the newest P after evictions.
      learner.absorb(result)
      self.checkpoint_times.update({(i, s): now for s in set(learner.checkpoints) - saved})
      blocked.discard(i)
      if not learner.done:
        if result.may_start_next_step:
          heapq.heappush(events, (now + step_times[i], self._STEP, i))
        else:
          blocked.add(i)

    def decide(now):
      decision = self.syncer.decide(now)
      if isinstance(decision, QuorumDecision):
        self.decision_times[decision.syncer_step] = now
        heapq.heappush(events, (now + outer_seconds, self._DELIVER, decision.syncer_step))
      return decision

    for i, t in start_times.items():
      heapq.heappush(events, (t, self._RESUME, i))
    for syncer_step, t in (polls_at or {}).items():
      heapq.heappush(events, (t, self._POLL, syncer_step))
    decisions = {}
    while events:
      now, kind, key = heapq.heappop(events)
      if kind == self._DELIVER:
        self.syncer.deliver(decisions[key])
        for i in sorted(blocked):
          receive(i, now)
      elif kind == self._RESUME:
        receive(key, now)
      elif kind == self._STEP:
        self.learners[key].run_step()
        receive(key, now)
        while polls_at is None and not self.syncer.policy.is_complete(self.syncer.ts):
          decision = decide(now)
          if not isinstance(decision, QuorumDecision):
            break
          decisions[decision.syncer_step] = decision
      else:
        decision = decide(now)
        if not isinstance(decision, QuorumDecision) or decision.syncer_step != key:
          raise AssertionError(f"The restored syncer did not decide outer step {key} at {now}: {decision}.")
        decisions[key] = decision
    if not all(learner.done for learner in self.learners.values()):
      raise AssertionError(f"Learners {[i for i, x in self.learners.items() if not x.done]} never finished.")
    self.finish()


_FRACTIONS = {0: 1.0, 1: 0.75, 2: 0.5, 3: 1.0}
_OUTER_SECONDS = 0.61


def _step_times(slow_step_seconds):
  return {0: 1.0, 1: 1.37, 2: slow_step_seconds}


def _quorum_original(cfg, slow_step_seconds=2.29, period=3):
  syncer_policy, learner_policy = _policies(MinimumReadySyncerPolicy, MinimumReadyLearnerPolicy, cfg)
  original = _TimedRun.fresh(syncer_policy, learner_policy, 4, cfg.num_fragments, period, _FRACTIONS, offline=(3,))
  original.run({0: 0.0, 1: 0.13, 2: 0.29}, _step_times(slow_step_seconds), _OUTER_SECONDS)
  return original


class QuorumRestoreTest(parameterized.TestCase):
  """minimum_ready decisions depend on timing; given the original's timing, a restored run matches it exactly."""

  @parameterized.named_parameters(
      # Learner 2 replays at outer steps 7 and 9, so outer step 8 must leave it out.
      ("left_out_between_replays", 2.29, 6, {0: [7], 1: [8], 2: [7, 9]}, 6),
      ("several_learners_replay_twice", 2.29, 15, {0: [17], 1: [16, 17], 2: [16, 18]}, 15),
      ("unacked_at_flush", 2.29, 42, {0: [43], 2: [43]}, 42),
      # Learner 2 saved step 15 before a catch-up past it, as of step 14.
      ("checkpoint_before_catch_up", 3.1, 15, {0: [16, 17], 1: [17], 2: [16, 19]}, 14),
      # Learner 2 saved step 27 as of step 24, before a catch-up that applied outer steps 26 to 28.
      ("catch_up_spans_the_snapshot", 3.1, 27, {0: [28], 1: [28], 2: [29]}, 24),
  )
  def test_restored_run_with_the_original_timing_matches_it(
      self, slow_step_seconds, s_ckpt, replayed_quorums, learner_2_saved_step
  ):
    cfg = _quorum_config()
    syncer_policy, learner_policy = _policies(MinimumReadySyncerPolicy, MinimumReadyLearnerPolicy, cfg)
    original = _quorum_original(cfg, slow_step_seconds)
    restored, schedules = original.restore(s_ckpt, syncer_policy, learner_policy, _FRACTIONS)
    self.assertEqual(original.snapshot(s_ckpt).failed_learners, {3})
    replayed = {i: [item.consumed_at_syncer_step for item in items] for i, items in schedules.items() if items}
    self.assertEqual(replayed, replayed_quorums)
    saved = original.learners[2].checkpoints[s_ckpt].save.state.timestamp.vector_ts.syncer_step
    self.assertEqual(saved, learner_2_saved_step)
    # Each learner resumes when it saved its checkpoint, and the syncer decides when the original did.
    resume = {i: original.checkpoint_times[(i, s_ckpt)] for i in restored.learners}
    polls = {step: t for step, t in original.decision_times.items() if step > s_ckpt}
    restored.run(resume, _step_times(slow_step_seconds), _OUTER_SECONDS, polls_at=polls)
    _assert_restored_run_matches(self, original, restored, s_ckpt)
    merged, planned = _replay_placement(restored, schedules)
    self.assertEqual(merged, planned)

  def test_injecting_every_replay_without_the_plan_misplaces_them(self):
    cfg = _quorum_config()
    syncer_policy, learner_policy = _policies(MinimumReadySyncerPolicy, MinimumReadyLearnerPolicy, cfg)
    original = _quorum_original(cfg)
    restored, schedules = original.restore(15, syncer_policy, learner_policy, _FRACTIONS, replay=False)
    restored.run({i: 0.0 for i in restored.learners}, _step_times(2.29), _OUTER_SECONDS)
    merged, planned = _replay_placement(restored, schedules)
    self.assertNotEqual(merged, planned)  # A latest-wins quorum merges a learner's last replayed key first.

  def test_restored_run_with_other_timing_merges_replays_at_their_quorums_and_catches_up(self):
    cfg = _quorum_config()
    syncer_policy, learner_policy = _policies(MinimumReadySyncerPolicy, MinimumReadyLearnerPolicy, cfg)
    original = _quorum_original(cfg)
    restored, schedules = original.restore(15, syncer_policy, learner_policy, _FRACTIONS)
    # All learners restart at once, learner 0 now slow: the others' quorums run more than P outer steps past it.
    restored.run({0: 0.0, 1: 0.0, 2: 0.0}, {0: 4.1, 1: 1.0, 2: 1.13}, _OUTER_SECONDS)
    merged, planned = _replay_placement(restored, schedules)
    self.assertEqual(merged, planned)
    self.assertGreater(restored.gaps, 0)
    self.assertTrue(restored.syncer.policy.is_complete(restored.syncer.ts))
    for i, learner in restored.learners.items():
      with self.subTest(learner=i):
        self.assertEqual((learner.recoveries, learner.done), (0, True))
        # Caught up exactly: every fragment holds the latest result for it up to the learner's syncer step.
        fragments = original.syncer.reference_fragments(cfg.num_fragments, 15)
        for syncer_step, fragment_id, payload in restored.syncer.log:
          if syncer_step <= learner.ts.vector_ts.syncer_step:
            fragments[fragment_id] = payload
        self.assertEqual(learner.fragments, fragments)


_S = 4
_RESTORED_TS = _syncer_ts(_S, [1, 1], _P)  # Outer step 4 merged step 1 of both learners.


def _item(learner_id, key, syncer_step, fragment_id=None):
  envelope = policy_lib.learner_envelope(learner_id, _learner_ts(_K, learner_id, _P, key + 1))
  if fragment_id is None:
    fragment_id = policy_lib.fragment_for_syncer_step(syncer_step, _P)
  return ReplayItem(syncer_step, fragment_id, Envelope(learner_id, key, envelope.timestamp, ("logged", key)))


def _send(channel, learner_id, key):
  channel.to_syncer[learner_id].put(policy_lib.learner_envelope(learner_id, _learner_ts(_K, learner_id, _P, key + 1)))


def _restored_quorum_policy(replays, **overrides):
  channel = SingleThreadChannel(_K)
  cfg = _quorum_config(**{"num_learners": _K, "min_ready_learners": 1, "num_fragments": _P, **overrides})
  policy = MinimumReadySyncerPolicy(cfg, channel)
  policy.restore(_RESTORED_TS, replays)
  return policy, channel


def _participants(decision):
  return {i: (e.order_key, e.payload) for i, e in decision.participating_envelopes.items()}


class SyncerRestoreTest(parameterized.TestCase):
  """The replay plan of `SyncerPolicyBase.restore` on hand-built schedules."""

  def test_learner_joins_only_through_its_replay_until_it_is_over(self):
    policy, channel = _restored_quorum_policy({0: [_item(0, 2, 5), _item(0, 3, 7)]})
    _send(channel, 0, 4)  # The restored learner's first send after its checkpoint.
    _send(channel, 1, 2)
    ts = _RESTORED_TS
    decisions = []
    for learner_1_key in (3, 4, None):
      decision = policy.try_form_quorum(ts, 0.0)
      policy.release_consumed(decision)
      decisions.append(_participants(decision))
      ts = decision.syncer_ts
      if learner_1_key is not None:
        _send(channel, 1, learner_1_key)
    decision = policy.try_form_quorum(ts, 0.0)
    decisions.append(_participants(decision))
    self.assertEqual(
        decisions,
        [
            {0: (2, ("logged", 2)), 1: (2, None)},  # Outer step 5: learner 0's first replayed key.
            {1: (3, None)},  # 6: learner 0 has fresh keys 3 (replayed) and 4, but replays key 3 at 7.
            {0: (3, ("logged", 3)), 1: (4, None)},
            {0: (4, None)},  # Its replay is over: its own send is merged as usual.
        ],
    )

  @parameterized.named_parameters(
      ("polled_while_offline", "offline"), ("rejoined_between_polls", "between"), ("failed_while_polled", "during")
  )
  def test_learner_marked_offline_loses_its_replay(self, when):
    policy, channel = _restored_quorum_policy({0: [_item(0, 2, 5), _item(0, 3, 6)]})
    _send(channel, 1, 2)
    ts = _RESTORED_TS
    if when == "during":  # It fails after the poll read the membership, before it looks for its replayed key.
      mailbox = channel.to_syncer[0]
      peek_all_since = mailbox.peek_all_since

      def peek_after_failure(key):
        mailbox.peek_all_since = peek_all_since
        policy.mark_learner_offline(0)
        channel.reset_participant(0)
        return peek_all_since(key)

      mailbox.peek_all_since = peek_after_failure
    else:
      policy.mark_learner_offline(0)
    if when != "between":
      decision = policy.try_form_quorum(ts, 0.0)
      self.assertEqual((_participants(decision), decision.membership_epochs), ({1: (2, None)}, (1, 0)))
      ts = decision.syncer_ts
    channel.reset_participant(0)  # It recovers from a peer: its mailbox, replayed envelopes included, is dropped.
    policy.mark_learner_online(0)
    _send(channel, 0, 5)
    self.assertEqual(policy.membership_epochs, (1, 0))
    decision = policy.try_form_quorum(ts, 0.0)
    self.assertEqual(_participants(decision)[0], (5, None))

  def test_restore_on_a_used_mailbox_injects_nothing(self):
    channel = SingleThreadChannel(_K)
    policy = MinimumReadySyncerPolicy(_quorum_config(num_learners=_K, num_fragments=_P), channel)
    channel.to_syncer[1].advance_watermark(10)
    with self.assertRaisesRegex(ValueError, "Learner 1's replayed key 2 is below its mailbox watermark 10"):
      policy.restore(_RESTORED_TS, {0: [_item(0, 2, 5)], 1: [_item(1, 2, 6)]})
    self.assertEqual([len(mailbox.peek_all_since(harness.ANY_KEY)) for mailbox in channel.to_syncer], [0, 0])

  def test_replayed_envelope_must_stay_in_its_mailbox_until_its_quorum(self):
    policy, channel = _restored_quorum_policy({0: [_item(0, 2, 5)]})
    channel.to_syncer[0].advance_watermark(3)
    with self.assertRaisesRegex(ValueError, "replayed key 2 left its mailbox before quorum 5"):
      policy.try_form_quorum(_RESTORED_TS, 0.0)

  def test_replayed_envelopes_are_not_arrivals_for_the_grace_window(self):
    policy, channel = _restored_quorum_policy(
        {0: [_item(0, 2, 5)]},
        min_ready_learners=2,
        overlap_steps=1,
        min_grace_window_seconds=0.05,
        max_grace_window_seconds=100.0,
        grace_slack_fraction=0.9,
    )
    self.assertIsInstance(policy.try_form_quorum(_RESTORED_TS, 0.0), policy_lib.QuorumWait)
    _send(channel, 0, 3)
    policy.try_form_quorum(_RESTORED_TS, 10.0)
    self.assertEqual(policy.grace_window_seconds, 0.05)  # A first arrival only: no step time yet.
    _send(channel, 0, 4)
    policy.try_form_quorum(_RESTORED_TS, 20.0)
    self.assertAlmostEqual(policy.grace_window_seconds, 0.9 * 10.0)

  @parameterized.named_parameters(
      ("at_the_snapshot", {0: [_item(0, 2, _S)]}, "does not follow quorum 4"),
      ("already_merged_key", {0: [_item(0, 1, 5)]}, "does not follow quorum 4 and key 1"),
      ("not_increasing", {0: [_item(0, 2, 6), _item(0, 3, 6)]}, "at quorum 6 does not follow quorum 6"),
      ("other_sender", {1: [_item(0, 2, 5)]}, "Learner 1's replay"),
      ("other_fragment", {0: [_item(0, 2, 5, fragment_id=1)]}, "Quorum 5 syncs fragment 0, not learner 0's replayed"),
  )
  def test_rejects_a_schedule_that_does_not_fit_and_injects_nothing(self, replays, regex):
    channel = SingleThreadChannel(_K)
    policy = MinimumReadySyncerPolicy(_quorum_config(num_learners=_K, num_fragments=_P), channel)
    with self.assertRaisesRegex(ValueError, regex):
      policy.restore(_RESTORED_TS, {1: [_item(1, 2, 5)], **replays})
    self.assertEqual([len(mailbox.peek_all_since(harness.ANY_KEY)) for mailbox in channel.to_syncer], [0, 0])
    policy.restore(_RESTORED_TS, {})
    with self.assertRaisesRegex(ValueError, "already restored"):
      policy.restore(_RESTORED_TS, {})


if __name__ == "__main__":
  absltest.main()
