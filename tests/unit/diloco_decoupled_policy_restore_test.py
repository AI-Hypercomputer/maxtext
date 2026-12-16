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
"""

import functools

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, SingleThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadyLearnerPolicy
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, LearnerState
from maxtext.trainers.diloco.decoupled.policy import WeightingMode
from maxtext.trainers.diloco.decoupled.snapshot import CausalSnapshotManager, replay_schedule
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
  """The syncer and learners of one run."""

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


if __name__ == "__main__":
  absltest.main()
