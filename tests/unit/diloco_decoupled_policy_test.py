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

"""Unit tests for the shared Decoupled DiLoCo policy layer and the lockstep `StreamingPolicy`.

The policies run over a `SingleThreadChannel` with metadata-only envelopes, as in the simulator, and over an
`InterThreadChannel` for the blocking entry points.
"""

import dataclasses
import threading

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, SingleThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadyLearnerPolicy
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, LearnerPolicyBase
from maxtext.trainers.diloco.decoupled.policy import QuorumWait
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingConfig, StreamingLearnerPolicy
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingSyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, INITIAL_STEP, UNINITIALIZED_STEP
from maxtext.trainers.diloco.decoupled.timestamps import VectorTimestamp
from tests.utils import diloco_policy_test_utils as harness

_JOIN_TIMEOUT_S = 10.0  # Only reached when a test is about to fail.
_NO_END = ContinuationBudget(CompletionMode.SYNCER_STEPS, 10**9)


def _streaming(num_learners=2, num_fragments=3, steps_between_syncs=1, overlap_steps=0, num_inner_steps=10):
  return StreamingConfig(num_learners, num_fragments, steps_between_syncs, overlap_steps, num_inner_steps)


def _syncer_envelope(syncer_step, num_learners=1, num_fragments=4, own_entry=UNINITIALIZED_STEP):
  vector = (own_entry,) + (UNINITIALIZED_STEP,) * (num_learners - 1) + (syncer_step,)
  ts = CompositeTimestamp(
      VectorTimestamp(vector),
      fragment_id=policy_lib.fragment_for_syncer_step(syncer_step, num_fragments),
      total_tokens=(0.0,) * num_learners,
  )
  return Envelope(sender_id=num_learners, order_key=syncer_step, timestamp=ts, payload=syncer_step)


class _ApplyAllLearnerPolicy(LearnerPolicyBase):
  """The shared receive logic with the simplest subclass rules: apply everything, never block."""

  def should_send_after_step(self, learner_step):
    return True

  def _num_due(self, pending, learner_step):
    return len(pending)

  def _may_start(self, updated_ts, syncer_seen_learner_step):
    return True

  def _training_complete(self, learner_step, latest_syncer_ts):
    return self._budget.is_complete(latest_syncer_ts)


def _apply_all(channel, num_fragments=4, budget=_NO_END, learner_id=0):
  return _ApplyAllLearnerPolicy(learner_id, channel.num_learners, num_fragments, budget, channel)


class ZeroJaxPurityTest(parameterized.TestCase):

  def test_modules_import_without_jax(self):
    harness.assert_imports_without_jax(self, ["policy", "streaming_policy"])

  @parameterized.parameters("policy", "streaming_policy")
  def test_source_has_no_jax_import_or_sleep(self, name):
    harness.assert_source_has_no_jax_import_or_sleep(self, name)


class ContinuationBudgetTest(parameterized.TestCase):

  def test_syncer_steps_count_outer_steps_from_initial_step(self):
    budget = ContinuationBudget(CompletionMode.SYNCER_STEPS, 3)

    def done(syncer_step):
      return budget.is_complete(CompositeTimestamp(VectorTimestamp((UNINITIALIZED_STEP, syncer_step))))

    # A learner's initial clock has no syncer entry yet (-2); the syncer's starts at -1 (no outer step yet).
    self.assertFalse(done(UNINITIALIZED_STEP))
    self.assertFalse(done(INITIAL_STEP))
    self.assertFalse(done(1))  # Two outer steps (indices 0 and 1).
    self.assertTrue(done(2))  # The third outer step has index 2.

  def test_learner_steps_sum_merged_steps_over_learners(self):
    budget = ContinuationBudget(CompletionMode.LEARNER_STEPS, 10)
    # Merged learner steps 4 and 3 (5 + 4 steps), learner 2 never merged; the syncer entry does not count.
    self.assertFalse(budget.is_complete(CompositeTimestamp(VectorTimestamp((4, 3, UNINITIALIZED_STEP, 99)))))
    self.assertTrue(budget.is_complete(CompositeTimestamp(VectorTimestamp((4, 4, UNINITIALIZED_STEP, 0)))))

  def test_iso_tokens_sum_token_totals_over_learners(self):
    budget = ContinuationBudget(CompletionMode.ISO_TOKENS, 100.0)
    self.assertFalse(budget.is_complete(CompositeTimestamp(VectorTimestamp((0, 0, 0)), total_tokens=(60.0, 39.0))))
    self.assertTrue(budget.is_complete(CompositeTimestamp(VectorTimestamp((0, 0, 0)), total_tokens=(60.0, 40.0))))

  def test_zero_step_budget_is_complete_at_once(self):
    self.assertTrue(
        ContinuationBudget(CompletionMode.SYNCER_STEPS, 0).is_complete(policy_lib.initial_syncer_timestamp(2))
    )

  @parameterized.parameters(
      (CompletionMode.SYNCER_STEPS, -1.0), (CompletionMode.ISO_TOKENS, 0.0), (CompletionMode.ISO_TOKENS, float("inf"))
  )
  def test_rejects_invalid_targets(self, mode, target):
    with self.assertRaisesRegex(ValueError, "target"):
      ContinuationBudget(mode, target)


class LearnerTimestampTest(absltest.TestCase):

  def test_after_learner_step_counts_tokens_and_steps(self):
    ts = policy_lib.initial_learner_timestamp(num_learners=2, learner_id=1, num_fragments=3)
    ts = policy_lib.after_learner_step(policy_lib.after_learner_step(ts, 1, 10.0), 1, 5.0)
    self.assertEqual(ts.vector_ts.vector, (UNINITIALIZED_STEP, 1, UNINITIALIZED_STEP))
    self.assertEqual(ts.fragment_tokens, (15.0, 15.0, 15.0))
    self.assertEqual(ts.fragment_steps, (2, 2, 2))
    self.assertEqual(ts.total_tokens, (0.0, 15.0))

  def test_learner_envelope_contract(self):
    ts = policy_lib.after_learner_step(policy_lib.initial_learner_timestamp(2, 1, 2), 1, 1.0)
    envelope = policy_lib.learner_envelope(1, ts, payload="snapshot")
    self.assertEqual(
        (envelope.sender_id, envelope.order_key, envelope.timestamp, envelope.payload), (1, 0, ts, "snapshot")
    )
    with self.assertRaisesRegex(ValueError, "not completed a step"):
      policy_lib.learner_envelope(1, policy_lib.initial_learner_timestamp(2, 1, 2))

  def test_rejoin_continues_above_what_the_syncer_merged(self):
    syncer_ts = CompositeTimestamp(VectorTimestamp((9, 4, 12)), total_tokens=(900.0, 400.0))
    restarted = policy_lib.initial_learner_timestamp(2, 0, 3)  # A fresh process: own entry -1, total 0.
    rejoined = policy_lib.rejoin_timestamp(restarted, 0, syncer_ts)
    self.assertEqual(rejoined.vector_ts.learner_step(0), 9)
    self.assertEqual(rejoined.total_tokens[0], 900.0)
    self.assertEqual(policy_lib.learner_envelope(0, policy_lib.after_learner_step(rejoined, 0, 1.0)).order_key, 10)
    # A learner that survived (ahead of what was merged) keeps its own entry and total.
    ahead = dataclasses.replace(rejoined, vector_ts=VectorTimestamp((11, 4, 12)), total_tokens=(1100.0, 0.0))
    self.assertEqual(policy_lib.rejoin_timestamp(ahead, 0, syncer_ts), ahead)

  def test_rejoin_from_peer_takes_the_peer_state_above_what_the_syncer_merged(self):
    # Learner 0 of 3 copies learner 1, which has applied outer steps up to 11; the syncer merged learner 0's step 9.
    donor = CompositeTimestamp(
        VectorTimestamp((7, 20, 15, 11)),
        fragment_tokens=(500.0, 0.0),
        fragment_steps=(5, 0),
        total_tokens=(700.0, 2000.0, 1500.0),
    )
    syncer_ts = CompositeTimestamp(VectorTimestamp((9, 19, 15, 12)), fragment_id=1, total_tokens=(900.0, 1900.0, 1500.0))
    ts, seen = policy_lib.rejoin_from_peer(donor, 0, syncer_ts)
    self.assertEqual(ts.vector_ts.vector, (9, 20, 15, 11))  # Its own entry from the syncer, the rest from the peer.
    self.assertEqual(ts.total_tokens, (900.0, 2000.0, 1500.0))
    self.assertEqual((ts.fragment_tokens, ts.fragment_steps), ((0.0, 0.0), (0, 0)))  # The peer's work is the peer's.
    self.assertEqual(seen, 9)
    self.assertEqual(policy_lib.learner_envelope(0, policy_lib.after_learner_step(ts, 0, 1.0)).order_key, 10)
    never_merged, never_seen = policy_lib.rejoin_from_peer(donor, 0, policy_lib.initial_syncer_timestamp(3))
    self.assertEqual((never_merged.vector_ts.learner_step(0), never_merged.total_tokens[0], never_seen), (-1, 0.0, -1))

  def test_rejoined_learner_steps_at_once_without_a_buffered_update(self):
    # With nothing in its mailbox, only the returned step tells the overlap bound what the syncer merged.
    cfg = MinimumReadyConfig(
        num_learners=2,
        min_ready_learners=0,
        num_fragments=2,
        steps_between_syncs=1,
        overlap_steps=1,
        weighting_mode=policy_lib.WeightingMode.UNIFORM,
        budget=_NO_END,
        min_grace_window_seconds=0.0,
        max_grace_window_seconds=0.0,
        grace_slack_fraction=0.5,
        ema_alpha=0.5,
    )
    learner = MinimumReadyLearnerPolicy(0, cfg, SingleThreadChannel(num_learners=2))
    donor = dataclasses.replace(policy_lib.initial_learner_timestamp(2, 1, 2), vector_ts=VectorTimestamp((-2, 30, 6)))
    syncer_ts = CompositeTimestamp(VectorTimestamp((12, 30, 6)), fragment_id=1, total_tokens=(1300.0, 3100.0))
    ts, seen = policy_lib.rejoin_from_peer(donor, 0, syncer_ts)
    self.assertTrue(learner.recv_syncer_updates(ts, seen).may_start_next_step)
    self.assertFalse(learner.recv_syncer_updates(ts, INITIAL_STEP).may_start_next_step)


class ReceiveTest(parameterized.TestCase):
  """The shared receive logic, through a subclass that applies everything."""

  def test_applies_in_order_merges_clock_and_resets_overwritten_counters(self):
    channel = SingleThreadChannel(num_learners=1)
    for syncer_step in range(2):
      channel.to_learner[0].put(_syncer_envelope(syncer_step, own_entry=syncer_step))
    ts = policy_lib.initial_learner_timestamp(1, 0, 4)
    for _ in range(3):
      ts = policy_lib.after_learner_step(ts, 0, 10.0)
    result = _apply_all(channel).recv_syncer_updates(ts, INITIAL_STEP)
    self.assertEqual([e.order_key for e in result.updates_to_apply], [0, 1])
    self.assertEqual(result.updated_ts.vector_ts.vector, (2, 1))  # Own entry kept, syncer entry merged.
    self.assertEqual(result.syncer_seen_learner_step, 1)
    self.assertEqual(result.updated_ts.fragment_tokens, (30.0, 0.0, 0.0, 30.0))  # Outer steps 0, 1: fragments 1, 2.
    self.assertEqual(result.updated_ts.fragment_steps, (3, 0, 0, 3))

  def test_own_clock_entry_and_total_are_never_taken_from_the_syncer(self):
    channel = SingleThreadChannel(num_learners=1)
    stale = _syncer_envelope(0, own_entry=7)  # E.g. from before the learner was recovered.
    channel.to_learner[0].put(
        dataclasses.replace(stale, timestamp=dataclasses.replace(stale.timestamp, total_tokens=(700.0,)))
    )
    ts = policy_lib.after_learner_step(policy_lib.initial_learner_timestamp(1, 0, 4), 0, 1.0)
    result = _apply_all(channel).recv_syncer_updates(ts, INITIAL_STEP)
    self.assertEqual(result.updated_ts.vector_ts.vector, (0, 0))
    self.assertEqual(result.updated_ts.total_tokens, (1.0,))

  @parameterized.parameters(1, 4, 9)  # Outer steps the learner missed beyond the P = 4 its mailbox keeps.
  def test_catches_up_from_the_newest_cycle_after_a_gap(self, extra_missed):
    channel = SingleThreadChannel(num_learners=1)
    newest = 4 + extra_missed
    channel.to_learner[0].put(_syncer_envelope(0))
    for syncer_step in range(1, newest + 1):
      channel.to_learner[0].put(_syncer_envelope(syncer_step))
      channel.to_learner[0].advance_watermark(syncer_step - 4 + 1)  # As each decision of the syncer policies does.
    ts = dataclasses.replace(policy_lib.initial_learner_timestamp(1, 0, 4), vector_ts=VectorTimestamp((5, 0)))
    result = _apply_all(channel).recv_syncer_updates(ts, INITIAL_STEP)
    self.assertFalse(result.needs_peer_recovery)
    self.assertEqual([e.order_key for e in result.updates_to_apply], list(range(newest - 3, newest + 1)))
    self.assertCountEqual([e.timestamp.fragment_id for e in result.updates_to_apply], range(4))  # Every fragment.
    self.assertEqual(result.updated_ts.vector_ts.syncer_step, newest)

  def test_waits_for_delivery_when_fewer_than_a_cycle_follow_a_gap(self):
    channel = SingleThreadChannel(num_learners=1)
    for syncer_step in range(7):
      channel.to_learner[0].put(_syncer_envelope(syncer_step))
    channel.to_learner[0].advance_watermark(4)  # Decided step 7 evicted below 4; step 7 is not delivered yet.
    ts = dataclasses.replace(policy_lib.initial_learner_timestamp(1, 0, 4), vector_ts=VectorTimestamp((5, 0)))
    result = _apply_all(channel).recv_syncer_updates(ts, INITIAL_STEP)
    self.assertEqual(
        (result.updates_to_apply, result.needs_peer_recovery, result.may_start_next_step), ((), False, False)
    )
    self.assertEqual(result.latest_syncer_key, 6)

  def test_needs_peer_recovery_after_a_clear_or_without_any_state(self):
    channel = SingleThreadChannel(num_learners=1)
    for syncer_step in range(6):
      channel.to_learner[0].put(_syncer_envelope(syncer_step))
    channel.to_learner[0].advance_watermark(2)
    learned = dataclasses.replace(policy_lib.initial_learner_timestamp(1, 0, 4), vector_ts=VectorTimestamp((5, 0)))
    new = policy_lib.initial_learner_timestamp(1, 0, 4)  # Never stepped, never applied anything.
    self.assertTrue(_apply_all(channel).recv_syncer_updates(new, INITIAL_STEP).needs_peer_recovery)
    self.assertFalse(_apply_all(channel).recv_syncer_updates(learned, INITIAL_STEP).needs_peer_recovery)
    channel.to_learner[0].clear()  # reset_participant: the learner's state is suspect.
    for syncer_step in range(6, 11):
      channel.to_learner[0].put(_syncer_envelope(syncer_step))
    self.assertTrue(_apply_all(channel).recv_syncer_updates(learned, INITIAL_STEP).needs_peer_recovery)

  def test_learner_starting_after_evictions_catches_up_once_it_heard_from_the_syncer(self):
    channel = SingleThreadChannel(num_learners=1)
    for syncer_step in range(6):
      channel.to_learner[0].put(_syncer_envelope(syncer_step))
    channel.to_learner[0].advance_watermark(2)  # Outer steps 0 and 1 were evicted before the learner started.
    late = policy_lib.startup_learner_timestamp(1, 0, 4)
    self.assertEqual(late.vector_ts.vector, (INITIAL_STEP, INITIAL_STEP))
    result = _apply_all(channel).recv_syncer_updates(late, INITIAL_STEP)
    self.assertFalse(result.needs_peer_recovery)
    self.assertEqual([e.order_key for e in result.updates_to_apply], [2, 3, 4, 5])  # The newest P: every fragment.
    self.assertEqual(result.updated_ts.vector_ts.vector, (INITIAL_STEP, 5))
    never_heard = policy_lib.initial_learner_timestamp(1, 0, 4)
    self.assertTrue(_apply_all(channel).recv_syncer_updates(never_heard, INITIAL_STEP).needs_peer_recovery)

  def test_straggler_stops_instead_of_recovering_once_the_budget_is_complete(self):
    channel = SingleThreadChannel(num_learners=1)
    for syncer_step in range(6):
      channel.to_learner[0].put(_syncer_envelope(syncer_step))
    channel.to_learner[0].advance_watermark(3)
    new = policy_lib.initial_learner_timestamp(1, 0, 4)
    budget = ContinuationBudget(CompletionMode.SYNCER_STEPS, 6)
    result = _apply_all(channel, budget=budget).recv_syncer_updates(new, INITIAL_STEP)
    self.assertTrue(result.training_complete)
    self.assertFalse(result.needs_peer_recovery)

  @parameterized.parameters("peek", "check")
  def test_eviction_racing_recv_never_leaves_a_gap(self, after):
    inner = SingleThreadChannel(num_learners=1)
    for syncer_step in range(4):
      inner.to_learner[0].put(_syncer_envelope(syncer_step))
    # The learner applied step 0; the syncer evicts steps 1 and 2 right after the learner's peek or eviction check.
    channel = _Channel(inner, _RacingMailbox(inner.to_learner[0], evict_to=3, after=after))
    ts = dataclasses.replace(policy_lib.initial_learner_timestamp(1, 0, 4), vector_ts=VectorTimestamp((5, 0)))
    result = _apply_all(channel).recv_syncer_updates(ts, INITIAL_STEP)
    self.assertFalse(result.needs_peer_recovery)
    self.assertEqual([e.order_key for e in result.updates_to_apply], [1, 2, 3])

  def test_evictions_racing_every_check_cannot_stall_recv(self):
    inner = SingleThreadChannel(num_learners=1)
    for syncer_step in range(4):
      inner.to_learner[0].put(_syncer_envelope(syncer_step, num_fragments=2))
    inner.to_learner[0].advance_watermark(2)  # The learner (at step 0) missed step 1.
    mailbox = _CountingEvictingMailbox(inner.to_learner[0])
    ts = dataclasses.replace(policy_lib.initial_learner_timestamp(1, 0, 2), vector_ts=VectorTimestamp((5, 0)))
    result = _apply_all(_Channel(inner, mailbox), num_fragments=2).recv_syncer_updates(ts, INITIAL_STEP)
    self.assertLessEqual(mailbox.checks, 2)
    self.assertEqual([e.order_key for e in result.updates_to_apply], [2, 3])  # The newest P = 2: every fragment.

  def test_skipped_syncer_step_is_a_contract_error(self):
    channel = SingleThreadChannel(num_learners=1)
    channel.to_learner[0].put(_syncer_envelope(0))
    channel.to_learner[0].put(_syncer_envelope(2))
    with self.assertRaisesRegex(ValueError, "off the contract"):
      _apply_all(channel).recv_syncer_updates(policy_lib.initial_learner_timestamp(1, 0, 4), INITIAL_STEP)


class _RacingMailbox:
  """Delegates to a mailbox, and lets the syncer evict up to `evict_to` right after a chosen call returns."""

  def __init__(self, inner, evict_to, after):
    self._inner = inner
    self._evict_to = evict_to
    self._after = after

  def __getattr__(self, name):
    return getattr(self._inner, name)

  def peek_all_since(self, exclusive_after_key):
    result = self._inner.peek_all_since(exclusive_after_key)
    if self._after == "peek":
      self._inner.advance_watermark(self._evict_to)
    return result

  def has_evicted_since(self, last_seen_key):
    result = self._inner.has_evicted_since(last_seen_key)
    if self._after == "check":
      self._inner.advance_watermark(self._evict_to)
    return result


class _CountingEvictingMailbox:
  """Delegates to a mailbox; each eviction check (up to 50) is followed by a new outer step that evicts one more key."""

  def __init__(self, inner):
    self._inner = inner
    self.checks = 0

  def __getattr__(self, name):
    return getattr(self._inner, name)

  def has_evicted_since(self, last_seen_key):
    self.checks += 1
    result = self._inner.has_evicted_since(last_seen_key)
    if self.checks > 50:  # Lets a retrying implementation end, and fail on the count, instead of hanging.
      return result
    latest = self._inner.peek_latest().order_key
    self._inner.put(_syncer_envelope(latest + 1, num_fragments=2))
    self._inner.advance_watermark(latest)
    return result


class _Channel:
  """A one-learner channel whose `to_learner` mailbox is substituted."""

  def __init__(self, inner, to_learner):
    self._inner = inner
    self.to_learner = (to_learner,)

  def __getattr__(self, name):
    return getattr(self._inner, name)


class SyncerDecisionTest(parameterized.TestCase):
  """The shared decision bookkeeping, through the lockstep syncer."""

  def test_decision_stamps_the_next_syncer_clock_and_totals(self):
    channel = SingleThreadChannel(num_learners=2)
    harness.send_steps(channel, 0, 1, num_fragments=3, token_fraction=1.0)
    harness.send_steps(channel, 1, 1, num_fragments=3, token_fraction=0.5)
    decision = StreamingSyncerPolicy(_streaming(), channel).try_form_quorum(policy_lib.initial_syncer_timestamp(2), 0.0)
    self.assertEqual((decision.syncer_step, decision.fragment_id), (0, 1))
    self.assertEqual(decision.syncer_ts.vector_ts.vector, (0, 0, 0))
    self.assertEqual(decision.syncer_ts.total_tokens, (1000.0, 500.0))
    self.assertEqual(decision.syncer_ts.cumulative_syncer_tokens, 1500.0)
    self.assertEqual(decision.merged_tokens, 1500.0)
    self.assertFalse(decision.weights.flags.writeable)
    envelope = decision.envelope_for(1, payload="fragment")
    self.assertEqual((envelope.sender_id, envelope.order_key, envelope.timestamp), (2, 0, decision.syncer_ts))

  def test_ignores_a_startup_handshake(self):
    channel = SingleThreadChannel(num_learners=2)
    for learner_id in range(2):
      channel.to_syncer[learner_id].put(
          Envelope(learner_id, INITIAL_STEP, policy_lib.initial_learner_timestamp(2, learner_id, 3))
      )
    policy = StreamingSyncerPolicy(_streaming(), channel)
    self.assertEqual(policy.try_form_quorum(policy_lib.initial_syncer_timestamp(2), 0.0), QuorumWait(deadline=None))
    for learner_id in range(2):
      harness.send_steps(channel, learner_id, 1, num_fragments=3)
    decision = policy.try_form_quorum(policy_lib.initial_syncer_timestamp(2), 0.0)
    self.assertEqual({i: e.order_key for i, e in decision.participating_envelopes.items()}, {0: 0, 1: 0})
    self.assertEqual([e.order_key for e in channel.to_syncer[0].peek_all_since(harness.ANY_KEY)], [0])  # Evicted.

  def test_release_evicts_the_merged_envelope_but_keeps_newer_ones(self):
    channel = SingleThreadChannel(num_learners=1)
    policy = StreamingSyncerPolicy(_streaming(num_learners=1), channel)
    harness.send_steps(channel, 0, 2, num_fragments=3)
    decision = policy.try_form_quorum(policy_lib.initial_syncer_timestamp(1), 0.0)
    policy.release_consumed(decision)
    self.assertEqual([e.order_key for e in channel.to_syncer[0].peek_all_since(harness.ANY_KEY)], [1])

  def test_learner_mailboxes_keep_the_last_cycle(self):
    channel = SingleThreadChannel(num_learners=1)
    syncer = harness.Syncer(StreamingSyncerPolicy(_streaming(num_learners=1, num_fragments=3), channel), channel)
    harness.send_steps(channel, 0, 7, num_fragments=3)
    syncer.poll(0.0)
    self.assertEqual([e.order_key for e in channel.to_learner[0].peek_all_since(harness.ANY_KEY)], [4, 5, 6])

  def test_rejects_an_order_key_that_is_not_the_senders_clock_entry(self):
    channel = SingleThreadChannel(num_learners=1)
    ts = policy_lib.initial_learner_timestamp(1, 0, 3)
    for _ in range(4):
      ts = policy_lib.after_learner_step(ts, 0, 1.0)  # Clock entry 3.
    channel.to_syncer[0].put(dataclasses.replace(policy_lib.learner_envelope(0, ts), order_key=0))
    with self.assertRaisesRegex(ValueError, "clock entry"):
      StreamingSyncerPolicy(_streaming(num_learners=1), channel).try_form_quorum(
          policy_lib.initial_syncer_timestamp(1), 0.0
      )

  def test_rejects_an_envelope_without_token_counters(self):
    channel = SingleThreadChannel(num_learners=1)
    channel.to_syncer[0].put(Envelope(0, 0, CompositeTimestamp(VectorTimestamp((0, UNINITIALIZED_STEP)))))
    with self.assertRaisesRegex(ValueError, "counters"):
      StreamingSyncerPolicy(_streaming(num_learners=1), channel).try_form_quorum(
          policy_lib.initial_syncer_timestamp(1), 0.0
      )

  def test_rejects_a_token_total_that_moves_backwards(self):
    channel = SingleThreadChannel(num_learners=1)
    syncer_ts = CompositeTimestamp(VectorTimestamp((0, 0)), fragment_id=1, total_tokens=(5000.0,))
    harness.send_steps(channel, 0, 2, num_fragments=3)  # Learner step 1 with a total of 2000 tokens.
    with self.assertRaisesRegex(ValueError, "moved backwards"):
      StreamingSyncerPolicy(_streaming(num_learners=1), channel).try_form_quorum(syncer_ts, 0.0)

  def test_membership_changes_notify_the_syncer(self):
    channel = SingleThreadChannel(num_learners=2)
    policy = StreamingSyncerPolicy(_streaming(), channel)
    observed = channel.syncer_activity
    policy.mark_learner_offline(1)
    self.assertEqual((channel.syncer_activity, policy.offline_learners), (observed + 1, frozenset({1})))
    policy.mark_learner_online(1)
    self.assertEqual((channel.syncer_activity, policy.offline_learners), (observed + 2, frozenset()))


class StreamingPolicyTest(parameterized.TestCase):

  @parameterized.product(tau=[0, 1, 3], slow_learner_period=[1, 3], handshake=[False, True])
  def test_reproduces_the_threaded_lockstep_schedule(self, tau, slow_learner_period, handshake):
    # steps=10, num_diloco_fragments=3, diloco_sync_period=6: two steps between syncs, as in threaded_diloco_test.
    cfg = _streaming(steps_between_syncs=2, overlap_steps=tau, num_inner_steps=10)
    channel = SingleThreadChannel(num_learners=2)
    syncer = harness.Syncer(StreamingSyncerPolicy(cfg, channel), channel)
    learners = [
        harness.Learner(StreamingLearnerPolicy(i, cfg, channel), channel, 3, handshake=handshake) for i in range(2)
    ]
    for tick in range(1000):
      if all(learner.done for learner in learners):
        break
      for learner, period in zip(learners, (1, slow_learner_period)):
        if tick % period == 0:
          learner.iterate()
      syncer.poll(float(tick))
    sends, fragments, applies = harness.threaded_schedule(steps=10, steps_between_syncs=2, period=6, tau=tau)
    self.assertEqual(sends, [1, 3, 5, 7, 9])
    if tau == 1:
      self.assertEqual(fragments, [1, 2, 0, 1, 2])  # threaded_diloco_test.test_sync_schedule_matches_streaming_diloco.
    self.assertEqual([d.fragment_id for d in syncer.decisions], fragments)
    for decision in syncer.decisions:
      np.testing.assert_array_equal(decision.weights, [1.0, 1.0])
    for learner in learners:
      self.assertTrue(learner.done)
      self.assertEqual(learner.step, 9)  # Exactly config.steps steps.
      self.assertEqual(learner.sent, sends)
      self.assertEqual(learner.applied, applies)
      self.assertEqual(learner.done_at_syncer_step, applies[-1][1])
    self.assertTrue(syncer.policy.is_complete(syncer.ts))

  @parameterized.named_parameters(
      ("last_result_applied_before_the_last_step", 7, 2, 0),  # Outer step 2 applies after step 5 of 0..6.
      ("last_result_never_applied", 7, 2, 1),
      ("no_sync_at_all", 1, 2, 1),  # steps < steps_between_syncs: the budget is complete from the start.
  )
  def test_learners_stop_after_their_steps_and_the_syncer_budget(self, steps, steps_between_syncs, tau):
    cfg = _streaming(steps_between_syncs=steps_between_syncs, overlap_steps=tau, num_inner_steps=steps)
    channel = SingleThreadChannel(num_learners=2)
    syncer = harness.Syncer(StreamingSyncerPolicy(cfg, channel), channel)
    learners = [harness.Learner(StreamingLearnerPolicy(i, cfg, channel), channel, 3) for i in range(2)]
    for tick in range(100):
      for learner in learners:
        if not learner.done:
          learner.iterate()
      syncer.poll(float(tick))
    _, _, applies = harness.threaded_schedule(steps, steps_between_syncs, 3 * steps_between_syncs, tau)
    for learner in learners:
      self.assertTrue(learner.done)
      self.assertEqual(learner.step, steps - 1)
      self.assertEqual(learner.applied, applies)
    self.assertTrue(syncer.policy.is_complete(syncer.ts))

  @parameterized.product(shape=[(1, 0), (1, 2), (2, 1), (2, 4), (3, 2), (3, 7)], release_first=[True, False])
  def test_live_learner_messages_stay_within_the_snapshot_bound(self, shape, release_first):
    steps_between_syncs, tau = shape  # tau below the period of 3 fragments.
    cfg = _streaming(steps_between_syncs=steps_between_syncs, overlap_steps=tau, num_inner_steps=30)
    channel = SingleThreadChannel(num_learners=2)
    syncer = harness.Syncer(StreamingSyncerPolicy(cfg, channel), channel, release_first=release_first)
    learners = [harness.Learner(StreamingLearnerPolicy(i, cfg, channel), channel, 3, handshake=True) for i in range(2)]
    worst = 0
    for tick in range(1000):
      if all(learner.done for learner in learners):
        break
      for learner, period in zip(learners, (1, 3)):  # The slow learner holds the fast one at its lead bound.
        if tick % period == 0:
          learner.iterate()
          worst = max(worst, harness.live_learner_messages(channel))
      syncer.poll(float(tick))
    self.assertTrue(all(learner.done for learner in learners))
    self.assertLessEqual(worst, cfg.max_live_learner_messages)

  def test_fires_only_with_every_learner(self):
    channel = SingleThreadChannel(num_learners=3)
    policy = StreamingSyncerPolicy(_streaming(num_learners=3, num_inner_steps=5), channel)
    harness.send_steps(channel, 0, 2, num_fragments=3)  # Learner 0 is a step ahead: outer step 0 still merges step 0.
    harness.send_steps(channel, 1, 1, num_fragments=3)
    for now in (0.0, 1e6):
      self.assertEqual(policy.try_form_quorum(policy_lib.initial_syncer_timestamp(3), now), QuorumWait(deadline=None))
    harness.send_steps(channel, 2, 1, num_fragments=3)
    decision = policy.try_form_quorum(policy_lib.initial_syncer_timestamp(3), 0.0)
    self.assertEqual({i: e.order_key for i, e in decision.participating_envelopes.items()}, {0: 0, 1: 0, 2: 0})

  def test_offline_learner_stalls_the_lockstep(self):
    channel = SingleThreadChannel(num_learners=2)
    policy = StreamingSyncerPolicy(_streaming(num_fragments=2, num_inner_steps=5), channel)
    for learner_id in range(2):
      harness.send_steps(channel, learner_id, 1, num_fragments=2)
    policy.mark_learner_offline(1)
    self.assertEqual(policy.try_form_quorum(policy_lib.initial_syncer_timestamp(2), 0.0), QuorumWait(deadline=None))

  def test_rejects_a_send_off_the_schedule(self):
    channel = SingleThreadChannel(num_learners=1)
    harness.send_steps(channel, 0, 1, num_fragments=2)  # After learner step 0; the schedule sends after step 1.
    policy = StreamingSyncerPolicy(_streaming(num_learners=1, num_fragments=2, steps_between_syncs=2), channel)
    with self.assertRaisesRegex(ValueError, "expects step 1"):
      policy.try_form_quorum(policy_lib.initial_syncer_timestamp(1), 0.0)

  def test_rejects_overlap_of_a_whole_period(self):
    with self.assertRaisesRegex(ValueError, "streaming period"):
      _streaming(steps_between_syncs=2, overlap_steps=6)


class _Payload:
  """A `Releasable` payload that records its release."""

  def __init__(self):
    self.released = False

  def release(self):
    self.released = True


def _handshake(channel, learner_id, num_fragments=3):
  """Learner `learner_id`'s startup handshake, with a payload that records its release."""
  ts = policy_lib.initial_learner_timestamp(channel.num_learners, learner_id, num_fragments)
  envelope = Envelope(learner_id, INITIAL_STEP, ts, _Payload())
  channel.to_syncer[learner_id].put(envelope)
  return envelope


class InitLearnerTest(absltest.TestCase):
  """Which learner seeds the outer state, through the lockstep syncer (the quorum syncer's in its own tests)."""

  def test_lockstep_seeds_from_learner_0_once_every_learner_is_ready(self):
    channel = SingleThreadChannel(num_learners=2)
    policy = StreamingSyncerPolicy(_streaming(), channel)
    handshakes = {1: _handshake(channel, 1)}
    harness.send_steps(channel, 0, 1, num_fragments=3)  # A send without a handshake does not make learner 0 ready.
    self.assertEqual(policy.try_select_init_learner(0.0), QuorumWait(deadline=None))
    self.assertEqual(policy.startup_handshakes(), handshakes)
    handshakes[0] = _handshake(channel, 0)  # Sorted before the send.
    decision = policy.try_select_init_learner(1e6)
    self.assertEqual((decision.seed_learner, dict(decision.handshakes)), (0, handshakes))

  def test_release_frees_the_seed_handshakes_but_keeps_later_envelopes(self):
    channel = SingleThreadChannel(num_learners=2)
    policy = StreamingSyncerPolicy(_streaming(), channel)
    handshakes = [_handshake(channel, i) for i in range(2)]
    harness.send_steps(channel, 1, 1, num_fragments=3)
    policy.release_handshakes(policy.try_select_init_learner(0.0))
    self.assertEqual([h.payload.released for h in handshakes], [True, True])
    self.assertEqual([e.order_key for e in channel.to_syncer[1].peek_all_since(harness.ANY_KEY)], [0])
    self.assertEqual(policy.startup_handshakes(), {})


class BlockingEntryPointsTest(absltest.TestCase):
  """The blocking variants over an `InterThreadChannel`; every wait is bounded by a thread join timeout."""

  def _run_in_thread(self, fn):
    """Starts `fn` on a daemon thread; `_join` returns its result or re-raises its error."""
    outcome = {}

    def target():
      try:
        outcome["result"] = fn()
      except BaseException as e:  # pylint: disable=broad-exception-caught
        outcome["error"] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, outcome

  def _join(self, thread, outcome):
    thread.join(_JOIN_TIMEOUT_S)
    self.assertFalse(thread.is_alive(), "The blocking call did not return.")
    if "error" in outcome:
      raise outcome["error"]
    return outcome["result"]

  def test_blocking_variants_need_an_inter_thread_channel(self):
    channel = SingleThreadChannel(num_learners=2)
    with self.assertRaisesRegex(ValueError, "try_form_quorum"):
      StreamingSyncerPolicy(_streaming(), channel).select_next_quorum(policy_lib.initial_syncer_timestamp(2))
    with self.assertRaisesRegex(ValueError, "recv_syncer_updates"):
      StreamingLearnerPolicy(0, _streaming(), channel).wait_for_overlap_bound(
          policy_lib.initial_learner_timestamp(2, 0, 3), INITIAL_STEP
      )

  def test_select_next_quorum_does_not_miss_a_put_racing_its_inspection(self):
    channel = InterThreadChannel(num_learners=2)
    # Learner 1 puts its envelope right after the syncer has looked at learner 1's (still empty) mailbox.
    channel.to_syncer = (
        channel.to_syncer[0],
        _PutAfterPeek(channel.to_syncer[1], lambda: harness.send_steps(channel, 1, 1, 3)),
    )
    harness.send_steps(channel, 0, 1, num_fragments=3)
    policy = StreamingSyncerPolicy(_streaming(), channel)
    thread, outcome = self._run_in_thread(lambda: policy.select_next_quorum(policy_lib.initial_syncer_timestamp(2)))
    decision = self._join(thread, outcome)
    self.assertCountEqual(decision.participating_envelopes, [0, 1])

  def test_wait_for_overlap_bound_blocks_until_the_due_update_arrives(self):
    channel = InterThreadChannel(num_learners=1)
    cfg = _streaming(num_learners=1, overlap_steps=0)
    ts = policy_lib.after_learner_step(policy_lib.initial_learner_timestamp(1, 0, 3), 0, 1.0)  # Sent step 0.
    learner = StreamingLearnerPolicy(0, cfg, channel)
    thread, outcome = self._run_in_thread(lambda: learner.wait_for_overlap_bound(ts, INITIAL_STEP))
    thread.join(0.05)
    self.assertTrue(thread.is_alive())  # tau = 0: outer step 0 is due after step 0.
    channel.to_syncer[0].put(policy_lib.learner_envelope(0, ts))
    syncer = harness.Syncer(StreamingSyncerPolicy(cfg, channel), channel)
    syncer.poll(0.0)
    result = self._join(thread, outcome)
    self.assertEqual([e.order_key for e in result.updates_to_apply], [0])
    self.assertTrue(result.may_start_next_step)

  def test_select_next_quorum_times_out_on_the_channel_clock(self):
    channel = InterThreadChannel(num_learners=2, clock_fn=harness.SteppingClock(step=0.5))
    harness.send_steps(channel, 0, 1, num_fragments=3)  # Learner 1 never sends.
    policy = StreamingSyncerPolicy(_streaming(), channel)
    self.assertIsNone(policy.select_next_quorum(policy_lib.initial_syncer_timestamp(2), timeout=1.0))
    harness.send_steps(channel, 1, 1, num_fragments=3)
    decision = policy.select_next_quorum(policy_lib.initial_syncer_timestamp(2), timeout=0.0)  # Ready: no wait.
    self.assertCountEqual(decision.participating_envelopes, [0, 1])
    for timeout in (-1.0, float("inf")):
      with self.assertRaisesRegex(ValueError, "timeout"):
        policy.select_next_quorum(policy_lib.initial_syncer_timestamp(2), timeout=timeout)

  def test_select_init_learner_times_out_on_the_channel_clock_and_wakes_on_a_put(self):
    channel = InterThreadChannel(num_learners=2, clock_fn=harness.SteppingClock(step=0.5))
    _handshake(channel, 1)
    policy = StreamingSyncerPolicy(_streaming(), channel)
    self.assertIsNone(policy.select_init_learner(timeout=1.0))
    thread, outcome = self._run_in_thread(policy.select_init_learner)
    thread.join(0.05)
    self.assertTrue(thread.is_alive())
    _handshake(channel, 0)
    self.assertEqual(self._join(thread, outcome).seed_learner, 0)

  def test_wait_for_overlap_bound_times_out_on_the_channel_clock(self):
    channel = InterThreadChannel(num_learners=1, clock_fn=harness.SteppingClock(step=0.5))
    ts = policy_lib.after_learner_step(policy_lib.initial_learner_timestamp(1, 0, 3), 0, 1.0)
    result = StreamingLearnerPolicy(0, _streaming(num_learners=1), channel).wait_for_overlap_bound(
        ts, INITIAL_STEP, timeout=1.0
    )
    self.assertEqual((result.updates_to_apply, result.may_start_next_step), ((), False))


class _PutAfterPeek:
  """Delegates to a mailbox; `on_peek` runs once, right after the first `peek_all_since` returns."""

  def __init__(self, inner, on_peek):
    self._inner = inner
    self._on_peek = on_peek

  def __getattr__(self, name):
    return getattr(self._inner, name)

  def peek_all_since(self, exclusive_after_key):
    result = self._inner.peek_all_since(exclusive_after_key)
    on_peek, self._on_peek = self._on_peek, None
    if on_peek is not None:
      on_peek()
    return result


if __name__ == "__main__":
  absltest.main()
