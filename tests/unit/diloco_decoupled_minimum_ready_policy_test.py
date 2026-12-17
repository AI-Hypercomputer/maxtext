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

"""Unit tests for the Decoupled DiLoCo quorum policy (`MinimumReadySyncerPolicy` / `MinimumReadyLearnerPolicy`).

Most tests drive the policies over a `SingleThreadChannel` with metadata-only envelopes and explicit times, as the
simulator will; `_run` is an event-driven simulation of staggered learners, after the review simulations.
"""

import dataclasses
import heapq
import threading
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, SingleThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyLearnerPolicy, MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, QuorumWait
from maxtext.trainers.diloco.decoupled.policy import WeightingMode
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP, UNINITIALIZED_STEP
from tests.utils import diloco_policy_test_utils as harness

_JOIN_TIMEOUT_S = 10.0  # Only reached when a test is about to fail.


def _config(num_learners=3, min_ready=2, num_fragments=4, steps_between_syncs=1, **overrides):
  """Quorum settings with a 0.05 s grace window until step times are measured, and a budget no test reaches."""
  fields = {
      "num_learners": num_learners,
      "min_ready_learners": min_ready,
      "num_fragments": num_fragments,
      "steps_between_syncs": steps_between_syncs,
      "overlap_steps": 1,
      "weighting_mode": WeightingMode.UNIFORM,
      "budget": ContinuationBudget(CompletionMode.SYNCER_STEPS, 10**9),
      "min_grace_window_seconds": 0.05,
      "max_grace_window_seconds": 2.0,
      "grace_slack_fraction": 0.9,
      "ema_alpha": 0.5,
  }
  return MinimumReadyConfig(**{**fields, **overrides})


def _syncer_ts(num_learners):
  return policy_lib.initial_syncer_timestamp(num_learners)


def _run(cfg, horizon, step_times=None, phase=True, handshake=True, release_first=True):
  """Event-driven simulation of `cfg.num_learners` learners stepping every `step_times[i]` seconds.

  Learner i's first step ends at `(i / K + 1) * step_times[i]` (staggered phases). The syncer polls after every
  learner event and at grace deadlines; it releases before (or after) delivering, then polls again at once. Learners
  never recover from peers here: a recovery request is only counted.
  """
  num_learners = cfg.num_learners
  channel = SingleThreadChannel(num_learners)
  syncer = harness.Syncer(MinimumReadySyncerPolicy(cfg, channel), channel, release_first=release_first)
  learners = [
      harness.Learner(MinimumReadyLearnerPolicy(i, cfg, channel), channel, cfg.num_fragments, handshake=handshake)
      for i in range(num_learners)
  ]
  step_times = step_times or [1.0] * num_learners
  events = [((i / num_learners if phase else 0.0) + 1.0) * step_times[i] for i in range(num_learners)]
  queue = [(t, i, "step", i) for i, t in enumerate(events)]
  heapq.heapify(queue)
  seq, blocked = num_learners, set()
  stats = {"max_live": 0, "mismatches": 0}

  def learner_turn(i, now):
    nonlocal seq
    learner = learners[i]
    result = learner.policy.recv_syncer_updates(learner.ts, learner.seen)
    if result.needs_peer_recovery:
      learner.recoveries += 1
      return
    learner.absorb(result)
    reference = syncer.reference_fragments(cfg.num_fragments, learner.ts.vector_ts.syncer_step)
    stats["mismatches"] += not harness.fragments_equal(learner.fragments, reference)
    if learner.done:
      return
    if result.may_start_next_step:
      blocked.discard(i)
      heapq.heappush(queue, (now + step_times[i], seq, "step", i))
      seq += 1
    else:
      blocked.add(i)

  def syncer_turn(now):
    nonlocal seq
    decisions = len(syncer.decisions)
    wait = syncer.poll(now)
    if len(syncer.decisions) > decisions:
      for j in sorted(blocked):
        learner_turn(j, now)
      wait = syncer.poll(now)
    if wait is not None and wait.deadline is not None:
      heapq.heappush(queue, (wait.deadline, seq, "grace", -1))
      seq += 1

  while queue:
    now, _, kind, i = heapq.heappop(queue)
    if now > horizon or all(learner.done for learner in learners):
      break
    if kind == "step" and not learners[i].done:
      learners[i].run_step()
      stats["max_live"] = max(stats["max_live"], harness.live_learner_messages(channel))
      syncer_turn(now)
      learner_turn(i, now)
    elif kind == "grace":
      syncer_turn(now)
    stats["max_live"] = max(stats["max_live"], harness.live_learner_messages(channel))
  sizes = [len(d.participating_envelopes) for d in syncer.decisions]
  stats.update(
      mean_quorum=float(np.mean(sizes)) if sizes else 0.0,
      decisions_per_step=len(sizes) / max(1.0, float(np.mean([learner.step + 1 for learner in learners]))),
      recoveries=sum(learner.recoveries for learner in learners),
  )
  return syncer, learners, stats


class ZeroJaxPurityTest(absltest.TestCase):

  def test_module_imports_without_jax(self):
    harness.assert_imports_without_jax(self, ["minimum_ready_policy"])

  def test_source_has_no_jax_import_or_sleep(self):
    harness.assert_source_has_no_jax_import_or_sleep(self, "minimum_ready_policy")


class MinimumReadyConfigTest(parameterized.TestCase):

  def test_bounds_follow_the_overlap(self):
    cfg = _config(steps_between_syncs=2, overlap_steps=5)
    self.assertEqual(cfg.max_lead_steps, 7)
    self.assertEqual(cfg.max_live_learner_messages, 4)

  @parameterized.named_parameters(
      ("min_ready_above_k", {"min_ready": 4}, "min_ready_learners"),
      ("gamma_one", {"grace_slack_fraction": 1.0}, "grace_slack_fraction"),
      ("gamma_zero", {"grace_slack_fraction": 0.0}, "grace_slack_fraction"),
      ("alpha_zero", {"ema_alpha": 0.0}, "ema_alpha"),
      ("grace_min_above_max", {"min_grace_window_seconds": 3.0}, "grace_window"),
      ("infinite_grace", {"max_grace_window_seconds": float("inf")}, "grace_window"),
      ("negative_overlap", {"overlap_steps": -1}, "overlap_steps"),
  )
  def test_rejects_invalid_settings(self, overrides, regex):
    with self.assertRaisesRegex(ValueError, regex):
      _config(**overrides)


class QuorumTest(parameterized.TestCase):
  """Quorum and grace window over explicit times (K = 3, minimum quorum 2, grace window 0.05 s)."""

  def setUp(self):
    super().setUp()
    self.channel = SingleThreadChannel(num_learners=3)

  def _policy(self, **overrides):
    return MinimumReadySyncerPolicy(_config(**overrides), self.channel)

  def test_late_learner_inside_grace_window_joins(self):
    policy = self._policy()
    harness.send_steps(self.channel, 0, 1, 4)
    harness.send_steps(self.channel, 1, 1, 4)
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 1.0), QuorumWait(deadline=1.05))
    harness.send_steps(self.channel, 2, 1, 4)
    decision = policy.try_form_quorum(_syncer_ts(3), 1.01)
    self.assertCountEqual(decision.participating_envelopes, [0, 1, 2])
    np.testing.assert_array_equal(decision.weights, [1.0, 1.0, 1.0])
    self.assertAlmostEqual(decision.grace_wait_seconds, 0.01)

  def test_learner_past_grace_window_is_skipped_without_stalling(self):
    policy = self._policy()
    ts0 = harness.send_steps(self.channel, 0, 1, 4)
    ts1 = harness.send_steps(self.channel, 1, 1, 4)
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 2.0), QuorumWait(deadline=2.05))
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 2.04), QuorumWait(deadline=2.05))
    decision = policy.try_form_quorum(_syncer_ts(3), 2.05)
    self.assertCountEqual(decision.participating_envelopes, [0, 1])
    np.testing.assert_array_equal(decision.weights, [1.0, 1.0, 0.0])
    self.assertEqual(decision.syncer_ts.vector_ts.vector, (0, 0, UNINITIALIZED_STEP, 0))
    # The straggler's envelope is merged by the next outer step together with the next minimum quorum.
    harness.send_steps(self.channel, 2, 1, 4)
    harness.send_steps(self.channel, 0, 1, 4, ts=ts0)
    harness.send_steps(self.channel, 1, 1, 4, ts=ts1)
    second = policy.try_form_quorum(decision.syncer_ts, 3.0)
    self.assertCountEqual(second.participating_envelopes, [0, 1, 2])
    self.assertEqual(second.syncer_ts.vector_ts.vector, (1, 1, 0, 1))

  def test_waits_without_deadline_below_minimum_quorum(self):
    policy = self._policy()
    harness.send_steps(self.channel, 0, 1, 4)
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 0.0), QuorumWait(deadline=None))
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 1e6), QuorumWait(deadline=None))

  def test_ignores_a_startup_handshake(self):
    policy = self._policy(min_ready=1, min_grace_window_seconds=0.0)
    for learner_id in range(3):
      ts = policy_lib.initial_learner_timestamp(3, learner_id, 4)
      self.channel.to_syncer[learner_id].put(Envelope(learner_id, INITIAL_STEP, ts))
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 0.0), QuorumWait(deadline=None))

  def test_offline_learner_is_excluded_from_quorum_and_awaited_count(self):
    policy = self._policy()
    for learner_id in range(3):
      harness.send_steps(self.channel, learner_id, 1, 4)
    policy.mark_learner_offline(2)
    # Learners 0 and 1 are every online learner: fire at once, ignoring learner 2's fresh envelope.
    decision = policy.try_form_quorum(_syncer_ts(3), 0.0)
    self.assertCountEqual(decision.participating_envelopes, [0, 1])
    self.assertEqual(decision.grace_wait_seconds, 0.0)
    policy.mark_learner_online(2)
    harness.send_steps(self.channel, 0, 2, 4)
    self.assertEqual(policy.try_form_quorum(decision.syncer_ts, 1.0), QuorumWait(deadline=1.05))
    self.assertCountEqual(policy.try_form_quorum(decision.syncer_ts, 1.05).participating_envelopes, [0, 2])

  def test_learner_going_offline_during_the_grace_window_ends_it(self):
    policy = self._policy(min_grace_window_seconds=100.0, max_grace_window_seconds=100.0)
    for learner_id in (0, 1):
      harness.send_steps(self.channel, learner_id, 1, 4)
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 0.0), QuorumWait(deadline=100.0))
    observed = self.channel.syncer_activity
    policy.mark_learner_offline(2)
    self.assertGreater(self.channel.syncer_activity, observed)  # A blocked syncer would wake up and re-poll.
    decision = policy.try_form_quorum(_syncer_ts(3), 0.0)
    self.assertCountEqual(decision.participating_envelopes, [0, 1])

  def test_zero_min_ready_waits_for_every_online_learner(self):
    policy = self._policy(min_ready=0)
    harness.send_steps(self.channel, 0, 1, 4)
    harness.send_steps(self.channel, 1, 1, 4)
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 0.0), QuorumWait(deadline=None))  # No grace: all K.
    policy.mark_learner_offline(2)  # Resolved per poll: the two online learners are now everyone.
    self.assertCountEqual(policy.try_form_quorum(_syncer_ts(3), 0.0).participating_envelopes, [0, 1])
    for learner_id in range(3):
      policy.mark_learner_offline(learner_id)
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 0.0), QuorumWait(deadline=None))

  def test_explicit_minimum_quorum_holds_when_too_few_learners_are_online(self):
    policy = self._policy(min_ready=3)
    for learner_id in (0, 1):
      harness.send_steps(self.channel, learner_id, 1, 4)
    policy.mark_learner_offline(2)
    self.assertEqual(policy.try_form_quorum(_syncer_ts(3), 0.0), QuorumWait(deadline=None))

  def test_merges_latest_envelope_and_frees_older_ones(self):
    policy = self._policy(min_ready=1, min_grace_window_seconds=0.0)
    harness.send_steps(self.channel, 0, 3, 4)
    decision = policy.try_form_quorum(_syncer_ts(3), 0.0)
    self.assertEqual(decision.participating_envelopes[0].order_key, 2)
    mailbox = self.channel.to_syncer[0]
    self.assertEqual([e.order_key for e in mailbox.peek_all_since(harness.ANY_KEY)], [2])  # Superseded: gone.
    mailbox.put(dataclasses.replace(decision.participating_envelopes[0], order_key=3))
    policy.release_consumed(decision)
    self.assertEqual([e.order_key for e in mailbox.peek_all_since(harness.ANY_KEY)], [3])  # Newer: kept.


class ParticipantResetTest(absltest.TestCase):
  """A participant reset racing a decision never raises the watermark of the reset mailbox again.

  The reset lands at a fixed point of the syncer's work (no threads): a quarantine takes the learner offline, i.e. into
  a new membership epoch, before it resets its mailboxes; then its recovered incarnation sends keys restarted below
  the ones the decision merged.
  """

  def setUp(self):
    super().setUp()
    self.channel = InterThreadChannel(num_learners=2)
    self.policy = MinimumReadySyncerPolicy(_config(num_learners=2, min_ready=1), self.channel)
    for learner in range(2):
      harness.send_steps(self.channel, learner, 3, 4)  # Keys 0 to 2: an outer step merges key 2.

  def _quarantine(self, learner):
    self.policy.mark_learner_offline(learner)
    self.channel.reset_participant(learner)

  def _assert_untouched_after_reset(self, learner):
    self.assertEqual(self.channel.to_syncer[learner].watermark, UNINITIALIZED_STEP)
    restarted = policy_lib.after_learner_step(policy_lib.startup_learner_timestamp(2, learner, 4), learner, 1.0)
    self.assertTrue(self.channel.to_syncer[learner].put(policy_lib.learner_envelope(learner, restarted)))  # Key 0.

  def test_a_reset_between_the_poll_and_its_decision(self):
    mailbox, reset = self.channel.to_syncer[1], []
    real_peek = mailbox.peek_latest

    def peek_then_reset():
      latest = real_peek()
      if not reset:  # Right after the poll peeked learner 1's envelope, before the decision moves its watermark.
        reset.append(1)
        self._quarantine(1)
      return latest

    with mock.patch.object(mailbox, "peek_latest", peek_then_reset):
      decision = self.policy.try_form_quorum(_syncer_ts(2), 0.0)
    self.assertCountEqual(decision.participating_envelopes, [0, 1])  # It merges what it peeked (the pull drops it).
    self.policy.release_consumed(decision)
    self.assertEqual(self.channel.to_syncer[0].watermark, 3)
    self._assert_untouched_after_reset(1)

  def test_a_reset_between_the_decision_and_its_release(self):
    decision = self.policy.try_form_quorum(_syncer_ts(2), 0.0)
    self.assertEqual([mailbox.watermark for mailbox in self.channel.to_syncer], [2, 2])
    self._quarantine(1)
    self.policy.release_consumed(decision)
    self.assertEqual(self.channel.to_syncer[0].watermark, 3)
    self._assert_untouched_after_reset(1)

  def test_a_reset_after_the_peek_with_the_learner_back_before_the_release(self):
    # The reset lands before the decision reads its membership epochs, so the decision records the new epoch; the
    # recovered learner is online again in that epoch when the pulled fragment is released.
    mailbox, reset = self.channel.to_syncer[1], []
    real_peek = mailbox.peek_latest

    def peek_then_reset():
      latest = real_peek()
      if not reset:
        reset.append(1)
        self._quarantine(1)
      return latest

    with mock.patch.object(mailbox, "peek_latest", peek_then_reset):
      decision = self.policy.try_form_quorum(_syncer_ts(2), 0.0)
    self.policy.mark_learner_online(1)
    self.policy.release_consumed(decision)
    self.assertEqual(self.channel.to_syncer[0].watermark, 3)
    self._assert_untouched_after_reset(1)


class InitLearnerTest(absltest.TestCase):
  """The seed of the outer state: the minimum quorum of handshakes, then the grace bound for lower ids (K = 3)."""

  def setUp(self):
    super().setUp()
    self.channel = SingleThreadChannel(num_learners=3)

  def _handshake(self, learner_id):
    ts = policy_lib.initial_learner_timestamp(3, learner_id, 4)
    self.channel.to_syncer[learner_id].put(Envelope(learner_id, INITIAL_STEP, ts))

  def test_waits_the_grace_bound_then_seeds_from_the_lowest_ready_learner(self):
    policy = MinimumReadySyncerPolicy(_config(min_ready=1, max_grace_window_seconds=0.5), self.channel)
    self.assertEqual(policy.try_select_init_learner(0.0), QuorumWait(deadline=None))
    self._handshake(2)
    self.assertEqual(policy.try_select_init_learner(1.0), QuorumWait(deadline=1.5))
    self._handshake(1)
    self.assertEqual(policy.try_select_init_learner(1.2), QuorumWait(deadline=1.5))
    decision = policy.try_select_init_learner(1.5)
    self.assertEqual((decision.seed_learner, sorted(decision.handshakes)), (1, [1, 2]))  # Learner 0 is too late.

  def test_seeds_at_once_when_the_lowest_online_learner_is_ready(self):
    policy = MinimumReadySyncerPolicy(_config(min_ready=1, max_grace_window_seconds=0.5), self.channel)
    self._handshake(1)
    policy.mark_learner_offline(0)  # Learner 1 is the lowest online learner: no later handshake can seed instead.
    decision = policy.try_select_init_learner(1.0)
    self.assertEqual((decision.seed_learner, sorted(decision.handshakes)), (1, [1]))
    policy.mark_learner_online(0)
    self.assertEqual(policy.try_select_init_learner(1.0), QuorumWait(deadline=1.5))  # Learner 0 might still seed.
    self._handshake(0)
    decision = policy.try_select_init_learner(1.0)
    self.assertEqual((decision.seed_learner, sorted(decision.handshakes)), (0, [0, 1]))

  def test_seeds_at_once_when_every_online_learner_is_ready(self):
    policy = MinimumReadySyncerPolicy(_config(min_ready=0, max_grace_window_seconds=0.5), self.channel)
    policy.mark_learner_offline(0)
    for learner_id in (0, 2):  # An offline learner's handshake does not count.
      self._handshake(learner_id)
    self.assertEqual(policy.try_select_init_learner(1.0), QuorumWait(deadline=None))
    self._handshake(1)
    decision = policy.try_select_init_learner(1.0)
    self.assertEqual((decision.seed_learner, sorted(decision.handshakes)), (1, [1, 2]))


class GraceWindowTest(parameterized.TestCase):
  """Eq. 3: the window is gamma * (tau * step_time - sync_time), clipped; observed through `QuorumWait.deadline`."""

  def _window(self, step_times, overlap_steps, sync_gap=0.0, **overrides):
    """The grace window after learner i stepped every `step_times[i]` s for a while (and learner K-1 never sent).

    Rounds are 10 s apart. In each, the minimum quorum (every learner but the last) opens a window, the syncer
    decides at its deadline, and polls again `sync_gap` s later, back from the outer step.
    """
    num_learners, period = len(step_times) + 1, 10.0
    channel = SingleThreadChannel(num_learners)
    cfg = _config(num_learners=num_learners, min_ready=len(step_times), overlap_steps=overlap_steps, **overrides)
    policy = MinimumReadySyncerPolicy(cfg, channel)
    syncer_ts, ts = _syncer_ts(num_learners), [None] * len(step_times)
    for round_index in range(7):
      now = round_index * period
      for learner_id, step_time in enumerate(step_times):
        ts[learner_id] = harness.send_steps(channel, learner_id, round(period / step_time), 4, ts=ts[learner_id])
      wait = policy.try_form_quorum(syncer_ts, now)
      if round_index == 6:
        return wait.deadline - now
      syncer_ts = policy.try_form_quorum(syncer_ts, wait.deadline).syncer_ts
      self.assertIsInstance(policy.try_form_quorum(syncer_ts, wait.deadline + sync_gap), QuorumWait)
    raise AssertionError("unreachable")

  def test_minimum_until_a_step_time_is_measured(self):
    channel = SingleThreadChannel(num_learners=2)
    policy = MinimumReadySyncerPolicy(_config(num_learners=2, min_ready=1), channel)
    harness.send_steps(channel, 0, 1, 4)
    self.assertEqual(policy.try_form_quorum(_syncer_ts(2), 0.0), QuorumWait(deadline=0.05))

  def test_spends_a_share_of_the_overlap_slack(self):
    self.assertAlmostEqual(self._window([1.0, 1.0], overlap_steps=2), 0.9 * 2 * 1.0)  # gamma * tau * step_time.
    self.assertAlmostEqual(self._window([0.5, 0.5], overlap_steps=2), 0.9 * 2 * 0.5)  # Faster steps, less slack.
    self.assertAlmostEqual(self._window([1.0, 1.0], overlap_steps=1), 0.9 * 1 * 1.0)  # Less overlap, less slack.

  def test_measured_outer_step_time_shrinks_the_window(self):
    self.assertAlmostEqual(self._window([1.0, 1.0], overlap_steps=2, sync_gap=0.5), 0.9 * (2 * 1.0 - 0.5))

  def test_window_is_clipped(self):
    self.assertAlmostEqual(self._window([1.0, 1.0], overlap_steps=10, max_grace_window_seconds=1.5), 1.5)
    self.assertAlmostEqual(self._window([1.0, 1.0], overlap_steps=0), 0.05)

  def test_median_step_time_ignores_a_single_slow_learner(self):
    self.assertAlmostEqual(self._window([1.0, 1.0, 4.0], overlap_steps=1), 0.9 * 1.0)

  def test_equal_speed_learners_fill_the_quorum(self):
    cfg = _config(num_learners=8, min_ready=1, num_fragments=24, overlap_steps=2, min_grace_window_seconds=0.005)
    _, _, stats = _run(cfg, horizon=100.0)
    self.assertGreater(stats["mean_quorum"], 7.0)  # Of 8; a window shrinking with the outer step interval gives ~1.
    self.assertLess(stats["decisions_per_step"], 1.2)


class WeightingTest(parameterized.TestCase):
  """Learner 0 runs with token_fraction 1.0, learner 1 with 0.5, the same number of steps."""

  @parameterized.named_parameters(
      ("uniform", WeightingMode.UNIFORM, [0.5, 0.5]),
      ("fragment_effective_tokens", WeightingMode.FRAGMENT_EFFECTIVE_TOKENS, [2 / 3, 1 / 3]),
      ("fragment_tokens_squared_per_step", WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP, [0.8, 0.2]),
  )
  def test_weights_match_analytical_values(self, mode, expected):
    channel = SingleThreadChannel(num_learners=3)
    policy = MinimumReadySyncerPolicy(_config(weighting_mode=mode), channel)
    harness.send_steps(channel, 0, 4, 4, token_fraction=1.0)
    harness.send_steps(channel, 1, 4, 4, token_fraction=0.5)
    self.assertIsInstance(policy.try_form_quorum(_syncer_ts(3), 0.0), QuorumWait)  # Learner 2's grace window.
    decision = policy.try_form_quorum(_syncer_ts(3), 1.0)
    self.assertEqual(decision.weights.dtype, np.float32)
    self.assertEqual(decision.weights[2], 0.0)  # Learner 2 is outside the quorum.
    np.testing.assert_allclose(decision.weights[:2] / np.sum(decision.weights), expected, rtol=1e-6)
    self.assertEqual((decision.fragment_id, decision.merged_tokens), (1, 6000.0))
    self.assertEqual(decision.syncer_ts.cumulative_syncer_tokens, 6000.0)  # Tokens processed: 4000 + 2000.

  @parameterized.parameters(WeightingMode.FRAGMENT_EFFECTIVE_TOKENS, WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP)
  def test_weights_use_the_counters_of_the_merged_fragment(self, mode):
    channel = SingleThreadChannel(num_learners=2)
    policy = MinimumReadySyncerPolicy(_config(num_learners=2, weighting_mode=mode), channel)
    for learner_id in range(2):
      ts = policy_lib.initial_learner_timestamp(2, learner_id, 4)
      for _ in range(4):
        ts = policy_lib.after_learner_step(ts, learner_id, 1000.0)
      # Learner 0 overwrote fragment 1 (merged by outer step 0) one step ago; learner 1 right after its last step.
      tokens, steps = list(ts.fragment_tokens), list(ts.fragment_steps)
      tokens[1], steps[1] = (1000.0, 1) if learner_id == 0 else (0.0, 0)
      ts = dataclasses.replace(ts, fragment_tokens=tuple(tokens), fragment_steps=tuple(steps))
      channel.to_syncer[learner_id].put(policy_lib.learner_envelope(learner_id, ts))
    decision = policy.try_form_quorum(_syncer_ts(2), 0.0)
    expected = {WeightingMode.FRAGMENT_EFFECTIVE_TOKENS: 1000.0, WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP: 1e6}
    np.testing.assert_array_equal(decision.weights, [expected[mode], 0.0])  # No work on it: weight 0, still merged.
    self.assertCountEqual(decision.participating_envelopes, [0, 1])


class BudgetTest(absltest.TestCase):

  def test_learners_stop_only_on_the_syncer_token_budget(self):
    target = 4 * 50 * harness.TOKENS_PER_STEP  # 50 steps' worth per learner.
    cfg = _config(num_learners=4, min_ready=1, budget=ContinuationBudget(CompletionMode.ISO_TOKENS, target))
    syncer, learners, _ = _run(cfg, horizon=1e6, step_times=[1.0, 1.0, 1.0, 2.0])
    final = syncer.ts
    self.assertTrue(all(learner.done for learner in learners))
    self.assertGreaterEqual(final.cumulative_syncer_tokens, target)
    self.assertLess(syncer.decisions[-2].syncer_ts.cumulative_syncer_tokens, target)  # Stopped at the first crossing.
    processed = harness.TOKENS_PER_STEP * sum(learner.step + 1 for learner in learners)
    self.assertLess(processed, 1.05 * target)  # Trained on the target, not a multiple of it.
    for learner in learners:
      self.assertEqual(learner.done_at_syncer_step, final.vector_ts.syncer_step)  # Each applied the final step.
    self.assertGreater(learners[0].step, 1.8 * learners[3].step)  # Fast learners kept training past an even share.

  def test_learner_steps_budget_trains_each_learner_for_config_steps(self):
    cfg = _config(
        num_learners=8, min_ready=1, num_fragments=24, budget=ContinuationBudget(CompletionMode.LEARNER_STEPS, 8 * 100)
    )
    _, learners, _ = _run(cfg, horizon=1e6)
    self.assertTrue(all(learner.done for learner in learners))
    for learner in learners:
      self.assertBetween(learner.step + 1, 100, 102)


class CatchUpTest(parameterized.TestCase):

  @parameterized.parameters((8, 1, 4), (4, 1, 2), (6, 1, 3))
  def test_learners_outpaced_by_the_syncer_catch_up_exactly_without_recovery(
      self, num_learners, min_ready, num_fragments
  ):
    # A fixed 5 ms window lets the syncer run an outer step per arrival: K outer steps per learner step, more than P.
    cfg = _config(
        num_learners=num_learners,
        min_ready=min_ready,
        num_fragments=num_fragments,
        min_grace_window_seconds=0.005,
        max_grace_window_seconds=0.005,
    )
    syncer, learners, stats = _run(cfg, horizon=60.0)
    self.assertGreater(stats["decisions_per_step"], num_fragments)  # So learners keep missing more than a cycle.
    self.assertEqual(stats["recoveries"], 0)
    self.assertEqual(stats["mismatches"], 0)  # Fragments equal a learner that applied every update, bit for bit.
    self.assertGreater(min(learner.step for learner in learners), 50)
    self.assertGreater(len(syncer.decisions), 50 * num_learners)

  @parameterized.parameters(1, 3, 4, 5, 11)  # Outer steps missed while paused (P = 4).
  def test_paused_learner_catches_up_to_its_peers(self, missed):
    channel = SingleThreadChannel(num_learners=3)
    cfg = _config(min_grace_window_seconds=0.0, max_grace_window_seconds=0.0)
    syncer = harness.Syncer(MinimumReadySyncerPolicy(cfg, channel), channel)
    learners = [harness.Learner(MinimumReadyLearnerPolicy(i, cfg, channel), channel, 4) for i in range(3)]

    def drive(active, num_outer_steps):
      target = len(syncer.decisions) + num_outer_steps
      while len(syncer.decisions) < target:
        for learner_id in active:
          learners[learner_id].iterate()
        syncer.poll(0.0)

    drive(range(3), 2)
    paused = learners[2]
    paused.absorb(paused.policy.recv_syncer_updates(paused.ts, paused.seen))
    drive((0, 1), missed)
    result = paused.policy.recv_syncer_updates(paused.ts, paused.seen)
    self.assertFalse(result.needs_peer_recovery)
    paused.absorb(result)
    healthy = learners[0]
    healthy.absorb(healthy.policy.recv_syncer_updates(healthy.ts, healthy.seen))
    self.assertEqual(paused.ts.vector_ts.syncer_step, syncer.ts.vector_ts.syncer_step)
    self.assertTrue(harness.fragments_equal(paused.fragments, healthy.fragments))
    self.assertTrue(
        harness.fragments_equal(paused.fragments, syncer.reference_fragments(4, syncer.ts.vector_ts.syncer_step))
    )
    self.assertEqual(len(result.updates_to_apply), min(missed, 4))  # Beyond a cycle, only the newest P.
    for envelope in result.updates_to_apply:
      self.assertEqual(paused.ts.fragment_tokens[envelope.timestamp.fragment_id], 0.0)  # Overwritten: counters reset.
    self.assertTrue(result.may_start_next_step)


class SnapshotBoundTest(parameterized.TestCase):

  @parameterized.product(
      shape=[(1, 0), (1, 2), (2, 1), (2, 4), (3, 5)], release_first=[True, False], step_times=[None, (1.0, 1.0, 3.0)]
  )
  def test_live_learner_messages_stay_within_the_snapshot_bound(self, shape, release_first, step_times):
    steps_between_syncs, overlap_steps = shape
    cfg = _config(steps_between_syncs=steps_between_syncs, overlap_steps=overlap_steps, min_ready=2)
    _, learners, stats = _run(cfg, horizon=150.0, step_times=list(step_times or [1.0] * 3), release_first=release_first)
    self.assertGreater(min(learner.step for learner in learners), 20)
    self.assertLessEqual(stats["max_live"], cfg.max_live_learner_messages)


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

  def test_select_next_quorum_fires_when_the_grace_window_expires(self):
    channel = InterThreadChannel(num_learners=3, clock_fn=harness.SteppingClock(step=0.01))
    for learner_id in (0, 1):
      harness.send_steps(channel, learner_id, 1, 4)
    start = time.monotonic()
    decision = MinimumReadySyncerPolicy(_config(), channel).select_next_quorum(_syncer_ts(3))
    self.assertLess(time.monotonic() - start, 5.0)
    self.assertCountEqual(decision.participating_envelopes, [0, 1])
    self.assertGreaterEqual(decision.grace_wait_seconds, 0.05)

  def test_select_next_quorum_wakes_on_a_put(self):
    channel = InterThreadChannel(num_learners=2)
    policy = MinimumReadySyncerPolicy(_config(num_learners=2), channel)
    harness.send_steps(channel, 0, 1, 4)
    thread, outcome = self._run_in_thread(lambda: policy.select_next_quorum(_syncer_ts(2)))
    thread.join(0.05)
    self.assertTrue(thread.is_alive())  # Waits for the minimum quorum (2 of 2) without a deadline.
    harness.send_steps(channel, 1, 1, 4)
    self.assertCountEqual(self._join(thread, outcome).participating_envelopes, [0, 1])

  def test_learner_going_offline_wakes_select_next_quorum(self):
    channel = InterThreadChannel(num_learners=3)
    policy = MinimumReadySyncerPolicy(_config(min_grace_window_seconds=60.0, max_grace_window_seconds=60.0), channel)
    for learner_id in (0, 1):
      harness.send_steps(channel, learner_id, 1, 4)
    thread, outcome = self._run_in_thread(lambda: policy.select_next_quorum(_syncer_ts(3)))
    thread.join(0.05)
    self.assertTrue(thread.is_alive())  # In a 60 s grace window for learner 2.
    policy.mark_learner_offline(2)
    self.assertCountEqual(self._join(thread, outcome).participating_envelopes, [0, 1])

  def test_wait_for_overlap_bound_resumes_when_the_syncer_merges(self):
    channel = InterThreadChannel(num_learners=2)
    cfg = _config(num_learners=2, min_ready=1, min_grace_window_seconds=0.0)  # A learner may lead by 2 steps.
    learner = MinimumReadyLearnerPolicy(0, cfg, channel)
    ts = policy_lib.initial_learner_timestamp(2, 0, 4)
    for _ in range(2):
      ts = policy_lib.after_learner_step(ts, 0, 1.0)  # Ran steps 0 and 1; none merged: step 2 would lead by 3.
    self.assertFalse(learner.recv_syncer_updates(ts, INITIAL_STEP).may_start_next_step)
    thread, outcome = self._run_in_thread(lambda: learner.wait_for_overlap_bound(ts, INITIAL_STEP))
    thread.join(0.05)
    self.assertTrue(thread.is_alive())
    harness.send_steps(channel, 0, 1, 4)  # The syncer merges learner 0's step 0 into outer step 0.
    harness.Syncer(MinimumReadySyncerPolicy(cfg, channel), channel).poll(0.0)
    result = self._join(thread, outcome)
    self.assertEqual([e.order_key for e in result.updates_to_apply], [0])
    self.assertEqual(result.syncer_seen_learner_step, 0)
    self.assertTrue(result.may_start_next_step)


if __name__ == "__main__":
  absltest.main()
