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

"""Unit tests for the Decoupled DiLoCo virtual-time goodput simulator, which drives the production policies."""

import dataclasses
import json
import os
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from maxtext.trainers.diloco.decoupled import simulator
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, WeightingMode
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingConfig
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp
from tests.utils import diloco_policy_test_utils as harness

_POD = 8192  # Chips per TPU7x pod.
_HOUR = 3600.0
_DAY = 86400.0


def _policy(num_learners, steps_between_syncs, overlap_steps, num_fragments, max_grace_seconds, min_grace_seconds=0.0):
  """The quorum policy with the paper's minimum quorum of 1 (§5.1) and tokens^2 / steps weights (§3.2).

  Step counts are inner steps. gamma < 1 is not given in the paper; 0.4 keeps a one-step slack's window (0.8 steps)
  from ending exactly when the next step's envelopes arrive.
  """
  return MinimumReadyConfig(
      num_learners=num_learners,
      min_ready_learners=1,
      num_fragments=num_fragments,
      steps_between_syncs=steps_between_syncs,
      overlap_steps=overlap_steps,
      weighting_mode=WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP,
      budget=ContinuationBudget(CompletionMode.SYNCER_STEPS, 10**9),
      min_grace_window_seconds=min_grace_seconds,
      max_grace_window_seconds=max_grace_seconds,
      grace_slack_fraction=0.4,
      ema_alpha=0.3,
  )


def _paper_policy(num_learners):
  """§5.1: P = H = 24 (one fragment sent per inner step), tau = 2, a grace window of at most one (1 s) step."""
  return _policy(num_learners, steps_between_syncs=1, overlap_steps=2, num_fragments=24, max_grace_seconds=1.0)


def _coarse_policy(num_learners, inner_steps):
  """A send and a policy step of overlap every `inner_steps` (1 s) inner steps, for policy steps that long.

  The 1 s floor on the grace window lets learners that send together join one outer step before step times are
  measured.
  """
  return _policy(num_learners, inner_steps, inner_steps, 4, max_grace_seconds=float(inner_steps), min_grace_seconds=1.0)


def _fault_free(num_pods, inner_steps_per_policy_step, duration_seconds, **overrides):
  return simulator.SimulatorConfig(
      total_chips=num_pods * _POD,
      interruptions_per_pod_per_day=0.0,
      inner_steps_per_policy_step=inner_steps_per_policy_step,
      duration_seconds=duration_seconds,
      **overrides,
  )


class ZeroJaxPurityTest(absltest.TestCase):

  def test_module_imports_without_jax(self):
    harness.assert_imports_without_jax(self, ["simulator"])

  def test_source_has_no_jax_import_or_sleep(self):
    harness.assert_source_has_no_jax_import_or_sleep(self, "simulator")


class ConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("partial_pod", {"total_chips": 1000}, "multiple of chips_per_pod"),
      ("negative_rate", {"interruptions_per_pod_per_day": -1.0}, "non-negative"),
      ("zero_repair_scale", {"repair_scale_seconds": 0.0}, "non-negative"),
      ("speedup", {"learner_slowdowns": (1.0, 0.5)}, "slowdown must be finite and >= 1"),
      ("nan_slowdown", {"learner_slowdowns": (1.0, float("nan"))}, "slowdown must be finite and >= 1"),
      ("outage_without_duration", {"outages": (simulator.PodOutage(0, 1, 10.0, 0.0),)}, "duration_seconds > 0"),
      ("outage_past_the_last_pod", {"outages": (simulator.PodOutage(1, 2, 0.0, 1.0),)}, "within the cluster's 2 pods"),
  )
  def test_rejects_invalid_settings(self, overrides, regex):
    with self.assertRaisesRegex(ValueError, regex):
      simulator.SimulatorConfig(**{"total_chips": 2 * _POD, "interruptions_per_pod_per_day": 1.0, **overrides})

  @parameterized.named_parameters(
      ("uneven_pods", {"total_chips": 3 * _POD}, "split evenly"),
      ("slowdowns_for_other_learners", {"learner_slowdowns": (1.0,)}, "one entry per learner"),
      ("policy_step_not_dividing_the_overlap", {"inner_steps_per_policy_step": 3}, "must divide the policy's step"),
  )
  def test_rejects_settings_that_do_not_fit_the_policy(self, overrides, regex):
    cfg = simulator.SimulatorConfig(**{"total_chips": 2 * _POD, "interruptions_per_pod_per_day": 0.0, **overrides})
    with self.assertRaisesRegex(ValueError, regex):
      simulator.simulate(cfg, _paper_policy(2))

  def test_mean_telemetry_of_a_run_without_outer_steps_raises(self):
    result = simulator.simulate(_fault_free(2, 10, duration_seconds=5.0), _coarse_policy(2, 10))
    self.assertEmpty(result.telemetry)
    with self.assertRaisesRegex(ValueError, "No outer step ran"):
      _ = result.mean_quorum_ratio


class GoodputCalibrationTest(parameterized.TestCase):
  """The TPU7x headroom table (8192-chip pods, 2.3 min elastic downsize and upsize): goodput % for 1, 2, 4, 8 learners.

  The paper's model (§3.3) makes learners independent under a minimum quorum of 1, so goodput depends only on each
  learner's pods and interruption rate. It reproduces the elastic 1L column (`exp(-rate * (downsize + upsize))`) within
  1.5 points and the table within 5: the 1M-chip 4L and 8L entries (84%, 89%) are 3-5 points below it, although their
  learners match the 512K-chip 2L and 4L ones (87%, 92%) pod for pod, so the table carries a K-dependent penalty the
  paper does not describe.
  """

  @parameterized.named_parameters(
      ("512k_chips_1_33_per_pod_day", 524_288, 1.33, (76.0, 87.0, 92.0, 97.0)),
      ("1m_chips_1_33_per_pod_day", 1_048_576, 1.33, (58.0, 76.0, 84.0, 89.0)),
      ("256k_chips_7_6_per_pod_day", 262_144, 7.6, (45.0, 65.0, 80.0, 88.0)),
  )
  def test_goodput_grows_with_learners_within_tolerance_of_the_table(self, total_chips, rate, table):
    # 5-minute policy steps, so a send and a policy step of overlap every 300 inner steps rather than §5.1's settings
    # (which take ~3x the time here). With a minimum quorum of 1 and instant outer steps no learner ever waits, so
    # goodput does not depend on them. The mean over 3 seeds of 4 days each has ~0.6 points of seed noise.
    goodput = []
    for k in (1, 2, 4, 8):
      policy_cfg = _coarse_policy(k, 300)
      results = []
      for seed in range(3):
        cfg = simulator.SimulatorConfig(
            total_chips=total_chips,
            interruptions_per_pod_per_day=rate,
            inner_steps_per_policy_step=300,
            duration_seconds=4 * _DAY,
            seed=seed,
        )
        results.append(simulator.simulate(cfg, policy_cfg))
      self.assertGreater(min(r.num_interruptions for r in results), 300)
      self.assertTrue(all(r.all_learners_lost_at is None for r in results))
      goodput.append(100.0 * float(np.mean([r.token_goodput for r in results])))
    self.assertTrue(all(a < b for a, b in zip(goodput, goodput[1:])), goodput)
    np.testing.assert_allclose(goodput, table, atol=5.0)


class StragglerTest(absltest.TestCase):

  def test_grace_window_and_catch_up_absorb_a_2x_straggler_without_stalling(self):
    cfg = _fault_free(num_pods=4, inner_steps_per_policy_step=1, duration_seconds=600.0, learner_slowdowns=(1, 1, 1, 2))
    result = simulator.simulate(cfg, _paper_policy(4))
    self.assertEqual(result.learner_steps, (600, 600, 600, 300))
    self.assertEqual(result.learner_blocked_seconds, (0.0,) * 4)  # Nobody ever waited for the syncer or a peer.
    self.assertGreater(len(result.tape), 600)  # More than one outer step per fast step: the quorum never stalled.
    self.assertEqual(sum(3 in r["participants"] for r in result.tape), 300)  # Every one of its sends is merged.
    steady = result.tape[3:]  # Once step times are measured, the window is gamma * (tau * step time) = 0.8 s.
    with_straggler = [r for r in steady if 3 in r["participants"]]
    without = [r for r in steady if 3 not in r["participants"]]
    # Its arrival completes the quorum at once; without it, an outer step waits out the window and fires with the rest.
    self.assertTrue(all(len(r["participants"]) == 4 and r["grace_wait_seconds"] == 0.0 for r in with_straggler))
    self.assertTrue(all(r["participants"] == [0, 1, 2] for r in without))
    np.testing.assert_allclose([r["grace_wait_seconds"] for r in without], 0.8, atol=1e-9)
    self.assertLen(with_straggler, 299)
    self.assertGreater(len(without), 290)
    self.assertGreaterEqual(result.max_updates_applied_at_once, 2)  # It applies the updates it missed in one go,
    self.assertEqual(result.peer_recoveries, 0)  # without a recovery,
    self.assertEqual(max(t.max_fragment_staleness_steps for t in result.telemetry), 0)  # nor a stale fragment.
    self.assertAlmostEqual(result.token_goodput, 3.5 / 4.0, places=9)  # The straggler does half its share.
    # Each merged envelope is released once pulled, so no learner ever stages more than the one it just sent.
    self.assertEqual(result.max_live_learner_messages, 1)

  def test_policy_step_size_does_not_change_throttling_by_slow_outer_steps(self):
    # An outer step takes 25 s while sends and overlap span 10 s, so learners wait on the overlap bound every cycle,
    # whether a policy step is 1 or 10 inner steps.
    results = [
        simulator.simulate(_fault_free(2, n, duration_seconds=_HOUR, outer_step_seconds=25.0), _coarse_policy(2, 10))
        for n in (1, 10)
    ]
    fine, coarse = results
    self.assertGreater(min(fine.learner_blocked_seconds), 0.5 * _HOUR)
    self.assertEqual(fine.learner_blocked_seconds, coarse.learner_blocked_seconds)
    self.assertEqual(fine.learner_steps, tuple(10 * steps for steps in coarse.learner_steps))
    self.assertAlmostEqual(fine.token_goodput, coarse.token_goodput, places=9)
    self.assertAlmostEqual(fine.token_goodput, 10.0 / 25.0, delta=0.01)  # One send per delivered outer step.


class ElasticTest(parameterized.TestCase):

  @parameterized.parameters(
      ((simulator.PodOutage(0, 1, _HOUR, 2 * _HOUR),),),
      # Adjacent outages of a pod merge into one: its return due at 2 h has not happened when the second one starts.
      ((simulator.PodOutage(0, 1, _HOUR, _HOUR), simulator.PodOutage(0, 1, 2 * _HOUR, _HOUR)),),
  )
  def test_learner_steps_on_a_smaller_batch_while_a_pod_is_out(self, outages):
    # Learner 0 loses one of its 2 pods for 2 hours: a downsize, 2 hours at half its batch, and an upsize.
    cfg = _fault_free(num_pods=4, inner_steps_per_policy_step=60, duration_seconds=6 * _HOUR, outages=outages)
    result = simulator.simulate(cfg, _coarse_policy(2, 60))
    reconfig = cfg.elastic_reconfig_seconds
    lost = 2 * reconfig + (2 * _HOUR - reconfig) / 2  # In seconds of learner 0's full-batch compute.
    self.assertAlmostEqual(result.token_goodput, 1.0 - lost / (2 * cfg.duration_seconds), places=9)
    self.assertEqual(result.peer_recoveries, 0)
    self.assertEqual(result.learner_steps[1], 360)  # The other learner never noticed.
    # The tape records the token fraction of learner 0's steps whenever it changes: half a batch from the downsize (at a
    # step boundary), one step mixing half and full batches around the upsize, then full. Learner 1's never change.
    events = [e for r in result.tape for e in r["learner_events"] if e["kind"] == "tokens"]
    self.assertEqual({e["learner"] for e in events}, {0})
    fraction_changes = [e["token_fraction"] for e in events]
    self.assertEqual((len(fraction_changes), fraction_changes[0], fraction_changes[-1]), (3, 0.5, 1.0))
    fractions = dict.fromkeys(range(result.learner_steps[0]), 1.0)
    for event in events:
      fractions.update(dict.fromkeys(range(event["learner_step"], result.learner_steps[0]), event["token_fraction"]))
    merged = result.tape[-1]["syncer_ts"]
    full_step_tokens = cfg.tokens_per_inner_step / 2 * 60
    replayed_tokens = full_step_tokens * sum(fractions[k] for k in range(merged["vector_ts"]["vector"][0] + 1))
    self.assertAlmostEqual(replayed_tokens / merged["total_tokens"][0], 1.0, places=9)


class PeerRecoveryTest(parameterized.TestCase):

  def test_learner_out_for_many_sync_cycles_recovers_from_a_peer_and_rejoins(self):
    # Learner 1 (one pod) drops 20 s before a step ends. Its peers apply an outer step at the end of the step it is
    # delivered in (20 s after it is decided at the start), so when it rejoins 13 s into a step they have applied every
    # delivered outer step: no buffered update tells it which of its steps the syncer merged, only `rejoin_from_peer`.
    start, outage = 2 * _HOUR - 20.0, 3 * _HOUR
    cfg = _fault_free(
        num_pods=4,
        inner_steps_per_policy_step=60,
        duration_seconds=8 * _HOUR,
        outer_step_seconds=20.0,
        outages=(simulator.PodOutage(1, 1, start, outage),),
    )
    result = simulator.simulate(cfg, _coarse_policy(4, 60))
    # Back after the outage, one restart (reconfiguration) and one peer recovery.
    self.assertEqual(result.recovery_seconds, (outage + cfg.elastic_reconfig_seconds + cfg.peer_recovery_seconds,))
    rejoined = start + result.recovery_seconds[0]
    self.assertEqual(rejoined % 60.0, 13.0)
    during = [r for r in result.tape if start < r["wall_clock_seconds"] < rejoined]
    after = [r for r in result.tape if r["wall_clock_seconds"] >= rejoined]
    self.assertGreater(len(during), outage / 60.0)  # The others kept syncing, without it.
    self.assertFalse(any(1 in r["participants"] for r in during))
    self.assertGreater(sum(1 in r["participants"] for r in after), 0.9 * len(after))
    merged_steps = [r["syncer_ts"]["vector_ts"]["vector"][1] for r in result.tape]
    self.assertEqual(merged_steps, sorted(merged_steps))  # Its clock continued from what was merged before.
    self.assertGreater(merged_steps[-1], merged_steps[len(result.tape) - len(after) - 1])
    # The tape records the loss and the rejoin from a peer, with the newest outer step decided by then.
    offline, online = [e for r in result.tape for e in r["learner_events"] if e["learner"] == 1 and e["kind"] != "apply"]
    self.assertEqual((offline["kind"], online["kind"]), ("offline", "online"))
    self.assertEqual(offline["learner_step"], start // 60.0 - 1)  # Its last completed (0-based) policy step.
    self.assertNotEqual(online["donor"], 1)
    rejoin_record = next(r for r in result.tape if online in r["learner_events"])
    self.assertEqual(online["merged_syncer_step"], rejoin_record["syncer_ts"]["vector_ts"]["vector"][-1] - 1)
    self.assertEqual(max(result.learner_blocked_seconds), 0.0)  # It resumed at once, and nobody waited for it.
    self.assertEqual(max(t.max_fragment_staleness_steps for t in result.telemetry if t.wall_clock_seconds >= rejoined), 0)
    # Lost: its downtime, and the 40 s of its step under way when it dropped (its previous step was merged).
    lost = result.recovery_seconds[0] + 40.0
    self.assertAlmostEqual(result.token_goodput, 1.0 - lost / (4 * cfg.duration_seconds), places=9)
    self.assertIsNone(result.all_learners_lost_at)

  def test_recovery_waits_for_a_peer_that_applied_what_its_mailbox_lost(self):
    # Learner 0 is reconfiguring (so it applies nothing) when learner 2 drops: only learner 1 has applied the outer
    # steps cleared from learner 2's mailbox, so it is the donor, and the one recovery takes 1 + 138 + 15 s.
    t0 = 2 * _HOUR + 7.0
    outages = (simulator.PodOutage(0, 1, t0 - 10.0, 110.0), simulator.PodOutage(4, 2, t0, 1.0))
    cfg = _fault_free(num_pods=6, inner_steps_per_policy_step=60, duration_seconds=4 * _HOUR, outages=outages)
    result = simulator.simulate(cfg, _coarse_policy(3, 60))
    self.assertEqual(result.recovery_seconds, (154.0,))

  def test_recovery_waits_until_the_only_peer_applied_what_its_mailbox_lost(self):
    # Learner 0 loses a pod 10 s before learner 1 drops at t0, so it reconfigures until t0 + 238 (its pod returns at
    # t0 + 100) without applying the outer step cleared from learner 1's mailbox. It applies it when its interrupted
    # step ends 3 s later; only then does the 15 s copy start (a copy of its stale state could not catch up).
    t0 = 2 * _HOUR + 7.0
    outages = (simulator.PodOutage(0, 1, t0 - 10.0, 110.0), simulator.PodOutage(2, 2, t0, 1.0))
    cfg = _fault_free(num_pods=4, inner_steps_per_policy_step=60, duration_seconds=4 * _HOUR, outages=outages)
    result = simulator.simulate(cfg, _coarse_policy(2, 60))
    self.assertEqual(result.recovery_seconds, (238.0 + 3.0 + 15.0,))

  @parameterized.named_parameters(
      ("merged_outages", (simulator.PodOutage(1, 1, _HOUR, _HOUR), simulator.PodOutage(1, 1, 2 * _HOUR, 1800.0))),
      ("one_outage", (simulator.PodOutage(1, 1, _HOUR, 1.5 * _HOUR),)),
  )
  def test_learner_on_one_pod_recovers_once_from_adjacent_outages(self, outages):
    cfg = _fault_free(num_pods=2, inner_steps_per_policy_step=60, duration_seconds=6 * _HOUR, outages=outages)
    result = simulator.simulate(cfg, _coarse_policy(2, 60))
    self.assertEqual(result.recovery_seconds, (1.5 * _HOUR + cfg.elastic_reconfig_seconds + cfg.peer_recovery_seconds,))
    lost = result.recovery_seconds[0] + 60.0  # Its downtime, and the step that was about to end when it dropped.
    self.assertAlmostEqual(result.token_goodput, 1.0 - lost / (2 * cfg.duration_seconds), places=9)

  def test_losing_every_learner_is_reported(self):
    # Both learners drop at 1 h; their pods return 10 min later, but no peer holds state to recover from.
    cfg = _fault_free(
        num_pods=2,
        inner_steps_per_policy_step=60,
        duration_seconds=6 * _HOUR,
        outages=(simulator.PodOutage(0, 2, _HOUR, 600.0),),
    )
    result = simulator.simulate(cfg, _coarse_policy(2, 60))
    self.assertEqual(result.all_learners_lost_at, _HOUR)
    self.assertEqual(result.recovery_seconds, ())
    self.assertAlmostEqual(result.token_goodput, (_HOUR - 60.0) / cfg.duration_seconds, places=9)


class TokenFractionTest(parameterized.TestCase):
  """Learners permanently on smaller batches (HETEROGENEOUS_TOKEN_FRACTION) at the same step time."""

  _FRACTIONS = (1.0, 0.5, 0.25)
  _TOKENS = 1000.0  # Per learner step at full batch.

  def _run(self, fractions, weighting_mode=WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP, budget=None):
    """Three learners at nominal speed for 200 one-second steps; every outer step waits for all three (quorum 0)."""
    policy_cfg = dataclasses.replace(
        _policy(3, steps_between_syncs=1, overlap_steps=2, num_fragments=4, max_grace_seconds=1.0),
        min_ready_learners=0,
        weighting_mode=weighting_mode,
        budget=budget or ContinuationBudget(CompletionMode.SYNCER_STEPS, 10**9),
    )
    cfg = _fault_free(
        num_pods=3,
        inner_steps_per_policy_step=1,
        duration_seconds=200.0,
        tokens_per_inner_step=3 * self._TOKENS,
        learner_token_fractions=fractions,
    )
    return simulator.simulate(cfg, policy_cfg)

  @parameterized.named_parameters(
      ("effective_tokens", WeightingMode.FRAGMENT_EFFECTIVE_TOKENS, 1),
      ("tokens_squared_per_step", WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP, 2),
  )
  def test_weights_and_goodput_follow_the_token_fractions(self, weighting_mode, power):
    result = self._run(self._FRACTIONS, weighting_mode)
    self.assertLen(result.tape, 200)
    for record in result.tape:
      self.assertEqual(record["participants"], [0, 1, 2])
      # Every learner trained the fragment for the same c steps since it last received it, so its weight is
      # (f * tokens * c)^power / c^(power - 1) = f^power * tokens^power * c.
      weights = np.array(record["weights"])
      steps = weights[0] / self._TOKENS**power
      self.assertIn(steps, range(1, 5))
      np.testing.assert_array_equal(weights, np.power(self._FRACTIONS, power) * self._TOKENS**power * steps)
      self.assertEqual(record["merged_tokens"], sum(self._FRACTIONS) * self._TOKENS * steps)
    self.assertAlmostEqual(result.token_goodput, sum(self._FRACTIONS) / 3, places=12)
    # Static fractions are in the tape's header; no step deviates from them.
    self.assertEqual(result.tape_header["token_fractions"], list(self._FRACTIONS))
    self.assertFalse(any(e["kind"] == "tokens" for r in result.tape for e in r["learner_events"]))

  def test_iso_tokens_budget_runs_longer_on_smaller_batches(self):
    # 175 full-batch learner steps of tokens: 100 steps of each learner at fractions summing to 1.75, against 58.3 (so
    # 59) at full batches. With instant outer steps the budget completes when the step that reaches it ends.
    target = 175 * self._TOKENS
    budget = ContinuationBudget(CompletionMode.ISO_TOKENS, target)
    smaller = self._run(self._FRACTIONS, budget=budget)
    full = self._run((), budget=budget)
    self.assertEqual((smaller.end_seconds, full.end_seconds), (100.0, 59.0))
    self.assertEqual(smaller.telemetry[-1].cumulative_syncer_tokens, target)
    self.assertEqual(smaller.learner_steps, (100, 100, 100))

  @parameterized.named_parameters(("zero", 0.0), ("above_one", 1.5), ("nan", float("nan")))
  def test_rejects_a_fraction_outside_zero_one(self, fraction):
    with self.assertRaisesRegex(ValueError, r"token fraction must be in \(0, 1\]"):
      simulator.SimulatorConfig(
          total_chips=2 * _POD, interruptions_per_pod_per_day=0.0, learner_token_fractions=(1, fraction)
      )

  def test_rejects_fractions_for_other_learners(self):
    with self.assertRaisesRegex(ValueError, "learner_token_fractions must have one entry per learner"):
      self._run((1.0, 0.5))


class LockstepTest(absltest.TestCase):

  def test_streaming_policy_merges_every_learner_until_its_budget(self):
    policy_cfg = StreamingConfig(
        num_learners=3, num_fragments=3, steps_between_syncs=10, overlap_steps=10, num_inner_steps=600
    )
    result = simulator.simulate(
        _fault_free(num_pods=3, inner_steps_per_policy_step=10, duration_seconds=_DAY), policy_cfg
    )
    self.assertEqual(result.end_seconds, 600.0)  # Its budget of 60 outer steps ends the run.
    self.assertLen(result.tape, 60)
    self.assertTrue(all(r["participants"] == [0, 1, 2] and r["weights"] == [1.0, 1.0, 1.0] for r in result.tape))
    self.assertAlmostEqual(result.token_goodput, 1.0, places=12)


class TapeTest(parameterized.TestCase):

  def _run(self, seed):
    cfg = simulator.SimulatorConfig(
        total_chips=262_144,
        interruptions_per_pod_per_day=7.6,
        inner_steps_per_policy_step=120,
        duration_seconds=12 * _HOUR,
        seed=seed,
    )
    return simulator.simulate(cfg, _coarse_policy(4, 120))

  def test_same_seed_gives_the_same_run_and_the_tape_round_trips_losslessly(self):
    result = self._run(seed=7)
    self.assertEqual(result, self._run(seed=7))
    other = self._run(seed=8)
    self.assertNotEqual(result.tape, other.tape)
    self.assertGreater(result.num_interruptions, 0)
    self.assertLess(result.mean_quorum_ratio, 1.0)  # Interruptions left learners out of some outer steps.
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "tape.jsonl")
      simulator.save_tape_jsonl(result.tape_header, result.tape, path)
      header, loaded = simulator.load_tape_jsonl(path)
    self.assertEqual(loaded, list(result.tape))
    self.assertEqual(
        header,
        {
            "version": simulator.TAPE_VERSION,
            "num_learners": 4,
            "num_fragments": 4,
            "steps_between_syncs": 120,  # Inner steps, like the policy config.
            "overlap_steps": 120,
            "inner_steps_per_policy_step": 120,
            "token_fractions": [1.0] * 4,
            "seed": 7,
        },
    )
    for record, telemetry in zip(loaded, result.telemetry):
      ts = CompositeTimestamp.from_dict(record["syncer_ts"])
      self.assertEqual(ts.to_dict(), record["syncer_ts"])
      self.assertEqual((ts.vector_ts.syncer_step, ts.fragment_id), (telemetry.syncer_step, telemetry.fragment_id))
      self.assertEqual(ts.cumulative_syncer_tokens, telemetry.cumulative_syncer_tokens)
      self.assertEqual(record["participants"], sorted(telemetry.fragment_staleness_steps))
      self.assertEqual(list(np.float32(record["weights"])), record["weights"])  # float32 weights survive JSON.

  @parameterized.named_parameters(
      ("records_without_header", [{"syncer_ts": {}, "participants": [0]}], "no header line"),
      ("other_version", [{"version": 99}], "Unsupported tape version 99"),
  )
  def test_load_rejects_a_tape_of_another_version(self, lines, regex):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "tape.jsonl")
      with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(line) + "\n" for line in lines)
      with self.assertRaisesRegex(ValueError, regex):
        simulator.load_tape_jsonl(path)


if __name__ == "__main__":
  absltest.main()
