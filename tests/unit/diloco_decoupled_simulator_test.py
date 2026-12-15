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


def _policy(num_learners, policy_step_seconds, overlap_steps=1):
  """The paper's quorum settings (§5.1): a minimum quorum of 1 and a grace window of up to one step.

  The 1 s floor lets learners that send at the same time join one outer step before step times are measured.
  """
  return MinimumReadyConfig(
      num_learners=num_learners,
      min_ready_learners=1,
      num_fragments=4,
      steps_between_syncs=1,
      overlap_steps=overlap_steps,
      weighting_mode=WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP,
      budget=ContinuationBudget(CompletionMode.SYNCER_STEPS, 10**9),
      min_grace_window_seconds=1.0,
      max_grace_window_seconds=policy_step_seconds,
      grace_slack_fraction=0.5,
      ema_alpha=0.3,
  )


def _fault_free(num_pods, policy_step_seconds, duration_seconds, **overrides):
  return simulator.SimulatorConfig(
      total_chips=num_pods * _POD,
      interruptions_per_pod_per_day=0.0,
      inner_steps_per_policy_step=int(policy_step_seconds),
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
      ("speedup", {"learner_slowdowns": (1.0, 0.5)}, "slowdown must be >= 1"),
      ("outage_without_duration", {"outages": (simulator.PodOutage(0, 1, 10.0, 0.0),)}, "duration_seconds > 0"),
      ("outage_past_the_last_pod", {"outages": (simulator.PodOutage(1, 2, 0.0, 1.0),)}, "within the cluster's 2 pods"),
  )
  def test_rejects_invalid_settings(self, overrides, regex):
    with self.assertRaisesRegex(ValueError, regex):
      simulator.SimulatorConfig(**{"total_chips": 2 * _POD, "interruptions_per_pod_per_day": 1.0, **overrides})

  @parameterized.named_parameters(
      ("uneven_pods", {"total_chips": 3 * _POD}, "split evenly"),
      ("slowdowns_for_other_learners", {"learner_slowdowns": (1.0,)}, "one entry per learner"),
  )
  def test_rejects_settings_that_do_not_fit_the_learners(self, overrides, regex):
    cfg = simulator.SimulatorConfig(**{"total_chips": 2 * _POD, "interruptions_per_pod_per_day": 0.0, **overrides})
    with self.assertRaisesRegex(ValueError, regex):
      simulator.simulate(cfg, _policy(2, 1.0))


class GoodputCalibrationTest(parameterized.TestCase):
  """The TPU7x headroom table (8192-chip pods, 2.3 min elastic downsize and upsize): goodput % for 1, 2, 4, 8 learners.

  The paper's model (§3.3) makes learners independent under a minimum quorum of 1, so goodput depends only on each
  learner's pods and interruption rate. It reproduces the elastic 1L column (`exp(-rate * (downsize + upsize))`) within
  about a point and the table within 5 points: the 1M-chip 4L and 8L entries (84%, 89%) are 3-5 points below it,
  although their learners match the 512K-chip 2L and 4L ones (87%, 92%) pod for pod, so the table carries a
  K-dependent penalty the paper does not describe.
  """

  @parameterized.named_parameters(
      ("512k_chips_1_33_per_pod_day", 524_288, 1.33, (76.0, 87.0, 92.0, 97.0)),
      ("1m_chips_1_33_per_pod_day", 1_048_576, 1.33, (58.0, 76.0, 84.0, 89.0)),
      ("256k_chips_7_6_per_pod_day", 262_144, 7.6, (45.0, 65.0, 80.0, 88.0)),
  )
  def test_goodput_grows_with_learners_within_tolerance_of_the_table(self, total_chips, rate, table):
    # 5-minute policy steps over 4 days: goodput moves < 0.3 points from 30 s steps, and seed noise is ~1 point.
    cfg = simulator.SimulatorConfig(
        total_chips=total_chips,
        interruptions_per_pod_per_day=rate,
        inner_steps_per_policy_step=300,
        duration_seconds=4 * _DAY,
    )
    results = [simulator.simulate(cfg, _policy(k, policy_step_seconds=300.0)) for k in (1, 2, 4, 8)]
    goodput = [100.0 * r.token_goodput for r in results]
    self.assertLen({r.num_interruptions for r in results}, 1)  # The same failures for every K.
    self.assertGreater(results[0].num_interruptions, 200)
    self.assertTrue(all(a < b for a, b in zip(goodput, goodput[1:])), goodput)
    np.testing.assert_allclose(goodput, table, atol=5.0)


class StragglerTest(absltest.TestCase):

  def test_grace_window_and_catch_up_absorb_a_2x_straggler_without_stalling(self):
    cfg = _fault_free(
        num_pods=4, policy_step_seconds=10.0, duration_seconds=_HOUR, learner_slowdowns=(1.0, 1.0, 1.0, 2.0)
    )
    result = simulator.simulate(cfg, _policy(4, policy_step_seconds=10.0))
    self.assertEqual(result.learner_steps, (360, 360, 360, 180))
    self.assertEqual(result.learner_blocked_seconds, (0.0,) * 4)  # Nobody ever waited for the syncer or a peer.
    self.assertLen(result.tape, 360)  # One outer step per fast step: the quorum never stalled.
    with_straggler = [r for r in result.tape if 3 in r["participants"]]
    without = [r for r in result.tape if 3 not in r["participants"]]
    # Its arrival completes the quorum at once, so every one of its sends is merged without a wait.
    self.assertLen(with_straggler, 180)
    self.assertTrue(all(len(r["participants"]) == 4 and r["grace_wait_seconds"] == 0.0 for r in with_straggler))
    # Without it, an outer step waits out the grace window and fires with the others: gamma * tau * step time = 5 s
    # once step times are measured, the 1 s floor before.
    self.assertTrue(all(r["participants"] == [0, 1, 2] for r in without))
    self.assertEqual([r["grace_wait_seconds"] for r in without], [1.0] + [5.0] * 179)
    self.assertEqual(result.max_updates_applied_at_once, 2)  # It applies the two outer steps of each of its steps,
    self.assertEqual(result.peer_recoveries, 0)  # without a recovery,
    self.assertEqual(max(t.max_fragment_staleness_steps for t in result.telemetry), 0)  # nor a stale fragment.
    self.assertAlmostEqual(result.token_goodput, 3.5 / 4.0, places=6)  # The straggler does half its share.
    # Each merged envelope is released once pulled, so no learner ever stages more than the one it just sent.
    self.assertEqual(result.max_live_learner_messages, 1)

  def test_learners_throttled_by_slow_outer_steps_resume_on_each_delivery(self):
    # An outer step takes 2.5 steps while tau = 1 hides one, so learners wait on the overlap bound every cycle.
    cfg = _fault_free(num_pods=2, policy_step_seconds=10.0, duration_seconds=_HOUR, outer_step_seconds=25.0)
    result = simulator.simulate(cfg, _policy(2, policy_step_seconds=10.0))
    self.assertGreater(min(result.learner_blocked_seconds), 0.5 * _HOUR)
    for steps in result.learner_steps:
      self.assertAlmostEqual(steps, _HOUR / 25.0, delta=2)  # One step per delivered outer step.
    self.assertAlmostEqual(result.token_goodput, 10.0 / 25.0, delta=0.01)


class ElasticTest(absltest.TestCase):

  def test_learner_steps_on_a_smaller_batch_while_a_pod_is_out(self):
    # Learner 0 loses one of its 4 pods for 2 hours: a downsize, 2 hours at 3/4 of its batch, and an upsize.
    cfg = _fault_free(
        num_pods=8,
        policy_step_seconds=60.0,
        duration_seconds=6 * _HOUR,
        outages=(simulator.PodOutage(0, 1, _HOUR, 2 * _HOUR),),
    )
    result = simulator.simulate(cfg, _policy(2, policy_step_seconds=60.0))
    reconfig = cfg.elastic_reconfig_seconds
    lost = 2 * reconfig + (2 * _HOUR - reconfig) / 4  # In seconds of learner 0's full-batch compute.
    analytic = 1.0 - lost / (2 * cfg.duration_seconds)
    self.assertBetween(result.token_goodput, analytic - 0.003, analytic)  # Less only by the unmerged last steps.
    self.assertEqual(result.peer_recoveries, 0)
    self.assertEqual(result.learner_steps[1], 360)  # The other learner never noticed.


class PeerRecoveryTest(absltest.TestCase):

  def test_learner_out_for_many_sync_cycles_recovers_from_a_peer_and_rejoins(self):
    # Learner 1 (one pod) drops 20 s before a step ends. Its peers apply an outer step at the end of the step it is
    # delivered in (20 s after it is decided at the start), so when it rejoins 13 s into a step they have applied every
    # delivered outer step: no buffered update tells it which of its steps the syncer merged, only the syncer
    # timestamp it rejoins with.
    start, outage = 2 * _HOUR - 20.0, 3 * _HOUR
    cfg = _fault_free(
        num_pods=4,
        policy_step_seconds=60.0,
        duration_seconds=8 * _HOUR,
        outer_step_seconds=20.0,
        outages=(simulator.PodOutage(1, 1, start, outage),),
    )
    result = simulator.simulate(cfg, _policy(4, policy_step_seconds=60.0))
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
    self.assertEqual(max(result.learner_blocked_seconds), 0.0)  # It resumed at once, and nobody waited for it.
    self.assertEqual(max(t.max_fragment_staleness_steps for t in result.telemetry if t.wall_clock_seconds >= rejoined), 0)
    # Only its downtime and the work it had not sent when it dropped are lost.
    analytic = 1.0 - result.recovery_seconds[0] / (4 * cfg.duration_seconds)
    self.assertBetween(result.token_goodput, analytic - 0.005, analytic)


class LockstepTest(absltest.TestCase):

  def test_streaming_policy_merges_every_learner_until_its_budget(self):
    policy_cfg = StreamingConfig(
        num_learners=3, num_fragments=3, steps_between_syncs=1, overlap_steps=1, num_inner_steps=60
    )
    result = simulator.simulate(_fault_free(num_pods=3, policy_step_seconds=10.0, duration_seconds=_DAY), policy_cfg)
    self.assertEqual(result.end_seconds, 600.0)  # Its budget of 60 outer steps ends the run.
    self.assertLen(result.tape, 60)
    self.assertTrue(all(r["participants"] == [0, 1, 2] and r["weights"] == [1.0, 1.0, 1.0] for r in result.tape))
    self.assertAlmostEqual(result.token_goodput, 1.0, places=12)


class TapeTest(absltest.TestCase):

  def _run(self, seed):
    cfg = simulator.SimulatorConfig(
        total_chips=262_144,
        interruptions_per_pod_per_day=7.6,
        inner_steps_per_policy_step=120,
        duration_seconds=12 * _HOUR,
        seed=seed,
    )
    return simulator.simulate(cfg, _policy(4, policy_step_seconds=120.0))

  def test_same_seed_gives_the_same_run_and_the_tape_round_trips_losslessly(self):
    result = self._run(seed=7)
    self.assertEqual(result, self._run(seed=7))
    other = self._run(seed=8)
    self.assertNotEqual(result.tape, other.tape)
    self.assertGreater(result.num_interruptions, 0)
    self.assertLess(result.mean_quorum_ratio, 1.0)  # Interruptions left learners out of some outer steps.
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "tape.jsonl")
      simulator.save_tape_jsonl(result.tape, path)
      loaded = simulator.load_tape_jsonl(path)
    self.assertEqual(loaded, list(result.tape))
    for record, telemetry in zip(loaded, result.telemetry):
      ts = CompositeTimestamp.from_dict(record["syncer_ts"])
      self.assertEqual(ts.to_dict(), record["syncer_ts"])
      self.assertEqual((ts.vector_ts.syncer_step, ts.fragment_id), (telemetry.syncer_step, telemetry.fragment_id))
      self.assertEqual(ts.cumulative_syncer_tokens, telemetry.cumulative_syncer_tokens)
      self.assertEqual(record["participants"], sorted(telemetry.fragment_staleness_steps))
      self.assertEqual(list(np.float32(record["weights"])), record["weights"])  # float32 weights survive JSON.


if __name__ == "__main__":
  absltest.main()
