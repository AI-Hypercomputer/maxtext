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

"""Unit tests for the Decoupled DiLoCo outer-step telemetry (`weighted_metrics`), on decisions of the real policy."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.mailbox import SingleThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, WeightingMode
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP, UNINITIALIZED_STEP, VectorTimestamp
from maxtext.trainers.diloco.decoupled.weighted_metrics import LOSS_METRIC, outer_step_telemetry
from tests.utils import diloco_policy_test_utils as harness

_K = 4
_P = 4


def _envelope(learner_id, num_steps, token_fraction=1.0, applied_syncer_step=INITIAL_STEP, loss=None):
  """Learner `learner_id`'s envelope after `num_steps` steps on `token_fraction` of its batch, having applied the
  outer steps up to `applied_syncer_step`."""
  ts = policy_lib.initial_learner_timestamp(_K, learner_id, _P)
  for _ in range(num_steps):
    ts = policy_lib.after_learner_step(ts, learner_id, harness.TOKENS_PER_STEP * token_fraction)
  vector = list(ts.vector_ts.vector)
  vector[-1] = applied_syncer_step
  metrics = None if loss is None else {LOSS_METRIC: loss}
  return policy_lib.learner_envelope(
      learner_id, dataclasses.replace(ts, vector_ts=VectorTimestamp(tuple(vector)), metrics=metrics)
  )


def _decide(
    test, envelopes, weighting_mode=WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP, last_syncer_step=INITIAL_STEP
):
  """The production quorum policy's decision merging exactly `envelopes`, after outer step `last_syncer_step`."""
  cfg = MinimumReadyConfig(
      num_learners=_K,
      min_ready_learners=len(envelopes),
      num_fragments=_P,
      steps_between_syncs=1,
      overlap_steps=1,
      weighting_mode=weighting_mode,
      budget=ContinuationBudget(CompletionMode.SYNCER_STEPS, 10**9),
      min_grace_window_seconds=0.0,
      max_grace_window_seconds=0.0,
      grace_slack_fraction=0.5,
      ema_alpha=0.5,
  )
  channel = SingleThreadChannel(_K)
  syncer = MinimumReadySyncerPolicy(cfg, channel)
  for envelope in envelopes:
    channel.to_syncer[envelope.sender_id].put(envelope)
  syncer_ts = policy_lib.initial_syncer_timestamp(_K)
  vector = list(syncer_ts.vector_ts.vector)
  vector[-1] = last_syncer_step
  decision = syncer.try_form_quorum(dataclasses.replace(syncer_ts, vector_ts=VectorTimestamp(tuple(vector))), 0.0)
  test.assertIsInstance(decision, policy_lib.QuorumDecision)
  test.assertCountEqual(decision.participating_envelopes, [e.sender_id for e in envelopes])
  return decision


class ZeroJaxPurityTest(absltest.TestCase):

  def test_module_imports_without_jax(self):
    harness.assert_imports_without_jax(self, ["weighted_metrics"])

  def test_source_has_no_jax_import_or_sleep(self):
    harness.assert_source_has_no_jax_import_or_sleep(self, "weighted_metrics")


class WeightedLossTest(parameterized.TestCase):

  # Learners 0, 1, 2 ran 4, 2, 1 steps on 100%, 50%, 25% of their batch; learner 3 is outside the quorum (M < K).
  # The first outer step merges fragment 1, on which they processed 4000, 1000 and 250 tokens.
  @parameterized.named_parameters(
      ("uniform", WeightingMode.UNIFORM, (1.0, 1.0, 1.0), 10.0 / 3.0),
      ("effective_tokens", WeightingMode.FRAGMENT_EFFECTIVE_TOKENS, (4000.0, 1000.0, 250.0), 7.0 / 3.0),
      ("tokens_squared_per_step", WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP, (4e6, 5e5, 62500.0), 157.0 / 73.0),
  )
  def test_matches_analytic_weighted_mean_with_partial_quorum(self, mode, weights, expected_loss):
    envelopes = [
        _envelope(0, num_steps=4, token_fraction=1.0, loss=2.0),
        _envelope(1, num_steps=2, token_fraction=0.5, loss=3.0),
        _envelope(2, num_steps=1, token_fraction=0.25, loss=5.0),
    ]
    decision = _decide(self, envelopes, weighting_mode=mode)
    self.assertEqual(tuple(decision.weights), (*weights, 0.0))  # The real policy's weights are the analytic ones.
    telemetry = outer_step_telemetry(decision, wall_clock_seconds=12.5, num_fragments=_P, outer_delta_rms=0.25)
    self.assertAlmostEqual(telemetry.weighted_loss, expected_loss, places=12)
    self.assertEqual(telemetry.realized_quorum_ratio, 0.75)
    self.assertEqual(telemetry.merged_tokens, 5250.0)
    self.assertEqual(telemetry.cumulative_syncer_tokens, 5250.0)
    self.assertEqual((telemetry.syncer_step, telemetry.fragment_id), (0, 1))
    self.assertEqual((telemetry.wall_clock_seconds, telemetry.outer_delta_rms), (12.5, 0.25))

  def test_none_without_the_metric_or_with_zero_weights(self):
    no_metric = outer_step_telemetry(_decide(self, [_envelope(0, 2), _envelope(1, 3)]), 0.0, _P)
    self.assertIsNone(no_metric.weighted_loss)
    # The learner received fragment 1 after its steps (counters reset), so its token weight on fragment 1 is 0.
    envelope = _envelope(0, 2, loss=1.0)
    ts = envelope.timestamp
    received = dataclasses.replace(ts, fragment_tokens=(2000.0, 0.0, 2000.0, 2000.0), fragment_steps=(2, 0, 2, 2))
    decision = _decide(self, [dataclasses.replace(envelope, timestamp=received)])
    self.assertEqual(decision.weights[0], 0.0)
    self.assertIsNone(outer_step_telemetry(decision, 0.0, _P).weighted_loss)

  def test_rejects_a_metric_reported_by_only_some_participants(self):
    decision = _decide(self, [_envelope(0, 2, loss=1.0), _envelope(1, 2)])
    with self.assertRaisesRegex(ValueError, "Only learners \\[0\\] of the participants \\[0, 1\\] report"):
      outer_step_telemetry(decision, 0.0, _P)


class FragmentStalenessTest(absltest.TestCase):

  def test_counts_missed_updates_of_the_merged_fragment(self):
    # Outer step 10 syncs fragment 3, as did steps 6 and 2. A learner that applied step 6 (or later) trained from the
    # newest copy; one that stopped at step 5 missed step 6's update; one that applied nothing missed steps 2 and 6.
    envelopes = [
        _envelope(0, 1, applied_syncer_step=9),
        _envelope(1, 1, applied_syncer_step=6),
        _envelope(2, 1, applied_syncer_step=5),
        _envelope(3, 1, applied_syncer_step=UNINITIALIZED_STEP),
    ]
    telemetry = outer_step_telemetry(_decide(self, envelopes, last_syncer_step=9), 0.0, _P)
    self.assertEqual(telemetry.fragment_id, 3)
    self.assertEqual(dict(telemetry.fragment_staleness_steps), {0: 0, 1: 0, 2: 4, 3: 8})
    self.assertEqual(telemetry.max_fragment_staleness_steps, 8)
    self.assertEqual(telemetry.mean_fragment_staleness_steps, 3.0)

  def test_rejects_another_fragment_count(self):
    decision = _decide(self, [_envelope(0, 1)], last_syncer_step=9)  # Fragment 3 with P = 4, 2 with P = 3.
    with self.assertRaisesRegex(ValueError, "not its fragment with num_fragments=3"):
      outer_step_telemetry(decision, 0.0, num_fragments=3)


if __name__ == "__main__":
  absltest.main()
