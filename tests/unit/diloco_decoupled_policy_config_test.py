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

"""Unit tests for the Decoupled DiLoCo policy config keys and the policy factories that read them."""

import os
import shutil
import tempfile
import typing

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.configs import pyconfig
from maxtext.configs import types
from maxtext.trainers.diloco.decoupled.deferred_message import EndpointMode
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, WeightingMode
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingConfig
from tests.utils.test_helpers import get_test_config_path

_POLICY_DILOCO_ARGS = {
    "enable_diloco": True,
    "enable_streaming_diloco": True,
    "enable_threaded_diloco": True,
    "enable_checkpointing": False,
    "ici_diloco_parallelism": 2,
    "num_diloco_fragments": 3,
    "diloco_sync_period": 6,
    "base_num_decoder_layers": 2,
    "steps": 10,
}
_MINIMUM_READY = {"diloco_policy": "minimum_ready", "diloco_endpoint_mode": "pull"}


class PolicyConfigTest(parameterized.TestCase):

  def _config(self, **overrides):
    return pyconfig.initialize([None, get_test_config_path()], skip_jax_distributed_system=True, **overrides)

  def test_defaults_keep_lockstep_behavior(self):
    config = self._config()
    self.assertEqual(config.diloco_policy, "streaming")
    self.assertEqual(config.diloco_min_ready_learners, 0)
    self.assertEqual(config.diloco_weighting_mode, "uniform")
    self.assertEqual(config.diloco_completion_mode, "steps")
    self.assertEqual(config.diloco_endpoint_mode, "push")

  def test_weighting_choices_are_the_enum_values(self):
    annotation = types.DilocoParams.model_fields["diloco_weighting_mode"].annotation
    self.assertCountEqual(typing.get_args(annotation), [mode.value for mode in WeightingMode])

  def test_endpoint_choices_are_the_enum_values(self):
    annotation = types.DilocoParams.model_fields["diloco_endpoint_mode"].annotation
    self.assertCountEqual(typing.get_args(annotation), [mode.value for mode in EndpointMode])

  def test_streaming_takes_either_endpoint_mode(self):
    for mode in EndpointMode:
      self.assertEqual(
          self._config(**_POLICY_DILOCO_ARGS, diloco_endpoint_mode=mode.value).diloco_endpoint_mode, mode.value
      )

  def test_minimum_ready_settings_from_config(self):
    config = self._config(
        **_POLICY_DILOCO_ARGS,
        num_communication_overlapping_steps=1,
        **_MINIMUM_READY,
        diloco_min_ready_learners=1,
        diloco_grace_window_min_seconds=0.01,
        diloco_grace_window_max_seconds=0.5,
        diloco_grace_slack_fraction=0.8,
        diloco_policy_ema_alpha=0.2,
        diloco_weighting_mode="fragment_tokens_squared_per_step",
    )
    self.assertEqual(
        MinimumReadyConfig.from_config(config, steps_between_syncs=2),
        MinimumReadyConfig(
            num_learners=2,
            min_ready_learners=1,
            num_fragments=3,
            steps_between_syncs=2,
            overlap_steps=1,
            weighting_mode=WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP,
            budget=ContinuationBudget(CompletionMode.LEARNER_STEPS, 2 * 10),  # steps global batches.
            min_grace_window_seconds=0.01,
            max_grace_window_seconds=0.5,
            grace_slack_fraction=0.8,
            ema_alpha=0.2,
        ),
    )
    iso = self._config(
        **_POLICY_DILOCO_ARGS,
        **_MINIMUM_READY,
        diloco_completion_mode="iso_tokens",
        diloco_target_tokens=1e9,
    )
    self.assertEqual(MinimumReadyConfig.from_config(iso, 2).budget, ContinuationBudget(CompletionMode.ISO_TOKENS, 1e9))

  def test_quorum_policy_takes_any_merge_method(self):
    config = self._config(**_POLICY_DILOCO_ARGS, **_MINIMUM_READY, diloco_outer_merge_method="radial_direction_average")
    self.assertIs(config.diloco_outer_merge_method, types.OuterMergeMethod.RADIAL_DIRECTION_AVERAGE)

  def test_streaming_settings_from_config(self):
    config = self._config(**_POLICY_DILOCO_ARGS, num_communication_overlapping_steps=1)
    cfg = StreamingConfig.from_config(config, steps_between_syncs=2)
    self.assertEqual(cfg, StreamingConfig(2, 3, 2, 1, 10))
    self.assertEqual(cfg.budget, ContinuationBudget(CompletionMode.SYNCER_STEPS, 5))

  @parameterized.named_parameters(
      (
          "grace_min_above_max",
          {"diloco_grace_window_min_seconds": 3.0, "diloco_grace_window_max_seconds": 2.0},
          "must not exceed",
      ),
      ("infinite_grace", {"diloco_grace_window_max_seconds": float("inf")}, "diloco_grace_window_max_seconds"),
      ("gamma_one", {"diloco_grace_slack_fraction": 1.0}, "diloco_grace_slack_fraction"),
      (
          "iso_tokens_without_target",
          {**_MINIMUM_READY, "diloco_completion_mode": "iso_tokens"},
          "diloco_target_tokens > 0",
      ),
      ("infinite_target", {"diloco_target_tokens": float("inf")}, "diloco_target_tokens"),
      ("min_ready_above_replicas", {**_MINIMUM_READY, "diloco_min_ready_learners": 3}, "exceeds"),
      ("streaming_with_partial_quorum", {"diloco_min_ready_learners": 1}, "waits for all 2 learners"),
      ("streaming_with_token_weights", {"diloco_weighting_mode": "fragment_effective_tokens"}, "uniform weights"),
      (
          "streaming_with_radial_direction_average",
          {"diloco_outer_merge_method": "radial_direction_average"},
          "merges with the arithmetic mean",
      ),
      (
          "spmd_streaming_with_radial_direction_average",
          {"diloco_outer_merge_method": "radial_direction_average", "enable_threaded_diloco": False},
          "merges with the arithmetic mean",
      ),
      (
          "streaming_with_iso_tokens",
          {"diloco_completion_mode": "iso_tokens", "diloco_target_tokens": 1.0},
          "runs config.steps steps",
      ),
      (
          "minimum_ready_without_threaded_diloco",
          {**_MINIMUM_READY, "enable_threaded_diloco": False},
          "requires enable_threaded_diloco",
      ),
      (
          "minimum_ready_with_alpha",
          {**_MINIMUM_READY, "communication_overlapping_alpha": 0.5},
          "communication_overlapping_alpha=0",
      ),
      ("minimum_ready_pushing", {"diloco_policy": "minimum_ready"}, "requires diloco_endpoint_mode='pull'"),
      (
          "spmd_pull",
          {"diloco_endpoint_mode": "pull", "enable_threaded_diloco": False},
          "diloco_endpoint_mode='pull' requires enable_threaded_diloco",
      ),
  )
  def test_rejects_invalid_policy_configs(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      self._config(**{**_POLICY_DILOCO_ARGS, **overrides})


class ReplayConfigTest(parameterized.TestCase):
  """`diloco_policy="replay"` and its tape path; the tape itself is checked against the run by `select_policy`."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.tape_dir = tempfile.mkdtemp()
    cls.tape_path = os.path.join(cls.tape_dir, "tape.jsonl")
    with open(cls.tape_path, "w", encoding="utf-8") as f:
      f.write("{}\n")

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.tape_dir, ignore_errors=True)
    super().tearDownClass()

  def _config(self, **overrides):
    replay = {
        **_POLICY_DILOCO_ARGS,
        "diloco_policy": "replay",
        "diloco_endpoint_mode": "pull",
        "diloco_replay_tape_path": self.tape_path,
    }
    return pyconfig.initialize(
        [None, get_test_config_path()], skip_jax_distributed_system=True, **{**replay, **overrides}
    )

  def test_replay_reads_its_tape_path(self):
    config = self._config()
    self.assertEqual((config.diloco_policy, config.diloco_replay_tape_path), ("replay", self.tape_path))

  def test_tape_path_defaults_to_empty(self):
    config = pyconfig.initialize([None, get_test_config_path()], skip_jax_distributed_system=True)
    self.assertEqual(config.diloco_replay_tape_path, "")

  @parameterized.named_parameters(
      (
          "without_threaded_diloco",
          {"enable_threaded_diloco": False, "diloco_endpoint_mode": "push"},
          "'replay' requires enable_threaded_diloco",
      ),
      ("pushing", {"diloco_endpoint_mode": "push"}, "'replay' requires diloco_endpoint_mode='pull'"),
      ("with_alpha", {"communication_overlapping_alpha": 0.5}, "'replay' requires communication_overlapping_alpha=0"),
      ("without_tape", {"diloco_replay_tape_path": ""}, "'replay' requires diloco_replay_tape_path"),
      ("missing_tape", {"diloco_replay_tape_path": "/nonexistent/tape.jsonl"}, "is not a file"),
      ("tape_without_replay", {"diloco_policy": "minimum_ready"}, "only read by diloco_policy='replay'"),
      ("checkpointing", {"enable_checkpointing": True}, "'replay' cannot checkpoint"),
  )
  def test_rejects_invalid_replay_configs(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      self._config(**overrides)

  @parameterized.named_parameters(
      ("minimum_quorum", {"diloco_min_ready_learners": 1}, "diloco_min_ready_learners"),
      ("grace_window_min", {"diloco_grace_window_min_seconds": 0.01}, "diloco_grace_window_min_seconds"),
      ("grace_window_max", {"diloco_grace_window_max_seconds": 1.0}, "diloco_grace_window_max_seconds"),
      ("grace_slack", {"diloco_grace_slack_fraction": 0.4}, "diloco_grace_slack_fraction"),
      ("ema", {"diloco_policy_ema_alpha": 0.2}, "diloco_policy_ema_alpha"),
      ("token_weights", {"diloco_weighting_mode": "fragment_effective_tokens"}, "diloco_weighting_mode"),
      (
          "iso_tokens",
          {"diloco_completion_mode": "iso_tokens", "diloco_target_tokens": 1e9},
          r"\['diloco_completion_mode', 'diloco_target_tokens'\]",
      ),
  )
  def test_rejects_the_quorum_policy_keys_its_tape_decides(self, overrides, ignored):
    with self.assertRaisesRegex(
        ValueError, f"replay' follows its tape's quorums, weights and length, and ignores .*{ignored}"
    ):
      self._config(**overrides)


if __name__ == "__main__":
  absltest.main()
