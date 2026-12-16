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

"""Tests for the Decoupled DiLoCo launch scripts: their dry runs submit a run whose MaxText overrides form a valid
config, without building, pushing or submitting anything."""

import os
import pathlib
import shlex
import shutil
import subprocess
import tempfile

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.configs import pyconfig
from maxtext.configs import types
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, WeightingMode
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingConfig
from tests.utils.test_helpers import get_test_config_path

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parents[2] / "src/maxtext/trainers/diloco/scripts"
_SCRIPTS = ("run_decoupled_diloco.sh", "run_decoupled_diloco_7b.sh", "run_decoupled_diloco_70b.sh")
_REQUIRED_ENV = {
    "CLUSTER": "test-cluster",
    "PROJECT": "test-project",
    "LOCATION": "test-location",
    "BASE_OUTPUT_DIRECTORY": "gs://test-bucket/logs",
    "DATASET_PATH": "gs://test-bucket/datasets",
}


def _dry_run(script, **env):
  """Runs `script --dry-run`, from another directory, with `docker` and `gcluster` replaced by tools that fail."""
  with tempfile.TemporaryDirectory() as fake_bin:
    for tool in ("docker", "gcluster"):
      path = os.path.join(fake_bin, tool)
      with open(path, "w", encoding="utf-8") as f:
        f.write(f"#!/bin/sh\necho '{tool} was called' >&2\nexit 97\n")
      os.chmod(path, 0o755)
    return subprocess.run(
        ["bash", str(_SCRIPTS_DIR / script), "--dry-run"],
        env={"PATH": f"{fake_bin}:{os.environ['PATH']}", "HOME": os.environ.get("HOME", "/tmp"), **_REQUIRED_ENV, **env},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        cwd=fake_bin,
    )


def _submission(stdout):
  """The dry run's `gcluster job submit` arguments, and the MaxText key=value overrides of its training command."""
  submit = shlex.split(next(line for line in stdout.splitlines() if line.startswith("gcluster job submit ")))
  command = shlex.split(submit[submit.index("--command") + 1])
  return submit, command[command.index("maxtext/configs/base.yml") + 1 :]


def _steps(target_tokens, per_device_batch, devices_per_slice, num_slices, seq_len=4096):
  global_batch_tokens = per_device_batch * devices_per_slice * num_slices * seq_len
  return -(-target_tokens // global_batch_tokens)


class LaunchScriptTest(parameterized.TestCase):

  def _config(self, script, **env):
    result = _dry_run(script, **env)
    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    self.assertNotIn("was called", result.stderr)
    self.assertIn(f"{_SCRIPTS_DIR.parents[4]} at /app", result.stdout)  # The image holds this repository.
    submit, overrides = _submission(result.stdout)
    # One Pathways controller drives every slice: the threaded trainer needs a single process.
    self.assertIn("--pathways", submit)
    self.assertEqual(submit[submit.index("--num-slices") + 1], env["NUM_SLICES"])
    return pyconfig.initialize([None, get_test_config_path(), *overrides], skip_jax_distributed_system=True)

  def test_scripts_parse(self):
    for script in _SCRIPTS:
      result = subprocess.run(["bash", "-n", str(_SCRIPTS_DIR / script)], capture_output=True, text=True, check=False)
      self.assertEqual(result.returncode, 0, f"{script}: {result.stderr}")

  def test_scripts_pass_shellcheck(self):
    if shutil.which("shellcheck") is None:
      self.skipTest("shellcheck is not installed")
    result = subprocess.run(
        ["shellcheck", *(str(_SCRIPTS_DIR / s) for s in _SCRIPTS)], capture_output=True, text=True, check=False
    )
    self.assertEqual(result.returncode, 0, result.stdout)

  @parameterized.named_parameters(
      ("7b_k8", "run_decoupled_diloco_7b.sh", 8, "llama3.1-8b", 33, 160_000_000_000, _steps(160_000_000_000, 2, 64, 8)),
      (
          "70b_k2",
          "run_decoupled_diloco_70b.sh",
          2,
          "llama3.1-70b",
          41,
          1_400_000_000_000,
          _steps(1_400_000_000_000, 1, 256, 2),
      ),
  )
  def test_minimum_ready_run_is_the_papers_setting(self, script, k, model, num_fragments, target_tokens, steps):
    config = self._config(script, NUM_SLICES=str(k))
    self.assertEqual((config.model_name, config.num_diloco_replicas, config.steps), (model, k, steps))
    self.assertTrue(config.run_name.startswith(f"dd{model.split('-')[-1]}-k{k}-mr-"), config.run_name)
    self.assertTrue(config.diloco_bucketize_non_scanned)
    self.assertTrue(config.enable_threaded_diloco and config.enable_single_controller)
    self.assertEqual(config.diloco_sync_period, num_fragments)  # H = P: one fragment per inner step.
    self.assertEqual(config.communication_overlapping_alpha, 0.0)
    self.assertEqual(config.diloco_endpoint_mode, "pull")  # The quorum policy pulls the fragment it merges.
    self.assertFalse(config.enable_checkpointing)
    self.assertIs(config.diloco_outer_merge_method, types.OuterMergeMethod.RADIAL_DIRECTION_AVERAGE)
    self.assertEqual(config.dataset_type, types.DatasetType.GRAIN)
    self.assertEqual(config.dataset_path, _REQUIRED_ENV["DATASET_PATH"])
    policy_cfg = MinimumReadyConfig.from_config(config, steps_between_syncs=1)
    self.assertEqual(
        (policy_cfg.num_fragments, policy_cfg.overlap_steps, policy_cfg.min_ready_learners), (num_fragments, 2, 1)
    )
    self.assertIs(policy_cfg.weighting_mode, WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP)
    self.assertEqual(policy_cfg.budget, ContinuationBudget(CompletionMode.ISO_TOKENS, target_tokens))

  def test_summary_names_the_fragments_and_sync_period(self):
    result = _dry_run("run_decoupled_diloco_7b.sh", NUM_SLICES="4", DILOCO_SYNC_PERIOD="66")
    self.assertIn("K=4 x v5p-128, P=33, H=66, tau=2,", result.stdout)

  def test_streaming_baseline_runs_the_same_token_budget_in_lockstep(self):
    config = self._config(
        "run_decoupled_diloco_70b.sh",
        NUM_SLICES="4",
        DILOCO_POLICY="streaming",
        DATASET_TYPE="synthetic",
        TARGET_TOKENS="20000000000",
        DILOCO_NUM_COMM_OVERLAP_STEPS="3",
        DILOCO_BUCKETIZE="false",
        EXTRA_ARGS="log_period=7 eval_interval=-1",
    )
    self.assertFalse(config.diloco_bucketize_non_scanned)
    self.assertEqual(config.diloco_endpoint_mode, "push")
    steps = _steps(20_000_000_000, 1, 256, 4)
    self.assertEqual((config.diloco_policy, config.diloco_weighting_mode, config.steps), ("streaming", "uniform", steps))
    self.assertIs(config.diloco_outer_merge_method, types.OuterMergeMethod.ARITHMETIC_MEAN)
    self.assertEqual((config.dataset_type, config.log_period), (types.DatasetType.SYNTHETIC, 7))
    self.assertEqual(StreamingConfig.from_config(config, steps_between_syncs=1), StreamingConfig(4, 41, 1, 3, steps))

  def test_coordinated_checkpoints_are_enabled_with_a_period_in_outer_steps(self):
    config = self._config(
        "run_decoupled_diloco_7b.sh",
        NUM_SLICES="2",
        EXTRA_ARGS="enable_checkpointing=true checkpoint_period=500",
    )
    self.assertTrue(config.enable_checkpointing)
    self.assertEqual((config.checkpoint_period, config.diloco_endpoint_mode), (500, "pull"))

  @parameterized.named_parameters(
      ("tau_below_two", {"DILOCO_NUM_COMM_OVERLAP_STEPS": "1"}, "must be >= 2"),
      ("fractional_tau", {"DILOCO_NUM_COMM_OVERLAP_STEPS": "1.5"}, "must be a positive integer, got '1.5'"),
      ("non_numeric_tau", {"DILOCO_NUM_COMM_OVERLAP_STEPS": "abc"}, "must be a positive integer, got 'abc'"),
      ("fractional_batch", {"PER_DEVICE_BATCH_SIZE": "0.5"}, "PER_DEVICE_BATCH_SIZE must be a positive integer"),
      ("one_learner", {"NUM_SLICES": "1"}, "must be >= 2, got 1"),
      ("bucketize_two_fragments", {"DILOCO_NUM_FRAGMENTS": "2"}, "needs DILOCO_NUM_FRAGMENTS >= 3"),
      ("bucketize_typo", {"DILOCO_BUCKETIZE": "yes"}, "must be true or false"),
      ("unknown_policy", {"DILOCO_POLICY": "eager"}, "must be minimum_ready or streaming"),
      ("no_output_directory", {"BASE_OUTPUT_DIRECTORY": ""}, "BASE_OUTPUT_DIRECTORY is not set"),
      ("no_dataset", {"DATASET_PATH": ""}, "DATASET_PATH is not set"),
      ("long_workload_name", {"RUNNAME": "a" * 29}, "exceeds the 28-character limit"),
  )
  def test_rejects_invalid_settings_before_submitting(self, env, message):
    result = _dry_run("run_decoupled_diloco_7b.sh", **env)
    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
    self.assertIn(message, result.stdout)
    self.assertNotIn("gcluster job submit", result.stdout)


if __name__ == "__main__":
  absltest.main()
