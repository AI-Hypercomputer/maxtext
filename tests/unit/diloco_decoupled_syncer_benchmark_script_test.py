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

"""Tests for the Decoupled DiLoCo syncer placement benchmark script: its dry run submits, per arm and K, a run whose
MaxText overrides form a valid config for the slices it asks for, without building, pushing or submitting anything."""

import os
import pathlib
import shlex
import shutil
import subprocess
import tempfile

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.configs import pyconfig
from tests.utils.test_helpers import get_test_config_path

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src/maxtext/trainers/diloco/scripts/run_decoupled_diloco_syncer_benchmark.sh"
)
_REQUIRED_ENV = {
    "CLUSTER": "test-cluster",
    "PROJECT": "test-project",
    "LOCATION": "test-location",
    "BASE_OUTPUT_DIRECTORY": "gs://test-bucket/logs",
}
_DEVICES_PER_SLICE = 64  # v5p-128, the default DEVICE_TYPE.


def _dry_run(**env):
  """Runs the script with --dry-run, from another directory, with `docker` and `gcluster` replaced by tools that fail."""
  with tempfile.TemporaryDirectory() as fake_bin:
    for tool in ("docker", "gcluster"):
      path = os.path.join(fake_bin, tool)
      with open(path, "w", encoding="utf-8") as f:
        f.write(f"#!/bin/sh\necho '{tool} was called' >&2\nexit 97\n")
      os.chmod(path, 0o755)
    return subprocess.run(
        ["bash", str(_SCRIPT), "--dry-run"],
        env={"PATH": f"{fake_bin}:{os.environ['PATH']}", "HOME": os.environ.get("HOME", "/tmp"), **_REQUIRED_ENV, **env},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        cwd=fake_bin,
    )


def _submissions(stdout):
  """Per `gcluster job submit` line: its arguments and the MaxText key=value overrides of its training command."""
  submissions = []
  for line in stdout.splitlines():
    if line.startswith("gcluster job submit "):
      submit = shlex.split(line)
      command = shlex.split(submit[submit.index("--command") + 1])
      submissions.append((submit, command[command.index("maxtext/configs/base.yml") + 1 :]))
  return submissions


def _flag(submit, name):
  return submit[submit.index(name) + 1]


class SyncerBenchmarkScriptTest(parameterized.TestCase):

  def test_script_parses(self):
    result = subprocess.run(["bash", "-n", str(_SCRIPT)], capture_output=True, text=True, check=False)
    self.assertEqual(result.returncode, 0, result.stderr)

  def test_script_passes_shellcheck(self):
    if shutil.which("shellcheck") is None:
      self.skipTest("shellcheck is not installed")
    result = subprocess.run(["shellcheck", str(_SCRIPT)], capture_output=True, text=True, check=False)
    self.assertEqual(result.returncode, 0, result.stdout)

  def test_sweep_submits_every_arm_and_k_with_valid_overrides(self):
    result = _dry_run()
    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    self.assertNotIn("was called", result.stderr)
    self.assertIn(f"{_SCRIPT.parents[5]} at /app", result.stdout)  # The image holds this repository.
    self.assertIn("cpu arm (pathways_experimental_cpu_only_mxla) is unverified", result.stdout)
    submissions = _submissions(result.stdout)
    arms = [_flag(submit, "--name").split("-")[1:3] for submit, _ in submissions]
    self.assertEqual(arms, [[arm, f"k{k}"] for k in (2, 4) for arm in ("col", "tpu", "cpu")])
    images = {_flag(submit, "--image") for submit, _ in submissions}
    self.assertLen(images, 1)  # One image for the whole sweep.
    for (submit, overrides), (arm, k) in zip(submissions, arms):
      k = int(k[1:])
      self.assertIn("--pathways", submit)  # One Pathways controller drives every slice.
      num_slices = int(_flag(submit, "--num-slices"))
      # The TPU slices of the job, as on Pathways, where num_slices and the device count include syncer TPU slices.
      topology = ["compile_topology=v5p-128", f"compile_topology_num_slices={num_slices}"]
      config = pyconfig.initialize(
          [None, get_test_config_path(), *overrides, *topology], skip_jax_distributed_system=True
      )
      self.assertEqual(config.run_name, _flag(submit, "--name"))
      self.assertTrue(config.enable_threaded_diloco and config.enable_single_controller)
      self.assertEqual((config.model_name, config.steps, config.num_diloco_replicas), ("llama3.1-8b", 200, k))
      # Every arm trains the same learners: K of 2 slices each, with the same batch.
      self.assertEqual((config.num_slices, config.num_target_devices), (2 * k, 2 * k * _DEVICES_PER_SLICE))
      self.assertEqual(config.global_batch_size_to_train_on, 2 * 2 * k * _DEVICES_PER_SLICE)
      axes = [axis for axis in config.mesh_axes if axis != "diloco"]
      if arm == "col":
        self.assertEqual(num_slices, 2 * k)
        self.assertEqual(config.diloco_syncer_device_type, "colocated_cpu")
        self.assertNotIn("--pathways-worker-args", submit)
      else:
        device_type = {"tpu": "tpu", "cpu": "cpu"}[arm]
        self.assertEqual(config.diloco_syncer_device_type, device_type)
        self.assertEqual(config.diloco_syncer_slice_indices, list(range(2 * k, 3 * k)))  # One cell per learner.
        self.assertTrue(config.threaded_diloco_replicate_outer_step)
        # Compact: a learner's data axis (its 2 slices) collapsed, its fsdp shards kept.
        shape = dict(zip(axes, config.diloco_syncer_mesh_shape))
        self.assertEqual((shape["data"], shape["fsdp"]), (1, _DEVICES_PER_SLICE))
        self.assertEqual(config.dcn_parallelism[config.mesh_axes.index("data")], 2)
      if arm == "tpu":
        self.assertEqual(num_slices, 3 * k)  # K more TPU slices.
      if arm == "cpu":
        self.assertEqual(num_slices, 2 * k)  # CPU-only slices are not TPU slices.
        for flag in ("--pathways-proxy-args", "--pathways-server-args", "--pathways-worker-args"):
          self.assertEqual(_flag(submit, flag), "--pathways_experimental_cpu_only_mxla=true")

  def test_options_narrow_the_sweep_and_pass_through(self):
    result = _dry_run(
        ARMS="tpu",
        K_VALUES="4",
        DILOCO_POLICY="minimum_ready",
        CPU_SYNCER_GCLUSTER_ARGS="--unused-by-tpu",
        EXTRA_ARGS="log_period=7",
    )
    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    submissions = _submissions(result.stdout)
    self.assertLen(submissions, 1)
    submit, overrides = submissions[0]
    self.assertNotIn("--unused-by-tpu", submit)
    self.assertIn("diloco_endpoint_mode=pull", overrides)  # minimum_ready pulls.
    self.assertEqual(overrides[-1], "log_period=7")

  @parameterized.named_parameters(
      ("unknown_arm", {"ARMS": "colocated gpu"}, "ARMS may only list colocated, tpu and cpu, got 'gpu'"),
      ("one_learner", {"K_VALUES": "2 1"}, "must be >= 2 learners, got 1"),
      ("fractional_k", {"K_VALUES": "2.5"}, "K must be a positive integer, got '2.5'"),
      ("unknown_policy", {"DILOCO_POLICY": "eager"}, "must be streaming or minimum_ready"),
      ("no_dataset", {"DATASET_TYPE": "grain"}, "DATASET_PATH is not set"),
      ("no_output_directory", {"BASE_OUTPUT_DIRECTORY": ""}, "BASE_OUTPUT_DIRECTORY is not set"),
      ("long_workload_name", {"RUN_PREFIX": "a" * 20}, "exceeds the 28-character limit"),
  )
  def test_rejects_invalid_settings_before_submitting(self, env, message):
    result = _dry_run(**env)
    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
    self.assertIn(message, result.stdout)
    self.assertNotIn("gcluster job submit", result.stdout)


if __name__ == "__main__":
  absltest.main()
