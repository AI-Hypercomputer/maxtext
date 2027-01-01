# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for tools/dev/prepare_ci_test_plan.py."""

import json
import pathlib
import subprocess
import sys

from tools.dev import prepare_ci_test_plan

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_build_test_plan_computes_all_flavors_and_writes_durations(tmp_path):
  """Computes worker counts/runners for every flavor and converts per-flavor duration files."""
  (tmp_path / "tests" / "unit").mkdir(parents=True)
  (tmp_path / "tests" / "unit" / "sample_test.py").touch()
  baseline = {
      "tpu-unit::tests.unit.sample_test.SampleTest.test_a": 600.0,
      "tpu-unit::tests.unit.sample_test.SampleTest.test_b": 600.0,
      "tpu-unit::tests.unit.sample_test.SampleTest.test_c": 600.0,
      "tpu7x-unit::tests.unit.sample_test.SampleTest.test_a": 600.0,
      "tpu7x-unit::tests.unit.sample_test.SampleTest.test_b": 600.0,
      "tpu7x-unit::tests.unit.sample_test.SampleTest.test_c": 600.0,
      "cpu-post-training-unit::tests.unit.sample_test.SampleTest.test_a": 2400.0,
      "cpu-post-training-unit::tests.unit.sample_test.SampleTest.test_b": 2400.0,
  }
  out_dir = tmp_path / "meta"
  plan = prepare_ci_test_plan.build_test_plan(
      baseline,
      cpu_runner_split=True,
      tpu7x_newly_added_only=True,
      output_dir=str(out_dir),
      repo_root=str(tmp_path),
  )

  assert set(plan) == set(prepare_ci_test_plan.DEFAULT_CLOUD_RUNNERS)
  assert plan["tpu-unit"] == {
      "total_workers": 3,
      "worker_groups": [1, 2, 3],
      "cloud_runner": "linux-x86-ct6e-180-4tpu",
  }
  # tpu7x flavors collapse to 1 worker when newly_added_only is true.
  assert plan["tpu7x-unit"]["total_workers"] == 1
  assert plan["tpu7x-unit"]["worker_groups"] == [1]
  # cpu_runner_split moves post-training CPU to n4-16 (4 xdist workers); integration stays on n4-32.
  assert plan["cpu-integration"]["cloud_runner"] == "linux-x86-n4-32"
  assert plan["cpu-post-training-unit"]["cloud_runner"] == "linux-x86-n4-16"
  assert plan["cpu-post-training-unit"]["total_workers"] == 2

  tpu_dur_path = out_dir / "tpu-unit.test_durations"
  assert tpu_dur_path.is_file()
  converted = json.loads(tpu_dur_path.read_text(encoding="utf-8"))
  assert converted["tests/unit/sample_test.py::SampleTest::test_a"] == 600.0


def test_cli_runs_without_pythonpath_and_handles_missing_baseline(tmp_path):
  """CLI works when invoked directly by script path and falls back to max workers without a baseline."""
  proc = subprocess.run(
      [
          sys.executable,
          str(REPO_ROOT / "tools/dev/prepare_ci_test_plan.py"),
          "--baseline",
          str(tmp_path / "missing.json"),
          "--tpu7x-newly-added-only",
          "false",
      ],
      capture_output=True,
      text=True,
      check=True,
  )
  plan = json.loads(proc.stdout)
  assert plan["cpu-unit"]["total_workers"] == 5
  assert plan["tpu-unit"]["total_workers"] == 3
  assert plan["tpu7x-unit"]["total_workers"] == 3
