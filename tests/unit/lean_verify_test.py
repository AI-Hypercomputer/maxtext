# Copyright 2023–2026 Google LLC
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
"""Unit tests for tools/lean_verify (gates, replay helpers, and optional Lean checks)."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LEAN_VERIFY_DIR = os.path.join(REPO_ROOT, "tools", "lean_verify")


class LeanVerifyCoreTest(unittest.TestCase):
  """Runs the offline gate, stage-machine, replay, and optional Lean test suites."""

  def _run_unittest(
      self,
      pattern: str,
      extra_env: dict[str, str] | None = None,
      unset_env: tuple[str, ...] = (),
  ) -> None:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    for key in unset_env:
      env.pop(key, None)
    if extra_env:
      env.update(extra_env)
    res = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", pattern],
        cwd=LEAN_VERIFY_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(res.returncode, 0, f"{pattern} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

  @pytest.mark.cpu_only
  def test_gates_suite(self):
    self._run_unittest("test_gates.py")

  @pytest.mark.cpu_only
  def test_kernel_replay_stdlib_suite(self):
    # Ensure LTV_REPLAY_PYTHON is unset so CI runs only the fast stdlib tests.
    self._run_unittest("test_kernel_replay.py", unset_env=("LTV_REPLAY_PYTHON",))

  @pytest.mark.cpu_only
  def test_lean_roundtrip_if_lean_available(self):
    lean_bin = os.environ.get("LEAN") or shutil.which("lean")
    if not lean_bin:
      self.skipTest("LEAN binary not set or on PATH")
    self._run_unittest("test_lean_roundtrip.py", extra_env={"LEAN": lean_bin})

  @pytest.mark.cpu_only
  def test_lean_demo_if_lean_available(self):
    lean_bin = os.environ.get("LEAN") or shutil.which("lean")
    if not lean_bin:
      self.skipTest("LEAN binary not set or on PATH")
    with tempfile.TemporaryDirectory() as tmp:
      env = os.environ.copy()
      env["LEAN"] = lean_bin
      env["BUILD"] = tmp
      res = subprocess.run(
          ["bash", os.path.join(LEAN_VERIFY_DIR, "skill", "templates", "lean", "build.sh")],
          cwd=LEAN_VERIFY_DIR,
          env=env,
          capture_output=True,
          text=True,
          check=False,
      )
    self.assertEqual(res.returncode, 0, f"Lean demo failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


if __name__ == "__main__":
  unittest.main()
