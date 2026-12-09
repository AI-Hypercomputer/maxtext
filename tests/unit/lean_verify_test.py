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

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LEAN_VERIFY_DIR = os.path.join(REPO_ROOT, "tools", "lean_verify")
if LEAN_VERIFY_DIR not in sys.path:
  sys.path.insert(0, LEAN_VERIFY_DIR)

import auto_config  # pylint: disable=wrong-import-position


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
  def test_inventory_suite(self):
    self._run_unittest("test_inventory.py")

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


class AutoConfigTest(unittest.TestCase):
  """Tests single-module HF counterpart auto-discovery and local-tree run init."""

  def _make_fake_trees(self, tmpdir: str) -> tuple[str, str]:
    """Create minimal MaxText and HuggingFace trees for testing."""
    mt_root = os.path.join(tmpdir, "maxtext")
    hf_root = os.path.join(tmpdir, "transformers")
    os.makedirs(os.path.join(mt_root, "src", "maxtext", "models"), exist_ok=True)
    os.makedirs(os.path.join(hf_root, "models", "qwen3"), exist_ok=True)
    os.makedirs(os.path.join(hf_root, "models", "qwen3_vl"), exist_ok=True)

    with open(os.path.join(mt_root, "src", "maxtext", "models", "qwen3.py"), "w", encoding="utf-8") as f:
      f.write(
          "class Qwen3DecoderLayer:\n  pass\n\n"
          "class Qwen3OmniMoeVisionPatchMerger:\n  pass\n\n"
          "class Qwen3OmniMoeVisionEncoder:\n  pass\n"
      )
    with open(os.path.join(hf_root, "models", "qwen3", "modeling_qwen3.py"), "w", encoding="utf-8") as f:
      f.write("class Qwen3DecoderLayer:\n  pass\n")
    with open(os.path.join(hf_root, "models", "qwen3_vl", "modeling_qwen3_vl.py"), "w", encoding="utf-8") as f:
      f.write(
          "from ...vision_utils import foo\n\n"
          "class Qwen3VLVisionPatchMerger:\n  pass\n\n"
          "class Qwen3VLVisionModel:\n  pass\n"
      )
    with open(os.path.join(hf_root, "vision_utils.py"), "w", encoding="utf-8") as f:
      f.write("def foo():\n  return 1\n")
    return mt_root, hf_root

  @pytest.mark.cpu_only
  def test_discover_decoder_layer_and_vision_modules(self):
    with tempfile.TemporaryDirectory() as tmp:
      _, hf_root = self._make_fake_trees(tmp)
      rel, sym, _ = auto_config.discover_hf_counterpart(hf_root, "src/maxtext/models/qwen3.py", "Qwen3DecoderLayer")
      self.assertEqual(rel, "models/qwen3/modeling_qwen3.py")
      self.assertEqual(sym, "Qwen3DecoderLayer")

      rel, sym, _ = auto_config.discover_hf_counterpart(
          hf_root, "src/maxtext/models/qwen3.py", "Qwen3OmniMoeVisionPatchMerger"
      )
      self.assertEqual(rel, "models/qwen3_vl/modeling_qwen3_vl.py")
      self.assertEqual(sym, "Qwen3VLVisionPatchMerger")

      rel, sym, _ = auto_config.discover_hf_counterpart(
          hf_root, "src/maxtext/models/qwen3.py", "Qwen3OmniMoeVisionEncoder"
      )
      self.assertEqual(rel, "models/qwen3_vl/modeling_qwen3_vl.py")
      self.assertEqual(sym, "Qwen3VLVisionModel")

  @pytest.mark.cpu_only
  def test_end_to_end_init_on_local_working_tree(self):
    with tempfile.TemporaryDirectory() as tmp:
      mt_root, hf_root = self._make_fake_trees(tmp)
      run_dir = os.path.join(tmp, "run_merger")
      rc = auto_config.main(
          [
              "--mt",
              "src/maxtext/models/qwen3.py:Qwen3OmniMoeVisionPatchMerger",
              "--maxtext-root",
              mt_root,
              "--hf-root",
              hf_root,
              "--run-dir",
              run_dir,
          ]
      )
      self.assertEqual(rc, 0)
      self.assertTrue(os.path.isfile(os.path.join(run_dir, "run.json")))
      self.assertTrue(os.path.isfile(os.path.join(run_dir, "sources", "mt", "src", "maxtext", "models", "qwen3.py")))
      self.assertTrue(
          os.path.isfile(os.path.join(run_dir, "sources", "hf", "models", "qwen3_vl", "modeling_qwen3_vl.py"))
      )
      with open(run_dir + ".cfg/stage_notes.json", encoding="utf-8") as f:
        notes = json.load(f)
      self.assertIn("Qwen3OmniMoeVisionPatchMerger", notes["scope"])
      self.assertIn("Qwen3VLVisionPatchMerger", notes["scope"])


if __name__ == "__main__":
  unittest.main()
