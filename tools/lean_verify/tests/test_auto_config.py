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
"""Offline unit tests for tools/lean_verify/auto_config.py."""

import json
import os
import sys
import tempfile
import unittest

LEAN_VERIFY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LEAN_VERIFY_DIR not in sys.path:
  sys.path.insert(0, LEAN_VERIFY_DIR)

import auto_config  # pylint: disable=wrong-import-position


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
