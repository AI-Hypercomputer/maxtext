"""Tests of tools/kernel_replay.py (kernel paths in Pallas interpret mode, for kernel_dispatch replay probes).

The standard-library helpers are tested always. The interpret-mode half runs only with an ML environment
(LTV_REPLAY_PYTHON, optionally LTV_REPLAY_PYTHONPATH; skipped otherwise): tests/kernel_replay_ml_check.py runs a
Pallas TPU attention kernel on CPU for a small switch matrix and compares it with a float64 reference.
"""

import json
import os
import subprocess
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
import kernel_replay as kr  # noqa: E402


class KernelReplayStdlibTest(unittest.TestCase):

  def test_cases_product_and_names(self):
    cs = kr.cases({"seq": [128, 256], "segments": [1, 3]})
    self.assertEqual(len(cs), 4)
    self.assertEqual(cs[0], {"seq": 128, "segments": 1})
    self.assertEqual(kr.case_name({"mask": "local window", "n": 2}), "mask=local_window,n=2")
    self.assertEqual(len({kr.case_name(c) for c in cs}), 4)

  def test_block_len(self):
    self.assertEqual(kr.block_len(1, 128), 128)
    self.assertEqual(kr.block_len(128, 128), 128)
    self.assertEqual(kr.block_len(300, 128), 384)

  def test_boundary_rows(self):
    rows = kr.boundary_rows(256, edges=[48], blocks=[128], width=1)
    self.assertEqual(rows, [0, 47, 48, 127, 128, 255])
    self.assertEqual(kr.boundary_rows(10, edges=[0, 10], width=2), [0, 1, 8, 9])

  def test_lean_nat_table(self):
    self.assertEqual(
        kr.lean_nat_table("rowOf", [0, 47]), "def rowOf (i : Nat) : Nat := (#[0, 47] : Array Nat).getD i 0\n"
    )

  def test_replay_puts_tools_on_the_paths(self):
    with open(os.path.join(REPO, "tools", "replay.py"), encoding="utf-8") as fh:
      src = fh.read()
    self.assertIn("sys.path.insert(0, HERE)", src)
    self.assertIn('env["PYTHONPATH"] = (env["PYTHONPATH"] + ":" if env.get("PYTHONPATH") else "") + HERE', src)


@unittest.skipUnless(os.environ.get("LTV_REPLAY_PYTHON"), "set LTV_REPLAY_PYTHON to the ML environment's python")
class KernelReplayInterpretTest(unittest.TestCase):

  def test_kernel_matrix_matches_reference(self):
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1")
    if os.environ.get("LTV_REPLAY_PYTHONPATH"):
      env["PYTHONPATH"] = os.environ["LTV_REPLAY_PYTHONPATH"]
    p = subprocess.run(
        [os.environ["LTV_REPLAY_PYTHON"], os.path.join(REPO, "tests", "kernel_replay_ml_check.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    self.assertEqual(p.returncode, 0, (p.stdout + p.stderr)[-3000:])
    res = json.loads(p.stdout.strip().splitlines()[-1])
    self.assertEqual(len(res["cases"]), 4)
    for c in res["cases"]:
      self.assertGreater(c["grid_points"], 0, c)
      self.assertLess(c["max_abs"], 1e-4, c)
      if not c["case"].endswith("segments=1"):
        self.assertGreater(c["max_abs_vs_reference_ignoring_segments"], 1e-2, c)  # an ignored argument shows
    self.assertTrue(res["fallback_detected"])


if __name__ == "__main__":
  unittest.main()
