# Copyright 2026 Google LLC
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

"""CPU unit tests for DeepSeek-V4.1 E2E and benchmark shell script contracts."""

import json
import os
import pathlib
from pathlib import Path
import pickle
import stat
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import pytest

from tests.utils import deepseek_v41_frozen_topk
from tests.utils.deepseek_v41 import logit_runner

pytestmark = pytest.mark.cpu_only

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SCRIPT_PATH = REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/2_test_deepseek41_mm.sh"
_STAGE_SCRIPT_PATH = SCRIPT_PATH


class DeepSeek41E2EScriptTest(unittest.TestCase):
  """Unit tests for DeepSeek-V4.1 E2E and benchmark shell script barriers, staging, and flag wiring."""

  def setUp(self):
    super().setUp()
    self.tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ds41_e2e_script_test_")  # pylint: disable=consider-using-with
    self.tmp_dir = pathlib.Path(self.tmp_dir_obj.name)
    self.hf_ckpt_dir = self.tmp_dir / "hf_clean"
    self.hf_ckpt_dir.mkdir(parents=True, exist_ok=True)

  def tearDown(self):
    self.tmp_dir_obj.cleanup()
    super().tearDown()

  def test_script_startup_barrier_and_any_worker_rank0_upload(self):
    """Verifies per-attempt startup barrier blocks stale markers and releases when all workers report."""
    ready_dir = self.tmp_dir / "ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    now_epoch = int(time.time())

    def run_barrier(  # pylint: disable=too-many-positional-arguments
        num_workers: int = 4,
        worker_id: int = 0,
        run_attempt_id: str = "",
        barrier_start_epoch: int | None = None,
        max_skew_sec: int = 180,
        timeout_sec: int = 2,
        poll_sec: int = 1,
    ) -> subprocess.CompletedProcess[str]:
      if barrier_start_epoch is None:
        barrier_start_epoch = int(time.time())
      env = os.environ.copy()
      env["PYTHON_BIN"] = sys.executable
      return subprocess.run(
          [
              "bash",
              "-c",
              f'source "{SCRIPT_PATH.as_posix()}" && wait_for_workers_ready "$@"',
              "--",
              ready_dir.as_posix(),
              str(num_workers),
              str(worker_id),
              run_attempt_id,
              str(barrier_start_epoch),
              str(max_skew_sec),
              str(timeout_sec),
              str(poll_sec),
          ],
          capture_output=True,
          text=True,
          env=env,
          check=False,
      )

    # 1. Stale attempt markers from attempt_old block attempt_new
    for w in range(4):
      (ready_dir / f"worker_{w}.ready").write_text(
          json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "attempt_old", "epoch": now_epoch}),
          encoding="utf-8",
      )
    for w in range(3):
      (ready_dir / f"worker_{w}.ready").write_text(
          json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "attempt_new", "epoch": now_epoch}),
          encoding="utf-8",
      )
    res1 = run_barrier(num_workers=4, worker_id=0, run_attempt_id="attempt_new", timeout_sec=2, poll_sec=1)
    self.assertNotEqual(res1.returncode, 0, f"Expected barrier failure with stale marker, got 0. stderr={res1.stderr}")

    # 2. When all workers update to attempt_new, barrier passes
    (ready_dir / "worker_3.ready").write_text(
        json.dumps({"worker_id": 3, "pod": "pod-3", "attempt_id": "attempt_new", "epoch": now_epoch}),
        encoding="utf-8",
    )
    res2 = run_barrier(num_workers=4, worker_id=0, run_attempt_id="attempt_new", timeout_sec=5, poll_sec=1)
    self.assertEqual(res2.returncode, 0, f"Expected barrier success, got {res2.returncode}. stderr={res2.stderr}")

  def test_barrier_self_heals_when_clean_stale_ready_deletes_early_worker(self):
    """Verifies wait_for_workers_ready re-publishes deleted worker markers when CLEAN_STALE_READY_ON_START=1."""
    ready_dir = self.tmp_dir / "ready_race"
    ready_dir.mkdir(parents=True, exist_ok=True)
    barrier_epoch = int(time.time())
    env = os.environ.copy()
    env["PYTHON_BIN"] = sys.executable

    w1_cmd = (
        f'source "{SCRIPT_PATH.as_posix()}" && '
        f'wait_for_workers_ready "{ready_dir.as_posix()}" 2 1 att_race {barrier_epoch} 180 6 1'
    )
    with subprocess.Popen(
        ["bash", "-c", w1_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    ) as w1_proc:
      w1_marker = ready_dir / "worker_1.ready"
      deadline = time.time() + 4.0
      while not w1_marker.is_file() and time.time() < deadline:
        time.sleep(0.05)
      self.assertTrue(w1_marker.is_file(), "Worker 1 did not write its initial marker in time")

      # Simulate worker 0 running CLEAN_STALE_READY_ON_START=1 deletion after worker 1 already entered wait loop.
      w0_cmd = (
          f'source "{SCRIPT_PATH.as_posix()}" && '
          f'rm -f "{ready_dir.as_posix()}"/worker_*.ready && '
          f'wait_for_workers_ready "{ready_dir.as_posix()}" 2 0 att_race {barrier_epoch} 180 6 1'
      )
      w0_res = subprocess.run(["bash", "-c", w0_cmd], capture_output=True, text=True, env=env, check=False)
      w1_stdout, w1_stderr = w1_proc.communicate(timeout=10)
      self.assertEqual(w0_res.returncode, 0, msg=f"w0 failed: {w0_res.stdout}\n{w0_res.stderr}")
      self.assertEqual(w1_proc.returncode, 0, msg=f"w1 failed: {w1_stdout}\n{w1_stderr}")

    bench_script = (REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/3_bench_deepseek41_mm.sh").read_text(
        encoding="utf-8"
    )
    self.assertIn("WORKER_ID:-${JOB_COMPLETION_INDEX:-${TPU_WORKER_ID:-0}}", bench_script)

  def test_stage_script_default_mm_golden_gcs_prefix_and_override(self) -> None:
    """Verifies `2_test_deepseek41_mm.sh` GCS golden staging, override, local dir, and resume skipping."""
    with tempfile.TemporaryDirectory(prefix="ds41_mm_v3_stage_") as tmp_dir:
      tmp_root = Path(tmp_dir)
      shim_bin = tmp_root / "bin"
      shim_bin.mkdir(parents=True, exist_ok=True)
      gcloud_log = tmp_root / "gcloud_calls.jsonl"
      py_log = tmp_root / "python_calls.jsonl"

      gcs_src_dir = tmp_root / "gcs_mm_v3_src"
      gcs_src_dir.mkdir(parents=True, exist_ok=True)
      for sid in ("L1", "M1"):
        np.savez(
            gcs_src_dir / f"{sid}.npz",
            sample_id=np.array(sid),
            ref_topk_experts=np.zeros((2, 4, 2), dtype=np.uint16),
        )
      with (gcs_src_dir / "mm_logit.pkl").open("wb") as f:
        pickle.dump([{"sample_id": "L1"}], f)
      (gcs_src_dir / "manifest.json").write_text(
          json.dumps({"golden_version": "mm_v3", "schema_version": "ds41_mm_golden_v3"}),
          encoding="utf-8",
      )

      shim_py = shim_bin / "python3"
      shim_py.write_text(
          f"""#!{sys.executable}
import json
from pathlib import Path
import sys
if len(sys.argv) > 1 and sys.argv[1] == "-":
  import os
  os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])
with open({py_log.as_posix()!r}, "a", encoding="utf-8") as f:
  print(json.dumps(sys.argv[1:]), file=f)
if len(sys.argv) > 1 and "deepseek_v41_mm_audit.py" in sys.argv[1]:
  import os
  os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])
for arg in sys.argv[1:]:
  if arg.startswith("--summary_json=") or arg.startswith("--output_json="):
    p = Path(arg.split("=", 1)[1])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps({{"passed": True, "all_passed": True, "num_passed": 1, "total_samples": 1}}),
        encoding="utf-8",
    )
sys.exit(0)
""",
          encoding="utf-8",
      )
      shim_py.chmod(stat.S_IRWXU)

      shim_gcloud = shim_bin / "gcloud"
      shim_gcloud.write_text(
          f"""#!{sys.executable}
import json
from pathlib import Path
import shutil
import sys
with open({gcloud_log.as_posix()!r}, "a", encoding="utf-8") as f:
  print(json.dumps(sys.argv[1:]), file=f)
if len(sys.argv) >= 4 and sys.argv[1] == "storage" and sys.argv[2] == "cp":
  dst = Path(sys.argv[-1])
  if not str(dst).startswith("gs://"):
    dst.mkdir(parents=True, exist_ok=True)
    for item in Path({gcs_src_dir.as_posix()!r}).iterdir():
      shutil.copy2(item, dst / item.name)
sys.exit(0)
""",
          encoding="utf-8",
      )
      shim_gcloud.chmod(stat.S_IRWXU)

      base_env = {
          "PATH": f"{shim_bin.as_posix()}:{os.environ['PATH']}",
          "JAX_PLATFORMS": "cpu",
          "HF_CKPT_PATH": self.hf_ckpt_dir.as_posix(),
          "GOLDEN_TEXT_PKL": (tmp_root / "text.pkl").as_posix(),
          "PYTHON_BIN": shim_py.as_posix(),
      }

      def _read_py_calls() -> list[list[str]]:
        if not py_log.exists():
          return []
        return [json.loads(line) for line in py_log.read_text(encoding="utf-8").splitlines()]

      # 1. Default MM_GOLDEN_GCS_PREFIX stages once across scanned_logits, unscanned_logits, masked_prefill.
      out_default = tmp_root / "out_pos_all"
      env_pos = dict(base_env)
      env_pos["OUTPUT_DIR"] = out_default.as_posix()
      env_pos["STAGES"] = "scanned_logits,unscanned_logits,masked_prefill"
      proc_def = subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()],
          env=env_pos,
          capture_output=True,
          text=True,
          check=False,
      )
      self.assertEqual(proc_def.returncode, 0, msg=f"stderr={proc_def.stderr}\nstdout={proc_def.stdout}")
      gcloud_calls = [json.loads(line) for line in gcloud_log.read_text(encoding="utf-8").splitlines()]
      self.assertEqual(len(gcloud_calls), 1)
      self.assertEqual(
          gcloud_calls[0][:3],
          ["storage", "cp", "gs://maxtext-deepseek/deepseek-v4.1-flash/golden/mm_v3/*"],
      )
      mp_mm_dir = out_default / "masked_prefill_mm_m_only"
      self.assertTrue(deepseek_v41_frozen_topk.is_mm_v3_golden_path(mp_mm_dir))
      self.assertTrue((mp_mm_dir / "M1.npz").exists())
      self.assertFalse((mp_mm_dir / "L1.npz").exists())

      py_calls = _read_py_calls()
      self.assertEqual(len(py_calls), 3, msg=f"Expected 3 stage calls, got {py_calls}")
      self.assertEqual(py_calls[0][:2], ["-m", "tests.utils.deepseek_v41.logit_runner"])
      self.assertEqual(py_calls[1][:2], ["-m", "tests.utils.deepseek_v41.logit_runner"])
      self.assertEqual(py_calls[2][:2], ["-m", "tests.utils.deepseek_v41.masked_prefill_runner"])
      for call in py_calls:
        self.assertIn("--require_frozen_topk_gate=true", call)

      # 2. Custom MM_GOLDEN_GCS_PREFIX override on STAGES=masked_prefill.
      gcloud_log.unlink()
      py_log.unlink()
      env_ovr = dict(base_env)
      env_ovr["OUTPUT_DIR"] = (tmp_root / "out_pos_ovr").as_posix()
      env_ovr["STAGES"] = "masked_prefill"
      env_ovr["MM_GOLDEN_GCS_PREFIX"] = "gs://custom-dev-bucket/deepseek-v4.1-flash/golden/mm_v3/"
      proc_ovr = subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()],
          env=env_ovr,
          capture_output=True,
          text=True,
          check=False,
      )
      self.assertEqual(proc_ovr.returncode, 0, msg=f"stderr={proc_ovr.stderr}\nstdout={proc_ovr.stdout}")
      gcloud_calls_ovr = [json.loads(line) for line in gcloud_log.read_text(encoding="utf-8").splitlines()]
      self.assertEqual(
          gcloud_calls_ovr[0][:3],
          ["storage", "cp", "gs://custom-dev-bucket/deepseek-v4.1-flash/golden/mm_v3/*"],
      )
      self.assertEqual(len(_read_py_calls()), 1)

      # 3. Explicit local GOLDEN_MM_DIR skips gcloud cp cleanly.
      gcloud_log.unlink()
      py_log.unlink()
      env_local_mp = dict(base_env)
      env_local_mp["OUTPUT_DIR"] = (tmp_root / "out_pos_local_mp").as_posix()
      env_local_mp["STAGES"] = "masked_prefill"
      env_local_mp["GOLDEN_MM_DIR"] = gcs_src_dir.as_posix()
      proc_local_mp = subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()],
          env=env_local_mp,
          capture_output=True,
          text=True,
          check=False,
      )
      self.assertEqual(proc_local_mp.returncode, 0, msg=f"stderr={proc_local_mp.stderr}\nstdout={proc_local_mp.stdout}")
      self.assertFalse(gcloud_log.exists())
      self.assertTrue(
          deepseek_v41_frozen_topk.is_mm_v3_golden_path(tmp_root / "out_pos_local_mp" / "masked_prefill_mm_m_only")
      )
      self.assertEqual(len(_read_py_calls()), 1)

      # 4. RESUME_PASSED_STAGES=1 skips passed scanned_logits/unscanned_logits and runs masked_prefill.
      py_log.unlink()
      resume_dir = tmp_root / "resume_passed_logits"
      resume_dir.mkdir(parents=True, exist_ok=True)
      (resume_dir / "scanned_logits_summary.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
      (resume_dir / "unscanned_logits_summary.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
      env_resume = dict(base_env)
      env_resume["OUTPUT_DIR"] = (tmp_root / "out_resume").as_posix()
      env_resume["STAGES"] = "scanned_logits,unscanned_logits,masked_prefill"
      env_resume["GOLDEN_MM_DIR"] = gcs_src_dir.as_posix()
      env_resume["RESUME_PASSED_STAGES"] = "1"
      env_resume["GCS_RESUME_SUMMARY_PREFIX"] = resume_dir.as_posix()
      proc_resume = subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()],
          env=env_resume,
          capture_output=True,
          text=True,
          check=False,
      )
      self.assertEqual(proc_resume.returncode, 0, msg=f"stderr={proc_resume.stderr}\nstdout={proc_resume.stdout}")
      resume_calls = _read_py_calls()
      self.assertEqual(len(resume_calls), 1, msg=f"Expected only masked_prefill call, got {resume_calls}")
      self.assertEqual(resume_calls[0][:2], ["-m", "tests.utils.deepseek_v41.masked_prefill_runner"])

  def test_gcs_startup_barrier_per_attempt_and_epoch_freshness(self) -> None:
    """Verifies wait_for_workers_ready in 2_test_deepseek41_mm.sh rejects stale attempt markers.

    Ensures the barrier passes only when all workers write current attempt markers.
    """
    with tempfile.TemporaryDirectory(prefix="ds41_mm_barrier_") as tmp_dir:
      ready_dir = Path(tmp_dir) / "ready"
      ready_dir.mkdir(parents=True, exist_ok=True)
      now_epoch = int(time.time())

      def run_barrier(  # pylint: disable=too-many-positional-arguments
          num_workers: int = 4,
          worker_id: int = 0,
          run_attempt_id: str = "",
          barrier_start_epoch: int | None = None,
          max_skew_sec: int = 180,
          timeout_sec: int = 2,
          poll_sec: int = 1,
      ) -> subprocess.CompletedProcess[str]:
        if barrier_start_epoch is None:
          barrier_start_epoch = int(time.time())
        env = os.environ.copy()
        env["PYTHON_BIN"] = sys.executable
        return subprocess.run(
            [
                "bash",
                "-c",
                f'source "{_STAGE_SCRIPT_PATH.as_posix()}" && wait_for_workers_ready "$@"',
                "--",
                ready_dir.as_posix(),
                str(num_workers),
                str(worker_id),
                run_attempt_id,
                str(barrier_start_epoch),
                str(max_skew_sec),
                str(timeout_sec),
                str(poll_sec),
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

      # 1. Test 1 (stale_attempt_id_blocks):
      # Pre-populate workers 0..3 with attempt_old.
      # Workers 0..2 update with attempt_new, worker 3 remains attempt_old.
      for w in range(4):
        (ready_dir / f"worker_{w}.ready").write_text(
            json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "attempt_old", "epoch": now_epoch}),
            encoding="utf-8",
        )
      for w in range(3):
        (ready_dir / f"worker_{w}.ready").write_text(
            json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "attempt_new", "epoch": now_epoch}),
            encoding="utf-8",
        )
      res1 = run_barrier(num_workers=4, worker_id=0, run_attempt_id="attempt_new", timeout_sec=2, poll_sec=1)
      self.assertNotEqual(
          res1.returncode, 0, msg=f"Expected barrier failure with stale attempt_id, got 0. stderr={res1.stderr}"
      )
      self.assertIn("Timed out waiting for 4 workers", res1.stderr)

      # 2. Test 2 (stale_epoch_blocks_without_attempt_id):
      # Pre-populate workers 0..3 with stale epoch = now - 3600 and no attempt_id.
      # Workers 0..2 update with fresh epoch; worker 3 remains stale.
      stale_epoch = now_epoch - 3600
      for w in range(4):
        (ready_dir / f"worker_{w}.ready").write_text(
            json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "", "epoch": stale_epoch}),
            encoding="utf-8",
        )
      fresh_epoch = int(time.time())
      for w in range(3):
        (ready_dir / f"worker_{w}.ready").write_text(
            json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "", "epoch": fresh_epoch}),
            encoding="utf-8",
        )
      res2 = run_barrier(
          num_workers=4,
          worker_id=0,
          run_attempt_id="",
          barrier_start_epoch=fresh_epoch,
          max_skew_sec=180,
          timeout_sec=2,
          poll_sec=1,
      )
      self.assertNotEqual(
          res2.returncode, 0, msg=f"Expected barrier failure with stale epoch, got 0. stderr={res2.stderr}"
      )
      self.assertIn("Timed out waiting for 4 workers", res2.stderr)

      # 3. Test 3 (current_attempt_all_workers_pass):
      # Worker 3 also writes its current attempt marker with fresh epoch.
      current_epoch = int(time.time())
      for w in range(4):
        (ready_dir / f"worker_{w}.ready").write_text(
            json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "attempt_new", "epoch": current_epoch}),
            encoding="utf-8",
        )
      res3 = run_barrier(
          num_workers=4,
          worker_id=0,
          run_attempt_id="attempt_new",
          barrier_start_epoch=current_epoch,
          max_skew_sec=180,
          timeout_sec=5,
          poll_sec=1,
      )
      self.assertEqual(res3.returncode, 0, msg=f"Expected barrier pass, got {res3.returncode}. stderr={res3.stderr}")
      self.assertIn("All 4 workers ready", res3.stdout)

  def test_stage_script_wires_enable_long_text_gate_flag(self) -> None:
    """Verifies `2_test_deepseek41_mm.sh` wires `ENABLE_LONG_TEXT_GATE` into `logit_runner`."""
    gates_root = self.tmp_dir / "enable_long_text_gate"
    gates_root.mkdir(parents=True, exist_ok=True)
    expected_deferred_status = logit_runner.DEFERRED_LONG_TEXT_STATUS
    replay_4pkl = gates_root / "replay_4.pkl"
    replay_4pkl.write_bytes(b"stub")
    # (4e) Verify `2_test_deepseek41_mm.sh` (`STAGES=scanned_logits`) wires `ENABLE_LONG_TEXT_GATE` and writes
    # `scanned_logits_summary.json`.
    with self.subTest(defer_mode="stage_script_scanned_logits_and_flag_wiring"):
      sh_dir = gates_root / "stage_script_defer"
      shim_bin = sh_dir / "bin"
      shim_bin.mkdir(parents=True, exist_ok=True)
      calls_jsonl = sh_dir / "calls.jsonl"
      shim_py = shim_bin / "python3"
      shim_code = f"""#!{sys.executable}
import json
from pathlib import Path
import sys

with open({calls_jsonl.as_posix()!r}, "a", encoding="utf-8") as f:
  print(json.dumps(sys.argv[1:]), file=f)

if any("logit_runner" in a for a in sys.argv[1:]):
  enable_flag = any(a == "--enable_long_text_gate=true" for a in sys.argv[1:])
  status_val = "passed" if enable_flag else {expected_deferred_status!r}
  for arg in sys.argv[2:]:
    if arg.startswith("--summary_json="):
      out_p = Path(arg.split("=", 1)[1])
      out_p.parent.mkdir(parents=True, exist_ok=True)
      out_p.write_text(
          json.dumps(
              {{
                  "passed": True,
                  "all_passed": True,
                  "enable_long_text_gate": enable_flag,
                  "long_text_gate_status": status_val,
                  "long_text_sample_3_status": status_val,
              }}
          ),
          encoding="utf-8",
      )
sys.exit(0)
"""
      shim_py.write_text(shim_code, encoding="utf-8")
      os.chmod(shim_py, stat.S_IRWXU)

      mm_stub = sh_dir / "mm_stub"
      mm_stub.mkdir(parents=True, exist_ok=True)
      out_default = sh_dir / "out_default"
      env_sh = os.environ.copy()
      if "ENABLE_LONG_TEXT_GATE" in env_sh:
        del env_sh["ENABLE_LONG_TEXT_GATE"]
      env_sh["PYTHON_BIN"] = shim_py.as_posix()
      env_sh["HF_CKPT_PATH"] = sh_dir.as_posix()
      env_sh["OUTPUT_DIR"] = out_default.as_posix()
      env_sh["GOLDEN_TEXT_PKL"] = replay_4pkl.as_posix()
      env_sh["GOLDEN_MM_DIR"] = mm_stub.as_posix()
      env_sh["STAGES"] = "scanned_logits"

      proc_def = subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=env_sh, capture_output=True, text=True, check=False
      )
      self.assertEqual(proc_def.returncode, 0, msg=f"stderr={proc_def.stderr}")
      sh_calls = [json.loads(line) for line in calls_jsonl.read_text(encoding="utf-8").splitlines()]
      checker_call = next(c for c in sh_calls if any("logit_runner" in a for a in c))
      self.assertIn("--enable_long_text_gate=false", checker_call)
      self.assertIn("max_target_length=1024", checker_call)
      scanned_summary_data = json.loads((out_default / "scanned_logits_summary.json").read_text(encoding="utf-8"))
      self.assertEqual(scanned_summary_data["long_text_sample_3_status"], expected_deferred_status)
      self.assertEqual(scanned_summary_data["long_text_gate_status"], expected_deferred_status)

      calls_jsonl.unlink()
      env_on = dict(env_sh)
      env_on["ENABLE_LONG_TEXT_GATE"] = "1"
      env_on["OUTPUT_DIR"] = (sh_dir / "out_on").as_posix()
      proc_on = subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=env_on, capture_output=True, text=True, check=False
      )
      self.assertEqual(proc_on.returncode, 0, msg=f"stderr={proc_on.stderr}")
      sh_calls_on = [json.loads(line) for line in calls_jsonl.read_text(encoding="utf-8").splitlines()]
      checker_call_on = next(c for c in sh_calls_on if any("logit_runner" in a for a in c))
      self.assertIn("--enable_long_text_gate=true", checker_call_on)

      env_bad = dict(env_sh)
      env_bad["ENABLE_LONG_TEXT_GATE"] = "2"
      proc_bad = subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=env_bad, capture_output=True, text=True, check=False
      )
      self.assertNotEqual(proc_bad.returncode, 0)
      self.assertIn("ENABLE_LONG_TEXT_GATE", proc_bad.stderr)


if __name__ == "__main__":
  unittest.main()
