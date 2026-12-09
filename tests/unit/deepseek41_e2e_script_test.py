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

"""CPU regression tests for DeepSeek-V4.1 multi-host TPU verification script bugs."""

import json
import os
import pathlib
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_STAGE_SCRIPT_PATH = REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/2_test_deepseek41_mm.sh"


class DeepSeek41E2EScriptTest(unittest.TestCase):
  """Regression tests for startup barrier races and worker-ID / loss gating bugs."""

  def setUp(self):
    super().setUp()
    self.tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ds41_e2e_script_test_")  # pylint: disable=consider-using-with
    self.tmp_dir = pathlib.Path(self.tmp_dir_obj.name)
    self.hf_ckpt_dir = self.tmp_dir / "hf_clean"
    self.hf_ckpt_dir.mkdir(parents=True, exist_ok=True)

  def tearDown(self):
    self.tmp_dir_obj.cleanup()
    super().tearDown()

  def test_barrier_self_heals_and_rejects_stale_attempt_and_epoch(self) -> None:
    """Verifies startup barrier rejects stale attempt/epoch markers and self-heals on stale cleanup races."""
    ready_dir = self.tmp_dir / "ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    now_epoch = int(time.time())

    def run_barrier(  # pylint: disable=too-many-positional-arguments
        target_dir: Path,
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
              target_dir.as_posix(),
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

    # 1. Negative control: stale attempt_id blocks attempt_new.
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
    res_stale_att = run_barrier(ready_dir, num_workers=4, worker_id=0, run_attempt_id="attempt_new", timeout_sec=2)
    self.assertNotEqual(res_stale_att.returncode, 0, msg=f"stderr={res_stale_att.stderr}")
    self.assertIn("Timed out waiting for 4 workers", res_stale_att.stderr)

    # 2. Negative control: stale epoch blocks when attempt_id is empty.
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
    res_stale_epoch = run_barrier(
        ready_dir,
        num_workers=4,
        worker_id=0,
        run_attempt_id="",
        barrier_start_epoch=fresh_epoch,
        max_skew_sec=180,
        timeout_sec=2,
    )
    self.assertNotEqual(res_stale_epoch.returncode, 0, msg=f"stderr={res_stale_epoch.stderr}")
    self.assertIn("Timed out waiting for 4 workers", res_stale_epoch.stderr)

    # 3. Positive control: barrier passes once all workers report current attempt and fresh epoch.
    current_epoch = int(time.time())
    for w in range(4):
      (ready_dir / f"worker_{w}.ready").write_text(
          json.dumps({"worker_id": w, "pod": f"pod-{w}", "attempt_id": "attempt_new", "epoch": current_epoch}),
          encoding="utf-8",
      )
    res_ok = run_barrier(
        ready_dir,
        num_workers=4,
        worker_id=0,
        run_attempt_id="attempt_new",
        barrier_start_epoch=current_epoch,
        max_skew_sec=180,
        timeout_sec=5,
    )
    self.assertEqual(res_ok.returncode, 0, msg=f"stderr={res_ok.stderr}")
    self.assertIn("All 4 workers ready", res_ok.stdout)

    # 4. Self-heal race: worker 1 re-publishes its marker if worker 0 deletes ready files during cleanup.
    race_dir = self.tmp_dir / "ready_race"
    race_dir.mkdir(parents=True, exist_ok=True)
    barrier_epoch = int(time.time())
    env = os.environ.copy()
    env["PYTHON_BIN"] = sys.executable

    w1_cmd = (
        f'source "{_STAGE_SCRIPT_PATH.as_posix()}" && '
        f'wait_for_workers_ready "{race_dir.as_posix()}" 2 1 att_race {barrier_epoch} 180 6 1'
    )
    with subprocess.Popen(
        ["bash", "-c", w1_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    ) as w1_proc:
      w1_marker = race_dir / "worker_1.ready"
      deadline = time.time() + 4.0
      while not w1_marker.is_file() and time.time() < deadline:
        time.sleep(0.05)
      self.assertTrue(w1_marker.is_file(), "Worker 1 did not write its initial marker in time")

      w0_cmd = (
          f'source "{_STAGE_SCRIPT_PATH.as_posix()}" && '
          f'rm -f "{race_dir.as_posix()}"/worker_*.ready && '
          f'wait_for_workers_ready "{race_dir.as_posix()}" 2 0 att_race {barrier_epoch} 180 6 1'
      )
      w0_res = subprocess.run(["bash", "-c", w0_cmd], capture_output=True, text=True, env=env, check=False)
      w1_stdout, w1_stderr = w1_proc.communicate(timeout=10)
      self.assertEqual(w0_res.returncode, 0, msg=f"w0 failed: {w0_res.stdout}\n{w0_res.stderr}")
      self.assertEqual(w1_proc.returncode, 0, msg=f"w1 failed: {w1_stdout}\n{w1_stderr}")

  def test_stage_script_worker0_gcs_upload_and_nan_or_zero_loss_gate(self) -> None:
    """Verifies 3-stage wiring, worker-0-only canonical GCS archival, and NaN/zero-loss rejection."""
    self.assertTrue(os.access(_STAGE_SCRIPT_PATH, os.X_OK))

    tmp_dir = self.tmp_dir.as_posix()
    shim_bin = os.path.join(tmp_dir, "bin")
    os.makedirs(shim_bin, exist_ok=True)
    calls_log = os.path.join(tmp_dir, "python_calls.jsonl")
    gcloud_log = os.path.join(tmp_dir, "gcloud_calls.jsonl")

    shim_py = os.path.join(shim_bin, "python3")
    shim_code = f"""#!{sys.executable}
import json
import os
from pathlib import Path
import sys

if len(sys.argv) > 1 and sys.argv[1] == "-":
  os.execv({sys.executable!r}, [{sys.executable!r}] + sys.argv[1:])

with open({calls_log!r}, "a", encoding="utf-8") as f:
  print(json.dumps(sys.argv[1:]), file=f)

for arg in sys.argv[2:]:
  if arg.startswith("--summary_json="):
    summary_dest = Path(arg.split("=", 1)[1])
    summary_dest.parent.mkdir(parents=True, exist_ok=True)
    summary_dest.write_text(json.dumps({{"passed": True, "written_by": "shim"}}), encoding="utf-8")

joined = " ".join(sys.argv[1:])
if "train.py" in joined:
  for arg in sys.argv[2:]:
    if arg.startswith("metrics_file="):
      mpath = Path(arg.split("=", 1)[1])
      mpath.parent.mkdir(parents=True, exist_ok=True)
      loss_base = float("nan") if os.environ.get("SHIM_NAN_LOSS") == "1" else (0.0 if os.environ.get("SHIM_ZERO_LOSS") == "1" else 10.0)
      loss_step = 0.0 if os.environ.get("SHIM_ZERO_LOSS") == "1" else 0.1
      lines = [json.dumps({{"step": s, "learning/loss": loss_base - loss_step * s}}) for s in range(20)]
      mpath.write_text("\\n".join(lines) + "\\n", encoding="utf-8")

sys.exit(0)
"""
    Path(shim_py).write_text(shim_code, encoding="utf-8")
    os.chmod(shim_py, stat.S_IRWXU)

    shim_gcloud = os.path.join(shim_bin, "gcloud")
    gcloud_code = f"""#!{sys.executable}
import json
import os
import sys

with open({gcloud_log!r}, "a", encoding="utf-8") as f:
  print(json.dumps(sys.argv[1:]), file=f)

if os.environ.get("SHIM_GCLOUD_FAIL") == "1":
  sys.exit(9)
if os.environ.get("SHIM_STAGE_MOCK_MM") == "1" and len(sys.argv) >= 5 and sys.argv[2] == "cp" and sys.argv[3].endswith("mm_v3/*"):
  dst = sys.argv[4]
  os.makedirs(dst, exist_ok=True)
  open(os.path.join(dst, "L1.npz"), "wb").write(b"l1")
  open(os.path.join(dst, "M1.npz"), "wb").write(b"m1")
sys.exit(0)
"""
    Path(shim_gcloud).write_text(gcloud_code, encoding="utf-8")
    os.chmod(shim_gcloud, stat.S_IRWXU)

    mm_dir = os.path.join(tmp_dir, "mm_goldens")
    os.makedirs(mm_dir, exist_ok=True)
    Path(mm_dir, "L1.npz").write_bytes(b"mock_L1")

    base_env = os.environ.copy()
    base_env["PATH"] = f"{shim_bin}:{base_env['PATH']}"
    base_env["HF_CKPT_PATH"] = self.hf_ckpt_dir.as_posix()
    base_env["OUTPUT_DIR"] = os.path.join(tmp_dir, "out")
    base_env["GOLDEN_TEXT_PKL"] = os.path.join(tmp_dir, "golden_full.pkl")
    base_env["GOLDEN_MM_DIR"] = mm_dir
    base_env["STAGES"] = "scanned_logits,unscanned_logits,train_e2e"
    base_env.pop("WORKER_ID", None)
    base_env.pop("JOB_COMPLETION_INDEX", None)
    base_env.pop("TPU_WORKER_ID", None)

    proc = subprocess.run(
        ["bash", "-x", _STAGE_SCRIPT_PATH.as_posix()],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr} stdout={proc.stdout}")
    for stg in ("scanned_logits", "unscanned_logits", "train_e2e"):
      self.assertIn(f"=== STAGE {stg} START ", proc.stdout)
      self.assertIn(f"=== STAGE {stg} END ", proc.stdout)

    calls = [json.loads(line) for line in Path(calls_log).read_text(encoding="utf-8").splitlines()]
    self.assertEqual(len(calls), 3)
    for stage_call in calls:
      self.assertIn("source_checkpoint_layout=safetensors_dynamic", stage_call)
      self.assertIn("safetensors_dynamic_streaming=true", stage_call)
    self.assertEqual(calls[0][:2], ["-m", "tests.utils.deepseek_v41.logit_runner"])
    self.assertIn("scan_layers=true", calls[0])
    self.assertEqual(calls[1][:2], ["-m", "tests.utils.deepseek_v41.logit_runner"])
    self.assertIn("scan_layers=false", calls[1])
    for logit_call in calls[:2]:
      joined_logit = " ".join(logit_call)
      self.assertNotIn("--run_ds41_mm_audit", joined_logit)
      self.assertNotIn("--hf_checkpoint_dir_for_audit", joined_logit)
      self.assertNotIn("--export_orbax_dir", joined_logit)
      self.assertIn("--require_frozen_topk_gate=true", logit_call)
    self.assertTrue(any("train.py" in a for a in calls[2]))
    train_summary = json.loads((Path(base_env["OUTPUT_DIR"]) / "train_e2e_summary.json").read_text(encoding="utf-8"))
    self.assertTrue(train_summary["passed"])
    self.assertEqual(train_summary["expected_steps"], 20)
    self.assertEqual(train_summary["recorded_steps"], 20)

    # Default MM_GOLDEN_GCS_PREFIX and gs:// GOLDEN_TEXT_PKL stage once into OUTPUT_DIR across logit stages.
    gcs_stage_out = os.path.join(tmp_dir, "out_gcs_stage")
    Path(calls_log).write_text("", encoding="utf-8")
    Path(gcloud_log).write_text("", encoding="utf-8")
    gcs_stage_env = dict(base_env)
    gcs_stage_env.pop("GOLDEN_MM_DIR", None)
    gcs_stage_env.pop("MM_GOLDEN_GCS_PREFIX", None)
    gcs_stage_env.pop("GCS_LOG_PREFIX", None)
    gcs_stage_env["OUTPUT_DIR"] = gcs_stage_out
    gcs_stage_env["GOLDEN_TEXT_PKL"] = "gs://maxtext-deepseek/deepseek4.1-flash/golden/golden_full.pkl"
    gcs_stage_env["STAGES"] = "scanned_logits,unscanned_logits"
    res_gcs_stage = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=gcs_stage_env, capture_output=True, text=True, check=False
    )
    self.assertEqual(res_gcs_stage.returncode, 0, msg=f"stderr={res_gcs_stage.stderr}")
    gcloud_stage_calls = [json.loads(ln) for ln in Path(gcloud_log).read_text(encoding="utf-8").splitlines()]
    expected_text_dst = f"{gcs_stage_out}/golden_text/golden_full.pkl"
    expected_mm_dst = f"{gcs_stage_out}/golden_mm"
    self.assertEqual(
        gcloud_stage_calls,
        [
            ["storage", "cp", "gs://maxtext-deepseek/deepseek4.1-flash/golden/golden_full.pkl", expected_text_dst],
            ["storage", "cp", "gs://maxtext-deepseek/deepseek4.1-flash/golden/mm_v3/*", f"{expected_mm_dst}/"],
        ],
    )
    stage_py_calls = [json.loads(ln) for ln in Path(calls_log).read_text(encoding="utf-8").splitlines()]
    self.assertEqual(len(stage_py_calls), 2)
    for stage_call in stage_py_calls:
      self.assertIn(f"--golden_logits_path={expected_text_dst}", stage_call)
      self.assertIn(f"--mm_golden_logits_path={expected_mm_dst}/mm_logit.pkl", stage_call)
      self.assertIn("safetensors_dynamic_streaming=true", stage_call)

    # Non-zero TPU_WORKER_ID must upload only worker_<id>_* files and never write canonical train_e2e_summary.json.
    w1_out_dir = os.path.join(tmp_dir, "out_tpu_worker_1")
    Path(gcloud_log).write_text("", encoding="utf-8")
    w1_env = dict(base_env)
    w1_env["TPU_WORKER_ID"] = "1"
    w1_env["OUTPUT_DIR"] = w1_out_dir
    w1_env["STAGES"] = "scanned_logits,train_e2e"
    w1_env["GCS_LOG_PREFIX"] = "gs://example-bucket/ds41_w1_logs"
    res_w1 = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=w1_env, capture_output=True, text=True, check=False
    )
    self.assertEqual(res_w1.returncode, 0, msg=f"stderr={res_w1.stderr}")
    self.assertFalse((Path(w1_out_dir) / "train_e2e_summary.json").exists())
    w1_gcs_lines = Path(gcloud_log).read_text(encoding="utf-8").splitlines()
    w1_dsts = [json.loads(ln)[-1] for ln in w1_gcs_lines if ln.strip()]
    self.assertTrue(w1_dsts)
    self.assertTrue(
        all(Path(d).name.startswith("worker_1_") for d in w1_dsts),
        msg=f"Non-worker0 canonical upload: {w1_dsts}",
    )

    # Negative controls: failed gcloud, missing gcloud, invalid STAGES, missing GOLDEN_TEXT_PKL, NaN & zero losses.
    gcs_fail_env = dict(base_env)
    gcs_fail_env["STAGES"] = "scanned_logits"
    gcs_fail_env["GCS_LOG_PREFIX"] = "gs://example-bucket/ds41_mm_logs"
    gcs_fail_env["OUTPUT_DIR"] = os.path.join(tmp_dir, "out_gcs_fail")
    gcs_fail_env["SHIM_GCLOUD_FAIL"] = "1"
    res_gcs_fail = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=gcs_fail_env, capture_output=True, text=True, check=False
    )
    self.assertNotEqual(res_gcs_fail.returncode, 0)

    no_gcloud_bin = os.path.join(tmp_dir, "no_gcloud_bin")
    os.makedirs(no_gcloud_bin, exist_ok=True)
    os.symlink(shim_py, os.path.join(no_gcloud_bin, "python3"))
    for tool_name in ("dirname", "mkdir", "date", "tee"):
      resolved = shutil.which(tool_name)
      if resolved:
        os.symlink(resolved, os.path.join(no_gcloud_bin, tool_name))
    no_gcloud_env = dict(gcs_fail_env)
    no_gcloud_env.pop("SHIM_GCLOUD_FAIL", None)
    no_gcloud_env["PATH"] = no_gcloud_bin
    res_no_gcloud = subprocess.run(
        ["/bin/bash", _STAGE_SCRIPT_PATH.as_posix()], env=no_gcloud_env, capture_output=True, text=True, check=False
    )
    self.assertNotEqual(res_no_gcloud.returncode, 0)
    self.assertIn("gcloud was not found", res_no_gcloud.stderr)

    for bad_stages in ("unknown_stage", "scanned_logits, unscanned_logits"):
      bad_stage_env = dict(base_env)
      bad_stage_env["STAGES"] = bad_stages
      res_bad_st = subprocess.run(
          ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=bad_stage_env, capture_output=True, text=True, check=False
      )
      self.assertNotEqual(res_bad_st.returncode, 0)
      self.assertIn("ERROR: Invalid stage token", res_bad_st.stderr)

    missing_env = dict(base_env)
    del missing_env["GOLDEN_TEXT_PKL"]
    res_missing = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=missing_env, capture_output=True, text=True, check=False
    )
    self.assertNotEqual(res_missing.returncode, 0)
    self.assertNotIn("=== STAGE scanned_logits START ", res_missing.stdout)

    nan_out_dir = os.path.join(tmp_dir, "out_nan")
    nan_env = dict(base_env)
    nan_env["OUTPUT_DIR"] = nan_out_dir
    nan_env["STAGES"] = "train_e2e"
    nan_env["SHIM_NAN_LOSS"] = "1"
    res_nan = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=nan_env, capture_output=True, text=True, check=False
    )
    self.assertNotEqual(res_nan.returncode, 0, msg=res_nan.stderr)
    nan_summary = json.loads((Path(nan_out_dir) / "train_e2e_summary.json").read_text(encoding="utf-8"))
    self.assertFalse(nan_summary["passed"])
    self.assertFalse(nan_summary["all_losses_finite"])

    zero_out_dir = os.path.join(tmp_dir, "out_zero")
    res_zero = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()],
        env={**nan_env, "OUTPUT_DIR": zero_out_dir, "SHIM_NAN_LOSS": "0", "SHIM_ZERO_LOSS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertNotEqual(res_zero.returncode, 0)
    zero_summary = json.loads((Path(zero_out_dir) / "train_e2e_summary.json").read_text(encoding="utf-8"))
    self.assertFalse(zero_summary["passed"])

    # Opt-in masked_prefill keeps default STAGES unchanged, stages gs:// goldens, sets streaming=true, symlinks M*.npz.
    mp_out = os.path.join(tmp_dir, "out_masked_prefill")
    Path(calls_log).write_text("", encoding="utf-8")
    Path(gcloud_log).write_text("", encoding="utf-8")
    mp_env = dict(base_env, OUTPUT_DIR="out_masked_prefill", STAGES="masked_prefill", SHIM_STAGE_MOCK_MM="1")
    for k in ("GOLDEN_MM_DIR", "MM_GOLDEN_GCS_PREFIX", "GCS_LOG_PREFIX", "GOLDEN_PREFILL_TEXT_PKL", "TIE_BRANCH_DIR"):
      mp_env.pop(k, None)
    res_mp = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], cwd=tmp_dir, env=mp_env, capture_output=True, text=True, check=False
    )
    self.assertEqual(res_mp.returncode, 0, msg=f"stderr={res_mp.stderr}")
    mp_gc = [json.loads(ln) for ln in Path(gcloud_log).read_text(encoding="utf-8").splitlines()]
    self.assertEqual(
        mp_gc,
        [
            [
                "storage",
                "cp",
                "gs://maxtext-deepseek/deepseek4.1-flash/golden/prefill_v2/prefill_goldens_v2.pkl",
                "out_masked_prefill/golden_prefill_text/prefill_goldens_v2.pkl",
            ],
            ["storage", "cp", "gs://maxtext-deepseek/deepseek4.1-flash/golden/mm_v3/*", "out_masked_prefill/golden_mm/"],
        ],
    )
    mp_py = [json.loads(ln) for ln in Path(calls_log).read_text(encoding="utf-8").splitlines()]
    self.assertEqual(len(mp_py), 1)
    self.assertEqual(mp_py[0][:2], ["-m", "tests.utils.deepseek_v41.masked_prefill_runner"])
    self.assertIn("safetensors_dynamic_streaming=true", mp_py[0])
    self.assertIn("--golden_logits_path=out_masked_prefill/golden_prefill_text/prefill_goldens_v2.pkl", mp_py[0])
    self.assertIn("--mm_golden_dir=out_masked_prefill/masked_prefill_mm_m_only", mp_py[0])
    self.assertIn("--tie_branch_dir=gs://maxtext-deepseek/deepseek4.1-flash/prefill_goldens_v2_alt_branches", mp_py[0])
    self.assertTrue((Path(mp_out, "masked_prefill_mm_m_only", "M1.npz")).exists())
    self.assertFalse((Path(mp_out, "masked_prefill_mm_m_only", "L1.npz")).exists())

    res_bad_rt = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()],
        cwd=tmp_dir,
        env={**mp_env, "OUTPUT_DIR": "out_bad_rt", "RUN_TEXT_PREFILL": "true"},
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertNotEqual(res_bad_rt.returncode, 0)
    self.assertIn("Invalid RUN_TEXT_PREFILL=true", res_bad_rt.stderr)

    def_out = os.path.join(tmp_dir, "out_default_stages")
    Path(calls_log).write_text("", encoding="utf-8")
    def_env = dict(base_env, OUTPUT_DIR=def_out)
    def_env.pop("STAGES", None)
    res_def = subprocess.run(
        ["bash", _STAGE_SCRIPT_PATH.as_posix()], env=def_env, capture_output=True, text=True, check=False
    )
    self.assertEqual(res_def.returncode, 0, msg=f"stderr={res_def.stderr}")
    def_py = [json.loads(ln) for ln in Path(calls_log).read_text(encoding="utf-8").splitlines()]
    self.assertEqual(len(def_py), 3)
    self.assertFalse(any("masked_prefill_runner" in " ".join(c) for c in def_py))


if __name__ == "__main__":
  unittest.main()
