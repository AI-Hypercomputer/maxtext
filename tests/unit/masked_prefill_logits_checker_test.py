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

"""CPU unit tests for masked_prefill_runner multi-host coordination, collectives, and exit codes."""

# pylint: disable=protected-access

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import pickle
import re
import tempfile
import types
import unittest
from unittest import mock

import jax
import numpy as np
import pytest

from tests.utils.deepseek_v41 import masked_prefill_runner as checker

pytestmark = pytest.mark.cpu_only
_BARE_NONFINITE_RE = re.compile(r"\b(?:NaN|Infinity|-Infinity)\b")


def _strict_json_loads(raw: str):
  """Parses JSON while rejecting non-standard NaN/Infinity constants."""
  return json.loads(raw, parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(f"Bad JSON constant: {tok}")))


def _sample_args(gp: str, out_json: str = "", out_jsonl: str = "", **kw):
  """Builds minimal test_args namespace for `_run_golden_masked_prefill`."""
  z = dict.fromkeys(("mm_golden_dir", "gcs_output_logits_path", "thresholds_json", "tie_branch_dir"), "")
  b = dict.fromkeys(
      ("require_frozen_topk_gate", "allow_reference_tie_branches", "skip_first_token", "run_hf_model"), False
  )
  n = dict.fromkeys(("token_size", "atol", "clip_logits_epsilon"), None)
  d = {"golden_logits_path": gp, "output_json": out_json, "output_logits_path": out_jsonl, "max_images_per_sample": 4}
  v = {"tie_branch_max_ulp": 8.0, "max_kl_div": 0.08, "min_cos_sim": 0.999, "enforce_length_bucket_gates": True}
  return types.SimpleNamespace(**{**z, **b, **n, **d, **v, **kw})


def _sample_cfg():
  """Builds minimal model config namespace."""
  c = {"logical_axis_rules": None, "vocab_size": 16, "max_target_length": 8, "global_batch_size_to_train_on": 2}
  return types.SimpleNamespace(**c, mesh_axes=("data",), ds41_image_token_id=15)


def _mm_entry(name: str, gold: np.ndarray, **extra):
  """Builds a minimal multimodal golden entry dictionary."""
  a = {"name": name, "tokens": [1, 15, 2, 3], "logits": gold, "token_types": np.array([-1, 1, -1, -1], np.int32)}
  return {**a, "patches": np.zeros((1, 4, 8), np.float32), "image_masks": np.ones((1,), np.int32), **extra}


@contextlib.contextmanager
def _mock_runner_deps(step_fn, *, full_main: bool = True, log_spy: bool = False):
  """Patches model/tokenizer/mesh/eval dependencies for CPU unit tests."""
  kw = {"make_eval_step_nnx": lambda *a: (step_fn, None), "get_top_k_tokens_scores": lambda *a, **k: []}
  kw["compare_top_tokens"] = lambda **k: {"overlap_count": 10}
  if full_main:
    kw["init_maxtext_model"] = lambda _c, _m, preloaded_model=None: preloaded_model
    kw["load_tokenizer"] = lambda *a, **k: mock.MagicMock()
  p_m = mock.patch.object(checker.maxtext_utils, "create_device_mesh", return_value=np.array([jax.devices()[0]]))
  p_l = mock.patch.object(checker.max_logging, "log", wraps=checker.max_logging.log)
  with mock.patch.multiple(checker.fplc, **kw), p_m, p_l as m_log:
    yield m_log if log_spy else None


class MaskedPrefillRunnerTest(unittest.TestCase):
  """Tests collectives, rank-0 keying, exit code 42, FrozenTopK dispatch, strict JSON, and empty-source guards."""

  def test_real_collectives_and_non_zero_process_index_keying(self):
    """Frees device arrays via real allgather and skips rank-0 eval when process_index != 0 (Cloud TPU worker env)."""
    devs = jax.devices()
    sh = jax.sharding.NamedSharding(jax.sharding.Mesh(devs, ("data",)), jax.sharding.PartitionSpec("data"))
    raw = jax.device_put(np.ones((4, 6, 16), dtype=np.float32), sh)
    gathered, rps = checker._gather_and_free_logits(raw, 4)
    self.assertEqual((gathered.shape, rps, raw.is_deleted()), ((4, 4, 16), 4 // len(devs), True))
    self.assertEqual((checker._sync_any_host_failed(False), checker._sync_any_host_failed(True)), (False, True))

    with tempfile.TemporaryDirectory() as td:
      gp, out_json = os.path.join(td, "g.pkl"), os.path.join(td, "summary.json")
      Path(gp).write_bytes(pickle.dumps([{"name": "s0", "tokens": [1, 2, 3, 4], "logits": np.ones((4, 16), np.float32)}]))
      fake, mm = np.ones((2, 4, 16), dtype=np.float32), mock.MagicMock()
      cfg, p_kw = _sample_cfg(), {"_gather_and_free_logits": mock.DEFAULT, "_sync_any_host_failed": mock.DEFAULT}
      p_e = mock.patch.dict(os.environ, {"TPU_WORKER_ID": "0"})
      p_i = mock.patch.object(jax, "process_index", return_value=1)
      with p_e, _mock_runner_deps(lambda *a: fake, full_main=False), p_i, mock.patch.multiple(checker, **p_kw) as ms:
        with mock.patch.object(checker.masked_prefill_sample_eval, "evaluate_sample_on_rank0") as m_rank0:
          m_g, m_s = ms["_gather_and_free_logits"], ms["_sync_any_host_failed"]
          m_g.return_value, m_s.return_value = (fake, 1), False
          res0 = checker._run_golden_masked_prefill(cfg, _sample_args(gp, out_json), mm, mm, None)
          self.assertEqual((res0, m_g.call_count), ([], 2))
          m_rank0.assert_not_called()
          self.assertTrue(m_s.call_count >= 3 and not os.path.exists(out_json))
          m_s.side_effect = [False, True]
          with self.assertRaisesRegex(RuntimeError, "Rank 0 failed evaluating sample"):
            checker._run_golden_masked_prefill(cfg, _sample_args(gp), mm, mm, None)

  def test_rank0_e2e_summary_real_exit_42_ftk_dispatch_and_summary_io_guard(self):
    """Exercises real rank-0 eval, exit 42 without mocking main, FrozenTopK dispatch, and summary I/O barrier."""
    with tempfile.TemporaryDirectory() as td:
      gp, empty_gp = os.path.join(td, "g.pkl"), os.path.join(td, "empty.jsonl")
      out_json, out_jsonl = os.path.join(td, "summary.json"), os.path.join(td, "reports.jsonl")
      Path(empty_gp).write_text("", encoding="utf-8")
      np.random.seed(5)
      gold, mm, cfg = np.random.randn(4, 16).astype(np.float32), mock.MagicMock(), _sample_cfg()
      Path(gp).write_bytes(pickle.dumps([{"name": "s0", "tokens": [1, 2, 3, 4], "logits": gold}]))
      batch_ok, args = np.broadcast_to(gold[None], (2, 4, 16)).copy(), _sample_args(gp, out_json, out_jsonl)
      with _mock_runner_deps(lambda st, *a: batch_ok):
        checker.run_checker(cfg, args, preloaded_model=mm)
        summary = _strict_json_loads(Path(out_json).read_text(encoding="utf-8"))
        self.assertTrue(summary["passed"] and summary["num_samples"] == 1 and Path(out_jsonl).exists())
        checker.run_checker(cfg, _sample_args(gp, out_json, out_jsonl, token_size=8), preloaded_model=mm)
        batch_ok[:, 0, 0] += 10.0
        with self.assertRaises(SystemExit) as cm:
          checker.run_checker(cfg, args, preloaded_model=mm)
        self.assertEqual(cm.exception.code, 42)
        with self.assertRaisesRegex(ValueError, "No golden entries loaded"):
          checker._run_golden_masked_prefill(cfg, _sample_args(empty_gp), mm, mm, None)

      ftk_gp = os.path.join(td, "ftk.pkl")
      e_ftk = {"ref_topk_experts": np.zeros((1, 4, 2), np.int32), "ref_indexer_topk": np.zeros((1, 4, 2), np.int32)}
      Path(ftk_gp).write_bytes(pickle.dumps([_mm_entry("s_ftk", gold, **e_ftk, ref_indexer_layer_ids=[0])]))
      batch_good = np.broadcast_to(gold[None], (2, 4, 16)).copy()
      ftk_args = _sample_args(ftk_gp, out_json, require_frozen_topk_gate=True)
      p_ftk = mock.patch.object(checker.deepseek_v41_frozen_topk, "run_frozen_topk_forward_nnx", return_value=batch_good)
      p_sync = mock.patch.object(checker, "_sync_any_host_failed", wraps=checker._sync_any_host_failed)
      se_m = checker.masked_prefill_sample_eval
      fails = ((checker, "_build_masked_prefill_summary", OSError), (se_m, "evaluate_sample_on_rank0", ValueError))
      with _mock_runner_deps(lambda st, *a: batch_good, full_main=False), p_ftk as m_ftk, p_sync as m_sync:
        for tgt, attr, exc in fails:
          m_sync.reset_mock()
          with mock.patch.object(tgt, attr, side_effect=exc("boom")), self.assertRaisesRegex(exc, "boom"):
            checker._run_golden_masked_prefill(cfg, ftk_args, mm, mm, None)
          self.assertIn(mock.call(True), m_sync.call_args_list)
        self.assertEqual(m_ftk.call_count, 4)

  def test_rerun_nan_failure_strict_json_and_empty_source_guards(self):
    """Rerun NaN emits strict JSON/JSONL + exit 42; non-finite image stays non-gating; empty sources fail before forward."""
    with tempfile.TemporaryDirectory() as td:
      gp, oj, ojl = os.path.join(td, "g.pkl"), os.path.join(td, "sum.json"), os.path.join(td, "rep.jsonl")
      np.random.seed(7)
      gold, mm, cfg = np.random.randn(4, 16).astype(np.float32), mock.MagicMock(), _sample_cfg()
      Path(gp).write_bytes(pickle.dumps([{"name": "s_nan", "tokens": [1, 2, 3, 4], "logits": gold}]))
      run1, run2 = np.broadcast_to(gold[None], (2, 4, 16)).copy(), np.broadcast_to(gold[None], (2, 4, 16)).copy()
      run2[1, 0, 0] = np.nan
      steps = iter((run1, run2))
      with _mock_runner_deps(lambda *_a: next(steps), log_spy=True) as m_log, self.assertRaises(SystemExit) as cm:
        checker.run_checker(cfg, _sample_args(gp, oj, ojl), preloaded_model=mm)
      self.assertEqual(cm.exception.code, 42)
      raw_s, raw_jl = Path(oj).read_text(encoding="utf-8"), Path(ojl).read_text(encoding="utf-8")
      rlogs = [str(c.args[0]) for c in m_log.call_args_list if c.args and str(c.args[0]).startswith("MASKED_PREFILL_")]
      self.assertIsNone(_BARE_NONFINITE_RE.search("\n".join((raw_s, raw_jl, *rlogs))))
      summary, rows = _strict_json_loads(raw_s), [_strict_json_loads(ln) for ln in raw_jl.splitlines() if ln.strip()]
      parsed = [_strict_json_loads(m.split(": ", 1)[1]) for m in rlogs]
      pfxs = [m.split(":", 1)[0].removeprefix("MASKED_PREFILL_") for m in rlogs]
      self.assertEqual(pfxs, ["SAMPLE_METRICS", "SAMPLE_REPORT", "SUMMARY"])
      self.assertTrue(not summary["passed"] and "samples[0].metrics.rerun_max_abs_diff" in summary["non_finite_reason"])
      for rep in (*parsed[:2], summary["samples"][0], rows[0]["report"]):
        m, bdp = rep["metrics"], rep["gates"]["batch_determinism_pass"]
        self.assertFalse(any((rep["passed"], bdp, m["rerun_bitwise_identical"], m["rerun_argmax_identical"])))
        self.assertIn("all_positions.batch_determinism_pass=False", rep["failure_reasons"])
        self.assertEqual((m["rerun_max_abs_diff"], rep["non_finite_fields"]), (None, ["metrics.rerun_max_abs_diff"]))
        self.assertIn("metrics.rerun_max_abs_diff", rep["non_finite_reason"])

      mm_gp, mm_batch = os.path.join(td, "mm.pkl"), np.broadcast_to(gold[None], (2, 4, 16)).copy()
      Path(mm_gp).write_bytes(pickle.dumps([_mm_entry("m_img_nan", gold)]))
      mm_batch[:, 1, :] = np.nan
      with _mock_runner_deps(lambda *a: mm_batch):
        checker.run_checker(cfg, _sample_args(mm_gp, oj, ojl), preloaded_model=mm)
      s_im = _strict_json_loads(Path(oj).read_text(encoding="utf-8"))["samples"][0]
      st = s_im["image_positions_metrics"]["status"]
      self.assertEqual((s_im["passed"], st, "non_finite_fields" in s_im), (True, "unavailable", False))

      empty_pkl, mm_dir = os.path.join(td, "empty.pkl"), os.path.join(td, "mm_dir")
      os.makedirs(mm_dir, exist_ok=True)
      Path(empty_pkl).write_bytes(pickle.dumps([]))
      np.savez(os.path.join(mm_dir, "M0.npz"), **_mm_entry("M0", gold, sample_id=np.array("M0")))
      fwd_calls = []
      with _mock_runner_deps(lambda *a: fwd_calls.append(1) or run1):
        with self.assertRaisesRegex(ValueError, "No golden entries loaded"):
          checker.main(cfg, _sample_args(empty_pkl, oj, mm_golden_dir=mm_dir), preloaded_model=mm)
        self.assertEqual(fwd_calls, [])
        checker.run_checker(cfg, _sample_args("", oj, ojl, mm_golden_dir=mm_dir), preloaded_model=mm)
      mm_only = _strict_json_loads(Path(oj).read_text(encoding="utf-8"))
      nt, nm = mm_only["text_only_summary"]["num_samples"], mm_only["multimodal_summary"]["num_samples"]
      self.assertEqual((mm_only["passed"], nt, nm), (True, 0, 1))

  def test_run_hf_model_thresholds_guard_and_manifest_fail_closed(self):
    """Rejects non-empty --thresholds_json with --run_hf_model, allows None, and aborts on rank-0 validation failure."""
    mm = mock.MagicMock()
    with mock.patch.object(checker.fplc, "main", return_value="hf_ok") as m_hf:
      self.assertEqual(checker.main(mm, types.SimpleNamespace(run_hf_model=True, thresholds_json=None)), "hf_ok")
      m_hf.assert_called_once()
    with self.assertRaisesRegex(ValueError, "not supported with --run_hf_model"):
      checker.main(mm, types.SimpleNamespace(run_hf_model=True, thresholds_json="/tmp/t.json"))
    args = _sample_args("", allow_reference_tie_branches=True, tie_branch_dir="gs://missing/alt")
    p_s = mock.patch.object(checker, "_sync_any_host_failed", return_value=True)
    with mock.patch.object(jax, "process_index", return_value=1), p_s:
      with self.assertRaisesRegex(RuntimeError, "manifest validation failed"):
        checker._run_golden_masked_prefill(mm, args, mm, mm, None)


if __name__ == "__main__":
  unittest.main()
