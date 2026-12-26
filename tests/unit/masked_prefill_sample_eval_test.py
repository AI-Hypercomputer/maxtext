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

"""CPU unit tests for batch-slot determinism and rank-0 sample evaluation scoping."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pytest

from tests.utils.deepseek_v41 import masked_prefill_gates as gates
from tests.utils.deepseek_v41 import masked_prefill_sample_eval as se
from tests.utils.deepseek_v41 import tie_branch_loader as tbl

pytestmark = pytest.mark.cpu_only


class MaskedPrefillSampleEvalTest(unittest.TestCase):
  """Tests rerun/drift negative controls, MM text-only scoping, and copy selection."""

  def setUp(self):
    super().setUp()
    tbl.clear_tie_branch_cache()
    self.tmp_dir = tempfile.mkdtemp(prefix="sample_eval_test_")
    self.cfg = gates.load_masked_prefill_thresholds()

  def tearDown(self):
    tbl.clear_tie_branch_cache()
    shutil.rmtree(self.tmp_dir, ignore_errors=True)
    super().tearDown()

  def _args(self, *, allow_tie: bool = False, tie_dir: object = False, atol: float | None = None):
    """Builds minimal CLI namespace for sample evaluation tests."""
    dir_v = self.tmp_dir if tie_dir is False else tie_dir
    base_d = {"max_kl_div": 0.08, "min_cos_sim": 0.999, "enforce_length_bucket_gates": True, "tie_branch_max_ulp": 8.0}
    extra_d = {"clip_logits_epsilon": None, "atol": atol, "output_logits_path": "", "tie_branch_dir": dir_v}
    return types.SimpleNamespace(**base_d, **extra_d, allow_reference_tie_branches=allow_tie)

  def _eval(self, name: str, batch: np.ndarray, golden: np.ndarray, **opts):
    """Runs `evaluate_sample_on_rank0` with mocked tokenizer top-k lookup."""
    ids = np.arange(8, dtype=np.int32)[None, :]
    seg_arr = np.ones((1, 8), dtype=np.int32) if opts.get("seg") is None else opts["seg"]
    ta = self._args(allow_tie=opts.get("allow_tie", False), tie_dir=opts.get("tie_dir", False), atol=opts.get("atol"))
    k1 = {"idx": 0, "sample_name": name, "dp": {}, "thresholds_cfg": self.cfg, "full_train_logits": batch}
    rerun = batch.copy() if opts.get("rerun") is None else opts["rerun"]
    k2 = {"rerun_train_logits": rerun, "rows_per_batch_shard": 2, "ids": ids, "decoder_segment_ids": seg_arr}
    k3 = {"golden_logits": golden, "seq_len": 8, "token_size": 8, "start_index": 0, "cos_diag": False}
    k4 = {"is_mm": opts.get("is_mm", False), "tt_full": opts.get("tt"), "tokenizer": mock.MagicMock(), "test_args": ta}
    with mock.patch.object(se.fplc, "get_top_k_tokens_scores", return_value=[]):
      with mock.patch.object(se.fplc, "compare_top_tokens", return_value={"overlap_count": 10}):
        return se.evaluate_sample_on_rank0(**k1, **k2, **k3, **k4)[0]

  def test_rerun_perturbation_and_row_mean_drift_negative_controls(self):
    """Single-element rerun change, >1e-4 mean drift, and sparse nonzero-copy atol violation fail."""
    with self.assertRaisesRegex(ValueError, "non-empty 3D"):
      se.check_batch_slot_determinism(np.zeros((2, 0, 32)), 0, 32, rerun_train_logits=np.zeros((2, 0, 32)))
    np.random.seed(7)
    base = np.random.randn(1, 8, 32).astype(np.float32)
    run1 = np.broadcast_to(base, (4, 8, 32)).copy()
    bad_rerun = run1.copy()
    bad_rerun[1, 3, 5] = np.nextafter(bad_rerun[1, 3, 5], np.float32(1e6))
    res_r = se.check_batch_slot_determinism(run1, 8, 32, rows_per_batch_shard=2, rerun_train_logits=bad_rerun)
    self.assertFalse(res_r["passed"] or res_r["rerun_bitwise_identical"])

    drifted = run1.copy()
    drifted[1:] += 0.002
    res_d = se.check_batch_slot_determinism(drifted, 8, 32, rows_per_batch_shard=2, rerun_train_logits=drifted.copy())
    self.assertFalse(res_d["passed"])
    self.assertGreater(res_d["mean_batch_diff"], 1e-4)

    g_at = base[0]
    b_sh = np.broadcast_to((g_at + 0.01)[None], (4, 8, 32)).copy()
    self.assertTrue(self._eval("s_atol", b_sh, g_at)["passed"])
    rec_at = self._eval("s_atol", b_sh, g_at, atol=1e-3)
    self.assertFalse(rec_at["passed"] or rec_at["gates"]["l_inf_pass"])
    self.assertIn("all_positions.l_inf_pass=False", rec_at["failure_reasons"])

    b_sp = np.broadcast_to(g_at[None], (4, 8, 32)).copy()
    b_sp[1, 3, 5] += 0.01
    rec_sp = self._eval("s_atol_c1", b_sp, g_at, atol=1e-3)
    self.assertFalse(rec_sp["passed"] or rec_sp["gates"]["l_inf_pass"])
    self.assertLess(rec_sp["metrics"]["mean_batch_diff"], 1e-4)
    self.assertIn("all_positions.l_inf_pass=False", rec_sp["failure_reasons"])
    self.assertTrue(any("l_inf_copy_1=" in r for r in rec_sp["failure_reasons"]))

  def test_mm_scopes_gates_strictly_on_text_positions_not_image_positions(self):
    """MM evaluation scopes gates to text tokens, checks copy-1 atol, and skips degenerate image metrics."""
    np.random.seed(11)
    golden = np.random.randn(8, 32).astype(np.float32)
    seg = np.array([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=np.int32)
    tt = np.array([-1, -1, 5, 5, -1, -1, -1, -1], dtype=np.int32)
    batch = np.broadcast_to(golden[None], (4, 8, 32)).copy()
    batch[:, 2:4, 0] += 8.0
    rec_ok = self._eval("M1_test", batch, golden, seg=seg, tt=tt, is_mm=True)
    self.assertTrue(rec_ok["passed"])
    self.assertGreater(rec_ok["image_positions_metrics"]["max_kl"], 0.1)

    b_mm_sp = np.broadcast_to(golden[None], (4, 8, 32)).copy()
    b_mm_sp[1, 1, 5] += 0.01
    rec_mm_sp = self._eval("M1_atol_c1", b_mm_sp, golden, seg=seg, tt=tt, is_mm=True, atol=1e-3)
    self.assertFalse(rec_mm_sp["passed"] or rec_mm_sp["gates"]["l_inf_pass"])
    self.assertLess(rec_mm_sp["metrics"]["mean_batch_diff"], 1e-4)
    self.assertIn("text_positions.l_inf_pass=False", rec_mm_sp["failure_reasons"])
    self.assertTrue(any("l_inf_copy_1=" in r for r in rec_mm_sp["failure_reasons"]))

    b_fin = np.broadcast_to(golden[None], (4, 8, 32)).copy()
    b_zero_img, b_nan_c1, r_nan = b_fin.copy(), b_fin.copy(), b_fin.copy()
    b_zero_img[:, 2:4, :] = 0.0
    b_nan_c1[1, 2, 0], r_nan[2, 3, 1] = np.nan, np.nan
    for tag, run_b, run_r, sub in (
        ("M1_zero_img", b_zero_img, b_zero_img.copy(), "Logits collapsed"),
        ("M1_nan_c1", b_nan_c1, b_nan_c1.copy(), "Non-finite"),
        ("M1_nan_rerun", b_fin, r_nan, "Non-finite"),
    ):
      rec_d = self._eval(tag, run_b, golden, seg=seg, tt=tt, is_mm=True, rerun=run_r)
      img_m = rec_d["image_positions_metrics"]
      self.assertTrue(rec_d["passed"] and img_m["status"] == "unavailable" and img_m["reason"].strip())
      self.assertIn(sub, img_m["reason"])
      json.dumps(rec_d, allow_nan=False)
    b_zero_txt = b_zero_img.copy()
    b_zero_txt[:, [0, 1, 4, 5], :] = 0.0
    with self.assertRaisesRegex(AssertionError, "Logits collapsed"):
      self._eval("M1_zero_txt", b_zero_txt, golden, seg=seg, tt=tt, is_mm=True)

    bad_text = batch.copy()
    bad_text[:, 1, 0] += 5.0
    rec_bad = self._eval("M1_test", bad_text, golden, seg=seg, tt=tt, is_mm=True, tie_dir=None)
    self.assertFalse(rec_bad["passed"])
    self.assertIn("text_positions.max_kl_pass=False", rec_bad["failure_reasons"])
    _, _, raw, m_raw = self._make_branch_fixture(29, "s0_mm", "sample_0")
    blobs = {"alt/s0_mm.npz": raw, "alt/tie_branches_manifest.json": m_raw}
    with mock.patch.object(tbl, "storage", mock.MagicMock(Client=mock.MagicMock(return_value=self._mock_gs(blobs)))):
      mm_tie = self._eval("M1_test", batch, golden, seg=seg, tt=tt, is_mm=True, allow_tie=True, tie_dir="gs://mock/alt")
      self.assertTrue(mm_tie["passed"] and mm_tie["metrics"]["lazy_skipped_download"])
    g_m, br_m, raw_m, m_m = self._make_branch_fixture(31, "s0_mm_br", "M1_test", pos=1)
    Path(self.tmp_dir, "s0_mm_br.npz").write_bytes(raw_m)
    Path(self.tmp_dir, "tie_branches_manifest.json").write_bytes(m_m)
    b_sel = np.broadcast_to(br_m[None], (4, 8, 32)).copy()
    b_sel[2] = g_m
    b_sel[:, 2:4, 0] += 8.0
    rec_sel = self._eval("M1_test", b_sel, g_m, seg=seg, tt=tt, is_mm=True, allow_tie=True)
    self.assertTrue(rec_sel["passed"] and rec_sel["primary_matched_copies"] == [2] and rec_sel["max_kl"] < 1e-6)

  def _make_branch_fixture(self, seed: int, tag: str, sample: str, *, pos: int = 2):
    """Builds `(golden, branch, npz_bytes, manifest_bytes)` for local or mocked gs:// tests."""
    np.random.seed(seed)
    golden = np.random.randn(8, 32).astype(np.float32)
    branch = golden.copy()
    branch[pos, :10] += 2.0
    buf = io.BytesIO()
    np.savez(buf, tie_flip_logits=branch, tie_flip_sites=np.array([[6, pos, 10, 20]], dtype=np.int32))
    raw = buf.getvalue()
    entry_a = {"branch_id": tag, "site_tag": tag, "sample": sample, "layer": 6, "pos": pos, "file": f"{tag}.npz"}
    entry_b = {"sha256": hashlib.sha256(raw).hexdigest(), "generator_commit": "abc123", "experts": [10, 20]}
    m_raw = json.dumps({tag: {**entry_a, **entry_b, "num_swapped_sites": 1, "gap_ulp": 2.0}}).encode("utf-8")
    return golden, branch, raw, m_raw

  def _mock_gs(self, blobs: dict[str, bytes]):
    """Builds a mock GCS client serving `blobs`."""
    c = mock.MagicMock()
    c.bucket.return_value.blob.side_effect = lambda n: mock.MagicMock(
        exists=mock.MagicMock(return_value=n in blobs),
        download_to_filename=mock.MagicMock(side_effect=lambda dst: Path(dst).write_bytes(blobs[n])),
    )
    return c

  def test_copy0_on_tie_branch_selects_primary_copy_for_parity(self):
    """Selects a primary-matching copy when copy 0 hits an alternate MoE router near-tie reference."""
    golden, branch, raw, m_raw = self._make_branch_fixture(19, "s0_br", "sample_0")
    Path(self.tmp_dir, "s0_br.npz").write_bytes(raw)
    Path(self.tmp_dir, "tie_branches_manifest.json").write_bytes(m_raw)
    batch = np.broadcast_to(branch[None], (4, 8, 32)).copy()
    batch[2] = golden
    rec = self._eval("sample_0", batch, golden, allow_tie=True)
    self.assertTrue(rec["passed"] and rec["primary_matched_copies"] == [2] and rec["max_kl"] < 1e-6)

  def test_lazy_gs_tie_branch_pass_and_fail_negative_control(self):
    """Through lazy gs://, a copy matching an MoE router near-tie branch passes while an unmatched copy fails."""
    golden, branch, raw, m_raw = self._make_branch_fixture(23, "s0_gs", "sample_0")
    blobs = {"alt/s0_gs.npz": raw, "alt/tie_branches_manifest.json": m_raw}
    gs_dir = "gs://mock-bucket/alt"
    with mock.patch.object(tbl, "storage", mock.MagicMock(Client=mock.MagicMock(return_value=self._mock_gs(blobs)))):
      ok_batch = np.broadcast_to(golden[None], (4, 8, 32)).copy()
      ok_batch[1] = branch
      rec_ok = self._eval("sample_0", ok_batch, golden, allow_tie=True, tie_dir=gs_dir)
      self.assertTrue(rec_ok["passed"] and rec_ok["primary_matched_copies"] == [0, 2, 3])
      self.assertEqual(rec_ok["tie_branch_matched_copies"], [1])
      self.assertTrue(self._eval("sample_0", ok_batch, golden, allow_tie=True, tie_dir=gs_dir, atol=1e-3)["passed"])
      self.assertEqual(list(tbl._get_tie_branch_cache_dir().glob("*.npz")), [])  # pylint: disable=protected-access
      bad_batch = ok_batch.copy()
      bad_batch[1, :, 0] += 10.0
      self.assertFalse(self._eval("sample_0", bad_batch, golden, allow_tie=True, tie_dir=gs_dir)["passed"])


if __name__ == "__main__":
  unittest.main()
