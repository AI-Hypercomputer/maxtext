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

"""CPU unit tests for Rule A-prime tie-branch attribution and lazy gs:// screening."""

# pylint: disable=protected-access

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest

from tests.utils.deepseek_v41 import tie_branch_loader as tbl
from tests.utils.deepseek_v41 import tie_branch_matcher as tbm

pytestmark = pytest.mark.cpu_only


_GK = {"max_kl": 0.05, "mean_kl": 0.005, "top1_agreement": 0.999}
_GATES = {**_GK, "p95_kl": 0.01, "p99_kl": 0.02, "mean_cos_sim": 0.9999}


def _save_branch_dir(tmp_dir: str, specs: list[tuple[str, np.ndarray, float, list[int]]]) -> dict[str, bytes]:
  """Writes branch `.npz` files and `tie_branches_manifest.json`, returning raw GCS blob bytes."""
  blobs, manifest = {}, {}
  for tag, logits, gap, exps in specs:
    buf = io.BytesIO()
    np.savez(buf, tie_flip_logits=logits, tie_flip_sites=np.array([[6, 562, exps[0], exps[1]]], dtype=np.int32))
    raw, fname = buf.getvalue(), f"{tag}.npz"
    blobs[f"alt/{fname}"] = raw
    Path(tmp_dir, fname).write_bytes(raw)
    m_base = {"sample": "sample_1_prose", "layer": 6, "pos": 562, "generator_commit": "deadbeef1234"}
    m_id = {"branch_id": tag, "site_tag": tag, "file": fname, "sha256": hashlib.sha256(raw).hexdigest()}
    manifest[tag] = {**m_base, **m_id, "num_swapped_sites": 1, "experts": exps, "gap_ulp": gap}
  manifest_raw = json.dumps(manifest).encode("utf-8")
  blobs["alt/tie_branches_manifest.json"] = manifest_raw
  Path(tmp_dir, "tie_branches_manifest.json").write_bytes(manifest_raw)
  return blobs


class TieBranchMatcherTest(unittest.TestCase):
  """Tests Rule A-prime verdicts, closest attribution, non-KL fallback, empty guards, and lazy gs:// loading."""

  def setUp(self):
    """Creates synthetic primary/branch logits and local manifest fixture."""
    super().setUp()
    tbl.clear_tie_branch_cache()
    self.tmp_dir = tempfile.mkdtemp(prefix="tie_matcher_test_")
    np.random.seed(42)
    self.primary = np.random.randn(16, 256).astype(np.float32)
    self.branch = self.primary.copy()
    self.branch[5, 10:20] += 2.0
    self.blobs = _save_branch_dir(self.tmp_dir, [("s1_L06_pos562", self.branch, 2.0, [158, 107])])

  def tearDown(self):
    tbl.clear_tie_branch_cache()
    shutil.rmtree(self.tmp_dir, ignore_errors=True)
    super().tearDown()

  def _screen(self, batch: np.ndarray, *, tie_dir: str | None = None, primary=None, **kw):
    """Runs `screen_and_attribute_copies` against fixture gates."""
    base = {
        "allow_reference_tie_branches": True,
        "tie_branch_dir": tie_dir or self.tmp_dir,
        "sample_name": "sample_1_prose",
        "primary_golden_logits": self.primary if primary is None else primary,
        "bucket_gates": _GATES,
        "effective_max_kl": 0.05,
        "effective_min_cos": 0.9999,
    }
    return tbm.screen_and_attribute_copies(batch, 256, **base, **kw)

  def test_aprime_verdicts_empty_guards_and_slot_alignment(self):
    """Covers noop, missing-arg/empty guards, slot slicing, primary/tie/copy0/neither/all-on-branch verdicts."""
    all_pri = np.broadcast_to(self.primary[None], (4, 16, 256)).copy()
    off = tbm.screen_and_attribute_copies(all_pri, 256, allow_reference_tie_branches=False)
    self.assertEqual(off, {"allow_reference_tie_branches": False, "passed": True})
    for s in ((0, 16, 256), (2, 0, 256), (2, 16, 0)):
      with self.assertRaisesRegex(ValueError, "Expected non-empty 3D logits_np"):
        self._screen(np.zeros(s, dtype=np.float32))

    for msg, fn in (
        ("at least one True position", lambda: self._screen(all_pri, pos_mask=np.zeros(16, dtype=bool))),
        ("pos_mask True count", lambda: self._screen(all_pri, pos_mask=np.array([i % 2 == 0 for i in range(16)]))),
    ):
      with self.assertRaisesRegex(ValueError, msg):
        fn()
    with self.assertRaisesRegex(ValueError, "requires primary_golden_logits"):
      tbm.screen_and_attribute_copies(all_pri, 256, allow_reference_tie_branches=True)
    with self.assertRaisesRegex(ValueError, "does not match primary"):
      tbm._compute_branch_kl_matrix([self.primary], self.primary, [self.branch[:8]], [np.zeros(16)], None)
    self.assertEqual(tbm._compute_branch_kl_matrix([], self.primary, [self.branch], [], None).shape, (0, 1, 16))
    empty_ctx = tbm._EvalCtx(_GATES, 0.05, 0.999, None, None, None, False)
    zm = {"max_kl": 0.0, "mean_kl": 0.0, "l2": 0.0, "l_inf": 0.0}
    kw = {"kl_row": np.zeros((1, 0)), "branch_list": [{"branch_id": "b"}], "br_refs": [self.branch[:0]], "ctx": empty_ctx}
    self.assertEqual(tbm._select_unique_report(self.primary[:0], True, zm, **kw)["matched"], "primary")
    br_pad = np.vstack([np.zeros((2, 256)), self.branch])
    pm = np.array([i % 2 == 0 or i == 5 for i in range(16)])
    _save_branch_dir(self.tmp_dir, [("s1_pad", br_pad, 2.0, [158, 107])])
    tbl.clear_tie_branch_cache()
    pad_b = np.broadcast_to(self.primary[pm][None], (2, int(np.sum(pm)), 256)).copy()
    pad_b[1] = self.branch[pm]
    pad_kw = {"primary": self.primary[pm], "start_index": 2, "token_size": 18, "pos_mask": pm}
    pad_r = self._screen(pad_b, **pad_kw)
    self.assertTrue(pad_r["passed"] and pad_r["per_copy_tie_branch_report"][1]["best_branch_id"] == "s1_pad")
    with self.assertRaisesRegex(ValueError, "Reference slice len"):
      self._screen(pad_b, preloaded_branches={"t": {"logits": self.branch[:12]}}, **pad_kw)
    _save_branch_dir(self.tmp_dir, [("s1_L06_pos562", self.branch, 2.0, [158, 107])])
    tbl.clear_tie_branch_cache()
    one_tie = all_pri.copy()
    one_tie[1] = self.branch
    rep1 = self._screen(one_tie)["per_copy_tie_branch_report"][1]
    self.assertEqual([rep1[k] for k in ("matched", "site", "layer", "pos")], ["tie_branch", "s1_L06_pos562", 6, 562])
    all_pri[1] = self.primary + 10.0
    self.assertFalse(self._screen(all_pri)["passed"])
    s1 = np.broadcast_to(self.branch[None], (16, 16, 256)).copy()
    self.assertFalse(self._screen(s1)["passed"] or self._screen(s1)["any_copy_primary_pass"])
    s1[[3, 8, 11, 12, 14]] = self.primary
    r1 = self._screen(s1)
    self.assertTrue(r1["passed"] and not r1["copy0_primary_pass"] and r1["primary_passed_copies"] == [3, 8, 11, 12, 14])

  def test_closest_attribution_primary_preference_and_non_kl_fallback(self):
    """Picks closer branch on failure, keeps primary batch-independent, and falls back past atol_linf."""
    br_far, br_near, cand_mid = self.branch.copy(), self.branch.copy(), self.branch.copy()
    br_far[5, 10] += 0.01
    br_near[5, 10] += 0.04
    cand_mid[5, 10] += 0.05
    cand_pri = self.primary.copy()
    cand_pri[5, 10] += 0.01
    specs = [
        ("br_far", br_far, 2.0, [158, 107]),
        ("br_near", br_near, 0.5, [10, 20]),
        ("br_exact_pri", cand_pri.copy(), 0.8, [5, 6]),
    ]
    _save_branch_dir(self.tmp_dir, specs)
    solo_rep = self._screen(np.broadcast_to(cand_pri[None], (2, 16, 256)).copy())["per_copy_tie_branch_report"][0]
    batch = np.broadcast_to(self.primary[None], (4, 16, 256)).copy()
    batch[1], batch[2] = cand_mid, cand_pri
    res_c = self._screen(batch)
    self.assertTrue(res_c["passed"])
    self.assertEqual(res_c["per_copy_tie_branch_report"][1]["best_branch_id"], "br_near")
    rep2 = res_c["per_copy_tie_branch_report"][2]
    self.assertEqual((rep2["matched"], rep2["best_branch_id"], solo_rep["matched"]), ("primary", None, "primary"))
    cand1, pri_fail = self.primary.copy(), self.primary.copy()
    cand1[0, :2], pri_fail[0, :3] = 10.0, [0.0, 0.0, 15.0]
    br_a, br_b = cand1 + 5.0, cand1.copy()
    br_b[0, 0], br_b[0, 1] = 10.12, 9.88
    _save_branch_dir(self.tmp_dir, [("br_a_lowkl", br_a, 1.0, [1, 2]), ("br_b_pass", br_b, 2.0, [3, 4])])
    tbl.clear_tie_branch_cache()
    fb = np.broadcast_to(pri_fail[None], (4, 16, 256)).copy()
    fb[1] = cand1
    res_fb = self._screen(fb, primary=pri_fail, atol_linf=1.0)
    self.assertTrue(res_fb["passed"] and res_fb["per_copy_tie_branch_report"][1]["best_branch_id"] == "br_b_pass")
    _save_branch_dir(self.tmp_dir, [("fail_far", cand1 + 8.0, 1.0, [1, 2]), ("fail_near", cand1 + 4.0, 2.0, [3, 4])])
    tbl.clear_tie_branch_cache()
    res_bf = self._screen(fb, primary=pri_fail)
    self.assertTrue(not res_bf["passed"] and res_bf["per_copy_tie_branch_report"][1]["best_branch_id"] == "fail_near")

  def test_lazy_gcs_download_fail_closed_and_verdict_invariance(self):
    """Lazy gs:// skips .npz on primary pass, fails closed on missing manifest, and preserves pass/fail verdicts."""
    downloads, blobs_ref = [], self.blobs

    client, gs_dir = mock.MagicMock(), "gs://mock-bucket/alt"
    client.bucket.return_value.blob.side_effect = lambda n: mock.MagicMock(
        exists=mock.MagicMock(return_value=n in blobs_ref),
        download_to_filename=mock.MagicMock(
            side_effect=lambda d: (downloads.append(n), Path(d).write_bytes(blobs_ref[n]))
        ),
    )
    with mock.patch.object(tbl, "storage") as mock_storage:
      mock_storage.Client.return_value = client
      all_pri = np.broadcast_to(self.primary[None], (4, 16, 256)).copy()
      with self.assertRaises(FileNotFoundError):
        self._screen(all_pri, tie_dir="gs://mock-bucket/missing")
      res_skip = self._screen(all_pri, tie_dir=gs_dir)
      self.assertTrue(res_skip["passed"] and res_skip["lazy_skipped_download"])
      self.assertEqual(downloads, ["alt/tie_branches_manifest.json"])
      downloads.clear()
      tie_batch = all_pri.copy()
      tie_batch[1] = self.branch
      res_pass = self._screen(tie_batch, tie_dir=gs_dir)
      self.assertTrue(res_pass["passed"] and not res_pass["lazy_skipped_download"])
      self.assertIn("alt/s1_L06_pos562.npz", downloads)
      self.assertEqual(res_pass["per_copy_tie_branch_report"][1]["matched"], "tie_branch")
      tbl.cleanup_cached_tie_branches(gs_dir, "sample_1_prose")
      bad_batch = all_pri.copy()
      bad_batch[1] = self.primary + 10.0
      res_fail = self._screen(bad_batch, tie_dir=gs_dir)
      self.assertFalse(res_fail["passed"] or bool(res_fail["unmatched_copies"] != [1]))


if __name__ == "__main__":
  unittest.main()
