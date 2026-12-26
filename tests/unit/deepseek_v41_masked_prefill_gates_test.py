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

"""CPU unit tests for masked_prefill_gates thresholds and parity evaluators."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pytest

from tests.utils.deepseek_v41 import masked_prefill_gates as gates

pytestmark = pytest.mark.cpu_only


class MaskedPrefillGatesTest(unittest.TestCase):
  """Tests schema validation, float64 metrics, gate evaluators, and tie_flip envelope."""

  def _load_bad_dict(self, mp_cfg):
    """Writes malformed `masked_prefill` config and asserts ValueError."""
    with tempfile.TemporaryDirectory() as td:
      p = Path(td, "b.json")
      p.write_text(json.dumps({"masked_prefill": mp_cfg}), encoding="utf-8")
      with self.assertRaises(ValueError):
        gates.load_masked_prefill_thresholds(p)

  def test_mm_forbids_cos_sim_and_enforces_bucket_batch_and_schema(self):
    """Enforces MM cos_sim guard, bucket mean_batch_diff, rerun flags, and strict schema bounds."""
    p_kl = {"max_kl": 0.01, "mean_kl": 1e-4, "top1_agreement": 0.995}
    parity = {**p_kl, "p95_kl": 1e-3, "p99_kl": 1.5e-3, "mean_cos_sim": 0.9999}
    bdet = {"rerun_bitwise_identical": True, "rerun_argmax_identical": True, "mean_batch_diff": 0.0}
    cfg = gates.load_masked_prefill_thresholds()
    bucket = gates.get_length_bucket_thresholds(1024, thresholds_cfg=cfg)
    self.assertEqual((cfg["cos_sim_diagnostic_only"], bucket["cross_shard_rel_warn"]), (False, 5e-4))
    self.assertEqual(
        [gates.get_length_bucket_thresholds(n, thresholds_cfg=cfg)["bucket"] for n in (512, 513, 4096)],
        ["<= 512", "513 - 1024", "2049 - 4096"],
    )
    self.assertTrue(all(gates.evaluate_sample_gates(parity, bdet, bucket, 0.05, 0.999, is_multimodal=True).values()))
    for key, bad in (
        ("max_kl", 0.06),
        ("mean_kl", 6e-4),
        ("top1_agreement", 0.98),
        ("p95_kl", 0.0016),
        ("p99_kl", 0.0021),
        ("mean_cos_sim", 0.99),
    ):
      res_f = gates.evaluate_sample_gates({**parity, key: bad}, bdet, bucket, 0.05, 0.999)
      self.assertEqual([k for k, v in res_f.items() if not v], [f"{key}_pass"])
    self.assertTrue(
        gates.evaluate_sample_gates(
            parity, {**bdet, "allow_reference_tie_branches": True, "passed": True}, bucket, 0.05, 0.999
        )["batch_determinism_pass"]
    )
    bad_b = ({**bdet, "mean_batch_diff": 0.05}, {**bucket, "mean_batch_diff": 0.01})
    for bd, bkt in (
        bad_b,
        ({**bdet, "rerun_bitwise_identical": False}, bucket),
        ({**bdet, "rerun_argmax_identical": False}, bucket),
        ({**bdet, "allow_reference_tie_branches": True, "passed": False}, bucket),
        ({}, bucket),
        ({**bdet, "mean_batch_diff": None}, bucket),
    ):
      self.assertFalse(gates.evaluate_sample_gates(parity, bd, bkt, 0.05, 0.999)["batch_determinism_pass"])
    with self.assertRaisesRegex(ValueError, "forbidden for multimodal"):
      gates.evaluate_sample_gates(parity, bdet, bucket, 0.05, 0.999, cos_sim_diagnostic_only=True, is_multimodal=True)

    b_ok = {"max_seq_len": 512, "max_kl": 0.02, "mean_kl": 1e-3, "top1_agreement": 0.99}
    base = {
        "p95_kl": 0.001,
        "p99_kl": 0.005,
        "mean_cos_sim": 0.999,
        "cross_shard_rel_warn": 5e-4,
        "mean_batch_diff": 1e-4,
    }
    for mut in (
        {"p95_kl": 0.01},
        {"mean_cos_sim": 1.5},
        {"cos_sim_diagnostic_only": "false"},
        {"length_buckets": []},
        {"length_buckets": {"a": {**b_ok, "max_seq_len": True}}},
        {"length_buckets": {"a": {**b_ok, "max_kl": 0.01, "mean_kl": 0.02}}},
        {"length_buckets": {"a": b_ok, "b": {**b_ok, "max_kl": 0.03}}},
    ):
      self._load_bad_dict({**base, "length_buckets": {"b": b_ok}, **mut})
    self._load_bad_dict({"p95_kl": 0.001, "length_buckets": {"a": {"max_seq_len": 512}}})

  def test_numerics_shapes_precomputed_kl_and_tie_flip_envelope(self):
    """Checks float64 accuracy, shape/precomputed_kl guards, token ID update on tie flip, and negative controls."""
    np.random.seed(1)
    golden = np.random.randn(6, 32)
    cand = golden.copy()
    cand[2, 0] += 3.0
    cand[4, 1] += 0.05
    tie = golden.copy()
    tie[2, 0] = cand[2, 0]
    metrics = gates.check_mathematical_parity(
        cand, golden, min_cos_sim=None, tokens=np.arange(100, 106), tie_flip_golden_logits=tie
    )
    self.assertTrue(metrics["tie_flip_envelope_used"])
    self.assertEqual(
        (metrics["raw_primary_argmax_kl_pos"], metrics["argmax_kl_pos"], metrics["argmax_kl_token_id"]), (2, 4, 104)
    )
    self.assertLess(metrics["max_kl"], 1e-3)
    for key in ("mean_kl", "median_kl", "p95_kl", "p99_kl"):
      self.assertLessEqual(metrics[key], metrics["max_kl"])
    self.assertGreater(metrics["raw_primary_max_kl"], metrics["max_kl"])
    tiny = golden * 1e-3
    self.assertGreaterEqual(gates.compute_logit_parity_metrics(tiny, tiny)["min_cos_sim"], 0.999999)

    for fn in (
        lambda: gates.compute_logit_parity_metrics(np.array(1.0), np.array(1.0)),
        lambda: gates.compute_logit_parity_metrics(np.zeros((4, 0)), np.zeros((4, 0))),
        lambda: gates.compute_logit_parity_metrics(cand, golden, precomputed_kl=np.array([0.0, np.nan])),
        lambda: gates.check_mathematical_parity(cand, golden, min_cos_sim=None, tie_flip_golden_logits=np.zeros((6, 64))),
    ):
      with self.assertRaises(ValueError):
        fn()
    buggy = golden.copy()
    buggy[1, 0] += 0.2
    with self.assertRaisesRegex(ValueError, "Non-finite"):
      gates.compute_logit_parity_metrics(np.full((4, 16), np.nan), golden[:4, :16])
    with self.assertRaisesRegex(AssertionError, "Max KL Divergence"):
      gates.check_mathematical_parity(buggy, golden, min_cos_sim=None, max_kl=1e-4)

  def test_evaluate_against_ref_atol_linf(self):
    """evaluate_against_ref enforces both KL/cos/top1 and optional l_inf checks."""
    np.random.seed(2)
    ref = 100.0 + np.random.randn(6, 32).astype(np.float32)
    shifted = ref + 5.0
    bucket = gates.get_length_bucket_thresholds(64)
    kw = {"tokens": None, "bucket_gates": bucket, "effective_max_kl": bucket["max_kl"], "effective_min_cos": 0.9}
    self.assertTrue(gates.evaluate_against_ref(shifted, ref, **kw)[0])
    ok_with_atol, m_atol = gates.evaluate_against_ref(shifted, ref, **kw, atol_linf=1.0)
    self.assertFalse(ok_with_atol or m_atol["l_inf_pass"])


if __name__ == "__main__":
  unittest.main()
