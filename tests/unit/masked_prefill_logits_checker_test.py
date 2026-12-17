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

import json
import os
from pathlib import Path
import pickle
import tempfile
import types
import unittest
from unittest import mock

import jax
import numpy as np
import pytest

from tests.utils.deepseek_v41 import masked_prefill_runner as checker

pytestmark = pytest.mark.cpu_only


def _sample_args(gp: str, out_json: str = "", out_jsonl: str = "", *, req_ftk: bool = False):
  """Builds minimal test_args namespace for `_run_golden_masked_prefill`."""
  d1 = {"golden_logits_path": gp, "mm_golden_dir": "", "max_images_per_sample": 4, "output_json": out_json}
  d2 = {"output_logits_path": out_jsonl, "gcs_output_logits_path": "", "thresholds_json": "", "tie_branch_dir": ""}
  d3 = {"require_frozen_topk_gate": req_ftk, "allow_reference_tie_branches": False, "tie_branch_max_ulp": 8.0}
  d4 = {"token_size": None, "skip_first_token": False, "max_kl_div": 0.08, "min_cos_sim": 0.999}
  d5 = {"atol": None, "clip_logits_epsilon": None, "enforce_length_bucket_gates": True, "run_hf_model": False}
  return types.SimpleNamespace(**d1, **d2, **d3, **d4, **d5)


def _sample_cfg():
  """Builds minimal model config namespace."""
  return types.SimpleNamespace(
      logical_axis_rules=None,
      vocab_size=16,
      max_target_length=8,
      global_batch_size_to_train_on=2,
      mesh_axes=("data",),
      ds41_image_token_id=15,
  )


class MaskedPrefillRunnerTest(unittest.TestCase):
  """Tests collectives, rank-0 keying, parity-failure exit code 42, FrozenTopK dispatch, and summary safety."""

  def test_real_collectives_and_non_zero_process_index_keying(self):
    """Real `_gather_and_free_logits` frees device arrays; `process_index()!=0` skips eval under `TPU_WORKER_ID=0`."""
    devs = jax.devices()
    mesh = jax.sharding.Mesh(devs, ("data",))
    raw = jax.device_put(
        np.ones((4, 6, 16), dtype=np.float32), jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    )
    gathered, rps = checker._gather_and_free_logits(raw, 4)
    self.assertEqual((gathered.shape, rps, raw.is_deleted()), ((4, 4, 16), 4 // len(devs), True))
    self.assertEqual((checker._sync_any_host_failed(False), checker._sync_any_host_failed(True)), (False, True))

    with tempfile.TemporaryDirectory() as td:
      gp = os.path.join(td, "g.pkl")
      out_json = os.path.join(td, "summary.json")
      with open(gp, "wb") as fp:
        pickle.dump([{"name": "s0", "tokens": [1, 2, 3, 4], "logits": np.ones((4, 16), dtype=np.float32)}], fp)
      fake = np.ones((2, 4, 16), dtype=np.float32)
      with (
          mock.patch.dict(os.environ, {"TPU_WORKER_ID": "0"}),
          mock.patch.object(checker.fplc, "make_eval_step_nnx", return_value=(lambda *a: fake, None)),
          mock.patch.object(checker, "_gather_and_free_logits", return_value=(fake, 1)) as m_gather,
          mock.patch.object(jax, "process_index", return_value=1),
          mock.patch.object(checker, "_sync_any_host_failed", return_value=False) as m_sync,
          mock.patch.object(checker.masked_prefill_sample_eval, "evaluate_sample_on_rank0") as m_rank0,
      ):
        res = checker._run_golden_masked_prefill(
            _sample_cfg(), _sample_args(gp, out_json), mock.MagicMock(), mock.MagicMock(), None
        )
      self.assertEqual((res, m_gather.call_count), ([], 2))
      m_rank0.assert_not_called()
      self.assertGreaterEqual(m_sync.call_count, 3)
      self.assertFalse(os.path.exists(out_json))
      with (
          mock.patch.object(checker.fplc, "make_eval_step_nnx", return_value=(lambda *a: fake, None)),
          mock.patch.object(checker, "_gather_and_free_logits", return_value=(fake, 1)),
          mock.patch.object(jax, "process_index", return_value=1),
          mock.patch.object(checker, "_sync_any_host_failed", side_effect=[False, True]),
      ):
        with self.assertRaisesRegex(RuntimeError, "Rank 0 failed evaluating sample"):
          checker._run_golden_masked_prefill(_sample_cfg(), _sample_args(gp), mock.MagicMock(), mock.MagicMock(), None)

  def test_rank0_e2e_summary_real_exit_42_ftk_dispatch_and_summary_io_guard(self):
    """Exercises real rank-0 eval, exit 42 without mocking main, FrozenTopK dispatch, and summary I/O barrier."""
    with tempfile.TemporaryDirectory() as td:
      gp = os.path.join(td, "g.pkl")
      empty_gp = os.path.join(td, "empty.jsonl")
      Path(empty_gp).write_text("", encoding="utf-8")
      out_json, out_jsonl = os.path.join(td, "summary.json"), os.path.join(td, "reports.jsonl")
      np.random.seed(5)
      gold = np.random.randn(4, 16).astype(np.float32)
      with open(gp, "wb") as fp:
        pickle.dump([{"name": "s0", "tokens": [1, 2, 3, 4], "logits": gold}], fp)
      batch_ok = np.broadcast_to(gold[None], (2, 4, 16)).copy()
      cfg, args = _sample_cfg(), _sample_args(gp, out_json, out_jsonl)
      with (
          mock.patch.object(
              checker.fplc, "init_maxtext_model", side_effect=lambda c, m, preloaded_model=None: preloaded_model
          ),
          mock.patch.object(checker.fplc, "load_tokenizer", return_value=mock.MagicMock()),
          mock.patch.object(checker.maxtext_utils, "create_device_mesh", return_value=np.array([jax.devices()[0]])),
          mock.patch.object(checker.fplc, "make_eval_step_nnx", return_value=(lambda st, *a: batch_ok, None)),
          mock.patch.object(checker.fplc, "get_top_k_tokens_scores", return_value=[]),
          mock.patch.object(checker.fplc, "compare_top_tokens", return_value={"overlap_count": 10}),
      ):
        checker.run_checker(cfg, args, preloaded_model=mock.MagicMock())
        summary = json.loads(Path(out_json).read_text(encoding="utf-8"))
        self.assertTrue(summary["passed"] and summary["num_samples"] == 1 and Path(out_jsonl).exists())
        args_tok = _sample_args(gp, out_json, out_jsonl)
        args_tok.token_size = 8
        checker.run_checker(cfg, args_tok, preloaded_model=mock.MagicMock())

        batch_ok[:, 0, 0] += 10.0
        with self.assertRaises(SystemExit) as cm:
          checker.run_checker(cfg, args, preloaded_model=mock.MagicMock())
        self.assertEqual(cm.exception.code, 42)
        with self.assertRaisesRegex(ValueError, "No golden entries loaded"):
          checker._run_golden_masked_prefill(cfg, _sample_args(empty_gp), mock.MagicMock(), mock.MagicMock(), None)

      ftk_gp = os.path.join(td, "ftk.pkl")
      fe1 = {
          "name": "s_ftk",
          "tokens": [1, 15, 2, 3],
          "logits": gold,
          "token_types": np.array([-1, 1, -1, -1], dtype=np.int32),
      }
      fe2 = {"patches": np.zeros((1, 4, 8), dtype=np.float32), "image_masks": np.ones((1,), dtype=np.int32)}
      ftk_entry = {
          **fe1,
          **fe2,
          "ref_topk_experts": np.zeros((1, 4, 2), dtype=np.int32),
          "ref_indexer_topk": np.zeros((1, 4, 2), dtype=np.int32),
          "ref_indexer_layer_ids": [0],
      }
      with open(ftk_gp, "wb") as fp:
        pickle.dump([ftk_entry], fp)
      batch_good = np.broadcast_to(gold[None], (2, 4, 16)).copy()
      with (
          mock.patch.object(checker.fplc, "make_eval_step_nnx", return_value=(lambda st, *a: batch_good, None)),
          mock.patch.object(
              checker.deepseek_v41_frozen_topk, "run_frozen_topk_forward_nnx", return_value=batch_good
          ) as m_ftk,
          mock.patch.object(checker.fplc, "get_top_k_tokens_scores", return_value=[]),
          mock.patch.object(checker.fplc, "compare_top_tokens", return_value={"overlap_count": 10}),
      ):
        with (
            mock.patch.object(checker, "_build_masked_prefill_summary", side_effect=OSError("disk full")),
            mock.patch.object(checker, "_sync_any_host_failed", wraps=checker._sync_any_host_failed) as m_sync_sum,
        ):
          with self.assertRaisesRegex(OSError, "disk full"):
            checker._run_golden_masked_prefill(
                cfg, _sample_args(ftk_gp, out_json, req_ftk=True), mock.MagicMock(), mock.MagicMock(), None
            )
          self.assertIn(mock.call(True), m_sync_sum.call_args_list)
        with (
            mock.patch.object(
                checker.masked_prefill_sample_eval, "evaluate_sample_on_rank0", side_effect=ValueError("eval boom")
            ),
            mock.patch.object(checker, "_sync_any_host_failed", wraps=checker._sync_any_host_failed) as m_sync_ev,
        ):
          with self.assertRaisesRegex(ValueError, "eval boom"):
            checker._run_golden_masked_prefill(
                cfg, _sample_args(ftk_gp, out_json, req_ftk=True), mock.MagicMock(), mock.MagicMock(), None
            )
          self.assertIn(mock.call(True), m_sync_ev.call_args_list)
        self.assertEqual(m_ftk.call_count, 4)

  def test_run_hf_model_thresholds_guard_and_manifest_fail_closed(self):
    """Rejects non-empty --thresholds_json with --run_hf_model, allows None, and aborts on rank-0 validation failure."""
    with mock.patch.object(checker.fplc, "main", return_value="hf_ok") as m_hf:
      self.assertEqual(
          checker.main(mock.MagicMock(), types.SimpleNamespace(run_hf_model=True, thresholds_json=None)), "hf_ok"
      )
      m_hf.assert_called_once()
    with self.assertRaisesRegex(ValueError, "not supported with --run_hf_model"):
      checker.main(mock.MagicMock(), types.SimpleNamespace(run_hf_model=True, thresholds_json="/tmp/t.json"))
    args = _sample_args("", req_ftk=False)
    args.allow_reference_tie_branches, args.tie_branch_dir = True, "gs://missing/alt"
    with (
        mock.patch.object(jax, "process_index", return_value=1),
        mock.patch.object(checker, "_sync_any_host_failed", return_value=True),
    ):
      with self.assertRaisesRegex(RuntimeError, "manifest validation failed"):
        checker._run_golden_masked_prefill(mock.MagicMock(), args, mock.MagicMock(), mock.MagicMock(), None)


if __name__ == "__main__":
  unittest.main()
