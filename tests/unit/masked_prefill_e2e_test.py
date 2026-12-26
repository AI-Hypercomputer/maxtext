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

"""CPU end-to-end verification for `masked_prefill_runner` with a streamed SafeTensors checkpoint."""

import json
from pathlib import Path
import pickle
import shutil
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.utils import deepseek_v41_mm_testing as mm_testing
from tests.utils.deepseek_v41 import masked_prefill_runner as runner

# 14-layer streamed init+compile ~93s (>60s PR limit); fast runner/exit checks are in MaskedPrefillRunnerTest.
pytestmark = [pytest.mark.cpu_only, pytest.mark.scheduled_only]

_THRESHOLDS_JSON_PATH = Path(__file__).resolve().parents[2] / "tests/end_to_end/tpu/deepseek/v4.1-flash/thresholds.json"


class MaskedPrefillE2ETest(unittest.TestCase):
  """Tests streamed safetensors loading, self-generated eager parity, and parity-failure exit code checks."""

  def setUp(self) -> None:
    """Configures highest matmul precision and temp directory cleanup."""
    super().setUp()
    self._orig_prec = jax.config.jax_default_matmul_precision
    jax.config.update("jax_default_matmul_precision", "highest")
    self.addCleanup(jax.config.update, "jax_default_matmul_precision", self._orig_prec)
    self.tmp_root = Path(tempfile.mkdtemp(prefix="ds41_mp_e2e_"))
    self.addCleanup(shutil.rmtree, self.tmp_root, ignore_errors=True)

  def test_streamed_checkpoint_masked_prefill_parity_and_negative_controls(self) -> None:
    """Runs masked_prefill_runner on self-generated goldens (frozen top-k and tie-branch off) with failure controls."""
    ckpt_dir, n_dev = self.tmp_root / "ckpt", len(jax.devices())
    mm_testing.write_numpy_mini_mm_checkpoint(f"{ckpt_dir}", seed=7, use_multimodal=True)
    d0 = {"dtype": "float32", "weight_dtype": "bfloat16", "dtype_mm": "float32", "matmul_precision": "highest"}
    d1 = {"remat_policy": "none", "ds41_activation_quant": False, "safetensors_dynamic_streaming": True}
    d2 = {"scan_layers": True, "grid": mm_testing.MINI_GRID_PADDED, "vocab_size": mm_testing.MINI_VOCAB_SIZE}
    d3 = {"max_target_length": mm_testing.MINI_SEQ_LEN, "tokenizer_path": mm_testing.OFFLINE_TOKENIZER_PATH}
    d4 = {"ici_fsdp_parallelism": 2 if n_dev >= 2 else 1, "ici_expert_parallelism": 2 if n_dev >= 4 else 1}
    d5 = {"ds41_image_token_id": mm_testing.MINI_IMAGE_TOKEN_ID, "ds41_engram_compressed_vocab_size": 0}
    kw = {**d0, **d1, **d2, **d3, **d4, **d5, "per_device_batch_size": 2.0 / max(1, n_dev)}
    model, cfg, mesh = mm_testing.load_mini_maxtext_from_safetensors(f"{ckpt_dir}", **kw)
    seq_len, max_len, rng = 28, mm_testing.MINI_SEQ_LEN, np.random.default_rng(17)
    txt_toks = rng.integers(3, mm_testing.MINI_VOCAB_SIZE - 200, size=(seq_len,), dtype=np.int32)
    gbs = int(cfg.global_batch_size_to_train_on)
    pos_b = jnp.broadcast_to(jnp.arange(max_len, dtype=np.int32)[None, :], (gbs, max_len))
    seg_b = jnp.broadcast_to((jnp.arange(max_len) < seq_len).astype(jnp.int32)[None, :], (gbs, max_len))

    def _run_fwd(toks, **fkw):
      ids = np.zeros((gbs, max_len), dtype=np.int32)
      ids[:, :seq_len] = toks
      mkw = {"decoder_positions": pos_b, "decoder_segment_ids": seg_b, "enable_dropout": False, **fkw}
      with jax.set_mesh(mesh):
        return np.asarray(model(decoder_input_tokens=jnp.asarray(ids), **mkw)[0, :seq_len, :], dtype=np.float32)

    txt_logits, (n_h, n_w) = _run_fwd(txt_toks), mm_testing.MINI_GRID_PADDED
    span = [0] + [item for _ in range((n_h + 2) // 3) for item in ([1] * ((n_w + 2) // 3) + [2])] + [3]
    mm_toks, tt = txt_toks.copy(), np.full((seq_len,), -1, dtype=np.int32)
    mm_toks[2 : 2 + len(span)], tt[2 : 2 + len(span)] = mm_testing.MINI_IMAGE_TOKEN_ID, np.asarray(span, dtype=np.int32)
    patches = np.zeros((4, n_h * n_w, 588), dtype=np.float32)
    patches[1] = rng.standard_normal((n_h * n_w, 588)).astype(np.float32)
    img_mask = np.array([0, 1, 0, 0], dtype=np.int32)
    imgs, imsk = jnp.tile(jnp.asarray(patches[None]), (gbs, 1, 1, 1)), jnp.tile(jnp.asarray(img_mask[None]), (gbs, 1))
    mm_logits = _run_fwd(mm_toks, encoder_images=imgs, encoder_image_masks=imsk)
    txt_pkl, mm_dir = self.tmp_root / "text_prefill.pkl", self.tmp_root / "mm_m_only"
    txt_pkl.write_bytes(pickle.dumps([{"name": "sample_0", "tokens": txt_toks.tolist(), "logits": txt_logits}]))
    mm_dir.mkdir(parents=True, exist_ok=True)
    p0 = {"sample_id": np.array("M1_mini"), "tokens": mm_toks, "logits": mm_logits, "patches": patches}
    m1_pay = {**p0, "image_masks": img_mask, "token_types": tt, "num_images": np.array(1, dtype=np.int32)}
    np.savez(mm_dir / "M1.npz", **m1_pay)
    sp, rp = self.tmp_root / "masked_prefill_summary.json", self.tmp_root / "masked_prefill_sample_reports.jsonl"
    a0 = [f"--golden_logits_path={txt_pkl}", f"--mm_golden_dir={mm_dir}", f"--thresholds_json={_THRESHOLDS_JSON_PATH}"]
    a1 = [f"--output_json={sp}", f"--output_logits_path={rp}", "--require_frozen_topk_gate=false"]
    cli_args = runner.build_arg_parser().parse_args([*a0, *a1, "--allow_reference_tie_branches=false"])
    runner.run_checker(cfg, cli_args, preloaded_model=model)
    summary = json.loads(sp.read_text(encoding="utf-8"))
    self.assertTrue(summary["passed"] and (summary["num_samples"], summary["num_passed"]) == (2, 2))
    self.assertEqual((summary["text_only_summary"]["num_samples"], summary["multimodal_summary"]["num_samples"]), (1, 1))
    # Negative control 1: corrupting a valid text position triggers parity-failure exit code 42.
    bad_mm = mm_logits.copy()
    bad_mm[int(np.flatnonzero(tt == -1)[0]), 0] += 15.0
    np.savez(mm_dir / "M1.npz", **{**m1_pay, "logits": bad_mm})
    with self.assertRaises(SystemExit) as cm_txt:
      runner.run_checker(cfg, cli_args, preloaded_model=model)
    s_txt = json.loads(sp.read_text(encoding="utf-8"))
    m1_rep = next(r for r in s_txt["samples"] if r["name"] == "M1_mini")
    self.assertTrue(cm_txt.exception.code == 42 and s_txt["num_passed"] == 1 and not m1_rep["passed"])
    self.assertIn("text_positions.max_kl_pass=False", m1_rep["failure_reasons"])
    np.savez(mm_dir / "M1.npz", **m1_pay)
    # Negative control 2: perturbing Run 2 logits triggers parity-failure exit code 42.
    orig_make, call_idx = runner.fplc.make_eval_step_nnx, [0]

    def _perturbed_make(mdl, tgt_mesh, rules):
      step_fn, state = orig_make(mdl, tgt_mesh, rules)

      def _w(st, *a):
        call_idx[0] += 1
        return step_fn(st, *a) + (0.05 if call_idx[0] % 2 == 0 else 0.0)

      return _w, state

    with mock.patch.object(runner.fplc, "make_eval_step_nnx", side_effect=_perturbed_make):
      with self.assertRaises(SystemExit) as cm_rerun:
        runner.run_checker(cfg, cli_args, preloaded_model=model)
    s_rr = json.loads(sp.read_text(encoding="utf-8"))
    self.assertTrue(cm_rerun.exception.code == 42 and s_rr["num_passed"] == 0)
    self.assertFalse(any(r["metrics"]["rerun_bitwise_identical"] for r in s_rr["samples"]))


if __name__ == "__main__":
  unittest.main()
