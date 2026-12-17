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

from __future__ import annotations

import json
import math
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

# 14-layer streamed SafeTensors checkpoint init + JAX/CPU compile takes ~93s (exceeds 60s PR test duration limit).
# Fast runner and parity-failure exit code checks live in sibling tests/unit/masked_prefill_logits_checker_test.py
# (MaskedPrefillRunnerTest).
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
    ckpt_dir = self.tmp_root / "ckpt"
    mm_testing.write_numpy_mini_mm_checkpoint(ckpt_dir.as_posix(), seed=7, use_multimodal=True)
    num_devs = len(jax.devices())
    per_dev_bs = 2.0 / max(1, num_devs)
    model, cfg, mesh = mm_testing.load_mini_maxtext_from_safetensors(
        ckpt_dir.as_posix(),
        grid=mm_testing.MINI_GRID_PADDED,
        scan_layers=True,
        vocab_size=mm_testing.MINI_VOCAB_SIZE,
        ds41_image_token_id=mm_testing.MINI_IMAGE_TOKEN_ID,
        ds41_engram_compressed_vocab_size=0,
        tokenizer_path=mm_testing.OFFLINE_TOKENIZER_PATH,
        dtype="float32",
        weight_dtype="bfloat16",
        dtype_mm="float32",
        matmul_precision="highest",
        remat_policy="none",
        ds41_activation_quant=False,
        per_device_batch_size=per_dev_bs,
        ici_fsdp_parallelism=2 if num_devs >= 2 else 1,
        ici_expert_parallelism=2 if num_devs >= 4 else 1,
        max_target_length=mm_testing.MINI_SEQ_LEN,
        safetensors_dynamic_streaming=True,
    )

    seq_len, max_len = 28, mm_testing.MINI_SEQ_LEN
    rng = np.random.default_rng(17)
    txt_toks = rng.integers(3, mm_testing.MINI_VOCAB_SIZE - 200, size=(seq_len,), dtype=np.int32)
    gbs = int(cfg.global_batch_size_to_train_on)
    pos_b = jnp.broadcast_to(jnp.arange(max_len, dtype=jnp.int32)[None, :], (gbs, max_len))
    seg_b = jnp.broadcast_to((jnp.arange(max_len) < seq_len).astype(jnp.int32)[None, :], (gbs, max_len))
    t_ids = np.zeros((gbs, max_len), dtype=np.int32)
    t_ids[:, :seq_len] = txt_toks
    with jax.set_mesh(mesh):
      txt_logits = np.asarray(
          model(
              decoder_input_tokens=jnp.asarray(t_ids),
              decoder_positions=pos_b,
              decoder_segment_ids=seg_b,
              enable_dropout=False,
          )[0, :seq_len, :],
          dtype=np.float32,
      )

    n_h, n_w = mm_testing.MINI_GRID_PADDED
    span = [0] + [item for _ in range(math.ceil(n_h / 3)) for item in ([1] * math.ceil(n_w / 3) + [2])] + [3]
    mm_toks = txt_toks.copy()
    tt = np.full((seq_len,), -1, dtype=np.int32)
    mm_toks[2 : 2 + len(span)] = mm_testing.MINI_IMAGE_TOKEN_ID
    tt[2 : 2 + len(span)] = np.asarray(span, dtype=np.int32)
    patches = np.zeros((4, n_h * n_w, 588), dtype=np.float32)
    patches[1] = rng.standard_normal((n_h * n_w, 588)).astype(np.float32)
    img_mask = np.array([0, 1, 0, 0], dtype=np.int32)
    m_ids = np.zeros((gbs, max_len), dtype=np.int32)
    m_ids[:, :seq_len] = mm_toks
    with jax.set_mesh(mesh):
      mm_logits = np.asarray(
          model(
              decoder_input_tokens=jnp.asarray(m_ids),
              decoder_positions=pos_b,
              decoder_segment_ids=seg_b,
              encoder_images=jnp.tile(jnp.asarray(patches[None]), (gbs, 1, 1, 1)),
              encoder_image_masks=jnp.tile(jnp.asarray(img_mask[None]), (gbs, 1)),
              enable_dropout=False,
          )[0, :seq_len, :],
          dtype=np.float32,
      )

    txt_pkl = self.tmp_root / "text_prefill.pkl"
    with open(txt_pkl, "wb") as fp:
      pickle.dump([{"name": "sample_0", "tokens": txt_toks.tolist(), "logits": txt_logits}], fp)
    mm_dir = self.tmp_root / "mm_m_only"
    mm_dir.mkdir(parents=True, exist_ok=True)
    m1_payload = {
        "sample_id": np.array("M1_mini"),
        "tokens": mm_toks,
        "logits": mm_logits,
        "patches": patches,
        "image_masks": img_mask,
        "token_types": tt,
        "num_images": np.array(1, dtype=np.int32),
    }
    np.savez(mm_dir / "M1.npz", **m1_payload)

    summary_path = self.tmp_root / "masked_prefill_summary.json"
    reports_path = self.tmp_root / "masked_prefill_sample_reports.jsonl"
    cli_args = runner.build_arg_parser().parse_args(
        [
            f"--golden_logits_path={txt_pkl.as_posix()}",
            f"--mm_golden_dir={mm_dir.as_posix()}",
            f"--thresholds_json={_THRESHOLDS_JSON_PATH.as_posix()}",
            f"--output_json={summary_path.as_posix()}",
            f"--output_logits_path={reports_path.as_posix()}",
            "--require_frozen_topk_gate=false",
            "--allow_reference_tie_branches=false",
        ]
    )
    runner.run_checker(cfg, cli_args, preloaded_model=model)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    self.assertTrue(summary["passed"] and summary["num_samples"] == 2 and summary["num_passed"] == 2)

    # Negative control 1: corrupting a valid text position exits with code 42.
    bad_mm = mm_logits.copy()
    bad_mm[int(np.flatnonzero(tt == -1)[0]), 0] += 15.0
    np.savez(mm_dir / "M1.npz", **{**m1_payload, "logits": bad_mm})
    with self.assertRaises(SystemExit) as cm_txt:
      runner.run_checker(cfg, cli_args, preloaded_model=model)
    self.assertEqual(cm_txt.exception.code, 42)
    s_txt = json.loads(summary_path.read_text(encoding="utf-8"))
    m1_rep = next(r for r in s_txt["samples"] if r["name"] == "M1_mini")
    self.assertEqual(s_txt["num_passed"], 1)
    self.assertFalse(m1_rep["passed"])
    self.assertIn("text_positions.max_kl_pass=False", m1_rep["failure_reasons"])
    np.savez(mm_dir / "M1.npz", **m1_payload)

    # Negative control 2: perturbing Run 2 logits exits with code 42.
    orig_make = runner.fplc.make_eval_step_nnx
    call_idx = {"n": 0}

    def _perturbed_make(mdl, tgt_mesh, rules):
      """Injects deterministic Run 2 perturbation into wrapped eval_step_nnx."""
      step_fn, state = orig_make(mdl, tgt_mesh, rules)

      def _wrapped(st, *a):
        """Returns clean logits on odd calls and +0.05-shifted logits on even calls."""
        call_idx["n"] += 1
        out = step_fn(st, *a)
        return out + 0.05 if call_idx["n"] % 2 == 0 else out

      return _wrapped, state

    with mock.patch.object(runner.fplc, "make_eval_step_nnx", side_effect=_perturbed_make):
      with self.assertRaises(SystemExit) as cm_rerun:
        runner.run_checker(cfg, cli_args, preloaded_model=model)
      self.assertEqual(cm_rerun.exception.code, 42)
    s_rr = json.loads(summary_path.read_text(encoding="utf-8"))
    self.assertEqual(s_rr["num_passed"], 0)
    self.assertTrue(all(not r["metrics"]["rerun_bitwise_identical"] for r in s_rr["samples"]))


if __name__ == "__main__":
  unittest.main()
