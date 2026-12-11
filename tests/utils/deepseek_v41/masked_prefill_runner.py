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

"""Multi-host masked prefill logit parity and batch-slot determinism runner for DeepSeek-V4.1."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import absl
import jax
import jax.numpy as jnp
import jsonlines
import numpy as np

from maxtext.configs import pyconfig
from maxtext.utils import max_logging, maxtext_utils
from maxtext.utils.globals import MAXTEXT_TEST_ASSETS_ROOT
from tests.utils import deepseek_v41_frozen_topk
from tests.utils import forward_pass_logit_checker as fplc
from tests.utils.deepseek_v41 import (
    logit_runner,
    masked_prefill_gates,
    masked_prefill_sample_eval,
    tie_branch_loader,
)

absl.logging.set_verbosity(absl.logging.INFO)


def _gather_and_free_logits(raw_logits: Any, seq_len: int, vocab_size: int) -> tuple[np.ndarray, int]:
  """Slices active sequence positions, allgathers across JAX processes, and frees device buffers."""
  sliced = raw_logits[:, :seq_len, :]
  rows_per_shard = (
      int(sliced.sharding.shard_shape(sliced.shape)[0])
      if isinstance(sliced, jax.Array) and sliced.sharding is not None
      else int(sliced.shape[0])
  )
  gathered = jax.experimental.multihost_utils.process_allgather(sliced, tiled=True)
  host_logits = np.array(gathered, dtype=np.float32, copy=True)
  if host_logits.ndim == 4:
    host_logits = np.reshape(host_logits, (-1, seq_len, vocab_size))
  for arr in (gathered, sliced, raw_logits):
    if isinstance(arr, jax.Array) and not arr.is_deleted():
      arr.delete()
  return host_logits, rows_per_shard


def _sync_any_host_failed(local_failed: bool) -> bool:
  """Collectively broadcasts failure status across all JAX processes."""
  flag = jnp.asarray([1 if local_failed else 0], dtype=jnp.int32)
  return bool(np.any(np.asarray(jax.experimental.multihost_utils.process_allgather(flag)) > 0))


def _build_masked_prefill_summary(
    sample_reports: list[dict[str, Any]], failed_samples: list[dict[str, Any]]
) -> dict[str, Any]:
  """Builds the overall rank-0 summary dictionary across text and multimodal samples."""
  text_rep = [r for r in sample_reports if not r["is_multimodal"]]
  mm_rep = [r for r in sample_reports if r["is_multimodal"]]
  return {
      "passed": len(failed_samples) == 0,
      "all_passed": len(failed_samples) == 0,
      "num_samples": len(sample_reports),
      "num_passed": sum(1 for r in sample_reports if r["passed"]),
      "max_kl": max((r["max_kl"] for r in sample_reports), default=0.0),
      "mean_kl": float(np.mean([r["mean_kl"] for r in sample_reports])) if sample_reports else 0.0,
      "p95_kl": max((r["p95_kl"] for r in sample_reports), default=0.0),
      "p99_kl": max((r["p99_kl"] for r in sample_reports), default=0.0),
      "text_only_summary": {
          "num_samples": len(text_rep),
          "num_passed": sum(1 for r in text_rep if r["passed"]),
          "sample_names": [r["name"] for r in text_rep],
      },
      "multimodal_summary": {
          "num_samples": len(mm_rep),
          "num_passed": sum(1 for r in mm_rep if r["passed"]),
          "total_image_tokens": sum(r["image_token_count"] for r in mm_rep),
          "sample_names": [r["name"] for r in mm_rep],
      },
      "samples": sample_reports,
  }


def _run_golden_masked_prefill(config, test_args, model, mesh, tokenizer) -> list[dict[str, Any]]:
  """Runs masked-prefill checks across all golden samples (all hosts forward; rank-0 evaluates)."""
  pidx = int(jax.process_index())
  mm_dir = str(test_args.mm_golden_dir)
  thresholds_cfg = masked_prefill_gates.load_masked_prefill_thresholds(getattr(test_args, "thresholds_json", "") or "")
  req_ftk = bool(
      getattr(test_args, "require_frozen_topk_gate", False)
      or deepseek_v41_frozen_topk.is_mm_v3_golden_path(mm_dir)
      or deepseek_v41_frozen_topk.is_mm_v3_golden_path(test_args.golden_logits_path)
  )
  tie_dir = str(getattr(test_args, "tie_branch_dir", "") or "")
  allow_branches = bool(getattr(test_args, "allow_reference_tie_branches", False))
  tie_max_ulp = float(getattr(test_args, "tie_branch_max_ulp", 8.0))

  manifest_err = ""
  if allow_branches and tie_dir.startswith("gs://") and pidx == 0:
    try:
      tie_branch_loader.validate_tie_branch_manifest(tie_dir, max_ulp=tie_max_ulp)
    except Exception as exc:  # pylint: disable=broad-except
      manifest_err = f"{type(exc).__name__}: {exc}"
  if _sync_any_host_failed(bool(manifest_err)):
    raise RuntimeError(manifest_err or "Rank 0 tie-branch manifest validation failed.")

  eval_step_nnx, nnx_state = fplc.make_eval_step_nnx(model, mesh, getattr(config, "logical_axis_rules", None))
  golden_data: list[dict[str, Any]] = []
  if not test_args.golden_logits_path and not mm_dir:
    default_p = os.path.join(MAXTEXT_TEST_ASSETS_ROOT, "golden_logits", f"golden_data_{config.model_name}.jsonl")
    golden_data.extend(logit_runner.load_golden_entries(default_p))
  else:
    if test_args.golden_logits_path:
      golden_data.extend(logit_runner.load_golden_entries(test_args.golden_logits_path, require_frozen_topk=req_ftk))
    if mm_dir:
      golden_data.extend(logit_runner.load_golden_entries(mm_dir, require_frozen_topk=req_ftk))
  if not golden_data:
    raise ValueError("No golden entries loaded for masked prefill verification.")

  sample_reports, failed_samples, all_saved = [], [], []
  for idx, dp in enumerate(golden_data):
    sample_name = logit_runner.resolve_sample_name(dp, f"sample_{idx}")
    ids, seg_ids, pos, golden_logits, seq_len, images, image_masks, _ = logit_runner.get_data_with_masks(
        dp, config, max_images_per_sample=int(test_args.max_images_per_sample)
    )
    tok_sz = int(test_args.token_size) if test_args.token_size else seq_len
    start_idx = 1 if test_args.skip_first_token else 0
    is_mm = logit_runner.has_ds41_mm_images(dp)
    tt_full = logit_runner.validate_sample_token_types(
        dp,
        sample_name=sample_name,
        sample_tokens=ids[0, :seq_len],
        seq_len=seq_len,
        start_index=start_idx,
        token_size=tok_sz,
        is_mm_sample=is_mm,
        ds41_image_token_id=logit_runner.resolve_ds41_image_token_id(config),
    )
    cos_diag = bool(dp.get("cos_sim_diagnostic_only", False))
    if is_mm and cos_diag:
      raise ValueError("cos_sim_diagnostic_only=True is forbidden for multimodal samples (M1..M8).")
    use_ftk = logit_runner.check_frozen_topk_prereqs(
        dp, sample_name=sample_name, is_mm_sample=is_mm, require_frozen_topk_gate=req_ftk
    )

    if use_ftk:
      ftk_kw = {
          "sample_name": sample_name,
          "ids": ids,
          "decoder_positions": pos,
          "decoder_segment_ids": seg_ids,
          "images": images,
          "image_masks": image_masks,
          "seq_len": seq_len,
          "raw_indexer_topk": dp["ref_indexer_topk"],
          "raw_indexer_layer_ids": dp["ref_indexer_layer_ids"],
      }
      r1 = deepseek_v41_frozen_topk.run_frozen_topk_forward_nnx(model, config, mesh, dp["ref_topk_experts"], **ftk_kw)
      full_logits, rows_per_shard = _gather_and_free_logits(r1, seq_len, config.vocab_size)
      r2 = deepseek_v41_frozen_topk.run_frozen_topk_forward_nnx(model, config, mesh, dp["ref_topk_experts"], **ftk_kw)
      rerun_logits, _ = _gather_and_free_logits(r2, seq_len, config.vocab_size)
    else:
      r1 = eval_step_nnx(nnx_state, ids, pos, seg_ids, images, image_masks)
      full_logits, rows_per_shard = _gather_and_free_logits(r1, seq_len, config.vocab_size)
      r2 = eval_step_nnx(nnx_state, ids, pos, seg_ids, images, image_masks)
      rerun_logits, _ = _gather_and_free_logits(r2, seq_len, config.vocab_size)

    rank0_exc: Exception | None = None
    if pidx == 0:
      try:
        rec, saved = masked_prefill_sample_eval.evaluate_sample_on_rank0(
            idx=idx,
            sample_name=sample_name,
            dp=dp,
            test_args=test_args,
            thresholds_cfg=thresholds_cfg,
            full_train_logits=full_logits,
            rerun_train_logits=rerun_logits,
            rows_per_batch_shard=rows_per_shard,
            ids=ids,
            decoder_segment_ids=seg_ids,
            golden_logits=golden_logits,
            seq_len=seq_len,
            token_size=tok_sz,
            start_index=start_idx,
            is_mm=is_mm,
            tt_full=tt_full,
            cos_diag=cos_diag,
            tokenizer=tokenizer,
        )
        sample_reports.append(rec)
        if not rec["passed"]:
          failed_samples.append(rec)
        if saved is not None:
          all_saved.append(saved)
      except Exception as exc:  # pylint: disable=broad-except
        rank0_exc = exc
    del full_logits, rerun_logits
    if _sync_any_host_failed(rank0_exc is not None):
      if rank0_exc is not None:
        raise rank0_exc
      raise RuntimeError(f"Rank 0 failed evaluating sample {sample_name!r}; see rank 0 logs.")

  summary_exc: Exception | None = None
  if pidx == 0:
    try:
      summary = _build_masked_prefill_summary(sample_reports, failed_samples)
      max_logging.log(f"MASKED_PREFILL_SUMMARY: {json.dumps(summary)}")
      if test_args.output_json:
        Path(test_args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(test_args.output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
      if test_args.output_logits_path and all_saved:
        Path(test_args.output_logits_path).parent.mkdir(parents=True, exist_ok=True)
        with jsonlines.open(test_args.output_logits_path, "w") as f:
          for item in all_saved:
            f.write(item)
    except Exception as exc:  # pylint: disable=broad-except
      summary_exc = exc
  if _sync_any_host_failed(summary_exc is not None):
    if summary_exc is not None:
      raise summary_exc
    raise RuntimeError("Rank 0 failed writing masked-prefill summary; see rank 0 logs.")

  if _sync_any_host_failed(bool(failed_samples) if pidx == 0 else False):
    raise AssertionError(
        f"{len(failed_samples)}/{len(sample_reports)} samples failed masked-prefill gates: "
        f"{[r['name'] for r in failed_samples]}"
        if pidx == 0
        else "Sample failed masked-prefill gates on rank 0."
    )
  return sample_reports


def main(config, test_args, *, preloaded_model: Any = None):  # pylint: disable=redefined-outer-name
  """Entrypoint for masked-prefill verification."""
  if test_args.run_hf_model:
    if str(getattr(test_args, "thresholds_json", "") or "").strip():
      raise ValueError("--thresholds_json is not supported with --run_hf_model; use pre-loaded goldens.")
    return fplc.main(config, test_args, preloaded_model=preloaded_model)
  mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  tokenizer = fplc.load_tokenizer(
      config,
      hf_model_path=getattr(test_args, "hf_model_path", ""),
      trust_remote_code=getattr(test_args, "trust_remote_code", True),
      run_hf_model=False,
  )
  model = fplc.init_maxtext_model(config, mesh, preloaded_model=preloaded_model)
  return _run_golden_masked_prefill(config, test_args, model, mesh, tokenizer)


def run_checker(config, test_args, *, preloaded_model: Any = None):  # pylint: disable=redefined-outer-name
  """CLI execution wrapper translating gate failures to exit code 42."""
  fplc.run_checker_with_gate_exit(
      main,
      config,
      test_args,
      gate_error_substrings=(
          "failed masked-prefill gates",
          "forward logit samples failed gates",
          "KL divergence values",
      ),
      preloaded_model=preloaded_model,
  )


def build_arg_parser() -> argparse.ArgumentParser:
  """Builds the CLI `ArgumentParser` extending `forward_pass_logit_checker`."""
  p = fplc.build_arg_parser()
  p.set_defaults(max_kl_div=0.08)
  p.add_argument("--min_cos_sim", type=float, default=0.999)
  p.add_argument("--mm_golden_dir", type=str, default="")
  p.add_argument("--max_images_per_sample", type=int, default=4)
  p.add_argument("--output_json", type=str, default="")
  p.add_argument("--thresholds_json", type=str, default="")
  p.add_argument("--enforce_length_bucket_gates", type=fplc.str2bool, default=True)
  p.add_argument("--allow_reference_tie_branches", type=fplc.str2bool, default=False)
  p.add_argument("--tie_branch_dir", type=str, default="")
  p.add_argument("--tie_branch_max_ulp", type=float, default=8.0)
  p.add_argument("--require_frozen_topk_gate", type=fplc.str2bool, default=False)
  return p


if __name__ == "__main__":
  jax.config.update("jax_default_prng_impl", "unsafe_rbg")
  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"
  args, rem = build_arg_parser().parse_known_args()
  cfg = pyconfig.initialize_pydantic([sys.argv[0]] + rem)
  assert args.atol is not None or args.max_kl_div is not None or args.enforce_length_bucket_gates
  assert not (cfg.use_multimodal and args.run_hf_model), "Multimodal does not support --run_hf_model."
  run_checker(cfg, args)
