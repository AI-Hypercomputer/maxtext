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

"""Batch-slot determinism and rank-0 per-sample evaluation for masked prefill."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any

import jax
import numpy as np

from maxtext.utils import max_logging
from tests.utils import forward_pass_logit_checker as fplc
from tests.utils.deepseek_v41 import masked_prefill_gates, tie_branch_loader, tie_branch_matcher


def check_batch_slot_determinism(
    full_train_logits: np.ndarray,
    seq_len: int,
    min_vocab_size: int,
    *,
    rows_per_batch_shard: int = 1,
    rerun_train_logits: np.ndarray | None = None,
    allow_reference_tie_branches: bool = False,
    mean_diff_threshold: float = 1e-4,
    rel_tolerance: float = 5e-4,
    **tie_kwargs: Any,
) -> dict[str, Any]:
  """Checks compiled-rerun bitwise determinism and batch-slot parity / tie-branch attribution."""
  if rerun_train_logits is None:
    raise ValueError("rerun_train_logits is required to verify compiled rerun determinism.")
  run1 = np.ascontiguousarray(full_train_logits[:, :seq_len, :], dtype=np.float32)
  run2 = np.ascontiguousarray(rerun_train_logits[:, :seq_len, :], dtype=np.float32)
  if run1.shape != run2.shape:
    raise ValueError(f"Rerun logits shape {run2.shape} does not match first run {run1.shape}.")
  if run1.ndim != 3 or 0 in run1.shape or min_vocab_size <= 0:
    raise ValueError(f"Expected non-empty 3D logits and min_vocab_size > 0; got {run1.shape}, {min_vocab_size}.")

  both_finite = bool(np.all(np.isfinite(run1)) and np.all(np.isfinite(run2)))
  rerun_max_abs = float(np.max(np.abs(run1 - run2)))
  rerun_bitwise = bool(
      both_finite and rerun_max_abs == 0.0 and np.array_equal(run1.view(np.uint32), run2.view(np.uint32))
  )
  rerun_argmax = bool(both_finite and np.array_equal(np.argmax(run1, axis=-1), np.argmax(run2, axis=-1)))

  logits_np = run1[:, :, :min_vocab_size]
  num_rows, shard_rows = int(logits_np.shape[0]), max(1, int(rows_per_batch_shard))
  max_mag = float(np.max(np.abs(logits_np)))
  batch_tol = float(rel_tolerance) * max(max_mag, 1.0)
  row0 = logits_np[0]
  if num_rows > 1:
    diffs = [np.abs(logits_np[r] - row0) for r in range(1, num_rows)]
    max_batch_diff = max(float(np.max(d)) for d in diffs)
    mean_batch_diff = float(sum(float(np.sum(d, dtype=np.float64)) for d in diffs) / ((num_rows - 1) * row0.size))
  else:
    max_batch_diff, mean_batch_diff = 0.0, 0.0

  intra_max = 0.0
  if shard_rows > 1:
    for k in range(0, num_rows, shard_rows):
      grp = logits_np[k : k + shard_rows]
      if len(grp) > 1:
        intra_max = max(intra_max, float(np.max(np.abs(grp[1:] - grp[0:1]))))
  cross_idx = list(range(shard_rows, num_rows, shard_rows))
  cross_max = max((float(np.max(np.abs(logits_np[i] - row0))) for i in cross_idx), default=0.0)

  tie_res = tie_branch_matcher.screen_and_attribute_copies(
      logits_np, min_vocab_size, allow_reference_tie_branches=allow_reference_tie_branches, **tie_kwargs
  )
  sample_name = str(tie_kwargs.get("sample_name", ""))
  batch_ok = tie_res["passed"] if allow_reference_tie_branches else (mean_batch_diff <= float(mean_diff_threshold))
  passed = bool(rerun_bitwise and rerun_argmax and batch_ok)
  if allow_reference_tie_branches and jax.process_index() == 0:
    max_logging.log(
        f"[TIE_BRANCH_BATCH_GATE] sample={sample_name} passed={passed} "
        f"pri={tie_res.get('primary_passed_copies')} unmatched={tie_res.get('unmatched_copies')}"
    )

  return {
      "num_batch_rows_checked": num_rows,
      "rows_per_batch_shard": shard_rows,
      "rerun_max_abs_diff": rerun_max_abs,
      "rerun_bitwise_identical": rerun_bitwise,
      "rerun_argmax_identical": rerun_argmax,
      "max_batch_diff": max_batch_diff,
      "mean_batch_diff": mean_batch_diff,
      "intra_shard_checked": shard_rows > 1,
      "intra_shard_max_diff": intra_max,
      "cross_shard_max_diff": cross_max,
      "max_logit_magnitude": max_mag,
      "batch_det_tol": batch_tol,
      "mean_diff_threshold": float(mean_diff_threshold),
      **tie_res,
      "passed": passed,
  }


def extract_tie_flip_slice(
    dp: Mapping[str, Any], golden_logits: np.ndarray, start: int, end: int, vocab: int
) -> np.ndarray | None:
  """Extracts optional legacy `tie_flip_logits` slice matching `golden_logits` shape."""
  if dp.get("tie_flip_logits") is None:
    return None
  tie_arr = np.asarray(dp["tie_flip_logits"], dtype=np.float32)
  if tie_arr.ndim == 3 and tie_arr.shape[0] == 1 and golden_logits.ndim == 2:
    tie_arr = tie_arr[0]
  if tuple(tie_arr.shape) != tuple(golden_logits.shape) or not bool(np.all(np.isfinite(tie_arr))):
    raise ValueError("tie_flip_logits must be finite and match golden_logits shape.")
  return tie_arr[start:end, :vocab]


def evaluate_sample_on_rank0(
    *,
    idx: int,
    sample_name: str,
    dp: Mapping[str, Any],
    test_args: Any,
    thresholds_cfg: Mapping[str, Any],
    full_train_logits: np.ndarray,
    rerun_train_logits: np.ndarray,
    rows_per_batch_shard: int,
    ids: np.ndarray,
    decoder_segment_ids: np.ndarray,
    golden_logits: np.ndarray,
    seq_len: int,
    token_size: int,
    start_index: int,
    is_mm: bool,
    tt_full: np.ndarray | None,
    cos_diag: bool,
    tokenizer: Any,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
  """Evaluates all gates for one gathered sample strictly on `jax.process_index() == 0`."""
  min_vocab = min(full_train_logits.shape[-1], golden_logits.shape[-1])
  valid_mask = np.asarray(decoder_segment_ids[0, start_index:token_size], dtype=np.int32) > 0
  if not bool(np.any(valid_mask)):
    raise ValueError(f"Sample {sample_name!r} has zero non-padding positions in [{start_index}:{token_size}].")

  bucket = masked_prefill_gates.get_length_bucket_thresholds(int(np.sum(valid_mask)), thresholds_cfg=thresholds_cfg)
  eff_kl = (
      test_args.max_kl_div
      if (test_args.max_kl_div is not None and not test_args.enforce_length_bucket_gates)
      else float(bucket["max_kl"])
  )
  eff_cos = (
      test_args.min_cos_sim
      if (test_args.min_cos_sim is not None and not test_args.enforce_length_bucket_gates)
      else float(bucket["mean_cos_sim"])
  )

  golden_np = np.asarray(golden_logits[start_index:token_size, :min_vocab])
  tokens_np = np.asarray(ids[0, start_index:token_size])
  det_kw = {
      "rows_per_batch_shard": rows_per_batch_shard,
      "mean_diff_threshold": float(bucket["mean_batch_diff"]),
      "rel_tolerance": float(bucket["cross_shard_rel_warn"]),
      "allow_reference_tie_branches": bool(test_args.allow_reference_tie_branches),
      "tie_branch_dir": str(test_args.tie_branch_dir or ""),
      "tie_branch_max_ulp": float(test_args.tie_branch_max_ulp),
      "sample_name": sample_name,
      "bucket_gates": bucket,
      "effective_max_kl": eff_kl,
      "effective_min_cos": eff_cos,
      "clip_logits_epsilon": test_args.clip_logits_epsilon,
      "cos_sim_diagnostic_only": cos_diag,
      "start_index": start_index,
      "token_size": token_size,
  }
  tie_dir = str(det_kw["tie_branch_dir"])
  try:

    def _run_scoped_det(mask: np.ndarray) -> dict[str, Any]:
      """Runs batch determinism and tie-branch screening on `mask` positions."""
      return check_batch_slot_determinism(
          full_train_logits[:, start_index:token_size, :][:, mask, :],
          int(np.sum(mask)),
          min_vocab,
          rerun_train_logits=rerun_train_logits[:, start_index:token_size, :][:, mask, :],
          primary_golden_logits=golden_np[mask],
          tokens=tokens_np[mask],
          atol_linf=test_args.atol,
          pos_mask=mask,
          **det_kw,
      )

    def _parity(mask: np.ndarray, *, train_slice: np.ndarray, tie_flip: np.ndarray | None = None) -> dict[str, Any]:
      """Computes mathematical parity metrics on `mask` positions."""
      return masked_prefill_gates.check_mathematical_parity(
          train_slice[mask],
          golden_np[mask],
          min_cos_sim=None,
          clip_logits_epsilon=test_args.clip_logits_epsilon,
          tokens=tokens_np[mask],
          tie_flip_golden_logits=tie_flip,
      )

    text_metrics = text_gates = image_metrics = None
    t_mask = i_mask = None
    if is_mm:
      assert tt_full is not None
      raw_tt = tt_full[start_index:token_size]
      t_mask, i_mask = valid_mask & (raw_tt == -1), valid_mask & (raw_tt != -1)
      if not bool(np.any(t_mask)) or not bool(np.any(i_mask)):
        raise ValueError(f"Multimodal sample {sample_name!r} missing valid text or image positions.")
      t_bdet = _run_scoped_det(t_mask)
      mm_pri = t_bdet.get("primary_passed_copies", []) if det_kw["allow_reference_tie_branches"] else []
      copy_idx = mm_pri[0] if (mm_pri and 0 not in mm_pri) else 0
      train_np = np.asarray(full_train_logits[copy_idx, start_index:token_size, :min_vocab])
      text_metrics = {**_parity(t_mask, train_slice=train_np), **t_bdet}
      i_bdet = check_batch_slot_determinism(
          full_train_logits[:, start_index:token_size, :][:, i_mask, :],
          int(np.sum(i_mask)),
          min_vocab,
          rows_per_batch_shard=rows_per_batch_shard,
          rerun_train_logits=rerun_train_logits[:, start_index:token_size, :][:, i_mask, :],
      )
      image_metrics = {**_parity(i_mask, train_slice=train_np), **i_bdet}
      text_gates = masked_prefill_gates.evaluate_sample_gates(
          text_metrics, t_bdet, bucket, eff_kl, eff_cos, cos_sim_diagnostic_only=cos_diag, is_multimodal=True
      )
      if test_args.atol is not None:
        text_gates["l_inf_pass"] = bool(float(text_metrics["l_inf"]) <= float(test_args.atol))
      gated_scope, gated_bdet, gates = text_metrics, t_bdet, text_gates
      passed = bool(all(text_gates.values()))
      reasons = [f"text_positions.{k}=False" for k, v in text_gates.items() if not v]
    else:
      bdet = _run_scoped_det(valid_mask)
      pri_copies = bdet.get("primary_passed_copies", []) if det_kw["allow_reference_tie_branches"] else []
      copy_idx = pri_copies[0] if (pri_copies and 0 not in pri_copies) else 0
      tie_slice = (
          None
          if det_kw["allow_reference_tie_branches"]
          else extract_tie_flip_slice(dp, golden_logits, start_index, token_size, min_vocab)
      )
      train_np = np.asarray(full_train_logits[copy_idx, start_index:token_size, :min_vocab])
      parity = _parity(
          valid_mask, train_slice=train_np, tie_flip=tie_slice[valid_mask] if tie_slice is not None else None
      )
      gates = masked_prefill_gates.evaluate_sample_gates(
          parity, bdet, bucket, eff_kl, eff_cos, cos_sim_diagnostic_only=cos_diag, is_multimodal=False
      )
      if test_args.atol is not None:
        gates["l_inf_pass"] = bool(float(parity["l_inf"]) <= float(test_args.atol))
      gated_scope, gated_bdet = parity, bdet
      passed = bool(all(gates.values()))
      reasons = [f"all_positions.{k}=False" for k, v in gates.items() if not v]

    last_mask = t_mask if (is_mm and t_mask is not None) else valid_mask
    top10_ref = fplc.get_top_k_tokens_scores(np.asarray(golden_np[last_mask][-1:]), tokenizer, k=10, description="Ref")
    top10_mod = fplc.get_top_k_tokens_scores(np.asarray(train_np[last_mask][-1:]), tokenizer, k=10, description="MaxText")
    top10_cmp = fplc.compare_top_tokens(converted_tokens=top10_mod, golden_tokens=top10_ref)
  finally:
    tie_branch_loader.cleanup_cached_tie_branches(tie_dir, sample_name)

  record = {
      "index": idx,
      "name": sample_name,
      "is_multimodal": is_mm,
      "image_token_count": int(np.sum(i_mask)) if (is_mm and i_mask is not None) else 0,
      "seq_len": int(gated_scope["seq_len"]),
      "bucket": bucket["bucket"],
      "cos_sim_diagnostic_only": cos_diag,
      "max_kl": float(gated_scope["max_kl"]),
      "mean_kl": float(gated_scope["mean_kl"]),
      "p95_kl": float(gated_scope["p95_kl"]),
      "p99_kl": float(gated_scope["p99_kl"]),
      "last_token_top10_matches": int(gated_scope["last_token_top10_matches"]),
      "last_token_top10_overlap": top10_cmp["overlap_count"],
      "allow_reference_tie_branches": bool(gated_bdet.get("allow_reference_tie_branches", False)),
      "primary_matched_copies": gated_bdet.get("primary_matched_copies", []),
      "tie_branch_matched_copies": gated_bdet.get("tie_branch_matched_copies", []),
      "unmatched_copies": gated_bdet.get("unmatched_copies", []),
      "per_copy_tie_branch_report": gated_bdet.get("per_copy_tie_branch_report", []),
      "metrics": {**gated_scope, **gated_bdet},
      "gates": gates,
      "text_positions_metrics": text_metrics,
      "text_positions_gates": text_gates,
      "image_positions_metrics": image_metrics,
      "failure_reasons": reasons,
      "passed": passed,
  }
  max_logging.log(f"MASKED_PREFILL_SAMPLE_METRICS: {json.dumps(record)}")
  saved = (
      {
          "name": sample_name,
          "prompt": dp.get("formatted_prompt") or dp.get("prompt") or "",
          "tokens": ids[0, :seq_len].tolist(),
          "report": record,
      }
      if test_args.output_logits_path
      else None
  )
  return record, saved
