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
  """Checks rerun bitwise determinism, batch-slot variance, and MoE router near-tie branch attribution."""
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

  d1 = {"num_batch_rows_checked": num_rows, "rows_per_batch_shard": shard_rows, "rerun_max_abs_diff": rerun_max_abs}
  d2 = {"rerun_bitwise_identical": rerun_bitwise, "rerun_argmax_identical": rerun_argmax}
  d3 = {"max_batch_diff": max_batch_diff, "mean_batch_diff": mean_batch_diff, "intra_shard_checked": shard_rows > 1}
  d4 = {"intra_shard_max_diff": intra_max, "cross_shard_max_diff": cross_max, "max_logit_magnitude": max_mag}
  d5 = {"batch_det_tol": batch_tol, "mean_diff_threshold": float(mean_diff_threshold)}
  return {**d1, **d2, **d3, **d4, **d5, **tie_res, "passed": passed}


def extract_tie_flip_slice(
    dp: Mapping[str, Any], golden_logits: np.ndarray, start: int, end: int, vocab: int
) -> np.ndarray | None:
  """Extracts optional legacy `tie_flip_logits` MoE router near-tie reference slice matching `golden_logits`."""
  if dp.get("tie_flip_logits") is None:
    return None
  tie_arr = np.asarray(dp["tie_flip_logits"], dtype=np.float32)
  if tie_arr.ndim == 3 and tie_arr.shape[0] == 1 and golden_logits.ndim == 2:
    tie_arr = tie_arr[0]
  if tuple(tie_arr.shape) != tuple(golden_logits.shape) or not bool(np.all(np.isfinite(tie_arr))):
    raise ValueError("tie_flip_logits must be finite and match golden_logits shape.")
  return tie_arr[start:end, :vocab]


def _apply_atol_gate(
    gates: dict[str, bool],
    prefix: str,
    parity_l_inf: float,
    batch_masked: np.ndarray,
    golden_masked: np.ndarray,
    *,
    allow_tie: bool,
    atol: float | None,
) -> list[str]:
  """Enforces `--atol` across all copies in default mode or selected primary copy in tie mode."""
  if atol is None:
    return [f"{prefix}.{k}=False" for k, v in gates.items() if not v]
  if allow_tie:
    gates["l_inf_pass"] = bool(float(parity_l_inf) <= float(atol))
    return [f"{prefix}.{k}=False" for k, v in gates.items() if not v]
  ref = np.asarray(golden_masked, dtype=np.float64)
  batch_f = np.asarray(batch_masked, dtype=np.float64)
  per_copy = [
      float(np.max(np.abs(batch_f[c] - ref))) if bool(np.all(np.isfinite(batch_f[c]))) else float("inf")
      for c in range(batch_f.shape[0])
  ]
  worst_c = max(range(len(per_copy)), key=per_copy.__getitem__)
  worst_err = per_copy[worst_c]
  ok = bool(np.isfinite(worst_err) and worst_err <= float(atol))
  gates["l_inf_pass"] = ok
  reasons = [f"{prefix}.{k}=False" for k, v in gates.items() if not v]
  if not ok:
    reasons.append(f"{prefix}.l_inf_copy_{worst_c}={worst_err:.6g} > atol={float(atol):.6g}")
  return reasons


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
    emit_metrics_log: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
  """Evaluates all gates for one gathered sample strictly on `jax.process_index() == 0`."""
  min_vocab = min(full_train_logits.shape[-1], golden_logits.shape[-1])
  valid_mask = np.asarray(decoder_segment_ids[0, start_index:token_size], dtype=np.int32) > 0
  if not bool(np.any(valid_mask)):
    raise ValueError(f"Sample {sample_name!r} has zero non-padding positions in [{start_index}:{token_size}].")

  bucket = masked_prefill_gates.get_length_bucket_thresholds(int(np.sum(valid_mask)), thresholds_cfg=thresholds_cfg)
  use_kl = test_args.max_kl_div is not None and not test_args.enforce_length_bucket_gates
  eff_kl = test_args.max_kl_div if use_kl else float(bucket["max_kl"])
  use_cos = test_args.min_cos_sim is not None and not test_args.enforce_length_bucket_gates
  eff_cos = test_args.min_cos_sim if use_cos else float(bucket["mean_cos_sim"])

  batch_slice = full_train_logits[:, start_index:token_size, :]
  rerun_slice = rerun_train_logits[:, start_index:token_size, :]
  golden_np = np.asarray(golden_logits[start_index:token_size, :min_vocab])
  tokens_np = np.asarray(ids[0, start_index:token_size])
  allow_tie, tie_dir = bool(test_args.allow_reference_tie_branches), str(test_args.tie_branch_dir or "")
  d_a = {"rows_per_batch_shard": rows_per_batch_shard, "mean_diff_threshold": float(bucket["mean_batch_diff"])}
  d_b = {"rel_tolerance": float(bucket["cross_shard_rel_warn"]), "allow_reference_tie_branches": allow_tie}
  d_c = {"tie_branch_dir": tie_dir, "tie_branch_max_ulp": float(test_args.tie_branch_max_ulp), "sample_name": sample_name}
  d_d = {"bucket_gates": bucket, "effective_max_kl": eff_kl, "effective_min_cos": eff_cos}
  d_e = {"clip_logits_epsilon": test_args.clip_logits_epsilon, "cos_sim_diagnostic_only": cos_diag}
  det_kw = {**d_a, **d_b, **d_c, **d_d, **d_e, "start_index": start_index, "token_size": token_size}
  try:

    def _run_scoped_det(mask: np.ndarray) -> dict[str, Any]:
      """Runs batch determinism and tie-branch screening on `mask` positions."""
      r_kw = {"rerun_train_logits": rerun_slice[:, mask, :], "primary_golden_logits": golden_np[mask]}
      m_kw = {"tokens": tokens_np[mask], "atol_linf": test_args.atol, "pos_mask": mask}
      return check_batch_slot_determinism(batch_slice[:, mask, :], int(np.sum(mask)), min_vocab, **r_kw, **m_kw, **det_kw)

    def _parity(mask: np.ndarray, *, train_slice: np.ndarray, tie_flip: np.ndarray | None = None) -> dict[str, Any]:
      """Computes mathematical parity metrics on `mask` positions."""
      p_kw = {"min_cos_sim": None, "clip_logits_epsilon": test_args.clip_logits_epsilon, "tokens": tokens_np[mask]}
      return masked_prefill_gates.check_mathematical_parity(
          train_slice[mask], golden_np[mask], **p_kw, tie_flip_golden_logits=tie_flip
      )

    text_metrics = text_gates = image_metrics = t_mask = i_mask = None
    if is_mm:
      assert tt_full is not None
      raw_tt = tt_full[start_index:token_size]
      t_mask, i_mask = valid_mask & (raw_tt == -1), valid_mask & (raw_tt != -1)
      if not bool(np.any(t_mask)) or not bool(np.any(i_mask)):
        raise ValueError(f"Multimodal sample {sample_name!r} missing valid text or image positions.")
      t_bdet = _run_scoped_det(t_mask)
      mm_pri = t_bdet.get("primary_passed_copies", []) if allow_tie else []
      copy_idx = mm_pri[0] if (mm_pri and 0 not in mm_pri) else 0
      train_np = np.asarray(batch_slice[copy_idx, :, :min_vocab])
      text_metrics = {**_parity(t_mask, train_slice=train_np), **t_bdet}
      i_batch, i_rerun = batch_slice[:, i_mask, :], rerun_slice[:, i_mask, :]
      if not (bool(np.all(np.isfinite(i_batch))) and bool(np.all(np.isfinite(i_rerun)))):
        image_metrics = {"status": "unavailable", "reason": "Non-finite image logits in batch copies or rerun."}
      else:
        try:
          img_parity = _parity(i_mask, train_slice=train_np)
        except (ValueError, AssertionError) as exc:
          image_metrics = {"status": "unavailable", "reason": str(exc)}
        else:
          d_img = {"rows_per_batch_shard": rows_per_batch_shard, "rerun_train_logits": i_rerun}
          i_bdet = check_batch_slot_determinism(i_batch, int(np.sum(i_mask)), min_vocab, **d_img)
          image_metrics = {**img_parity, **i_bdet}
      text_gates = masked_prefill_gates.evaluate_sample_gates(
          text_metrics, t_bdet, bucket, eff_kl, eff_cos, cos_sim_diagnostic_only=cos_diag, is_multimodal=True
      )
      gate_mask, scope_prefix, gated_scope, gated_bdet, gates = t_mask, "text_positions", text_metrics, t_bdet, text_gates
    else:
      bdet = _run_scoped_det(valid_mask)
      pri_copies = bdet.get("primary_passed_copies", []) if allow_tie else []
      copy_idx = pri_copies[0] if (pri_copies and 0 not in pri_copies) else 0
      tie_slice = None if allow_tie else extract_tie_flip_slice(dp, golden_logits, start_index, token_size, min_vocab)
      train_np = np.asarray(batch_slice[copy_idx, :, :min_vocab])
      tie_sub = tie_slice[valid_mask] if tie_slice is not None else None
      parity = _parity(valid_mask, train_slice=train_np, tie_flip=tie_sub)
      gates = masked_prefill_gates.evaluate_sample_gates(
          parity, bdet, bucket, eff_kl, eff_cos, cos_sim_diagnostic_only=cos_diag, is_multimodal=False
      )
      gate_mask, scope_prefix, gated_scope, gated_bdet = valid_mask, "all_positions", parity, bdet

    b_m, g_m = batch_slice[:, gate_mask, :min_vocab], golden_np[gate_mask]
    reasons = _apply_atol_gate(
        gates, scope_prefix, gated_scope["l_inf"], b_m, g_m, allow_tie=allow_tie, atol=test_args.atol
    )
    passed = bool(all(gates.values()))
    last_mask = t_mask if (is_mm and t_mask is not None) else valid_mask
    top10_ref = fplc.get_top_k_tokens_scores(np.asarray(golden_np[last_mask][-1:]), tokenizer, k=10, description="Ref")
    top10_mod = fplc.get_top_k_tokens_scores(np.asarray(train_np[last_mask][-1:]), tokenizer, k=10, description="MaxText")
    top10_cmp = fplc.compare_top_tokens(converted_tokens=top10_mod, golden_tokens=top10_ref)
  finally:
    tie_branch_loader.cleanup_cached_tie_branches(tie_dir, sample_name)

  img_cnt = int(np.sum(i_mask)) if (is_mm and i_mask is not None) else 0
  r1 = {"index": idx, "name": sample_name, "is_multimodal": is_mm, "image_token_count": img_cnt}
  r2 = {"seq_len": int(gated_scope["seq_len"]), "bucket": bucket["bucket"], "cos_sim_diagnostic_only": cos_diag}
  r3 = {"max_kl": float(gated_scope["max_kl"]), "mean_kl": float(gated_scope["mean_kl"])}
  r4 = {"p95_kl": float(gated_scope["p95_kl"]), "p99_kl": float(gated_scope["p99_kl"])}
  r5 = {"last_token_top10_matches": int(gated_scope["last_token_top10_matches"])}
  r6 = {"last_token_top10_overlap": top10_cmp["overlap_count"], "allow_reference_tie_branches": allow_tie}
  r7 = {"primary_matched_copies": gated_bdet.get("primary_matched_copies", [])}
  r8 = {"tie_branch_matched_copies": gated_bdet.get("tie_branch_matched_copies", [])}
  r9 = {"unmatched_copies": gated_bdet.get("unmatched_copies", [])}
  r10 = {"per_copy_tie_branch_report": gated_bdet.get("per_copy_tie_branch_report", [])}
  r11 = {"metrics": {**gated_scope, **gated_bdet}, "gates": gates, "text_positions_metrics": text_metrics}
  r12 = {"text_positions_gates": text_gates, "image_positions_metrics": image_metrics}
  rec_a = {**r1, **r2, **r3, **r4, **r5, **r6, **r7, **r8, **r9}
  record = {**rec_a, **r10, **r11, **r12, "failure_reasons": reasons, "passed": passed}
  if emit_metrics_log:
    max_logging.log(f"MASKED_PREFILL_SAMPLE_METRICS: {json.dumps(record)}")
  saved = None
  if test_args.output_logits_path:
    prompt = dp.get("formatted_prompt") or dp.get("prompt") or ""
    saved = {"name": sample_name, "prompt": prompt, "tokens": ids[0, :seq_len].tolist(), "report": record}
  return record, saved
