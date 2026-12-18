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

"""Per-copy MoE router tie-branch screening and attribution for DeepSeek-V4.1 masked prefill."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from pathlib import Path
import time
from typing import Any

import numpy as np

from tests.utils import forward_pass_logit_checker as fplc
from tests.utils.deepseek_v41 import masked_prefill_gates, tie_branch_loader


@dataclasses.dataclass(frozen=True)
class _EvalCtx:
  """Thresholds and slicing context for comparing a copy trajectory against reference logits."""

  bucket_gates: Mapping[str, Any]
  effective_max_kl: float
  effective_min_cos: float
  tokens: np.ndarray | None
  clip_logits_epsilon: float | None
  atol_linf: float | None
  cos_sim_diagnostic_only: bool


def _align_ref_for_slot(
    ref_arr: np.ndarray, t_len: int, vocab: int, *, start_index: int, token_size: int | None, pos_mask: np.ndarray | None
) -> np.ndarray:
  """Aligns reference logits `[T_full, V]` to the evaluated slot slice `[t_len, vocab]`."""
  if pos_mask is not None and ref_arr.shape[0] != t_len:
    sliced = ref_arr if ref_arr.shape[0] == len(pos_mask) else ref_arr[start_index:token_size]
    if sliced.shape[0] != len(pos_mask):
      raise ValueError(f"Reference slice len {sliced.shape[0]} != pos_mask len {len(pos_mask)}.")
    return sliced[pos_mask, :vocab]
  if ref_arr.shape[0] == t_len:
    return ref_arr[:, :vocab]
  return ref_arr[start_index:token_size, :vocab][:t_len]


def _compute_branch_kl_matrix(
    cand_sliced_list: list[np.ndarray],
    pri_ref: np.ndarray,
    br_refs: list[np.ndarray],
    primary_kl_list: list[np.ndarray],
    clip_logits_epsilon: float | None,
) -> np.ndarray:
  """Computes `(num_unique, num_branches, t_len)` float64 KL sharing unchanged `pri_ref` tokens."""
  num_unique, num_branches = len(cand_sliced_list), len(br_refs)
  if num_unique == 0 or num_branches == 0:
    return np.empty((num_unique, num_branches, pri_ref.shape[0]), dtype=np.float64)
  out = np.repeat(np.asarray(primary_kl_list, dtype=np.float64)[:, None, :], num_branches, axis=1)
  for b_idx, br in enumerate(br_refs):
    if br.shape != pri_ref.shape:
      raise ValueError(f"Branch logits shape {br.shape} does not match primary {pri_ref.shape}.")
    active = np.flatnonzero(np.any(br != pri_ref, axis=-1))
    if len(active) > 0:
      br_sub = br[active]
      for u_idx in range(num_unique):
        cand_sub = np.asarray(cand_sliced_list[u_idx][active], dtype=np.float64)
        out[u_idx, b_idx, active] = fplc.per_token_kl_2d(br_sub, cand_sub, clip_logits_epsilon=clip_logits_epsilon)
  return out


def _eval_with_ctx(cand: np.ndarray, ref: np.ndarray, ctx: _EvalCtx, kl_vec: np.ndarray) -> tuple[bool, dict[str, Any]]:
  """Evaluates `cand` against `ref` using `_EvalCtx` thresholds and precomputed KL."""
  return masked_prefill_gates.evaluate_against_ref(
      cand,
      ref,
      tokens=ctx.tokens,
      bucket_gates=ctx.bucket_gates,
      effective_max_kl=ctx.effective_max_kl,
      effective_min_cos=ctx.effective_min_cos,
      clip_logits_epsilon=ctx.clip_logits_epsilon,
      atol_linf=ctx.atol_linf,
      cos_sim_diagnostic_only=ctx.cos_sim_diagnostic_only,
      precomputed_kl=kl_vec,
  )


def _best_tie_branch(cand: np.ndarray, kl_row: np.ndarray, br_refs: list[np.ndarray], ctx: _EvalCtx):
  """Selects the lowest-KL passing tie branch (or closest failing branch) for a primary failure."""
  kl_pass: list[tuple[float, float, int]] = []
  best_failed: int | None = None
  best_failed_max = best_failed_mean = float("inf")
  for b_idx in range(len(br_refs)):
    kl_vec = kl_row[b_idx]
    m_kl, mn_kl = float(np.max(kl_vec)), float(np.mean(kl_vec))
    p95, p99 = float(np.percentile(kl_vec, 95)), float(np.percentile(kl_vec, 99))
    kl_ok = bool(
        m_kl <= ctx.effective_max_kl
        and mn_kl <= float(ctx.bucket_gates["mean_kl"])
        and p95 <= float(ctx.bucket_gates["p95_kl"])
        and p99 <= float(ctx.bucket_gates["p99_kl"])
    )
    if kl_ok:
      kl_pass.append((m_kl, mn_kl, b_idx))
    elif best_failed is None or (
        np.isfinite(m_kl) and (not np.isfinite(best_failed_max) or (m_kl, mn_kl) < (best_failed_max, best_failed_mean))
    ):
      best_failed, best_failed_max, best_failed_mean = b_idx, m_kl, mn_kl

  kl_pass.sort()
  cand_indices = [b for _, _, b in kl_pass] or ([best_failed] if best_failed is not None else [])
  best_idx: int | None = None
  best_br_ok, best_br_m = False, None
  for b_idx in cand_indices:
    br_ok, br_m = _eval_with_ctx(cand, br_refs[b_idx], ctx, kl_row[b_idx])
    if best_idx is None or br_ok:
      best_idx, best_br_ok, best_br_m = b_idx, bool(br_ok), br_m
      if br_ok:
        break
  return best_idx, best_br_ok, best_br_m


def _select_unique_report(
    cand, pri_ok: bool, pri_metrics: dict[str, Any], *, kl_row, branch_list, br_refs, ctx: _EvalCtx
) -> dict[str, Any]:
  """Attributes one unique trajectory to `primary`, lowest-KL passing `tie_branch`, or `neither`."""
  if pri_ok:
    best_idx, best_br_ok, best_br_m, matched = None, False, None, "primary"
  else:
    best_idx, best_br_ok, best_br_m = _best_tie_branch(cand, kl_row, br_refs, ctx)
    matched = "tie_branch" if best_br_ok else "neither"
  has_br = best_idx is not None and best_br_m is not None
  win = branch_list[best_idx] if has_br and best_idx is not None else {}
  raw_id = (win.get("branch_id") or win.get("branch_name")) if has_br else None
  br_id = str(raw_id) if raw_id is not None else None
  raw_site = (win.get("site_tag") or win.get("site") or br_id) if has_br else None
  meta = {
      "branch_id": br_id,
      "site": str(raw_site) if raw_site is not None else None,
      "layer": int(win.get("layer", -1)) if has_br else None,
      "pos": int(win.get("pos", -1)) if has_br else None,
      "experts": list(win.get("experts", [])) if has_br else None,
      "gap_ulp": float(win.get("gap_ulp", float("inf"))) if has_br else None,
      "sha256": str(win.get("sha256", "")) if has_br else None,
      "generator_commit": str(win.get("generator_commit", "")) if has_br else None,
  }
  p_m = {
      "primary_passed": pri_ok,
      "primary_max_kl": float(pri_metrics["max_kl"]),
      "primary_mean_kl": float(pri_metrics["mean_kl"]),
  }
  p_n = {"primary_l2": float(pri_metrics["l2"]), "primary_l_inf": float(pri_metrics["l_inf"])}
  b_m = {
      "best_branch_passed": best_br_ok,
      "best_branch_id": br_id,
      "best_branch_max_kl": float(best_br_m["max_kl"]) if has_br and best_br_m else None,
  }
  b_n = {
      "best_branch_mean_kl": float(best_br_m["mean_kl"]) if has_br and best_br_m else None,
      "best_branch_l2": float(best_br_m["l2"]) if has_br and best_br_m else None,
      "best_branch_l_inf": float(best_br_m["l_inf"]) if has_br and best_br_m else None,
  }
  top = {"passed": matched in ("primary", "tie_branch"), "matched": matched, **p_m, **p_n, **b_m, **b_n}
  return {**top, **meta, "primary_metrics": pri_metrics, "best_branch_metrics": best_br_m}


def screen_and_attribute_copies(
    logits_np: np.ndarray,
    min_vocab_size: int,
    *,
    allow_reference_tie_branches: bool = False,
    tie_branch_dir: str | Path = "",
    tie_branch_max_ulp: float = 8.0,
    sample_name: str = "",
    primary_golden_logits: np.ndarray | None = None,
    bucket_gates: Mapping[str, Any] | None = None,
    effective_max_kl: float | None = None,
    effective_min_cos: float | None = None,
    tokens: np.ndarray | None = None,
    clip_logits_epsilon: float | None = None,
    atol_linf: float | None = None,
    cos_sim_diagnostic_only: bool = False,
    start_index: int = 0,
    token_size: int | None = None,
    pos_mask: np.ndarray | None = None,
    preloaded_branches: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
  """Screens `B` batch copies against `primary` and valid `<= max_ulp` tie branches.

  Uses unique per-copy attribution (requiring at least one primary match).
  """
  if not allow_reference_tie_branches:
    return {"allow_reference_tie_branches": False, "passed": True}
  if primary_golden_logits is None or bucket_gates is None or effective_max_kl is None or effective_min_cos is None:
    raise ValueError(
        "allow_reference_tie_branches=True requires primary_golden_logits, bucket_gates, "
        "effective_max_kl, and effective_min_cos."
    )
  logits_arr = np.asarray(logits_np)
  if logits_arr.ndim != 3 or 0 in logits_arr.shape or min_vocab_size <= 0:
    raise ValueError(f"Expected non-empty 3D logits_np, min_vocab_size > 0; got {logits_arr.shape}, {min_vocab_size}.")
  pm_arr = None if pos_mask is None else np.asarray(pos_mask, dtype=bool)
  if pm_arr is not None and (pm_arr.ndim != 1 or not bool(np.any(pm_arr))):
    raise ValueError("pos_mask must be 1D with at least one True position.")
  if pm_arr is not None and int(logits_arr.shape[1]) != int(np.sum(pm_arr)):
    raise ValueError(f"logits_np seq len {logits_arr.shape[1]} != pos_mask True count {int(np.sum(pm_arr))}.")

  ctx = _EvalCtx(
      bucket_gates, effective_max_kl, effective_min_cos, tokens, clip_logits_epsilon, atol_linf, cos_sim_diagnostic_only
  )
  num_rows, t_len = int(logits_arr.shape[0]), int(logits_arr.shape[1])
  unique_trajectories: list[int] = []
  copy_to_unique: dict[int, int] = {}
  for c in range(num_rows):
    hit = next((u for u in unique_trajectories if np.array_equal(logits_arr[c], logits_arr[u])), None)
    copy_to_unique[c] = hit if hit is not None else c
    if hit is None:
      unique_trajectories.append(c)

  slot_kw = {"start_index": start_index, "token_size": token_size, "pos_mask": pm_arr}
  pri_ref = _align_ref_for_slot(primary_golden_logits, t_len, min_vocab_size, **slot_kw)
  if pri_ref.shape[0] == 0:
    raise ValueError("Aligned primary reference logits must be non-empty.")
  cands = [logits_arr[u][:t_len, :min_vocab_size] for u in unique_trajectories]
  primary_kl_list = [fplc.per_token_kl_2d(pri_ref, c, clip_logits_epsilon=clip_logits_epsilon) for c in cands]
  primary_eval = {
      u: _eval_with_ctx(cands[i], pri_ref, ctx, primary_kl_list[i]) for i, u in enumerate(unique_trajectories)
  }

  dir_str, t0, lazy_skipped = str(tie_branch_dir).strip(), time.perf_counter(), False
  if preloaded_branches is not None:
    valid_branches = preloaded_branches
  elif dir_str.startswith("gs://") and all(ok for ok, _ in primary_eval.values()):
    if not tie_branch_loader.is_manifest_validated(dir_str, tie_branch_max_ulp):
      tie_branch_loader.validate_tie_branch_manifest(dir_str, max_ulp=tie_branch_max_ulp)
    valid_branches, lazy_skipped = {}, True
  elif not dir_str:
    raise ValueError("tie_branch_dir must be non-empty when allow_reference_tie_branches=True.")
  else:
    valid_branches = tie_branch_loader.load_and_validate_tie_branches(
        dir_str, sample_name=sample_name, max_ulp=tie_branch_max_ulp
    )
  t_load_s, t_eval_start = time.perf_counter() - t0, time.perf_counter()

  branch_list = list(valid_branches.values())
  br_refs = [_align_ref_for_slot(br["logits"], t_len, min_vocab_size, **slot_kw) for br in branch_list]
  total_kl_br = _compute_branch_kl_matrix(cands, pri_ref, br_refs, primary_kl_list, clip_logits_epsilon)
  unique_reports = {
      u: _select_unique_report(
          cands[i], *primary_eval[u], kl_row=total_kl_br[i], branch_list=branch_list, br_refs=br_refs, ctx=ctx
      )
      for i, u in enumerate(unique_trajectories)
  }

  per_copy = [{**unique_reports[copy_to_unique[c]], "copy": c} for c in range(num_rows)]
  any_pri = any(bool(e["primary_passed"]) for e in per_copy)
  all_valid = all(e["matched"] in ("primary", "tie_branch") and e["passed"] for e in per_copy)
  c0 = bool(per_copy[0]["primary_passed"]) if per_copy else False
  all_v = bool(any_pri and all_valid)
  d1 = {"allow_reference_tie_branches": True, "passed": all_v, "all_copies_valid": all_valid, "copy0_primary_pass": c0}
  d2 = {"any_copy_primary_pass": any_pri, "tie_branch_batch_gate_passed": all_v, "lazy_skipped_download": lazy_skipped}
  t_metric_s = time.perf_counter() - t_eval_start
  d3 = {"tie_branches_evaluated_count": len(valid_branches), "tie_load_s": t_load_s, "metric_eval_s": t_metric_s}
  copies = {
      "primary_passed_copies": [e["copy"] for e in per_copy if e["primary_passed"]],
      "primary_matched_copies": [e["copy"] for e in per_copy if e["matched"] == "primary"],
      "tie_branch_matched_copies": [e["copy"] for e in per_copy if e["matched"] == "tie_branch"],
      "unmatched_copies": [e["copy"] for e in per_copy if e["matched"] == "neither"],
  }
  return {**d1, **d2, **d3, **copies, "per_copy_tie_branch_report": per_copy}
