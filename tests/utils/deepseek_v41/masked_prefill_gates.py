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

"""Threshold config loader, float64 logit parity metrics, and gate evaluators for DeepSeek-V4.1."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import functools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from tests.utils import forward_pass_logit_checker as fplc

DEFAULT_THRESHOLDS_JSON_PATH = Path(__file__).resolve().parents[2] / "end_to_end/tpu/deepseek/v4.1-flash/thresholds.json"


def _req_float(
    m: Mapping[str, Any],
    key: str,
    ctx: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    default: float | None = None,
) -> float:
  """Returns validated finite float `m[key]` within `[lo, hi]`, or `default` when absent."""
  if key not in m:
    if default is not None:
      return default
    raise ValueError(f"{ctx}: missing required numeric field {key!r}.")
  raw = m[key]
  if isinstance(raw, bool) or not isinstance(raw, (int, float)):
    raise ValueError(f"{ctx}.{key}: expected number, got {type(raw).__name__}.")
  val = float(raw)
  if not np.isfinite(val) or (lo is not None and val < lo) or (hi is not None and val > hi):
    raise ValueError(f"{ctx}.{key} ({val}) must be finite and within [{lo}, {hi}].")
  return val


def _req_pos_int(m: Mapping[str, Any], key: str, ctx: str) -> int:
  """Returns validated strictly positive non-bool integer `m[key]`."""
  if key not in m or isinstance(m[key], bool) or not isinstance(m[key], int) or m[key] <= 0:
    raise ValueError(f"{ctx}.{key} must be a positive integer.")
  return m[key]


def _req_p95_p99(
    m: Mapping[str, Any], ctx: str, d95: float | None = None, d99: float | None = None
) -> tuple[float, float]:
  """Returns validated `(p95_kl, p99_kl)` pair enforcing `0 <= p95_kl <= p99_kl`."""
  p95, p99 = _req_float(m, "p95_kl", ctx, lo=0.0, default=d95), _req_float(m, "p99_kl", ctx, lo=0.0, default=d99)
  if p95 > p99:
    raise ValueError(f"{ctx}.p95_kl ({p95}) must be <= p99_kl ({p99}).")
  return p95, p99


def _parse_masked_prefill_thresholds_dict(raw_cfg: Mapping[str, Any], source: str) -> dict[str, Any]:
  """Validates and normalizes the `masked_prefill` section loaded from `thresholds.json`."""
  mp_cfg = raw_cfg.get("masked_prefill")
  if (
      not isinstance(mp_cfg, Mapping)
      or not isinstance(mp_cfg.get("length_buckets"), Mapping)
      or not mp_cfg["length_buckets"]
  ):
    raise ValueError(f"{source}: missing required 'masked_prefill.length_buckets' mapping.")
  ctx = f"{source}.masked_prefill"
  if "cos_sim_diagnostic_only" in mp_cfg and not isinstance(mp_cfg["cos_sim_diagnostic_only"], bool):
    raise ValueError(f"{ctx}.cos_sim_diagnostic_only must be a boolean.")
  d95, d99 = _req_p95_p99(mp_cfg, ctx)
  dcos, drel, dmdiff = (
      _req_float(mp_cfg, "mean_cos_sim", ctx, lo=-1.0, hi=1.0),
      _req_float(mp_cfg, "cross_shard_rel_warn", ctx, lo=0.0),
      _req_float(mp_cfg, "mean_batch_diff", ctx, lo=0.0),
  )

  normalized, seen_lens = {}, set()
  for b_name, raw_b in mp_cfg["length_buckets"].items():
    b_ctx = f"{ctx}.length_buckets[{b_name!r}]"
    if not isinstance(raw_b, Mapping):
      raise ValueError(f"{b_ctx}: bucket entry must be a JSON object.")
    max_seq = _req_pos_int(raw_b, "max_seq_len", b_ctx)
    if max_seq in seen_lens:
      raise ValueError(f"{b_ctx}: duplicate max_seq_len={max_seq}.")
    seen_lens.add(max_seq)
    max_kl, mean_kl = _req_float(raw_b, "max_kl", b_ctx, lo=0.0), _req_float(raw_b, "mean_kl", b_ctx, lo=0.0)
    if mean_kl > max_kl:
      raise ValueError(f"{b_ctx}.mean_kl ({mean_kl}) must be <= max_kl ({max_kl}).")
    p95, p99 = _req_p95_p99(raw_b, b_ctx, d95, d99)
    b1 = {
        "bucket": str(b_name),
        "max_seq_len": max_seq,
        "max_kl": max_kl,
        "mean_kl": mean_kl,
        "p95_kl": p95,
        "p99_kl": p99,
    }
    b2 = {"top1_agreement": _req_float(raw_b, "top1_agreement", b_ctx, lo=0.0, hi=1.0)}
    b2["mean_cos_sim"] = _req_float(raw_b, "mean_cos_sim", b_ctx, lo=-1.0, hi=1.0, default=dcos)
    b2["cross_shard_rel_warn"] = _req_float(raw_b, "cross_shard_rel_warn", b_ctx, lo=0.0, default=drel)
    b2["mean_batch_diff"] = _req_float(raw_b, "mean_batch_diff", b_ctx, lo=0.0, default=dmdiff)
    normalized[str(b_name)] = {**b1, **b2}
  r1 = {"p95_kl": d95, "p99_kl": d99, "mean_cos_sim": dcos, "mean_batch_diff": dmdiff, "cross_shard_rel_warn": drel}
  r2 = {"cos_sim_diagnostic_only": bool(mp_cfg.get("cos_sim_diagnostic_only", False)), "length_buckets": normalized}
  return {**r1, **r2, "ordered_buckets": sorted(normalized.values(), key=lambda b: int(b["max_seq_len"]))}


@functools.lru_cache(maxsize=16)
def _load_masked_prefill_thresholds_cached(resolved_path: str) -> dict[str, Any]:
  """Reads, parses, and caches `thresholds.json` by resolved path."""
  with open(resolved_path, "r", encoding="utf-8") as f:
    loaded = json.load(f)
  if not isinstance(loaded, Mapping):
    raise ValueError(f"--thresholds_json must contain a JSON object, got {type(loaded).__name__}")
  return _parse_masked_prefill_thresholds_dict(loaded, source=resolved_path)


def load_masked_prefill_thresholds(thresholds_json_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
  """Loads and validates `masked_prefill` thresholds from `thresholds.json`."""
  path_str = str(thresholds_json_path).strip() if thresholds_json_path else ""
  return copy.deepcopy(
      _load_masked_prefill_thresholds_cached(str(Path(path_str or DEFAULT_THRESHOLDS_JSON_PATH).resolve()))
  )


def get_length_bucket_thresholds(
    seq_len: int,
    *,
    thresholds_json_path: str | os.PathLike[str] | None = None,
    thresholds_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Returns the length-bucketed masked-prefill thresholds covering `seq_len`."""
  cfg = dict(thresholds_cfg) if thresholds_cfg is not None else load_masked_prefill_thresholds(thresholds_json_path)
  ordered = cfg["ordered_buckets"]
  return dict(next((b for b in ordered if seq_len <= int(b["max_seq_len"])), ordered[-1]))


def _as_2d_f64_pair(model_logits: np.ndarray, golden_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
  """Converts matching non-empty 2D logits to float64 and returns `(mod, ref, min_vocab)`."""
  mod_raw, ref_raw = np.asarray(model_logits, dtype=np.float64), np.asarray(golden_logits, dtype=np.float64)
  if mod_raw.ndim != 2 or ref_raw.ndim != 2 or mod_raw.shape[0] == 0 or mod_raw.shape[0] != ref_raw.shape[0]:
    raise ValueError(f"Expected matching non-empty 2D logits, got {mod_raw.shape} vs {ref_raw.shape}.")
  vocab = min(mod_raw.shape[1], ref_raw.shape[1])
  if vocab == 0:
    raise ValueError(f"Expected non-zero vocab dimension, got {mod_raw.shape} vs {ref_raw.shape}.")
  return mod_raw, ref_raw, vocab


def compute_logit_parity_metrics(
    model_logits: np.ndarray,
    golden_logits: np.ndarray,
    *,
    tokens: np.ndarray | None = None,
    clip_logits_epsilon: float | None = None,
    precomputed_kl: np.ndarray | None = None,
) -> dict[str, Any]:
  """Computes float64 KL, cosine similarity, L2/L_inf, and top-k parity metrics."""
  mod_raw, ref_raw, vocab = _as_2d_f64_pair(model_logits, golden_logits)
  mod_2d, ref_2d = mod_raw[:, :vocab], ref_raw[:, :vocab]
  if not (bool(np.all(np.isfinite(mod_2d))) and bool(np.all(np.isfinite(ref_2d)))):
    raise ValueError("FATAL: Non-finite logits (NaN or Inf)!")
  assert float(np.std(mod_2d)) > 1e-4 and float(np.std(ref_2d)) > 1e-4, "FATAL: Logits collapsed (std <= 1e-4)!"

  diff = mod_2d - ref_2d
  abs_diff = np.abs(diff)
  denom = np.maximum(np.linalg.norm(mod_2d, axis=-1) * np.linalg.norm(ref_2d, axis=-1), 1e-12)
  cos_sim = np.sum(mod_2d * ref_2d, axis=-1) / denom
  seq_len = int(mod_2d.shape[0])
  if precomputed_kl is not None:
    kl_vec = np.asarray(precomputed_kl, dtype=np.float64)
    if kl_vec.ndim != 1 or kl_vec.shape[0] != seq_len or not bool(np.all(np.isfinite(kl_vec))):
      raise ValueError(f"precomputed_kl must be finite with shape ({seq_len},), got {kl_vec.shape}.")
  else:
    kl_vec = fplc.per_token_kl_2d(ref_2d, mod_2d, clip_logits_epsilon=clip_logits_epsilon)

  top1_matches = int(np.sum(np.argmax(mod_2d, axis=-1) == np.argmax(ref_2d, axis=-1)))
  argmax_pos = int(np.argmax(kl_vec))
  toks = np.asarray(tokens).reshape(-1) if tokens is not None else None
  k_top = min(10, vocab)
  top10_m = set(np.argpartition(mod_2d[-1], -k_top)[-k_top:].tolist())
  top10_r = set(np.argpartition(ref_2d[-1], -k_top)[-k_top:].tolist())
  m1 = {"seq_len": seq_len, "max_kl": float(np.max(kl_vec)), "mean_kl": float(np.mean(kl_vec))}
  m2 = {"median_kl": float(np.median(kl_vec)), "p95_kl": float(np.percentile(kl_vec, 95))}
  m3 = {"p99_kl": float(np.percentile(kl_vec, 99)), "argmax_kl_pos": argmax_pos, "top1_matches": top1_matches}
  m4 = {"argmax_kl_token_id": int(toks[argmax_pos]) if toks is not None and len(toks) > argmax_pos else None}
  m5 = {"top1_agreement": float(top1_matches / max(1, seq_len)), "last_token_top10_matches": len(top10_m & top10_r)}
  m6 = {
      "mean_cos_sim": float(np.mean(cos_sim)),
      "min_cos_sim": float(np.min(cos_sim)),
      "argmin_cos_pos": int(np.argmin(cos_sim)),
  }
  m7 = {"l_inf": float(np.max(abs_diff)), "l2": float(np.linalg.norm(diff)), "mean_abs_diff": float(np.mean(abs_diff))}
  return {**m1, **m2, **m3, **m4, **m5, **m6, **m7}


def _gate_flags(
    m: Mapping[str, Any], b: Mapping[str, Any], max_kl: float, min_cos: float, cos_diag: bool
) -> dict[str, bool]:
  """Returns boolean pass flags for the six KL, top-1, and cosine parity criteria."""
  return {
      "max_kl_pass": bool(m["max_kl"] <= max_kl),
      "mean_kl_pass": bool(m["mean_kl"] <= float(b["mean_kl"])),
      "top1_agreement_pass": bool(m["top1_agreement"] >= float(b["top1_agreement"])),
      "p95_kl_pass": bool(m["p95_kl"] <= float(b["p95_kl"])),
      "p99_kl_pass": bool(m["p99_kl"] <= float(b["p99_kl"])),
      "mean_cos_sim_pass": True if cos_diag else bool(m["mean_cos_sim"] >= min_cos),
  }


def evaluate_against_ref(
    cand_logits: np.ndarray,
    ref_logits: np.ndarray,
    *,
    tokens: np.ndarray | None,
    bucket_gates: Mapping[str, Any],
    effective_max_kl: float,
    effective_min_cos: float,
    clip_logits_epsilon: float | None = None,
    atol_linf: float | None = None,
    cos_sim_diagnostic_only: bool = False,
    precomputed_kl: np.ndarray | None = None,
) -> tuple[bool, dict[str, Any]]:
  """Evaluates `cand_logits` against `ref_logits` using length-bucket thresholds."""
  metrics = compute_logit_parity_metrics(
      cand_logits, ref_logits, tokens=tokens, clip_logits_epsilon=clip_logits_epsilon, precomputed_kl=precomputed_kl
  )
  flags = _gate_flags(metrics, bucket_gates, effective_max_kl, effective_min_cos, cos_sim_diagnostic_only)
  passes = all(flags.values())
  if atol_linf is not None:
    metrics["l_inf_pass"] = bool(metrics["l_inf"] <= float(atol_linf))
    passes = passes and metrics["l_inf_pass"]
  return bool(passes), metrics


def evaluate_sample_gates(
    parity_metrics: Mapping[str, Any],
    batch_det: Mapping[str, Any],
    bucket_gates: Mapping[str, Any],
    effective_max_kl: float,
    effective_min_cos: float,
    *,
    cos_sim_diagnostic_only: bool = False,
    is_multimodal: bool = False,
) -> dict[str, bool]:
  """Evaluates all mathematical parity and batch/rerun determinism gates for one sample."""
  if is_multimodal and cos_sim_diagnostic_only:
    raise ValueError("cos_sim_diagnostic_only=True is forbidden for multimodal samples (M1..M8).")
  if batch_det.get("allow_reference_tie_branches", False):
    batch_pass = bool(
        batch_det.get("rerun_bitwise_identical") and batch_det.get("rerun_argmax_identical") and batch_det.get("passed")
    )
  else:
    raw_lim, raw_diff = batch_det.get("mean_diff_threshold"), batch_det.get("mean_batch_diff")
    limit = float(bucket_gates.get("mean_batch_diff", 1e-4) if raw_lim is None else raw_lim)
    mean_diff = float("inf") if raw_diff is None else float(raw_diff)
    batch_pass = bool(
        batch_det.get("rerun_bitwise_identical") and batch_det.get("rerun_argmax_identical") and mean_diff <= limit
    )
  return {
      **_gate_flags(parity_metrics, bucket_gates, effective_max_kl, effective_min_cos, cos_sim_diagnostic_only),
      "batch_determinism_pass": batch_pass,
  }


def check_mathematical_parity(
    model_logits: np.ndarray,
    golden_logits: np.ndarray,
    *,
    atol_linf: float | None = None,
    min_cos_sim: float | None = 0.999,
    max_kl: float | None = None,
    clip_logits_epsilon: float | None = None,
    tokens: np.ndarray | None = None,
    tie_flip_golden_logits: np.ndarray | None = None,
) -> dict[str, Any]:
  """Computes parity metrics with optional single-site `tie_flip_golden_logits` max-KL envelope."""
  kl_env = raw_max_kl = raw_pos = None
  if tie_flip_golden_logits is not None:
    mod_raw, ref_raw, vocab = _as_2d_f64_pair(model_logits, golden_logits)
    tie_np = np.asarray(tie_flip_golden_logits, dtype=np.float64)
    tie_np = tie_np[0] if (tie_np.ndim == 3 and tie_np.shape[0] == 1) else tie_np
    if tuple(tie_np.shape) != tuple(ref_raw.shape) or not bool(np.all(np.isfinite(tie_np))):
      raise ValueError("tie_flip_logits must be finite and match golden_logits exact shape.")
    kl_pri = fplc.per_token_kl_2d(ref_raw[:, :vocab], mod_raw[:, :vocab], clip_logits_epsilon=clip_logits_epsilon)
    kl_tie = fplc.per_token_kl_2d(tie_np[:, :vocab], mod_raw[:, :vocab], clip_logits_epsilon=clip_logits_epsilon)
    kl_env = np.minimum(kl_pri, kl_tie)
    raw_max_kl, raw_pos = float(np.max(kl_pri)), int(np.argmax(kl_pri))

  metrics = compute_logit_parity_metrics(
      model_logits, golden_logits, tokens=tokens, clip_logits_epsilon=clip_logits_epsilon, precomputed_kl=kl_env
  )
  metrics.update(
      raw_primary_max_kl=raw_max_kl if raw_max_kl is not None else float(metrics["max_kl"]),
      raw_primary_argmax_kl_pos=raw_pos if raw_pos is not None else int(metrics["argmax_kl_pos"]),
      tie_flip_envelope_used=kl_env is not None,
  )
  if atol_linf is not None:
    assert metrics["l_inf"] <= atol_linf, f"L-infinity norm {metrics['l_inf']:.4e} exceeds threshold {atol_linf}"
  if min_cos_sim is not None:
    assert (
        metrics["mean_cos_sim"] >= min_cos_sim
    ), f"Mean Cosine Similarity {metrics['mean_cos_sim']:.6f} below {min_cos_sim}"
  if max_kl is not None:
    assert metrics["max_kl"] <= max_kl, f"Max KL Divergence {metrics['max_kl']:.6e} exceeds threshold {max_kl}"
  return metrics
