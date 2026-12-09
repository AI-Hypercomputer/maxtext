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
from collections.abc import Sequence
import functools
import json
import math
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
from tests.utils.deepseek_v41 import logit_runner, masked_prefill_gates, masked_prefill_sample_eval, tie_branch_loader

absl.logging.set_verbosity(absl.logging.INFO)
_STRICT_JSON_DUMPS = functools.partial(json.dumps, allow_nan=False)


def _gather_and_free_logits(raw_logits: Any, seq_len: int) -> tuple[np.ndarray, int]:
  """Slices active sequence positions, allgathers across JAX processes, and frees device buffers."""
  sliced = raw_logits[:, :seq_len, :]
  sh = sliced.sharding if isinstance(sliced, jax.Array) else None
  rps = int(sh.shard_shape(sliced.shape)[0]) if sh is not None else int(sliced.shape[0])
  allg = jax.experimental.multihost_utils.process_allgather(sliced, tiled=True)
  host_logits = np.array(allg, dtype=np.float32, copy=True)
  for arr in (sliced, raw_logits):
    if isinstance(arr, jax.Array) and not arr.is_deleted():
      arr.delete()
  return host_logits, rps


def _sync_any_host_failed(local_failed: bool) -> bool:
  """Collectively broadcasts failure status across all JAX processes."""
  flag = jnp.asarray([1 if local_failed else 0], dtype=jnp.int32)
  return bool(np.any(np.asarray(jax.experimental.multihost_utils.process_allgather(flag)) > 0))


def _sync_or_raise(exc: Exception | None, peer_msg: str) -> None:
  """Synchronizes rank-0 error state across hosts and raises locally or on peers."""
  if _sync_any_host_failed(exc is not None):
    raise exc if exc is not None else RuntimeError(peer_msg)


def _sanitize_value(obj: Any, path: str = "") -> tuple[Any, list[str]]:
  """Recursively replaces non-finite floats with `None` and records replaced field paths."""
  if isinstance(obj, (float, np.floating)):
    fv = float(obj)
    return (None, [path or "<root>"]) if not math.isfinite(fv) else (fv, [])
  if isinstance(obj, np.integer):
    return int(obj), []
  if isinstance(obj, (np.ndarray, list, tuple)):
    seq = obj.tolist() if isinstance(obj, np.ndarray) else obj
    items = [_sanitize_value(v, f"{path}[{i}]") for i, v in enumerate(seq)]
    return [x for x, _ in items], [p for _, ps in items for p in ps]
  if isinstance(obj, dict):
    items = {k: _sanitize_value(v, f"{path}.{k}" if path else str(k)) for k, v in obj.items()}
    return {k: v for k, (v, _) in items.items()}, [p for _, ps in items.values() for p in ps]
  return obj, []


def _sanitize_report(payload: dict[str, Any], extra: Sequence[str] = ()) -> dict[str, Any]:
  """Sanitizes non-finite diagnostics to `None` and attaches reason metadata when any were found."""
  clean, rf = _sanitize_value(payload)
  fields = list(dict.fromkeys([*rf, *extra]))
  msg = f"Non-finite float(s) serialized as null: {', '.join(fields)}"
  return {**clean, "non_finite_fields": fields, "non_finite_reason": msg} if fields else clean


def _agg_kl(reports: list[dict[str, Any]], key: str, *, use_mean: bool = False) -> float | None:
  """Aggregates finite sample KL values, returning `None` if any sample value is missing or non-finite."""
  if not reports:
    return 0.0
  vals = [r.get(key) for r in reports]
  if any(v is None or not math.isfinite(float(v)) for v in vals):
    return None
  return float(np.mean([float(v) for v in vals])) if use_mean else max(float(v) for v in vals)


def _build_masked_prefill_summary(reports: list[dict[str, Any]], failed: list[dict[str, Any]]) -> dict[str, Any]:
  """Builds the overall rank-0 summary dictionary across text and multimodal samples."""
  txt, mm = [r for r in reports if not r["is_multimodal"]], [r for r in reports if r["is_multimodal"]]
  t_s = {"num_samples": len(txt), "num_passed": sum(r["passed"] for r in txt), "sample_names": [r["name"] for r in txt]}
  m_s = {"num_samples": len(mm), "num_passed": sum(r["passed"] for r in mm), "sample_names": [r["name"] for r in mm]}
  m_s["total_image_tokens"] = sum(r["image_token_count"] for r in mm)
  kls = {k: _agg_kl(reports, k, use_mean=k == "mean_kl") for k in ("max_kl", "mean_kl", "p95_kl", "p99_kl")}
  ok, n_ok = not failed, sum(r["passed"] for r in reports)
  s0 = {"passed": ok, "all_passed": ok, "num_samples": len(reports), "num_passed": n_ok}
  raw = {**s0, **kls, "text_only_summary": t_s, "multimodal_summary": m_s, "samples": reports}
  extra = [f"samples[{i}].{fp}" for i, rep in enumerate(reports) for fp in (rep.get("non_finite_fields") or ())]
  extra.extend(k for k in kls if reports and raw[k] is None)
  return _sanitize_report(raw, extra)


def _run_golden_masked_prefill(config, test_args, model, mesh, tokenizer) -> list[dict[str, Any]]:
  """Runs masked-prefill checks across all golden samples (all hosts forward; rank-0 evaluates)."""
  pidx, mm_dir = int(jax.process_index()), str(test_args.mm_golden_dir)
  is_v3 = deepseek_v41_frozen_topk.is_mm_v3_golden_path
  thresholds_cfg = masked_prefill_gates.load_masked_prefill_thresholds(test_args.thresholds_json or "")
  req_ftk = bool(test_args.require_frozen_topk_gate or is_v3(mm_dir) or is_v3(test_args.golden_logits_path))
  tie_dir, allow_branches = str(test_args.tie_branch_dir or ""), bool(test_args.allow_reference_tie_branches)

  manifest_err = ""
  if allow_branches and tie_dir.startswith("gs://") and pidx == 0:
    try:
      tie_branch_loader.validate_tie_branch_manifest(tie_dir, max_ulp=float(test_args.tie_branch_max_ulp))
    except Exception as exc:  # pylint: disable=broad-except
      manifest_err = f"{type(exc).__name__}: {exc}"
  _sync_or_raise(RuntimeError(manifest_err) if manifest_err else None, "Rank 0 tie-branch manifest validation failed.")

  tp, mp = str(test_args.golden_logits_path or "").strip(), str(mm_dir).strip()
  srcs = [("text", tp)] * bool(tp) + [("mm", mp)] * bool(mp)
  if not srcs:
    srcs = [("default", f"{MAXTEXT_TEST_ASSETS_ROOT}/golden_logits/golden_data_{config.model_name}.jsonl")]
  golden_data: list[dict[str, Any]] = []
  for kind, gp in srcs:
    entries = logit_runner.load_golden_entries(gp, require_frozen_topk=req_ftk and bool(tp or mp))
    has_mm = [logit_runner.has_ds41_mm_images(e) for e in entries]
    if not entries or (kind == "mm" and not any(has_mm)) or (kind == "text" and mp and all(has_mm)):
      raise ValueError(f"No golden entries loaded for {kind} source {gp!r}.")
    golden_data.extend(entries)
  eval_step_nnx, nnx_state = fplc.make_eval_step_nnx(model, mesh, getattr(config, "logical_axis_rules", None))

  sample_reports, failed_samples, all_saved = [], [], []
  ftk_fn = deepseek_v41_frozen_topk.run_frozen_topk_forward_nnx
  for idx, dp in enumerate(golden_data):
    sample_name = logit_runner.resolve_sample_name(dp, f"sample_{idx}")
    ids, seg_ids, pos, golden_logits, seq_len, images, image_masks, _ = logit_runner.get_data_with_masks(
        dp, config, max_images_per_sample=int(test_args.max_images_per_sample)
    )
    tok_sz = min(int(test_args.token_size), seq_len) if test_args.token_size else seq_len
    start_idx = 1 if test_args.skip_first_token else 0
    is_mm = logit_runner.has_ds41_mm_images(dp)
    img_id = logit_runner.resolve_ds41_image_token_id(config)
    vt1 = {"sample_name": sample_name, "sample_tokens": ids[0, :seq_len], "seq_len": seq_len}
    vt2 = {"start_index": start_idx, "token_size": tok_sz, "is_mm_sample": is_mm, "ds41_image_token_id": img_id}
    tt_full = logit_runner.validate_sample_token_types(dp, **vt1, **vt2)
    cos_diag = bool(dp.get("cos_sim_diagnostic_only", False))
    if is_mm and cos_diag:
      raise ValueError("cos_sim_diagnostic_only=True is forbidden for multimodal samples (M1..M8).")
    use_ftk = logit_runner.check_frozen_topk_prereqs(
        dp, sample_name=sample_name, is_mm_sample=is_mm, require_frozen_topk_gate=req_ftk
    )
    ftk_kw = {}
    if use_ftk:
      f1 = {"sample_name": sample_name, "ids": ids, "decoder_positions": pos, "decoder_segment_ids": seg_ids}
      f2 = {"images": images, "image_masks": image_masks, "seq_len": seq_len}
      f3 = {"raw_indexer_topk": dp["ref_indexer_topk"], "raw_indexer_layer_ids": dp["ref_indexer_layer_ids"]}
      ftk_kw = {**f1, **f2, **f3}
    ev_in = (nnx_state, ids, pos, seg_ids, images, image_masks)
    runs = []
    for _ in range(2):
      raw = ftk_fn(model, config, mesh, dp["ref_topk_experts"], **ftk_kw) if use_ftk else eval_step_nnx(*ev_in)
      runs.append(_gather_and_free_logits(raw, seq_len))
    full_logits, rows_per_shard, rerun_logits = runs[0][0], runs[0][1], runs[1][0]

    rank0_exc: Exception | None = None
    if pidx == 0:
      try:
        e1 = {"idx": idx, "sample_name": sample_name, "dp": dp, "test_args": test_args, "thresholds_cfg": thresholds_cfg}
        e2 = {"full_train_logits": full_logits, "rerun_train_logits": rerun_logits}
        e3 = {"rows_per_batch_shard": rows_per_shard, "ids": ids, "decoder_segment_ids": seg_ids}
        e4 = {"golden_logits": golden_logits, "seq_len": seq_len, "token_size": tok_sz, "start_index": start_idx}
        e5 = {"is_mm": is_mm, "tt_full": tt_full, "cos_diag": cos_diag, "tokenizer": tokenizer, "emit_metrics_log": False}
        rec, saved = masked_prefill_sample_eval.evaluate_sample_on_rank0(**e1, **e2, **e3, **e4, **e5)
        rec = _sanitize_report(rec)
        rec_json = _STRICT_JSON_DUMPS(rec)
        max_logging.log(f"MASKED_PREFILL_SAMPLE_METRICS: {rec_json}")
        max_logging.log(f"MASKED_PREFILL_SAMPLE_REPORT: {rec_json}")
        sample_reports.append(rec)
        if not rec["passed"]:
          failed_samples.append(rec)
        if saved is not None:
          all_saved.append(_sanitize_report({**saved, "report": rec}))
      except Exception as exc:  # pylint: disable=broad-except
        rank0_exc = exc
    del full_logits, rerun_logits
    _sync_or_raise(rank0_exc, f"Rank 0 failed evaluating sample {sample_name!r}; see rank 0 logs.")

  summary_exc: Exception | None = None
  if pidx == 0:
    try:
      summary = _build_masked_prefill_summary(sample_reports, failed_samples)
      max_logging.log(f"MASKED_PREFILL_SUMMARY: {_STRICT_JSON_DUMPS(summary)}")
      if test_args.output_json:
        Path(test_args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(test_args.output_json).write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
      if test_args.output_logits_path and all_saved:
        Path(test_args.output_logits_path).parent.mkdir(parents=True, exist_ok=True)
        with jsonlines.open(test_args.output_logits_path, "w", dumps=_STRICT_JSON_DUMPS) as f:
          for item in all_saved:
            f.write(item)
    except Exception as exc:  # pylint: disable=broad-except
      summary_exc = exc
  _sync_or_raise(summary_exc, "Rank 0 failed writing masked-prefill summary; see rank 0 logs.")

  if _sync_any_host_failed(bool(failed_samples) if pidx == 0 else False):
    if pidx == 0:
      raise AssertionError(f"failed masked-prefill gates ({len(failed_samples)}): {[r['name'] for r in failed_samples]}")
    raise AssertionError("Rank 0 failed masked-prefill gates; see rank 0 logs.")
  return sample_reports


def main(config, test_args, *, preloaded_model: Any = None):  # pylint: disable=redefined-outer-name
  """Entrypoint for masked-prefill verification."""
  if test_args.run_hf_model and str(test_args.thresholds_json or "").strip():
    raise ValueError("--thresholds_json is not supported with --run_hf_model; use pre-loaded goldens.")
  if test_args.run_hf_model:
    return fplc.main(config, test_args, preloaded_model=preloaded_model)
  mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  hf_p, trc = getattr(test_args, "hf_model_path", ""), getattr(test_args, "trust_remote_code", True)
  tok = fplc.load_tokenizer(config, hf_model_path=hf_p, trust_remote_code=trc, run_hf_model=False)
  model = fplc.init_maxtext_model(config, mesh, preloaded_model=preloaded_model)
  return _run_golden_masked_prefill(config, test_args, model, mesh, tok)


def run_checker(config, test_args, *, preloaded_model: Any = None):  # pylint: disable=redefined-outer-name
  """CLI wrapper that exits with code 42 when any logit-parity check fails."""
  msgs = ("failed masked-prefill gates", "forward logit samples failed gates", "KL divergence values")
  fplc.run_checker_with_gate_exit(main, config, test_args, gate_error_substrings=msgs, preloaded_model=preloaded_model)


def build_arg_parser() -> argparse.ArgumentParser:
  """Builds the CLI `ArgumentParser` extending `forward_pass_logit_checker`."""
  p = fplc.build_arg_parser()
  p.set_defaults(max_kl_div=0.08)
  for k in ("--mm_golden_dir", "--output_json", "--thresholds_json", "--tie_branch_dir"):
    p.add_argument(k, type=str, default="")
  p.add_argument("--min_cos_sim", type=float, default=0.999)
  p.add_argument("--max_images_per_sample", type=int, default=4)
  p.add_argument("--enforce_length_bucket_gates", type=fplc.str2bool, default=True)
  p.add_argument("--allow_reference_tie_branches", type=fplc.str2bool, default=False)
  p.add_argument("--tie_branch_max_ulp", type=float, default=8.0)
  p.add_argument("--require_frozen_topk_gate", type=fplc.str2bool, default=False)
  return p


if __name__ == "__main__":
  jax.config.update("jax_default_prng_impl", "unsafe_rbg")
  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"
  args, rem = build_arg_parser().parse_known_args()
  cfg = pyconfig.initialize_pydantic([sys.argv[0]] + rem)
  assert not (cfg.use_multimodal and args.run_hf_model), "Multimodal does not support --run_hf_model."
  run_checker(cfg, args)
