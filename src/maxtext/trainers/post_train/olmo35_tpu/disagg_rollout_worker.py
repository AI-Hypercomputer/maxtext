#!/usr/bin/env python3
"""Disaggregated 4-chip (2x2x1 = 8 TCs) Async vLLM-TPU Rollout + Verifier Worker v2 for OLMo 3.5 Small!
Upgrades over v1:
  - Uses verifiers.py (all 25 IFEval, 24 RLVR-IFeval, GPQA/MMLU-Pro MCQ, KodCode Python sandbox, SymPy math)
  - Uses train_mix_v2.jsonl (10,600+ 13-gram decontaminated hard Math/STEM/IF/Code/Tool/RULER prompts)
  - Defaults to top_p=1.0, top_k=-1, temperature=1.0 so vLLM logprobs equal exact raw full-vocab log-softmax!
  - Dynamic Difficulty Filtering: rejects 0%/100% pass-rate prompts online so rollout chips stay on high-ROI frontier items!
  - Cross-Tokenizer UTF-8 Span-Aligned Qwen OPD (--qwen-teacher-url): scores on-policy OLMo rollouts with a frozen Qwen3.5/3.6
    teacher server and computes exact per-OLMo-token span logprobs log P_Qwen(span_k) = sum_{j in span_k} log P_Qwen(tok_j)!
"""
import argparse
import base64
import concurrent.futures
import hashlib
import json
import socket
import math
import os
import random
import shutil
import sys
import tempfile
import time
import urllib.request
import zlib

for _k in list(os.environ.keys()):
    if _k.startswith("MEGASCALE_"):
        os.environ.pop(_k, None)

_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
_VLLM_INT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../integration/vllm"))
for _p in (_VLLM_INT, _REPO_SRC, "/tmp/maxtext/src/maxtext/integration/vllm", "/tmp/maxtext/src", "/tmp/rl/src/maxtext/integration/vllm", "/tmp/rl/src", "/tmp/rl"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
os.makedirs("/tmp/rl", exist_ok=True)

import jax
import numpy as np
from flax import nnx
from google.cloud import storage
from transformers import AutoTokenizer

from maxtext.trainers.post_train.rl.train_rl_v4_pw import apply_tpu_v4_rl_patches
apply_tpu_v4_rl_patches()

import maxtext_vllm_adapter as adapter
adapter.register()

from maxtext.configs import types
from maxtext.integration.vllm.maxtext_vllm_rollout import MaxTextVllmRollout
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from tunix.rl.rollout import base_rollout

try:
    import maxtext.trainers.post_train.olmo35_tpu.fast_ckpt_io as _fast_ckpt_io
    from maxtext.trainers.post_train.olmo35_tpu.fast_ckpt_io import extract_and_free_actor_specs, load_stacked_into_vllm_streaming
except ImportError:
    import fast_ckpt_io as _fast_ckpt_io
    from fast_ckpt_io import extract_and_free_actor_specs, load_stacked_into_vllm_streaming
try:
    from maxtext.trainers.post_train.olmo35_tpu.verifiers import grade_item
except ImportError:
    from verifiers import grade_item

BUCKET_NAME = os.environ.get("OLMO35_GCS_BUCKET", "")

# One mix for every arm, so arms differ only in the variable under test (algorithm / context length).
# long_context is excluded: the needle prompts (~4K-6K tokens) exceed the rollout prompt cap and would be
# left-truncated, which cuts the needle and the chat header.
# tool_use is excluded: the generated tool-call task has only 178 distinct prompts in total, the base model
# already scores 100% on it, and its train split collided with the eval split.
_LOCKED_MIX = {
    "math": 42.0,
    "instruction_following": 24.0,
    "code": 22.0,
    "science_knowledge": 12.0,
}
_CODE_IF_MIX = {
    "code": 50.0,
    "instruction_following": 35.0,
    "math": 10.0,
    "science_knowledge": 5.0,
}
_AI2_ALIGNED_MIX = {
    "math": 35.0,
    "instruction_following": 25.0,
    "code": 25.0,
    "science_knowledge": 15.0,
}
_AI2_LONGCTX_MIX = {
    "math": 30.0,
    "instruction_following": 22.0,
    "code": 22.0,
    "science_knowledge": 14.0,
    "long_context": 12.0,
}
_V5_CLEAN_HARD_MIX = {
    "science_knowledge": 30.0,
    "code": 28.0,
    "math": 27.0,
    "instruction_following": 15.0,
}
_V5_GAP_CLOSE_HARD_MIX = {
    "science_knowledge": 30.0,
    "instruction_following": 28.0,
    "code": 24.0,
    "math": 18.0,
}
_V6_CALIBRATED_GAP_MIX = {
    "science_knowledge": 32.0,
    "instruction_following": 28.0,
    "code": 20.0,
    "math": 18.0,
    "factual_qa": 2.0,
}
_V8_HERO_ALLGAPS_MIX = {
    "science_knowledge": 30.0,
    "instruction_following": 26.0,
    "math": 24.0,
    "code": 18.0,
    "factual_qa": 2.0,
}
_V8_CLEAN_ALLGAPS_MIX = {
    "math": 30.0,
    "science_knowledge": 24.0,
    "code": 24.0,
    "instruction_following": 18.0,
    "factual_qa": 4.0,
}
_V8_SCIENCE_MMLUPRO_MIX = {
    "science_knowledge": 75.0,
    "math": 15.0,
    "instruction_following": 10.0,
}
_V8_MATH_OLYMP_MIX = {
    "math": 75.0,
    "science_knowledge": 15.0,
    "code": 10.0,
}
_UNIFIED_V9_GENERIC_MIX = {
    "science_knowledge": 25.0,
    "math": 25.0,
    "code": 25.0,
    "instruction_following": 25.0,
}
_GAP_45_28_17_10_MIX = {
    "math": 45.0,
    "code": 28.0,
    "science_knowledge": 17.0,
    "instruction_following": 10.0,
}
_PARITY_30_35_20_15_MIX = {
    "math": 30.0,
    "code": 35.0,
    "science_knowledge": 20.0,
    "instruction_following": 15.0,
}
DOMAIN_WEIGHTS = {
    "frontier_gap_close": _LOCKED_MIX,
    "longthink_8k_hard": _LOCKED_MIX,
    "qwen_opd_broad": _LOCKED_MIX,
    "code_if_focus": _CODE_IF_MIX,
    "ai2_aligned": _AI2_ALIGNED_MIX,
    "ai2_longctx": _AI2_LONGCTX_MIX,
    "v5_clean_hard": _V5_CLEAN_HARD_MIX,
    "v5_gap_close_hard": _V5_GAP_CLOSE_HARD_MIX,
    "v6_calibrated_gap": _V6_CALIBRATED_GAP_MIX,
    "v8_hero_allgaps": _V8_HERO_ALLGAPS_MIX,
    "v8_clean_allgaps": _V8_CLEAN_ALLGAPS_MIX,
    "v8_science_mmlupro": _V8_SCIENCE_MMLUPRO_MIX,
    "v8_math_olymp": _V8_MATH_OLYMP_MIX,
    "unified_v9": _UNIFIED_V9_GENERIC_MIX,
    "clean_v11": _UNIFIED_V9_GENERIC_MIX,
    "v12_opsd40k": _UNIFIED_V9_GENERIC_MIX,
    "gap_45_28_17_10": _GAP_45_28_17_10_MIX,
    "parity_30_35_20_15": _PARITY_30_35_20_15_MIX,
}


def wait_for_gcs_blob(blob_path, poll_s=10):
    b = storage.Client().bucket(BUCKET_NAME)
    while not b.blob(blob_path).exists():
        print(f"[ROLL2] Waiting for gs://{BUCKET_NAME}/{blob_path} ...", flush=True)
        time.sleep(poll_s)


def download_tokenizer(local_tok_dir="/dev/shm/tok_c18"):
    os.makedirs(local_tok_dir, exist_ok=True)
    b = storage.Client().bucket(BUCKET_NAME)
    for fn in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]:
        dst = os.path.join(local_tok_dir, fn)
        if not os.path.exists(dst):
            try:
                b.blob(f"olmo35_posttrain/hf_c18/h269-joint-c18/{fn}").download_to_filename(dst)
            except Exception:
                pass
    return local_tok_dir


def align_olmo_tokens_to_teacher_bytes(olmo_tok, resp_ids, teacher_byte_lps, teacher_byte_ends):
    """Exact UTF-8 byte-span alignment between OLMo tokens and Qwen teacher token logprobs!
    Maps each OLMo token span [s, e) -> sum of Qwen teacher logprobs covering [s, e) (proportional split if rare mismatch).
    Returns (aligned_lps[len(resp_ids)], aligned_mask[len(resp_ids)], exact_boundary_frac).
    """
    n = len(resp_ids)
    if n == 0 or not teacher_byte_lps:
        return [0.0] * n, [0.0] * n, 0.0
    # FIX: O(N) incremental UTF-8 byte offsets instead of O(N^2) prefix decode loop!
    olmo_ends = []
    cum = 0
    pending = []
    for tid in resp_ids:
        pending.append(tid)
        s = olmo_tok.decode(pending, skip_special_tokens=False)
        if "\ufffd" in s and len(pending) < 4:
            olmo_ends.append(cum)
        else:
            cum += len(s.encode("utf-8"))
            olmo_ends.append(cum)
            pending = []
    if pending:
        cum += len(olmo_tok.decode(pending, skip_special_tokens=False).encode("utf-8"))
        if olmo_ends:
            olmo_ends[-1] = cum

    t_set = set(teacher_byte_ends)
    exact_hits = sum(1 for e in olmo_ends if e in t_set)
    exact_frac = exact_hits / max(1, n)

    # Walk two pointers over teacher spans [t_s, t_e) and accumulate logprobs onto matching OLMo byte span [o_s, o_e)
    out_lps = [0.0] * n
    out_msk = [0.0] * n
    t_idx = 0
    t_len = len(teacher_byte_ends)
    o_start = 0
    for i in range(n):
        o_end = olmo_ends[i]
        if o_end <= o_start:
            continue
        # Advance teacher tokens overlapping [o_start, o_end)
        lp_sum = 0.0
        covered = 0
        j = t_idx
        while j < t_len:
            t_start = teacher_byte_ends[j - 1] if j > 0 else 0
            t_end = teacher_byte_ends[j]
            if t_end <= o_start:
                j += 1
                t_idx = j
                continue
            if t_start >= o_end:
                break
            ov = min(o_end, t_end) - max(o_start, t_start)
            t_span = max(1, t_end - t_start)
            if ov > 0:
                lp_sum += teacher_byte_lps[j] * (ov / t_span)
                covered += ov
            if t_end <= o_end:
                j += 1
                t_idx = j
            else:
                break
        if covered > 0:
            out_lps[i] = float(lp_sum)
            out_msk[i] = 1.0
        o_start = o_end
    return out_lps, out_msk, exact_frac


def score_batch_with_qwen_teacher(url: str, prompts: list[str], responses: list[str], timeout_s: int = 120):
    payload = json.dumps({"prompts": prompts, "responses": responses}).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/score_spans", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8"))


def _parse_worker_id(val) -> int:
    try:
        return int(val)
    except (ValueError, TypeError):
        import re
        import socket
        import zlib
        m = re.findall(r"\d+", str(val))
        base = int(m[-1]) if m else 0
        salt = f"{val}_{socket.gethostname()}"
        return (zlib.crc32(salt.encode("utf-8")) % 900) * 1000 + base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default=os.environ.get("OLMO35_GCS_BUCKET", ""), help="Target GCS bucket (or set OLMO35_GCS_BUCKET)")
    ap.add_argument("--tpu-version", default=os.environ.get("OLMO35_TPU_VERSION", "auto"), choices=["auto", "v4", "v5p", "v6e", "v7x"], help="TPU generation preset (auto-detects Cloud TPU v4)")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--worker-id", type=_parse_worker_id, default=0)
    ap.add_argument("--init-ckpt", default="olmo35_posttrain/ckpt_c18_stacked")
    ap.add_argument("--mix", default="frontier_gap_close", choices=list(DOMAIN_WEIGHTS.keys()))
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--prompts-per-batch", type=int, default=8)
    ap.add_argument("--max-gen", type=int, default=3072)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0, help="1.0 gives exact raw full-vocab logprobs from vLLM!")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--ep", type=int, default=1, help="expert parallelism (e.g. --tp 1 --ep 8 eliminates 1.33x MoE TP=8 padding)")
    ap.add_argument("--keep-kv-on-sync", action="store_true", help="keep KV cache allocated during weight syncs")
    ap.add_argument("--return-routed-experts", action="store_true", help="R3: capture exact [P+C, 40, 8] MoE routed experts via TPUAuxOutputWorker")
    ap.add_argument("--homogeneous-wave", action="store_true", help="sample single domain per wave across parallel replicas (69.7 -> 501.1 tok/s/c by eliminating mixed-length MXU tail)")
    ap.add_argument("--soft-overlong-frac", type=float, default=0.70)
    ap.add_argument("--loop-penalty", type=float, default=0.5)
    ap.add_argument("--overlong-filter", action="store_true")
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--include-priv", action="store_true")
    ap.add_argument("--qwen-teacher-url", default="", help="Optional HTTP URL of frozen Qwen3.5/3.6 span-OPD scorer")
    ap.add_argument("--train-blob", default="olmo35_posttrain/datasets/train_mix_v3_clean.jsonl", help="GCS blob path for RL train prompts (Track A clean vs Track B synth)")
    ap.add_argument("--no-bos", action="store_true", help="Disable Tunix VllmSampler forced BOS=100257 (<|endoftext|>) prepend to match Ai2 add_special_tokens=False!")
    ap.add_argument("--max-prefill", type=int, default=0, help="Explicit max prefill length (0 = auto: min(6144, max_model_len-max_gen) if >=12K else min(3072, ...))")
    ap.add_argument("--startup-jitter-s", type=float, default=0.0, help="Stagger initial GCS checkpoint download over [0, J] seconds for large fleets")
    ap.add_argument("--max-group-pass-rate", type=float, default=1.0, help="Drop overly easy groups with raw pass rate > thresh (e.g. 0.76 keeps 1/8..6/8)")
    ap.add_argument("--strict-primary-zvf", action="store_true", help="require >0 primary task variance (1 <= pass < G); never admit 0/8 groups with only length/loop variance")
    ap.add_argument("--correct-only-shaping", action="store_true", help="apply length/loop shaping ONLY as a tie-breaker among passing rollouts (>=0.5) + loss_w-weighted zero-mean centering")
    ap.add_argument("--if-quadratic-credit", action="store_true", help="Quadratic multi-constraint partial credit: grade multi-constraint IF training rollouts with quadratic partial credit (r_frac**2) while keeping eval 100% strict binary")
    ap.add_argument("--adv-norm", default="drgrpo_loo", choices=["none", "grpo_std", "drgrpo_loo"], help="v10: Leave-One-Out mean-only advantage (drgrpo_loo) avoids 1/std shaping noise amplification")
    ap.add_argument("--opsd-admit-zero-pass", action="store_true", help="On-manifold hard-prompt gate: admit up to 2 clean failed rollouts from 0/G hard groups with adv=0.0 when --include-priv is set")
    ap.add_argument("--delightful-eta", type=float, default=0.0, help="Logged metadata tag")
    ap.add_argument("--seed-curriculum-arm", default="", help="Seed initial curriculum_stats from an earlier arm (e.g. trackb_v6_synth_gap_packed)")
    ap.add_argument("--async-vllm", action="store_true", help="Enable vLLM async_scheduling=True + chunked_prefill")
    ap.add_argument("--teacher-gcs-dir", default="", help="Optional GCS prefix to dynamically discover live teacher HTTP endpoints")
    ap.add_argument("--opd-skip-if", action="store_true", help="CG-OPD domain gate: zero teacher_span_mask on instruction_following so IFEval/IFBench uses 100% pure RLVR")
    ap.add_argument("--init-step", type=int, default=0, help="Initial policy step when seeding from an existing step_NNNN ckpt")
    ap.add_argument("--stop-at-epoch", type=float, default=0.0, help="Absolute unix timestamp for graceful rollout exit")
    ap.add_argument("--seed", type=int, default=419)
    args = ap.parse_args()
    global BUCKET_NAME
    if getattr(args, "bucket", ""):
        BUCKET_NAME = args.bucket
    if not BUCKET_NAME:
        raise ValueError("Set --bucket <YOUR_GCS_BUCKET> or export OLMO35_GCS_BUCKET=<YOUR_GCS_BUCKET>")
    _fast_ckpt_io.BUCKET_NAME = BUCKET_NAME
    if "opsd" in args.arm.lower():
        args.include_priv = True

    os.environ["OLMOE3_UNPADDED_VOCAB"] = "100278"
    os.environ["NEW_MODEL_DESIGN"] = "1"
    os.environ["TPU_BACKEND_TYPE"] = "jax"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["SKIP_JAX_PRECOMPILE"] = "1"

    run_prefix = f"olmo35_posttrain/runs/{args.arm}"
    b = storage.Client().bucket(BUCKET_NAME)

    # Auto-resolve latest published step_NNNN checkpoint at startup so late-joining workers never double-download c18 + step_N!
    try:
        _init_latest = b.blob(f"{run_prefix}/latest.json")
        if _init_latest.exists():
            _info = json.loads(_init_latest.download_as_text())
            if int(_info.get("step", 0)) > args.init_step and b.blob(f"{_info['gcs_prefix']}/READY.json").exists():
                args.init_ckpt = _info["gcs_prefix"]
                args.init_step = int(_info["step"])
                print(f"[ROLL2 {args.arm} w{args.worker_id}] Auto-resolved startup seed to step {args.init_step}: {args.init_ckpt}", flush=True)
    except Exception as _e:
        print(f"[ROLL2 {args.arm} w{args.worker_id}] Startup latest check warn: {_e}", flush=True)

    wait_for_gcs_blob(f"{args.init_ckpt}/READY.json", poll_s=10)
    tok_dir = download_tokenizer()
    train_local = "/tmp/rl/train_mix_active.jsonl"
    b.blob(args.train_blob).download_to_filename(train_local)
    all_items = [json.loads(l) for l in open(train_local) if l.strip()]
    by_domain = {}
    for it in all_items:
        by_domain.setdefault(it["domain"], []).append(it)
    weights = DOMAIN_WEIGHTS[args.mix]
    doms = [d for d in weights if d in by_domain and len(by_domain[d]) > 0]
    w_probs = np.array([weights[d] for d in doms], dtype=np.float64)
    w_probs /= w_probs.sum()
    print(f"[ROLL2 {args.arm} w{args.worker_id}] Loaded {len(all_items)} items from {args.train_blob} across {doms} | G={args.group_size} P={args.prompts_per_batch} max_gen={args.max_gen} top_p={args.top_p} no_bos={args.no_bos} qwen_opd={bool(args.qwen_teacher_url)}", flush=True)

    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    hf_cfg_path = os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "olmo35_rl", "hf_config_small_40l")
    out_dir = tempfile.mkdtemp(prefix=f"roll2_{args.arm}_w{args.worker_id}_")
    max_num_seqs = max(64, args.prompts_per_batch * args.group_size)
    if args.max_prefill > 0:
        max_prefill = min(args.max_prefill, args.max_model_len - args.max_gen)
    else:
        cap = 8192 if args.max_model_len >= 12288 else 3072
        max_prefill = min(cap, max(1024, args.max_model_len - args.max_gen))
    add_cfg_dict = {
        "maxtext_config": {
            "model_name": "olmo35-small-e256k8-sh2x",
            "model_call_mode": "inference",
            "override_model_config": True,
            "enable_dp_attention": False,
            "allow_split_physical_axes": True,
            "log_config": False,
            "weight_dtype": "bfloat16",
            "dtype": "bfloat16",
            "prefuse_moe_weights": True,
            "emo_enabled": False,
            "load_balance_loss_weight": 0.0,
            "kda_matmul_precision": "highest",
            "kda_inverse_precision": "highest",
            "logits_dot_in_fp32": True,
            "float32_gate_logits": True,
            "return_routed_experts": bool(args.return_routed_experts),
        }
    }
    if args.ep > 1:
        add_cfg_dict["sharding"] = {
            "sharding_strategy": {
                "expert_parallelism": int(args.ep),
                "tensor_parallelism": int(args.tp),
                "enable_dp_attention": False,
            }
        }
    vllm_additional = json.dumps(add_cfg_dict)
    argv = [
        "",
        os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "rl.yml"),
        "model_name=olmo35-small-e256k8-sh2x",
        f"tokenizer_path={tok_dir}",
        f"run_name={args.arm}_w{args.worker_id}",
        f"base_output_directory={out_dir}",
        "enable_checkpointing=False",
        "convert_checkpoint_if_possible=False",
        "load_checkpoint_only_once=True",
        "scan_layers=False",
        "override_model_config=True",
        "emo_enabled=False",
        "load_balance_loss_weight=0.0",
        "kda_matmul_precision=highest",
        "kda_inverse_precision=highest",
        "logits_dot_in_fp32=True",
        "float32_gate_logits=True",
        "dtype=bfloat16",
        "weight_dtype=bfloat16",
        "use_pathways=False",
        "trainer_devices_fraction=1.0",
        "sampler_devices_fraction=1.0",
        f"ici_fsdp_parallelism={len(jax.devices())}",
        f"rollout_tensor_parallelism={args.tp}",
        f"rollout_data_parallelism={args.dp}",
        f"rollout_expert_parallelism={args.ep}",
        "enable_dp_attention=False",
        "hbm_utilization_vllm=0.80",
        f"max_prefill_predict_length={max_prefill}",
        f"max_target_length={args.max_model_len}",
        "kv_cache_buffer=256",
        f"batch_size={max_num_seqs}",
        f"max_num_seqs={max_num_seqs}",
        "max_num_batched_tokens=8192",
        f"async_scheduling={bool(args.async_vllm and not args.return_routed_experts)}",
        "allow_split_physical_axes=True",
        f"return_routed_experts={bool(args.return_routed_experts)}",
        f"vllm_hf_config_path={hf_cfg_path}",
        'vllm_hf_overrides={"architectures":["MaxTextForCausalLM"]}',
        f"vllm_additional_config={vllm_additional}",
    ]
    trainer_cfg, sampler_cfg, trainer_devs, sampler_devs = model_creation_utils.setup_configs_and_devices(
        argv, {}, config_class=types.RLConfig
    )
    actor_model, _ = model_creation_utils.from_pretrained(
        trainer_cfg, devices=trainer_devs, wrap_with_tunix_adapter=True, tokenizer_pad_id=tok.pad_token_id
    )
    to_hf_map = actor_model.to_hf_mappings() if hasattr(actor_model, "to_hf_mappings") else None
    actor_specs = extract_and_free_actor_specs(actor_model)
    del actor_model

    class _EmptyRolloutActor(nnx.Module):
        def to_hf_mappings(self):
            return to_hf_map

    empty_actor = _EmptyRolloutActor()
    devices_array = model_creation_utils.maxtext_utils.create_device_mesh(sampler_cfg, sampler_devs)
    rollout_mesh = jax.sharding.Mesh(devices_array, sampler_cfg.mesh_axes)

    cur_step = int(args.init_step)
    cur_ckpt = args.init_ckpt
    latest_blob = b.blob(f"{run_prefix}/latest.json")
    if latest_blob.exists():
        info = json.loads(latest_blob.download_as_text())
        if b.blob(f"{info['gcs_prefix']}/READY.json").exists():
            cur_step = int(info["step"])
            cur_ckpt = info["gcs_prefix"]
    if args.startup_jitter_s > 0:
        _j = random.Random(args.seed + 7919 * args.worker_id).uniform(0.0, args.startup_jitter_s)
        print(f"[ROLL2 {args.arm} w{args.worker_id}] Startup GCS jitter sleep {_j:.1f}s...", flush=True)
        time.sleep(_j)

    vllm_add = json.loads(vllm_additional)
    rc_extra = {}
    if args.keep_kv_on_sync:
        rc_extra["rollout_vllm_free_kv_cache_during_weight_sync"] = False
        rc_extra["rollout_vllm_delete_dst_buffers"] = False
    rollout_cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=args.max_gen,
        max_prompt_length=max_prefill,
        kv_cache_size=args.max_model_len,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=-1,
        eos_tokens=[100265, 100257],
        rollout_vllm_model_version=tok_dir,
        rollout_vllm_hbm_utilization=0.80,
        rollout_vllm_tpu_backend_type="maxtext",
        rollout_vllm_hf_config_path=hf_cfg_path,
        rollout_vllm_additional_config=vllm_add,
        rollout_vllm_init_with_random_weights=True,
        rollout_vllm_enable_dp_attention=False,
        rollout_vllm_max_num_batched_tokens=8192,
        rollout_vllm_max_num_seqs=max_num_seqs,
        # vLLM TPUAuxOutputWorker (`routed_experts.py` L142) asserts no pending D2H steps on generation bump;
        # disable async_scheduling when return_routed_experts=True while keeping enable_chunked_prefill=True!
        rollout_vllm_async_scheduling=bool(args.async_vllm and not args.return_routed_experts),
        return_logprobs=True,
        return_routed_experts=bool(args.return_routed_experts),
        rollout_vllm_kwargs={
            "hf_overrides": {"architectures": ["MaxTextForCausalLM"]},
            "enable_expert_parallel": bool(args.ep > 1),
            "enable_prefix_caching": False,  # NEVER enable prefix caching on hybrid KDA (corrupts slots 1..G-1!)
            "enable_chunked_prefill": bool(args.async_vllm),
            "enable_return_routed_experts": bool(args.return_routed_experts),
            "dtype": "bfloat16",
        },
        **rc_extra,
        **model_creation_utils.get_rollout_kwargs_for_parallelism(sampler_cfg, len(sampler_devs)),
    )
    rollout = MaxTextVllmRollout(
        rollout_actor=empty_actor, tokenizer=tok, mesh=rollout_mesh,
        rollout_config=rollout_cfg, maxtext_config=trainer_cfg,
    )
    if args.no_bos:
        # Match Ai2 open-instruct add_special_tokens=False (NO forced <|endoftext|> BOS=100257!)
        rollout._sampler.tokenize = lambda s: tok.encode(s, add_special_tokens=False)
    load_stacked_into_vllm_streaming(actor_specs, rollout, cur_ckpt, local_dir=f"/dev/shm/ckpt_s{cur_step}")
    print(f"[ROLL2 {args.arm} w{args.worker_id}] vLLM-TPU READY + synced at policy step {cur_step} (no_bos={args.no_bos})!", flush=True)

    _salt_b = f"{args.seed}_{args.worker_id}_{socket.gethostname()}_{os.getpid()}_{time.time_ns()}".encode("utf-8")
    _u_seed = int.from_bytes(hashlib.sha256(_salt_b).digest()[:8], "little")
    rng = random.Random(_u_seed)
    np_rng = np.random.default_rng(_u_seed ^ 0x5A5A5A5A5A5A5A5A)
    print(f"[ROLL4 {args.arm} w{args.worker_id}] Salted unique RNG seed={_u_seed} host={socket.gethostname()} pid={os.getpid()}", flush=True)
    item_stats = {}
    local_item_stats = {}
    session_tag = f"w{args.worker_id:03d}_{int(time.time())}"

    def sync_curriculum_stats(push_local=False):
        if not args.curriculum:
            return
        try:
            if push_local and local_item_stats:
                b.blob(f"{run_prefix}/curriculum_stats/{session_tag}.json").upload_from_string(
                    json.dumps(local_item_stats)
                )
            merged = {}
            for bl in b.list_blobs(prefix=f"{run_prefix}/curriculum_stats/"):
                if not bl.name.endswith(".json"):
                    continue
                part = json.loads(bl.download_as_text())
                for k_id, pair in part.items():
                    cur = merged.get(k_id)
                    if cur is None:
                        merged[k_id] = [float(pair[0]), int(pair[1])]
                    else:
                        cur[0] += float(pair[0])
                        cur[1] += int(pair[1])
            for k_id, pair in local_item_stats.items():
                if k_id not in merged:
                    merged[k_id] = [float(pair[0]), int(pair[1])]
            item_stats.clear()
            item_stats.update(merged)
            if item_stats:
                print(f"[ROLL2 {args.arm} w{args.worker_id}] Synced shared curriculum stats for {len(item_stats)} prompts", flush=True)
        except Exception as e:
            print(f"[ROLL2 {args.arm} w{args.worker_id}] Curriculum sync warn: {e}", flush=True)

    if args.seed_curriculum_arm:
        try:
            for bl in b.list_blobs(prefix=f"olmo35_posttrain/runs/{args.seed_curriculum_arm}/curriculum_stats/"):
                if bl.name.endswith(".json"):
                    for k_id, pair in json.loads(bl.download_as_text()).items():
                        cur = item_stats.get(k_id)
                        item_stats[k_id] = [float(pair[0]) + (cur[0] if cur else 0.0), int(pair[1]) + (cur[1] if cur else 0)]
            print(f"[ROLL3 {args.arm} w{args.worker_id}] Seeded {len(item_stats)} curriculum items from {args.seed_curriculum_arm}!", flush=True)
        except Exception as e:
            print(f"[ROLL3] Seed curriculum warn: {e}", flush=True)
    sync_curriculum_stats(push_local=False)
    batch_idx = 0
    soft_start = int(args.soft_overlong_frac * args.max_gen) if args.soft_overlong_frac > 0 else None

    while True:
        if (args.stop_at_epoch > 0.0 and time.time() >= args.stop_at_epoch) or b.blob(f"{run_prefix}/STOP.json").exists():
            print(f"[ROLL3 {args.arm} w{args.worker_id}] Early stop / deadline reached; exiting cleanly.", flush=True)
            break
        # 1. Always sync to freshest published policy weights BEFORE generating!
        # Create a fresh Blob handle every check! Reusing latest_blob after
        # download_as_text() pins blob.generation to the first downloaded version,
        # causing subsequent exists()/download_as_text() calls to miss all newer steps!
        try:
            fresh_latest = b.blob(f"{run_prefix}/latest.json")
            if fresh_latest.exists():
                info = json.loads(fresh_latest.download_as_text())
                new_step = int(info["step"])
                if new_step > cur_step and b.blob(f"{info['gcs_prefix']}/READY.json").exists():
                    # Stagger weight-sync GCS downloads across large rollout fleets (eliminates 9-min thundering herd!)
                    _sync_jit = (int(args.worker_id) % 12) * 3.5 + rng.uniform(0.0, 5.0)
                    time.sleep(_sync_jit)
                    t_sy = time.perf_counter()
                    new_dir = f"/dev/shm/ckpt_s{new_step}"
                    load_stacked_into_vllm_streaming(actor_specs, rollout, info["gcs_prefix"], local_dir=new_dir)
                    old_dir = f"/dev/shm/ckpt_s{cur_step}"
                    if os.path.exists(old_dir) and old_dir != new_dir:
                        shutil.rmtree(old_dir, ignore_errors=True)
                    cur_step = new_step
                    print(f"[ROLL2 {args.arm} w{args.worker_id}] Synced policy step {cur_step} in {time.perf_counter()-t_sy:.1f}s", flush=True)
        except Exception as e:
            print(f"[ROLL2 {args.arm} w{args.worker_id}] Weight check warn: {e}", flush=True)

        # 2. Sample P prompts with Dynamic Difficulty Curriculum (optional homogeneous domain wave!)
        chosen_items = []
        wave_dom = doms[int(np_rng.choice(len(doms), p=w_probs))] if args.homogeneous_wave else None
        for _ in range(args.prompts_per_batch):
            d = wave_dom if wave_dom is not None else doms[int(np_rng.choice(len(doms), p=w_probs))]
            pool = by_domain[d]
            cand = rng.choice(pool)
            if args.curriculum:
                hi_pr = min(0.80, args.max_group_pass_rate)
                for _try in range(8):
                    st = item_stats.get(cand["id"])
                    if st is None or st[1] < args.group_size:
                        break
                    pr = st[0] / st[1]
                    if 0.08 <= pr <= hi_pr or rng.random() < 0.08:
                        break
                    cand = rng.choice(pool)
            chosen_items.append(cand)

        prompt_texts, prompt_ids_list, priv_ids_list, raw_user_prompts, item_rep = [], [], [], [], []
        for it in chosen_items:
            pt = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
            pids = tok.encode(pt, add_special_tokens=False)
            if not args.no_bos and (not pids or pids[0] != 100257):
                pids = [100257] + pids
            if len(pids) > max_prefill - 64:
                pids = ([100257] + pids[-(max_prefill - 65):]) if not args.no_bos else pids[-(max_prefill - 64):]
                pt = tok.decode(pids)
            _raw_ph = str(it.get("priv_hint") or it.get("ref_solution") or "").strip()
            _is_wp = bool(it.get("has_worked_proof")) or (
                len(_raw_ph) >= 130
                and not _raw_ph.lower().startswith(("verified target answer:", "verified final answer:", "the exact verified final answer is"))
            )
            if args.opsd_admit_zero_pass:
                # Stage-2 worked-proof OPSD ONLY admits real derivations/reference solvers (NEVER bare answer stubs!)
                _phint = _raw_ph if _is_wp else ""
            else:
                _phint = _raw_ph or (
                    f"Verified final answer: {it['answer']}"
                    if it.get("answer") and it.get("domain") in ("math", "science_knowledge")
                    else ""
                )
            if args.include_priv and _phint:
                priv_pt = tok.apply_chat_template(
                    [{"role": "user", "content": it["prompt"] + "\n\n[Privileged Reference]\n" + str(_phint)[:1500]}],
                    tokenize=False, add_generation_prompt=True,
                )
                priv_ids = tok.encode(priv_pt, add_special_tokens=False)
                if not args.no_bos and (not priv_ids or priv_ids[0] != 100257):
                    priv_ids = [100257] + priv_ids
                if len(priv_ids) > max_prefill + 768:
                    priv_ids = ([100257] + priv_ids[-(max_prefill + 767):]) if not args.no_bos else priv_ids[-(max_prefill + 768):]
            else:
                priv_ids = []
            for _g in range(args.group_size):
                prompt_texts.append(pt)
                prompt_ids_list.append(pids)
                priv_ids_list.append(priv_ids)
                raw_user_prompts.append(it["prompt"])
                item_rep.append(it)
        if batch_idx == 0 and prompt_texts:
            samp_ids = list(rollout._sampler.tokenize(prompt_texts[0])[:6])
            print(f"[ROLL2 {args.arm} w{args.worker_id}] Tokenization check: no_bos={args.no_bos} sampler_ids[:6]={samp_ids} pids[:6]={prompt_ids_list[0][:6]}", flush=True)

        # 3. Generate G responses per prompt with exact raw logprobs (top_p=1.0!)
        t_g = time.perf_counter()
        g_cfg = base_rollout.RolloutConfig(
            max_tokens_to_generate=args.max_gen,
            max_prompt_length=max_prefill,
            kv_cache_size=args.max_model_len,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=-1,
            eos_tokens=[100265, 100257],
            return_logprobs=True,
            return_routed_experts=bool(args.return_routed_experts),
        )
        out = rollout.generate(prompt_texts, g_cfg)
        gen_s = time.perf_counter() - t_g

        texts = out.text
        toks_list = [list(map(int, t)) for t in out.tokens]
        lps_list = [list(map(float, lp)) for lp in out.logprobs] if out.logprobs is not None else [[0.0] * len(t) for t in toks_list]

        # 4. Deterministic Verifier Grading in parallel
        def _grade(k):
            tids = toks_list[k]
            trunc = len(tids) >= args.max_gen and (not tids or tids[-1] not in (100265, 100257))
            use_if_quad = bool(args.if_quadratic_credit and item_rep[k].get("verifier") == "if_constraints")
            res = grade_item(
                item_rep[k], texts[k], tids, strict_binary=(not use_if_quad), truncated=trunc,
                reward_zero_truncated=True, soft_overlong_start=soft_start,
                max_gen=args.max_gen, loop_penalty=args.loop_penalty,
            )
            if use_if_quad:
                # Quadratic multi-constraint partial credit: (passed/total)^2 gives dense gradient on 5-8 constraint IFBench
                # while keeping a steep incentive to hit 100% (6/7=0.735, 5/7=0.510, 1/7=0.020, 7/7=1.000).
                q = float(res["reward"]) ** 2
                res["reward"] = q
                res["raw_reward"] = float(res["raw_reward"]) ** 2
                res["shaped_reward"] = max(0.0, q - (args.loop_penalty if res["is_loop"] else 0.0))
            return res

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            graded = list(ex.map(_grade, range(len(item_rep))))

        # 5. Compute group advantages + Dynamic Difficulty Zero-Std Filtering
        kept_indices = []
        kept_advs = []
        kept_loss_ws = []
        n_groups = args.prompts_per_batch
        n_kept_groups = 0
        for g_idx in range(n_groups):
            lo, hi = g_idx * args.group_size, (g_idx + 1) * args.group_size
            g_grades = graded[lo:hi]
            iid = chosen_items[g_idx]["id"]
            g_pass_sum = sum(x["reward"] for x in g_grades)
            st = item_stats.setdefault(iid, [0.0, 0])
            st[0] += g_pass_sum
            st[1] += args.group_size
            lst = local_item_stats.setdefault(iid, [0.0, 0])
            lst[0] += g_pass_sum
            lst[1] += args.group_size

            raw_r = np.array([x["reward"] for x in g_grades], dtype=np.float32)
            _is_qif = bool(args.if_quadratic_credit and chosen_items[g_idx].get("verifier") == "if_constraints")
            raw_pass_rate = float(np.mean(raw_r >= (0.999 if _is_qif else 0.5)))
            raw_std = float(np.std(raw_r))

            if args.correct_only_shaping:
                # Never let wrong short answers (0.0) beat wrong long/truncated answers (-0.5)!
                # For binary tasks, floor passing rollouts at 0.50; for continuous quadratic IF credit, preserve q in [0, 1]
                # and only apply loop penalty to non-zero rollouts.
                is_quad_if = bool(args.if_quadratic_credit and chosen_items[g_idx].get("verifier") == "if_constraints")
                if is_quad_if:
                    eff_r = np.array(
                        [max(0.0, float(x["shaped_reward"])) if x["reward"] > 0.0 else 0.0 for x in g_grades],
                        dtype=np.float32,
                    )
                else:
                    eff_r = np.array(
                        [max(0.50, float(x["shaped_reward"])) if x["reward"] >= 0.5 else 0.0 for x in g_grades],
                        dtype=np.float32,
                    )
            else:
                eff_r = np.array([x["shaped_reward"] for x in g_grades], dtype=np.float32)

            if raw_pass_rate > args.max_group_pass_rate and not (args.qwen_teacher_url and raw_pass_rate < 0.1 and not args.strict_primary_zvf):
                continue

            # On-manifold hard-prompt gate: admit up to 2 clean failed rollouts from 0/G hard groups with adv=0.0
            is_zero_pass = (float(np.max(raw_r)) < 0.25)
            has_priv_hint = bool(args.include_priv and len(priv_ids_list[lo]) > 0 and chosen_items[g_idx].get("domain") in ("math", "science_knowledge", "code"))
            if is_zero_pass and args.opsd_admit_zero_pass and has_priv_hint:
                clean_offs = [
                    off for off in range(args.group_size)
                    if (not g_grades[off]["truncated"]) and (not g_grades[off]["is_loop"]) and len(toks_list[lo + off]) >= 96
                ]
                if clean_offs:
                    # Pick up to 2 representative clean failures (median-ish lengths) for pure OPSD self-teaching
                    clean_offs.sort(key=lambda o: len(toks_list[lo + o]))
                    picks = [clean_offs[len(clean_offs) // 2]]
                    if len(clean_offs) >= 3:
                        picks.append(clean_offs[0])
                    n_kept_groups += 1
                    for off in picks[:2]:
                        kept_indices.append(lo + off)
                        kept_advs.append(0.0)
                        kept_loss_ws.append(1.0)
                continue

            if args.strict_primary_zvf:
                # DAPO non-zero variance group filter: require genuine primary task variance + min reward floor
                if raw_std < 1e-3 or float(np.max(raw_r)) < 0.25:
                    continue
            else:
                if float(np.std(eff_r)) < 1e-5:
                    if args.qwen_teacher_url and float(np.mean(eff_r)) < 0.1:
                        pass
                    else:
                        continue

            # Compute per-rollout loss_w and enforce weighted zero-mean centering across active trajectories!
            g_ws = np.array(
                [0.0 if (args.overlong_filter and x["truncated"]) else 1.0 for x in g_grades],
                dtype=np.float32,
            )
            if args.correct_only_shaping and args.overlong_filter:
                # Pure DAPO overlong filtering — keep loss_w = 0.0 on truncated trajectories (do NOT re-admit at 0.5)!
                w_sum = float(np.sum(g_ws))
                if w_sum < 1e-5:
                    continue
                mean_r = float(np.sum(g_ws * eff_r) / w_sum)
                w_var = float(np.sum(g_ws * ((eff_r - mean_r) ** 2)) / w_sum)
                if w_var < 1e-6:
                    continue
            else:
                mean_r = float(np.mean(eff_r))

            w_sum_norm = max(float(np.sum(g_ws)), 1e-5)
            w_std = math.sqrt(max(float(np.sum(g_ws * ((eff_r - mean_r) ** 2)) / w_sum_norm), 0.0))
            n_kept_groups += 1
            if args.adv_norm == "drgrpo_loo":
                # Leave-One-Out (RLOO) prompt-group centering: weighted LOO mean-only advantage (zero 1/std noise amplification)
                raw_loo = np.zeros((args.group_size,), dtype=np.float32)
                tot_wr = float(np.sum(g_ws * eff_r))
                for off in range(args.group_size):
                    if float(g_ws[off]) <= 0.0:
                        continue
                    rem_w = w_sum_norm - float(g_ws[off])
                    loo_m = ((tot_wr - float(g_ws[off] * eff_r[off])) / rem_w) if rem_w > 1e-5 else mean_r
                    raw_loo[off] = float(eff_r[off]) - loo_m
                # Exact weighted zero-mean adjustment when truncated contrast uses 0.5 weight
                adj = float(np.sum(g_ws * raw_loo)) / w_sum_norm
                for off in range(args.group_size):
                    if float(g_ws[off]) <= 0.0:
                        continue
                    kept_indices.append(lo + off)
                    kept_advs.append(float(raw_loo[off] - adj))
                    kept_loss_ws.append(float(g_ws[off]))
            else:
                adv_denom = max(w_std, 0.10) if args.adv_norm == "grpo_std" else 1.0
                for off in range(args.group_size):
                    if float(g_ws[off]) <= 0.0:
                        continue
                    kept_indices.append(lo + off)
                    kept_advs.append(float((eff_r[off] - mean_r) / adv_denom))
                    kept_loss_ws.append(float(g_ws[off]))

        # 6. Optional Cross-Tokenizer UTF-8 Span-Aligned Qwen Teacher Scoring!
        teacher_lps_map = {}
        align_fracs = []
        t_qwen_s = 0.0
        if (args.qwen_teacher_url or args.teacher_gcs_dir) and kept_indices:
            t_q0 = time.perf_counter()
            q_urls = [u.strip() for u in args.qwen_teacher_url.split(",") if u.strip()]
            if args.teacher_gcs_dir:
                try:
                    for bl in b.list_blobs(prefix=args.teacher_gcs_dir.strip("/") + "/"):
                        if bl.name.endswith(".json"):
                            info = json.loads(bl.download_as_text())
                            if info.get("url") and info["url"] not in q_urls:
                                q_urls.append(info["url"])
                except Exception as e:
                    print(f"[ROLL2 {args.arm} w{args.worker_id}] teacher-gcs-dir warn: {e}", flush=True)
            ordered_urls = [q_urls[(args.worker_id + i) % len(q_urls)] for i in range(len(q_urls))] if q_urls else []
            q_prompts = [raw_user_prompts[k] for k in kept_indices]
            q_resps = [texts[k] for k in kept_indices]
            q_out = None
            for q_u in ordered_urls:
                try:
                    q_out = score_batch_with_qwen_teacher(q_u, q_prompts, q_resps)
                    break
                except Exception as e:
                    print(f"[ROLL2 {args.arm} w{args.worker_id}] Qwen teacher {q_u} warn: {e}", flush=True)
            if q_out is not None:
                for idx_pos, k in enumerate(kept_indices):
                    tlps = q_out["token_lps"][idx_pos]
                    tends = q_out["byte_ends"][idx_pos]
                    al_lp, al_m, ex_f = align_olmo_tokens_to_teacher_bytes(tok, toks_list[k], tlps, tends)
                    teacher_lps_map[k] = (al_lp, al_m)
                    align_fracs.append(ex_f)
                t_qwen_s = time.perf_counter() - t_q0
            # Fail closed: a Qwen-OPD arm must never upload shards without teacher scores, or the
            # trainer would silently run plain RLVR (at 0.3x advantage) under the OPD arm's name.
            if not teacher_lps_map:
                print(f"[ROLL2 {args.arm} w{args.worker_id}] TEACHER UNAVAILABLE -> shard NOT uploaded (fail-closed)", flush=True)
                batch_idx += 1
                time.sleep(20)
                continue

        kept_records = []
        for k, adv, lw in zip(kept_indices, kept_advs, kept_loss_ws):
            loss_w = lw
            rec = {
                "prompt_id": str(item_rep[k].get("id", "")),
                "slot_idx": int(k % args.group_size),
                "prompt_ids": prompt_ids_list[k],
                "priv_ids": priv_ids_list[k],
                "add_bos": not args.no_bos,
                "resp_ids": toks_list[k],
                "rollout_lps": lps_list[k],
                "adv": adv,
                "loss_w": loss_w,
                "reward": float(graded[k]["reward"]),
                "raw_reward": float(graded[k]["raw_reward"]),
                "truncated": bool(graded[k]["truncated"]),
                "is_loop": bool(graded[k]["is_loop"]),
                "domain": item_rep[k]["domain"],
            }
            if k in teacher_lps_map:
                rec["teacher_span_lps"] = [round(v, 4) for v in teacher_lps_map[k][0]]
                if args.opd_skip_if and item_rep[k].get("domain") == "instruction_following":
                    rec["teacher_span_mask"] = [0.0] * len(teacher_lps_map[k][1])
                else:
                    rec["teacher_span_mask"] = teacher_lps_map[k][1]
            if args.return_routed_experts and out.routed_experts is not None and k < len(out.routed_experts) and out.routed_experts[k] is not None:
                re_arr = np.asarray(out.routed_experts[k], dtype=np.int16)
                if re_arr.ndim == 3 and re_arr.shape[0] == 40 and re_arr.shape[1] != 40:
                    re_arr = np.transpose(re_arr, (1, 0, 2))
                target_t = len(prompt_ids_list[k]) + len(toks_list[k])
                if re_arr.shape[0] < target_t:
                    pad_r = np.full((target_t - re_arr.shape[0], re_arr.shape[1], re_arr.shape[2]), -1, dtype=np.int16)
                    re_arr = np.concatenate([re_arr, pad_r], axis=0)
                rec["routed_experts_b64"] = base64.b64encode(zlib.compress(re_arr.tobytes(), level=1)).decode("ascii")
                rec["routed_experts_shape"] = list(re_arr.shape)
            kept_records.append(rec)

        tot_gen = sum(len(t) for t in toks_list)
        mean_r_all = float(np.mean([x["reward"] for x in graded]))
        slot0_rw = float(np.mean([graded[i]["reward"] for i in range(0, len(graded), args.group_size)])) if graded else 0.0
        slot1p_rw = float(np.mean([graded[i]["reward"] for i in range(len(graded)) if (i % args.group_size) != 0])) if len(graded) > 1 else slot0_rw
        trunc_pct = 100.0 * float(np.mean([x["truncated"] for x in graded]))
        loop_pct = 100.0 * float(np.mean([x["is_loop"] for x in graded]))
        al_str = f" | qwen_align={100*np.mean(align_fracs):.1f}% ({t_qwen_s:.1f}s)" if align_fracs else ""
        print(
            f"[ROLL2 {args.arm} w{args.worker_id} b{batch_idx} s{cur_step}] "
            f"{tot_gen/max(gen_s,1e-6):.0f} tok/s ({tot_gen/max(gen_s,1e-6)/4:.0f}/c) | len={tot_gen/max(len(toks_list),1):.0f} | "
            f"r={mean_r_all:.3f} (s0={slot0_rw:.3f} s1+={slot1p_rw:.3f}) trunc={trunc_pct:.1f}% loop={loop_pct:.1f}% | kept={n_kept_groups}/{n_groups}{al_str}",
            flush=True,
        )

        payload = {
            "arm": args.arm,
            "worker_id": args.worker_id,
            "batch_idx": batch_idx,
            "policy_step": cur_step,
            "gen_s": round(gen_s, 3),
            "gen_tok_per_s": round(tot_gen / max(gen_s, 1e-6), 1),
            "mean_reward": round(mean_r_all, 4),
            "slot0_reward": round(slot0_rw, 4),
            "slot1p_reward": round(slot1p_rw, 4),
            "raw_reward": round(float(np.mean([x["raw_reward"] for x in graded])), 4),
            "trunc_rate": round(trunc_pct / 100.0, 4),
            "loop_rate": round(loop_pct / 100.0, 4),
            "mean_len": round(tot_gen / max(len(toks_list), 1), 1),
            "kept_groups": n_kept_groups,
            "total_groups": n_groups,
            "qwen_align_pct": round(100.0 * float(np.mean(align_fracs)), 2) if align_fracs else 0.0,
            "records": kept_records,
        }
        shard_name = f"s{cur_step:04d}_w{args.worker_id:02d}_b{batch_idx:05d}_{int(time.time()*1000)}_{random.randint(100,999)}.json"
        if kept_records:
            b.blob(f"{run_prefix}/trajectories/{shard_name}").upload_from_string(json.dumps(payload))
        batch_idx += 1
        if args.curriculum and batch_idx % 6 == 0:
            sync_curriculum_stats(push_local=True)


if __name__ == "__main__":
    main()
