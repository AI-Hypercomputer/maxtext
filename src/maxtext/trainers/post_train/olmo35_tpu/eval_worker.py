#!/usr/bin/env python3
"""Frontier 16K/32K Deterministic & Sampled Evaluation Worker v2 for OLMo 3.5 Small on TPU v7x (4c, TP=4 DP=2).
- Uses verifiers.py + eval_suite_v2_frontier.jsonl (GPQA Diamond 198, AIME24 30, AIME25 30, MATH-500 500,
  IFEval 541, MMLU-Pro 200, HumanEval+ 164, MBPP+ 200, IFBench-Comp 100, BFCL XML 60, RULER Long 60).
- Supports max_gen=16384 (default, kv_cache_size=20480) OR max_gen=32768 (kv_cache_size=36864)!
- Supports per-benchmark granular eval_requests so 8 parallel 4c workers finish a full 16K/32K model in ~8 min!
- Logs BOTH strict raw accuracy AND finished-only accuracy + truncation % + loop % + mean token length!
"""
import argparse
import concurrent.futures
import json
import os
import sys
import tempfile
import time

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


def build_eval_engine(tok_dir, tp=4, dp=2, max_model_len=20480, max_num_seqs=64, ep=1):
    os.environ["OLMOE3_UNPADDED_VOCAB"] = "100278"
    os.environ["NEW_MODEL_DESIGN"] = "1"
    os.environ["TPU_BACKEND_TYPE"] = "jax"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["SKIP_JAX_PRECOMPILE"] = "1"

    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    hf_cfg_path = os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "olmo35_rl", "hf_config_small_40l")
    out_dir = tempfile.mkdtemp(prefix="eval2_vllm_")
    _add_d = {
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
        }
    }
    if ep > 1:
        _add_d["sharding"] = {"sharding_strategy": {"expert_parallelism": int(ep), "tensor_parallelism": int(tp), "enable_dp_attention": False}}
    vllm_additional = json.dumps(_add_d)
    max_prefill = min(8192, max_model_len // 2)
    argv = [
        "",
        os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "rl.yml"),
        "model_name=olmo35-small-e256k8-sh2x",
        f"tokenizer_path={tok_dir}",
        "run_name=olmo35_eval_v2",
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
        f"rollout_tensor_parallelism={tp}",
        f"rollout_data_parallelism={dp}",
        f"rollout_expert_parallelism={ep}",
        "enable_dp_attention=False",
        "hbm_utilization_vllm=0.80",
        f"max_prefill_predict_length={max_prefill}",
        f"max_target_length={max_model_len}",
        "kv_cache_buffer=256",
        f"batch_size={max_num_seqs}",
        f"max_num_seqs={max_num_seqs}",
        "max_num_batched_tokens=8192",
        "async_scheduling=False",
        "allow_split_physical_axes=True",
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

    vllm_add = json.loads(vllm_additional)
    rollout_cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=max_model_len - max_prefill, max_prompt_length=max_prefill, kv_cache_size=max_model_len,
        temperature=0.0, top_p=1.0, top_k=1, eos_tokens=[100265, 100257],
        rollout_vllm_model_version=tok_dir, rollout_vllm_hbm_utilization=0.80,
        rollout_vllm_tpu_backend_type="maxtext", rollout_vllm_hf_config_path=hf_cfg_path,
        rollout_vllm_additional_config=vllm_add, rollout_vllm_init_with_random_weights=True,
        rollout_vllm_enable_dp_attention=False, rollout_vllm_max_num_batched_tokens=8192,
        rollout_vllm_max_num_seqs=max_num_seqs, rollout_vllm_async_scheduling=False, return_logprobs=False,
        rollout_vllm_kwargs={"hf_overrides": {"architectures": ["MaxTextForCausalLM"]}, "enable_expert_parallel": bool(ep > 1), "enable_prefix_caching": False, "dtype": "bfloat16"},
        **model_creation_utils.get_rollout_kwargs_for_parallelism(sampler_cfg, len(sampler_devs)),
    )
    rollout = MaxTextVllmRollout(
        rollout_actor=empty_actor, tokenizer=tok, mesh=rollout_mesh,
        rollout_config=rollout_cfg, maxtext_config=trainer_cfg,
    )
    return tok, actor_specs, rollout, max_model_len


def eval_checkpoint(tok, actor_specs, rollout, max_model_len, eval_items, ckpt_gcs_prefix, tag,
                    max_gen_tokens=16384, batch_size=64, max_per_bench=None, benchmarks=None,
                    temperature=0.0, top_p=1.0, loaded_ckpt_ref=None,
                    no_bos=False, num_samples=1, seed=None, orig_tokenize=None, item_slice=None):
    t0 = time.time()
    load_s, sync_s = 0.0, 0.0
    # Cache loaded checkpoint across consecutive eval jobs on the same worker!
    if loaded_ckpt_ref is None or loaded_ckpt_ref[0] != ckpt_gcs_prefix:
        import shutil
        shutil.rmtree("/dev/shm/eval2_ckpt", ignore_errors=True)
        load_s = load_stacked_into_vllm_streaming(actor_specs, rollout, ckpt_gcs_prefix, local_dir="/dev/shm/eval2_ckpt")
        sync_s = 0.0
        if loaded_ckpt_ref is not None:
            loaded_ckpt_ref[0] = ckpt_gcs_prefix

    # Toggle Tunix VllmSampler BOS=100257 (<|endoftext|>) prepend cleanly per request!
    if no_bos:
        rollout._sampler.tokenize = lambda s: tok.encode(s, add_special_tokens=False)
    elif orig_tokenize is not None:
        rollout._sampler.tokenize = orig_tokenize

    allow_b = set(benchmarks) if benchmarks else None
    by_b = {}
    for it in eval_items:
        b = it["benchmark"]
        if allow_b is not None and b not in allow_b:
            continue
        by_b.setdefault(b, [])
        limit = max_per_bench.get(b, 9999) if isinstance(max_per_bench, dict) else (max_per_bench or 9999)
        if len(by_b[b]) < limit:
            by_b[b].append(it)
    selected = [it for lst in by_b.values() for it in lst]
    if item_slice is not None and len(item_slice) == 2:
        lo, hi = int(item_slice[0]), int(item_slice[1])
        selected = selected[lo:hi]
        by_b = {}
        for it in selected:
            by_b.setdefault(it["benchmark"], []).append(it)

    if len(selected) == 0:
        raise ValueError(f'ZERO selected items for tag={tag} benchmarks={benchmarks} slice={item_slice} — refusing to write 0-item poison JSON!')
    k_samples = max(1, int(num_samples))
    expanded_items = [it for it in selected for _ in range(k_samples)]
    formatted = [
        tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        for it in expanded_items
    ]
    prompt_ids_head = list(map(int, rollout._sampler.tokenize(formatted[0])[:6])) if formatted else []
    eff_gen = min(max_gen_tokens, max_model_len - 1024)
    g_cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=eff_gen,
        max_prompt_length=max(1024, max_model_len - eff_gen),
        kv_cache_size=max_model_len,
        temperature=temperature,
        top_p=top_p if temperature > 0 else 1.0,
        top_k=-1 if temperature > 0 else 1,
        seed=None,  # vLLM-TPU JAX backend raises ValueError on per-request seed!
        eos_tokens=[100265, 100257],
        return_logprobs=False,
    )

    t_gen = time.time()
    all_texts, all_toks = [], []
    for off in range(0, len(formatted), batch_size):
        out = rollout.generate(formatted[off:off + batch_size], g_cfg)
        all_texts.extend(out.text)
        all_toks.extend([list(map(int, t)) for t in out.tokens])
    gen_s = time.time() - t_gen

    def _grade_one(pair):
        it, txt, tids = pair
        trunc = len(tids) >= eff_gen and (not tids or tids[-1] not in (100265, 100257))
        g = grade_item(it, txt, tids, strict_binary=True, truncated=trunc, reward_zero_truncated=True, loop_penalty=0.5)
        g["benchmark"] = it["benchmark"]
        g["id"] = it["id"]
        g["n_toks"] = len(tids)
        return g

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        graded = list(ex.map(_grade_one, zip(expanded_items, all_texts, all_toks)))

    per_bench = {}
    for b in sorted(by_b.keys()):
        rows = [g for g in graded if g["benchmark"] == b]
        n = len(rows)
        fin = [r for r in rows if not r["truncated"]]
        entry = {
            "n": len(by_b[b]),
            "n_samples": k_samples,
            "n_rollouts": n,
            "n_finished": len(fin),
            "acc_pct": round(100.0 * sum(r["reward"] for r in rows) / max(n, 1), 2),
            "fin_acc_pct": round(100.0 * sum(r["reward"] for r in fin) / max(len(fin), 1), 2) if fin else 0.0,
            "raw_acc_pct": round(100.0 * sum(r["raw_reward"] for r in rows) / max(n, 1), 2),
            "trunc_pct": round(100.0 * sum(r["truncated"] for r in rows) / max(n, 1), 2),
            "loop_pct": round(100.0 * sum(r["is_loop"] for r in rows) / max(n, 1), 2),
            "mean_toks": round(sum(r["n_toks"] for r in rows) / max(n, 1), 1),
        }
        if k_samples > 1:
            by_item = {}
            for r in rows:
                by_item.setdefault(r["id"], []).append(r["reward"])
            entry["pass_at_k_pct"] = round(100.0 * sum(1 for vs in by_item.values() if max(vs) >= 0.99) / max(len(by_item), 1), 2)
        per_bench[b] = entry
    comp = round(sum(v["acc_pct"] for v in per_bench.values()) / max(len(per_bench), 1), 2)
    tot_toks = sum(len(t) for t in all_toks)
    report = {
        "tag": tag,
        "model_family": "olmo35_small",
        "ckpt_gcs_prefix": ckpt_gcs_prefix,
        "max_gen_tokens": eff_gen,
        "temperature": temperature,
        "top_p": top_p,
        "no_bos": bool(no_bos),
        "num_samples": k_samples,
        "seed": seed,
        "item_slice": item_slice,
        "prompt_ids_head": prompt_ids_head,
        "composite_acc_pct": comp,
        "total_items": len(selected),
        "total_rollouts": len(expanded_items),
        "total_gen_tokens": int(tot_toks),
        "gen_tok_per_s": round(tot_toks / max(gen_s, 1e-6), 1),
        "gen_tok_per_s_per_chip": round(tot_toks / max(gen_s, 1e-6) / 4.0, 1),
        "load_s": round(load_s, 1),
        "sync_s": round(sync_s, 2),
        "gen_s": round(gen_s, 1),
        "total_s": round(time.time() - t0, 1),
        "per_benchmark": per_bench,
        "per_item_results": [
            {
                "id": g["id"], "benchmark": g["benchmark"],
                "reward": float(g["reward"]), "raw_reward": float(g["raw_reward"]),
                "truncated": bool(g["truncated"]), "is_loop": bool(g["is_loop"]),
                "n_toks": int(g["n_toks"]),
            }
            for g in graded
        ],
    }
    print(f"\n=== [EVAL_V2 {tag}] COMP={comp:.2f}% | max_gen={eff_gen} T={temperature} K={k_samples} no_bos={no_bos} pids[:6]={prompt_ids_head} | {tot_toks/max(gen_s,1e-6):.0f} tok/s ({tot_toks/max(gen_s,1e-6)/4:.0f}/c) ===", flush=True)
    for b, m in per_bench.items():
        pk_str = f" pass@{k_samples}={m['pass_at_k_pct']:5.1f}%" if k_samples > 1 else ""
        print(f"  {b:18s} (n={m['n']:3d}x{k_samples}): acc={m['acc_pct']:5.1f}%{pk_str} fin={m['fin_acc_pct']:5.1f}% raw={m['raw_acc_pct']:5.1f}% trunc={m['trunc_pct']:4.1f}% loop={m['loop_pct']:4.1f}% len={m['mean_toks']:.0f}", flush=True)

    out_local = f"/tmp/rl/evalv2_{tag}.json"
    json.dump(report, open(out_local, "w"), indent=2)
    storage.Client().bucket(BUCKET_NAME).blob(f"olmo35_posttrain/evals/eval_{tag}.json").upload_from_filename(out_local)
    # Dump first 20 sample traces per benchmark (including verifier reason, trunc, loop, raw text head/tail) for auditability!
    trace_local = f"/tmp/rl/traces_{tag}.jsonl"
    seen_b = {}
    with open(trace_local, "w") as tf:
        for it, txt, tids, g in zip(expanded_items, all_texts, all_toks, graded):
            bn = it["benchmark"]
            seen_b[bn] = seen_b.get(bn, 0) + 1
            if seen_b[bn] <= 20:
                tf.write(json.dumps({
                    "id": it["id"], "benchmark": bn, "reward": g["reward"], "raw_reward": g["raw_reward"],
                    "truncated": g["truncated"], "is_loop": g["is_loop"], "reason": g["reason"],
                    "n_toks": len(tids), "no_bos": bool(no_bos), "prompt_head": it["prompt"][:300],
                    "text_head": txt[:600], "text_tail": txt[-800:],
                }) + "\n")
    storage.Client().bucket(BUCKET_NAME).blob(f"olmo35_posttrain/evals/traces/traces_{tag}.jsonl").upload_from_filename(trace_local)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default=os.environ.get("OLMO35_GCS_BUCKET", ""), help="Target GCS bucket (or set OLMO35_GCS_BUCKET)")
    ap.add_argument("--tpu-version", default=os.environ.get("OLMO35_TPU_VERSION", "auto"), choices=["auto", "v4", "v5p", "v6e", "v7x"], help="TPU generation preset (auto-detects Cloud TPU v4)")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=20480)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--ep", type=int, default=1)
    ap.add_argument("--queue-prefix", default="olmo35_posttrain/eval_requests/")
    ap.add_argument("--eval-blob", default="olmo35_posttrain/datasets/eval_suite_v3_ai2.jsonl")
    ap.add_argument("--no-bos", action="store_true", help="Default no_bos=True unless request overrides")
    ap.add_argument("--explicit-only", action="store_true", help="Only process explicit eval_requests_v2/*.json (skip Wave-2 auto-discovery)")
    ap.add_argument("--startup-jitter-s", type=float, default=0.0)
    args = ap.parse_args()
    global BUCKET_NAME
    if getattr(args, "bucket", ""):
        BUCKET_NAME = args.bucket
    if not BUCKET_NAME:
        raise ValueError("Set --bucket <YOUR_GCS_BUCKET> or export OLMO35_GCS_BUCKET=<YOUR_GCS_BUCKET>")
    _fast_ckpt_io.BUCKET_NAME = BUCKET_NAME

    if args.startup_jitter_s > 0:
        import random as _rnd
        _j = _rnd.Random(42 + 7919 * args.worker_id).uniform(0.0, args.startup_jitter_s)
        print(f"[EVAL_V2 w{args.worker_id}] Startup GCS jitter sleep {_j:.1f}s...", flush=True)
        time.sleep(_j)

    tok_dir = download_tokenizer()
    eval_local = "/tmp/rl/eval_suite_active.jsonl"
    storage.Client().bucket(BUCKET_NAME).blob(args.eval_blob).download_to_filename(eval_local)
    eval_items = [json.loads(l) for l in open(eval_local) if l.strip()]
    print(f"[EVAL_V2 w{args.worker_id}] Loaded {len(eval_items)} frontier eval items across {sorted(set(x['benchmark'] for x in eval_items))}", flush=True)

    tok, actor_model, rollout, max_ml = build_eval_engine(tok_dir, tp=args.tp, dp=args.dp, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs, ep=args.ep)
    orig_tokenize = rollout._sampler.tokenize
    loaded_ckpt_ref = [None]

    from google.api_core.exceptions import PreconditionFailed
    b = storage.Client().bucket(BUCKET_NAME)

    def try_claim(tag):
        claim_blob = b.blob(f"olmo35_posttrain/evals/.claims/{tag}.json")
        try:
            claim_blob.upload_from_string(json.dumps({"worker": args.worker_id, "ts": time.time()}), if_generation_match=0)
            return claim_blob
        except PreconditionFailed:
            try:
                info = json.loads(claim_blob.download_as_text())
                if time.time() - float(info.get("ts", 0)) > 3600:
                    claim_blob.delete()
            except Exception:
                pass
            return None

    while True:
        jobs = []
        # 1. Explicit eval_requests_v2/*.json (highest priority, sorted by priority field!)
        for bl in b.list_blobs(prefix=args.queue_prefix):
            if bl.name.endswith(".json"):
                try:
                    req = json.loads(bl.download_as_text())
                    tag = req["tag"]
                    req_max_gen = int(req.get("max_gen_tokens", 16384))
                    # Only pick up jobs whose max_gen fits in this worker's max_model_len!
                    if req_max_gen > max_ml - 1024:
                        continue
                    if not b.blob(f"olmo35_posttrain/evals/eval_{tag}.json").exists():
                        req_no_bos = bool(req.get("no_bos", args.no_bos))
                        req_k = int(req.get("num_samples", 1))
                        req_seed = req.get("seed", None)
                        req_slice = req.get("item_slice", None)
                        jobs.append((int(req.get("priority", 10)), tag, req["ckpt_gcs_prefix"], req_max_gen, req.get("max_per_bench"), req.get("benchmarks"), float(req.get("temperature", 0.0)), float(req.get("top_p", 1.0)), req_no_bos, req_k, req_seed, req_slice))
                except Exception as e:
                    print(f"[EVAL_V2] Bad req {bl.name}: {e}", flush=True)

        # 2. Auto-discover new Wave-2 RL arm milestones (only when not --explicit-only)
        if not args.explicit_only and max_ml >= 18432:
            for arm in ["armf_dapo_onpol", "armg_dapo_opsd_v2", "armh_8k_longthink", "armi_qwen_span_opd"]:
                for bl in b.list_blobs(prefix=f"olmo35_posttrain/runs/{arm}/milestones/"):
                    if bl.name.endswith("/READY.json"):
                        step_dir = bl.name.rsplit("/", 2)[-2]
                        tag = f"{arm}_{step_dir}_16k_fast"
                        if not b.blob(f"olmo35_posttrain/evals/eval_{tag}.json").exists():
                            pfx = bl.name.rsplit("/", 1)[0]
                            jobs.append((25, tag, pfx, 16384, {"gpqa_diamond": 198, "aime24": 30, "aime25": 30, "math500": 100, "ifeval": 100, "mmlu_pro": 60, "humaneval_plus": 60, "ifbench_comp": 50}, None, 0.0, 1.0, args.no_bos, 1, None, None))

        # Sort by priority tier FIRST, then cached-checkpoint affinity within the same tier!
        jobs.sort(key=lambda x: (x[0], 0 if (loaded_ckpt_ref[0] and x[2] == loaded_ckpt_ref[0]) else 1, x[1]))
        ordered_jobs = []
        if jobs:
            from itertools import groupby
            for _, grp in groupby(jobs, key=lambda x: (x[0], 0 if (loaded_ckpt_ref[0] and x[2] == loaded_ckpt_ref[0]) else 1)):
                gl = list(grp)
                off = args.worker_id % len(gl)
                ordered_jobs.extend(gl[off:] + gl[:off])
        ran = False
        for _, tag, pfx, mg, mpb, bms, temp, tp_p, nb, k_s, sd, islc in ordered_jobs:
            claim = try_claim(tag)
            if claim is None:
                continue
            try:
                if not b.blob(f"{pfx}/embed_head.safetensors").exists():
                    alt_pfx = pfx.replace("/milestones/step_", "/ckpts/step_") if "/milestones/step_" in pfx else pfx.replace("/ckpts/step_", "/milestones/step_")
                    if b.blob(f"{alt_pfx}/embed_head.safetensors").exists():
                        pfx = alt_pfx
                eval_checkpoint(tok, actor_model, rollout, max_ml, eval_items, pfx, tag,
                                max_gen_tokens=mg, batch_size=args.max_num_seqs, max_per_bench=mpb,
                                benchmarks=bms, temperature=temp, top_p=tp_p, loaded_ckpt_ref=loaded_ckpt_ref,
                                no_bos=nb, num_samples=k_s, seed=sd, orig_tokenize=orig_tokenize, item_slice=islc)
                ran = True
                break
            except Exception as e:
                print(f"[EVAL_V2] Error on {tag}: {e}", flush=True)
                try:
                    claim.delete()
                except Exception:
                    pass
                if isinstance(e, FileNotFoundError) or "No such file" in str(e) or "NotFound" in str(e) or "404" in str(e):
                    time.sleep(5)
                    continue
                sys.exit(1)
        if not ran:
            time.sleep(15)


if __name__ == "__main__":
    main()
