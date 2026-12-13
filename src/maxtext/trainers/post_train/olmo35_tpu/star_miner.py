#!/usr/bin/env python3
"""On-Policy OLMo 3.5 Small (72.6B) 40K Hint-Guided STaR Long-CoT & Concise-<think> Factual SFT Miner on TPU v7x.

100% Published Frontier-Lab Method:
  - Self-Taught Reasoner / STaR (Zelikman et al., NeurIPS 2022, arXiv:2203.14465) + Context Distillation (Snell et al., arXiv:2209.15189).
  - Runs OLMo 3.5 Small (`h269-joint-c18`, 72.6B total / 4.1B active) natively on 4 TPU v7x chips (`2x2x1` = 8 TensorCores)
    with `EP=8, TP=1, enable_prefix_caching=False, async_scheduling=True` (`795 tok/s/chip`).
  - Mode `longcot_star` (shards 0 .. num_longcot_shards-1):
      1. Blind pass (`n=4` at `max_gen=36864`, `T=1.0, top_p=0.95`): identifies hard `<= 1/4` (`0/4` and `1/4`) items
         on Olympiad Math (`HMMT`/`OMEGA`/`AIME`), Competitive `lcb_stdin` / `code_python`, PhD `GPQA`/`MMLU-Pro`, and 6-8 rule `IFBench`.
         (Also harvests clean `reward == 1.0, 0-loop` blind solutions from `2/4..3/4` items as fresh `c18` self-replay!)
      2. Hint-Guided STaR Rationalization (`n=4` at `max_gen=36864`, `T=0.85, top_p=0.95`) on `0/4` & `1/4` failures:
         conditions `OLMo 3.5 Small` on `prompt + priv_hint`, grades strictly against the UN-HINTED item (`reward == 1.0`,
         `0` loops, `0` meta-hint leaks), strips the hint from `prompt`, and writes 100% on-policy `OLMo 3.5` `STaR` SFT traces!
  - Mode `shortthink_factual` (remaining shards):
      Generates `100%` on-policy `OLMo 3.5 Small` concise `1-3` sentence `<think>...</think>` (`45..500` chars) + exact factual
      answer traces (`0` empty `<think>\n</think>` stubs, `0` meta-leaks, `reward == 1.0`) across grounded entity/Wikidata seeds!
"""
import argparse
import concurrent.futures
import json
import os
import random
import re
import shutil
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
    from maxtext.trainers.post_train.olmo35_tpu.fast_ckpt_io import load_stacked_into_maxtext
except ImportError:
    from fast_ckpt_io import load_stacked_into_maxtext
try:
    from maxtext.trainers.post_train.olmo35_tpu.verifiers import grade_item
except ImportError:
    from verifiers import grade_item

BUCKET_NAME = os.environ.get("OLMO35_GCS_BUCKET", "")
META_LEAK_RE = re.compile(
    r"\b(hint|privileged|internal note|problem-solving note|reference answer|given answer|provided answer|gold answer|according to the note)\b",
    re.IGNORECASE,
)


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


def split_think_final(txt: str):
    if "</think>" in txt:
        th, fin = txt.split("</think>", 1)
        th = th.replace("<think>", "").strip()
        return th, fin.strip()
    return "", txt.strip()


def build_ep8_engine(tok_dir: str, init_ckpt: str, max_model_len: int = 40960, max_gen: int = 36864,
                     max_num_seqs: int = 64, tp: int = 1, ep: int = 8, dp: int = 1, jitter_s: float = 0.0, shard_id: int = 0):
    os.environ["OLMOE3_UNPADDED_VOCAB"] = "100278"
    os.environ["NEW_MODEL_DESIGN"] = "1"
    os.environ["TPU_BACKEND_TYPE"] = "jax"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["SKIP_JAX_PRECOMPILE"] = "1"

    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    hf_cfg_path = os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "olmo35_rl", "hf_config_small_40l")
    out_dir = tempfile.mkdtemp(prefix=f"star_vllm_s{shard_id}_")
    max_prefill = min(4096, max(1024, max_model_len - max_gen))

    add_cfg = {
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
        add_cfg["sharding"] = {
            "sharding_strategy": {
                "expert_parallelism": int(ep),
                "tensor_parallelism": int(tp),
                "enable_dp_attention": False,
            }
        }
    vllm_additional = json.dumps(add_cfg)
    argv = [
        "",
        os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "rl.yml"),
        "model_name=olmo35-small-e256k8-sh2x",
        f"tokenizer_path={tok_dir}",
        f"run_name=olmo35_star_s{shard_id}",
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
        "async_scheduling=True",
        "allow_split_physical_axes=True",
        f"vllm_hf_config_path={hf_cfg_path}",
        'vllm_hf_overrides={"architectures":["MaxTextForCausalLM"]}',
        f"vllm_additional_config={vllm_additional}",
    ]
    trainer_cfg, sampler_cfg, trainer_devs, sampler_devs = model_creation_utils.setup_configs_and_devices(
        argv, {}, config_class=types.RLConfig
    )
    ref_model, _, actor_model, _, rollout_mesh = model_creation_utils.create_models_and_meshes(
        trainer_cfg, sampler_cfg, trainer_devs, sampler_devs, tokenizer_pad_id=tok.pad_token_id
    )
    for x in jax.tree_util.tree_leaves(nnx.state(ref_model, nnx.Param)):
        try:
            x.delete()
        except Exception:
            pass
    del ref_model

    if jitter_s > 0:
        time.sleep(random.Random(9001 + 7919 * shard_id).uniform(0.0, jitter_s))
    load_stacked_into_maxtext(actor_model, init_ckpt, local_dir="/dev/shm/star_c18_ckpt")

    rollout_cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=max_gen,
        max_prompt_length=max_prefill,
        kv_cache_size=max_model_len,
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        eos_tokens=[100265, 100257],
        rollout_vllm_model_version=tok_dir,
        rollout_vllm_hbm_utilization=0.80,
        rollout_vllm_tpu_backend_type="maxtext",
        rollout_vllm_hf_config_path=hf_cfg_path,
        rollout_vllm_additional_config=add_cfg,
        rollout_vllm_init_with_random_weights=True,
        rollout_vllm_enable_dp_attention=False,
        rollout_vllm_max_num_batched_tokens=8192,
        rollout_vllm_max_num_seqs=max_num_seqs,
        rollout_vllm_async_scheduling=True,
        return_logprobs=False,
        rollout_vllm_kwargs={
            "hf_overrides": {"architectures": ["MaxTextForCausalLM"]},
            "enable_expert_parallel": bool(ep > 1),
            "enable_prefix_caching": False,
            "enable_chunked_prefill": True,
            "dtype": "bfloat16",
        },
        **model_creation_utils.get_rollout_kwargs_for_parallelism(sampler_cfg, len(sampler_devs)),
    )
    rollout = MaxTextVllmRollout(
        rollout_actor=actor_model, tokenizer=tok, mesh=rollout_mesh,
        rollout_config=rollout_cfg, maxtext_config=trainer_cfg,
    )
    rollout._sampler.tokenize = lambda s: tok.encode(s, add_special_tokens=False)
    rollout.update_params(nnx.state(actor_model, nnx.Param))
    shutil.rmtree("/dev/shm/star_c18_ckpt", ignore_errors=True)
    return tok, rollout, max_prefill


def build_hint_text(it: dict) -> str:
    ph = str(it.get("priv_hint") or "").strip()
    ans = str(it.get("answer") or "").strip()
    if ph and ph.lower() != "none" and len(ph) >= 40:
        if ans and ans not in ph and len(ans) <= 80:
            return f"{ph}\nTarget exact answer: {ans}"
        return ph
    if it.get("verifier") == "code_python" and it.get("ref_solution"):
        return "Key algorithmic invariant — design a clean Python standard-library implementation handling empty, minimal, tie, and boundary inputs."
    if ans and len(ans) <= 80:
        return f"Verify your step-by-step derivation carefully; the target exact final answer is {ans}."
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default=os.environ.get("OLMO35_GCS_BUCKET", ""), help="Target GCS bucket (or set OLMO35_GCS_BUCKET)")
    ap.add_argument("--tpu-version", default=os.environ.get("OLMO35_TPU_VERSION", "auto"), choices=["auto", "v4", "v5p", "v6e", "v7x"], help="TPU generation preset (auto-detects Cloud TPU v4)")
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=64)
    ap.add_argument("--num-longcot-shards", type=int, default=48)
    ap.add_argument("--init-ckpt", default="olmo35_posttrain/ckpt_c18_stacked")
    ap.add_argument("--rl-pool-blob", default="olmo35_posttrain/datasets/release_v6_gap_mix.jsonl")
    ap.add_argument("--factual-seeds-blob", default="olmo35_posttrain/datasets/d5_grounded_r9_seeds.jsonl")
    ap.add_argument("--out-prefix", default="olmo35_posttrain/datasets/olmo35_star_40k")
    ap.add_argument("--stop-at-epoch", type=float, default=0.0)
    ap.add_argument("--startup-jitter-s", type=float, default=35.0)
    args = ap.parse_args()
    global BUCKET_NAME
    if getattr(args, "bucket", ""):
        BUCKET_NAME = args.bucket
    if not BUCKET_NAME:
        raise ValueError("Set --bucket <YOUR_GCS_BUCKET> or export OLMO35_GCS_BUCKET=<YOUR_GCS_BUCKET>")

    b = storage.Client().bucket(BUCKET_NAME)
    tok_dir = download_tokenizer()
    is_longcot = (args.shard_id < args.num_longcot_shards)

    if is_longcot:
        max_ml, max_gen, max_seqs = 40960, 36864, 32
    else:
        max_ml, max_gen, max_seqs = 4096, 1024, 128

    tok, rollout, max_prefill = build_ep8_engine(
        tok_dir, args.init_ckpt, max_model_len=max_ml, max_gen=max_gen,
        max_num_seqs=max_seqs, tp=1, ep=8, dp=1, jitter_s=args.startup_jitter_s, shard_id=args.shard_id,
    )
    print(f"[OLMo35-STaR s={args.shard_id}/{args.num_shards}] Engine READY (mode={'longcot_40k' if is_longcot else 'shortthink_factual'})!", flush=True)

    if is_longcot:
        pool_local = f"/tmp/rl/star_pool_s{args.shard_id}.jsonl"
        b.blob(args.rl_pool_blob).download_to_filename(pool_local)
        all_rows = [json.loads(l) for l in open(pool_local) if l.strip()]
        cands = [r for r in all_rows if build_hint_text(r)]
        rng = random.Random(20261207)
        rng.shuffle(cands)
        my_items = [it for idx, it in enumerate(cands) if idx % args.num_longcot_shards == args.shard_id]

        star_out_local = f"/tmp/rl/star_longcot_s{args.shard_id:03d}.jsonl"
        replay_out_local = f"/tmp/rl/c18_fresh_replay_s{args.shard_id:03d}.jsonl"
        # Resume safely if shard already partially uploaded
        existing_ids = set()
        star_rows, replay_rows = [], []
        star_blob = b.blob(f"{args.out_prefix}/star_longcot_s{args.shard_id:03d}.jsonl")
        if star_blob.exists():
            for ln in star_blob.download_as_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    star_rows.append(r)
                    existing_ids.add(r.get("id"))

        my_items = [it for it in my_items if it.get("id") not in existing_ids]
        print(f"[OLMo35-STaR s={args.shard_id}] Assigned {len(my_items)} remaining items (resumed={len(star_rows)})", flush=True)

        batch_p = 8  # 8 prompts x 4 samples = 32 sequences per wave
        for off in range(0, len(my_items), batch_p):
            if args.stop_at_epoch > 0 and time.time() >= args.stop_at_epoch:
                break
            batch = my_items[off : off + batch_p]
            exp_items = [it for it in batch for _ in range(4)]
            fmt_blind = [
                tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
                for it in exp_items
            ]
            cfg_blind = base_rollout.RolloutConfig(
                max_tokens_to_generate=max_gen, max_prompt_length=max_prefill, kv_cache_size=max_ml,
                temperature=1.0, top_p=0.95, top_k=-1, seed=None, eos_tokens=[100265, 100257], return_logprobs=False,
            )
            t_w = time.time()
            out_b = rollout.generate(fmt_blind, cfg_blind)
            txts_b = list(out_b.text)
            toks_b = [list(map(int, t)) for t in out_b.tokens]

            def _grade_tup(tup):
                it, tx, ti = tup
                tr = len(ti) >= max_gen and (not ti or ti[-1] not in (100265, 100257))
                return grade_item(it, tx, ti, strict_binary=True, truncated=tr, reward_zero_truncated=True)

            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                gs_b = list(ex.map(_grade_tup, zip(exp_items, txts_b, toks_b)))

            hard_for_hint = []
            for bi, it in enumerate(batch):
                sub_g = gs_b[bi * 4 : (bi + 1) * 4]
                sub_tx = txts_b[bi * 4 : (bi + 1) * 4]
                sub_ti = toks_b[bi * 4 : (bi + 1) * 4]
                passing = [
                    (tx, ti) for g, tx, ti in zip(sub_g, sub_tx, sub_ti)
                    if g["reward"] >= 0.999 and not g["is_loop"] and len(ti) >= 64
                ]
                n_pass = len(passing)
                if n_pass <= 1:
                    if n_pass == 1 and not META_LEAK_RE.search(passing[0][0]):
                        # 1/4 hard item already has a rare golden on-policy solution!
                        tx_best, ti_best = passing[0]
                        asst_clean = tx_best if tx_best.lstrip().startswith("<think>") else ("<think>\n" + tx_best)
                        star_rows.append({
                            "id": it.get("id", ""),
                            "domain": it.get("domain", "math"),
                            "verifier": it.get("verifier", ""),
                            "blind_pass_of_4": 1,
                            "source": "olmo35_onpol_1of4_gold",
                            "prompt": it["prompt"],
                            "assistant": asst_clean,
                            "n_toks": len(ti_best),
                        })
                    else:
                        hard_for_hint.append((it, n_pass))
                elif 2 <= n_pass <= 3:
                    # Save shortest clean passing solution as fresh long-horizon c18 self-replay!
                    tx_short, ti_short = min(passing, key=lambda x: len(x[1]))
                    asst_clean = tx_short if tx_short.lstrip().startswith("<think>") else ("<think>\n" + tx_short)
                    replay_rows.append({
                        "id": it.get("id", ""),
                        "domain": it.get("domain", "math"),
                        "prompt": it["prompt"],
                        "assistant": asst_clean,
                        "n_toks": len(ti_short),
                    })

            if hard_for_hint:
                exp_h = [it for it, _ in hard_for_hint for _ in range(4)]
                fmt_h = []
                for it in exp_h:
                    ht = build_hint_text(it)
                    u_guided = (
                        it["prompt"]
                        + "\n\n[Internal problem-solving notes — derive the complete solution step by step in your own reasoning; "
                        "NEVER mention notes, hints, or target answers anywhere in your thought or final answer]:\n"
                        + ht
                    )
                    fmt_h.append(tok.apply_chat_template([{"role": "user", "content": u_guided}], tokenize=False, add_generation_prompt=True))
                cfg_h = base_rollout.RolloutConfig(
                    max_tokens_to_generate=max_gen, max_prompt_length=max_prefill, kv_cache_size=max_ml,
                    temperature=0.85, top_p=0.95, top_k=-1, seed=None, eos_tokens=[100265, 100257], return_logprobs=False,
                )
                out_h = rollout.generate(fmt_h, cfg_h)
                txts_h = list(out_h.text)
                toks_h = [list(map(int, t)) for t in out_h.tokens]
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                    gs_h = list(ex.map(_grade_tup, zip(exp_h, txts_h, toks_h)))

                for hi, (it, b_pass) in enumerate(hard_for_hint):
                    cands_ok = []
                    for j in range(4):
                        g = gs_h[hi * 4 + j]
                        tx = txts_h[hi * 4 + j]
                        ti = toks_h[hi * 4 + j]
                        if g["reward"] >= 0.999 and not g["is_loop"] and len(ti) >= 96 and not META_LEAK_RE.search(tx):
                            cands_ok.append((tx, ti))
                    if cands_ok:
                        tx_best, ti_best = min(cands_ok, key=lambda x: len(x[1]))
                        asst_clean = tx_best if tx_best.lstrip().startswith("<think>") else ("<think>\n" + tx_best)
                        star_rows.append({
                            "id": it.get("id", ""),
                            "domain": it.get("domain", "math"),
                            "verifier": it.get("verifier", ""),
                            "blind_pass_of_4": b_pass,
                            "source": "olmo35_onpol_hint_star",
                            "prompt": it["prompt"],  # HINT STRIPPED!
                            "assistant": asst_clean,
                            "n_toks": len(ti_best),
                        })

            with open(star_out_local, "w") as sf:
                for r in star_rows:
                    sf.write(json.dumps(r) + "\n")
            star_blob.upload_from_filename(star_out_local)
            if replay_rows:
                with open(replay_out_local, "w") as rf:
                    for r in replay_rows:
                        rf.write(json.dumps(r) + "\n")
                b.blob(f"{args.out_prefix}/c18_fresh_replay_s{args.shard_id:03d}.jsonl").upload_from_filename(replay_out_local)
            print(f"[OLMo35-STaR s={args.shard_id}] wave={off//batch_p} star_verified={len(star_rows)} replay={len(replay_rows)} ({time.time()-t_w:.1f}s)", flush=True)
    else:
        # Mode 2: 100% On-Policy OLMo 3.5 Small Concise-<think> Grounded Factual QA SFT!
        fac_slot = args.shard_id - args.num_longcot_shards
        n_fac_shards = max(1, args.num_shards - args.num_longcot_shards)
        seeds_local = f"/tmp/rl/fac_seeds_s{args.shard_id}.jsonl"
        b.blob(args.factual_seeds_blob).download_to_filename(seeds_local)
        all_seeds = [json.loads(l) for l in open(seeds_local) if l.strip()]
        my_seeds = [r for idx, r in enumerate(all_seeds) if idx % n_fac_shards == fac_slot]

        fac_out_local = f"/tmp/rl/olmo35_shortthink_factual_s{fac_slot:03d}.jsonl"
        fac_blob = b.blob(f"{args.out_prefix}/olmo35_shortthink_factual_s{fac_slot:03d}.jsonl")
        fac_rows = []
        batch_f = 64  # 64 prompts x 2 samples = 128 sequences per wave
        for off in range(0, len(my_seeds), batch_f):
            if args.stop_at_epoch > 0 and time.time() >= args.stop_at_epoch:
                break
            sub = my_seeds[off : off + batch_f]
            exp_meta, fmt_f = [], []
            for r in sub:
                q = str(r.get("question") or r.get("prompt") or "").strip()
                ans = str(r.get("answer") or "").strip()
                aliases = r.get("aliases") or [ans]
                if not q or not ans:
                    continue
                clean_q = q if "concise" in q.lower() else (q + "\n\nGive a direct, concise factual answer.")
                guided_q = (
                    f"Question: {q}\n"
                    f"(Internal verified target fact — reason naturally from knowledge in 1-2 short sentences inside <think>...</think>, NEVER mention any target/note, then state ONLY the direct concise answer): {ans}"
                )
                p_str = tok.apply_chat_template([{"role": "user", "content": guided_q}], tokenize=False, add_generation_prompt=True)
                for _ in range(2):
                    fmt_f.append(p_str)
                    exp_meta.append((clean_q, ans, aliases, r.get("seed_id", ""), r.get("grounded_source", "grounded_qa")))
            if not fmt_f:
                continue
            cfg_f = base_rollout.RolloutConfig(
                max_tokens_to_generate=512, max_prompt_length=max_prefill, kv_cache_size=max_ml,
                temperature=0.65, top_p=0.90, top_k=-1, seed=None, eos_tokens=[100265, 100257], return_logprobs=False,
            )
            t_w = time.time()
            out_f = rollout.generate(fmt_f, cfg_f)
            txts_f = list(out_f.text)
            toks_f = [list(map(int, t)) for t in out_f.tokens]
            seen_in_wave = set()
            for (clean_q, ans, aliases, sid, gsrc), tx, ti in zip(exp_meta, txts_f, toks_f):
                if clean_q in seen_in_wave:
                    continue
                if len(ti) >= 500:
                    continue
                th_txt, fin_txt = split_think_final("<think>\n" + tx if not tx.lstrip().startswith("<think>") else tx)
                if len(th_txt) < 40 or len(th_txt) > 520 or len(fin_txt) < 1 or len(fin_txt) > 120:
                    continue
                if META_LEAK_RE.search(th_txt) or META_LEAK_RE.search(fin_txt):
                    continue
                full_asst = f"<think>\n{th_txt}\n</think>\n{fin_txt}"
                test_it = {"verifier": "popqa_aliases", "benchmark": "popqa", "answer": ans, "aliases": aliases}
                g = grade_item(test_it, full_asst, ti, strict_binary=True)
                if g["reward"] >= 0.999 and not g["is_loop"]:
                    seen_in_wave.add(clean_q)
                    fac_rows.append({
                        "id": f"olmo35_e3v13_{sid or len(fac_rows)}",
                        "prompt": clean_q,
                        "assistant": full_asst,
                        "answer": ans,
                        "aliases": aliases,
                        "domain": "factual_qa",
                        "verifier": "popqa_aliases",
                        "think_chars": len(th_txt),
                        "grounded_source": gsrc,
                        "teacher_family": "olmo35_c18_onpolicy",
                    })
            with open(fac_out_local, "w") as ff:
                for r in fac_rows:
                    ff.write(json.dumps(r) + "\n")
            fac_blob.upload_from_filename(fac_out_local)
            print(f"[OLMo35-STaR-FAC s={args.shard_id}] wave={off//batch_f} certified={len(fac_rows)} ({time.time()-t_w:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
