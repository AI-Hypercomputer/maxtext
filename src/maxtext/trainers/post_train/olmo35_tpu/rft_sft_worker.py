#!/usr/bin/env python3
"""Track B Verified Qwen3.6 RFT/SFT Warm-Start Trainer for OLMo 3.5 Small on TPU v7x (64c 4x4x4, CP=4 FSDP=32 EP=1).
- Strictly reads gs://<YOUR_GCS_BUCKET>/olmo35_posttrain/datasets/concise_think_factual_sft.jsonl (NEVER Ai2 buckets).
- Strict Track B separation: saves checkpoints only under runs/<arm>/ckpts/ and milestones/.
- Uses Ai2-exact chat_template.jinja with add_special_tokens=False (NO spurious BOS=100257!), assistant-only cross-entropy loss mask,
  logits_dot_in_fp32=True, kda_inverse_precision=highest, FSDP=N EP=1 shard_exp_on_fsdp=True (note fix).
"""
import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time

for _k in list(os.environ.keys()):
    if _k.startswith("MEGASCALE_"):
        os.environ.pop(_k, None)

_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
for _p in (_REPO_SRC, "/tmp/maxtext/src", "/tmp/rl/src", "/tmp/rl"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from google.cloud import storage
from transformers import AutoTokenizer

try:
    import maxtext.trainers.post_train.olmo35_tpu.fast_ckpt_io as _fast_ckpt_io
    from maxtext.trainers.post_train.olmo35_tpu.fast_ckpt_io import load_stacked_into_maxtext, save_maxtext_to_stacked
except ImportError:
    import fast_ckpt_io as _fast_ckpt_io
    from fast_ckpt_io import load_stacked_into_maxtext, save_maxtext_to_stacked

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


def tokenize_sft_example(tok, prompt: str, assistant: str, seq_len: int, no_bos: bool = True, mask_upto_endthink: bool = False):
    """Render exact OLMo 3.5 chat prompt + assistant completion with optional post-</think>-only loss mask ()."""
    p_str = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    p_ids = tok.encode(p_str, add_special_tokens=False)
    if not no_bos and (not p_ids or p_ids[0] != 100257):
        p_ids = [100257] + p_ids
    # Note: chat_template generation prompt ALREADY ends with '<|im_start|>assistant\n<think>'!
    # Strip leading '<think>' from assistant string so we never emit '<think><think>'.
    asst = assistant.lstrip()
    if asst.startswith("<think>"):
        asst = asst[len("<think>"):]
    r_ids = tok.encode(asst, add_special_tokens=False)
    if not r_ids or r_ids[-1] not in (100257, 100265):
        r_ids = r_ids + [100257]
    if len(p_ids) >= seq_len - 32:
        return None
    if len(p_ids) + len(r_ids) > seq_len:
        # Never train SFT on truncated reasoning traces lacking a final answer!
        return None
    ans_off = 0
    if mask_upto_endthink and '</think>' in asst:
        think_prefix = asst.split('</think>', 1)[0] + '</think>'
        ans_off = len(tok.encode(think_prefix, add_special_tokens=False))
        if ans_off >= len(r_ids):
            return None
    return (p_ids, r_ids, ans_off)


def pack_sft_multi_segment_v3(
    fac_pairs, replay_pairs, fac_cursor: int, rep_cursor: int,
    micro_bs: int, seq_len: int, replay_frac: float = 0.35, align_boundary: int = 128, rng=None,
):
    """/b: Pack up to 24 128-token KDA-aligned segments per row with explicit per-segment positions,
    exact 1/N_i per-example short-answer normalization (so 2-token entities equal 15-token entities!),
    and exact (1 - replay_frac) : replay_frac gradient stream balance vs c18 <think> self-replay!"""
    ids = np.zeros((micro_bs, seq_len), dtype=np.int32)
    pos = np.broadcast_to(np.arange(seq_len, dtype=np.int32)[None, :], (micro_bs, seq_len)).copy()
    seg = np.zeros((micro_bs, seq_len), dtype=np.int32)
    fac_msk = np.zeros((micro_bs, seq_len), dtype=np.float32)
    rep_msk = np.zeros((micro_bs, seq_len), dtype=np.float32)
    n_fac_segs, n_rep_segs = 0, 0

    for b_i in range(micro_bs):
        offset = 0
        seg_id = 1
        while offset < seq_len - 192 and seg_id < 26:
            use_rep = (len(replay_pairs) > 0) and (len(fac_pairs) == 0 or (rng.random() if rng else 0.5) < replay_frac)
            if use_rep:
                item = replay_pairs[rep_cursor % len(replay_pairs)]
                rep_cursor += 1
            else:
                item = fac_pairs[fac_cursor % len(fac_pairs)]
                fac_cursor += 1
            p_ids, r_ids, ans_off = (item if len(item) == 3 else (item[0], item[1], 0))
            full = p_ids + r_ids
            n_full = len(full)
            aligned_end = ((offset + n_full + align_boundary - 1) // align_boundary) * align_boundary
            if aligned_end > seq_len:
                if seg_id == 1 and offset + n_full <= seq_len:
                    aligned_end = seq_len
                else:
                    # Step back cursor since item wasn't placed
                    if use_rep:
                        rep_cursor -= 1
                    else:
                        fac_cursor -= 1
                    break
            ids[b_i, offset:offset + n_full] = full
            pos[b_i, offset:offset + n_full] = np.arange(n_full, dtype=np.int32)
            seg[b_i, offset:offset + n_full] = seg_id
            if aligned_end > offset + n_full:
                n_pad = aligned_end - (offset + n_full)
                ids[b_i, offset + n_full:aligned_end] = 1000 + ((b_i * 997 + np.arange(n_pad, dtype=np.int32) * 13) % 45000)
            st_loss = offset + max(0, len(p_ids) - 1) + int(ans_off)
            en_loss = min(offset + n_full - 1, offset + max(0, len(p_ids) - 1) + len(r_ids))
            n_ans_toks = en_loss - st_loss
            if n_ans_toks > 0:
                if use_rep:
                    # Per-example 1/N_i normalization on replay trace as well!
                    rep_msk[b_i, st_loss:en_loss] = 1.0 / float(n_ans_toks)
                    n_rep_segs += 1
                else:
                    # Exact 1/N_i short-answer normalization: sum of weights across this entity answer == 1.0!
                    fac_msk[b_i, st_loss:en_loss] = 1.0 / float(n_ans_toks)
                    n_fac_segs += 1
            offset = aligned_end
            seg_id += 1
        if offset < seq_len:
            n_rem = seq_len - offset
            ids[b_i, offset:] = 1000 + ((b_i * 997 + np.arange(n_rem, dtype=np.int32) * 13) % 45000)

    sum_fac = float(np.sum(fac_msk))
    sum_rep = float(np.sum(rep_msk))
    if sum_fac > 1e-6 and sum_rep > 1e-6:
        tot_examples = float(n_fac_segs + n_rep_segs)
        msk = fac_msk * (tot_examples * (1.0 - replay_frac) / sum_fac) + rep_msk * (tot_examples * replay_frac / sum_rep)
    else:
        msk = fac_msk + rep_msk
    return ids, pos, seg, msk, fac_cursor, rep_cursor, n_fac_segs, n_rep_segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default=os.environ.get("OLMO35_GCS_BUCKET", ""), help="Target GCS bucket (or set OLMO35_GCS_BUCKET)")
    ap.add_argument("--tpu-version", default=os.environ.get("OLMO35_TPU_VERSION", "auto"), choices=["auto", "v4", "v5p", "v6e", "v7x"], help="TPU generation preset (auto-detects Cloud TPU v4)")
    ap.add_argument("--arm", default="trackb_v4_rft_sft")
    ap.add_argument("--init-ckpt", default="olmo35_posttrain/ckpt_c18_stacked")
    ap.add_argument("--sft-blob", default="olmo35_posttrain/datasets/concise_think_factual_sft.jsonl")
    ap.add_argument("--replay-blob", default="", help="Optional 50% OLMo c18 on-policy self-replay JSONL blob for E3 concise factual SFT")
    ap.add_argument("--replay-frac", type=float, default=0.50, help="Exact per-step fraction of OLMo c18 self-replay when --replay-blob is provided")
    ap.add_argument("--mask-upto-endthink", action="store_true", help="mask target SFT loss up through </think> while keeping full <think> loss on c18 replay")
    ap.add_argument("--freeze-router", action="store_true", help="Freeze MoE router gate weights (moe_block.gate.*) to preserve base SFT routing for orthogonal Task Arithmetic / DARE-TIES merging")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--cp", type=int, default=4)
    ap.add_argument("--ep", type=int, default=0, help="Expert parallelism (0 = auto: 4 on Cloud TPU v4 when rem_devs >= 4, 1 on TPU v5p/v6e/v7x)")
    ap.add_argument("--chunk-t", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--min-lr", type=float, default=2e-6)
    ap.add_argument("--warmup-steps", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--with-bos", action="store_true", help="Default is no_bos=True matching Ai2 OLMo 3.5 chat template")
    ap.add_argument("--gdn-chunk-size", type=int, default=128)
    ap.add_argument("--kda-state-stride", type=int, default=0)
    ap.add_argument("--kda-outer-block", type=int, default=32)
    ap.add_argument("--kda-token-major", default="True", choices=["True", "False"])
    ap.add_argument("--kda-matmul-precision", default="default", help="default avoids Mosaic Bad lhs type compile crash on bf16 _tril_cumsum")
    ap.add_argument("--startup-jitter-s", type=float, default=0.0)
    ap.add_argument("--stop-at-epoch", type=float, default=0.0, help="Graceful save & exit UTC epoch")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    global BUCKET_NAME
    if getattr(args, "bucket", ""):
        BUCKET_NAME = args.bucket
    if not BUCKET_NAME:
        raise ValueError("Set --bucket <YOUR_GCS_BUCKET> or export OLMO35_GCS_BUCKET=<YOUR_GCS_BUCKET>")
    _fast_ckpt_io.BUCKET_NAME = BUCKET_NAME

    os.environ["OLMOE3_UNPADDED_VOCAB"] = "100278"
    if "JOB_COMPLETION_INDEX" in os.environ:
        jax.distributed.initialize()

    is_p0 = (jax.process_index() == 0)
    n_devs = len(jax.devices())
    is_tpu_v4 = (args.tpu_version == "v4") or (args.tpu_version == "auto" and any("TPU v4" in getattr(d, "device_kind", "") for d in jax.devices()))
    n_chips = n_devs if is_tpu_v4 else max(1, n_devs // 2)
    eff_cp = max(1, args.cp)
    if n_chips >= 32 and args.seq_len >= 24576 and eff_cp < 8:
        eff_cp = 8
    rem_devs = n_devs // eff_cp
    if args.ep > 0:
        eff_ep = min(args.ep, rem_devs)
    elif is_tpu_v4:
        eff_ep = 4 if (rem_devs >= 4 and rem_devs % 4 == 0) else (2 if (rem_devs >= 2 and rem_devs % 2 == 0) else 1)
    else:
        eff_ep = 1
    if rem_devs % eff_ep != 0:
        raise ValueError(f"rem_devs ({rem_devs} = n_devs {n_devs} // eff_cp {eff_cp}) must be divisible by eff_ep ({eff_ep})")
    eff_diloco = 1
    eff_fsdp = rem_devs // eff_ep
    if (not is_tpu_v4) and eff_ep == 1 and n_chips >= 32 and eff_cp in (4, 8) and args.seq_len >= 16384:
        total_gbs = max(rem_devs * 2, args.micro_bs * args.grad_accum)
        sub_mbs = 8 if args.seq_len >= 24576 else 16
        if rem_devs >= sub_mbs and rem_devs % sub_mbs == 0:
            eff_diloco = rem_devs // sub_mbs
            eff_fsdp = sub_mbs
            args.micro_bs = eff_diloco * sub_mbs
            args.grad_accum = max(2, total_gbs // args.micro_bs)
    if args.micro_bs < rem_devs or (args.micro_bs % rem_devs != 0):
        total_gbs = max(rem_devs * 2, args.micro_bs * args.grad_accum)
        args.micro_bs = rem_devs
        args.grad_accum = max(2, total_gbs // rem_devs)
    if (args.seq_len // eff_cp) % args.chunk_t != 0:
        for _cand_c in (512, 256, 128):
            if (args.seq_len // eff_cp) % _cand_c == 0:
                args.chunk_t = _cand_c
                break
    run_prefix = f"olmo35_posttrain/runs/{args.arm}"
    b = storage.Client().bucket(BUCKET_NAME)

    if is_p0:
        print(f"[RFT-SFT {args.arm}] {n_chips}c ({n_devs} TCs) DILOCO={eff_diloco} EP={eff_ep} FSDP={eff_fsdp} CP={eff_cp} seq={args.seq_len} mbs={args.micro_bs} ga={args.grad_accum} GBS={args.micro_bs*args.grad_accum} lr={args.lr}->{args.min_lr} steps={args.max_steps} no_bos={not args.with_bos}", flush=True)

    tok_dir = download_tokenizer()
    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    sft_local = "/dev/shm/sft_rft_active.jsonl"
    if not os.path.exists(sft_local):
        b.blob(args.sft_blob).download_to_filename(sft_local)
    raw_rows = [json.loads(l) for l in open(sft_local) if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(raw_rows)
    pairs = []
    for r in raw_rows:
        asst_txt = r.get("assistant") or r.get("concise_sft_response") or ""
        if not asst_txt:
            continue
        p = tokenize_sft_example(tok, r["prompt"], asst_txt, args.seq_len, no_bos=(not args.with_bos), mask_upto_endthink=args.mask_upto_endthink)
        if p is not None:
            pairs.append(p)
    replay_pairs = []
    if args.replay_blob:
        rep_local = "/dev/shm/sft_replay_c18.jsonl"
        if not os.path.exists(rep_local):
            b.blob(args.replay_blob).download_to_filename(rep_local)
        rep_rows = [json.loads(l) for l in open(rep_local) if l.strip()]
        rng.shuffle(rep_rows)
        for r in rep_rows:
            if "prompt_ids" in r and "resp_ids" in r:
                p_ids = [int(t) for t in r["prompt_ids"] if int(t) < 100278]
                if not args.with_bos and p_ids and p_ids[0] == 100257:
                    p_ids = p_ids[1:]
                r_ids = [int(t) for t in r["resp_ids"] if int(t) < 100278]
                if not r_ids or r_ids[-1] not in (100257, 100265):
                    r_ids = r_ids + [100257]
                if len(p_ids) < args.seq_len - 32 and len(p_ids) + len(r_ids) <= args.seq_len:
                    replay_pairs.append((p_ids, r_ids))
                continue
            asst_txt = r.get("assistant") or r.get("response") or ""
            if not asst_txt:
                continue
            p = tokenize_sft_example(tok, r["prompt"], asst_txt, args.seq_len, no_bos=(not args.with_bos))
            if p is not None:
                replay_pairs.append(p)
    if is_p0:
        mean_len = float(np.mean([len(x[0]) + len(x[1]) for x in pairs]))
        rep_msg = f" + {len(replay_pairs)} c18 self-replay pairs (replay_frac={args.replay_frac:.2f})" if replay_pairs else ""
        print(f"[RFT-SFT {args.arm}] Tokenized {len(pairs)}/{len(raw_rows)} target SFT pairs (mean_len={mean_len:.0f} toks){rep_msg} | freeze_router={args.freeze_router}", flush=True)

    from maxtext.configs import pyconfig
    from maxtext.utils import maxtext_utils, model_creation_utils
    from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

    argv = [
        "",
        os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"),
        "model_name=olmo35-small-e256k8-sh2x",
        "override_model_config=True",
        "scan_layers=False",
        "olmoe3_per_layer_remat=True",
        "remat_policy=full",
        "emo_enabled=False",
        "load_balance_loss_weight=0.0",
        "shard_exp_on_fsdp=True",
        "allow_split_physical_axes=True",
        f"ici_diloco_parallelism={eff_diloco}",
        f"ici_fsdp_parallelism={eff_fsdp}",
        f"ici_expert_parallelism={eff_ep}",
        f"ici_context_parallelism={eff_cp}",
        "context_parallel_load_balance=False",
        f"max_target_length={args.seq_len}",
        f"per_device_batch_size={args.micro_bs / n_devs}",
        "num_vocab_tiling=16",
        "vocab_tiling_seq_major=True",
        "cast_logits_to_fp32=True",
        "logits_dot_in_fp32=True",
        "float32_gate_logits=True",
        "capacity_factor=-1",
        "ragged_buffer_factor=-1.0",
        "moe_lean_routing=True",
        "moe_topk_pallas=True",
        "moe_a2a_expert_major=False",
        "moe_a2a_token_chunks=1",
        "megablox=True",
        "sparse_matmul=True",
        "use_tokamax_gmm=False",
        "use_gmm_v2=False",
        "moe_fused_swiglu_gmm=True",
        "wi_tile_fwd_batch_seq=512",
        "wi_tile_fwd_embed_dim=768",
        "wi_tile_fwd_mlp_dim=768",
        "wi_tile_dlhs_batch_seq=512",
        "wi_tile_dlhs_embed_dim=384",
        "wi_tile_dlhs_mlp_dim=1536",
        "wi_tile_drhs_batch_seq=512",
        "wi_tile_drhs_embed_dim=768",
        "wi_tile_drhs_mlp_dim=768",
        "wo_tile_fwd_batch_seq=512",
        "wo_tile_fwd_embed_dim=384",
        "wo_tile_fwd_mlp_dim=1536",
        "wo_tile_dlhs_batch_seq=512",
        "wo_tile_dlhs_embed_dim=768",
        "wo_tile_dlhs_mlp_dim=768",
        "wo_tile_drhs_batch_seq=512",
        "wo_tile_drhs_embed_dim=384",
        "wo_tile_drhs_mlp_dim=768",
        "moe_fused_swiglu_bwd_tile_batch_seq=256",
        "moe_fused_swiglu_bwd_tile_embed_dim=768",
        "moe_fused_swiglu_bwd_tile_mlp_dim=768",
        "moe_fused_swiglu_dwo_tile_embed_dim=768",
        "moe_fused_swiglu_dwo_tile_mlp_dim=768",
        "kda_chunked_impl=subblock",
        f"gdn_chunk_size={args.gdn_chunk_size}",
        "kda_sub_block=16",
        f"kda_outer_block={args.kda_outer_block}",
        f"kda_matmul_precision={args.kda_matmul_precision}",
        "kda_inverse_precision=highest",
        "kda_pallas_fused=True",
        f"kda_flat_head_layout={args.kda_token_major}",
        "kda_fused_input_proj=True",
        f"kda_fused_token_major={args.kda_token_major}",
        f"kda_fused_state_stride={args.kda_state_stride}",
        "kda_conv_in_compute_dtype=False",
        "gdn_state_dtype=float32",
        "olmoe3_replicate_router=True",
        "olmoe3_segments_for_emo_only=False",
        "attention=flash",
        "dtype=bfloat16",
        "weight_dtype=float32",
    ]
    if is_tpu_v4:
        # Cloud TPU v4 (31.75 GiB JAX HBM, 16 MiB VMEM, megacore_dense = 1 JAX device/chip):
        # Enforce 256-token FlashAttention blocks, non-flat KDA layout, high-precision triangular inverse,
        # Pallas Megablox GMM (moe_fused_swiglu_gmm=False to stay under 16 MiB VMEM), and kda_pallas_fused=False
        # at head_dim=256 (prevents BarnaCore 0x0x0_BC0 fault on 40-layer OLMo 3.5 Small).
        _v4_overrides = {
            "attention": "flash",
            "sa_block_q": "256",
            "sa_block_kv": "256",
            "sa_block_kv_compute": "256",
            "eval_sa_block_q": "256",
            "eval_sa_block_kv": "256",
            "eval_sa_block_kv_compute": "256",
            "sa_block_q_dkv": "256",
            "sa_block_kv_dkv": "256",
            "sa_block_kv_dkv_compute": "256",
            "sa_block_q_dq": "256",
            "sa_block_kv_dq": "256",
            "kda_pallas_fused": "False",
            "kda_pallas_scan": "False",
            "kda_pallas_intra": "False",
            "kda_pallas_chunk": "False",
            "kda_flat_head_layout": "False",
            "kda_fused_token_major": "False",
            "kda_inverse_precision": "high",
            "moe_topk_pallas": "False",
            "megablox": "True",
            "moe_fused_swiglu_gmm": "False",
            "ragged_buffer_factor": "-1.0" if eff_ep == 1 else "2.5",
            "moe_a2a_token_chunks": "1" if eff_ep == 1 else "2",
            "shard_exp_on_fsdp": "True" if eff_ep == 1 else "False",
        }
        argv = [a for a in argv if a.split("=", 1)[0] not in _v4_overrides]
        argv.extend([f"{k}={v}" for k, v in _v4_overrides.items()])

    cfg = pyconfig.initialize(argv)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    create_fn, abs_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh)
    gdef, abs_st = nnx.split(abs_model)
    out_sh = jax.tree.map(lambda x: x.sharding, abs_st)

    @jax.jit(out_shardings=out_sh)
    def _init_sharded():
        return nnx.split(create_fn())[1]

    with jax.set_mesh(mesh):
        real_st = _init_sharded()
        jax.block_until_ready(real_st)
        model = nnx.merge(gdef, real_st)

    start_step = 0
    load_pfx = args.init_ckpt
    latest_blob = b.blob(f"{run_prefix}/latest.json")
    if latest_blob.exists():
        info = json.loads(latest_blob.download_as_text())
        if b.blob(f"{info['gcs_prefix']}/READY.json").exists():
            start_step = int(info["step"])
            load_pfx = info["gcs_prefix"]
            if is_p0:
                print(f"[RFT-SFT {args.arm}] RESUMING from step {start_step} ({load_pfx})!", flush=True)
    if args.startup_jitter_s > 0:
        time.sleep(random.uniform(0.0, args.startup_jitter_s))
    load_stacked_into_maxtext(model, load_pfx, local_dir=f"/dev/shm/rft_init_s{start_step}")
    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=args.min_lr, peak_value=args.lr, warmup_steps=args.warmup_steps,
        decay_steps=max(args.max_steps, args.warmup_steps + 1), end_value=args.min_lr,
    )
    gdef, params, rest = nnx.split(model, nnx.Param, ...)
    param_sh = jax.tree.map(lambda x: x.sharding, params)
    rep_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rest_sh = jax.tree.map(lambda x: x.sharding if hasattr(x, "sharding") else rep_sh, rest)
    seq_ax = "context" if eff_cp > 1 else None
    sub_batch_axes = ("data", "fsdp", "expert")
    outer_batch_axes = ("diloco", "data", "fsdp", "expert") if eff_diloco > 1 else sub_batch_axes
    data_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sub_batch_axes, seq_ax))
    ga_data_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, outer_batch_axes, seq_ax))
    # Keep chunk_fn sharded along seq_ax ("context") so all CP ranks run vocab projection & log_softmax
    # in parallel on disjoint tokens (8x less vocab HLO temporary HBM at CP=8, 0 cross-chip CP all-gathers!)
    hs_chunk_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sub_batch_axes, seq_ax, None))
    tok_chunk_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sub_batch_axes, seq_ax))

    # Memory-efficient AdamW: FP32 master params + BF16 m & v (identical 8-bit exponent range as FP32, saves 18+ GiB on 8c!)
    opt_sh = (rep_sh, param_sh, param_sh)
    opt_state = jax.jit(
        lambda pt: (
            jnp.asarray(0, dtype=jnp.int32),
            jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.bfloat16), pt),
            jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.bfloat16), pt),
        ),
        in_shardings=(param_sh,),
        out_shardings=opt_sh,
    )(params)
    jax.block_until_ready(opt_state)

    S, C = args.seq_len, args.chunk_t
    assert (S // eff_cp) % C == 0, f"S//eff_cp ({S}//{eff_cp}={S//eff_cp}) must be divisible by chunk_t={C}"
    N_SCAN = (S // eff_cp) // C

    def _sft_step(p_tree, o_state, r_tree, ids_ga, pos_ga, seg_ga, msk_ga):
        def mb_loss(pt, rt, x_ids, x_pos, x_seg, msk):
            m = nnx.merge(gdef, pt, rt, copy=True)
            B_loc = x_ids.shape[0]
            _ = m(x_ids, x_pos, decoder_segment_ids=x_seg, enable_dropout=False)
            inter = nnx.pop(m, nnx.Intermediate)
            hs_node = inter["decoder"]["hidden_states"]
            hs_raw = hs_node.get_value() if hasattr(hs_node, "get_value") else (hs_node.value if hasattr(hs_node, "value") else hs_node)
            hs = hs_raw[-1] if isinstance(hs_raw, (tuple, list)) else hs_raw
            D_emb = hs.shape[-1]
            hs = jax.lax.with_sharding_constraint(hs, hs_chunk_sh)
            tgt = jnp.concatenate([x_ids[:, 1:], jnp.zeros((B_loc, 1), dtype=jnp.int32)], axis=1)
            tgt = jax.lax.with_sharding_constraint(tgt, data_sh)
            if eff_cp > 1:
                hs_chunks = hs.reshape(B_loc, eff_cp, N_SCAN, C, D_emb).transpose(2, 0, 1, 3, 4).reshape(N_SCAN, B_loc, eff_cp * C, D_emb)
                tgt_chunks = tgt.reshape(B_loc, eff_cp, N_SCAN, C).transpose(2, 0, 1, 3).reshape(N_SCAN, B_loc, eff_cp * C)
            else:
                hs_chunks = hs.reshape(B_loc, N_SCAN, C, D_emb).swapaxes(0, 1)
                tgt_chunks = tgt.reshape(B_loc, N_SCAN, C).swapaxes(0, 1)

            @jax.checkpoint
            def chunk_fn(carry, pair):
                hc, tc = pair
                hc = jax.lax.with_sharding_constraint(hc, hs_chunk_sh)
                tc = jax.lax.with_sharding_constraint(tc, tok_chunk_sh)
                lg = m.decoder.apply_output_head(m.token_embedder, hc, True, "train")
                lg = jax.lax.with_sharding_constraint(lg, hs_chunk_sh)
                lp_v = jax.nn.log_softmax(lg.astype(jnp.float32), axis=-1)
                tok_lp = jnp.take_along_axis(lp_v, tc[..., None], axis=-1).squeeze(-1)
                return carry, jax.lax.with_sharding_constraint(tok_lp, tok_chunk_sh)

            _, lps_c = jax.lax.scan(chunk_fn, None, (hs_chunks, tgt_chunks))
            if eff_cp > 1:
                lps = jax.lax.with_sharding_constraint(lps_c.reshape(N_SCAN, B_loc, eff_cp, C).transpose(1, 2, 0, 3).reshape(B_loc, S), data_sh)
            else:
                lps = jax.lax.with_sharding_constraint(lps_c.swapaxes(0, 1).reshape(B_loc, S), data_sh)
            nll = -jnp.sum(lps * msk) / jnp.maximum(jnp.sum(msk), 1.0)
            return nll

        vg = jax.value_and_grad(mb_loss)
        sub_d_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("diloco", sub_batch_axes, seq_ax)) if eff_diloco > 1 else None
        def scan_mb(acc_g, mb_batch):
            x_ids, x_pos, x_seg, msk = mb_batch
            if eff_diloco > 1:
                sb = x_ids.shape[0] // eff_diloco
                def _sp2(t):
                    return jax.lax.with_sharding_constraint(t.reshape(eff_diloco, sb, S), sub_d_sh)
                def _per_rep(xi, xp, xs, xm):
                    loss_s, g_s = vg(p_tree, r_tree, xi, xp, xs, xm)
                    return jax.lax.pmean(loss_s, "diloco"), jax.lax.pmean(g_s, "diloco")
                loss, g = jax.vmap(_per_rep, in_axes=(0, 0, 0, 0), out_axes=(None, None), axis_name="diloco", spmd_axis_name="diloco")(
                    _sp2(x_ids), _sp2(x_pos), _sp2(x_seg), _sp2(msk)
                )
            else:
                loss, g = vg(p_tree, r_tree, x_ids, x_pos, x_seg, msk)
            g = jax.lax.with_sharding_constraint(g, param_sh)
            acc_g = jax.tree.map(lambda a, c: (a.astype(jnp.float32) + c.astype(jnp.float32)).astype(jnp.bfloat16), acc_g, g)
            return jax.lax.with_sharding_constraint(acc_g, param_sh), loss

        zero_g = jax.lax.with_sharding_constraint(jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.bfloat16), p_tree), param_sh)
        sum_g, losses = jax.lax.scan(scan_mb, zero_g, (ids_ga, pos_ga, seg_ga, msk_ga))
        if args.freeze_router:
            # Freeze MoE router gate weights (moe_block.gate.*) to preserve base SFT routing for orthogonal Task Arithmetic / DARE-TIES merging
            def _mask_router_sft(kp, g):
                parts = [str(getattr(x, "key", getattr(x, "name", x))).lower() for x in kp]
                if "moe_block" in parts and "gate" in parts:
                    return jnp.zeros_like(g)
                return g
            sum_g = jax.tree_util.tree_map_with_path(_mask_router_sft, sum_g)
        inv_ga = 1.0 / float(args.grad_accum)
        gnorm = jnp.sqrt(sum(jnp.sum((g.astype(jnp.float32) * inv_ga) ** 2) for g in jax.tree_util.tree_leaves(sum_g)))
        clip_scale = jnp.minimum(1.0, 1.0 / jnp.maximum(gnorm, 1e-8)) * inv_ga
        count, m_tree, v_tree = o_state
        new_count = count + 1
        lr_t = lr_sched(count)
        b1, b2, eps, wd = 0.9, 0.95, 1e-8, 0.01
        bc1 = 1.0 - (b1 ** new_count.astype(jnp.float32))
        bc2 = 1.0 - (b2 ** new_count.astype(jnp.float32))

        new_m = jax.tree.map(
            lambda m_old, g_raw: (b1 * m_old.astype(jnp.float32) + (1.0 - b1) * (g_raw.astype(jnp.float32) * clip_scale)).astype(jnp.bfloat16),
            m_tree, sum_g,
        )
        new_v = jax.tree.map(
            lambda v_old, g_raw: (b2 * v_old.astype(jnp.float32) + (1.0 - b2) * ((g_raw.astype(jnp.float32) * clip_scale) ** 2)).astype(jnp.bfloat16),
            v_tree, sum_g,
        )
        new_p = jax.tree.map(
            lambda p, m_n, v_n: (p.astype(jnp.float32) * (1.0 - lr_t * wd) - lr_t * (m_n.astype(jnp.float32) / bc1) / (jnp.sqrt(v_n.astype(jnp.float32) / bc2) + eps)).astype(p.dtype),
            p_tree, new_m, new_v,
        )
        new_p = jax.lax.with_sharding_constraint(new_p, param_sh)
        new_m = jax.lax.with_sharding_constraint(new_m, param_sh)
        new_v = jax.lax.with_sharding_constraint(new_v, param_sh)
        return new_p, (new_count, new_m, new_v), jnp.mean(losses), gnorm

    sft_step = jax.jit(
        _sft_step,
        in_shardings=(param_sh, opt_sh, rest_sh, ga_data_sh, ga_data_sh, ga_data_sh, ga_data_sh),
        out_shardings=(param_sh, opt_sh, rep_sh, rep_sh),
        donate_argnums=(0, 1),
    )

    def to_sharded(arr, sh):
        np_a = np.asarray(arr)
        return jax.make_array_from_callback(np_a.shape, sh, lambda idx: np_a[idx])

    gbs = args.micro_bs * args.grad_accum
    metrics = []
    if is_p0 and b.blob(f"{run_prefix}/metrics.jsonl").exists():
        try:
            metrics = [json.loads(l) for l in b.blob(f"{run_prefix}/metrics.jsonl").download_as_text().splitlines() if l.strip()]
        except Exception:
            metrics = []
    fac_cur = start_step * gbs * 12
    rep_cur = start_step * gbs * 2
    for step in range(start_step + 1, args.max_steps + 1):
        t0 = time.perf_counter()
        ids_l, pos_l, seg_l, msk_l = [], [], [], []
        step_fac_n, step_rep_n = 0, 0
        step_rng = random.Random(args.seed + step * 104729)
        for mb in range(args.grad_accum):
            i_np, p_np, s_np, m_np, fac_cur, rep_cur, nf, nr = pack_sft_multi_segment_v3(
                pairs, replay_pairs, fac_cur, rep_cur, args.micro_bs, S,
                replay_frac=(args.replay_frac if replay_pairs else 0.0), align_boundary=args.gdn_chunk_size, rng=step_rng,
            )
            ids_l.append(i_np); pos_l.append(p_np); seg_l.append(s_np); msk_l.append(m_np)
            step_fac_n += nf; step_rep_n += nr
        with jax.set_mesh(mesh):
            params, opt_state, loss_m, gn_m = sft_step(
                params, opt_state, rest,
                to_sharded(np.stack(ids_l), ga_data_sh),
                to_sharded(np.stack(pos_l), ga_data_sh),
                to_sharded(np.stack(seg_l), ga_data_sh),
                to_sharded(np.stack(msk_l), ga_data_sh),
            )
            jax.block_until_ready(gn_m)
        dt = time.perf_counter() - t0
        lv = float(loss_m.addressable_shards[0].data)
        gv = float(gn_m.addressable_shards[0].data)
        if not (math.isfinite(lv) and math.isfinite(gv)):
            if is_p0:
                print(f"[FATAL RFT-SFT] Non-finite step {step}: loss={lv} gn={gv}", flush=True)
            sys.exit(2)
        if is_p0:
            mem_gb = round(jax.local_devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1024**3, 2)
            row = {"step": step, "arm": args.arm, "loss": round(lv, 5), "grad_norm": round(gv, 3), "fac_segs": step_fac_n, "rep_segs": step_rep_n, "fac_seen_total": fac_cur, "step_s": round(dt, 2), "tok_s_chip": round(gbs * S / max(dt, 1e-6) / n_chips, 1), "peak_hbm_gib": mem_gb}
            metrics.append(row)
            print(f"[RFT-SFT-V3 {args.arm} s{step:03d}/{args.max_steps}] loss={lv:.4f} gn={gv:.2f} fac_segs={step_fac_n} rep_segs={step_rep_n} seen={fac_cur} dt={dt:.1f}s ({row['tok_s_chip']:.0f} tok/s/c) HBM={mem_gb}G", flush=True)
            b.blob(f"{run_prefix}/metrics.jsonl").upload_from_string("\n".join(json.dumps(x) for x in metrics) + "\n")
        time_up = (args.stop_at_epoch > 0.0 and time.time() >= args.stop_at_epoch)
        if step % args.save_every == 0 or step == args.max_steps or time_up:
            ckpt_pfx = f"{run_prefix}/milestones/step_{step:04d}"
            save_maxtext_to_stacked(nnx.merge(gdef, params, rest, copy=True), ckpt_pfx, step, meta={"arm": args.arm, "algo": "rft_sft_v3_1overN"})
            if is_p0:
                b.blob(f"{run_prefix}/latest.json").upload_from_string(json.dumps({"step": step, "gcs_prefix": ckpt_pfx, "arm": args.arm}))
        if time_up:
            if is_p0:
                print(f"[RFT-SFT-V3 {args.arm}] Reached stop_at_epoch at step {step}; saved & exiting cleanly!", flush=True)
            break
    if is_p0:
        print(f"[RFT-SFT {args.arm}] ALL {args.max_steps} STEPS DONE!", flush=True)


if __name__ == "__main__":
    main()
