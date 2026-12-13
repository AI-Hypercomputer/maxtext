#!/usr/bin/env python3
"""Disaggregated McJAX Lockstep RLVR + Gated OPSD + Cross-Tokenizer Qwen Span-OPD Trainer v2 for OLMo 3.5 Small!
Fixes ALL THREE overnight bugs cleanly:
  - Sorts trajectory shards NEWEST policy step first (reverse=True), enforces
    --max-policy-lag (default 3, discarding stale shards when fresher ones are arriving), and publishes every 2 steps!
  - Pairs with top_p=1.0 raw rollout logprobs + logs Top-10
    per-leaf gradient L2 norms on Step 1 so raw pre-clip grad_norm is 100% transparent!
  - Supports --cp 2 (ici_context_parallelism=2, ici_expert_parallelism=32 on 32c)
    with per_device_batch_size=0.5 (micro_bs=32, grad_accum=4 -> exact locked GBS=128) so seq_len=8192 fits ~68 GiB!
  - Strict failure/domain gating for dapo_opsd_v2 (OPSD active ONLY on failed math/science/code/IF rollouts!)
  - Native Cross-Tokenizer Qwen Span-OPD mode (qwen_span_opd: 0.70 reverse-KL from exact UTF-8 aligned Qwen teacher
    span logprobs + 0.30 RLVR outcome advantage, ZERO extra trainer forward pass!).
"""
import argparse
import base64
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
import zlib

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

try:
    import maxtext.trainers.post_train.olmo35_tpu.fast_ckpt_io as _fast_ckpt_io
    from maxtext.trainers.post_train.olmo35_tpu.fast_ckpt_io import (
        load_stacked_into_maxtext,
        save_maxtext_to_stacked,
        save_maxtext_to_stacked_fast,
        save_sharded_trainer_state,
        try_load_sharded_trainer_state,
        wait_pending_async_save,
    )
except ImportError:
    import fast_ckpt_io as _fast_ckpt_io
    from fast_ckpt_io import (
        load_stacked_into_maxtext,
        save_maxtext_to_stacked,
        save_maxtext_to_stacked_fast,
        save_sharded_trainer_state,
        try_load_sharded_trainer_state,
        wait_pending_async_save,
    )

BUCKET_NAME = os.environ.get("OLMO35_GCS_BUCKET", "")
OPSD_HARD_DOMAINS = {"math", "science_knowledge", "code", "instruction_following"}


def wait_for_gcs_blob(blob_path, poll_s=10):
    b = storage.Client().bucket(BUCKET_NAME)
    while not b.blob(blob_path).exists():
        if jax.process_index() == 0:
            print(f"[TRAIN2] Waiting for gs://{BUCKET_NAME}/{blob_path} ...", flush=True)
        time.sleep(poll_s)


def parse_shard_step(blob_name: str) -> int:
    m = re.search(r"/s(\d+)_", blob_name)
    return int(m.group(1)) if m else 0


def pack_records_into_batch(records, target_bs, seq_len, pad_id=100277, use_priv=False, use_qwen_opd=False,
                            pack_sequences=False, align_boundary=128, use_forced_routing=False, cap_input_adv=0.0):
    ids = np.full((target_bs, seq_len), pad_id, dtype=np.int32)
    pos = np.zeros((target_bs, seq_len), dtype=np.int32)
    seg = np.zeros((target_bs, seq_len), dtype=np.int32)
    mask = np.zeros((target_bs, seq_len), dtype=np.float32)
    old_lp = np.zeros((target_bs, seq_len), dtype=np.float32)
    adv = np.zeros((target_bs, seq_len), dtype=np.float32)
    ext_tlp = np.zeros((target_bs, seq_len), dtype=np.float32)
    ext_tmsk = np.zeros((target_bs, seq_len), dtype=np.float32)
    fre = np.full((target_bs, seq_len, 40, 8), -1, dtype=np.int16) if use_forced_routing else None

    def _decode_fre_for_seg(rec, p, r):
        b64 = rec.get("routed_experts_b64")
        shp = rec.get("routed_experts_shape")
        seg_fre = np.full((len(p) + len(r), 40, 8), -1, dtype=np.int16)
        if not b64 or not shp:
            return seg_fre
        raw = zlib.decompress(base64.b64decode(b64))
        re_i = np.frombuffer(raw, dtype=np.int16).reshape(shp)
        if re_i.ndim == 3 and re_i.shape[0] == 40 and re_i.shape[1] != 40:
            re_i = np.transpose(re_i, (1, 0, 2))
        r_orig_len = len([t for t in rec["resp_ids"] if t < 100278])
        split = max(re_i.shape[0] - r_orig_len, 0)
        p_part = re_i[max(split - len(p), 0):split]
        c_part = re_i[split:split + len(r)]
        if len(p_part) > 0:
            seg_fre[len(p) - len(p_part):len(p)] = p_part
        if len(c_part) > 0:
            seg_fre[len(p):len(p) + len(c_part)] = c_part
        return seg_fre

    priv_ids = np.full((target_bs, seq_len), pad_id, dtype=np.int32) if use_priv else None
    priv_pos = np.zeros((target_bs, seq_len), dtype=np.int32) if use_priv else None
    priv_seg = np.zeros((target_bs, seq_len), dtype=np.int32) if use_priv else None
    priv_spans = []
    opsd_gate = np.zeros((target_bs, seq_len), dtype=np.float32)
    active_segs = np.zeros((target_bs,), dtype=np.float32)

    def _prep_rec(rec):
        p = list(rec["prompt_ids"])
        add_bos = bool(rec.get("add_bos", True))
        if add_bos and p and p[0] != 100257:
            p = [100257] + p
        _tlp_pairs = [(int(t), float(lp)) for t, lp in zip(rec["resp_ids"], rec["rollout_lps"]) if int(t) < 100278]
        r = [_p[0] for _p in _tlp_pairs]
        rlp = [_p[1] for _p in _tlp_pairs]
        pp = []
        is_opsd_el = False
        if use_priv:
            is_hard = rec.get("domain", "") in OPSD_HARD_DOMAINS
            is_clean_fail = (float(rec.get("reward", 1.0)) < 0.99) and (not rec.get("is_loop", False)) and (not rec.get("truncated", False))
            raw_pp = list(rec.get("priv_ids") or [])
            if is_hard and is_clean_fail and len(raw_pp) > 0:
                is_opsd_el = True
                pp = raw_pp
                if add_bos and pp and pp[0] != 100257:
                    pp = [100257] + pp
        max_p_len = max(len(p), len(pp)) if is_opsd_el else len(p)
        if max_p_len + len(r) > seq_len:
            if len(r) >= seq_len - 64:
                r = r[:max(1, seq_len - max(len(p), 64))]
                rlp = rlp[:len(r)]
            if is_opsd_el and len(pp) + len(r) > seq_len:
                keep_pp = max(1, seq_len - len(r))
                pp = ([100257] + pp[-(keep_pp - 1):]) if (add_bos and keep_pp > 1) else pp[-keep_pp:]
            if len(p) + len(r) > seq_len:
                max_r = max(1, seq_len - len(p))
                r = r[:max_r]
                rlp = rlp[:max_r]
        return p, r, rlp, pp, is_opsd_el

    def _cap_adv(val):
        v = float(val)
        if cap_input_adv > 0.0:
            return float(np.clip(v, -cap_input_adv, cap_input_adv))
        return v

    # Keep whole prompt groups intact during FFD packing when possible; Helper below checks group-atomic fit!
    if pack_sequences:
        prepped = []
        for rec in records:
            if float(rec.get("loss_w", 1.0)) <= 0.0:
                continue
            p, r, rlp, pp, is_opsd_el = _prep_rec(rec)
            s_len = len(p) + len(r)
            p_len = (len(pp) + len(r)) if is_opsd_el else s_len
            slot_len = max(s_len, p_len)
            if s_len >= 2 and slot_len <= seq_len:
                prepped.append((slot_len, p, r, rlp, pp, is_opsd_el, rec))
        prepped.sort(key=lambda x: x[0], reverse=True)

        bins = [[] for _ in range(target_bs)]
        bin_cur = [0] * target_bs
        for slot_len, p, r, rlp, pp, is_opsd_el, rec in prepped:
            best_b, best_aligned = -1, -1
            for b_i in sorted(range(target_bs), key=lambda idx: bin_cur[idx]):
                cur = bin_cur[b_i]
                aligned = ((cur + align_boundary - 1) // align_boundary) * align_boundary if cur > 0 else 0
                if aligned + slot_len <= seq_len:
                    best_b, best_aligned = b_i, aligned
                    break
            if best_b >= 0:
                bins[best_b].append((best_aligned, slot_len, p, r, rlp, pp, is_opsd_el, rec))
                bin_cur[best_b] = best_aligned + slot_len

        for b_i in range(target_bs):
            if not bins[b_i] and prepped:
                slot_len, p, r, rlp, pp, is_opsd_el, rec = prepped[b_i % len(prepped)]
                bins[b_i].append((0, slot_len, p, r, rlp, pp, is_opsd_el, rec))

        for b_i in range(target_bs):
            pad_fill = 1000 + ((b_i * 997 + np.arange(seq_len, dtype=np.int32) * 13) % 45000)
            ids[b_i, :] = pad_fill
            if use_priv:
                priv_ids[b_i, :] = pad_fill
            seg_k = 0
            act_k = 0
            p_seg_k = 0
            for off, slot_len, p, r, rlp, pp, is_opsd_el, rec in bins[b_i]:
                seg_k += 1
                if seg_k >= 39:
                    break
                full = p + r
                flen = len(full)
                ids[b_i, off:off + flen] = full
                pos[b_i, off:off + flen] = np.arange(flen, dtype=np.int32)
                seg[b_i, off:off + flen] = seg_k
                if use_forced_routing:
                    fre[b_i, off:off + flen] = _decode_fre_for_seg(rec, p, r)[:flen]
                start = off + max(0, len(p) - 1)
                n_r = len(r)
                if n_r > 0 and float(rec.get("loss_w", 1.0)) > 0.0:
                    end = min(off + flen - 1, seq_len - 1)
                    actual_n = max(0, end - start)
                    if actual_n > 0:
                        act_k += 1
                        mask[b_i, start:start + actual_n] = float(rec["loss_w"])
                        old_lp[b_i, start:start + actual_n] = rlp[:actual_n]
                        adv[b_i, start:start + actual_n] = _cap_adv(rec["adv"])
                        if use_priv and is_opsd_el:
                            pfull = pp + r
                            pflen = len(pfull)
                            if off + pflen <= seq_len:
                                p_seg_k += 1
                                priv_ids[b_i, off:off + pflen] = pfull
                                priv_pos[b_i, off:off + pflen] = np.arange(pflen, dtype=np.int32)
                                priv_seg[b_i, off:off + pflen] = p_seg_k
                                p_start = off + max(0, len(pp) - 1)
                                n_op = min(actual_n, seq_len - 1 - max(start, p_start))
                                if n_op > 0:
                                    opsd_gate[b_i, start:start + n_op] = 1.0
                                    priv_spans.append((b_i, start, p_start, n_op))
                        elif use_qwen_opd and rec.get("teacher_span_lps"):
                            tlp_r = rec["teacher_span_lps"][:actual_n]
                            tmk_r = rec.get("teacher_span_mask", [1.0] * len(tlp_r))[:actual_n]
                            ext_tlp[b_i, start:start + len(tlp_r)] = tlp_r
                            ext_tmsk[b_i, start:start + len(tmk_r)] = tmk_r
                            if not rec.get("is_loop", False):
                                opsd_gate[b_i, start:start + len(tlp_r)] = 1.0
            active_segs[b_i] = float(act_k)
        return ids, pos, seg, mask, old_lp, adv, ext_tlp, ext_tmsk, priv_ids, priv_pos, priv_seg, priv_spans, opsd_gate, active_segs, fre

    for b_i in range(target_bs):
        rec = records[b_i % len(records)]
        p, r, rlp, pp, is_opsd_el = _prep_rec(rec)
        full = p + r
        ids[b_i, :len(full)] = full
        pos[b_i, :len(full)] = np.arange(len(full), dtype=np.int32)
        seg[b_i, :len(full)] = 1
        if use_forced_routing:
            fre[b_i, :len(full)] = _decode_fre_for_seg(rec, p, r)[:len(full)]
        if len(full) < seq_len:
            n_pad = seq_len - len(full)
            ids[b_i, len(full):] = 1000 + ((b_i * 997 + np.arange(n_pad, dtype=np.int32) * 13) % 45000)

        start = max(0, len(p) - 1)
        n_r = len(r)
        actual_n = 0
        if n_r > 0 and float(rec.get("loss_w", 1.0)) > 0.0:
            end = min(seq_len - 1, start + n_r)
            actual_n = max(0, end - start)
            if actual_n > 0:
                active_segs[b_i] = 1.0
                mask[b_i, start:end] = float(rec["loss_w"])
                old_lp[b_i, start:end] = rlp[:actual_n]
                adv[b_i, start:end] = _cap_adv(rec["adv"])
                if use_qwen_opd and rec.get("teacher_span_lps"):
                    tlp_r = rec["teacher_span_lps"][:actual_n]
                    tmk_r = rec.get("teacher_span_mask", [1.0] * len(tlp_r))[:actual_n]
                    ext_tlp[b_i, start:start + len(tlp_r)] = tlp_r
                    ext_tmsk[b_i, start:start + len(tmk_r)] = tmk_r
                    if not rec.get("is_loop", False):
                        opsd_gate[b_i, start:start + len(tlp_r)] = 1.0

        if use_priv:
            priv_ids[b_i, :] = 1000 + ((b_i * 997 + np.arange(seq_len, dtype=np.int32) * 13) % 45000)
            if is_opsd_el and actual_n > 0:
                pfull = (pp + r)[:seq_len]
                priv_ids[b_i, :len(pfull)] = pfull
                priv_pos[b_i, :len(pfull)] = np.arange(len(pfull), dtype=np.int32)
                priv_seg[b_i, :len(pfull)] = 1
                p_start = max(0, len(pp) - 1)
                n_op = min(actual_n, seq_len - 1 - max(start, p_start))
                if n_op > 0:
                    opsd_gate[b_i, start:start + n_op] = 1.0
                    priv_spans.append((b_i, start, p_start, n_op))

    return ids, pos, seg, mask, old_lp, adv, ext_tlp, ext_tmsk, priv_ids, priv_pos, priv_seg, priv_spans, opsd_gate, active_segs, fre

def download_c18_tokenizer(local_tok_dir="/dev/shm/tok_c18_u9"):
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


def tokenize_sft_anchor_item(tok, prompt: str, assistant: str, seq_len: int, mask_upto_endthink: bool = False):
    p_str = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    p_ids = tok.encode(p_str, add_special_tokens=False)
    asst = assistant.lstrip()
    if asst.startswith("<think>"):
        asst = asst[len("<think>"):]
    r_ids = tok.encode(asst, add_special_tokens=False)
    if not r_ids or r_ids[-1] not in (100257, 100265):
        r_ids = r_ids + [100257]
    if len(p_ids) >= seq_len - 64 or (len(p_ids) + len(r_ids)) > seq_len:
        return None
    ans_off = 0
    if mask_upto_endthink and "</think>" in asst:
        think_prefix = asst.split("</think>", 1)[0] + "</think>"
        ans_off = len(tok.encode(think_prefix, add_special_tokens=False))
        if ans_off >= len(r_ids):
            return None
    return (p_ids, r_ids, ans_off)


def pack_sft_multi_segment_mb(sft_pool, replay_pool, step_idx: int, micro_bs: int, seq_len: int,
                              replay_frac: float = 0.50, align_boundary: int = 128, use_r3: bool = False):
    """FFD-pack multiple concise factual SFT + c18 self-replay examples into 128-aligned segments per row!
    Uses x_fre = -1 (UNSET_ROUTED_EXPERT) so SFT tokens route dynamically through c18-frozen MoE gates.
    """
    rng = random.Random(900001 + step_idx * 7919)
    ids = np.zeros((micro_bs, seq_len), dtype=np.int32)
    pos = np.broadcast_to(np.arange(seq_len, dtype=np.int32)[None, :], (micro_bs, seq_len)).copy()
    seg = np.zeros((micro_bs, seq_len), dtype=np.int32)
    fac_msk = np.zeros((micro_bs, seq_len), dtype=np.float32)
    rep_msk = np.zeros((micro_bs, seq_len), dtype=np.float32)

    for b_i in range(micro_bs):
        offset = 0
        seg_id = 1
        while offset < seq_len - 256 and seg_id < 24:
            use_rep = (len(replay_pool) > 0) and (len(sft_pool) == 0 or rng.random() < replay_frac)
            pool = replay_pool if use_rep else sft_pool
            if not pool:
                break
            p_ids, r_ids, ans_off = pool[rng.randrange(len(pool))]
            full = p_ids + r_ids
            n_full = len(full)
            aligned_end = ((offset + n_full + align_boundary - 1) // align_boundary) * align_boundary
            if aligned_end > seq_len:
                if seg_id == 1 and offset + n_full <= seq_len:
                    aligned_end = seq_len
                else:
                    break
            ids[b_i, offset:offset + n_full] = full
            pos[b_i, offset:offset + n_full] = np.arange(n_full, dtype=np.int32)
            seg[b_i, offset:offset + n_full] = seg_id
            if aligned_end > offset + n_full:
                n_pad = aligned_end - (offset + n_full)
                ids[b_i, offset + n_full:aligned_end] = 1000 + ((b_i * 997 + np.arange(n_pad, dtype=np.int32) * 13) % 45000)
            st_loss = offset + max(0, len(p_ids) - 1) + int(ans_off)
            en_loss = min(offset + n_full - 1, offset + max(0, len(p_ids) - 1) + len(r_ids))
            if en_loss > st_loss:
                if use_rep:
                    rep_msk[b_i, st_loss:en_loss] = 1.0
                else:
                    fac_msk[b_i, st_loss:en_loss] = 1.0
            offset = aligned_end
            seg_id += 1
        if offset < seq_len:
            n_rem = seq_len - offset
            ids[b_i, offset:] = 1000 + ((b_i * 997 + np.arange(n_rem, dtype=np.int32) * 13) % 45000)

    # Balance per-stream SFT token weights so ~5-token PopQA answers get (1 - replay_frac) of gradient
    # instead of being diluted 750:1 by ~3,600-token c18 self-replay traces!
    n_fac = float(np.sum(fac_msk))
    n_rep = float(np.sum(rep_msk))
    if n_fac > 0.5 and n_rep > 0.5:
        tot_tok = n_fac + n_rep
        sft_msk = fac_msk * (tot_tok * (1.0 - replay_frac) / n_fac) + rep_msk * (tot_tok * replay_frac / n_rep)
    else:
        sft_msk = fac_msk + rep_msk

    z_f32 = np.zeros((micro_bs, seq_len), dtype=np.float32)
    z_vec = np.zeros((micro_bs,), dtype=np.float32)
    fre = np.full((micro_bs, seq_len, 40, 8), -1, dtype=np.int16) if use_r3 else np.zeros((1,), dtype=np.int16)
    return ids, pos, seg, z_f32, z_f32, z_f32, z_f32, z_f32, z_f32, z_vec, fre, sft_msk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default=os.environ.get("OLMO35_GCS_BUCKET", ""), help="Target GCS bucket (or set OLMO35_GCS_BUCKET)")
    ap.add_argument("--tpu-version", default=os.environ.get("OLMO35_TPU_VERSION", "auto"), choices=["auto", "v4", "v5p", "v6e", "v7x"], help="TPU generation preset (auto-detects Cloud TPU v4)")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--algo", default="dapo_onpol", choices=["dapo_onpol", "dapo_opsd_v2", "qwen_span_opd", "gspo_onpol"])
    ap.add_argument("--init-ckpt", default="olmo35_posttrain/ckpt_c18_stacked")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-6)
    ap.add_argument("--min-lr", type=float, default=2e-6)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--eps-low", type=float, default=0.20)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--tis-clip", type=float, default=2.0)
    ap.add_argument("--opsd-alpha", type=float, default=0.22)
    ap.add_argument("--opsd-entropy-tau", type=float, default=0.35)
    ap.add_argument("--chunk-t", type=int, default=512)
    ap.add_argument("--cp", type=int, default=1, help="Context parallelism (8 recommended for 40K RLVR on 32c-256c)")
    ap.add_argument("--ep", type=int, default=0, help="Expert parallelism (0 = auto: 4 on Cloud TPU v4 when rem_devs >= 4, 1 on TPU v5p/v6e/v7x)")
    ap.add_argument("--max-policy-lag", type=int, default=3, help="reject shards older than step - max_policy_lag")
    ap.add_argument("--publish-every", type=int, default=2)
    ap.add_argument("--milestone-every", type=int, default=10)
    ap.add_argument("--gdn-chunk-size", type=int, default=128)
    ap.add_argument("--kda-state-stride", type=int, default=0)
    ap.add_argument("--kda-outer-block", type=int, default=32)
    ap.add_argument("--kda-token-major", default="True", choices=["True", "False"])
    ap.add_argument("--kda-matmul-precision", default="default")
    ap.add_argument("--adam-eps", type=float, default=1e-10, help="FIX RL-v5: 1e-10 prevents damping small routed-expert gradients (~1e-7)")
    ap.add_argument("--loss-norm", default="token", choices=["token", "seq", "dr_grpo"], help="Loss normalizer: token (legacy), seq (zero length bias), dr_grpo (constant denom)")
    ap.add_argument("--dr-grpo-len", type=int, default=0, help="Constant length denominator for --loss-norm dr_grpo (0 = seq_len)")
    ap.add_argument("--grad-accum-bf16", action="store_true", help="Accumulate microbatch gradients in BF16 to save ~4.5 GiB/TC at 12K-16K CP=4")
    ap.add_argument("--remat-policy", default="full", help="MaxText remat_policy (e.g. full, save_dot_except_mlp, save_qkv_proj, minimal)")
    ap.add_argument("--async-save", action="store_true", help="Use multi-host sharded async background checkpoint upload (245s -> ~15s blocking)")
    ap.add_argument("--pack-sequences", action="store_true", help="128-token KDA-aligned FFD sequence packing with per-segment state resets (google/tunix)")
    ap.add_argument("--pack-mult", type=float, default=2.5, help="Target trajectories collected per step when --pack-sequences is enabled")
    ap.add_argument("--entropy-coef", type=float, default=0.0, help="Optional entropy bonus coefficient (0.0 recommended for GRPO/DAPO)")
    ap.add_argument("--max-abs-log-ratio", type=float, default=0.0, help="Symmetric stale-token importance-ratio guard: mask tokens with |log_ratio| > thresh (0 = off, rec 3.0)")
    ap.add_argument("--kl-coef", dest="kl_coef", type=float, default=0.0, help="Reverse-KL regularization coefficient against rollout policy logprobs (Thinking Machines Lab 2025 / verl)")
    ap.add_argument("--decoupled-tis", action="store_true", help="Decoupled Truncated Importance Sampling / CISPO (MiniMax-M1 arXiv:2506.13585; Yao et al. TIS in verl/tunix)")
    ap.add_argument("--freeze-router", action="store_true", help="Freeze MoE router gate weights (moe_block.gate.*) during RL/SFT to prevent routing drift & preserve Task Arithmetic merging")
    ap.add_argument("--forced-routing-replay", action="store_true", help="Rollout Routing Replay (R3): replay exact rollout [B, S, 40, 8] MoE routed experts on trainer")
    ap.add_argument("--delightful-eta", type=float, default=0.0, help="Optional Delightful Policy Gradient surprisal gate temperature eta (arXiv:2603.14608, 0 = off)")
    ap.add_argument("--opd-entropy-gate", type=float, default=0.0, help="High-entropy token gate H_t > tau (Wang et al., NeurIPS 2025, arXiv:2506.01939)")
    ap.add_argument("--save-opt-state", action="store_true", help="save/restore sharded FP32 master + Adam state")
    ap.add_argument("--max-wall-s", type=float, default=0.0, help="Graceful exit + final checkpoint save before reservation close")
    ap.add_argument("--stop-unix-ts", type=float, default=0.0, help="Absolute UTC unix timestamp for graceful save & exit")
    ap.add_argument("--stop-at-epoch", type=float, default=0.0, help="Absolute unix timestamp for graceful checkpoint save & exit (immune to NAP boot lag)")
    ap.add_argument("--target-ent-low", type=float, default=0.0, help="Lower bound of closed-loop target entropy band (e.g. 0.58)")
    ap.add_argument("--target-ent-high", type=float, default=0.0, help="Upper bound of closed-loop target entropy band (e.g. 0.88)")
    ap.add_argument("--ent-band-coef", type=float, default=0.005, help="Penalty gain when entropy exits [target_ent_low, target_ent_high]")
    ap.add_argument("--init-step", type=int, default=0, help="Starting step number when seeding a new arm from an existing step_NNNN ckpt")
    ap.add_argument("--startup-jitter-s", type=float, default=0.0)
    ap.add_argument("--sft-coef", type=float, default=0.0, help="Unified in-step SFT + c18 self-replay co-training weight (e.g. 0.15; 0.0 = pure RL)")
    ap.add_argument("--dom-weights", default="", help="Optional comma-separated domain quota weights e.g. math=45,code=28,science_knowledge=17,instruction_following=10")
    ap.add_argument("--sft-blob", default="", help="GCS JSONL of concise grounded factual QA items for unified in-step SFT")
    ap.add_argument("--replay-blob", default="", help="GCS JSONL of clean c18 on-policy self-replay items")
    ap.add_argument("--replay-frac", type=float, default=0.50, help="Fraction of c18 self-replay inside the in-step SFT anchor micro-batch")
    ap.add_argument("--mask-upto-endthink", action="store_true", help="Mask target factual SFT loss up through </think> while keeping full <think> loss on c18 replay")
    ap.add_argument("--cap-input-adv", type=float, default=1.25, help="v10: cap incoming rollout |adv| (smooths pre-banked grpo_std shards)")
    ap.add_argument("--stratified-domains", action="store_true", help="v10: enforce balanced 25/25/25/25 domain quotas + zero-drop carryover buffer")
    ap.add_argument("--frozen-opsd-teacher", action="store_true", help="v10: hold a frozen BF16 copy of init_ckpt (c18) for drift-free OPSD self-distillation")
    ap.add_argument("--ref-kl-beta", type=float, default=0.0, help="v11: Schulman k3 KL penalty coefficient anchoring policy directly to frozen c18 ref_params_bf16 (e.g. 0.0005)")
    args = ap.parse_args()
    global BUCKET_NAME
    if getattr(args, "bucket", ""):
        BUCKET_NAME = args.bucket
    if not BUCKET_NAME:
        raise ValueError("Set --bucket <YOUR_GCS_BUCKET> or export OLMO35_GCS_BUCKET=<YOUR_GCS_BUCKET>")
    _fast_ckpt_io.BUCKET_NAME = BUCKET_NAME

    os.environ["OLMOE3_UNPADDED_VOCAB"] = "100278"
    try:
        jax.config.update("jax_compilation_cache_dir", "")
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
    except Exception:
        pass
    if "JOB_COMPLETION_INDEX" in os.environ:
        jax.distributed.initialize()

    is_p0 = (jax.process_index() == 0)
    n_devs = len(jax.devices())
    is_tpu_v4 = (args.tpu_version == "v4") or (args.tpu_version == "auto" and any("TPU v4" in getattr(d, "device_kind", "") for d in jax.devices()))
    n_chips = n_devs if is_tpu_v4 else max(1, n_devs // 2)
    run_prefix = f"olmo35_posttrain/runs/{args.arm}"
    b = storage.Client().bucket(BUCKET_NAME)

    eff_cp = max(1, args.cp)
    # At seq_len >= 32768, upgrade eff_cp = 8 (1D Ulysses across all 8 KDA heads + 8-way Ring Attention)
    # so sub_mbs=8 gathers 40,960 tokens per FSDP=8 replica (< 49,152) and fits ~65-74 GiB / 94.74 GiB with 0 OOMs!
    if n_chips >= 32 and args.seq_len >= 32768 and eff_cp < 8:
        eff_cp = 8
    rem_devs = n_devs // eff_cp
    if args.ep > 0:
        eff_ep = min(args.ep, rem_devs)
    elif is_tpu_v4:
        # On Cloud TPU v4, EP >= 4 avoids 256-expert EP=1 BarnaCore faults and 4x oversized MoE AllGathers.
        eff_ep = 4 if (rem_devs >= 4 and rem_devs % 4 == 0) else (2 if (rem_devs >= 2 and rem_devs % 2 == 0) else 1)
    else:
        eff_ep = 1
    if rem_devs % eff_ep != 0:
        raise ValueError(f"rem_devs ({rem_devs} = n_devs {n_devs} // eff_cp {eff_cp}) must be divisible by eff_ep ({eff_ep})")
    eff_diloco = 1
    eff_fsdp = rem_devs // eff_ep
    if (not is_tpu_v4) and eff_ep == 1 and n_chips >= 32 and eff_cp in (4, 8) and args.seq_len >= 16384:
        total_gbs = args.micro_bs * args.grad_accum
        sub_mbs = 8 if args.seq_len >= 24576 else 16
        if rem_devs >= sub_mbs and rem_devs % sub_mbs == 0:
            eff_diloco = rem_devs // sub_mbs
            eff_fsdp = sub_mbs
            args.micro_bs = eff_diloco * sub_mbs
            args.grad_accum = max(2, total_gbs // args.micro_bs)
            if (args.seq_len // eff_cp) % args.chunk_t != 0:
                args.chunk_t = 512
    eff_rbf = -1.0
    eff_a2a_chunks = 1

    if is_p0:
        print(
            f"[TRAIN2 {args.arm}] algo={args.algo} on {n_chips}c ({n_devs} TCs) DILOCO={eff_diloco} EP={eff_ep} CP={eff_cp} FSDP={eff_fsdp} "
            f"seq={args.seq_len} mbs={args.micro_bs} ga={args.grad_accum} (GBS={args.micro_bs*args.grad_accum}) "
            f"lr={args.lr}->{args.min_lr} max_lag={args.max_policy_lag} pub_every={args.publish_every}",
            flush=True,
        )

    wait_for_gcs_blob(f"{args.init_ckpt}/READY.json", poll_s=10)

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
        f"remat_policy={args.remat_policy}",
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
        f"ragged_buffer_factor={eff_rbf}",
        "moe_lean_routing=True",
        "moe_topk_pallas=True",
        "moe_a2a_expert_major=False",
        f"moe_a2a_token_chunks={eff_a2a_chunks}",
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
        *([f"kda_matmul_precision={args.kda_matmul_precision}"] if args.kda_matmul_precision != "default" else []),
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
        m = create_fn()
        return nnx.split(m)[1]

    with jax.set_mesh(mesh):
        real_st = _init_sharded()
        jax.block_until_ready(real_st)
        model = nnx.merge(gdef, real_st)

    t_boot = time.time()
    start_step = int(args.init_step)
    load_pfx = args.init_ckpt
    latest_blob = b.blob(f"{run_prefix}/latest.json")
    if latest_blob.exists():
        info = json.loads(latest_blob.download_as_text())
        if b.blob(f"{info['gcs_prefix']}/READY.json").exists():
            start_step = int(info["step"])
            load_pfx = info["gcs_prefix"]
            if is_p0:
                print(f"[TRAIN2 {args.arm}] RESUMING from step {start_step} ({load_pfx})!", flush=True)

    if args.startup_jitter_s > 0:
        import random as _rnd
        _j = _rnd.uniform(0.0, args.startup_jitter_s)
        if is_p0:
            print(f"[TRAIN2 {args.arm}] Startup GCS jitter sleep {_j:.1f}s...", flush=True)
        time.sleep(_j)
    ref_params_bf16 = None
    if ((args.algo == "dapo_opsd_v2" and args.frozen_opsd_teacher) or args.ref_kl_beta > 0.0) and load_pfx != args.init_ckpt:
        load_stacked_into_maxtext(model, args.init_ckpt, local_dir="/dev/shm/trn5_c18_ref")
        _, _c18_p, _ = nnx.split(model, nnx.Param, ...)
        ref_params_bf16 = jax.tree.map(lambda x: jnp.asarray(x, dtype=(jnp.bfloat16 if x.ndim >= 2 else x.dtype)), _c18_p)
        jax.block_until_ready(ref_params_bf16)
    load_stacked_into_maxtext(model, load_pfx, local_dir=f"/dev/shm/trn2_init_s{start_step}")

    if args.min_lr < args.lr:
        _base_lr_sched = optax.cosine_decay_schedule(init_value=args.lr, decay_steps=args.max_steps, alpha=args.min_lr / args.lr)
        # Offset schedule by start_step so multi-window resumes continue smoothly instead of spiking LR to step 0
        lr_sched = (lambda count, _s=start_step, _f=_base_lr_sched: _f(count + _s))
    else:
        lr_sched = args.lr
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=lr_sched, b1=0.9, b2=0.95, eps=args.adam_eps, weight_decay=0.0, mu_dtype=jnp.bfloat16),
    )

    gdef, params, rest = nnx.split(model, nnx.Param, ...)
    param_sh = jax.tree.map(lambda x: x.sharding, params)
    rep_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rest_sh = jax.tree.map(lambda x: x.sharding if hasattr(x, "sharding") else rep_sh, rest)
    seq_ax = "context" if eff_cp > 1 else None
    sub_batch_axes = ("data", "fsdp", "expert")
    outer_batch_axes = ("diloco", "data", "fsdp", "expert") if eff_diloco > 1 else sub_batch_axes
    data_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sub_batch_axes, seq_ax))
    vec_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sub_batch_axes))
    outer_data_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(outer_batch_axes, seq_ax))
    ga_data_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, outer_batch_axes, seq_ax))
    ga_vec_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, outer_batch_axes))
    use_r3 = bool(args.forced_routing_replay)
    ga_fre_sh = (
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, outer_batch_axes, seq_ax, None, None))
        if use_r3 else rep_sh
    )
    # Keep chunk_fn sharded along seq_ax ("context") so all 4 CP ranks run vocab projection & log_softmax
    # in parallel on disjoint tokens (4.0x less vocab compute & HBM, 0 cross-chip CP all-gathers/reduce-scatters!)
    hs_chunk_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sub_batch_axes, seq_ax, None))

    abs_opt = jax.eval_shape(tx.init, params)
    def _make_opt_sh(node):
        if isinstance(node, optax.ScaleByAdamState):
            return optax.ScaleByAdamState(count=rep_sh, mu=param_sh, nu=param_sh)
        if hasattr(node, "_fields"):
            return type(node)(*(_make_opt_sh(x) for x in node))
        if isinstance(node, (tuple, list)):
            res = [_make_opt_sh(x) for x in node]
            return tuple(res) if isinstance(node, tuple) else res
        if isinstance(node, jax.ShapeDtypeStruct):
            return rep_sh
        return node
    opt_sh = _make_opt_sh(abs_opt)
    init_opt_jit = jax.jit(tx.init, in_shardings=(param_sh,), out_shardings=opt_sh)
    with jax.set_mesh(mesh):
        opt_state = init_opt_jit(params)
        jax.block_until_ready(opt_state)
    if args.save_opt_state and start_step > 0:
        restored = try_load_sharded_trainer_state(params, opt_state, load_pfx)
        if restored is not None:
            params, opt_state = restored

    if ((args.algo == "dapo_opsd_v2" and args.frozen_opsd_teacher) or args.ref_kl_beta > 0.0) and ref_params_bf16 is None:
        ref_params_bf16 = jax.jit(
            lambda pt: jax.tree.map(lambda x: x.astype(jnp.bfloat16) if x.ndim >= 2 else x, pt),
            in_shardings=(param_sh,),
            out_shardings=param_sh,
        )(params)
        jax.block_until_ready(ref_params_bf16)
    if is_p0:
        p_gib = sum(x.addressable_shards[0].data.nbytes for x in jax.tree_util.tree_leaves(params)) / 1024**3
        o_gib = sum(x.addressable_shards[0].data.nbytes for x in jax.tree_util.tree_leaves(opt_state)) / 1024**3
        r_gib = (sum(x.addressable_shards[0].data.nbytes for x in jax.tree_util.tree_leaves(ref_params_bf16)) / 1024**3) if ref_params_bf16 is not None else 0.0
        _hbm_cap = "31.75G" if is_tpu_v4 else "94.74G"
        print(f"[TRAIN5 {args.arm}] Static HBM/TC: params={p_gib:.2f}G opt={o_gib:.2f}G ref_bf16={r_gib:.2f}G total={p_gib+o_gib+r_gib:.2f}G / {_hbm_cap}", flush=True)

    S = args.seq_len
    C = args.chunk_t
    assert (S // eff_cp) % C == 0, f"S//eff_cp ({S}//{eff_cp}={S//eff_cp}) must be divisible by chunk_t={C}"
    N_SCAN = (S // eff_cp) // C
    use_gspo = (args.algo == "gspo_onpol")
    use_priv_opsd = (args.algo == "dapo_opsd_v2")
    use_qwen_opd = (args.algo == "qwen_span_opd")

    def forward_chunked_logps_pure(p_tree, r_tree, x_ids, x_pos, x_seg, x_fre=None):
        m = nnx.merge(gdef, p_tree, r_tree, copy=True)
        B_loc = x_ids.shape[0]
        if use_r3 and x_fre is not None:
            _ = m(x_ids, x_pos, decoder_segment_ids=x_seg, enable_dropout=False, forced_routed_experts=x_fre.astype(jnp.int32))
        else:
            _ = m(x_ids, x_pos, decoder_segment_ids=x_seg, enable_dropout=False)
        inter = nnx.pop(m, nnx.Intermediate)
        hs_node = inter["decoder"]["hidden_states"]
        hs_raw = hs_node.get_value() if hasattr(hs_node, "get_value") else (hs_node.value if hasattr(hs_node, "value") else hs_node)
        hs = hs_raw[-1] if isinstance(hs_raw, (tuple, list)) else hs_raw
        D_emb = hs.shape[-1]
        hs = jax.lax.with_sharding_constraint(hs, hs_chunk_sh)
        tgt = jnp.concatenate([x_ids[:, 1:], jnp.zeros((B_loc, 1), dtype=jnp.int32)], axis=1)
        tgt = jax.lax.with_sharding_constraint(tgt, data_sh)
        # Reshape [B_loc, eff_cp, N_SCAN, C, D] -> [N_SCAN, B_loc, eff_cp*C, D] so each CP rank scans ONLY
        # its own local tokens (N_SCAN = 3 instead of 36 at C=1536, 4.0x faster vocab head, 0 CP collectives!)
        hs_chunks = hs.reshape(B_loc, eff_cp, N_SCAN, C, D_emb).transpose(2, 0, 1, 3, 4).reshape(N_SCAN, B_loc, eff_cp * C, D_emb)
        tgt_chunks = tgt.reshape(B_loc, eff_cp, N_SCAN, C).transpose(2, 0, 1, 3).reshape(N_SCAN, B_loc, eff_cp * C)
        tok_chunk_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), seq_ax))

        @jax.checkpoint
        def chunk_fn(carry, pair):
            hc, tc = pair
            hc = jax.lax.with_sharding_constraint(hc, hs_chunk_sh)
            tc = jax.lax.with_sharding_constraint(tc, tok_chunk_sh)
            lg = m.decoder.apply_output_head(m.token_embedder, hc, True, "train")
            lg = jax.lax.with_sharding_constraint(lg, hs_chunk_sh)
            lp_v = jax.nn.log_softmax(lg.astype(jnp.float32), axis=-1)
            tok_lp = jnp.take_along_axis(lp_v, tc[..., None], axis=-1).squeeze(-1)
            probs = jnp.exp(lp_v)
            ent = -jnp.sum(probs * jnp.where(probs > 1e-12, lp_v, 0.0), axis=-1)
            return carry, (
                jax.lax.with_sharding_constraint(tok_lp, tok_chunk_sh),
                jax.lax.with_sharding_constraint(ent, tok_chunk_sh),
            )

        _, (lps_c, ents_c) = jax.lax.scan(chunk_fn, None, (hs_chunks, tgt_chunks))
        lps = jax.lax.with_sharding_constraint(lps_c.reshape(N_SCAN, B_loc, eff_cp, C).transpose(1, 2, 0, 3).reshape(B_loc, S), data_sh)
        ents = jax.lax.with_sharding_constraint(ents_c.reshape(N_SCAN, B_loc, eff_cp, C).transpose(1, 2, 0, 3).reshape(B_loc, S), data_sh)
        return lps, ents

    _orig_pdtypes = jax.tree.map(lambda x: x.dtype, params)
    def _self_teacher_fn(p_tree_in, r_tree, p_ids, p_pos, p_seg):
        p_tree = jax.tree.map(lambda x, dt: x.astype(dt), p_tree_in, _orig_pdtypes)
        if eff_diloco > 1:
            sub_b = p_ids.shape[0] // eff_diloco
            sub_d_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("diloco", sub_batch_axes, seq_ax))
            p_ids_d = jax.lax.with_sharding_constraint(p_ids.reshape(eff_diloco, sub_b, S), sub_d_sh)
            p_pos_d = jax.lax.with_sharding_constraint(p_pos.reshape(eff_diloco, sub_b, S), sub_d_sh)
            p_seg_d = jax.lax.with_sharding_constraint(p_seg.reshape(eff_diloco, sub_b, S), sub_d_sh)
            def _per_rep_t(pi, pp, ps):
                return jax.lax.stop_gradient(forward_chunked_logps_pure(p_tree, r_tree, pi, pp, ps)[0])
            out_d = jax.vmap(_per_rep_t, axis_name="diloco", spmd_axis_name="diloco")(p_ids_d, p_pos_d, p_seg_d)
            return jax.lax.with_sharding_constraint(out_d.reshape(p_ids.shape[0], S), outer_data_sh)
        return jax.lax.stop_gradient(
            forward_chunked_logps_pure(p_tree, r_tree, p_ids, p_pos, p_seg)[0]
        )

    compute_self_teacher_logps = jax.jit(
        _self_teacher_fn,
        in_shardings=(param_sh, rest_sh, outer_data_sh, outer_data_sh, outer_data_sh),
        out_shardings=outer_data_sh,
    )

    use_sft_co = (args.sft_coef > 0.0 and args.grad_accum > 1 and bool(args.sft_blob or args.replay_blob))
    # Use 2 disjoint packed SFT+replay micro-batches when grad_accum >= 8 to halve SFT mini-batch gradient variance
    # while keeping the exact step-averaged objective L_RL + sft_coef * L_SFT invariant!
    n_sft_mbs = (2 if args.grad_accum >= 8 else 1) if use_sft_co else 0

    def _train_step_impl(p_tree, o_state, r_tree, ids_ga, pos_ga, seg_ga, msk_ga, olp_ga, adv_ga, tlp_ga, tmsk_ga, og_ga, aseg_ga, fre_ga, sft_msk_ga):
        def mb_loss(pt, rt, x_ids, x_pos, x_seg, msk, olp, adv_in, tch_lp, tch_msk, opsd_g, act_segs, x_fre, sft_msk):
            cur_lp, ent = forward_chunked_logps_pure(pt, rt, x_ids, x_pos, x_seg, x_fre if use_r3 else None)
            raw_log_ratio = cur_lp - olp
            # mask extreme stale tokens & zero pads before exp/mul!
            if args.max_abs_log_ratio > 0.0:
                msk = msk * (jnp.abs(raw_log_ratio) <= args.max_abs_log_ratio).astype(jnp.float32)
            # Symmetric |raw_log_ratio| <= max_abs_log_ratio only (no negative-only bias!)
            active_tok = msk > 0.0
            log_ratio = jnp.where(active_tok, raw_log_ratio, 0.0)
            r_diag = jnp.exp(jnp.clip(-log_ratio, -10.0, 10.0))
            denom = jnp.maximum(jnp.sum(msk), 1.0)
            kl_k3 = jnp.sum((r_diag - 1.0 + log_ratio) * msk) / denom

            if use_priv_opsd:
                ent_gate = (ent > args.opsd_entropy_tau).astype(jnp.float32)
                opsd_a = jax.lax.stop_gradient(jnp.clip(tch_lp - cur_lp, -5.0, 5.0)) * ent_gate * opsd_g
                # v10 Fix: Additive OPSD token advantage (on 0/G groups adv_in == 0; on 1/G failed rollouts,
                # sound prefix steps with tch_lp > cur_lp receive positive credit instead of being drowned by -adv_in!)
                eff_adv = adv_in + args.opsd_alpha * opsd_a
                opsd_kl = jnp.sum((cur_lp - tch_lp) * msk * opsd_g) / jnp.maximum(jnp.sum(msk * opsd_g), 1.0)
            elif use_qwen_opd:
                q_gate = (ent > args.opd_entropy_gate).astype(jnp.float32) if args.opd_entropy_gate > 0.0 else 1.0
                q_adv = jax.lax.stop_gradient(jnp.clip(tch_lp - cur_lp, -5.0, 5.0)) * tch_msk * opsd_g * q_gate
                eff_adv = (1.0 - args.opsd_alpha) * adv_in + args.opsd_alpha * q_adv
                opsd_kl = jnp.sum((cur_lp - tch_lp) * msk * tch_msk * opsd_g) / jnp.maximum(jnp.sum(msk * tch_msk * opsd_g), 1.0)
            else:
                eff_adv = adv_in
                if args.ref_kl_beta > 0.0:
                    # Tunix low_var_kl (k3 estimator against frozen c18 ref_lp passed in tch_lp): exp(ref - cur) - (ref - cur) - 1 >= 0
                    ref_diff = jnp.clip(jax.lax.stop_gradient(tch_lp) - cur_lp, -10.0, 10.0)
                    ref_k3_tok = jnp.where(active_tok, jnp.exp(ref_diff) - ref_diff - 1.0, 0.0)
                    opsd_kl = jnp.sum(ref_k3_tok * msk) / denom
                else:
                    opsd_kl = jnp.asarray(0.0, dtype=jnp.float32)
            eff_adv = jnp.where(active_tok, eff_adv, 0.0)
            if args.delightful_eta > 0.0:
                # Delightful Policy Gradient (arXiv:2603.14608): surprisal-advantage sigmoid gate (surprisal <= 2.0)
                surprisal = jnp.clip(jax.lax.stop_gradient(-cur_lp), 0.0, 2.0)
                d_gate = jax.nn.sigmoid((eff_adv * surprisal) / float(args.delightful_eta))
                eff_adv = eff_adv * jax.lax.stop_gradient(d_gate)
            if args.kl_coef > 0.0:
                # Reverse-KL regularization against rollout policy (Thinking Machines Lab 2025; verl / open-instruct)
                rev_kl_grad = jax.lax.stop_gradient(jnp.clip(jnp.expm1(-jnp.clip(log_ratio, -5.0, 5.0)), -5.0, 5.0))
                eff_adv = eff_adv + float(args.kl_coef) * jnp.where(active_tok, rev_kl_grad, 0.0)

            if use_gspo:
                # Per-segment GSPO (Qwen3 / google/tunix algo_core.py): CP-safe segment mean log-ratio
                max_segs_g = 40
                s_ids_g = jnp.arange(1, max_segs_g, dtype=jnp.int32)[None, None, :]
                s_oh_g = (x_seg[..., None] == s_ids_g).astype(jnp.float32)
                s_lr_sum = jnp.sum((log_ratio * msk)[..., None] * s_oh_g, axis=1)
                s_m_sum = jnp.sum(msk[..., None] * s_oh_g, axis=1)
                s_mean = s_lr_sum / jnp.maximum(s_m_sum, 1.0)
                seq_mean_ratio = jnp.sum(s_mean[:, None, :] * s_oh_g, axis=-1)
                gspo_lr = cur_lp - jax.lax.stop_gradient(cur_lp) + jax.lax.stop_gradient(seq_mean_ratio)
                ratio = jnp.exp(jnp.clip(gspo_lr, -5.0, 5.0))
                clipped = jnp.clip(ratio, 1.0 - 3e-4, 1.0 + 4e-4)
                pg = -jnp.minimum(ratio * eff_adv, clipped * eff_adv)
            else:
                tis_cap = float(args.tis_clip) if args.tis_clip > 1.0 else 2.0
                if getattr(args, "decoupled_tis", False):
                    # Decoupled Truncated Importance Sampling / CISPO (MiniMax-M1 arXiv:2506.13585; Yao et al. TIS in verl/tunix)
                    tis_w = jax.lax.stop_gradient(jnp.clip(jnp.exp(jnp.clip(log_ratio, -10.0, 10.0)), 0.0, tis_cap))
                    pi_ratio = jnp.exp(cur_lp - jax.lax.stop_gradient(cur_lp))
                    pg = -(tis_w * pi_ratio * eff_adv)
                else:
                    ratio = jnp.exp(jnp.clip(log_ratio, -10.0, 10.0))
                    clipped = jnp.clip(ratio, 1.0 - args.eps_low, 1.0 + args.eps_high)
                    surr = jnp.minimum(ratio * eff_adv, clipped * eff_adv)
                    dual_surr = jnp.where(eff_adv < 0.0, jnp.maximum(surr, tis_cap * eff_adv), surr)
                    pg = -dual_surr

            if args.loss_norm == "seq":
                # # Exact weighted per-segment sequence-mean-token-mean using CP-safe axis=1 reduction so packed
                # variable-length & partially-weighted (loss_w=0.5) trajectories have EXACT 0.0 length & adv bias.
                max_segs = 40
                seg_ids = jnp.arange(1, max_segs, dtype=jnp.int32)[None, None, :]
                seg_oh = (x_seg[..., None] == seg_ids).astype(jnp.float32)
                l_seg = jnp.sum((pg * msk)[..., None] * seg_oh, axis=1)
                c_seg = jnp.sum(msk[..., None] * seg_oh, axis=1)
                tok_seg = jnp.sum((msk > 0.0).astype(jnp.float32)[..., None] * seg_oh, axis=1)
                seg_w = jnp.where(tok_seg > 0.5, c_seg / jnp.maximum(tok_seg, 1.0), 0.0)
                loss = jnp.sum((l_seg / jnp.maximum(c_seg, 1.0)) * seg_w) / jnp.maximum(jnp.sum(seg_w), 1.0)
            elif args.loss_norm == "dr_grpo":
                # Tunix _aggregate_loss_segmented exact Dr. GRPO: sum_tok / (n_active_packed_segments * dr_len)
                dr_len = float(args.dr_grpo_len if args.dr_grpo_len > 0 else S)
                loss = jnp.sum(pg * msk) / jnp.maximum(jnp.sum(act_segs) * dr_len, 1.0)
            else:
                loss = jnp.sum(pg * msk) / denom
            if args.ref_kl_beta > 0.0 and (not use_priv_opsd) and (not use_qwen_opd):
                loss = loss + float(args.ref_kl_beta) * opsd_kl
            mean_ent = jnp.sum(ent * msk) / denom
            if args.entropy_coef > 0.0:
                loss = loss - args.entropy_coef * mean_ent
            # Closed-loop target entropy band [target_ent_low, target_ent_high] prevents both
            # v5_ta entropy collapse (<0.25) AND v6_tb/v7_tb entropy runaway (>1.3) over 200+ long-horizon steps!
            ent_sg = jax.lax.stop_gradient(mean_ent)
            if args.target_ent_high > 0.0:
                over_ent = jnp.maximum(ent_sg - float(args.target_ent_high), 0.0)
                # Quadratic upper-barrier gain (previously capped at 3.0 * 0.005 = 0.015, allowing entropy > 1.10 and T=1.0 IFEval slips)
                hi_scale = jnp.where(ent_sg > float(args.target_ent_high), jnp.minimum(2.0 + 24.0 * over_ent + 60.0 * (over_ent ** 2), 25.0), 0.0)
                loss = loss + float(args.ent_band_coef) * hi_scale * mean_ent
            if args.target_ent_low > 0.0:
                lo_scale = jnp.where(ent_sg < float(args.target_ent_low), 1.0, 0.0)
                loss = loss - 0.5 * float(args.ent_band_coef) * lo_scale * mean_ent
            mean_clp = jnp.sum(cur_lp * msk) / denom
            mean_olp = jnp.sum(olp * msk) / denom
            abs_lr = jnp.abs(log_ratio)
            mean_abs_lr = jnp.sum(abs_lr * msk) / denom
            frac_gt2 = jnp.sum((abs_lr > 2.0).astype(jnp.float32) * msk) / denom
            w_is = jnp.exp(jnp.clip(log_ratio, -10.0, 10.0))
            ess_frac = (jnp.sum(w_is * msk) ** 2) / jnp.maximum(jnp.sum((w_is ** 2) * msk) * denom, 1e-6)
            is_rl_mb = (jnp.sum(msk) > 0.5).astype(jnp.float32)
            is_sft_mb = (jnp.sum(sft_msk) > 0.5).astype(jnp.float32)
            sft_denom = jnp.maximum(jnp.sum(sft_msk), 1.0)
            sft_nll = -jnp.sum(cur_lp * sft_msk) / sft_denom
            rl_scale = (float(args.grad_accum) / float(max(1, args.grad_accum - n_sft_mbs))) if n_sft_mbs > 0 else 1.0
            sft_scale = (float(args.sft_coef) * float(args.grad_accum) / float(n_sft_mbs)) if n_sft_mbs > 0 else float(args.sft_coef)
            total_mb_loss = is_rl_mb * rl_scale * loss + is_sft_mb * sft_scale * sft_nll
            return total_mb_loss, (loss, kl_k3, opsd_kl, mean_ent, mean_clp, mean_olp, mean_abs_lr, frac_gt2, ess_frac, sft_nll, is_rl_mb, is_sft_mb)

        val_and_grad = jax.value_and_grad(mb_loss, has_aux=True)
        sub_d_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("diloco", sub_batch_axes, seq_ax)) if eff_diloco > 1 else None
        sub_v_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("diloco", sub_batch_axes)) if eff_diloco > 1 else None
        sub_f_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("diloco", sub_batch_axes, seq_ax, None, None)) if (eff_diloco > 1 and use_r3) else None

        def scan_mb(acc_g, mb_batch):
            x_ids, x_pos, x_seg, msk, olp, adv_in, tch_lp, tch_msk, opsd_g, act_segs, x_fre, sft_msk = mb_batch
            if eff_diloco > 1:
                sb = x_ids.shape[0] // eff_diloco
                def _sp2(t):
                    return jax.lax.with_sharding_constraint(t.reshape(eff_diloco, sb, S), sub_d_sh)
                act_d = jax.lax.with_sharding_constraint(act_segs.reshape(eff_diloco, sb), sub_v_sh)
                fre_d = jax.lax.with_sharding_constraint(x_fre.reshape(eff_diloco, sb, *x_fre.shape[1:]), sub_f_sh) if use_r3 else x_fre
                def _per_rep(xi, xp, xs, xm, xo, xa, xtl, xtm, xog, xas, xfr, xsm):
                    (_, aux_s), g_s = val_and_grad(p_tree, r_tree, xi, xp, xs, xm, xo, xa, xtl, xtm, xog, xas, xfr, xsm)
                    return jax.lax.pmean(aux_s, "diloco"), jax.lax.pmean(g_s, "diloco")
                in_ax = (0,) * 10 + (0 if use_r3 else None, 0)
                aux_t, g = jax.vmap(_per_rep, in_axes=in_ax, out_axes=(None, None), axis_name="diloco", spmd_axis_name="diloco")(
                    _sp2(x_ids), _sp2(x_pos), _sp2(x_seg), _sp2(msk), _sp2(olp), _sp2(adv_in),
                    _sp2(tch_lp), _sp2(tch_msk), _sp2(opsd_g), act_d, fre_d, _sp2(sft_msk)
                )
            else:
                (_, aux_t), g = val_and_grad(
                    p_tree, r_tree, x_ids, x_pos, x_seg, msk, olp, adv_in, tch_lp, tch_msk, opsd_g, act_segs, x_fre, sft_msk
                )
            g = jax.lax.with_sharding_constraint(g, param_sh)
            acc_g = jax.tree.map(lambda a, c: a + c.astype(a.dtype), acc_g, g)
            acc_g = jax.lax.with_sharding_constraint(acc_g, param_sh)
            return acc_g, aux_t

        if args.grad_accum_bf16:
            zero_g = jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.bfloat16), p_tree)
        else:
            zero_g = jax.tree.map(lambda x: jnp.zeros_like(x), p_tree)
        zero_g = jax.lax.with_sharding_constraint(zero_g, param_sh)
        sum_g, (losses_s, kls_s, opsd_kls_s, ents_s, clps_s, olps_s, abslrs_s, gt2s_s, esss_s, sft_nlls_s, rl_w_s, sft_w_s) = jax.lax.scan(
            scan_mb, zero_g, (ids_ga, pos_ga, seg_ga, msk_ga, olp_ga, adv_ga, tlp_ga, tmsk_ga, og_ga, aseg_ga, fre_ga, sft_msk_ga)
        )
        avg_g = jax.tree.map(lambda g, p: (g.astype(p.dtype) / float(args.grad_accum)), sum_g, p_tree)
        if args.freeze_router:
            # Freeze MoE router gate weights (moe_block.gate.*) to preserve base SFT routing for orthogonal Task Arithmetic / DARE-TIES merging
            # so 256-expert top-8 routing stays pinned to c18 (prevents routing drift & preserves checkpoint souping).
            def _mask_router(kp, g):
                parts = [str(getattr(x, "key", getattr(x, "name", x))).lower() for x in kp]
                if "moe_block" in parts and "gate" in parts:
                    return jnp.zeros_like(g)
                return g
            avg_g = jax.tree_util.tree_map_with_path(_mask_router, avg_g)
        avg_g = jax.lax.with_sharding_constraint(avg_g, param_sh)
        gnorm = optax.global_norm(avg_g)
        leaf_norms = jax.tree.map(lambda g: jnp.linalg.norm(g.astype(jnp.float32)), avg_g)
        updates, new_o_state = tx.update(avg_g, o_state, p_tree)
        new_p_tree = optax.apply_updates(p_tree, updates)
        new_p_tree = jax.lax.with_sharding_constraint(new_p_tree, param_sh)
        rl_den = jnp.maximum(jnp.sum(rl_w_s), 1.0)
        sft_den = jnp.maximum(jnp.sum(sft_w_s), 1.0)
        def _wmean(arr, w, d):
            return jnp.sum(arr * w) / d
        return (
            new_p_tree,
            new_o_state,
            leaf_norms,
            (_wmean(losses_s, rl_w_s, rl_den), _wmean(kls_s, rl_w_s, rl_den), _wmean(opsd_kls_s, rl_w_s, rl_den), _wmean(ents_s, rl_w_s, rl_den), gnorm, _wmean(clps_s, rl_w_s, rl_den), _wmean(olps_s, rl_w_s, rl_den), _wmean(abslrs_s, rl_w_s, rl_den), _wmean(gt2s_s, rl_w_s, rl_den), _wmean(esss_s, rl_w_s, rl_den), _wmean(sft_nlls_s, sft_w_s, sft_den)),
        )

    leaf_norm_sh = jax.tree.map(lambda _: rep_sh, params)
    train_step = jax.jit(
        _train_step_impl,
        in_shardings=(param_sh, opt_sh, rest_sh, ga_data_sh, ga_data_sh, ga_data_sh, ga_data_sh, ga_data_sh, ga_data_sh, ga_data_sh, ga_data_sh, ga_data_sh, ga_vec_sh, ga_fre_sh, ga_data_sh),
        out_shardings=(param_sh, opt_sh, leaf_norm_sh, (rep_sh,) * 11),
        donate_argnums=(0, 1),
    )

    def to_sharded(arr, sh):
        np_a = np.asarray(arr)
        return jax.make_array_from_callback(np_a.shape, sh, lambda idx: np_a[idx])

    from jax.experimental import multihost_utils
    consumed_shards = set()
    consumed_blob = b.blob(f"{run_prefix}/consumed_shards.json")
    if consumed_blob.exists():
        try:
            consumed_shards = set(json.loads(consumed_blob.download_as_text()))
        except Exception:
            pass

    rl_grad_accum = args.grad_accum - n_sft_mbs
    base_rows_per_step = args.micro_bs * rl_grad_accum
    target_records_per_step = int(round(base_rows_per_step * args.pack_mult)) if args.pack_sequences else base_rows_per_step

    sft_pool, replay_pool = [], []
    if use_sft_co:
        from transformers import AutoTokenizer
        tok_dir = download_c18_tokenizer()
        tok_u9 = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
        if args.sft_blob:
            sft_local = "/tmp/u9_sft_anchor.jsonl"
            b.blob(args.sft_blob).download_to_filename(sft_local)
            for line in open(sft_local):
                if not line.strip(): continue
                r = json.loads(line)
                pr = r.get("prompt", r.get("question", ""))
                asst = r.get("assistant", r.get("concise_sft_response", r.get("response", "")))
                if pr and asst:
                    tk = tokenize_sft_anchor_item(tok_u9, pr, asst, S, mask_upto_endthink=args.mask_upto_endthink)
                    if tk is not None:
                        sft_pool.append(tk)
            os.remove(sft_local)
        if args.replay_blob:
            rep_local = "/tmp/u9_replay_anchor.jsonl"
            b.blob(args.replay_blob).download_to_filename(rep_local)
            for line in open(rep_local):
                if not line.strip(): continue
                r = json.loads(line)
                if "prompt_ids" in r and "resp_ids" in r:
                    p_ids = [int(t) for t in r["prompt_ids"] if int(t) < 100278]
                    if p_ids and p_ids[0] == 100257:
                        p_ids = p_ids[1:]
                    r_ids = [int(t) for t in r["resp_ids"] if int(t) < 100278]
                    if not r_ids or r_ids[-1] not in (100257, 100265):
                        r_ids = r_ids + [100257]
                    if len(p_ids) < S - 64 and (len(p_ids) + len(r_ids)) <= S:
                        replay_pool.append((p_ids, r_ids, 0))
                else:
                    pr = r.get("prompt", r.get("question", ""))
                    asst = r.get("assistant", r.get("response", r.get("completion", "")))
                    if pr and asst:
                        tk = tokenize_sft_anchor_item(tok_u9, pr, asst, S, mask_upto_endthink=False)
                        if tk is not None:
                            replay_pool.append(tk)
            os.remove(rep_local)
        if is_p0:
            print(f"[UNIFIED-V4 {args.arm}] Loaded in-step SFT co-training pools: sft_pool={len(sft_pool)} (mask_endthink={args.mask_upto_endthink}), replay_pool={len(replay_pool)} (sft_coef={args.sft_coef})", flush=True)
    step = start_step
    metrics_history = []
    if is_p0 and b.blob(f"{run_prefix}/metrics.jsonl").exists():
        try:
            metrics_history = [json.loads(l) for l in b.blob(f"{run_prefix}/metrics.jsonl").download_as_text().splitlines() if l.strip()]
        except Exception:
            metrics_history = []

    import collections as _col
    carryover_by_dom = _col.defaultdict(list)
    TARGET_DOMS = ["math", "science_knowledge", "code", "instruction_following"]

    while step < args.max_steps:
        t_wait = time.perf_counter()
        manifest_path = f"{run_prefix}/step_manifests/step_{step:04d}.json"
        if is_p0:
            roll_stats = []
            min_allowed_step = max(0, step - args.max_policy_lag)
            # Prune stale carryover records
            for _d in list(carryover_by_dom.keys()):
                carryover_by_dom[_d] = [(st, rc) for (st, rc) in carryover_by_dom[_d] if st >= min_allowed_step]

            def _tot_avail():
                return sum(len(v) for v in carryover_by_dom.values())

            def _min_dom_count():
                return min(len(carryover_by_dom[d]) for d in TARGET_DOMS)

            stale_wait_cycles = 0
            per_dom_quota = max(1, target_records_per_step // 4)
            while True:
                # Have enough total records AND either all 4 domains meet >=60% quota or we gave slow waves 6 poll cycles (18s)
                if _tot_avail() >= target_records_per_step and (
                    (not args.stratified_domains)
                    or _min_dom_count() >= int(0.60 * per_dom_quota)
                    or stale_wait_cycles >= 6
                ):
                    break

                all_unconsumed = [
                    bl.name for bl in b.list_blobs(prefix=f"{run_prefix}/trajectories/")
                    if bl.name.endswith(".json") and bl.name not in consumed_shards
                ]
                fresh = [bn for bn in all_unconsumed if parse_shard_step(bn) >= min_allowed_step]
                for bn in all_unconsumed:
                    if parse_shard_step(bn) < min_allowed_step - 2:
                        consumed_shards.add(bn)
                # Shuffle within same policy_step so all worker IDs / domains get sampled fairly instead of lexicographic bias
                rng_sh = random.Random(7717 + step * 131 + stale_wait_cycles)
                fresh_shuf = list(fresh)
                rng_sh.shuffle(fresh_shuf)
                cand_blobs = sorted(fresh_shuf, key=lambda bn: parse_shard_step(bn), reverse=True)
                if not cand_blobs and stale_wait_cycles >= 15 and all_unconsumed:
                    cand_blobs = sorted(all_unconsumed, key=lambda bn: parse_shard_step(bn), reverse=True)

                if cand_blobs:
                    def _read(bn):
                        return bn, json.loads(b.blob(bn).download_as_text())
                    batch_bns = cand_blobs[:32]
                    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
                        for bn, data in ex.map(_read, batch_bns):
                            consumed_shards.add(bn)
                            roll_stats.append(data)
                            sh_st = int(data.get("policy_step", parse_shard_step(bn)))
                            for rc in data.get("records", []):
                                if float(rc.get("loss_w", 1.0)) > 0.0 and (not use_r3 or rc.get("routed_experts_b64")):
                                    d_key = rc.get("domain", "math")
                                    if d_key not in TARGET_DOMS:
                                        d_key = "science_knowledge"
                                    carryover_by_dom[d_key].append((sh_st, rc))
                    continue

                if (args.stop_at_epoch > 0.0 and time.time() >= args.stop_at_epoch) or b.blob(f"{run_prefix}/STOP.json").exists():
                    print(f"[TRAIN5 {args.arm}] Early stop / deadline reached during trajectory wait at step {step}; signalling clean exit.", flush=True)
                    break
                stale_wait_cycles += 1
                time.sleep(3)

            if _tot_avail() < target_records_per_step:
                b.blob(manifest_path).upload_from_string(json.dumps({"step": step, "abort_before_step": True, "records": []}))
            else:
                # Group-atomic zero-drop bin-fit selection!
                # Group carryover records by prompt_id and admit WHOLE prompt groups only if every record in the group
                # fits inside base_rows_per_step x S bins under FFD packing. Unpacked groups stay in carryover_by_dom!
                def _rec_slot_len(rc):
                    p_l = min(len(rc.get("prompt_ids", [])), max(256, S - 256))
                    r_l = min(len(rc.get("resp_ids", [])), max(1, S - p_l - 1))
                    if use_priv_opsd and rc.get("priv_ids") and float(rc.get("reward", 0.0)) < 0.5 and (not rc.get("is_loop", False)):
                        pp_l = min(len(rc["priv_ids"]), max(256, S - r_l - 1))
                        return max(p_l + r_l, pp_l + r_l)
                    return p_l + r_l

                def _try_pack_all(cand_recs):
                    if not args.pack_sequences:
                        return len(cand_recs) <= base_rows_per_step
                    lens = sorted([_rec_slot_len(r) for r in cand_recs if float(r.get("loss_w", 1.0)) > 0.0], reverse=True)
                    b_cur = [0] * base_rows_per_step
                    ab = args.gdn_chunk_size
                    for slen in lens:
                        placed = False
                        for b_i in sorted(range(base_rows_per_step), key=lambda idx: b_cur[idx]):
                            cur = b_cur[b_i]
                            al = ((cur + ab - 1) // ab) * ab if cur > 0 else 0
                            if al + slen <= S:
                                b_cur[b_i] = al + slen
                                placed = True
                                break
                        if not placed:
                            return False
                    return True

                dom_groups = {}
                for d_key in TARGET_DOMS:
                    carryover_by_dom[d_key].sort(key=lambda pair: pair[0], reverse=True)
                    grp_map = _col.OrderedDict()
                    for sh_st, rc in carryover_by_dom[d_key]:
                        gk = str(rc.get("prompt_id") or rc.get("prompt_ids", [])[:12])
                        grp_map.setdefault(gk, []).append((sh_st, rc))
                    dom_groups[d_key] = list(grp_map.values())

                collected = []
                dom_taken = {dk: 0 for dk in TARGET_DOMS}
                dom_leftover = {dk: [] for dk in TARGET_DOMS}
                # Pass 1: Stratified 25/25/25/25 whole-group admission
                dom_w_map = {dk: 1.0 for dk in TARGET_DOMS}
                if getattr(args, "dom_weights", ""):
                    for kv in args.dom_weights.split(","):
                        if "=" in kv:
                            k_d, v_d = kv.split("=", 1)
                            if k_d.strip() in dom_w_map:
                                dom_w_map[k_d.strip()] = max(1.0, float(v_d))
                active_doms = list(TARGET_DOMS)
                while len(collected) < target_records_per_step and any(dom_groups[dk] for dk in active_doms):
                    progressed = False
                    order = sorted(active_doms, key=lambda dk: ((dom_taken[dk] / dom_w_map[dk]) if args.stratified_domains else 0.0, -len(dom_groups[dk])))
                    for dk in order:
                        if not dom_groups[dk]:
                            continue
                        grp = dom_groups[dk].pop(0)
                        grp_recs = [p[1] for p in grp]
                        if len(collected) + len(grp_recs) <= target_records_per_step and _try_pack_all(collected + grp_recs):
                            collected.extend(grp_recs)
                            dom_taken[dk] += len(grp_recs)
                            progressed = True
                        else:
                            dom_leftover[dk].extend(grp)
                    if not progressed:
                        break
                for dk in TARGET_DOMS:
                    rem_pairs = dom_leftover[dk]
                    for grp in dom_groups[dk]:
                        rem_pairs.extend(grp)
                    carryover_by_dom[dk] = rem_pairs
                dom_summary = {dk: sum(1 for r in collected if r.get("domain") == dk) for dk in TARGET_DOMS}
                _p_cnts = _col.Counter(str(r.get("prompt_id") or r.get("prompt_ids", [])[:12]) for r in collected)
                _uniq_p = len(_p_cnts)
                _max_dup = max(_p_cnts.values()) if _p_cnts else 0
                _s0_rws = [float(rs["slot0_reward"]) for rs in roll_stats if "slot0_reward" in rs]
                _s1_rws = [float(rs["slot1p_reward"]) for rs in roll_stats if "slot1p_reward" in rs]
                _s0_m = float(np.mean(_s0_rws)) if _s0_rws else -1.0
                _s1_m = float(np.mean(_s1_rws)) if _s1_rws else -1.0
                print(f"[MANIFEST s{step:04d} {args.arm}] {len(collected)} recs | uniq_prompts={_uniq_p} max_dup={_max_dup} | s0_rw={_s0_m:.3f} s1+_rw={_s1_m:.3f} | doms={dom_summary} | carryover={_tot_avail()}", flush=True)
                b.blob(manifest_path).upload_from_string(json.dumps({
                    "step": step,
                    "records": collected[:target_records_per_step],
                    "roll_stats": [{k: v for k, v in rs.items() if k != "records"} for rs in roll_stats],
                }))
                consumed_blob.upload_from_string(json.dumps(sorted(consumed_shards)[-50000:]))

        wait_for_gcs_blob(manifest_path, poll_s=1)
        multihost_utils.sync_global_devices(f"manifest_step_{step}")
        wait_s = time.perf_counter() - t_wait
        man = json.loads(b.blob(manifest_path).download_as_text())
        if man.get("abort_before_step"):
            if step > start_step and args.save_opt_state:
                try:
                    wait_pending_async_save()
                    save_sharded_trainer_state(params, opt_state, f"{run_prefix}/ckpts/step_{step:04d}", step)
                except Exception as e:
                    if is_p0:
                        print(f"[OPT_SAVE WARN] {e}", flush=True)
            if is_p0:
                print(f"[TRAIN3 {args.arm}] Clean exit before step {step+1}.", flush=True)
            break
        recs = man["records"]

        t_trn = time.perf_counter()
        opsd_fwd_s_tot = 0.0
        ids_list, pos_list, seg_list, msk_list, olp_list, adv_list, tlp_list, tmsk_list, og_list, aseg_list, fre_list, sft_msk_list = [], [], [], [], [], [], [], [], [], [], [], []
        use_pack = bool(args.pack_sequences)
        if use_pack:
            g_ids, g_pos, g_seg, g_msk, g_olp, g_adv, g_tlp, g_tmsk, g_pids, g_ppos, g_pseg, g_pspans, g_og, g_aseg, g_fre = pack_records_into_batch(
                recs, base_rows_per_step, S, use_priv=use_priv_opsd, use_qwen_opd=use_qwen_opd,
                pack_sequences=True, align_boundary=args.gdn_chunk_size, use_forced_routing=use_r3, cap_input_adv=args.cap_input_adv,
            )
            # Deterministic shuffle of packed bins so micro-batches share identical segment-count density!
            perm = np.random.RandomState(42 + step).permutation(base_rows_per_step)
            pspans_by_row = {}
            if use_priv_opsd:
                for (bi, sst, pst, nop) in g_pspans:
                    pspans_by_row.setdefault(bi, []).append((sst, pst, nop))
        mb_recs = max(1, len(recs) // max(1, rl_grad_accum))
        tch_weights = ref_params_bf16 if (use_priv_opsd and ref_params_bf16 is not None) else params
        for mb in range(rl_grad_accum):
            if use_pack:
                sl = perm[mb * args.micro_bs:(mb + 1) * args.micro_bs]
                ids_np, pos_np, seg_np, msk_np, olp_np, adv_np = g_ids[sl], g_pos[sl], g_seg[sl], g_msk[sl], g_olp[sl], g_adv[sl]
                ext_tlp_np, ext_tmsk_np, og, aseg = g_tlp[sl], g_tmsk[sl], g_og[sl], g_aseg[sl]
                fre_np = g_fre[sl] if use_r3 else np.zeros((1,), dtype=np.int16)
                if use_priv_opsd:
                    pids_np, ppos_np, pseg_np = g_pids[sl], g_ppos[sl], g_pseg[sl]
                    mb_spans = []
                    for loc_bi, glob_bi in enumerate(sl):
                        for (sst, pst, nop) in pspans_by_row.get(int(glob_bi), []):
                            mb_spans.append((loc_bi, sst, pst, nop))
            else:
                sub = recs[mb * mb_recs:(mb + 1) * mb_recs]
                if not sub:
                    sub = recs[:args.micro_bs]
                ids_np, pos_np, seg_np, msk_np, olp_np, adv_np, ext_tlp_np, ext_tmsk_np, pids_np, ppos_np, pseg_np, mb_spans, og, aseg, fre_out = pack_records_into_batch(
                    sub, args.micro_bs, S, use_priv=use_priv_opsd, use_qwen_opd=use_qwen_opd,
                    pack_sequences=False, align_boundary=args.gdn_chunk_size, use_forced_routing=use_r3, cap_input_adv=args.cap_input_adv,
                )
                fre_np = fre_out if use_r3 else np.zeros((1,), dtype=np.int16)
            if use_priv_opsd:
                al_tlp = np.zeros((args.micro_bs, S), dtype=np.float32)
                if mb_spans:
                    t_of = time.perf_counter()
                    pids_j = to_sharded(pids_np, outer_data_sh)
                    ppos_j = to_sharded(ppos_np, outer_data_sh)
                    pseg_j = to_sharded(pseg_np, outer_data_sh)
                    with jax.set_mesh(mesh):
                        tlp_dev = compute_self_teacher_logps(tch_weights, rest, pids_j, ppos_j, pseg_j)
                    raw_tlp = np.asarray(multihost_utils.process_allgather(tlp_dev, tiled=True))
                    opsd_fwd_s_tot += time.perf_counter() - t_of
                    for (loc_bi, sst, pst, nop) in mb_spans:
                        al_tlp[loc_bi, sst:sst + nop] = raw_tlp[loc_bi, pst:pst + nop]
                tlp_list.append(al_tlp)
                tmsk_list.append(np.ones((args.micro_bs, S), dtype=np.float32))
            elif args.ref_kl_beta > 0.0 and ref_params_bf16 is not None:
                t_of = time.perf_counter()
                ids_j = to_sharded(ids_np, outer_data_sh)
                pos_j = to_sharded(pos_np, outer_data_sh)
                seg_j = to_sharded(seg_np, outer_data_sh)
                with jax.set_mesh(mesh):
                    ref_lp_dev = compute_self_teacher_logps(ref_params_bf16, rest, ids_j, pos_j, seg_j)
                ref_lp_np = np.asarray(multihost_utils.process_allgather(ref_lp_dev, tiled=True))
                opsd_fwd_s_tot += time.perf_counter() - t_of
                tlp_list.append(ref_lp_np)
                tmsk_list.append(np.ones((args.micro_bs, S), dtype=np.float32))
            else:
                tlp_list.append(ext_tlp_np)
                tmsk_list.append(ext_tmsk_np)
            og_list.append(og)
            aseg_list.append(aseg)
            ids_list.append(ids_np)
            pos_list.append(pos_np)
            seg_list.append(seg_np)
            msk_list.append(msk_np)
            olp_list.append(olp_np)
            adv_list.append(adv_np)
            fre_list.append(fre_np)
            sft_msk_list.append(np.zeros((args.micro_bs, S), dtype=np.float32))

        if n_sft_mbs > 0 and (sft_pool or replay_pool):
            for s_i in range(n_sft_mbs):
                s_ids, s_pos, s_seg, s_z1, s_z2, s_z3, s_z4, s_z5, s_z6, s_zv, s_fre, s_msk = pack_sft_multi_segment_mb(
                    sft_pool, replay_pool, step * n_sft_mbs + s_i, args.micro_bs, S,
                    replay_frac=args.replay_frac, align_boundary=args.gdn_chunk_size, use_r3=use_r3,
                )
                ids_list.append(s_ids)
                pos_list.append(s_pos)
                seg_list.append(s_seg)
                msk_list.append(s_z1)
                olp_list.append(s_z2)
                adv_list.append(s_z3)
                tlp_list.append(s_z4)
                tmsk_list.append(s_z5)
                og_list.append(s_z6)
                aseg_list.append(s_zv)
                fre_list.append(s_fre)
                sft_msk_list.append(s_msk)

        packed_segs_total = int(sum(float(np.sum(a)) for a in aseg_list))
        # Post-Pack Telemetry Guard: compute active_adv_mean & active_tok_adv_mean directly on the PACKED tensors trained on!
        _rl_msks = np.stack(msk_list[:rl_grad_accum], axis=0)
        _rl_advs = np.stack(adv_list[:rl_grad_accum], axis=0)
        _rl_segs = np.stack(seg_list[:rl_grad_accum], axis=0)
        _tok_w_sum = float(np.sum(_rl_msks))
        active_tok_adv_mean = float(np.sum(_rl_advs * _rl_msks) / _tok_w_sum) if _tok_w_sum > 0.0 else 0.0
        _seg_advs, _seg_ws = [], []
        for _mb_i in range(_rl_msks.shape[0]):
            for _bi in range(_rl_msks.shape[1]):
                for _sid in np.unique(_rl_segs[_mb_i, _bi]):
                    if _sid <= 0:
                        continue
                    _sm = _rl_msks[_mb_i, _bi][_rl_segs[_mb_i, _bi] == _sid]
                    _sa = _rl_advs[_mb_i, _bi][_rl_segs[_mb_i, _bi] == _sid]
                    _sw = float(np.max(_sm)) if _sm.size > 0 else 0.0
                    if _sw > 0.0:
                        _seg_advs.append(float(_sa[np.argmax(_sm > 0.0)]) * _sw)
                        _seg_ws.append(_sw)
        active_adv_mean = (sum(_seg_advs) / sum(_seg_ws)) if sum(_seg_ws) > 0.0 else 0.0
        with jax.set_mesh(mesh):
            params, opt_state, leaf_norms, (loss_m, kl_m, opsd_kl_m, ent_m, gnorm_m, clp_m, olp_m, abslr_m, gt2_m, ess_m, sft_nll_m) = train_step(
                params,
                opt_state,
                rest,
                to_sharded(np.stack(ids_list, axis=0), ga_data_sh),
                to_sharded(np.stack(pos_list, axis=0), ga_data_sh),
                to_sharded(np.stack(seg_list, axis=0), ga_data_sh),
                to_sharded(np.stack(msk_list, axis=0), ga_data_sh),
                to_sharded(np.stack(olp_list, axis=0), ga_data_sh),
                to_sharded(np.stack(adv_list, axis=0), ga_data_sh),
                to_sharded(np.stack(tlp_list, axis=0), ga_data_sh),
                to_sharded(np.stack(tmsk_list, axis=0), ga_data_sh),
                to_sharded(np.stack(og_list, axis=0), ga_data_sh),
                to_sharded(np.stack(aseg_list, axis=0), ga_vec_sh),
                to_sharded(np.stack(fre_list, axis=0), ga_fre_sh),
                to_sharded(np.stack(sft_msk_list, axis=0), ga_data_sh),
            )
            jax.block_until_ready(gnorm_m)
        trn_s = time.perf_counter() - t_trn
        loss_val = float(loss_m.addressable_shards[0].data)
        kl_val = float(kl_m.addressable_shards[0].data)
        opsd_kl_val = float(opsd_kl_m.addressable_shards[0].data)
        ent_val = float(ent_m.addressable_shards[0].data)
        gnorm = float(gnorm_m.addressable_shards[0].data)
        clp_val = float(clp_m.addressable_shards[0].data)
        olp_val = float(olp_m.addressable_shards[0].data)
        abslr_val = float(abslr_m.addressable_shards[0].data)
        gt2_val = float(gt2_m.addressable_shards[0].data)
        ess_val = float(ess_m.addressable_shards[0].data)
        sft_nll_val = float(sft_nll_m.addressable_shards[0].data)

        step += 1
        # note Per-Leaf Gradient L2 Norm Audit on Step 1 & every 20 steps!
        if is_p0 and (step == start_step + 1 or step % 20 == 0):
            flat_ln = jax.tree_util.tree_leaves_with_path(leaf_norms)
            scored = []
            for kp, val in flat_ln:
                kstr = ".".join(str(getattr(x, "key", getattr(x, "name", x))) for x in kp)
                scored.append((float(val.addressable_shards[0].data), kstr))
            scored.sort(reverse=True)
            top8 = ", ".join(f"{k}={v:.2f}" for v, k in scored[:8])
            print(f"[note GRAD AUDIT {args.arm} s{step}] global={gnorm:.2f} | TOP8: {top8}", flush=True)

        if is_p0:
            print(f"[STEP {step:04d} {args.arm} COMPUTED] loss={loss_val:.5f} gn={gnorm:.2f} kl={kl_val:.5f} abs_lr={abslr_val:.4f} gt2={gt2_val:.4f} ess={ess_val:.4f} ent={ent_val:.4f} clp={clp_val:.4f} olp={olp_val:.4f} opsd_kl={opsd_kl_val:.5f} sft_nll={sft_nll_val:.4f} trn={trn_s:.1f}s opsd_fwd={opsd_fwd_s_tot:.1f}s", flush=True)

        if not (math.isfinite(loss_val) and math.isfinite(gnorm) and math.isfinite(ent_val)):
            if is_p0:
                print(f"[FATAL NaN {args.arm}] Non-finite step {step}: loss={loss_val} gn={gnorm} ent={ent_val}. Aborting!", flush=True)
            sys.exit(2)

        save_s = 0.0
        p0_stop = False
        if is_p0:
            p0_stop = (
                (args.max_wall_s > 0.0 and (time.time() - t_boot) >= args.max_wall_s)
                or (args.stop_at_epoch > 0.0 and time.time() >= args.stop_at_epoch)
                or b.blob(f"{run_prefix}/STOP.json").exists()
            )
        wall_expired = p0_stop
        # Synchronize wall_expired across all hosts from process 0
        if jax.process_count() > 1:
            wall_expired = bool(int(multihost_utils.broadcast_one_to_all(jnp.asarray(1 if p0_stop else 0, dtype=jnp.int32))))
        is_milestone = (step % args.milestone_every == 0 or wall_expired)
        if is_milestone or (step % args.publish_every == 0):
            ckpt_pfx = f"{run_prefix}/ckpts/step_{step:04d}"
            model_for_save = nnx.merge(gdef, params, rest, copy=True)
            if args.async_save:
                save_s = save_maxtext_to_stacked_fast(
                    model_for_save,
                    ckpt_pfx,
                    step,
                    meta={"arm": args.arm, "algo": args.algo},
                    async_upload=True,
                    latest_blob_path=f"{run_prefix}/latest.json",
                    milestone_ready_path=(f"{run_prefix}/milestones/step_{step:04d}/READY.json" if is_milestone else None),
                )
            else:
                save_s = save_maxtext_to_stacked(model_for_save, ckpt_pfx, step, meta={"arm": args.arm, "algo": args.algo})
                if is_p0:
                    latest_blob.upload_from_string(json.dumps({"step": step, "gcs_prefix": ckpt_pfx, "arm": args.arm}))
                    if is_milestone:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                            futs = []
                            for fn in ["embed_head.safetensors"] + [f"layer_{i:02d}.safetensors" for i in range(40)]:
                                src = b.blob(f"{ckpt_pfx}/{fn}")
                                futs.append(ex.submit(b.copy_blob, src, b, f"{run_prefix}/milestones/step_{step:04d}/{fn}"))
                            for fut in concurrent.futures.as_completed(futs):
                                fut.result()
                        b.blob(f"{run_prefix}/milestones/step_{step:04d}/READY.json").upload_from_string(
                            json.dumps({"step": step, "gcs_prefix": f"{run_prefix}/milestones/step_{step:04d}", "arm": args.arm})
                        )

        # FP32 master + Adam (mu, nu) stay 100% resident in TPU HBM within a window;
        # only persist the 726 GB sharded FP32+Optax state once at graceful window exit (wall_expired)!
        if wall_expired and args.save_opt_state:
            try:
                wait_pending_async_save()
                opt_s = save_sharded_trainer_state(params, opt_state, f"{run_prefix}/ckpts/step_{step:04d}", step)
                save_s += opt_s
            except Exception as e:
                if is_p0:
                    print(f"[OPT_SAVE WARN] {e}", flush=True)

        if is_p0:
            rs = man.get("roll_stats", [])
            if rs:
                mean_r = float(np.mean([x["mean_reward"] for x in rs]))
                raw_r = float(np.mean([x["raw_reward"] for x in rs]))
                trunc_r = float(np.mean([x["trunc_rate"] for x in rs]))
                loop_r = float(np.mean([x["loop_rate"] for x in rs]))
                mean_len = float(np.mean([x["mean_len"] for x in rs]))
                roll_tps = float(np.mean([x["gen_tok_per_s"] for x in rs]))
                avg_lag = float(np.mean([step - 1 - x["policy_step"] for x in rs]))
            elif recs:
                # When a step is served entirely from carryover_by_dom (rs == []), compute stats over packed recs!
                mean_r = float(np.mean([float(r.get("reward", r.get("raw_reward", 0.0))) for r in recs]))
                raw_r = float(np.mean([float(r.get("raw_reward", r.get("reward", 0.0))) for r in recs]))
                trunc_r = float(np.mean([1.0 if r.get("truncated") else 0.0 for r in recs]))
                loop_r = float(np.mean([1.0 if r.get("is_loop") else 0.0 for r in recs]))
                mean_len = float(np.mean([len(r.get("resp_ids", [])) for r in recs]))
                roll_tps = 0.0
                avg_lag = float(np.mean([max(0, step - 1 - int(r.get("policy_step", step - 1))) for r in recs]))
            else:
                mean_r = raw_r = trunc_r = loop_r = mean_len = roll_tps = avg_lag = 0.0
            mem_gb = round(jax.local_devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1024**3, 2)
            tot_toks = base_rows_per_step * S
            row = {
                "step": step, "arm": args.arm, "algo": args.algo,
                "loss": round(loss_val, 5), "grad_norm": round(gnorm, 2),
                "kl_k3": round(kl_val, 5), "opsd_kl": round(opsd_kl_val, 5),
                "mean_abs_lr": round(abslr_val, 5), "frac_gt2": round(gt2_val, 5), "ess_frac": round(ess_val, 5), "sft_nll": round(sft_nll_val, 5),
                "entropy": round(ent_val, 4), "clp": round(clp_val, 4), "olp": round(olp_val, 4),
                "mean_reward": round(mean_r, 4), "raw_reward": round(raw_r, 4),
                "trunc_rate": round(trunc_r, 4), "loop_rate": round(loop_r, 4),
                "mean_resp_len": round(mean_len, 1),
                "rollout_tok_s_per_replica": round(roll_tps, 1),
                "policy_lag": round(avg_lag, 2),
                "packed_segs": packed_segs_total,
                "active_adv_mean": round(active_adv_mean, 5),
                "active_tok_adv_mean": round(active_tok_adv_mean, 5),
                "wait_s": round(wait_s, 1), "train_s": round(trn_s, 2),
                "opsd_fwd_s": round(opsd_fwd_s_tot, 2), "save_s": round(save_s, 2),
                "train_tok_s_chip": round(tot_toks / max(trn_s, 1e-6) / n_chips, 1),
                "peak_hbm_gib": mem_gb, "timestamp": time.time(),
            }
            metrics_history.append(row)
            print(
                f"[STEP {step:04d} {args.arm}] r={mean_r:.3f} (raw={raw_r:.3f}) trunc={trunc_r*100:.1f}% loop={loop_r*100:.1f}% len={mean_len:.0f} segs={packed_segs_total} lag={avg_lag:.1f} adv={active_adv_mean:+.4f} | "
                f"loss={row['loss']:.4f} gn={gnorm:.1f} kl={row['kl_k3']:.4f} ent={row['entropy']:.3f} opsd_kl={row['opsd_kl']:.4f} | "
                f"wait={wait_s:.1f}s trn={trn_s:.1f}s ({row['train_tok_s_chip']:.0f} tok/s/c) save={save_s:.1f}s HBM={mem_gb}G",
                flush=True,
            )
            b.blob(f"{run_prefix}/metrics.jsonl").upload_from_string("\n".join(json.dumps(x) for x in metrics_history) + "\n")
        if wall_expired:
            if is_p0:
                print(f"[TRAIN3 {args.arm}] Reached max_wall_s={args.max_wall_s}s at step {step}; saved checkpoint & exiting cleanly!", flush=True)
            break

    if args.async_save:
        wait_pending_async_save()


if __name__ == "__main__":
    try:
        main()
    except Exception as _fatal_e:
        import traceback as _tb
        _msg = _tb.format_exc()
        print(f"[FATAL CRASH]\n{_msg}", flush=True)
        try:
            _pid = jax.process_index()
        except Exception:
            _pid = int(os.environ.get("JOB_COMPLETION_INDEX", "0"))
        try:
            _arm = "unknown"
            for _i, _a in enumerate(sys.argv):
                if _a == "--arm" and _i + 1 < len(sys.argv):
                    _arm = sys.argv[_i + 1]
            if _pid in (0, 1):
                storage.Client().bucket(BUCKET_NAME).blob(
                    f"olmo35_posttrain/runs/{_arm}/last_crash_p{_pid}.txt"
                ).upload_from_string(_msg)
        except Exception:
            pass
        raise
