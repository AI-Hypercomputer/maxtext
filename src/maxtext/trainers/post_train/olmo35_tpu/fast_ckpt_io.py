#!/usr/bin/env python3
"""Ultra-fast pre-stacked 41-file BF16 safetensors I/O for OLMo 3.5 Small (72.6B, 40L, 256E).
Replaces 30,953 tiny per-expert HF slices (175s load) with 41 layer-stacked BF16 files (~6-10s load/save on ANY TPU mesh!).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import ml_dtypes
import numpy as np
import torch
import jax
import jax.numpy as jnp
from flax import nnx
from google.cloud import storage
from safetensors import safe_open
from safetensors.flax import save_file as st_save_file
from safetensors.torch import save_file as st_torch_save_file

BUCKET_NAME = os.environ.get("OLMO35_GCS_BUCKET", "")


def _resolve_bucket(bucket_name: str | None = None) -> str:
    b = bucket_name or BUCKET_NAME or os.environ.get("OLMO35_GCS_BUCKET", "")
    if not b:
        raise ValueError("Set OLMO35_GCS_BUCKET=<YOUR_GCS_BUCKET> or pass --bucket <YOUR_GCS_BUCKET>")
    return b


def _split_gcs_uri(uri_or_prefix: str) -> tuple[str | None, str]:
    s = uri_or_prefix.strip()
    if s.startswith("gs://"):
        rest = s[5:]
        parts = rest.split("/", 1)
        bkt = parts[0]
        pfx = parts[1].rstrip("/") if len(parts) > 1 else ""
        return bkt, pfx
    return None, s.strip("/")


def _get_wi_token():
    try:
        import google.auth
        import google.auth.transport.requests
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_only"])
        creds.refresh(google.auth.transport.requests.Request())
        if creds.token:
            return creds.token
    except Exception:
        pass
    req = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
        headers={"Metadata-Flavor": "Google"},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)["access_token"]


def _download_range_retry(token_box, url, start, end, out_path):
    import random
    import urllib.error
    for attempt in range(14):
        try:
            req = urllib.request.Request(
                url, headers={"Authorization": f"Bearer {token_box[0]}", "Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=240) as r:
                with open(out_path, "r+b") as f:
                    f.seek(start)
                    while True:
                        buf = r.read(8 * 1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
            return
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                try:
                    token_box[0] = _get_wi_token()
                except Exception:
                    pass
            if attempt == 13:
                raise
            base = min(60.0, 1.5 * (1.7 ** attempt))
            time.sleep(random.uniform(0.5 * base, 1.5 * base))
        except Exception:
            if attempt == 13:
                raise
            base = min(60.0, 1.5 * (1.7 ** attempt))
            time.sleep(random.uniform(0.5 * base, 1.5 * base))


def _fast_download_prefix(bucket_name, gcs_prefix, fnames, local_dir, max_workers=12):
    """Per-file atomic ranged HTTP downloader with 429 backoff + long-deadline GCS resume fallback."""
    import random
    from google.api_core import retry as gcs_retry
    bucket_name = _resolve_bucket(bucket_name)
    os.makedirs(local_dir, exist_ok=True)
    needed = set(fnames)
    active_parts = set()
    try:
        token_box = [_get_wi_token()]
        pfx = gcs_prefix.rstrip("/") + "/"
        list_url = f"https://storage.googleapis.com/storage/v1/b/{bucket_name}/o?prefix={urllib.parse.quote(pfx, safe='')}"
        items = None
        for attempt in range(10):
            try:
                req = urllib.request.Request(list_url, headers={"Authorization": f"Bearer {token_box[0]}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    items = json.load(r).get("items", [])
                break
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(random.uniform(1.0, 3.0) * min(20.0, 1.6 ** attempt))

        chunk = 256 * 1024 * 1024
        file_specs = []
        for it in items:
            fn = it["name"][len(pfx):]
            if fn not in needed:
                continue
            out_path = os.path.join(local_dir, fn)
            size = int(it["size"])
            if os.path.exists(out_path) and os.path.getsize(out_path) == size:
                continue
            url = f"https://storage.googleapis.com/storage/v1/b/{bucket_name}/o/{urllib.parse.quote(it['name'], safe='')}?alt=media"
            file_specs.append((fn, url, size, out_path))

        random.shuffle(file_specs)

        def _download_one_file(spec):
            fn, url, size, out_path = spec
            if os.path.exists(out_path) and os.path.getsize(out_path) == size:
                return
            part_path = out_path + f".part.{os.getpid()}"
            active_parts.add(part_path)
            try:
                with open(part_path, "wb") as f:
                    if size > 0:
                        f.truncate(size)
                if size <= 128 * 1024 * 1024:
                    _download_range_retry(token_box, url, 0, size - 1, part_path)
                else:
                    ranges = [(off, min(off + chunk - 1, size - 1)) for off in range(0, size, chunk)]
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as rex:
                        futs = [rex.submit(_download_range_retry, token_box, url, s, e, part_path) for s, e in ranges]
                        for fut in concurrent.futures.as_completed(futs):
                            fut.result()
                os.replace(part_path, out_path)
                active_parts.discard(part_path)
            except Exception:
                try:
                    if os.path.exists(part_path):
                        os.remove(part_path)
                except OSError:
                    pass
                active_parts.discard(part_path)
                raise

        if file_specs:
            file_workers = max(2, min(4, max_workers // 3 or 3))
            with concurrent.futures.ThreadPoolExecutor(max_workers=file_workers) as ex:
                futs = [ex.submit(_download_one_file, sp) for sp in file_specs]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
        return
    except Exception as e:
        for part_path in list(active_parts):
            try:
                if os.path.exists(part_path):
                    os.remove(part_path)
            except OSError:
                pass
        print(f"[LOAD_STACKED] Fast ranged dl fallback ({e}), resuming remaining files via google.cloud.storage...", flush=True)
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        long_retry = gcs_retry.Retry(initial=2.0, maximum=60.0, multiplier=2.0, deadline=900.0)
        rem = list(fnames)
        random.shuffle(rem)

        def _dl(fn):
            lp = os.path.join(local_dir, fn)
            blob = bucket.blob(f"{gcs_prefix}/{fn}")
            if os.path.exists(lp) and os.path.getsize(lp) > 0:
                blob.reload(retry=long_retry)
                if os.path.getsize(lp) == blob.size:
                    return
            tmp = lp + f".tmp.{os.getpid()}"
            blob.download_to_filename(tmp, retry=long_retry, timeout=300)
            os.replace(tmp, lp)

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(_dl, fn) for fn in rem]):
                fut.result()


def _pt_to_np(t: torch.Tensor) -> np.ndarray:
    """Zero-copy CPU BF16/FP32 torch.Tensor -> numpy array (eliminates TPU-0 roundtrip)."""
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def _download_blob(bucket_name, blob_path, local_path):
    bucket_name = _resolve_bucket(bucket_name)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        return
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    tmp = local_path + f".tmp.{os.getpid()}"
    storage.Client().bucket(bucket_name).blob(blob_path).download_to_filename(tmp)
    os.replace(tmp, local_path)


def _upload_blob(bucket_name, local_path, blob_path):
    bucket_name = _resolve_bucket(bucket_name)
    storage.Client().bucket(bucket_name).blob(blob_path).upload_from_filename(local_path)


def pack_hf_to_stacked(
    hf_dir: str,
    gcs_prefix: str,
    local_out: str = "/dev/shm/ckpt_c18_stacked",
    bucket_name: str | None = None,
):
    """One-time conversion of h269-joint-c18 HF safetensors -> 41 stacked BF16 files + GCS upload."""
    uri_bkt, clean_pfx = _split_gcs_uri(gcs_prefix)
    bkt = _resolve_bucket(bucket_name or uri_bkt)
    gcs_prefix = clean_pfx

    cleanup_hf_dir = None
    if hf_dir.startswith("gs://"):
        cleanup_hf_dir = tempfile.mkdtemp(prefix="hf_ckpt_pack_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        print(f"[PACK] Staging remote HF checkpoint {hf_dir} -> {cleanup_hf_dir} ...", flush=True)
        subprocess.run(["gcloud", "storage", "cp", "-r", f"{hf_dir.rstrip('/')}/*", cleanup_hf_dir], check=True)
        hf_dir = cleanup_hf_dir

    try:
        t0 = time.time()
        os.makedirs(local_out, exist_ok=True)
        with open(os.path.join(hf_dir, "model.safetensors.index.json")) as f:
            index_map = json.load(f)["weight_map"]
        handles = {sn: safe_open(os.path.join(hf_dir, sn), framework="flax") for sn in sorted(set(index_map.values()))}
        hf = lambda k: handles[index_map[k]].get_tensor(k)

        # 1. Embed + LM head + global norms (pad 100278 -> 100352 cleanly with zeros)
        emb = np.zeros((100352, 1536), dtype=np.float32)
        emb[:100278] = np.asarray(hf("model.embed_tokens.weight"), dtype=np.float32)
        lm = np.zeros((1536, 100352), dtype=np.float32)
        lm[:, :100278] = np.asarray(hf("lm_head.weight"), dtype=np.float32).T
        top_tensors = {
            "token_embedder.embedding": jnp.asarray(emb, dtype=jnp.bfloat16),
            "decoder.logits_dense.kernel": jnp.asarray(lm, dtype=jnp.bfloat16),
            "decoder.embedding_norm.scale": jnp.asarray(hf("model.embed_norm.weight"), dtype=jnp.bfloat16),
            "decoder.decoder_norm.scale": jnp.asarray(hf("model.norm.weight"), dtype=jnp.bfloat16),
        }
        del emb, lm
        top_path = os.path.join(local_out, "embed_head.safetensors")
        st_save_file(top_tensors, top_path)
        del top_tensors
        _upload_blob(bkt, top_path, f"{gcs_prefix}/embed_head.safetensors")
        os.remove(top_path)
        print(f"[PACK] Uploaded embed_head.safetensors ({time.time()-t0:.1f}s)", flush=True)

        # 2. All 40 layers (stream: stack -> save -> upload -> delete so peak scratch <= 15 GB)
        def build_and_upload_layer(i):
            pfx = f"model.layers.{i}"
            d = {
                "attn_in_norm.scale": jnp.asarray(hf(f"{pfx}.pre_attention_layernorm.weight"), dtype=jnp.bfloat16),
                "attn_out_norm.scale": jnp.asarray(hf(f"{pfx}.post_attention_layernorm.weight"), dtype=jnp.bfloat16),
                "ffn_in_norm.scale": jnp.asarray(hf(f"{pfx}.pre_feedforward_layernorm.weight"), dtype=jnp.bfloat16),
                "ffn_out_norm.scale": jnp.asarray(hf(f"{pfx}.post_feedforward_layernorm.weight"), dtype=jnp.bfloat16),
            }
            if (i + 1) % 8 == 0:
                q_w = np.asarray(hf(f"{pfx}.self_attn.q_proj.weight")).T.reshape(1536, 8, 256)
                g_w = np.asarray(hf(f"{pfx}.self_attn.g_proj.weight")).T.reshape(1536, 8, 256)
                d["mixer.attention.query.kernel"] = jnp.asarray(np.concatenate([q_w, g_w], axis=-1), dtype=jnp.bfloat16)
                d["mixer.attention.key.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.k_proj.weight")).T.reshape(1536, 4, 256), dtype=jnp.bfloat16)
                d["mixer.attention.value.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.v_proj.weight")).T.reshape(1536, 4, 256), dtype=jnp.bfloat16)
                d["mixer.attention.out.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.o_proj.weight")).T, dtype=jnp.bfloat16)
                d["mixer.attention.query_norm.scale"] = jnp.asarray(hf(f"{pfx}.self_attn.q_norm.weight"), dtype=jnp.bfloat16)
                d["mixer.attention.key_norm.scale"] = jnp.asarray(hf(f"{pfx}.self_attn.k_norm.weight"), dtype=jnp.bfloat16)
                d["mixer.attention.ssmax_scale"] = jnp.asarray(hf(f"{pfx}.self_attn.ssmax_scale"), dtype=jnp.bfloat16)
            else:
                d["mixer.A_log"] = jnp.asarray(hf(f"{pfx}.self_attn.A_log"), dtype=jnp.float32)
                d["mixer.dt_bias"] = jnp.asarray(hf(f"{pfx}.self_attn.dt_bias"), dtype=jnp.float32)
                d["mixer.q_conv"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.q_conv1d.weight")).squeeze(1), dtype=jnp.bfloat16)
                d["mixer.k_conv"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.k_conv1d.weight")).squeeze(1), dtype=jnp.bfloat16)
                d["mixer.v_conv"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.v_conv1d.weight")).squeeze(1), dtype=jnp.bfloat16)
                d["mixer.o_norm.scale"] = jnp.asarray(hf(f"{pfx}.self_attn.o_norm.weight"), dtype=jnp.bfloat16)
                d["mixer.w_q.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.q_proj.weight")).T, dtype=jnp.bfloat16)
                d["mixer.w_k.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.k_proj.weight")).T, dtype=jnp.bfloat16)
                d["mixer.w_v.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.v_proj.weight")).T, dtype=jnp.bfloat16)
                d["mixer.w_b.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.beta_proj.weight")).T, dtype=jnp.bfloat16)
                d["mixer.w_out.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.o_proj.weight")).T, dtype=jnp.bfloat16)
                d["mixer.f_proj_1.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.f_proj_1.weight")).T, dtype=jnp.bfloat16)
                d["mixer.f_proj_2.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.f_proj_2.weight")).T, dtype=jnp.bfloat16)
                d["mixer.g_proj_1.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.g_proj_1.weight")).T, dtype=jnp.bfloat16)
                d["mixer.g_proj_2.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.self_attn.g_proj_2.weight")).T, dtype=jnp.bfloat16)
                d["mixer.g_proj_2.bias"] = jnp.asarray(hf(f"{pfx}.self_attn.g_proj_2.bias"), dtype=jnp.bfloat16)

            if i == 0:
                d["shared_ffn.wi_0.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.mlp.gate_proj.weight")).T, dtype=jnp.bfloat16)
                d["shared_ffn.wi_1.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.mlp.up_proj.weight")).T, dtype=jnp.bfloat16)
                d["shared_ffn.wo.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.mlp.down_proj.weight")).T, dtype=jnp.bfloat16)
            else:
                d["latent_down.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.mlp.latent_down_proj.weight")).T, dtype=jnp.bfloat16)
                d["latent_up.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.mlp.latent_up_proj.weight")).T, dtype=jnp.bfloat16)
                d["shared_ffn.wi_0.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.mlp.shared_expert.gate_proj.weight")).T, dtype=jnp.bfloat16)
                d["shared_ffn.wi_1.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.mlp.shared_expert.up_proj.weight")).T, dtype=jnp.bfloat16)
                d["shared_ffn.wo.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.mlp.shared_expert.down_proj.weight")).T, dtype=jnp.bfloat16)
                d["moe_block.gate.kernel"] = jnp.asarray(np.asarray(hf(f"{pfx}.mlp.router.gate.weight")).T, dtype=jnp.bfloat16)
                d["moe_block.wi_0"] = jnp.asarray(np.stack([np.asarray(hf(f"{pfx}.mlp.experts.{e}.gate_proj.weight")).T for e in range(256)], axis=0), dtype=jnp.bfloat16)
                d["moe_block.wi_1"] = jnp.asarray(np.stack([np.asarray(hf(f"{pfx}.mlp.experts.{e}.up_proj.weight")).T for e in range(256)], axis=0), dtype=jnp.bfloat16)
                d["moe_block.wo"] = jnp.asarray(np.stack([np.asarray(hf(f"{pfx}.mlp.experts.{e}.down_proj.weight")).T for e in range(256)], axis=0), dtype=jnp.bfloat16)

            fn = f"layer_{i:02d}.safetensors"
            lp = os.path.join(local_out, fn)
            st_save_file(d, lp)
            del d
            _upload_blob(bkt, lp, f"{gcs_prefix}/{fn}")
            os.remove(lp)
            if i % 8 == 0 or i == 39:
                print(f"[PACK] Streamed layer {i:02d}/39 ({time.time()-t0:.1f}s)", flush=True)
            return fn

        print(f"[PACK] Streaming 40 layers -> gs://{bkt}/{gcs_prefix} (peak scratch <= 15 GB) ...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            layer_fns = list(ex.map(build_and_upload_layer, range(40)))
        storage.Client().bucket(bkt).blob(f"{gcs_prefix}/READY.json").upload_from_string(
            json.dumps({"files": 1 + len(layer_fns), "pack_s": round(time.time() - t0, 1)})
        )
        print(f"[PACK] DONE! Uploaded 41 stacked BF16 files in {time.time()-t0:.1f}s", flush=True)
    finally:
        if cleanup_hf_dir and os.path.isdir(cleanup_hf_dir):
            shutil.rmtree(cleanup_hf_dir, ignore_errors=True)


def _set_nested(root_state, dot_key, arr):
    parts = dot_key.split(".")
    cur = root_state
    for p in parts[:-1]:
        cur = cur[p]
    leaf = cur[parts[-1]]
    val = leaf.value
    j = jnp.asarray(arr, dtype=val.dtype)
    assert j.shape == val.shape, f"Shape mismatch {dot_key}: {j.shape} vs {val.shape}"
    leaf.value = jax.device_put(j, val.sharding)


def _get_nested(root_state, dot_key):
    cur = root_state
    for p in dot_key.split("."):
        cur = cur[p]
    return cur.value


def load_stacked_into_maxtext(model, gcs_prefix: str, local_dir: str = "/dev/shm/ckpt_stacked", cleanup: bool = True):
    """Load 41 stacked BF16 files from GCS -> sharded MaxText OLMoE3 model on ANY mesh."""
    t0 = time.time()
    bkt = _resolve_bucket()
    os.makedirs(local_dir, exist_ok=True)
    fnames = ["embed_head.safetensors"] + [f"layer_{i:02d}.safetensors" for i in range(40)]
    _fast_download_prefix(bkt, gcs_prefix, fnames, local_dir, max_workers=24)
    dl_s = time.time() - t0

    state = nnx.state(model, nnx.Param)
    root = state["base"] if "base" in state else state

    def put_sharded(leaf_var, np_arr):
        val = leaf_var.value
        sh = val.sharding
        target_np_dtype = np.dtype(val.dtype)
        assert np_arr.shape == val.shape, f"Shape mismatch {np_arr.shape} vs {val.shape}"

        def cb(idx):
            s = np_arr[idx]
            return s if s.dtype == target_np_dtype else s.astype(target_np_dtype)

        leaf_var.value = jax.make_array_from_callback(val.shape, sh, cb)

    top_fp = os.path.join(local_dir, "embed_head.safetensors")
    with safe_open(top_fp, framework="pt", device="cpu") as f:
        for k in f.keys():
            parts = k.split(".")
            cur = root
            for p in parts[:-1]:
                cur = cur[p]
            t = f.get_tensor(k)
            put_sharded(cur[parts[-1]], _pt_to_np(t))
            del t
    if cleanup and os.path.exists(top_fp):
        os.remove(top_fp)

    dec = root["decoder"]
    for i in range(40):
        L = dec[f"layers_{i}"]
        lp = os.path.join(local_dir, f"layer_{i:02d}.safetensors")
        with safe_open(lp, framework="pt", device="cpu") as f:
            for k in f.keys():
                parts = k.split(".")
                cur = L
                for p in parts[:-1]:
                    cur = cur[p]
                t = f.get_tensor(k)
                put_sharded(cur[parts[-1]], _pt_to_np(t))
                del t
        if cleanup and os.path.exists(lp):
            os.remove(lp)

    nnx.update(model, state)
    jax.effects_barrier()
    tot_s = time.time() - t0
    if jax.process_index() == 0:
        print(f"[LOAD_STACKED] Loaded {gcs_prefix} in {tot_s:.1f}s (dl={dl_s:.1f}s, load={tot_s-dl_s:.1f}s)", flush=True)
    return tot_s


def extract_and_free_actor_specs(model) -> dict:
    """Record per-parameter (shape, np_dtype, sharding) from MaxText actor_model, then immediately
    free actor_model's TPU HBM buffers so vLLM-TPU runs single-copy on 32 GiB v4-16 / v6e-8 slices.
    """
    state = nnx.state(model, nnx.Param)
    root = state["base"] if "base" in state else state

    def _rec(node):
        if hasattr(node, "to_pure_dict"):
            node = node.to_pure_dict()
        if isinstance(node, nnx.Variable):
            val = node.value
            return (tuple(val.shape), np.dtype(val.dtype), val.sharding)
        if hasattr(node, "value") and hasattr(node.value, "shape"):
            val = node.value
            return (tuple(val.shape), np.dtype(val.dtype), val.sharding)
        if hasattr(node, "shape") and hasattr(node, "sharding"):
            return (tuple(node.shape), np.dtype(node.dtype), node.sharding)
        if hasattr(node, "items"):
            return {str(k): _rec(v) for k, v in node.items()}
        return node

    specs = _rec(root)
    for x in jax.tree_util.tree_leaves(nnx.state(model)):
        if isinstance(x, jax.Array):
            try:
                x.delete()
            except Exception:
                pass
    jax.effects_barrier()
    return specs


def load_stacked_into_vllm_streaming(
    actor_specs: dict,
    rollout,
    gcs_prefix: str,
    local_dir: str = "/dev/shm/ckpt_vllm_stream",
    cleanup: bool = True,
) -> float:
    """Zero-duplicate-HBM layer-by-layer streaming checkpoint loader directly into vLLM-TPU."""
    from tunix.rl import reshard
    from tunix.generate import utils as tunix_utils

    t0 = time.time()
    bkt = _resolve_bucket()
    os.makedirs(local_dir, exist_ok=True)
    fnames = ["embed_head.safetensors"] + [f"layer_{i:02d}.safetensors" for i in range(40)]
    _fast_download_prefix(bkt, gcs_prefix, fnames, local_dir, max_workers=24)
    dl_s = time.time() - t0

    sampler = rollout._sampler
    free_kv = bool(getattr(sampler.config, "free_kv_cache_during_weight_sync", True))
    if free_kv:
        sampler.delete_cache()
    else:
        sampler.reset_prefix_cache()
    jax.effects_barrier()

    def _make_arr(spec_tuple, np_arr):
        shp, dt, sh = spec_tuple
        assert np_arr.shape == shp, f"Shape mismatch {np_arr.shape} vs {shp}"

        def cb(idx):
            s = np_arr[idx]
            return s if s.dtype == dt else s.astype(dt)

        return jax.make_array_from_callback(shp, sh, cb)

    def _live_sampler_buffer_handles():
        py_ids = set()
        buf_ptrs = set()

        def _visit(node):
            arr = None
            if isinstance(node, jax.Array):
                arr = node
            elif hasattr(node, "value") and isinstance(node.value, jax.Array):
                arr = node.value
            elif hasattr(node, "get_value"):
                try:
                    v = node.get_value()
                    if isinstance(v, jax.Array):
                        arr = v
                except Exception:
                    pass
            if arr is not None:
                py_ids.add(id(arr))
                if not getattr(arr, "is_deleted", lambda: False)() and hasattr(arr, "addressable_shards"):
                    for sh in arr.addressable_shards:
                        try:
                            buf_ptrs.add(sh.data.unsafe_buffer_pointer())
                        except Exception:
                            pass
                return
            if hasattr(node, "to_pure_dict"):
                _visit(node.to_pure_dict())
            elif hasattr(node, "items"):
                for v in node.values():
                    _visit(v)
            elif isinstance(node, (list, tuple)):
                for v in node:
                    _visit(v)

        _visit(sampler.transformer_state)
        return py_ids, buf_ptrs

    def _del_arrays(tree):
        keep_ids, keep_ptrs = _live_sampler_buffer_handles()
        for x in jax.tree_util.tree_leaves(tree):
            if not isinstance(x, jax.Array) or getattr(x, "is_deleted", lambda: False)():
                continue
            if id(x) in keep_ids:
                continue
            aliased = False
            if keep_ptrs and hasattr(x, "addressable_shards"):
                for sh in x.addressable_shards:
                    try:
                        if sh.data.unsafe_buffer_pointer() in keep_ptrs:
                            aliased = True
                            break
                    except Exception:
                        pass
            if not aliased:
                try:
                    x.delete()
                except Exception:
                    pass

    def _insert_nested(dst: dict, spec_root: dict, dot_key: str, np_arr):
        parts = dot_key.split(".")
        cur_d = dst
        cur_s = spec_root
        for p in parts[:-1]:
            cur_d = cur_d.setdefault(p, {})
            cur_s = cur_s[p]
        cur_d[parts[-1]] = _make_arr(cur_s[parts[-1]], np_arr)

    top_fp = os.path.join(local_dir, "embed_head.safetensors")
    top_src = {}
    with safe_open(top_fp, framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            _insert_nested(top_src, actor_specs, k, _pt_to_np(t))
            del t
    tunix_utils.transfer_state_directly(
        src_state=top_src,
        dst_state=sampler.transformer_state,
        reshard_fn=reshard.reshard_pytree,
        delete_dst_buffers=True,
    )
    jax.effects_barrier()
    _del_arrays(top_src)
    del top_src
    if cleanup and os.path.exists(top_fp):
        os.remove(top_fp)

    dec_specs = actor_specs["decoder"]
    for i in range(40):
        l_key = f"layers_{i}"
        l_specs = dec_specs[l_key]
        lp = os.path.join(local_dir, f"layer_{i:02d}.safetensors")
        l_dict = {}
        with safe_open(lp, framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                _insert_nested(l_dict, l_specs, k, _pt_to_np(t))
                del t
        layer_src = {"decoder": {l_key: l_dict}}
        tunix_utils.transfer_state_directly(
            src_state=layer_src,
            dst_state=sampler.transformer_state,
            reshard_fn=reshard.reshard_pytree,
            delete_dst_buffers=True,
        )
        jax.effects_barrier()
        _del_arrays(layer_src)
        del layer_src, l_dict
        if cleanup and os.path.exists(lp):
            os.remove(lp)

    if free_kv:
        sampler.reinitialize_cache()
    else:
        sampler.refresh_state_leaves()
    jax.effects_barrier()
    tot_s = time.time() - t0
    if jax.process_index() == 0:
        print(
            f"[LOAD_VLLM_STREAM] Loaded & synced {gcs_prefix} in {tot_s:.1f}s "
            f"(dl={dl_s:.1f}s, stream_sync={tot_s-dl_s:.1f}s)",
            flush=True,
        )
    return tot_s


def _np_to_pt(arr: np.ndarray) -> torch.Tensor:
    """Zero-copy CPU numpy (incl. ml_dtypes.bfloat16) -> CPU torch.Tensor for multi-host safe safetensors save."""
    a = np.ascontiguousarray(arr)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(a)


def save_maxtext_to_stacked(
    model,
    gcs_prefix: str,
    step: int,
    meta: dict | None = None,
    local_dir: str = "/dev/shm/ckpt_save_tmp",
):
    """Multi-host safe streaming layer-by-layer BF16 checkpoint save to GCS."""
    t0 = time.time()
    bkt = _resolve_bucket()
    is_p0 = jax.process_index() == 0
    if is_p0:
        os.makedirs(local_dir, exist_ok=True)
    state = nnx.state(model, nnx.Param)
    root = state["base"] if "base" in state else state

    from jax.experimental import multihost_utils

    def gather_cpu(arr, out_dtype):
        a = arr.astype(out_dtype) if arr.dtype != out_dtype else arr
        if getattr(a, "is_fully_replicated", False):
            if is_p0:
                return _np_to_pt(np.asarray(a.addressable_shards[0].data))
            return None
        g = multihost_utils.process_allgather(a, tiled=True) if jax.process_count() > 1 else a
        if is_p0:
            if hasattr(g, "is_fully_addressable") and not g.is_fully_addressable:
                np_g = np.asarray(g.addressable_shards[0].data)
            else:
                np_g = np.asarray(g)
            return _np_to_pt(np_g)
        return None

    def _upload_and_rm(fp, blob_path):
        _upload_blob(bkt, fp, blob_path)
        if os.path.exists(fp):
            os.remove(fp)

    upload_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8) if is_p0 else None
    in_flight = []

    def queue_upload(fp, fn):
        while len(in_flight) >= 8:
            in_flight.pop(0).result()
        in_flight.append(upload_pool.submit(_upload_and_rm, fp, f"{gcs_prefix}/{fn}"))

    top_keys = [
        ("token_embedder.embedding", jnp.bfloat16),
        ("decoder.logits_dense.kernel", jnp.bfloat16),
        ("decoder.embedding_norm.scale", jnp.bfloat16),
        ("decoder.decoder_norm.scale", jnp.bfloat16),
    ]
    top_d = {}
    for k, dt in top_keys:
        v = gather_cpu(_get_nested(root, k), dt)
        if is_p0:
            top_d[k] = v
    if is_p0:
        fp = os.path.join(local_dir, "embed_head.safetensors")
        st_torch_save_file(top_d, fp)
        queue_upload(fp, "embed_head.safetensors")
    del top_d

    dec = root["decoder"]
    for i in range(40):
        L = dec[f"layers_{i}"]
        layer_d = {}

        def walk(node, prefix=""):
            for k, v in node.items():
                nk = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, nnx.Variable):
                    arr = v.get_value() if hasattr(v, "get_value") else v.value
                    dt = jnp.float32 if nk in ("mixer.A_log", "mixer.dt_bias") else jnp.bfloat16
                    gv = gather_cpu(arr, dt)
                    if is_p0:
                        layer_d[nk] = gv
                elif hasattr(v, "items"):
                    walk(v, nk)

        walk(L)
        if is_p0:
            assert len(layer_d) >= 7, f"guard: layer_{i:02d} only collected {len(layer_d)} keys!"
            fn = f"layer_{i:02d}.safetensors"
            fp = os.path.join(local_dir, fn)
            st_torch_save_file(layer_d, fp)
            queue_upload(fp, fn)
        del layer_d

    if is_p0:
        for fut in in_flight:
            fut.result()
        upload_pool.shutdown(wait=True)
        info = {"step": int(step), "gcs_prefix": gcs_prefix, "timestamp": time.time(), **(meta or {})}
        storage.Client().bucket(bkt).blob(f"{gcs_prefix}/READY.json").upload_from_string(json.dumps(info, indent=2))
        print(f"[SAVE_STACKED] Saved step {step} -> gs://{bkt}/{gcs_prefix} in {time.time()-t0:.1f}s", flush=True)
    jax.effects_barrier()
    return time.time() - t0


_ASYNC_SAVE_THREAD = None
_ASYNC_SAVE_ERR = []


def wait_pending_async_save():
    """Wait for any previous background multi-host GCS checkpoint upload to finish cleanly."""
    global _ASYNC_SAVE_THREAD, _ASYNC_SAVE_ERR
    if _ASYNC_SAVE_THREAD is not None:
        _ASYNC_SAVE_THREAD.join()
        _ASYNC_SAVE_THREAD = None
        if _ASYNC_SAVE_ERR:
            err = _ASYNC_SAVE_ERR.pop(0)
            raise RuntimeError(f"Previous async checkpoint save failed: {err}") from err


def save_maxtext_to_stacked_fast(
    model,
    gcs_prefix: str,
    step: int,
    meta: dict | None = None,
    local_dir: str = "/dev/shm/ckpt_save_fast",
    async_upload: bool = True,
    latest_blob_path: str | None = None,
    milestone_ready_path: str | None = None,
):
    """Multi-host sharded parallel + async background BF16 checkpoint save (batched PyTree allgather)."""
    global _ASYNC_SAVE_THREAD, _ASYNC_SAVE_ERR
    import threading
    from jax.experimental import multihost_utils

    bkt = _resolve_bucket()
    wait_pending_async_save()
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices(f"pre_save_step_{step}")

    t0 = time.time()
    rank = jax.process_index()
    n_procs = jax.process_count()
    is_p0 = rank == 0
    step_dir = os.path.join(local_dir, f"step_{step:04d}")
    os.makedirs(step_dir, exist_ok=True)

    state = nnx.state(model, nnx.Param)
    root = state["base"] if "base" in state else state

    owned_files: list[tuple[str, str]] = []

    def _to_host_pt(g):
        if hasattr(g, "is_fully_addressable") and not g.is_fully_addressable:
            np_g = np.asarray(g.addressable_shards[0].data)
        else:
            np_g = np.asarray(g)
        return _np_to_pt(np_g)

    top_keys = [
        ("token_embedder.embedding", jnp.bfloat16),
        ("decoder.logits_dense.kernel", jnp.bfloat16),
        ("decoder.embedding_norm.scale", jnp.bfloat16),
        ("decoder.decoder_norm.scale", jnp.bfloat16),
    ]
    top_sharded = {}
    top_d = {}
    for k, dt in top_keys:
        arr = _get_nested(root, k)
        a = arr.astype(dt) if arr.dtype != dt else arr
        if getattr(a, "is_fully_replicated", False):
            if is_p0:
                top_d[k] = _np_to_pt(np.asarray(a.addressable_shards[0].data))
        else:
            top_sharded[k] = a
    if top_sharded:
        g_top = multihost_utils.process_allgather(top_sharded, tiled=True) if n_procs > 1 else top_sharded
        if is_p0:
            for k, gv in g_top.items():
                top_d[k] = _to_host_pt(gv)
        del g_top
    del top_sharded
    if is_p0:
        fp = os.path.join(step_dir, "embed_head.safetensors")
        st_torch_save_file(top_d, fp)
        owned_files.append((fp, "embed_head.safetensors"))
    del top_d

    dec = root["decoder"]
    for i in range(40):
        owner = i % n_procs
        L = dec[f"layers_{i}"]
        layer_sharded = {}
        layer_d = {}

        def walk(node, prefix=""):
            for k, v in node.items():
                nk = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, nnx.Variable):
                    arr = v.get_value() if hasattr(v, "get_value") else v.value
                    dt = jnp.float32 if nk in ("mixer.A_log", "mixer.dt_bias") else jnp.bfloat16
                    a = arr.astype(dt) if arr.dtype != dt else arr
                    if getattr(a, "is_fully_replicated", False):
                        if rank == owner:
                            layer_d[nk] = _np_to_pt(np.asarray(a.addressable_shards[0].data))
                    else:
                        layer_sharded[nk] = a
                elif hasattr(v, "items"):
                    walk(v, nk)

        walk(L)
        if layer_sharded:
            g_layer = multihost_utils.process_allgather(layer_sharded, tiled=True) if n_procs > 1 else layer_sharded
            if rank == owner:
                for nk, gv in g_layer.items():
                    layer_d[nk] = _to_host_pt(gv)
            del g_layer
        del layer_sharded
        if rank == owner:
            assert len(layer_d) >= 7, f"guard: layer_{i:02d} only collected {len(layer_d)} keys!"
            fn = f"layer_{i:02d}.safetensors"
            fp = os.path.join(step_dir, fn)
            st_torch_save_file(layer_d, fp)
            owned_files.append((fp, fn))
        del layer_d

    stage_s = time.time() - t0

    def _upload_worker():
        t_up = time.time()
        try:
            client = storage.Client()
            bucket = client.bucket(bkt)

            def _up_one(pair):
                fp, fn = pair
                bucket.blob(f"{gcs_prefix}/{fn}").upload_from_filename(fp, timeout=300)
                try:
                    os.remove(fp)
                except OSError:
                    pass

            if owned_files:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(owned_files))) as ex:
                    for fut in concurrent.futures.as_completed([ex.submit(_up_one, pair) for pair in owned_files]):
                        fut.result()
            try:
                os.rmdir(step_dir)
            except OSError:
                pass

            bucket.blob(f"{gcs_prefix}/.host_done_{rank}.json").upload_from_string(
                json.dumps({"rank": rank, "files": len(owned_files), "up_s": round(time.time() - t_up, 1)})
            )
            if is_p0:
                deadline = time.time() + 600.0
                pending = set(range(n_procs))
                while pending and time.time() < deadline:
                    for r in list(pending):
                        if bucket.blob(f"{gcs_prefix}/.host_done_{r}.json").exists():
                            pending.discard(r)
                    if pending:
                        time.sleep(1.5)
                if pending:
                    raise TimeoutError(f"Timed out waiting for hosts {sorted(pending)} on step {step}")

                info = {"step": int(step), "gcs_prefix": gcs_prefix, "timestamp": time.time(), **(meta or {})}
                bucket.blob(f"{gcs_prefix}/READY.json").upload_from_string(json.dumps(info, indent=2))
                if latest_blob_path:
                    bucket.blob(latest_blob_path).upload_from_string(
                        json.dumps({"step": int(step), "gcs_prefix": gcs_prefix, "arm": (meta or {}).get("arm", "")})
                    )
                if milestone_ready_path:
                    bucket.blob(milestone_ready_path).upload_from_string(
                        json.dumps({"step": int(step), "gcs_prefix": gcs_prefix, "arm": (meta or {}).get("arm", "")})
                    )
                print(
                    f"[SAVE_FAST] Step {step} published -> gs://{bkt}/{gcs_prefix} "
                    f"(stage={stage_s:.1f}s, bg_upload={time.time()-t_up:.1f}s, hosts={n_procs})",
                    flush=True,
                )
        except Exception as e:
            _ASYNC_SAVE_ERR.append(e)
            print(f"[SAVE_FAST ERROR rank={rank} step={step}] {e}", flush=True)

    if async_upload:
        t = threading.Thread(target=_upload_worker, name=f"ckpt_upload_s{step}", daemon=True)
        t.start()
        _ASYNC_SAVE_THREAD = t
        if is_p0:
            print(f"[SAVE_FAST] Step {step} staged in {stage_s:.1f}s ({len(owned_files)} files/host); uploading async...", flush=True)
        return stage_s
    else:
        _upload_worker()
        if _ASYNC_SAVE_ERR:
            err = _ASYNC_SAVE_ERR.pop(0)
            raise err
        jax.effects_barrier()
        return time.time() - t0


def save_sharded_trainer_state(params, opt_state, gcs_prefix: str, step: int, local_dir: str = "/dev/shm/opt_save_v2"):
    """Stream sharded FP32 master params + Optax (mu, nu) in 8 bounded chunks/host so /dev/shm never fills."""
    from jax.experimental import multihost_utils

    t0 = time.time()
    bkt = _resolve_bucket()
    rank = jax.process_index()
    n_procs = jax.process_count()
    os.makedirs(local_dir, exist_ok=True)
    sub_pfx = f"{gcs_prefix}/trainer_state_n{n_procs}"
    bucket = storage.Client().bucket(bkt)

    all_items = []
    for idx, leaf in enumerate(jax.tree_util.tree_leaves(params)):
        all_items.append((f"p.{idx:05d}", leaf, True))
    for idx, leaf in enumerate(jax.tree_util.tree_leaves(opt_state)):
        all_items.append((f"o.{idx:05d}", leaf, hasattr(leaf, "addressable_shards")))

    n_chunks = 8
    chunk_sz = max(1, (len(all_items) + n_chunks - 1) // n_chunks)
    actual_chunks = 0
    for c_idx in range(0, len(all_items), chunk_sz):
        sub_items = all_items[c_idx : c_idx + chunk_sz]
        tensors = {}
        for pfx_k, leaf, has_sh in sub_items:
            if has_sh:
                if getattr(leaf, "is_fully_replicated", False):
                    tensors[f"{pfx_k}.rep"] = _np_to_pt(np.asarray(leaf.addressable_shards[0].data))
                else:
                    for sk, sh_obj in enumerate(leaf.addressable_shards):
                        tensors[f"{pfx_k}.s{sk}"] = _np_to_pt(np.asarray(sh_obj.data))
            else:
                tensors[f"{pfx_k}.rep"] = _np_to_pt(np.asarray(leaf))
        fn = f"rank_{rank:02d}_c{actual_chunks:02d}.safetensors"
        fp = os.path.join(local_dir, fn)
        st_torch_save_file(tensors, fp)
        del tensors
        bucket.blob(f"{sub_pfx}/{fn}").upload_from_filename(fp, timeout=600)
        if os.path.exists(fp):
            os.remove(fp)
        actual_chunks += 1

    if n_procs > 1:
        multihost_utils.sync_global_devices(f"opt_save_s{step}")
    if rank == 0:
        bucket.blob(f"{sub_pfx}/READY_OPT.json").upload_from_string(
            json.dumps({"step": int(step), "n_procs": int(n_procs), "n_chunks": actual_chunks, "ts": time.time()})
        )
        print(
            f"[OPT_SAVE] Saved sharded FP32 master + Adam state ({n_procs} hosts x {actual_chunks} chunks) -> gs://{bkt}/{sub_pfx} in {time.time()-t0:.1f}s",
            flush=True,
        )
    return time.time() - t0


def try_load_sharded_trainer_state(params, opt_state, gcs_prefix: str, local_dir: str = "/dev/shm/opt_load_v2"):
    """Restore exact sharded FP32 master params + Optax state across local shards per host."""
    bkt = _resolve_bucket()
    rank = jax.process_index()
    n_procs = jax.process_count()
    sub_pfx = f"{gcs_prefix}/trainer_state_n{n_procs}"
    b = storage.Client().bucket(bkt)
    rdy = b.blob(f"{sub_pfx}/READY_OPT.json")
    if not rdy.exists():
        return None
    meta = json.loads(rdy.download_as_text())
    n_chunks = int(meta.get("n_chunks", 0))
    t0 = time.time()
    os.makedirs(local_dir, exist_ok=True)
    c_files = (
        [f"rank_{rank:02d}_c{c:02d}.safetensors" for c in range(n_chunks)]
        if n_chunks > 0
        else [f"rank_{rank:02d}.safetensors"]
    )
    local_fps = []
    try:
        for fn in c_files:
            fp = os.path.join(local_dir, fn)
            b.blob(f"{sub_pfx}/{fn}").download_to_filename(fp)
            local_fps.append(fp)
        handles = [safe_open(fp, framework="pt", device="cpu") for fp in local_fps]
        key_to_h = {}
        for h in handles:
            for k in h.keys():
                key_to_h[k] = h

        p_leaves = jax.tree_util.tree_leaves(params)
        p_tdef = jax.tree_util.tree_structure(params)
        new_p_leaves = []
        for idx, old_l in enumerate(p_leaves):
            dt = np.dtype(old_l.dtype)
            rk = f"p.{idx:05d}.rep"
            if rk in key_to_h:
                arr = _pt_to_np(key_to_h[rk].get_tensor(rk)).astype(dt).reshape(old_l.shape)
                da = [jax.device_put(arr, s_obj.device) for s_obj in old_l.addressable_shards]
            else:
                da = [
                    jax.device_put(
                        _pt_to_np(key_to_h[f"p.{idx:05d}.s{sk}"].get_tensor(f"p.{idx:05d}.s{sk}"))
                        .astype(dt)
                        .reshape(s_obj.data.shape),
                        s_obj.device,
                    )
                    for sk, s_obj in enumerate(old_l.addressable_shards)
                ]
            new_p_leaves.append(jax.make_array_from_single_device_arrays(old_l.shape, old_l.sharding, da))

        o_leaves = jax.tree_util.tree_leaves(opt_state)
        o_tdef = jax.tree_util.tree_structure(opt_state)
        new_o_leaves = []
        for idx, old_o in enumerate(o_leaves):
            dt = np.dtype(old_o.dtype)
            rk = f"o.{idx:05d}.rep"
            if hasattr(old_o, "addressable_shards"):
                if rk in key_to_h:
                    arr = _pt_to_np(key_to_h[rk].get_tensor(rk)).astype(dt).reshape(old_o.shape)
                    da = [jax.device_put(arr, s_obj.device) for s_obj in old_o.addressable_shards]
                else:
                    da = [
                        jax.device_put(
                            _pt_to_np(key_to_h[f"o.{idx:05d}.s{sk}"].get_tensor(f"o.{idx:05d}.s{sk}"))
                            .astype(dt)
                            .reshape(s_obj.data.shape),
                            s_obj.device,
                        )
                        for sk, s_obj in enumerate(old_o.addressable_shards)
                    ]
                new_p_o = jax.make_array_from_single_device_arrays(old_o.shape, old_o.sharding, da)
                new_o_leaves.append(new_p_o)
            else:
                new_o_leaves.append(
                    jnp.asarray(_pt_to_np(key_to_h[rk].get_tensor(rk)).astype(dt).reshape(np.asarray(old_o).shape))
                )
        del handles, key_to_h
    finally:
        for fp in local_fps:
            if os.path.exists(fp):
                os.remove(fp)

    new_params = jax.tree_util.tree_unflatten(p_tdef, new_p_leaves)
    new_opt = jax.tree_util.tree_unflatten(o_tdef, new_o_leaves)
    if rank == 0:
        print(f"[OPT_LOAD] Restored exact FP32 master + warm Adam state from gs://{bkt}/{sub_pfx} in {time.time()-t0:.1f}s!", flush=True)
    return new_params, new_opt


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Pack HF OLMo 3.5 Small checkpoint into 41 stacked BF16 safetensors.")
    ap.add_argument("--mode", default="pack", choices=["pack"], help="CLI mode (default: pack)")
    ap.add_argument("--pack-hf", "--hf-gcs", dest="pack_hf", required=True, help="Local HF checkpoint dir or gs:// URI")
    ap.add_argument(
        "--gcs-prefix",
        "--stacked-gcs",
        dest="gcs_prefix",
        required=True,
        help="Destination GCS prefix (e.g. olmo35_posttrain/ckpt_c18_stacked) or gs://<bucket>/<prefix>",
    )
    ap.add_argument("--bucket", default=os.environ.get("OLMO35_GCS_BUCKET", ""), help="Target GCS bucket")
    args = ap.parse_args()
    if args.bucket:
        BUCKET_NAME = args.bucket
    pack_hf_to_stacked(args.pack_hf, args.gcs_prefix, bucket_name=args.bucket or None)
