#!/usr/bin/env python3
"""Ultra-fast pre-stacked 41-file BF16 safetensors I/O for OLMo 3.5 Small (72.6B, 40L, 256E).
Replaces 30,953 tiny per-expert HF slices (175s load) with 41 layer-stacked BF16 files (~6-10s load/save on ANY TPU mesh!).
"""
import concurrent.futures
import json
import os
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


def _get_wi_token():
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

        # Shuffle file order per pod to spread GCS object hotspots across 41 shards!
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
                # Commit immediately per file so completed shards survive any later 429!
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
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(_dl, fn) for fn in rem]):
                fut.result()


def _pt_to_np(t: torch.Tensor) -> np.ndarray:
    """Zero-copy CPU BF16/FP32 torch.Tensor -> numpy array (eliminates TPU-0 roundtrip!)."""
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def _download_blob(bucket_name, blob_path, local_path):
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        return
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    tmp = local_path + f".tmp.{os.getpid()}"
    storage.Client().bucket(bucket_name).blob(blob_path).download_to_filename(tmp)
    os.replace(tmp, local_path)


def _upload_blob(bucket_name, local_path, blob_path):
    storage.Client().bucket(bucket_name).blob(blob_path).upload_from_filename(local_path)


def pack_hf_to_stacked(hf_dir: str, gcs_prefix: str, local_out: str = "/dev/shm/ckpt_c18_stacked"):
    """One-time conversion of h269-joint-c18 HF safetensors -> 41 stacked BF16 files + GCS upload."""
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
    _upload_blob(BUCKET_NAME, top_path, f"{gcs_prefix}/embed_head.safetensors")
    os.remove(top_path)
    print(f"[PACK] Uploaded embed_head.safetensors ({time.time()-t0:.1f}s)", flush=True)

    # 2. All 40 layers (stream: stack -> save -> upload -> delete so peak scratch <= 15 GB!)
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
            # Keep A_log and dt_bias in FP32 for exact KDA decay numerics!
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
        _upload_blob(BUCKET_NAME, lp, f"{gcs_prefix}/{fn}")
        os.remove(lp)
        if i % 8 == 0 or i == 39:
            print(f"[PACK] Streamed layer {i:02d}/39 ({time.time()-t0:.1f}s)", flush=True)
        return fn

    print(f"[PACK] Streaming 40 layers -> gs://{BUCKET_NAME}/{gcs_prefix} (peak scratch <= 15 GB) ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        layer_fns = list(ex.map(build_and_upload_layer, range(40)))
    # Write READY marker
    storage.Client().bucket(BUCKET_NAME).blob(f"{gcs_prefix}/READY.json").upload_from_string(
        json.dumps({"files": 1 + len(layer_fns), "pack_s": round(time.time() - t0, 1)})
    )
    print(f"[PACK] DONE! Uploaded 41 stacked BF16 files in {time.time()-t0:.1f}s", flush=True)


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
    """Load 41 stacked BF16 files from GCS -> sharded MaxText OLMoE3 model on ANY mesh (zero-copy CPU PT -> TPU!)."""
    t0 = time.time()
    os.makedirs(local_dir, exist_ok=True)
    fnames = ["embed_head.safetensors"] + [f"layer_{i:02d}.safetensors" for i in range(40)]
    _fast_download_prefix(BUCKET_NAME, gcs_prefix, fnames, local_dir, max_workers=32)
    dl_s = time.time() - t0

    state = nnx.state(model, nnx.Param)
    root = state["base"] if "base" in state else state

    # Sharded zero-unsharded-HBM load: slices each shard directly from CPU numpy onto target TPU core!
    # CRITICAL (JAX 0.11): Return plain host NumPy arrays (NEVER jnp.asarray!) inside make_array_from_callback!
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


def _np_to_pt(arr: np.ndarray) -> torch.Tensor:
    """Zero-copy CPU numpy (incl. ml_dtypes.bfloat16) -> CPU torch.Tensor for multi-host safe safetensors save."""
    a = np.ascontiguousarray(arr)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(a)


def save_maxtext_to_stacked(model, gcs_prefix: str, step: int, meta: dict | None = None,
                            local_dir: str = "/dev/shm/ckpt_save_tmp"):
    """Multi-host safe streaming layer-by-layer BF16 checkpoint save to GCS (peak /dev/shm <= 15 GB, zero HBM spike!)."""
    t0 = time.time()
    is_p0 = (jax.process_index() == 0)
    if is_p0:
        os.makedirs(local_dir, exist_ok=True)
    state = nnx.state(model, nnx.Param)
    root = state["base"] if "base" in state else state

    from jax.experimental import multihost_utils
    def gather_cpu(arr, out_dtype):
        # Cast to BF16/target dtype BEFORE all-gather so ICI/HBM transfer is 2x smaller for FP32 master weights!
        a = arr.astype(out_dtype) if arr.dtype != out_dtype else arr
        # Fast path for replicated non-expert weights: read local shard 0 directly (avoids ~900 tiny collectives!)
        if getattr(a, "is_fully_replicated", False):
            if is_p0:
                return _np_to_pt(np.asarray(a.addressable_shards[0].data))
            return None
        g = multihost_utils.process_allgather(a, tiled=True) if jax.process_count() > 1 else a
        if is_p0:
            # Handle both numpy arrays and multi-host replicated jax.Arrays safely (fix!)
            if hasattr(g, "is_fully_addressable") and not g.is_fully_addressable:
                np_g = np.asarray(g.addressable_shards[0].data)
            else:
                np_g = np.asarray(g)
            return _np_to_pt(np_g)
        return None

    def _upload_and_rm(fp, blob_path):
        _upload_blob(BUCKET_NAME, fp, blob_path)
        if os.path.exists(fp):
            os.remove(fp)

    upload_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8) if is_p0 else None
    in_flight = []
    def queue_upload(fp, fn):
        # Keep at most 8 files (~28 GB) on /dev/shm at any time!
        while len(in_flight) >= 8:
            in_flight.pop(0).result()
        in_flight.append(upload_pool.submit(_upload_and_rm, fp, f"{gcs_prefix}/{fn}"))

    # Top tensors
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

    # Layers
    dec = root["decoder"]
    for i in range(40):
        L = dec[f"layers_{i}"]
        layer_d = {}
        def walk(node, prefix=""):
            for k, v in node.items():
                nk = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, nnx.Variable):  # fix: NEVER check hasattr(v, "value") (State["attention"] has child "value"!)
                    arr = v.get_value() if hasattr(v, "get_value") else v.value
                    dt = jnp.float32 if nk in ("mixer.A_log", "mixer.dt_bias") else jnp.bfloat16
                    gv = gather_cpu(arr, dt)
                    if is_p0:
                        layer_d[nk] = gv
                elif hasattr(v, "items"):  # Handles both dict AND flax.nnx.State (fix!)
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
        storage.Client().bucket(BUCKET_NAME).blob(f"{gcs_prefix}/READY.json").upload_from_string(json.dumps(info, indent=2))
        print(f"[SAVE_STACKED] Saved step {step} -> gs://{BUCKET_NAME}/{gcs_prefix} in {time.time()-t0:.1f}s", flush=True)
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
    """Multi-host sharded parallel + async background BF16 checkpoint save (245s -> ~15s blocking!).

    Every host participates in JAX all-gather collectives, but only host `(idx % n_procs)` serializes
    and uploads its ~5 layers (~18 GB/host on a 32-chip/8-host slice = 8x NIC throughput). When
    `async_upload=True`, TPU training resumes immediately after local /dev/shm staging while a
    background thread finishes GCS upload + READY.json / latest.json / milestone pointer publication.
    """
    global _ASYNC_SAVE_THREAD, _ASYNC_SAVE_ERR
    import threading
    from jax.experimental import multihost_utils

    # Ensure previous async upload finished across all hosts before reusing /dev/shm staging
    wait_pending_async_save()
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices(f"pre_save_step_{step}")

    t0 = time.time()
    rank = jax.process_index()
    n_procs = jax.process_count()
    is_p0 = (rank == 0)
    step_dir = os.path.join(local_dir, f"step_{step:04d}")
    os.makedirs(step_dir, exist_ok=True)

    state = nnx.state(model, nnx.Param)
    root = state["base"] if "base" in state else state

    def gather_for_owner(arr, out_dtype, owner_rank: int):
        a = arr.astype(out_dtype) if arr.dtype != out_dtype else arr
        if getattr(a, "is_fully_replicated", False):
            if rank == owner_rank:
                return _np_to_pt(np.asarray(a.addressable_shards[0].data))
            return None
        g = multihost_utils.process_allgather(a, tiled=True) if n_procs > 1 else a
        if rank == owner_rank:
            if hasattr(g, "is_fully_addressable") and not g.is_fully_addressable:
                np_g = np.asarray(g.addressable_shards[0].data)
            else:
                np_g = np.asarray(g)
            return _np_to_pt(np_g)
        return None

    owned_files: list[tuple[str, str]] = []

    # 1. Embed + head -> host 0
    top_keys = [
        ("token_embedder.embedding", jnp.bfloat16),
        ("decoder.logits_dense.kernel", jnp.bfloat16),
        ("decoder.embedding_norm.scale", jnp.bfloat16),
        ("decoder.decoder_norm.scale", jnp.bfloat16),
    ]
    top_d = {}
    for k, dt in top_keys:
        v = gather_for_owner(_get_nested(root, k), dt, owner_rank=0)
        if is_p0:
            top_d[k] = v
    if is_p0:
        fp = os.path.join(step_dir, "embed_head.safetensors")
        st_torch_save_file(top_d, fp)
        owned_files.append((fp, "embed_head.safetensors"))
    del top_d

    # 2. 40 layers -> sharded round-robin across all hosts (i % n_procs)
    dec = root["decoder"]
    for i in range(40):
        owner = i % n_procs
        L = dec[f"layers_{i}"]
        layer_d = {}

        def walk(node, prefix=""):
            for k, v in node.items():
                nk = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, nnx.Variable):
                    arr = v.get_value() if hasattr(v, "get_value") else v.value
                    dt = jnp.float32 if nk in ("mixer.A_log", "mixer.dt_bias") else jnp.bfloat16
                    gv = gather_for_owner(arr, dt, owner_rank=owner)
                    if rank == owner:
                        layer_d[nk] = gv
                elif hasattr(v, "items"):
                    walk(v, nk)

        walk(L)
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
            bucket = client.bucket(BUCKET_NAME)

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

            # Signal this host's shard uploads are complete
            bucket.blob(f"{gcs_prefix}/.host_done_{rank}.json").upload_from_string(
                json.dumps({"rank": rank, "files": len(owned_files), "up_s": round(time.time() - t_up, 1)})
            )
            if is_p0:
                # Wait for all hosts' done markers before publishing READY.json / latest.json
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
                    # Zero-copy milestone pointer directly to immutable ckpts/step_NNNN!
                    bucket.blob(milestone_ready_path).upload_from_string(
                        json.dumps({"step": int(step), "gcs_prefix": gcs_prefix, "arm": (meta or {}).get("arm", "")})
                    )
                print(
                    f"[SAVE_FAST] Step {step} published -> gs://{BUCKET_NAME}/{gcs_prefix} "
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


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-hf", required=True)
    ap.add_argument("--gcs-prefix", required=True)
    args = ap.parse_args()
    pack_hf_to_stacked(args.pack_hf, args.gcs_prefix)
