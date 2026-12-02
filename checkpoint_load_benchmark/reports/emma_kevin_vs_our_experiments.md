# Emma & Kevin's `safetensors_dynamic` Experiments vs. Our Suite

> **Snapshot:** 2026-11-25 (verified against `CIeNET-International/ml-auto-solutions-3@c3941109e`, Google Doc `1W_445dDc8Hcaj7pGSZnV349bTlgqnkaH_ZCrz72Ptrk`, Chat thread `AAQA8IZ_UOY/RYzPBA2ii7U`, and `gs://ml-auto-solutions/output/` logs)

Emma Lien (`emmalien`) and Kevin Yen (`yenke`) are building the **continuous E2E regression Airflow DAG** in `ml-auto-solutions` (`maxtext_e2e_tpu_safetensors_dynamic`), whereas our work on `docs/checkpoint-load-benchmark` + **PRs #6398 / #6353 / #6354** is the **dedicated 4-platform (`v7x`, `v6e`, `v5p`, `v5e`), 21-model (`0.6B–1600B`) load-time/memory benchmark and upstream MaxText loader fixes**. The timing discrepancies they hit on `qwen3-30b-a3b` come directly from differences in GCS bucket region, Docker image age (`2026-11-09`), and missing `EPATH_USE_TF=false` / `safetensors_dynamic_streaming=true`.

---

## 1. Where Emma & Kevin Conduct Their Experiments

| Resource | Exact Location / Identifier |
| :--- | :--- |
| **GitHub Repo & Branch** | `CIeNET-International/ml-auto-solutions-3` (fork of `GoogleCloudPlatform/ml-auto-solutions`), branch [`maxtext/user/kevin/safetensors-dynamic-e2e`](https://github.com/CIeNET-International/ml-auto-solutions-3/tree/maxtext/user/kevin/safetensors-dynamic-e2e) (commit `c3941109e` on `2026-11-25`, plus Emma's `maxtext/user/emma/v6e-migration`) |
| **Core Files** | `dags/multipod/maxtext_e2e_tpu_safetensors_dynamic.py` (DAG & `TEST_SPECS`) and `dags/multipod/util/safetensors_util.py` (`prestage`, `summarize_stages`, `compare`) |
| **Airflow / Cloud Composer** | `us-east1` Composer environment (`06ba93284e31466eb62067a2f46710a7-dot-us-east1.composer.googleusercontent.com`), DAG `maxtext_e2e_tpu_safetensors_dynamic` (`schedule=None` — triggered manually via UI/CLI) |
| **Workload Launcher** | XLML `gcluster` (`use_gcluster=True`, `WORKLOAD_PROVISION_TIMEOUT = 4h`, mounting `/dev/shm` at `/mnt/shm`) |
| **TPU GKE Clusters Used** | • **Current (`Nov 24–25`):** `bodaborg-v6e-nap` (`cloud-tpu-shared-capacity`, **`southamerica-west1`**, namespace `default`, queue `default`, slices `v6e-8`, `v6e-16`, `v6e-64`) + CPU prestage cluster `CPU_N2_HIGHMEM_64_CLUSTER`<br>• **Earlier (`Nov 17–20`):** `bodaborg-tpu7x-nap` (`us-central1`, `tpu7x-8`, `tpu7x-32`)<br>• **Initial (`Oct 27 – Nov 16`):** `v5p` (`europe-west4`, `v5p-8`, `v5p-16`, `v5p-32`) |
| **GCS Cache & Results** | **`gs://ml-auto-solutions/output/`** (**`US` multi-region** bucket):<br>• Shared HF cache: `gs://ml-auto-solutions/output/hf_safetensors_cache/<org>_<repo>/`<br>• Per-run outputs & logs: `gs://ml-auto-solutions/output/<model>/safetensors_compare/<topology>/<run_name>/` (`stage_timings.json`, `comparison_report.json`, `logs/*.log`)<br>• *(Ad-hoc regional test `p1-v6e-reg-*`: Kevin pointed `load_parameters_path` at our `gs://mesa-maxtext-southamerica-west1/mesa-bench-v2/hf_cache/...`)* |
| **Design & Planning Docs** | • Shared Benchmark & v6e Rollout Doc (`1W_445dDc8Hcaj7pGSZnV349bTlgqnkaH_ZCrz72Ptrk`, Tab 2)<br>• Kevin's DAG Design Doc (`1EAdulnqmckbXf9uqjX_LLmlQA5El276DZqRBpbavOkU`) |

---

## 2. How Emma & Kevin Run Their Experiments

When Emma and Kevin mention **"DAG runs"** vs. **"manual runs"**, they use two execution paths:

1. **Manual-Trigger Composer DAG Runs (`manual__...`):**
   - Because `schedule=None`, they manually trigger `maxtext_e2e_tpu_safetensors_dynamic` in Cloud Composer with JSON parameters (`run_mode`: `"e2e_only"` or `"compare"`, `run_name`, `docker_image`, `force_hf_download`).
   - A single trigger fans out **all 8 Phase-1 task groups in parallel** (`qwen3-0.6b`, `gemma2-2b`, `qwen3-30b-a3b`, `llama3.1-70b` × `1` and `2` slices).
2. **Standalone Manual CLI / `gcluster` Runs (Outside Composer):**
   - To debug a single model or estimate memory/timing without running the full DAG, Emma and Kevin submit standalone `gcluster` / GKE jobs directly from their workstations using `maxtext.trainers.pre_train.train` (or `train_compile.py` for AOT sizing):
     - *Emma's manual benchmark (`Appendix D` of the Google Doc):* Ran `2 × v6e-64` `llama3.1-70b` (`safetensors_dynamic` warm cache, image `maxtext_jax_stable:2026-11-12`, `111.65s` total load).
     - *Kevin's manual debug runs (`Nov 16–25` in GCS):* Isolated `qwen3-30b-a3b` single-job tests such as `q30-1host-1116c` (`1x_v5p_8`), `q30-nojaxdist-1118` (`1x_v7x_8`), `p1-v6e-q30-regional-1124` (pointing at our regional `southamerica-west1` bucket), and `v6e-8` 1-process `opt_type=sgd` / `p1-v6e-regall-q30-1proc-*` tests.

### Key Mechanics of Their Runner
- **Inline Script Injection:** `safetensors_util.py` zlib-compresses and base64-encodes its own source onto the pod command line (`stage_remote_util_cmd`), unpacking `/tmp/safetensors_util.py` at container startup instead of mounting a benchmark repo tarball.
- **Loads via Full `train.py` (`steps=2`):** Every load test invokes `python3 -m maxtext.trainers.pre_train.train` on `allenai/c4` (`per_device_batch_size=1`, `max_target_length=2048`, `steps=2`, `enable_checkpointing=true`, `async_checkpointing=false`).
- **4-Way `compare` Mode:** Spawns **three separate TPU jobs per spec** (`safetensors-dyn`, `to-mt`, and `cmp-ckpt`). In `compare` mode, `safetensors-dyn` also writes full Orbax checkpoints at Step 0 and Step 1 to GCS so `cmp-ckpt` can compare: (1) in-memory weights, (2) Step-0 Orbax checkpoints, (3) Step-1 trained Orbax checkpoints, and (4) per-step training losses.
- **Stage Timing Extraction:** `summarize_stages` regex-parses MaxText's log lines (`[1/3] Mappings derived`, `[2/3] Distributed Sharded GCS load`, `[3/3] CPU Transformations`) from `/tmp/safetensors_dynamic.log` and reads `.safetensors` 8-byte JSON headers in GCS to record `hf_checkpoint` dtypes.

---

## 3. Key Differences Between Emma & Kevin's Experiments and Ours

| Dimension | Emma & Kevin (`ml-auto-solutions` DAG / Manual) | Our Suite ([`../REPRODUCE.md`](../REPRODUCE.md) + PRs #6398 / #6353 / #6354) | Practical Impact |
| :--- | :--- | :--- | :--- |
| **1. Primary Purpose** | Automated CI E2E training + parity regression DAG (phased rollout: 4 models → 14 → 21) | Pure load-time & memory benchmark across **all 21 models** + **upstream MaxText root-cause fixes** | Complementary: ours isolates pure loader performance & fixes MaxText bugs; theirs gates CI training regressions. |
| **2. MaxText Code Version** | Pinned to `MAXTEXT_TPU_JAX_STABLE` (`b89527949` from **`2026-11-09`** in Nov 24 `v6e` runs) | Latest `origin/main` (`023295c2e`) + **PR #6398** + **PR #6353** + **PR #6354** (`e368037ac`) via deterministic code tarball | Their image predates **`hf_streaming_load` (`#5590`)**, `#5806`, `#6353` (HBM fix), `#6354` (Orbax RAM cap), and `#6398` (`FP8`/`MXFP4` dequant). |
| **3. GCS Bucket Region** | Single **`US` multi-region** bucket (`gs://ml-auto-solutions`) read from `southamerica-west1` (`v6e`) & `europe-west4` (`v5p`) | **Co-located regional buckets** (`us-central1` for `v7x`, `southamerica-west1` for `v6e`, `europe-west4` for `v5p`/`v5e`) | **10.2x difference on `qwen3-30b-a3b` (`v6e`):** `2,638.9s` (`US` bucket) vs. `259.2s` (regional bucket) in Kevin's own logs. |
| **4. `EPATH_USE_TF` & GCS Reader** | `EPATH_USE_TF` unset → Orbax `epath` defaults to **`tf.io.gfile`** (multi-MB C++ read-ahead on every small range read) | Sets **`EPATH_USE_TF=false`** + thread-safe `no_gcs_read_ahead()` + `SafetensorsReader` (`gcsfs` coalesced streaming) | Prevents massive read-ahead amplification and Host RAM OOMs (`v5e` `16x16`) on unfused MoE models (`18,867` tiny tensors in `qwen3-30b-a3b`). |
| **5. Streaming Loader (`safetensors_dynamic_streaming`)** | Always `False` (flag not present in `2026-11-09` image) | Tested **both `False` and `True`** (`<= 4 GiB/host` overlapped layer streaming) | `streaming=True` speeds up MoE loads by **`3.5x–6.3x`** (`gpt-oss-20b`: `352s` → `55.7s`; `deepseek4-284b`: `480.1s` on 32 chips). |
| **6. Workload Overhead & HBM Footprint** | Runs full `pre_train.train` (`steps=2` on C4 + optimizer states + XLA train compile + Orbax saves) | Isolates checkpoint loading (`from_pretrained` / `load_safetensors_dynamic_state`) in a fresh process with empty XLA cache | Training allocates ~`3x–4x` weight HBM (forcing `llama3.1-70b` onto `v6e-64` and blocking `gpt-oss-120b` on `v6e-64`), whereas pure load fits `284B` in `23.6 GB/dev` on 32 chips. |
| **7. `to_maxtext` Baseline Execution** | Runs inside **TPU Pod 0** (`/mnt/shm` download from HF Hub + CPU `to_maxtext` while TPU chips sit idle) | Dedicated 3-stage pipeline: cold regional HF→GCS (`Step 1`) + CPU `to_maxtext` (`Step 2`, with PR #6354) + TPU Orbax restore (`Step 3`) | Cleanly separates HF network variance, CPU conversion RAM/time, and warm Orbax TPU restore time. |
| **8. Parity Verification** | Spawns a **3rd TPU job (`cmp-ckpt`)** reading saved Step-0 and Step-1 Orbax checkpoints from GCS | Shard-local in-memory `blake2b` / `jnp.array_equal` verification across all addressable shards + forward-pass logits | Zero extra multi-TB Orbax GCS writes and zero extra TPU jobs needed to prove 100% bit-exact weight parity. |
| **9. Quantized DeepSeek (`284B` / `671B` / `1600B`)** | Blocked / undecided (`Open question #4`: official HF checkpoints are `FP8` / `MXFP4`) | **Solved on-the-fly in PR #6398** (`FP8` + `MXFP4` + `F8_E8M0` → `BF16` directly in `safetensors_dynamic`) | Eliminates offline `582 GB – 3.2 TB` CPU dequantization (`Step 1b`) with `224/224` byte-exact weight parity on 32 `tpu7x` devices. |
| **10. Scope & Repetitions Executed** | 8 models (`0.6B–70B`) on `v7x`/`v6e`/`v5p`, `scan_layers=True` only, single runs | **21 models (`0.6B–1600B`)** × **`scanned` & `unscanned`** × **4 platforms (`v7x`, `v6e`, `v5p`, `v5e`)** (`516` planned rows, 3-rep medians on Tier A) | Captures `unscanned` vs. `scanned` crossover points and >200B Host RAM / HBM capacity walls across all 4 TPU generations. |

---

## 4. Concrete Proof from Kevin's Own `qwen3-30b-a3b` Logs vs. Ours

Comparing the exact same model (**`qwen3-30b-a3b`**, `scan_layers=True`, `61.1 GB` BF16, `18,867` tensors) on **`bodaborg-v6e-nap` (`southamerica-west1`)**:

| Run | Setup | `[2/3] GCS Read` | `[3/3] Transform` | Total Dynamic Load | Why |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Kevin `p1-v6e-cmp-1124`** (`1x v6e-16`, 4 hosts) | `2026-11-09` image, `gs://ml-auto-solutions` (`US` bucket), no `EPATH_USE_TF=false` | **`2,638.9s`** | `19.8s` | **`2,658.7s` (44.3m)** | `18,867` small ranged reads × ~140 ms `US`→South America RTT + `tf.io.gfile` read-ahead. |
| **Kevin `p1-v6e-reg-cmp-1124`** (`1x v6e-16`, 4 hosts) | Same `2026-11-09` image, pointed at **our** regional `southamerica-west1` bucket | **`259.2s`** | `20.0s` | **`279.2s` (4.7m)** | Co-located regional GCS alone gives a **10.2x speedup** (`3.68x` faster than `to_maxtext`). |
| **Our Benchmark `v2`** (`1x v6e-8`, 1 host, 3-rep median) | Regional `southamerica-west1` bucket + `EPATH_USE_TF=false` | **`115.3s`** | `17.8s` | **`133.1s` (2.2m)** | **`5.21x` faster** than `to_maxtext` (`693.9s` incl. convert) and **`3.51x` faster** than warm Orbax restore (`467.2s`). |

### Actionable Fixes for Emma & Kevin's DAG
1. Stage `hf_safetensors_cache` in a **regional bucket matching each TPU cluster** (not `gs://ml-auto-solutions` in `US`; even in Kevin's `p1-v6e-regall-*-1125` runs, `hf-to-gcs` still wrote to `gs://ml-auto-solutions/output/hf_safetensors_cache/...`).
2. Add `export EPATH_USE_TF=false` to `safetensors_dynamic_cmds` in `maxtext_e2e_tpu_safetensors_dynamic.py`.
3. Refresh `MAXTEXT_TPU_JAX_STABLE` (or test against `docs/checkpoint-load-benchmark`) and pass `safetensors_dynamic_streaming=true` for MoE / >200B models — which also unblocks their **Phase 3 DeepSeek (`FP8`/`MXFP4`)** open question via **PR #6398**.
