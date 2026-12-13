# OLMo 3.5 Small (72.58B / 4.12B Active) Post-Training on Cloud TPU v4

Turnkey configs, verified runtime patches, and 3-stage post-training workers (`SFT`, `40K RLVR`, and `0-TPU Checkpoint Merging`) for running 40-layer `OLMo 3.5 Small` (`h269-joint-c18`) on Cloud TPU v4 (`gke-tpu-v4`, `31.75 GiB` JAX HBM and `16 MiB` VMEM per chip) as well as TPU v5p, v6e, and v7x.

## 1. Branches & Containers

- **MaxText:** `https://github.com/AI-Hypercomputer/maxtext` branch `olmo35-posttrain-v4` (includes native Cloud TPU v4 `RPAv2` + Megablox `vLLM-TPU` rollout patches in `maxtext.trainers.post_train.rl.train_rl_v4_pw`)
- **Tunix:** `https://github.com/google/tunix` branch `olmo35-tpu-v4` (cached on-device `jax.jit` weight resharding on Cloud TPU v4: `119.6 ms` Measured median warm sync, `9.56 s` cold sync across 32c)
- **Containers:**
  - `us-docker.pkg.dev/cloud-tpu-images/maxtext-images/tpu_post_training:0.2.6`
  - `us-docker.pkg.dev/cloud-tpu-v2-images/pathways/{server,proxy_server}:20261114-jax_0.11.0`

## 2. One-Time 41-File Stacked BF16 Checkpoint Conversion

Convert the 30,953-slice Hugging Face `h269-joint-c18` checkpoint once into 41 stacked BF16 safetensors (`embed_head.safetensors` + `layer_00..39.safetensors`, zero-padding vocabulary `100,278 -> 100,352`):

```bash
export OLMO35_GCS_BUCKET="YOUR_GCS_BUCKET"
python3 -m maxtext.trainers.post_train.olmo35_tpu.fast_ckpt_io \
  --mode pack \
  --hf-gcs gs://olmo-3p5-checkpoints/external/olmo-3p5-small/h269-joint-c18 \
  --stacked-gcs gs://${OLMO35_GCS_BUCKET}/olmo35_posttrain/ckpt_c18_stacked
```

*(Both `--mode pack --hf-gcs ... --stacked-gcs ...` and `--pack-hf <local_dir> --gcs-prefix <prefix>` are supported.)*

## 3. Three-Stage Post-Training Workflow on Cloud TPU v4

1. **Stage 1: Concise-`<think>` Factual QA SFT (+ 50% `c18` Self-Replay) or 64K Native SFT on `v4-128` (64 chips, `4x4x4`):**
   - Apply [`jobset_v4_128_sft_concise_think.yaml`](jobset_v4_128_sft_concise_think.yaml) (`rft_sft_worker.py --tpu-version v4 --cp 4 --ep 4 --mask-upto-endthink --freeze-router --replay-frac 0.50`) or run MaxText native 64K SFT with [`olmo35_small_v4_sft_64k.yml`](olmo35_small_v4_sft_64k.yml).
2. **Stage 2: `40K` Verifiable RL (`DAPO` Overlong Filter + `RLOO` + `Decoupled TIS / CISPO` + Group-Atomic Packing + Frozen Router):**
   - **Option 2A (Recommended high-throughput disaggregated RLVR):** Run the 64-chip (`v4-128`, `--cp 8 --ep 4`) or 128-chip (`v4-256`, `completions=32, 4x4x8`, `--cp 8 --ep 4`) Cloud TPU v4 trainer via [`jobset_v4_128_disagg_rlvr_40k_trainer.yaml`](jobset_v4_128_disagg_rlvr_40k_trainer.yaml) paired with disaggregated `vLLM` rollout workers (`disagg_rollout_worker.py`, `enable_prefix_caching=False`, `--no-bos`, `OLMOE3_UNPADDED_VOCAB=100278`):
     - On TPU v7x: `--tp 1 --ep 8 --dp 1 --async-vllm` (`795 tok/s/chip` Measured)
     - On TPU v5p / v6e: `--tp 8 --dp 1` (single-copy streaming weights `17.3 GiB/chip`)
     - On Cloud TPU v4 (`v4-16`, 8 chips `2x2x2`): `--tp 4 --ep 2 --dp 1` (`apply_tpu_v4_rl_patches()` activates `RPAv2` + `2x-Q` odd-head repeat + MaxText Megablox `gmm` + single-copy `16.9 GiB/chip` streaming load automatically)
   - **Option 2B (Co-located Cloud TPU v4 Pathways + Tunix):** Apply [`jobset_v4_128_pathways_tunix_rl.yaml`](jobset_v4_128_pathways_tunix_rl.yaml) launching `maxtext.trainers.post_train.rl.train_rl_v4_pw` with [`olmo35_small_v4_rl_pathways.yml`](olmo35_small_v4_rl_pathways.yml).
3. **Stage 3: `0`-TPU Orthogonal Checkpoint Merge (`Task Arithmetic` / `DARE-TIES`):**
   - Merge the frozen-router `40K` RLVR specialist and concise-`<think>` QA SFT donor on any `>= 64 GiB` `/dev/shm` CPU host:
   ```bash
   python3 -m maxtext.trainers.post_train.olmo35_tpu.public_checkpoint_merge \
     --bucket "${OLMO35_GCS_BUCKET}" \
     --method task_arithmetic \
     --base olmo35_posttrain/ckpt_c18_stacked \
     --donors olmo35_posttrain/runs/stage2_40k_rlvr_cispo/checkpoints/step_0024:1.00,olmo35_posttrain/runs/stage1_concise_think_qa_sft/checkpoints/step_0030:0.22 \
     --out olmo35_posttrain/runs/stage3_merged_ta_a22/checkpoints/step_0024
   ```

## 4. Verified Cloud TPU v4 Runtime Flags

- **`TPU_MEGACORE=megacore_dense`** and **`--xla_tpu_scoped_vmem_limit_kib=16384`** (`sa_block_*=256`, `megablox=true`, `moe_fused_swiglu_gmm=false`).
- **`--xla_tpu_max_hbm_size_mib=24000`** on 64c `v4-128` (`18000` on 32c; `26000` on 128c `v4-256`) so XLA caps unrolled 40-layer (`scan_layers=false`) HLO temporaries below available HBM (`13.91 GiB` Measured at `1,024` tok/chip; `18.86 GiB` at `2,048` tok/chip).
- **`kda_pallas_fused=false`, `moe_topk_pallas=false`, `kda_flat_head_layout=false`, `kda_inverse_precision=high`** on 40-layer `head_dim=256` `OLMo 3.5 Small` (prevents TPU v4 BarnaCore `0x0x0_BC0` interrupts).
- **`--megascale_use_numa_aware_threadpool=false --megascale_use_numa_aware_block_allocator=false`** in `pathways-worker` `args:` for multi-slice GKE Pathways DCN jobs (avoids Megascale `numa_node = -1` crash on GKE virtual NICs), with `>= 128 GiB` RAM on `pathways-head`.
