# OLMo 3.5 Small (72.58B / 4.12B Active) Post-Training on Cloud TPU v4

Turnkey configs, runtime patches, and 3-stage post-training workers (`SFT`, `40K RLVR`, and `0-TPU Checkpoint Merging`) for running 40-layer `OLMo 3.5 Small` (`h269-joint-c18`) performantly on Cloud TPU v4 (`gke-tpu-v4`, `30.75 GiB` usable JAX HBM and `16 MiB` VMEM per chip) as well as TPU v5p, v6e, and v7x.

## 1. Branches & Containers

- **MaxText:** `https://github.com/AI-Hypercomputer/maxtext` branch `olmo35-posttrain-v4` (built on `olmo35-rl-poc` + `olmo35-sft`)
- **Tunix:** `https://github.com/google/tunix` branch `olmo35-tpu-v4` (adds cached on-device `jax.jit` Pathways resharding on Cloud TPU v4)
- **Containers:**
  - `us-docker.pkg.dev/cloud-tpu-images/maxtext-images/tpu_post_training:0.2.6`
  - `us-docker.pkg.dev/cloud-tpu-v2-images/pathways/{server,proxy_server}:20261114-jax_0.11.0`

## 2. One-Time 41-File Stacked BF16 Checkpoint Conversion (18.6x Faster Load)

Convert the 30,953-slice Hugging Face `h269-joint-c18` checkpoint once into 41 stacked BF16 safetensors (`embed_head.safetensors` + `layer_00..39.safetensors`, zero-padding vocabulary `100,278 -> 100,352`):

```bash
export OLMO35_GCS_BUCKET="YOUR_GCS_BUCKET"
python3 -m maxtext.trainers.post_train.olmo35_tpu.fast_ckpt_io \
  --mode pack \
  --hf-gcs gs://olmo-3p5-checkpoints/external/olmo-3p5-small/h269-joint-c18 \
  --stacked-gcs gs://${OLMO35_GCS_BUCKET}/olmo35_posttrain/ckpt_c18_stacked
```

## 3. Three-Stage Post-Training Workflow on Cloud TPU v4

1. **Stage 1 — Concise-`<think>` Factual QA SFT (+ 50% `c18` Self-Replay) or 64K Native SFT on `v4-128` (64 chips, `4x4x4`):**
   - Apply [`jobset_v4_128_sft_concise_think.yaml`](jobset_v4_128_sft_concise_think.yaml) (`rft_sft_worker.py --tpu-version v4 --mask-upto-endthink --freeze-router --replay-frac 0.50`) or run MaxText native 64K SFT with [`olmo35_small_v4_sft_64k.yml`](olmo35_small_v4_sft_64k.yml).
2. **Stage 2 — `40K` Verifiable RL (`DAPO` Overlong Filter + `RLOO` + `Decoupled TIS / CISPO` + Group-Atomic Packing + Frozen Router):**
   - **Option 2A (Recommended high-throughput disaggregated RLVR):** Run the 64-chip (`v4-128`) or 128-chip (`v4-256`) Cloud TPU v4 trainer via [`jobset_v4_128_disagg_rlvr_40k_trainer.yaml`](jobset_v4_128_disagg_rlvr_40k_trainer.yaml) paired with disaggregated `vLLM` rollout workers (`disagg_rollout_worker.py`, `enable_prefix_caching=False`, `--no-bos`, `OLMOE3_UNPADDED_VOCAB=100278`).
   - **Option 2B (All-TPU-v4 Pathways + Tunix):** Apply [`jobset_v4_128_pathways_tunix_rl.yaml`](jobset_v4_128_pathways_tunix_rl.yaml) launching `maxtext.trainers.post_train.rl.train_rl_v4_pw` with [`olmo35_small_v4_rl_pathways.yml`](olmo35_small_v4_rl_pathways.yml).
3. **Stage 3 — `0`-TPU Orthogonal Checkpoint Merge (`Task Arithmetic` / `DARE-TIES`):**
   - Merge the frozen-router `40K` RLVR specialist and concise-`<think>` QA SFT donor (`cos ~ 0.0008`) on any `>= 64 GiB` `/dev/shm` CPU host:
   ```bash
   python3 -m maxtext.trainers.post_train.olmo35_tpu.public_checkpoint_merge \
     --bucket "${OLMO35_GCS_BUCKET}" \
     --method task_arithmetic \
     --base olmo35_posttrain/ckpt_c18_stacked \
     --donors olmo35_posttrain/runs/stage2_40k_rlvr_cispo/checkpoints/step_0024:1.00,olmo35_posttrain/runs/stage1_concise_think_qa_sft/checkpoints/step_0030:0.22 \
     --out olmo35_posttrain/runs/stage3_merged_ta_a22/checkpoints/step_0024
   ```
