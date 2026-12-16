# OLMo-3 & OLMo 3.5 Training Launchers

> **OLMo 3.5 Multimodal & 256K Mid-Training (`agagik-olmo35-midtraining`):** See
> [`README_olmo35_midtraining.md`](./README_olmo35_midtraining.md) for the complete 3-stage mid-training guide
> (`8K Bridge` -> `8K Joint` -> `256K Unified Text MT + Long-Context + Vision`), DCP <-> Orbax checkpoint conversion,
> `.npz` batch export, and `olmo_grain` `8K` chunk-boundary masking instructions. For OLMo 3.5 Small `8K` pretraining
> on TPU v4 `8x8x48`, see [`README_v4_8x8x48.md`](./README_v4_8x8x48.md).

End-to-end launchers for reproducing AI2's [OLMo-3-1025-7B](https://huggingface.co/allenai/Olmo-3-1025-7B)
stage-1 pretraining in MaxText. Hyperparameters mirror OLMo-core's
[`OLMo-3-1025-7B-pretrain-1.py`](https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo3/OLMo-3-1025-7B-pretrain-1.py):
global batch ≈4M tokens, peak LR 3e-4 cosine to 0.1×, 2k warmup, β=(0.9, 0.95),
ε=1e-8, WD 0.1, grad-clip 1.0, z-loss 1e-5, logits in fp32, skip-step-on-spike.

## Scripts

| Script                   | Purpose                                                                                                                                                              |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run_olmo3_7b_stage1.sh` | Direct host launcher. Used by the XPK wrapper inside the runner image; also usable standalone for single-host smoke tests.                                           |
| `xpk_olmo3_7b_stage1.sh` | XPK wrapper for multi-host TPU clusters. Modes: `submit` / `monitor` / `resume_until_done` (deletes + resubmits on Kueue preemption until a target step is reached). |

Both scripts are env-var driven. Header comments in each enumerate required vs. optional env.

## Quick start (multi-host TPU via Cluster Toolkit)

```bash
export PROJECT_ID=<PROJECT_ID>
export GKE_CLUSTER=<CLUSTER_NAME>
export LOCATION=<LOCATION>
export RUN_NAME=<RUN_NAME>
export GCS_BUCKET=<GCS_BUCKET>
export BASE_OUTPUT_DIRECTORY=gs://${GCS_BUCKET?}/olmo/runs
export COMPUTE_TYPE=<COMPUTE_TYPE>
export TOPOLOGY=<TOPOLOGY>
export TOTAL_DEVICES=512 # set to match device-type * 2 (Ironwood has 2 JAX devices/chip)
export DOCKER_IMAGE=gcr.io/${PROJECT_ID?}/maxtext-olmo3:latest # see "Runner image" in Prerequisites below

export OLMO_INDEX_PATH=/tmp/olmo-data/olmo/indices/olmo_index_seq8192.json
export OLMO_GCS_BASE=gs://${GCS_BUCKET?}/
export LOAD_PARAMETERS_PATH=gs://${GCS_BUCKET?}/olmo/checkpoints/stage1-step0/0/items
export HF_TOKEN=<HF_TOKEN>

gcloud config set project ${PROJECT_ID?}
gcloud container clusters get-credentials ${GKE_CLUSTER?} \
  --location ${LOCATION?} \
  --project ${PROJECT_ID?}
gcluster job config set project ${PROJECT_ID?}
gcluster job config set cluster ${GKE_CLUSTER?}
gcluster job config set location ${LOCATION?}

gcluster job submit \
  --image=${DOCKER_IMAGE?} \
  --name=${RUN_NAME?} \
  --compute-type=${COMPUTE_TYPE?} \
  --topology=${TOPOLOGY?} \
  --mount="gs://${GCS_BUCKET?};/tmp/olmo-data;ro" \
  --command="INDEX_PATH=${OLMO_INDEX_PATH?} \
GCS_BASE=${OLMO_GCS_BASE?} \
LOCAL_MOUNT=/tmp/olmo-data \
OUTPUT_DIR=${BASE_OUTPUT_DIRECTORY?} \
RUN_NAME=${RUN_NAME?} \
LOAD_PARAMETERS_PATH=${LOAD_PARAMETERS_PATH?} \
TOTAL_DEVICES=${TOTAL_DEVICES?} \
HF_TOKEN=${HF_TOKEN?} \
MOUNT_GCSFUSE=0 \
VENV_PATH=/__skip_venv__ \
bash src/maxtext/trainers/pre_train/scripts/olmo/run_olmo3_7b_stage1.sh"
```

Set the data, checkpoint, and launcher environment variables before invoking `run_olmo3_7b_stage1.sh`. For smoke testing without tokenized OLMo data, see the single-host or synthetic data section below.

## Quick start (single-host / smoke test)

```bash
source ${MAXTEXT_ROOT?}/maxtext_venv/bin/activate

export GCS_BUCKET=<GCS_BUCKET>
export RUN_NAME=<RUN_NAME>

INDEX_PATH=/tmp/olmo-data/olmo/indices/olmo_index_seq8192.json \
GCS_BASE=gs://${GCS_BUCKET?}/ \
LOCAL_MOUNT=/tmp/olmo-data \
OUTPUT_DIR=gs://${GCS_BUCKET?}/olmo/runs \
LOAD_PARAMETERS_PATH=gs://${GCS_BUCKET?}/olmo/checkpoints/stage1-step0/0/items \
HF_SECRETS=~/.hf_token.sh \
RUN_NAME=${RUN_NAME?} \
STEPS=50 WARMUP_STEPS=10 CHECKPOINT_PERIOD=50 \
bash src/maxtext/trainers/pre_train/scripts/olmo/run_olmo3_7b_stage1.sh
```

## Legacy quick start (multi-host TPU via XPK)

> **Note:** XPK is deprecated. Use the [Cluster Toolkit quick start](#quick-start-multi-host-tpu-via-cluster-toolkit)
> above for all new deployments. The XPK wrapper (`xpk_olmo3_7b_stage1.sh`) is kept only for
> existing XPK environments and may be removed in a future release.

```bash
source ~/.hf_token.sh

export XPK_CLUSTER=<CLUSTER_NAME>
export XPK_PROJECT=<PROJECT_ID>
export XPK_ZONE=<ZONE>
export GCS_BUCKET=<GCS_BUCKET>
export XPK_DEVICE_TYPE=tpu7x-4x8x8       # or tpu7x-4x4x4 for a smoke run
export XPK_TOTAL_DEVICES=512             # set to match device-type * 2 (Ironwood has 2 JAX devices/chip)
export XPK_BASE_OUTPUT_DIR=gs://${GCS_BUCKET?}/olmo/runs
export XPK_RUN_NAME=olmo3_7b_stage1

export OLMO_INDEX_PATH=/tmp/olmo-data/olmo/indices/olmo_index_seq8192.json
export OLMO_GCS_BASE=gs://${GCS_BUCKET?}/
export LOAD_PARAMETERS_PATH=gs://${GCS_BUCKET?}/olmo/checkpoints/stage1-step0/0/items

bash src/maxtext/trainers/pre_train/scripts/olmo/xpk_olmo3_7b_stage1.sh submit
bash src/maxtext/trainers/pre_train/scripts/olmo/xpk_olmo3_7b_stage1.sh monitor
# Drive the full pretrain (auto-resubmits on preemption):
STEPS_OVERRIDE=1414078 \
  bash src/maxtext/trainers/pre_train/scripts/olmo/xpk_olmo3_7b_stage1.sh resume_until_done
```

`STEPS=1414078` (= 5.928T tokens at 512 × 8192/step) matches AI2's stage-1
horizon. The wrapper passes `LIBTPU_INIT_ARGS` (Ironwood XLA flags) and the
full MaxText perf flag set automatically — no manual override needed.

## Prerequisites

**Tokenized data corpus.** AI2 maintains the OLMo-mix manifests in
[`allenai/OLMo-core/src/olmo_core/data/mixes/`](https://github.com/allenai/OLMo-core/tree/main/src/olmo_core/data/mixes)
(stage-1 uses
[`OLMo-mix-0625-official.txt`](https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/data/mixes/OLMo-mix-0625-official.txt)
or
[`OLMo-mix-0925-official.txt`](https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/data/mixes/OLMo-mix-0925-official.txt);
the matching `DataMix` enum values are in
[`mixes/__init__.py`](https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/data/mixes/__init__.py)).
This MaxText repo also vendors copies of these at root for offline use. The
underlying preprocessed `.npy` tokens live under AI2's `s3://ai2-llm/` bucket
(see the `base_dir` arg on `DataMix.build` in
[`OLMo-core`](https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/data/mixes/__init__.py));
mirror them into your own GCS bucket with
[`tools/data_generation/download_olmo_data_to_gcs.py`](../../../../../../tools/data_generation/download_olmo_data_to_gcs.py)
(reads a manifest, pulls from AI2's source, uploads to `--gcs-dest`).

**Data index.** Once the corpus is mirrored, build the index with
[`tools/data_generation/build_olmo_npy_index.py`](../../../../../../tools/data_generation/build_olmo_npy_index.py)
against the same manifest + sequence length, then upload the resulting JSON
to GCS. Mount your bucket read-only inside the pod using `--mount="gs://${GCS_BUCKET?};/tmp/olmo-data;ro"` with `MOUNT_GCSFUSE=0` when submitting via `gcluster job submit` (since non-Pathways `gcluster` containers run unprivileged and use the GKE GCS FUSE CSI driver), or via `MOUNT_GCSFUSE=1` in the legacy XPK wrapper.

See [`docs/guides/data_input_pipeline/olmo_grain.md`](../../../../../../docs/guides/data_input_pipeline/olmo_grain.md)
for the full data-pipeline reference.

**Init weights.** Two supported starting points:

#### Option 1: From AI2's `stage1-step0` (recommended — reproduces AI2's run)

This puts MaxText at exactly the same weights as the PyTorch reference, so
the loss curve can be overlaid against AI2's published WandB curve. AI2
also publishes intermediate checkpoints at every 1000-step boundary on the
[`allenai/Olmo-3-1025-7B`](https://huggingface.co/allenai/Olmo-3-1025-7B)
HF repo (`stage1-step0`, `stage1-step1000`, …, `stage1-step1413814`); the
same procedure works for any of them — just swap the `--revision` flag.

1. Convert the HF snapshot to Orbax (one-time, ~7 min wall on a 16-core VM,
   peak ~26 GB RAM; needs `huggingface_hub` auth via `HF_TOKEN`):

   ```bash
   export HF_TOKEN=<HF_TOKEN>
   python -m maxtext.checkpoint_conversion.to_maxtext \
     model_name=olmo3-7b-pt scan_layers=True \
     --revision=stage1-step0 \
     --lazy_load_tensors=True --save_dtype=bfloat16
   ```

   The script writes an Orbax checkpoint under
   `<OUTPUT>/<RUN_NAME>/0/items/` (default `<OUTPUT>` is `/tmp/maxtext`;
   override with `--base_output_directory=...`).

2. Upload the converted checkpoint to GCS so all pods can read it:

   ```bash
   gcloud storage cp -r <OUTPUT>/0/items gs://${GCS_BUCKET?}/olmo/checkpoints/stage1-step0/0/items
   ```

3. Point the launcher at it via `LOAD_PARAMETERS_PATH` when submitting with `gcluster job submit` (or `xpk_olmo3_7b_stage1.sh` for legacy XPK):

   ```bash
   export LOAD_PARAMETERS_PATH=gs://${GCS_BUCKET?}/olmo/checkpoints/stage1-step0/0/items
   # Then submit via Cluster Toolkit (see "Quick start (multi-host TPU via Cluster Toolkit)" above)
   # Or for legacy XPK:
   # bash src/maxtext/trainers/pre_train/scripts/olmo/xpk_olmo3_7b_stage1.sh submit
   ```

   AI2's published checkpoints are parameters only — Adam state is freshly
   initialized on the MaxText side. The cold-start init is ignored once
   `OUTPUT_DIR/RUN_NAME/checkpoints/` has any in-run checkpoints to
   resume from.

#### Option 2: Random MaxText init

Leave `LOAD_PARAMETERS_PATH` unset and the launcher falls through to
MaxText's standard random init from the `olmo3-7b-pt` model config — no
conversion step needed. Useful as a sanity check that MaxText's init
scheme is well-formed independent of the AI2-converted checkpoint (in
practice the init transient resolves by step ~200, after which the curve
tracks the AI2-init curve within data-shuffle noise).

```bash
unset LOAD_PARAMETERS_PATH
# Submit via Cluster Toolkit without LOAD_PARAMETERS_PATH, or for legacy XPK:
# bash src/maxtext/trainers/pre_train/scripts/olmo/xpk_olmo3_7b_stage1.sh submit
```

**Runner image** (multi-host GKE). Build + push once:

```bash
sudo bash src/dependencies/scripts/docker_build_dependency_image.sh \
  MODE=stable WORKFLOW=pre-training
sudo bash src/dependencies/scripts/docker_upload_runner.sh \
  CLOUD_IMAGE_NAME=maxtext-olmo3 PROJECT=${PROJECT_ID?}
```

Use `gcr.io/${PROJECT_ID?}/maxtext-olmo3:latest` as `DOCKER_IMAGE` for Cluster Toolkit (or override `XPK_DOCKER_IMAGE` for legacy XPK, which defaults to `gcr.io/${XPK_PROJECT?}/maxtext-olmo3:latest`).

## Resume

Keep `RUN_NAME` and `BASE_OUTPUT_DIRECTORY` (or `XPK_RUN_NAME` and `XPK_BASE_OUTPUT_DIR` for legacy XPK) stable across submissions.
Orbax picks up the latest checkpoint under `${BASE_OUTPUT_DIRECTORY?}/${RUN_NAME?}/checkpoints/`;
the OLMo grain sampler resumes its data position via stateless
`initial_step = step × per-host-batch` (no Grain-iterator-state in the
checkpoint).

`resume_until_done` polls the latest checkpoint step, resubmits a fresh
workload on preemption, and exits when checkpoint step ≥ `STEPS_OVERRIDE` or
after `MAX_RETRIES` failed attempts. Tune for preemption-prone clusters:

| Env var                 | Default | Use                                                       |
| ----------------------- | ------- | --------------------------------------------------------- |
| `MAX_RETRIES`           | 10      | Cap on resubmit attempts before giving up.                |
| `RETRY_BACKOFF_SECONDS` | 300     | Sleep between resubmits. Bump if Kueue admission is slow. |

## Loss-overlay validation

For a partial-run overlay against AI2's published WandB curve, set
`LR_SCHEDULE_STEPS=1414078` (AI2's stage-1 schedule horizon at 4.19M
tokens/step) independently of `STEPS`. This keeps warmup absolute and the
cosine shape matched even on a short run.
