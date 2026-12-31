<!--
 Copyright 2023–2026 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

(diffusion-models)=

# Diffusion Models (Experimental)

This tutorial walks through converting Hugging Face Diffusers checkpoints, generating videos (sampling/inference), and running flow-matching pre-training for video diffusion models in MaxText on single-host TPU VMs and multi-host GKE clusters via Cluster Toolkit (`gcluster`).

```{warning}
**Experimental (MaxText M3):** Video diffusion models are the first model family built on **MaxText M3** (`src/maxtext/m3/`), a new pure-Flax-NNX model layout under active development. Compared to legacy MaxText LLM workflows:

- Configurations use M3's **nested YAML schema** (`pipeline.*`, `transformer.*`, `device.*`, `trainer.*`, `data.*`, `checkpoint.*`) rather than flat `base.yml` flags.
- Diffusion uses its own dedicated checkpoint converter (`maxtext.checkpoint_conversion.to_maxtext_diffusers`), sampling CLI (`maxtext.inference.sample`), and flow-matching trainer (`maxtext.m3.train.loop_diffusers`).
- APIs, config keys, and supported models may evolve as M3 matures.
```

The walkthrough below uses **Wan 2.2 TI2V 5B** (`src/maxtext/m3/models/wan/configs/wan2.2-t2v-5b.yml`), which runs comfortably on a single TPU v6e-8 host and scales to multi-host TPU slices.

## Prerequisites

Rather than duplicating generic environment setup, follow the existing MaxText guides for:

1. **Install MaxText from source:** Follow [Install MaxText from source](../install_maxtext.md#from-source) with `maxtext[tpu]`.

   - `diffusers` and `safetensors` are already included in `maxtext[tpu]`.
   - Pass `--with-tf` to `install_tpu_pre_train_extra_deps` only if you plan to train on precomputed `tfrecord` datasets.

2. **GCS bucket & single-host TPU VM:** Follow [Setup Google Cloud storage bucket](../run_maxtext/run_maxtext_localhost.md#setup-google-cloud-storage-bucket) and [Run MaxText on single host VM](../run_maxtext/run_maxtext_localhost.md#run-maxtext-on-single-host-vm).

3. **Environment variables:** Set your GCS paths and (optionally) a Hugging Face access token:

   ```bash
   export CKPT_DIR=gs://<GCS_BUCKET>/diffusion/wan2.2-t2v-5b/ckpt
   export OUTPUT_DIR=gs://<GCS_BUCKET>/diffusion/wan2.2-t2v-5b/runs
   export HF_TOKEN=<YOUR_HF_TOKEN>
   ```

Run all commands below from the MaxText repository root.

______________________________________________________________________

## 1. Convert a Hugging Face Diffusers Checkpoint

Convert a multi-component Hugging Face Diffusers repository (`transformer/`, `vae/`, `text_encoder/`, `scheduler/`) into a single MaxText Orbax checkpoint. Each component is stored as `<component>_state` and `<component>_config`, so sampling and training restore directly from Orbax without reading safetensors again.

```bash
python3 -m maxtext.checkpoint_conversion.to_maxtext_diffusers \
  src/maxtext/m3/models/wan/configs/wan2.2-t2v-5b.yml \
  checkpoint.output_dir=${CKPT_DIR?} \
  transformer.scan_layers=false \
  hf_access_token=${HF_TOKEN?}
```

```{note}
Pass `transformer.scan_layers=false` to save unscanned transformer weights (recommended for both sampling and `loop_diffusers.py` training). You can pass a local directory or a `gs://` path to `checkpoint.output_dir`.
```

______________________________________________________________________

## 2. Inference / Video Sampling

Generate videos from a converted checkpoint using `maxtext.inference.sample` on a single-host TPU VM (e.g., TPU v6e-8):

```bash
python3 -m maxtext.inference.sample \
  src/maxtext/m3/models/wan/configs/wan2.2-t2v-5b.yml \
  checkpoint.checkpoint_directory=${CKPT_DIR?} \
  checkpoint.output_dir=${OUTPUT_DIR?}/sample \
  pipeline.prompt="A cat and a dog baking a cake together in a kitchen. The cat is carefully measuring flour, while the dog is stirring the batter with a wooden spoon." \
  pipeline.height=704 \
  pipeline.width=1280 \
  pipeline.num_frames=81 \
  device.ici_data_parallelism=2 \
  device.ici_context_parallelism=4
```

**Outputs and timing:**

- Generated videos are written locally as `<model_name>_output_<seed>_<idx>.mp4` (for example, `wan2.2_output_118445_0.mp4`).
- When `checkpoint.output_dir` is a `gs://` path, videos are also uploaded automatically to `<output_dir>/videos/`.
- At the end of the run, `sample.py` logs a timing summary breaking down checkpoint load, compile, conditioning, denoising, and VAE decode time.

```{tip}
**Parallelism divisibility:** `transformer.num_attention_heads` must be divisible by `device.ici_context_parallelism * device.ici_tensor_parallelism`. For example, **Wan 2.1 T2V 1.3B** has 12 attention heads, so on an 8-chip host set `device.ici_fsdp_parallelism=2 device.ici_context_parallelism=4` or `device.ici_fsdp_parallelism=8 device.ici_context_parallelism=1`.
```

______________________________________________________________________

## 3. Pre-training

`maxtext.m3.train.loop_diffusers` trains the diffusion transformer (DiT) with a continuous flow-matching velocity objective (`FlaxFlowMatchScheduler`) using `bfloat16` activations and `float32` master weights + AdamW.

### Data Modes

During training, the VAE and text encoder stay frozen and are not executed. `loop_diffusers.py` supports two input modes via `data.dataset_type`:

- **Synthetic data (primary / tested path):**
  - `data.dataset_type=synthetic` *(default)*: generates random latents and text embeddings of the exact model shapes on device at every step.
  - `data.dataset_type=synthetic_repeat`: repeats a single synthetic batch across steps (useful for throughput benchmarking and overfitting checks).
- **Precomputed TFRecords (`data.dataset_type=tfrecord`):**
  - Reads raw `*.tfrec*` files from `data.train_data_dir=<path>` via `tf.data.TFRecordDataset`, where each `tf.train.Example` contains two serialized `float32` tensors: `latents` and `encoder_hidden_states` (compatible with MaxDiffusion's Wan preprocessing format).
  - Requires TensorFlow (`install_tpu_pre_train_extra_deps --with-tf`).
  - Note: this is distinct from the LLM `dataset_type=tfds` text pipeline in [Pre-training](pretraining.md#tfds-pipeline).

### Automatic Export for Sampling

By default (`checkpoint.export_after_training=True`), `loop_diffusers.py` exports the trained transformer under `<output_dir>/export` at the end of training—copying the non-transformer components (VAE, text encoder, scheduler) from `checkpoint.checkpoint_directory` when provided—so you can immediately run `maxtext.inference.sample` with `checkpoint.checkpoint_directory=<output_dir>/export`. For throughput benchmarks, pass `checkpoint.export_after_training=False` to skip the multi-GB write.

### 3.1 Single-Host TPU VM

#### Quick start (from scratch or from a converted checkpoint)

Run a short synthetic-data training test on a single TPU v6e-8 host:

```bash
export RUN_NAME=wan22-5b-v6e8-demo

python3 -m maxtext.m3.train.loop_diffusers \
  src/maxtext/m3/models/wan/configs/wan2.2-t2v-5b.yml \
  checkpoint.output_dir=${OUTPUT_DIR?}/${RUN_NAME?} \
  run_name=${RUN_NAME?} \
  transformer.weights_dtype=float32 \
  transformer.activations_dtype=bfloat16 \
  device.ici_data_parallelism=1 \
  device.ici_fsdp_parallelism=8 \
  device.ici_context_parallelism=1 \
  trainer.per_device_batch_size=1 \
  pipeline.height=704 \
  pipeline.width=1280 \
  pipeline.num_frames=81 \
  data.dataset_type=synthetic \
  trainer.max_train_steps=10 \
  checkpoint.export_after_training=False
```

To initialize from a converted Hugging Face checkpoint instead of random weights, add `checkpoint.checkpoint_directory=${CKPT_DIR?}`.

#### High-throughput training recipe (`wan_flash` + custom remat)

For maximum training throughput on TPU v6e, enable the Wan Pallas attention kernels (`transformer.attention=wan_flash`) and custom rematerialization with pinned-host activation offloading (`trainer.remat_policy=custom`). On a single `v6e-8` host (`FSDP=8`, `per_device_batch_size=4`, global batch 32 at `704×1280×81`), this configuration reaches ~44.6% MFU:

```bash
python3 -m maxtext.m3.train.loop_diffusers \
  src/maxtext/m3/models/wan/configs/wan2.2-t2v-5b.yml \
  checkpoint.output_dir=${OUTPUT_DIR?}/wan22-5b-v6e8-perf \
  run_name=wan22-5b-v6e8-perf \
  transformer.weights_dtype=float32 \
  transformer.activations_dtype=bfloat16 \
  device.ici_data_parallelism=1 \
  device.ici_fsdp_parallelism=8 \
  device.ici_context_parallelism=1 \
  trainer.per_device_batch_size=4 \
  trainer.gradient_accumulation_steps=1 \
  pipeline.height=704 \
  pipeline.width=1280 \
  pipeline.num_frames=81 \
  data.dataset_type=synthetic_repeat \
  trainer.remat_policy=custom \
  trainer.names_which_can_be_offloaded='["hidden_states","self_attn"]' \
  transformer.attention=wan_flash \
  transformer.flash_min_seq_length=0 \
  trainer.max_train_steps=12 \
  checkpoint.export_after_training=False
```

<details>
<summary><strong>Recommended <code>LIBTPU_INIT_ARGS</code> for TPU v6e throughput</strong></summary>

Export these XLA/libtpu flags before launching `loop_diffusers` for optimal collective overlap and host-offload scheduling on TPU v6e:

```bash
export LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=98304 \
--xla_tpu_overlap_compute_collective_tc=true \
--xla_enable_async_all_gather=true \
--xla_enable_async_all_reduce=true \
--xla_tpu_use_minor_sharding_for_major_trivial_input=true \
--xla_tpu_relayout_group_size_threshold_for_reduce_scatter=1 \
--xla_tpu_assign_all_reduce_scatter_layout=true \
--xla_tpu_enable_windowed_einsum_for_all_gather=false \
--xla_tpu_decompose_all_gather_einsum=false \
--xla_tpu_enable_windowed_einsum_for_reduce_scatter=false \
--xla_tpu_decompose_einsum_reduce_scatter=false \
--xla_tpu_enable_async_all_to_all=true \
--xla_tpu_force_async_all_to_all=true \
--xla_tpu_enable_all_experimental_scheduler_features=true \
--xla_tpu_enable_scheduler_memory_pressure_tracking=true \
--xla_tpu_host_transfer_overlap_limit=24 \
--xla_tpu_aggressive_opt_barrier_removal=ENABLED \
--xla_lhs_prioritize_async_depth_over_stall=ENABLED \
--xla_tpu_enable_ag_backward_pipelining=true \
--xla_should_allow_loop_variant_parameter_in_chain=ENABLED \
--xla_should_add_loop_invariant_op_in_chain=ENABLED \
--xla_max_concurrent_host_send_recv=100 \
--xla_tpu_scheduler_percent_shared_memory_limit=100 \
--xla_latency_hiding_scheduler_rerun=2 \
--xla_tpu_enable_async_collective_fusion_fuse_all_gather=false \
--xla_tpu_enable_async_collective_fusion_fuse_all_reduce=false \
--xla_tpu_enable_async_collective_fusion_fuse_reduce_scatter=false \
--xla_tpu_enable_sparse_core_collective_offload_all_gather=true \
--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true \
--xla_tpu_enable_sparse_core_collective_offload_all_reduce=true \
--xla_tpu_use_tc_device_shape_on_sc=true \
--xla_sc_enable_instruction_fusion=false \
--xla_sc_disjoint_spmem=false \
--xla_sc_disable_megacore_partitioning=true"
```

</details>

### 3.2 Multi-Host GKE with Cluster Toolkit (`gcluster`)

To scale diffusion pre-training across multiple TPU hosts on GKE, first complete the cluster, `gcluster` CLI, and Artifact Registry setup in [At scale with Cluster Toolkit (`gcluster`)](../run_maxtext/run_maxtext_via_cluster_toolkit.md) (specifically [Prerequisites](../run_maxtext/run_maxtext_via_cluster_toolkit.md#1-prerequisites) and [Environment configuration](../run_maxtext/run_maxtext_via_cluster_toolkit.md#2-environment-configuration)).

Once your `PROJECT_ID`, `LOCATION`, `GKE_CLUSTER`, `GCLUSTER_IMAGE_REPO`, and `DOCKER_IMAGE` are configured, submit a 32-chip TPU v6e (`4x8` topology, 8 hosts × 4 chips) Wan 2.2 TI2V-5B training run from the MaxText repository root (~45.3% MFU at global batch size 64):

```bash
export RUN_NAME=wan22-5b-v6e32-run   # <= 28 chars, lowercase DNS label
export COMPUTE_TYPE=ct6e-standard-4t
export TOPOLOGY=4x8

gcluster job submit \
  --base-image=${DOCKER_IMAGE?} \
  --build-context=. \
  --name=${RUN_NAME?} \
  --compute-type=${COMPUTE_TYPE?} \
  --topology=${TOPOLOGY?} \
  --command="python3 -m maxtext.m3.train.loop_diffusers \
    src/maxtext/m3/models/wan/configs/wan2.2-t2v-5b.yml \
    checkpoint.output_dir=${OUTPUT_DIR?}/${RUN_NAME?} \
    run_name=${RUN_NAME?} \
    transformer.weights_dtype=float32 \
    transformer.activations_dtype=bfloat16 \
    device.ici_data_parallelism=1 \
    device.ici_fsdp_parallelism=32 \
    device.ici_context_parallelism=1 \
    trainer.per_device_batch_size=2 \
    trainer.gradient_accumulation_steps=1 \
    pipeline.height=704 \
    pipeline.width=1280 \
    pipeline.num_frames=81 \
    data.dataset_type=synthetic_repeat \
    trainer.remat_policy=custom \
    trainer.names_which_can_be_offloaded='[\"hidden_states\",\"self_attn\"]' \
    transformer.attention=wan_flash \
    transformer.flash_min_seq_length=0 \
    trainer.max_train_steps=12 \
    checkpoint.export_after_training=False"
```

To inspect pods, stream logs, or cancel the workload, follow [Monitoring and managing workloads](../run_maxtext/run_maxtext_via_cluster_toolkit.md#6-monitoring-and-managing-workloads).

### Useful Training Options

- **Gradient accumulation:** Set `trainer.gradient_accumulation_steps=<k>` (`k > 1`). `trainer.max_train_steps`, the learning-rate schedule, logging, and profiling all count optimizer updates (each update runs `k` micro-steps).
- **Profiling with XProf:** Enable tracing with `trainer.enable_profiler=True`, `trainer.skip_first_n_steps_for_profiler=3`, `trainer.profiler_steps=2`, and `checkpoint.tensorboard_dir=${OUTPUT_DIR?}/${RUN_NAME?}/tensorboard/`. See the [XProf User Guide](../guides/monitoring_and_debugging/xprof_user_guide.md) for viewing traces.
- **MFU reporting:** Every logged step prints model TFLOP/s per device and MFU. For hardware not in `PEAK_TFLOPS_PER_DEVICE`, set `trainer.peak_tflops_per_device=<value>`.

______________________________________________________________________

## Current Limitations & Upcoming Work

MaxText M3 diffusion support is under active development. Current limitations and planned work include:

- **Online data encoding during training:** `loop_diffusers.py` currently trains only on synthetic batches or precomputed `{latents, encoder_hidden_states}` TFRecords; online VAE and text-encoder execution during training (and Grain / Hugging Face video data pipelines) are planned follow-ups.
- **Additional model modes and families:** Image-conditioned Wan 2.2 TI2V inference (`model_type=TI2V`), additional video/world model architectures under `src/maxtext/m3/models/`, and unified multi-host training recipes across more hardware generations (e.g., TPU7x and GPUs) are in progress.
- **Non-diffusers M3 models:** A separate tutorial for M3 LLM/VLM models (which use a different trainer and serving stack than diffusion) will be added as M3 stabilizes.
