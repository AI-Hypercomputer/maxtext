(safetensors-dynamic)=

# Dynamic SafeTensors loading

This guide explains how to load Hugging Face (HF) `.safetensors` checkpoints directly into sharded MaxText weights at startup with `source_checkpoint_layout="safetensors_dynamic"`. MaxText transforms tensor layouts and stacks layers or experts on device, so you don't need an offline [checkpoint conversion](checkpoint-conversion) step or an intermediate Orbax copy in Google Cloud Storage (GCS).

`safetensors_dynamic` is supported in:

- **Pre-training:** `train.py`.
- **Post-training:** `from_pretrained` in RL, SFT, DPO, and distillation. For distillation, set `teacher_overrides.load_parameters_path` explicitly.
- **Inference and evaluation:** `MaxEngine`, vLLM (`vllm_decode.py --use_tunix=True` or unpadded `MaxTextForCausalLM`), and `forward_pass_logit_checker`.

## Quick start

Check the [prerequisites](#prerequisites-and-limitations), then set the environment variables:

```bash
export MODEL="llama3.1-70b"
export HF_CKPT_PATH="gs://my-bucket/hf_checkpoints/Llama-3.1-70B/"
export BASE_OUTPUT_DIRECTORY="gs://my-bucket/output"  # Must start with gs:// for Hub caching
export RUN_NAME="my_dynamic_run"
```

Run training with `source_checkpoint_layout="safetensors_dynamic"`:

```bash
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    run_name=${RUN_NAME?} \
    model_name=${MODEL?} \
    source_checkpoint_layout="safetensors_dynamic" \
    load_parameters_path=${HF_CKPT_PATH?} \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    weight_dtype=bfloat16
```

`load_parameters_path` sets where the weights come from:

| Source                              | `load_parameters_path`                                       | Notes                                                                                                    |
| :---------------------------------- | :----------------------------------------------------------- | :------------------------------------------------------------------------------------------------------- |
| GCS or local directory              | A directory of `.safetensors` files on `gs://` or local disk | Read directly.                                                                                           |
| Hugging Face Hub repository         | `hf://<org>/<repo>` or `<org>/<repo>`                        | Host 0 downloads the files to GCS once. See [Load from Hugging Face Hub](#load-from-hugging-face-hub).   |
| Default repository for `model_name` | Leave it unset                                               | Resolved through `HF_IDS`. See [Use the default repository](#use-the-default-repository-for-model_name). |

```{important}

MaxText uses `safetensors_dynamic` only when the run has no checkpoint yet. At startup, it first checks the run's own checkpoint directory, `${BASE_OUTPUT_DIRECTORY}/${RUN_NAME}/checkpoints/`. With `enable_checkpointing=True` and the default `save_checkpoint_on_start=True`, MaxText writes an Orbax checkpoint at step 0, so Orbax storage is created from step 0 onward. A restart with the same `run_name` resumes from that Orbax checkpoint and ignores `load_parameters_path`, even if you point it at a new `.safetensors` directory. To reload from `.safetensors`, use a new `run_name` or clear the run's checkpoint directory.

```

## When to use it

| Method                                             | How it works                                                                                           | Extra GCS storage                                                                                              | Peak HBM during load                                                     |
| :------------------------------------------------- | :----------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------- |
| **`safetensors_dynamic`** (default)                | Reads `.safetensors` sharded directly onto devices, then transforms and stacks them in memory          | None until the first checkpoint save (no duplicate Orbax copy; `hf://` downloads are cached under `hf_cache/`) | Whole HF checkpoint (sharded) + MaxText weights (~2x weights)            |
| **`safetensors_dynamic` streaming** (experimental) | Streams `.safetensors` in bounded layer chunks directly into preallocated target weights               | None until the first checkpoint save                                                                           | MaxText target weights + bounded streaming read buffer (~8 GiB per host) |
| **Offline `to_maxtext` + Orbax**                   | Converts `.safetensors` offline on CPU, writes an Orbax checkpoint to GCS, then restores it at startup | 2x (HF SafeTensors + Orbax checkpoint)                                                                         | Target MaxText weights                                                   |

- **Use `safetensors_dynamic`** for cold starts from Hugging Face `.safetensors` weights, evaluation, post-training, and large models where single-host CPU `to_maxtext.py` hits host RAM limits or where duplicate multi-terabyte Orbax copies are undesirable.
- **Turn on [streaming mode](#streaming-mode-experimental)** when the default mode doesn't fit in device HBM or host RAM, or when loading `DeepSeek-V4.1-Flash` quantized `FP8`/`FP4` weights directly.
- **Use offline `to_maxtext` + Orbax** if you restart many times from a pre-converted Orbax checkpoint (restoring Orbax is usually faster; see [Performance and validation](#performance-and-validation)), or if you run Pathways single-controller workloads.

## Prerequisites and limitations

Prerequisites:

- MaxText installed in a Python virtual environment (or container image). See the [installation documentation](install-from-source).
- A model architecture supported by MaxText checkpoint conversion. See [Checkpoint Conversion Utilities](checkpoint-conversion), and the `model_name` and `HF_IDS` entries in [globals.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/utils/globals.py).
- Multi-controller JAX (McJAX), that is `enable_single_controller=False`. Pathways single-controller workloads aren't supported.
- To load from Hugging Face Hub: a `gs://` `base_output_directory`, and the `HF_TOKEN` environment variable for gated models.

Limitations:

- `use_m3_model`, `moe_flat_fsdp_weights`, and `prefuse_moe_weights` aren't supported. Keep them `False`.
- Official quantized DeepSeek checkpoints (`FP8` and `MXFP4`) for `DeepSeek-V3`, `DeepSeek-V3.2`, and `DeepSeek-V4` must be converted to `BF16` first. See [Quantized DeepSeek checkpoints](#quantized-deepseek-checkpoints-fp8-and-mxfp4).
- Streaming mode (`safetensors_dynamic_streaming=True`) is experimental.
- GPUs (`H100`/`B200`) aren't benchmarked. The loader uses standard JAX `Mesh` / `NamedSharding` and `sync_global_devices`; GPU validation is tracked separately.

## Load from Hugging Face Hub

When `load_parameters_path` is a Hugging Face repository ID (`hf://<org>/<repo>` or `<org>/<repo>`) or is left unset, Host 0 downloads any missing `.safetensors` shards into `${BASE_OUTPUT_DIRECTORY}/hf_cache/<org>_<repo>/` (for example, `hf_cache/meta-llama_Llama-3.1-8B-Instruct/`). With `safetensors_dynamic_streaming=True`, it also downloads `config.json`. Host 0 uses a parallel worker pool, and all other hosts wait until caching finishes.

Files already in that GCS directory are skipped, so later runs that share the same `base_output_directory` and repository are cache hits with a download time of 0 s. Pointing `load_parameters_path` directly at an existing `gs://` directory also skips the download.

Set the model, repository, and token:

```bash
export MODEL="llama3.1-8b-Instruct"
export HF_REPO="hf://meta-llama/Llama-3.1-8B-Instruct"
export HF_TOKEN="<your-huggingface-token>"  # Required for gated repos
```

Then run the [Quick start](#quick-start) command with `load_parameters_path=${HF_REPO?}`. Set `base_output_directory` to a `gs://` path, and prefer the `HF_TOKEN` environment variable over the deprecated `hf_access_token` flag.

```{tip}

On large multi-host TPU allocations, pre-populate `${BASE_OUTPUT_DIRECTORY}/hf_cache/<org>_<repo>/` (or a regional `gs://` SafeTensors directory) before you launch multi-slice training. This avoids spending cluster-wide accelerator time waiting on Host 0's Hugging Face Hub download. Measured first-download times are in [Performance and validation](#performance-and-validation).

```

### Use the default repository for `model_name`

To use the default `HF_IDS` repository for `model_name`, leave `load_parameters_path` unset on the command line. MaxText resolves the exact `model_name` key, preserving suffixes such as `-Instruct`, through `HF_IDS` in [globals.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/utils/globals.py).

```{note}

Don't pass `load_parameters_path=""` on the command line. The CLI parser converts empty values to `None`, so config validation fails.

```

## Streaming mode (experimental)

Set `safetensors_dynamic_streaming=True` when the default mode runs out of memory:

- On very large models, where holding both the sharded Hugging Face tensors and the converted MaxText weights at the same time would exceed device HBM.
- On fine-grained MoE models, where `tf.io.gfile` read-ahead exceeds host RAM.

MaxText preallocates the target arrays and streams decoder layers incrementally in bounded per-host chunks (~4 GiB/host).

```bash
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    run_name=${RUN_NAME?} \
    model_name=qwen3.5-397b-a17b \
    source_checkpoint_layout="safetensors_dynamic" \
    safetensors_dynamic_streaming=True \
    load_parameters_path="gs://my-bucket/hf_checkpoints/Qwen3.5-397B-A17B/" \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    weight_dtype=bfloat16
```

## Verify logits against Hugging Face

Both `model_creation_utils.from_pretrained` and the [forward pass logit checker](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/utils/forward_pass_logit_checker.py) support `source_checkpoint_layout="safetensors_dynamic"`. For example, to compare MaxText logits with the Hugging Face model:

```bash
python3 -m tests.utils.forward_pass_logit_checker src/maxtext/configs/base.yml \
    model_name=gemma3-4b \
    source_checkpoint_layout="safetensors_dynamic" \
    load_parameters_path="gs://my-bucket/hf_checkpoints/gemma-3-4b-it/" \
    weight_dtype=bfloat16 \
    enable_checkpointing=false \
    --run_hf_model=True \
    --hf_model_path="google/gemma-3-4b-it" \
    --max_kl_div=0.015
```

## Quantized DeepSeek checkpoints (FP8 and MXFP4)

Official Hugging Face checkpoints for large DeepSeek models (`DeepSeek-V3`, `DeepSeek-V3.2`, and `DeepSeek-V4`) store block-quantized `FP8` weights (`*_scale_inv`) or hybrid `FP8` + packed `MXFP4` weights (`F8_E8M0` `*.scale`). MaxText's `deepseek3-671b`, `deepseek3.2-671b`, `deepseek4-284b`, and `deepseek4-1600b` models expect `BF16` (or `FP32`) weights, so convert the checkpoint first:

1. Convert the quantized shards offline to `BF16` SafeTensors with `src/maxtext/checkpoint_conversion/standalone_scripts/deepseek_dequantize.py`.
2. Point `load_parameters_path` at the `BF16` GCS directory.

Both the default (`safetensors_dynamic_streaming=False`) and streaming paths support `None`-mapped synthesized weights used by `deepseek4-*`. On the streaming path, `load_safetensors_dynamic_state` also reads `quantization_config` from the checkpoint's `config.json` to override the stock `HF_MODEL_CONFIGS` entry.

```{note}

`deepseek4.1-flash` (`DeepSeek-V4.1-Flash`) supports on-the-fly `FP8` and `FP4` → `BF16` dequantization when `safetensors_dynamic_streaming=True`. Direct shard-level `FP8` and `MXFP4` → `BF16` dequantization on the default (`safetensors_dynamic_streaming=False`) path for `DeepSeek-V3`, `DeepSeek-V3.2`, and `DeepSeek-V4` is tracked in open [PR #6398](https://github.com/AI-Hypercomputer/maxtext/pull/6398).

```

## MaxText configuration

| Flag                            | Description                                                                                                                                                                                  | Type               | Default     |
| :------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------- | :---------- |
| `source_checkpoint_layout`      | Format of the checkpoint to load. Set to `"safetensors_dynamic"` to load and convert Hugging Face `.safetensors` weights directly at startup.                                                | `string`           | `"orbax"`   |
| `safetensors_dynamic_streaming` | Experimental. When `True` with `source_checkpoint_layout="safetensors_dynamic"`, streams decoder layers sequentially to limit transient HBM usage.                                           | `boolean`          | `False`     |
| `load_parameters_path`          | A `gs://` or local `.safetensors` directory, `hf://<org>/<repo>`, or `<org>/<repo>`. Leave unset to use `HF_IDS[model_name]`; passing `load_parameters_path=""` on the CLI fails validation. | `string`           | `""`        |
| `base_output_directory`         | Output directory for training artifacts. Must use a `gs://` prefix when caching weights from Hugging Face Hub (`hf_cache/`).                                                                 | `string`           | `""`        |
| `hf_access_token`               | Hugging Face token that Host 0 uses to download private or gated repositories. Deprecated: prefer the `HF_TOKEN` environment variable.                                                       | `string` or `None` | `""`        |
| `weight_dtype`                  | Target weight dtype in MaxText (for example `"bfloat16"`). We recommend `"bfloat16"` when loading BF16 Hugging Face checkpoints to reduce memory usage.                                      | `string`           | `"float32"` |
| `scan_layers`                   | Scanned (`True`) or unscanned (`False`) decoder layer layout, including nested `-local_layers` block scans.                                                                                  | `boolean`          | `True`      |

### Unsupported and ignored flags

| Flag                                            | Notes                                                                                         | Type                            | Default |
| :---------------------------------------------- | :-------------------------------------------------------------------------------------------- | :------------------------------ | :------ |
| `enable_single_controller`                      | Enables Pathways single-controller execution. Must remain `False` for `safetensors_dynamic`.  | `boolean`                       | `False` |
| `use_m3_model`                                  | Not supported with `safetensors_dynamic`.                                                     | `boolean`                       | `False` |
| `moe_flat_fsdp_weights` / `prefuse_moe_weights` | Not supported with `safetensors_dynamic` (keep `False`).                                      | `boolean`                       | `False` |
| `checkpoint_conversion_fn`                      | Used only by `source_checkpoint_layout="safetensors"`; ignored by `"safetensors_dynamic"`.    | `string`, `callable`, or `None` | `None`  |
| `enable_single_replica_ckpt_restoring`          | Single-replica restore optimization for Orbax checkpoints; not used by `safetensors_dynamic`. | `boolean`                       | `False` |

## Troubleshooting

- **`ValueError` on Pathways (`enable_single_controller=True`):** `source_checkpoint_layout="safetensors_dynamic"` raises a `ValueError` on Pathways. Run on McJAX (`enable_single_controller=False`), or convert the checkpoint offline with `to_maxtext.py` and load it with `source_checkpoint_layout="orbax"`.
- **Missing `gs://` prefix on `base_output_directory` (Hub downloads):** Set `base_output_directory` to a `gs://` path so Host 0 can stage shards in shared GCS storage, or download the `.safetensors` files to a local or GCS directory beforehand.
- **High host RAM on fine-grained MoE models when TensorFlow is installed:** With `safetensors_dynamic_streaming=False`, `etils.epath` defaults to `tf.io.gfile` (64 MiB read-ahead buffers per open file) when TensorFlow is installed. Set `export EPATH_USE_TF=false` so `epath` routes `gs://` reads through `gcsfs`, or set `safetensors_dynamic_streaming=True`.
- **Quantized DeepSeek checkpoints (`*_scale_inv` or `F8_E8M0` `*.scale`) fail or produce degraded outputs:** Convert `DeepSeek-V3`, `DeepSeek-V3.2`, and `DeepSeek-V4` shards to `BF16` first; see [Quantized DeepSeek checkpoints](#quantized-deepseek-checkpoints-fp8-and-mxfp4).
- **Changes to `load_parameters_path` are ignored on restart:** The run already has an Orbax checkpoint, so it resumes from that checkpoint. Use a new `run_name` or clear `${BASE_OUTPUT_DIRECTORY}/${RUN_NAME}/checkpoints/`. See the note in [Quick start](#quick-start).
- **Weight-mismatch errors on startup or under vLLM:** Check that `model_name` (including suffixes such as `-Instruct`), `scan_layers`, `use_multimodal`, and any model overrides match the Hugging Face checkpoint. Keep `moe_flat_fsdp_weights=False` and `prefuse_moe_weights=False`. Under vLLM, use `vllm_decode.py --use_tunix=True` (or unpadded `MaxTextForCausalLM`).

## Performance and validation

`safetensors_dynamic` cuts cold-start latency across single-slice and multi-slice topologies, because all hosts read shards concurrently over GCS and transform weights on accelerators without serializing a full Orbax checkpoint first.

- **Cold starts from Hugging Face weights:** Across 175 paired ≤120B and >200B cold-start configurations on TPU v7x, v6e, v5p, and v5e (21 models, 0.6B–1.6T), `safetensors_dynamic` was faster end-to-end in 168 of 175 (1.8x median end-to-end speedup; 4.1x excluding the Hugging Face Hub download).
- **Large models:** `safetensors_dynamic` loaded 7 of 7 tested >200B models up to 3.2 TB (2.4x–3.2x faster end-to-end where `to_maxtext.py` succeeded).
- **Repeated restarts:** When a pre-converted Orbax checkpoint already exists, restoring from Orbax was faster in 147 of 175 configs (median 2.9x), while `safetensors_dynamic` was often faster on large (≥30 GB) scanned checkpoints.
- **Two-slice bit-exact parity (≤120B suite):** Across 44 registered ≤120B models with valid `to_maxtext` baselines on TPU v6e/v5e/CPU, 42 of 44 produced bit-exact logits (`forward_pass_logit_checker --atol=0 --rtol=0`) against offline `to_maxtext` checkpoints. The remaining 2 differed only by `float32`/`bfloat16` cast rounding and passed HF golden-logit checks within max KL ≤ 0.017.
- **Training loss and checkpoint parity:** 10-step `float32` C4 training on `llama3.1-8b` (v6e-32) produced identical step-by-step losses. Automated 4-way end-to-end checks across 1x/2x v5p verified 0.0 maximum absolute difference across weights, step-0/step-1 Orbax checkpoints, and C4 losses on `qwen3-0.6b`, `gemma2-2b`, `qwen3-30b-a3b`, and `llama3.1-70b`.

In the tables below, E2E is the end-to-end time including the cold Hugging Face Hub download, and "excl. DL" excludes that download.

```{dropdown} Results by accelerator

| Accelerator | Hardware tested                             | ≤120B cold start (faster / total; median speedup) | >200B models loaded        | Notes                                                                                                                        |
| :---------- | :------------------------------------------ | :------------------------------------------------ | :------------------------- | :--------------------------------------------------------------------------------------------------------------------------- |
| TPU v7x     | 1–8 hosts (1 TB RAM/host); 1–2x tpu7x-128   | 53–54 / 56; 1.7–1.8x E2E, 3.1–3.2x excl. DL       | 7 / 7 (up to 3.2 TB)       | `safetensors_dynamic` 2.4–3.2x faster E2E where `to_maxtext` ran.                                                            |
| TPU v6e     | 1–64 hosts (760.5–1,522 GB RAM/host)        | 55 / 56; 1.6x E2E, 4.8x excl. DL                  | 7 / 7                      | `deepseek3-671b` in 363.0 s; `deepseek4-1600b` in 649.1 s (unscanned).                                                       |
| TPU v5p     | 1–16 hosts (473.3 GB RAM/host)              | 47 / 54; 1.5x E2E, 2.1x excl. DL                  | 7 / 7 (`to_maxtext` 0 / 7) | Streaming loads 397B in 115.0 s (6.9 GB/s on v5p-64) and 284B in 163.5 s (3.5 GB/s on v5p-32).                               |
| TPU v5e     | 2x v5e-32, v5e-256 (64h), 2x v5e-256 (128h) | — (two-slice parity: 42 / 44 bit-exact)           | 235B–1.6T loaded           | With `gcsfs`, 235B–671B in 229.9–474.8 s (53.9–80.8 GB host RAM) on 64h; 1.6T unscanned in 1,245.2 s on 128h.                |
| TPU v4      | v4-8 (1 host, 4 chips)                      | —                                                 | —                          | `SafetensorsReader` streams `Qwen3-8B` in 10.8–11.9 s and `DeepSeek-V2-Lite` in 28.5–33.2 s (~2.3 GB/s vs. ~1.1 GB/s Orbax). |
| CPU         | Single-host CPU VM                          | 7 / 7 small/multimodal (0.6B–9B) bit-exact        | —                          | Matches `to_maxtext` bit-exact (`--atol=0 --rtol=0`) and HF within max KL ≤ 2.9e-4.                                          |

```

```{dropdown} Representative models ≤120B (TPU v7x, 2 hosts / 16 devices)

| Model           | Size (GB) | Scan      | HF→GCS (s) | `to_maxtext` convert + load (s) | `safetensors_dynamic` load (s) | E2E speedup | Excl. DL speedup |
| :-------------- | --------: | :-------- | ---------: | :------------------------------ | :----------------------------- | ----------: | ---------------: |
| `llama3.1-8b`   |      16.1 | Scanned   |       90.9 | 83.0 + 23.5                     | 35.0                           |       1.57x |            3.04x |
| `qwen3-30b-a3b` |      61.1 | Scanned   |      181.0 | 187.2 + 636.9                   | 425.2                          |       1.66x |            1.94x |
| `mixtral-8x7b`  |      93.4 | Scanned   |      287.6 | 222.6 + 901.5                   | 98.7                           |       3.65x |           11.38x |
| `llama3.1-70b`  |     141.1 | Scanned   |      397.4 | 890.5 + 395.8                   | 110.6 (72.9 + 37.4)            |       3.31x |           11.63x |
| `gpt-oss-120b`  |     233.7 | Unscanned |      618.0 | 756.6 + 203.6                   | 405.0 (133.4 + 271.1)          |       1.54x |            2.37x |

Where shown, the `safetensors_dynamic` load is split into read + transform.

```

```{dropdown} Large models >200B (TPU v7x, 1–8 hosts / 8–64 devices)

On >200B models, single-host CPU `to_maxtext` failed or exceeded single-host RAM (1,014.5 GB) on all scanned runs and all models ≥480B, whereas `safetensors_dynamic` loaded 7 of 7 real `BF16` GCS checkpoints up to 3.2 TB:

| Model                | Size (GB) | Scan      | Hosts / devices | `to_maxtext` convert + load (s) | `safetensors_dynamic` load (s): read + transform | Result (E2E / excl. DL speedup)  |
| :------------------- | --------: | :-------- | :-------------- | :------------------------------ | :----------------------------------------------- | :------------------------------- |
| `qwen3-235b-a22b`    |     470.4 | Scanned   | 1 / 8           | Exceeds single-host RAM         | 830.7 (718.2 + 108.9)                            | Only `safetensors_dynamic` loads |
| `qwen3-235b-a22b`    |     470.4 | Unscanned | 1 / 8           | 3,043.0 + 685.5                 | 733.0 (676.4 + 52.6)                             | 2.56x / 5.09x                    |
| `deepseek4-284b`\*   |     581.9 | Scanned   | 2 / 16          | OOM-killed (single-host RAM)    | 963.9 (856.3 + 105.2)                            | Only `safetensors_dynamic` loads |
| `qwen3.5-397b-a17b`  |     795.5 | Scanned   | 2 / 16          | Exceeds single-host RAM         | 1,456.5                                          | Only `safetensors_dynamic` loads |
| `qwen3.5-397b-a17b`  |     795.5 | Unscanned | 2 / 16          | 7,877.3 + 2,065.8               | 1,120.9                                          | 3.22x / 8.87x                    |
| `qwen3-480b-a35b`    |     961.0 | Scanned   | 2 / 16          | Exceeds single-host RAM         | 1,109.6                                          | Only `safetensors_dynamic` loads |
| `deepseek3-671b`\*   |   1,369.0 | Scanned   | 4 / 32          | OOM-killed (~990 GB)            | 1,319.5 (1,123.3 + 191.6)                        | Only `safetensors_dynamic` loads |
| `deepseek3.2-671b`\* |   1,370.7 | Scanned   | 4 / 32          | OOM-killed (~990 GB)            | 1,529.7 (1,323.2 + 201.9)                        | Only `safetensors_dynamic` loads |
| `deepseek4-1600b`\*  |   3,200.0 | Scanned   | 8 / 64          | OOM-killed (single-host RAM)    | 2,492.8 (2,175.5 + 312.1)                        | Only `safetensors_dynamic` loads |

\* DeepSeek rows load dequantized `BF16` SafeTensors from regional GCS (see [Quantized DeepSeek checkpoints](#quantized-deepseek-checkpoints-fp8-and-mxfp4)).

End-to-end GCS load plus 2-step C4 training on real `BF16` weights was also verified on 1–2 tpu7x-128 slices (16–32 hosts):

| Model               | Read (s) | Transform (s) |
| :------------------ | -------: | ------------: |
| `llama3.1-405b`     |       36 |            25 |
| `qwen3.5-397b-a17b` |       51 |           587 |
| `qwen3-480b-a35b`   |      191 |            68 |
| `deepseek4-284b`    |      296 |           150 |
| `deepseek3-671b`    |      252 |            48 |

```

```{dropdown} First-time Hugging Face Hub → GCS download times (single-run TPU v7x sweep)

Cold download times from an earlier single-run TPU v7x sweep (1 host / 8 devices up to `qwen3-235b-a22b`; 2–4 hosts for larger models) when Host 0 fills an empty `hf_cache/` directory, so timings differ from the multi-host median tables above. Runs that hit the cache skip this step (0 s download).

| Model               | Checkpoint size (GB) | Cold HF→GCS download (s) | `safetensors_dynamic` load + transform (s) | Cold E2E total (s)  | Download share of cold startup |
| :------------------ | -------------------: | -----------------------: | :----------------------------------------- | :------------------ | :----------------------------- |
| `llama3.1-8b`       |                 16.1 |                    62.91 | 28.52                                      | 91.43               | 68.8%                          |
| `qwen3-30b-a3b`     |                 61.1 |                    78.82 | 129.52                                     | 208.34              | 37.8%                          |
| `qwen3-32b`         |                 65.5 |                   107.24 | 88.92                                      | 196.16              | 54.7%                          |
| `mixtral-8x7b`      |                 93.4 |                   239.75 | 63.12                                      | 302.87              | 79.2%                          |
| `llama3.1-70b`      |                141.1 |                   197.80 | 104.98                                     | 302.78              | 65.3%                          |
| `gpt-oss-120b`      |                233.7 |                   350.33 | 390.69                                     | 741.02              | 47.3%                          |
| `qwen3-235b-a22b`   |                470.4 |                   583.31 | 697.13 (unscanned) / 757.50 (scanned)      | 1,280.44 / 1,340.81 | 45.6% / 43.5%                  |
| `qwen3.5-397b-a17b` |                795.5 |                   814.53 | 954.34 (unscanned)                         | 1,768.87            | 46.0%                          |
| `qwen3-480b-a35b`   |                961.0 |                 1,046.14 | 718.65 (unscanned) / 757.70 (scanned)      | 1,764.79 / 1,803.84 | 59.3% / 58.0%                  |

```

## How it works

Instead of downloading an entire checkpoint onto a single CPU host, converting it sequentially in host RAM, and writing a second Orbax copy to GCS, `safetensors_dynamic` splits loading across all hosts in a cluster and converts weights directly on accelerators. Loading has four stages; expand each one for implementation details.

```{dropdown} 1. Weights-only target tree and mapping resolution

- At startup, `checkpointing.load_state_if_possible` (or `model_creation_utils.from_pretrained`) passes only the parameter leaves (excluding optimizer state) into `load_safetensors_dynamic_state`.
- MaxText resolves the exact `model_name` key (preserving `-Instruct` suffixes for `HF_IDS` lookups) against `HF_MODEL_CONFIGS`, `PARAM_MAPPING`, and `HOOK_FNS` to build the Hugging Face-to-MaxText key map and per-tensor transform hooks. When `safetensors_dynamic_streaming=True`, `config.json` in the checkpoint directory overrides stock `quantization_config`.
- Older multimodal checkpoint prefixes (for example legacy Gemma 3 `language_model.model.` or `vision_tower.` keys) are normalized transparently to match current `PARAM_MAPPING` keys.

```

```{dropdown} 2. Optional Host 0 Hugging Face Hub → GCS caching

When `load_parameters_path` points to a Hub repo (`hf://<org>/<repo>`, `<org>/<repo>`, or left unset to use `HF_IDS[model_name]`):

- **Single-host API discovery:** Only Host 0 (`jax.process_index() == 0`) lists remote files via `HfFileSystem` (`*.safetensors`, plus `config.json` when `safetensors_dynamic_streaming=True`). Avoiding per-host HF API calls prevents HTTP 429 rate limiting on 128+-host jobs.
- **Parallel cache population:** Host 0 lists existing objects under `${BASE_OUTPUT_DIRECTORY}/hf_cache/<org>_<repo>/`, skips any blobs already present, and downloads only missing files using a 32-worker spawned process pool (32 MB upload chunks, up to 5 s random startup jitter, and up to 5 retries per file with 15 s backoff).
- **Cluster barrier:** All other hosts wait on `jax.experimental.multihost_utils.sync_global_devices("dynamic_hf_download_complete")` before reading from GCS.

```

```{dropdown} 3. Default path: distributed contiguous reads and in-memory transforms

Applies when `safetensors_dynamic_streaming=False` (the default).

- **Contiguous leading-axis sharded I/O:** SafeTensors stores tensors in row-major order. On multi-process runs, MaxText shards each tensor along axis 0 only over a 2D `("process", "local")` mesh, so every host reads a single contiguous byte range per tensor. Smaller tensors that cannot divide across all devices are sharded across processes only (then replicated locally) or replicated.
- **Eliminating GCS over-reads:** Multi-process reads pass `SafetensorsOptions(max_over_read_ratio=1.0)` (preventing Orbax from falling back to full-span reads on MoE files with >1,024 tensors) and temporarily set `gcsfs.GCSFileSystem.default_block_size = 0` to disable the 5 MiB `gcsfs` read-ahead buffer during small ranged reads.
- **Refcounted hooks, stacking, and chunked resharding:**
  - As `transform_hf_state_to_mt_state` processes each target key, a reference count drops each HF tensor from memory immediately after its final use (handling HF tensors shared across multiple leaves, such as fused gate/up projections split into `wi_0` and `wi_1`).
  - Hooks run on local device shards whenever possible. If a NumPy-only hook hits a tensor split across hosts, MaxText falls back to 1 GiB sliced cross-host gather/scatter.
  - Decoder layer and MoE expert lists are concatenated via balanced binary-tree stacking to avoid quadratic memory growth, preserving variable collections (`MoEBiasVar`, `Tid2EidVar`) in their expected dtype (for example FP32 router biases). Arrays larger than 1 GiB are resharded in chunks to bound peak HBM.
  - Finally, MaxText verifies that every expected parameter leaf in the target parameter tree was materialized.

```

```{dropdown} 4. Streaming path (experimental)

Applies when `safetensors_dynamic_streaming=True`.

- **Single-pass headers and 64-thread `SafetensorsReader`:** Parses `.safetensors` headers once on initialization and reads slices directly onto local TPU chips via 32 MiB ranged GCS requests across 64 threads per host (including `F8_E8M0` scale dtypes and zero-padded row reads for hooks marked `pads_rows_to_target`). Groups of small sharded tensors whose per-chip slice would be under 4 MiB (such as 16 MB MoE experts) are read whole across devices and rearranged over ICI.
- **Double-buffered layer-by-layer writes:** `None`-mapped synthesized weights (no HF tensor) are generated up front before the read loop starts. All remaining writes are grouped by Hugging Face key prefix (`layers.<idx>.`, with non-layer tensors first) and packed into ~4 GiB/host read calls. While the current chunk is transformed on device and written in place into preallocated target arrays via jitted `dynamic_update_slice` (bounding in-flight writes to 256), a background thread prefetches the next chunk onto host/device memory, keeping transient overhead near two read chunks (~8 GiB/host).

```
