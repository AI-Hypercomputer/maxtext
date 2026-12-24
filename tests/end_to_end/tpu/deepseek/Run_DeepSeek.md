<!--
 # Copyright 2023–2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
 -->

# DeepSeek

DeepSeek is a novel family of open-weights sparse MoE models by DeepSeek AI. The currently supported models are DeepSeek V2-Lite (16B), DeepSeek V3 (671B), DeepSeek R1 (671B), DeepSeek V3.1 (671B), DeepSeek V3.2 (671B), DeepSeek V4-Flash (284B), DeepSeek V4-Pro (1600B), and DeepSeek V4.1-Flash (749B).

* DeepSeek-V3 features advanced techniques, including Multi-Head Latent Attention (MLA), finer-grained and shared experts, Multi-Token Prediction (MTP), and FP8 mixed precision designed for enhanced efficiency and performance.

* DeepSeek R1 also uses V3 architecture. It utilizes cold-start data and large-scale reinforcement learning to incentivize chain-of-thought reasoning without relying solely on supervised fine-tuning.

* DeepSeek-V3.1 shares the same architecture as V3, but features an improved checkpoint that supports hybrid thinking modes, improved performance in agentic tasks, and higher thinking efficiency.

* DeepSeek-V3.2 introduces [DeepSeek Sparse Attention](https://arxiv.org/pdf/2512.02556) (DSA), successfully reduces computational complexity while preserving model performance in long-context scenarios.

* DeepSeek V4-Flash (284B) and DeepSeek V4-Pro (1600B) introduce radical architectural shifts, moving to Hybrid Attention (combining Compressed Sparse Attention and Heavily Compressed Attention) and Manifold-Constrained Hyper-Connections (mHC).

* DeepSeek V4.1-Flash (749B total: 748.5B text and 0.49B vision across 40 decoder layers and 32 ViT layers; [`deepseek4.1-flash.yml`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/models/deepseek4.1-flash.yml)) combines sliding-window attention (SWA) and compressed sparse attention with a Lightning Indexer, Engram conditional N-gram memory, 4-stream Manifold-Constrained Hyper-Connections (mHC), 384 routed + 1 shared MoE experts, and native multimodal vision input.

**Please note:**
* To leverage MLA with Flash Attention, ensure you have the latest JAX version.
* The provided TPU configurations are examples and not mandatory.
* For V3.1 & R1, use existing V3 671B model configurations, as it shares the same architecture.

## Checkpoint conversion

> [!TIP]
> When loading directly at runtime with `source_checkpoint_layout=safetensors_dynamic` (setting `load_parameters_path` to a `gs://...` SafeTensors directory or `hf://deepseek-ai/...`), MaxText automatically dequantizes official `FP8` and `MXFP4` DeepSeek checkpoints (`DeepSeek-V3`, `DeepSeek-R1`, `DeepSeek-V3.1`, `DeepSeek-V3.2`, `DeepSeek-V4-Flash`, `DeepSeek-V4-Pro`) to `BF16` on the fly—no offline `deepseek_dequantize.py` `BF16` conversion step is needed. On 671B / 1600B slices where holding both the raw HF shards and full `BF16` weights in HBM simultaneously exceeds device memory, pass `safetensors_dynamic_streaming=true` to stream and dequantize a few decoder layers at a time. Offline Orbax conversion via `to_maxtext.py` or `convert_deepseek_family_ckpt.py` still uses `deepseek_dequantize.py` below.

To get started, follow the instructions at HuggingFace ([V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite)) to download the model. Currently for V3, V3.1, and R1, it uses mixed precision fp8 & bf16 weights. To convert all FP8 weights to BF16, use the script [here](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/checkpoint_conversion/standalone_scripts/deepseek_dequantize.py). Once downloaded and converted to BF16:
* run [convert_deepseek_family_ckpt.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/checkpoint_conversion/standalone_scripts/convert_deepseek_family_ckpt.py) to convert the checkpoint for MaxText compatibility in [Orbax](https://orbax.readthedocs.io/en/latest/guides/checkpoint/orbax_checkpoint_101.html) for training and fine-tuning. When converting a checkpoint with MTP layers (like DeepSeek-V3), be sure to add the `--enable_mtp` flag to process them correctly. The conversion script maps the MTP-specific final normalization layer (`model.layers.61.shared_head.norm.weight`) to `mtp_block.mtp_layer_1.mtp_1_final_norm.scale`, while sharing the vocabulary embedding and output projection head with the base model.
* run [convert_deepseek_family_unscanned_ckpt.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/checkpoint_conversion/standalone_scripts/convert_deepseek_family_unscanned_ckpt.py) to convert the checkpoint to unscanned version in Orbax for decoding.

### Checkpoint conversion for V3.2 and V4
For V3.2 (671B), V4-Flash (284B), and V4-Pro (1600B), we use the unified conversion script `src/maxtext/checkpoint_conversion/to_maxtext.py`, or the end-to-end conversion scripts [`v4-284b/1_test_deepseek.sh`](v4-284b/1_test_deepseek.sh) and [`v4-1600b/1_test_deepseek.sh`](v4-1600b/1_test_deepseek.sh).

#### 1. Download Model Weights
Download the Hugging Face weights to your local environment:
* For V3.2: [deepseek-ai/DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)
* For V4-Flash: [deepseek-ai/DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
* For V4-Pro: [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)
* For V4.1-Flash: [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (skip steps 2–3 below and see [DeepSeek-V4.1-Flash](#deepseek-v41-flash-749b))

#### 2. Dequantize Weights (if in FP8/FP4)
If downloading the quantized weights, convert them from FP8/FP4 to BF16 using [deepseek_dequantize.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/checkpoint_conversion/standalone_scripts/deepseek_dequantize.py) on CPU:  

```bash
python3 -m maxtext.checkpoint_conversion.standalone_scripts.deepseek_dequantize \
    --input-path=<local_fp8_path> \
    --output-path=<local_bf16_path>  
```
*(Alternatively, use the official DeepSeek script [fp8_cast_bf16.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/fp8_cast_bf16.py) to convert on GPU).*

#### 3. Convert to MaxText-compatible Orbax format
Execute the following command to finalize the conversion. Ensure your environment variables (`$BASE_OUTPUT_PATH`, `$HF_TOKEN`, and `$BF16_LOCAL_PATH`) are exported before running. Set `MODEL_NAME` to `deepseek3.2-671b`, `deepseek4-284b`, or `deepseek4-1600b`. Setting `scan_layers=true` generates scanned Orbax format for training and fine-tuning. Setting `scan_layers=false` generates unscanned format in Orbax for decoding.

Canonical pre-converted assets:
* **DeepSeek V4-Flash (284B)**:
  * Scanned Checkpoint: `gs://maxtext-deepseek/deepseek4-284b/2026-09-30/scanned/0/items`
  * Unscanned Checkpoint: `gs://maxtext-deepseek/deepseek4-284b/2026-09-30/unscanned/0/items`
  * Golden Logits: `gs://maxtext-test-assets/golden_data_deepseek4-284b-topk512.jsonl`
* **DeepSeek V4-Pro (1600B)**:
  * Scanned Checkpoint: `gs://maxtext-deepseek/deepseek4-1600b/2026-10-03/scanned/0/items`
  * Unscanned Checkpoint: `gs://maxtext-deepseek/deepseek4-1600b/2026-10-03/unscanned/0/items`
  * Hash-Routing Table: `gs://maxtext-deepseek/deepseek4-1600b/2026-10-03/tid2eid.safetensors`
  * Golden Logits: `gs://maxtext-test-assets/golden_data_deepseek4-1600b.jsonl`

> [!TIP]
> For large models like V3.2 and V4, you can optionally speed up the conversion drastically on large CPU machines by sharding checkpoint across simulated cpu devices and eagerly loading tensors. E.g., appending `--simulated_cpu_devices_count=16 --lazy_load_tensors=False` to the command.


```bash
# scanned
python3 -m maxtext.checkpoint_conversion.to_maxtext \
    src/maxtext/configs/base.yml \
    model_name=${MODEL_NAME} \
    scan_layers=true \
    base_output_directory=$BASE_OUTPUT_PATH/scanned \
    hf_access_token=$HF_TOKEN \
    hardware=cpu \
    skip_jax_distributed_system=True \
    --hf_model_path=$BF16_LOCAL_PATH \
    --save_dtype=bfloat16

# unscanned
python3 -m maxtext.checkpoint_conversion.to_maxtext \
    src/maxtext/configs/base.yml \
    model_name=${MODEL_NAME} \
    scan_layers=false \
    attention=dot_product \
    base_output_directory=$BASE_OUTPUT_PATH/unscanned \
    hf_access_token=$HF_TOKEN \
    hardware=cpu \
    skip_jax_distributed_system=True \
    --hf_model_path=$BF16_LOCAL_PATH \
    --save_dtype=bfloat16
```


## Pre-training
You can train from scratch or resume from a converted scanned checkpoint. The pre-training process and options are similar across all DeepSeek models.

Here is an example command template. Export the variables `MODEL_NAME` (e.g., `deepseek3-671b`, `deepseek4-284b`), `TOKENIZER_PATH` (e.g., `deepseek-ai/DeepSeek-V3`, `deepseek-ai/DeepSeek-V4-Flash`), and customize other arguments such as `attention` (`flash` or `dot_product`), `opt_type` (`sgd`, `adamw`, or `muon`), and parallelism topology configs to match your model and setup:

# Note: DSV4 does not yet support flash attention; use dot_product for now.
```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=matmul_pre_training \
    per_device_batch_size=1 \
    enable_checkpointing=false \
    model_name=${MODEL_NAME} \
    ici_fsdp_parallelism=-1 \
    steps=5 \
    max_target_length=1024 \
    async_checkpointing=false \
    tokenizer_type=huggingface \
    tokenizer_path=${TOKENIZER_PATH} \
    attention=dot_product \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    megablox=False \
    sparse_matmul=False \
    dataset_type=grain \
    grain_file_type=tfrecord \
    dataset_path=${DATASET_PATH?}
```

## Fine-tuning

After you have a MaxText compatible checkpoint, you could fine-tune it with different datasets.

One example command to run general finetuning with V3 on v5p-256.

```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=matmul_fine_tuning \
    dataset_type=grain \
    grain_file_type=tfrecord \
    dataset_path=${DATASET_PATH?} \
    load_parameters_path=${SCANNED_CKPT_PATH?} \
    per_device_batch_size=1 \
    model_name=deepseek3-671b \
    steps=5 \
    max_target_length=1024 \
    async_checkpointing=false \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V3 \
    attention=flash \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    megablox=False \
    sparse_matmul=False \
    enable_checkpointing=true \
    ici_expert_parallelism=128 \
    ici_fsdp_parallelism=1
```

Fine-tuning with MTP on v5p-256

DeepSeek-V3 Multi-Token Prediction (MTP) predicts additional future tokens using auxiliary transformer blocks. Each MTP block:
1. Combines representations via dual input normalization (`embedding_norm`, `hidden_state_norm`) and linear projection (`projection`).
2. Processes tokens through a full Transformer decoder layer (MLA + MoE).
3. Applies a dedicated MTP final RMSNorm (`final_norm` / `shared_head.norm`) before projecting through the shared embedding output head to compute MTP loss.

The total training loss combines the base model loss and scaled MTP auxiliary loss:
```
total_loss = main_model_loss + (mtp_loss_scaling_factor * mtp_loss)
```

```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=deepseek_mtp_finetuning \
    dataset_type=grain \
    grain_file_type=tfrecord \
    dataset_path=${DATASET_PATH?} \
    load_parameters_path=${SCANNED_CKPT_PATH?} \
    per_device_batch_size=1 \
    model_name=deepseek3-671b \
    steps=10000 \
    max_target_length=2048 \
    ici_fsdp_parallelism=128 \
    attention=flash \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V3 \
    # MTP-specific flags
    mtp_num_layers=1 \
    mtp_loss_scaling_factor=0.1
```

One example command to run supervised finetuning with V3 on v5p-256. Supervised fine-tuning is only working with HuggingFace conversational datasets. And, you can customize the dataset path using the `hf_path` config and provide your access token with `hf_access_token` config.

```sh
python3 -m maxtext.trainers.post_train.sft.train_sft_native src/maxtext/configs/post_train/sft.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    load_parameters_path=${SCANNED_CKPT_PATH?} \
    run_name=matmul_supervised_fine_tuning \
    per_device_batch_size=1 \
    model_name=deepseek3-671b \
    steps=5 \
    max_target_length=1024 \
    async_checkpointing=false \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V3 \
    attention=flash \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    megablox=False \
    sparse_matmul=False \
    enable_checkpointing=true \
    ici_expert_parallelism=128 \
    ici_fsdp_parallelism=1 \
    dataset_type=hf
```

## Continued pre-training for V3.2 Sparse Attention

**DeepSeek Sparse Attention (DSA)** enhances the Multi-Head Latent Attention (MLA) architecture by introducing a **Lightning Indexer**, which selects the top-k tokens for attention. Note that Indexer is activated only if `max_target_length` > `indexer_topk` (2048).

DeepSeek-V3.2 is instantiated from DeepSeek-V3.1 and undergoes continued pre-training to adapt this indexer via a two-stage strategy: **Dense Warm-up** and **Sparse Training**.

1. **Dense Warmup Stage**
The indexer is trained exclusively using dense indexer loss while all other model parameters remain frozen.  
```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=indexer_dense_warmup \
    model_name=deepseek3.2-671b \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V3.2 \
    per_device_batch_size=1 \
    enable_checkpointing=false \
    async_checkpointing=false \
    ici_fsdp_parallelism=128 \
    steps=5 \
    # Indexer is activated only if max_target_length > indexer_topk (2048)
    max_target_length=4096 \
    attention=flash \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    megablox=True \
    sparse_matmul=True \
    dataset_type=synthetic \
    # Indexer training specific flags
    indexer_loss_scaling_factor=0.01 \
    indexer_sparse_training=False \
    trainable_parameters_mask=['.*indexer.*']
```
2. **Sparse Training Stage**
The indexer is trained with sparse indexer loss, while the remaining model parameters are unfrozen and updated using standard language modeling loss.  
```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=indexer_sparse_training \
    model_name=deepseek3.2-671b \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V3.2 \
    per_device_batch_size=1 \
    enable_checkpointing=false \
    async_checkpointing=false \
    ici_fsdp_parallelism=128 \
    steps=5 \
    # Indexer is activated only if max_target_length > indexer_topk (2048)
    max_target_length=4096 \
    attention=flash \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    megablox=True \
    sparse_matmul=True \
    dataset_type=synthetic \
    # Indexer training specific flags
    indexer_loss_scaling_factor=0.01 \  
    indexer_sparse_training=True
```

## Pre-training for DeepSeek-V4

DeepSeek-V4 employs a hybrid attention architecture across its layers, interleaving Sliding Window Attention (SWA), Highly Compressed Attention (HCA), and **Compressed Sparse Attention (CSA)**. The CSA layers incorporate a **Lightning Indexer** that selects top-k compressed blocks. Note that the indexer is activated only if `max_target_length // 4` > `indexer_topk`.

As described in the DeepSeek-V4 technical report (Section 4.2.2), sparse attention pre-training follows a three-stage strategy: **Dense Pre-training**, **Lightning Indexer Warm-up**, and **Sparse Pre-training**.

`deepseek4-284b.yml` sets `use_indexer: true`. Enabling the indexer loss (`indexer_loss_scaling_factor > 0`) requires `indexer_topk` (512) < `max_target_length // 4`, i.e. `max_target_length >= 4096`. `indexer_sparse_training` selects dense warm-up (`false`) or sparse training (`true`) and only takes effect when the indexer loss is enabled. Overriding a key set in `deepseek4-284b.yml` (e.g. `use_indexer`) needs `override_model_config=true`.

1. **Dense Pre-training Stage**
The model is pre-trained with standard dense attention across all tokens (first 1T tokens) before attention sparsity is introduced.
```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=dsv4_dense_pretraining \
    model_name=deepseek4-284b \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V4-Flash \
    per_device_batch_size=1 \
    enable_checkpointing=false \
    async_checkpointing=false \
    ici_fsdp_parallelism=-1 \
    opt_type=sgd \
    steps=20 \
    max_target_length=4096 \
    attention=dot_product \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    dataset_type=synthetic \
    override_model_config=true \
    use_indexer=false \
    indexer_loss_scaling_factor=0.0
```

2. **Lightning Indexer Warmup Stage**
When attention sparsity is introduced, the lightning indexer undergoes a short warmup stage via KL divergence distillation while the main model parameters remain frozen and language modeling loss is skipped.
```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=dsv4_indexer_warmup \
    model_name=deepseek4-284b \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V4-Flash \
    load_parameters_path=${SCANNED_CKPT_PATH?} \
    per_device_batch_size=1 \
    enable_checkpointing=false \
    async_checkpointing=false \
    ici_fsdp_parallelism=-1 \
    opt_type=sgd \
    steps=20 \
    max_target_length=4096 \
    attention=dot_product \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    dataset_type=synthetic \
    override_model_config=true \
    indexer_sparse_training=false \
    indexer_loss_scaling_factor=1.0 \
    trainable_parameters_mask=['.*indexer.*']
```

3. **Sparse Pre-training Stage**
The model trains with sparse attention for the remainder of pre-training, where core attention attends only to the top-k selected compressed blocks and the indexer continues to train jointly.
```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=dsv4_sparse_pretraining \
    model_name=deepseek4-284b \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V4-Flash \
    load_parameters_path=${SCANNED_CKPT_PATH?} \
    per_device_batch_size=1 \
    enable_checkpointing=false \
    async_checkpointing=false \
    ici_fsdp_parallelism=-1 \
    opt_type=sgd \
    steps=20 \
    max_target_length=4096 \
    attention=dot_product \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    dataset_type=synthetic \
    indexer_sparse_training=true \
    indexer_loss_scaling_factor=1.0
```

For V4-Pro (deepseek4-1600b) on a single tpu7x 4x4x8 slice (128 chips, 256 TensorCores):
```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=dsv4_pro_sparse_pretraining \
    model_name=deepseek4-1600b \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V4-Pro \
    load_parameters_path=${SCANNED_CKPT_PATH?} \
    per_device_batch_size=3 \
    enable_checkpointing=false \
    async_checkpointing=false \
    ici_fsdp_parallelism=8 \
    ici_expert_parallelism=32 \
    dcn_fsdp_parallelism=1 \
    dcn_data_parallelism=1 \
    ragged_buffer_factor=2.0 \
    megablox=False \
    sparse_matmul=True \
    remat_policy=full \
    opt_type=sgd \
    steps=20 \
    max_target_length=1024 \
    attention=dot_product \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    dataset_type=synthetic \
    override_model_config=true \
    indexer_topk=64 \
    indexer_sparse_training=true \
    indexer_loss_scaling_factor=1.0
```

## Decoding
One example command to run decoding with V3 on v5p-256 with unscanned checkpoint for fast decoding.

```sh
python3 -m maxtext.inference.decode src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=decode \
    model_name=deepseek3-671b \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V3 \
    hf_access_token=${HF_TOKEN?} \
    load_parameters_path=${UNSCANNED_CKPT_PATH?} \
    scan_layers=False \
    enable_checkpointing=true \
    async_checkpointing=false \
    per_device_batch_size=1 \
    max_prefill_predict_length=100 \
    max_target_length=1024 \
    attention=dot_product \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    megablox=False \
    sparse_matmul=False \
    ici_tensor_parallelism=128 \
    ici_fsdp_parallelism=1 \
    prompt="An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and outputs are all vectors. The output is "
```

One example command to run decoding with DeepSeek V4-Pro (1600B) on the unscanned checkpoint, with the flags of the end-to-end decode stage:

```sh
python3 -m maxtext.inference.decode src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=decode_v4_pro \
    model_name=deepseek4-1600b \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V4-Pro \
    load_parameters_path=${UNSCANNED_CKPT_PATH?} \
    scan_layers=False \
    attention=dot_product \
    sparse_matmul=True \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    per_device_batch_size=1 \
    max_prefill_predict_length=64 \
    max_target_length=512 \
    ici_fsdp_parallelism=-1 \
    ici_tensor_parallelism=1 \
    ici_expert_parallelism=16 \
    checkpoint_storage_concurrent_gb=1024 \
    mla_naive_kvcache=false \
    prompt="An attention function can be described as..."
```

## Correctness
To verify the correctness of the model implementation, we perform two primary checks:

* **Logit Comparison**: We compare the logits generated by our implementation against those from a HuggingFace implementation for a set of given prompts.
* **MMLU Score Validation**: We validate the MMLU score against established benchmarks.

One example command to generate golden logits from HuggingFace for V2-Lite.

```sh
python3 -m tests.assets.logits_generation.generate_hf_golden_logits \
    --model-id=deepseek-ai/DeepSeek-V2-Lite \
    --output-path=golden_DeepSeek-V2-Lite.jsonl \
    --prompts='I love to;Today is a;What is the'
```

You should be able to see logs like below:

```
...
File is stored locally at golden_DeepSeek-V2-Lite.jsonl.
```

Run command below to compare logits between HuggingFace and MaxText.

```sh
python3 -m tests.utils.forward_pass_logit_checker \
    src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY?} \
    run_name=forward_pass_test \
    model_name=deepseek2-16b \
    tokenizer_type=huggingface \
    tokenizer_path=deepseek-ai/DeepSeek-V2-Lite \
    load_parameters_path=${UNSCANNED_CKPT_PATH?} \
    scan_layers=false \
    per_device_batch_size=1 \
    max_prefill_predict_length=4 \
    max_target_length=4 \
    sparse_matmul=False \
    dtype=float32 \
    activations_in_float32=true \
    matmul_precision=high \
    --max_kl_div=2e-4 \
    --golden_logits_path=golden_DeepSeek-V2-Lite.jsonl
```

To run MMLU benchmarks and validate the model's performance, follow the instructions provided [here](https://github.com/AI-Hypercomputer/maxtext/blob/main/benchmarks/api_server/README.md).

### Logit comparison for V4-284b

Forward-pass logits for DeepSeek V4-Flash (`deepseek4-284b`) are compared against official reference golden logits generated with the unmodified HuggingFace `index_topk=512` hyperparameter (`gs://maxtext-test-assets/golden_data_deepseek4-284b-topk512.jsonl`):

```sh
gcloud storage cp gs://maxtext-test-assets/golden_data_deepseek4-284b-topk512.jsonl /tmp/golden_data_deepseek4-284b.jsonl
python3 -m tests.utils.forward_pass_logit_checker \
    src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_PATH} \
    run_name=ds4-parity \
    load_parameters_path=${UNSCANNED_CKPT_PATH} \
    scan_layers=False \
    attention=dot_product \
    per_device_batch_size=1 \
    model_name=deepseek4-284b \
    override_model_config=True \
    indexer_topk=512 \
    max_target_length=512 \
    sparse_matmul=True \
    megablox=False \
    ici_fsdp_parallelism=1 \
    ici_expert_parallelism=-1 \
    weight_dtype=bfloat16 \
    dtype=bfloat16 \
    activations_in_float32=false \
    matmul_precision=highest \
    float32_logits=false \
    float32_qk_product=false \
    --golden_logits_path=/tmp/golden_data_deepseek4-284b.jsonl \
    --max_kl_div=0.42 \
    --clip_logits_epsilon=1e-6
```

### Logit comparison for V4-Pro (1600B)

```sh
gcloud storage cp gs://maxtext-test-assets/golden_data_deepseek4-1600b.jsonl /tmp/golden_data_deepseek4-1600b.jsonl
python3 -m tests.utils.forward_pass_logit_checker \
    src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_PATH} \
    run_name=ds4_pro_parity \
    load_parameters_path=${UNSCANNED_CKPT_PATH} \
    scan_layers=False \
    attention=dot_product \
    per_device_batch_size=1 \
    model_name=deepseek4-1600b \
    override_model_config=True \
    indexer_topk=1024 \
    max_target_length=512 \
    max_prefill_predict_length=512 \
    activations_in_float32=false \
    matmul_precision=highest \
    float32_logits=false \
    float32_qk_product=false \
    sparse_matmul=True \
    megablox=False \
    ici_fsdp_parallelism=-1 \
    dcn_fsdp_parallelism=-1 \
    dcn_data_parallelism=1 \
    ici_expert_parallelism=16 \
    ici_tensor_parallelism=1 \
    ici_context_parallelism=1 \
    weight_dtype=bfloat16 \
    dtype=bfloat16 \
    --golden_logits_path=/tmp/golden_data_deepseek4-1600b.jsonl \
    --max_kl_div=0.42 \
    --clip_logits_epsilon=1e-6
```

### End-to-end test for V4-284b

[`v4-284b/2_test_deepseek.sh`](v4-284b/2_test_deepseek.sh) runs three stages against a converted checkpoint. Each can be skipped with `RUN_LOGIT`, `RUN_PRETRAIN` or `RUN_DECODE=false`.

1. **Logit check**: `forward_pass_logit_checker` on the unscanned checkpoint with `indexer_topk=512`, compared against `gs://maxtext-test-assets/golden_data_deepseek4-284b-topk512.jsonl`. Fails if the max per-token KL divergence exceeds `MAX_KL_DIV` (default `0.42`).
2. **Pre-train**: 20 steps of sparse pre-training (`indexer_sparse_training=true`, `indexer_loss_scaling_factor=1.0`, `max_target_length=4096`) from the scanned checkpoint. Fails unless the final `loss` and `lm_loss` are finite and strictly positive.
3. **Decode**: `maxtext.inference.decode` on the unscanned checkpoint. Fails unless the output starts with `DECODE_ASSERT`.

### End-to-end test for V4-Pro (1600B)

Automated checkpoint conversion is handled via [`v4-1600b/1_test_deepseek.sh`](v4-1600b/1_test_deepseek.sh), and full pipeline verification is executed via [`v4-1600b/2_test_deepseek.sh`](v4-1600b/2_test_deepseek.sh):

1. **Logit check**: `forward_pass_logit_checker` on the unscanned checkpoint with `indexer_topk=1024`, compared against `gs://maxtext-test-assets/golden_data_deepseek4-1600b.jsonl`. Fails if max per-token KL divergence exceeds `MAX_KL_DIV` (default `0.42`). The same check runs on the scanned checkpoint (`RUN_SCANNED_LOGIT_CHECK`, default `true`).
2. **Pre-train**: `STEPS` (default 20) steps of sparse pre-training (`indexer_sparse_training=true`, `indexer_loss_scaling_factor=1.0`, `indexer_topk=64`, `max_target_length=1024`) from `gs://maxtext-deepseek/deepseek4-1600b/2026-10-03/scanned/0/items`. Fails unless final `loss` and `lm_loss` are finite and strictly positive.
3. **SFT**: `SFT_STEPS` (default 5) steps of `train_sft_native` (`post_train/sft.yml`, `max_target_length=1024`, `opt_type=sgd`) from the scanned checkpoint. Fails unless every step's `loss` is finite and strictly positive.
4. **Decode**: `maxtext.inference.decode` on `gs://maxtext-deepseek/deepseek4-1600b/2026-10-03/unscanned/0/items`. Fails unless output text satisfies `DECODE_ASSERT`.

## DeepSeek-V4.1-Flash (749B)

DeepSeek V4.1-Flash (`model_name=deepseek4.1-flash`, [`deepseek4.1-flash.yml`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/models/deepseek4.1-flash.yml)) supports text and multimodal pre-training and single-shot forward-pass logit verification across 40 decoder layers and a 32-layer vision tower.

### Checkpoint loading and conversion

Unlike DeepSeek-V3 and V4, V4.1-Flash does not need the standalone `deepseek_dequantize.py` script; both streaming SafeTensors loading and `to_maxtext.py` dequantize the release FP8/FP4 block-scaled weights directly.

* **Streaming SafeTensors (recommended for TPU startup):** Pass `source_checkpoint_layout=safetensors_dynamic safetensors_dynamic_streaming=true load_parameters_path=${HF_CKPT_PATH}` directly to training or evaluation scripts (see [`v4.1-flash/2_test_deepseek41_mm.sh`](v4.1-flash/2_test_deepseek41_mm.sh)). `safetensors_dynamic_streaming=true` is required for release checkpoints with `F8_E8M0` block scales: it streams weights a few layers at a time to keep host and HBM memory bounded and avoids an Orbax metadata error on `F8_E8M0` tensors.
* **Offline CPU conversion:** `src/maxtext/checkpoint_conversion/to_maxtext.py` dequantizes FP8 `32x32` linear weights, FP4 `1x32` expert weights, and FP8 `1x32` Engram table weights directly to BF16 (`--save_dtype=bfloat16`). Because lazy tensor loading is not supported for multimodal checkpoints, pass `--lazy_load_tensors=False` when `use_multimodal=true`:

```sh
python3 -m maxtext.checkpoint_conversion.to_maxtext \
    src/maxtext/configs/base.yml \
    model_name=deepseek4.1-flash \
    scan_layers=true \
    base_output_directory=${BASE_OUTPUT_DIRECTORY} \
    hf_access_token=${HF_TOKEN} \
    hardware=cpu \
    skip_jax_distributed_system=True \
    use_multimodal=true \
    vision_encoder_block=deepseek41 \
    --hf_model_path=${HF_CKPT_PATH} \
    --save_dtype=bfloat16 \
    --lazy_load_tensors=False
```

To export back to an unquantized BF16 Hugging Face checkpoint, use `src/maxtext/checkpoint_conversion/to_huggingface.py` (quantized FP8/FP4 export is not supported, so `quantization_config` is stripped on export).

### Multimodal input

Multimodal runs use the `deepseek41` 32-layer ViT and aligner tower (`src/maxtext/models/deepseek41_vision.py`, `src/maxtext/multimodal/processor_deepseek41.py`) configured in `src/maxtext/configs/models/deepseek4.1-flash.yml`:

* **Model flags:** `use_multimodal=true`, `vision_encoder_block=deepseek41`, `ds41_image_token_id=129264`, `dtype_mm=bfloat16` (`float32` for parity checks), and `freeze_vision_encoder_params=true`.
* **Dynamic patch grids:** For Hugging Face and Grain datasets, `processor_deepseek41.py` plans per-image aspect-preserving patch grids (`image_grids`, `int32[B, N, 2]`, bounded by `ds41_vision_min_pixels=295936` (`544x544`), `ds41_vision_max_n_token=1024`, and `ds41_vision_downsample_ratio=3`). When `image_grids` is omitted (such as with `dataset_type=synthetic`), execution falls back to static `ds41_vision_grid=[39,39]`.

### Multimodal pre-training example

This example targets a `tpu7x-128` slice (64 chips / 128 devices, so `per_device_batch_size=0.125` gives global batch size 16 on a 128-device slice; any slice requires `>= 16` devices for `ici_expert_parallelism=16`). It runs 20 steps of synthetic multimodal pre-training with streaming SafeTensors loading and activation quantization emulation enabled (`ds41_activation_quant=true`, which defaults to `false` in `deepseek4.1-flash.yml` and requires the dense non-dropping MoE path: `sparse_matmul=false capacity_factor=-1`):

```sh
python3 -m maxtext.trainers.pre_train.train \
    src/maxtext/configs/base.yml \
    base_output_directory=${BASE_OUTPUT_DIRECTORY} \
    run_name=ds41_mm_pretrain \
    model_name=deepseek4.1-flash \
    override_model_config=true \
    load_parameters_path=${HF_CKPT_PATH} \
    source_checkpoint_layout=safetensors_dynamic \
    safetensors_dynamic_streaming=true \
    scan_layers=true \
    dtype=bfloat16 \
    weight_dtype=bfloat16 \
    dtype_mm=bfloat16 \
    matmul_precision=default \
    remat_policy=full \
    ds41_activation_quant=true \
    ici_fsdp_parallelism=-1 \
    ici_expert_parallelism=16 \
    sparse_matmul=false \
    capacity_factor=-1 \
    opt_type=adamw \
    enable_checkpointing=false \
    save_checkpoint_on_completion=false \
    steps=20 \
    max_target_length=512 \
    per_device_batch_size=0.125 \
    use_multimodal=true \
    vision_encoder_block=deepseek41 \
    freeze_vision_encoder_params=true \
    dataset_type=synthetic \
    max_num_images_per_example=1 \
    ds41_vision_grid='[39,39]' \
    indexer_sparse_training=true \
    indexer_loss_scaling_factor=0.0
```

### End-to-end test stages and measured TPU v7x results

[`v4.1-flash/2_test_deepseek41_mm.sh`](v4.1-flash/2_test_deepseek41_mm.sh) runs three comma-separated `STAGES` (`scanned_logits,unscanned_logits,train_e2e`) and requires `HF_CKPT_PATH` and `OUTPUT_DIR` (plus `GOLDEN_TEXT_PKL` for logit stages, which also read multimodal goldens via `GOLDEN_MM_DIR` or, when unset, fetch them from `MM_GOLDEN_GCS_PREFIX`, default `gs://maxtext-deepseek/deepseek4.1-flash/golden/mm_v3`). The two logit stages check forward-pass parity against [`v4.1-flash/thresholds.json`](v4.1-flash/thresholds.json) using `tests/utils/deepseek_v41/logit_runner.py` with teacher-forced MoE/indexer routing replay (`tests/utils/deepseek_v41_frozen_topk.py`) on multimodal prompts:

1. **`scanned_logits`** (`scan_layers=true`, `max_target_length=1024`, `dtype=float32`, `dtype_mm=float32`, `matmul_precision=highest`, `ds41_activation_quant=false`): checks three short text prompts (`max_kl <= 2e-7`, `10/10` top-10 token match) and four multimodal prompts on text-token positions (`max_kl <= 0.025` for three short prompts `L1`–`L3` up to 512 tokens; `<= 0.05` for the ~900-token 4-image prompt `L4`; `10/10` top-10 match). Set `ENABLE_LONG_TEXT_GATE=1` to also gate the 462-token long-text prompt.
2. **`unscanned_logits`** (`scan_layers=false`): runs the same short-text, optional long-text (`ENABLE_LONG_TEXT_GATE=1`), and four multimodal parity checks on unscanned layers.
3. **`train_e2e`** (`TRAIN_STEPS=20`, `scan_layers=true`, `dtype=bfloat16`, `dtype_mm=bfloat16`, `ds41_activation_quant=true`, `sparse_matmul=false`, `capacity_factor=-1`, `opt_type=adamw`, `remat_policy=full`, `max_target_length=512`, `per_device_batch_size=0.125`): fails unless all 20 steps record finite, strictly positive `learning/loss`.

Measured results on 64 dual-core TPU v7x chips (`tpu7x-128`, 128 TensorCores, `4x4x4` topology, 16 hosts):

| Stage | Status | Key Measured Results |
|---|---|---|
| `scanned_logits` | PASS | `7/7` gated prompts (3 short text + 4 multimodal; 462-token prompt skipped with default `ENABLE_LONG_TEXT_GATE=0`): short text max KL `1.017e-11`, `1.681e-11`, `1.879e-11` (`10/10` top-10); multimodal prompts `L1`–`L4` text-position max KL `9.654e-09`, `1.259e-09`, `3.135e-10`, `8.394e-09` (`1.0` top-1 agreement, `10/10` top-10) |
| `unscanned_logits` | PASS | `7/7` gated prompts (3 short text + 4 multimodal; 462-token prompt skipped with default `ENABLE_LONG_TEXT_GATE=0`): short text max KL `1.541e-11`, `1.058e-11`, `1.807e-11` (`10/10` top-10); multimodal prompts `L1`–`L4` text-position max KL `9.048e-09`, `1.441e-09`, `3.261e-10`, `8.456e-09` (`1.0` top-1 agreement, `10/10` top-10) |
| `train_e2e` | PASS | `20/20` finite steps; total loss `14.230709 -> 11.297098` (`lm_loss` `14.221397 -> 11.287199`, `moe_lb_loss` `0.009311 -> 0.009899`); `0.000000` MoE dropped-token fraction; `35.65 / 94.74 GiB` post-init HBM (`37.63%`); `~3.06 s/step` |

### Known limitations

* **Autoregressive decode not implemented:** DeepSeek V4.1-Flash supports training and single-shot prefill only (no KV cache yet); `src/maxtext/layers/nnx_decoders.py` raises `NotImplementedError` for autoregressive decode or chunked prefill.
* **Long context (`>= 32K`) untested:** Multi-host training and forward-logit parity at sequence lengths `>= 32768` (including `ici_tensor_parallelism > 1` and `ici_context_parallelism > 1`) have not yet been verified.
* **Sequence packing unsupported:** `packing=false` is enforced in `src/maxtext/configs/models/deepseek4.1-flash.yml` and validated in `src/maxtext/configs/types.py`.
* **Opt-in DSpark (MTP speculative draft head):** Disabled by default in `deepseek4.1-flash.yml`; pass `ds41_dspark_num_layers=3 ds41_dspark_block_size=5` to enable the 3-stage draft head and load all 2,401 `mtp.*` checkpoint keys (cannot be combined with legacy `mtp_num_layers > 0`).
* **Unsupported parallelism and loading options:** Pipeline parallelism (`ici_pipeline_parallelism > 1` or `dcn_pipeline_parallelism > 1`), `prefetch_fsdp_weights=true`, and `source_checkpoint_layout=safetensors_dynamic` with `enable_single_controller=true` (Pathways) are not supported.

## MLA Optimization

To optimize Multi-Head Latent Attention (MLA) performance, you can enable sliced projections.

*   **Flag**: `use_sliced_mla_proj` (default: `False`)
*   **Description**: When set to `True`, it slices the projection kernel weights before contraction in MLA, instead of running the full projection followed by `jnp.split`. This can improve performance.
*   **Constraint**: Sliced contraction is only supported when quantization is disabled (`quant=None`).

## YaRN RoPE Optimization

To optimize YaRN Rotary Position Embedding (RoPE) performance, you can enable pairwise RoPE.

*   **Flag**: `rope_pairwise` (default: `False`)
*   **Description**: When set to `True`, it keeps the rank-5 pair tensor intact (shape `[batch_size, sequence_length, num_heads, half_dim, 2]`, where `half_dim` represents the independent 2D rotation planes and `2` contains `[real, imag]` coordinates) and returns interleaved RoPE, avoiding complex number creation and some tensor reshaping.
*   **Constraint**: `rope_pairwise=True` requires `rope_interleave=True`.

## Supported MoE strategy
* Dropless
  * [MegaBlocks](https://arxiv.org/abs/2211.15841) implementation with flag `sparse_matmul=True megablox=True`.
  * [JAX ragged_dot](https://github.com/jax-ml/jax/blob/a8fb0e01f8d083fff337d3c26375bb1b77344a99/jax/_src/lax/lax.py#L2415) implementation with flag `sparse_matmul=True megablox=False`.
  * General dense matmul implementation with flag `sparse_matmul=False capacity_factor=-1`.
* Dropping implementation with flag `sparse_matmul=False` and reasonable `capacity_factor`, commonly used from 1 to 1.25.

See more examples in scripts for [V2-Lite](v2-16b), [V3](v3-671b), [V3.2](v3.2-671b), [V4](v4-284b), [V4-Pro](v4-1600b), and [V4.1-Flash](v4.1-flash).
