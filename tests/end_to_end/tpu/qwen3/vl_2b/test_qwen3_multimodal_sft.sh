#!/bin/bash

# Validates the Qwen3-VL-2B SFT multimodal pipeline using a pre-converted MaxText checkpoint.

# The flow of this script is as follows:
# 1. Run inference on the pre-converted checkpoint.
# 2. Run SFT of Qwen3-VL-2B on ChartQA dataset with the converted checkpoint.
# 3. Run inference on the checkpoint produced by the SFT run.

# Usage:
# export HF_TOKEN=<your Hugging Face access token>
# export RUN_ID=$(date +%Y-%m-%d-%H-%M-%S)
# bash tests/end_to_end/cpu/qwen3/vl_2b/test_qwen3_to_mt.sh $RUN_ID true
# bash test_qwen3_multimodal_sft.sh $RUN_ID

# Note: You can stop at any step if you just want to run part of the flow.

set -ex

run_id=${1:-$(date +%Y-%m-%d-%H-%M-%S)}
use_pathways=${2:-false}
MODEL_NAME='qwen3-vl-2b'

# Non-Googlers please remember to point `BASE_OUTPUT_DIRECTORY` to the GCS paths where you have the scanned and unscanned checkpoints stored
BASE_OUTPUT_DIRECTORY=gs://runner-maxtext-logs/${MODEL_NAME}
MULTIMODAL_UNSCANNED_CKPT_PATH=${BASE_OUTPUT_DIRECTORY}/to_maxtext/unscanned_multimodal/${run_id}/0/items

# Non-Googlers please remember to point `DATASET_PATH` to the GCS bucket where you have your training data
export DATASET_PATH=gs://maxtext-dataset

# Step 1: Run inference on the original checkpoint converted from Hugging Face
# use_chat_template inserts the <|image_pad|> placeholder for the image.
# max_num_batched_tokens keeps the image prompt in one prefill step; TPU does not support splitting it.
# decode_sampling_temperature=0.0 (greedy decoding) keeps the output reproducible.
python3 -m maxtext.inference.vllm_decode \
    model_name=${MODEL_NAME} \
    load_parameters_path=${MULTIMODAL_UNSCANNED_CKPT_PATH} \
    vllm_hf_overrides='{architectures: ["MaxTextForCausalLM"]}' \
    use_multimodal=true \
    use_chat_template=True \
    prompt="Describe this image." \
    image_path=tests/assets/test_image.jpg \
    max_target_length=2048 \
    max_num_batched_tokens=16384 \
    decode_sampling_temperature=0.0 \
    weight_dtype=bfloat16 \
    scan_layers=false \
    enable_single_controller=${use_pathways}

# Step 2: Run SFT on the MaxText checkpoint on ChartQA dataset
python -m maxtext.trainers.post_train.sft.train_sft_native "${MAXTEXT_CONFIGS_DIR:-${MAXTEXT_REPO_ROOT:-$PWD}/src/maxtext/configs}"/post_train/sft-vision-chartqa.yml \
    run_name=${run_id} \
    model_name=${MODEL_NAME} \
    per_device_batch_size=1 \
    max_prefill_predict_length=1024 \
    max_target_length=2048 \
    steps=2 \
    scan_layers=false \
    async_checkpointing=False \
    float32_qk_product=True \
    float32_logits=True \
    dataset_type=grain \
    grain_file_type=parquet \
    grain_train_files=${DATASET_PATH}/hf/chartqa/train-* \
    base_output_directory=${BASE_OUTPUT_DIRECTORY}/multimodal/sft \
    load_parameters_path=${MULTIMODAL_UNSCANNED_CKPT_PATH} \
    sharding_tolerance=0.05 \
    checkpoint_storage_use_zarr3=False \
    checkpoint_storage_use_ocdbt=False \
    enable_single_controller=${use_pathways} \
    grain_worker_count=0

# Step 3: Run inference on the checkpoint generated from the previous run
# Same arguments as Step 1, except load_parameters_path.
python3 -m maxtext.inference.vllm_decode \
    model_name=${MODEL_NAME} \
    load_parameters_path=${BASE_OUTPUT_DIRECTORY}/multimodal/sft/${run_id}/checkpoints/1/items \
    vllm_hf_overrides='{architectures: ["MaxTextForCausalLM"]}' \
    use_multimodal=true \
    use_chat_template=True \
    prompt="Describe this image." \
    image_path=tests/assets/test_image.jpg \
    max_target_length=2048 \
    max_num_batched_tokens=16384 \
    decode_sampling_temperature=0.0 \
    weight_dtype=bfloat16 \
    scan_layers=false \
    enable_single_controller=${use_pathways}
