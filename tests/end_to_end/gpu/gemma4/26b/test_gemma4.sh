#!/bin/bash

# Validates the Gemma4-26B 2-node multi-host GPU pre-training and decoding pipeline using a pre-converted MaxText checkpoint.

# The flow of this script is as follows:
# 1. Run inference decoding on the pre-converted checkpoint.
# 2. Run 2 steps of 2-node (multi-host) GPU pre-training starting from the pre-converted checkpoint and save checkpoints to GCS.
# 3. Run inference decoding on the checkpoint produced by the pre-training run.

# Usage:
# export HF_TOKEN=<your Hugging Face access token>
# export RUN_ID=$(date +%Y-%m-%d-%H-%M-%S)
# Convert the pretrained checkpoint: the default google/gemma-4-26b-a4b-it is at chance level on the raw text and
# raw prompt used here.
# HF_GOLDEN_MODEL=google/gemma-4-26b-a4b bash tests/end_to_end/cpu/gemma4/26b/test_gemma4_to_mt.sh $RUN_ID
# Multi-host execution requires JAX coordinator environment variables (JAX_COORDINATOR_IP,
# JAX_COORDINATOR_PORT, NNODES=2, NODE_RANK) or launcher integration (e.g. Slurm/srun).
# srun bash tests/end_to_end/gpu/gemma4/26b/test_gemma4.sh $RUN_ID


set -ex

# Avoid conflict between M_RUN_NAME env var and CLI run_name argument in pyconfig
unset M_RUN_NAME

# Disable one-shot AllReduce kernel to avoid cross-host symmetric memory registration failure on non-MNNVL slices
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_unsupported_use_all_reduce_one_shot_kernel=false"

run_id=${1:?"Error: run_id (argument 1) is required"}
train_run_name=${2:-${run_id}}
MODEL_NAME='gemma4-26b'

# Set USE_MULTIMODAL=true to test the multimodal model, converted with
# `bash tests/end_to_end/cpu/gemma4/26b/test_gemma4_to_mt.sh $RUN_ID true`.
USE_MULTIMODAL=${USE_MULTIMODAL:-false}

# Non-Googlers please remember to point `BASE_OUTPUT_DIRECTORY` to the GCS paths where you have the scanned and unscanned checkpoints stored
BASE_OUTPUT_DIRECTORY="${BASE_OUTPUT_DIRECTORY:-gs://runner-maxtext-logs/${MODEL_NAME}}"
UNSCANNED_CKPT_PATH=${BASE_OUTPUT_DIRECTORY}/to_maxtext/unscanned/${run_id}/0/items
SCANNED_CKPT_PATH=${BASE_OUTPUT_DIRECTORY}/to_maxtext/scanned/${run_id}/0/items

# Non-Googlers please remember to point `DATASET_PATH` to the GCS bucket where you have your training data
DATASET_PATH="${DATASET_PATH:-gs://maxtext-dataset}"

# Step 1: Run inference on the original checkpoint converted from Hugging Face
if [ "${USE_MULTIMODAL}" = "true" ]; then
    python3 -m maxtext.inference.decode \
        model_name=${MODEL_NAME} tokenizer_type="huggingface" \
        load_parameters_path=${UNSCANNED_CKPT_PATH} \
        per_device_batch_size=1 run_name=${run_id} \
        max_prefill_predict_length=272 max_target_length=300 steps=1 async_checkpointing=false \
        scan_layers=false use_multimodal=true hardware=gpu weight_dtype=bfloat16 megablox=False sparse_matmul=False \
        checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
        prompt='Describe image <|image|>' image_path='tests/assets/test_image.jpg' attention='dot_product'
else
    python3 -m maxtext.inference.decode \
        model_name=${MODEL_NAME} tokenizer_type="huggingface" \
        load_parameters_path=${UNSCANNED_CKPT_PATH} \
        per_device_batch_size=1 run_name=${run_id} \
        max_prefill_predict_length=8 max_target_length=16 steps=1 async_checkpointing=false \
        checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
        scan_layers=false hardware=gpu weight_dtype=bfloat16 megablox=False sparse_matmul=False prompt='I love to' attention='dot_product'
fi

# Step 2: Run 2 steps of 2-node GPU pre-training on the converted checkpoint and save checkpoints to GCS
# packing=False: cuDNN has no fused attention kernel for the global attention layers' head size 512 (global_head_dim),
# so Transformer Engine runs them with its unfused attention, which takes a plain mask but not the packed-sequence
# descriptor that packing=True passes ("sequence_descriptor must be None or ndarray"). The sliding-window layers still
# use cuDNN.
python3 -m maxtext.trainers.pre_train.train \
    base_output_directory=${BASE_OUTPUT_DIRECTORY}/train \
    dataset_type=grain grain_file_type=tfrecord \
    dataset_path=${DATASET_PATH} tokenizer_type="huggingface" \
    load_parameters_path=${SCANNED_CKPT_PATH} \
    per_device_batch_size=1 run_name=${train_run_name} \
    max_target_length=64 steps=2 async_checkpointing=false \
    checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
    model_name=${MODEL_NAME} hardware=gpu attention=cudnn_flash_te packing=False \
    max_segments_per_seq=32 megablox=False sparse_matmul=False \
    scan_layers=true use_multimodal=${USE_MULTIMODAL} \
    remat_policy=full \
    weight_dtype=bfloat16 \
    dtype=bfloat16 \
    opt_type=sgd

# Step 3: Run inference on the checkpoint generated from the previous run (saved at step 1 for steps=2)
if [ "${USE_MULTIMODAL}" = "true" ]; then
    python3 -m maxtext.inference.decode \
        model_name=${MODEL_NAME} tokenizer_type="huggingface" \
        load_parameters_path=${BASE_OUTPUT_DIRECTORY}/train/${train_run_name}/checkpoints/1/items \
        per_device_batch_size=1 run_name=${train_run_name} \
        max_prefill_predict_length=272 max_target_length=300 steps=1 async_checkpointing=false \
        scan_layers=true use_multimodal=true hardware=gpu weight_dtype=bfloat16 megablox=False sparse_matmul=False \
        checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
        prompt='Describe image <|image|>' image_path='tests/assets/test_image.jpg' attention='dot_product'
else
    python3 -m maxtext.inference.decode \
        model_name=${MODEL_NAME} tokenizer_type="huggingface" \
        load_parameters_path=${BASE_OUTPUT_DIRECTORY}/train/${train_run_name}/checkpoints/1/items \
        per_device_batch_size=1 run_name=${train_run_name} \
        max_prefill_predict_length=8 max_target_length=16 steps=1 async_checkpointing=false \
        checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
        scan_layers=true hardware=gpu weight_dtype=bfloat16 megablox=False sparse_matmul=False prompt='I love to' attention='dot_product'
fi
