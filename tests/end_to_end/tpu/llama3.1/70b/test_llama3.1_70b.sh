#!/bin/bash

# Validates the Llama3.1-70b pre-training pipeline using a pre-converted MaxText checkpoint.

# The flow of this script is as follows:
# 1. Run inference on the pre-converted unscanned checkpoint.
# 2. Run pre-training starting from the pre-converted scanned checkpoint.
# 3. Run inference on the scanned checkpoint produced by the pre-training run.

# Usage:
# export HF_TOKEN=<your Hugging Face access token>
# export RUN_ID=$(date +%Y-%m-%d-%H-%M-%S)
# bash tests/end_to_end/cpu/llama3.1/70b/test_llama3.1_70b_to_mt.sh $RUN_ID
# bash test_llama3.1_70b.sh $RUN_ID


set -ex

# Ensure JetStream and dependencies are installed for inference.decode
if ! python3 -c "import jetstream" &>/dev/null; then
    python3 -m src.dependencies.scripts.install_pre_train_extra_deps --with-tf
fi

run_id=${1:-$(date +%Y-%m-%d-%H-%M-%S)}
MODEL_NAME='llama3.1-70b'

# To convert the multimodal model, make sure the use_multimodal is set to be true
USE_MULTIMODAL=false

# Non-Googlers please remember to point `BASE_OUTPUT_DIRECTORY` to the GCS paths where you have the scanned and unscanned checkpoints stored
BASE_OUTPUT_DIRECTORY=gs://runner-maxtext-logs/${MODEL_NAME}
UNSCANNED_CKPT_PATH=${BASE_OUTPUT_DIRECTORY}/to_maxtext/unscanned/${run_id}/0/items
SCANNED_CKPT_PATH=${BASE_OUTPUT_DIRECTORY}/to_maxtext/scanned/${run_id}/0/items

# Non-Googlers please remember to point `DATASET_PATH` to the GCS bucket where you have your training data
DATASET_PATH=gs://maxtext-dataset

# Step 1: Run inference on the original checkpoint converted from Hugging Face
if [ ${USE_MULTIMODAL} == true ]; then
    python3 -m maxtext.inference.decode \
    model_name=${MODEL_NAME} tokenizer_type="huggingface" \
    load_parameters_path=${UNSCANNED_CKPT_PATH} \
    per_device_batch_size=1 run_name=${run_id} \
    max_prefill_predict_length=272 max_target_length=300 steps=1 async_checkpointing=false \
    scan_layers=false use_multimodal=true \
    checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
    prompt=\'Describe\ image\ \<start_of_image\>\' image_path=\'tests/assets/test_image.jpg\' attention=\'dot_product\'
else
    python3 -m maxtext.inference.decode \
    model_name=${MODEL_NAME} tokenizer_type="huggingface" \
    load_parameters_path=${UNSCANNED_CKPT_PATH} \
    per_device_batch_size=1 run_name=${run_id} \
    max_prefill_predict_length=8 max_target_length=16 steps=1 async_checkpointing=false \
    checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
    scan_layers=false prompt='I love to' attention=\'dot_product\'
fi

# Step 2: Run pre-training on the scanned converted checkpoint
# Train with scan_layers=true: on v6e-64 the unscanned train step uses nearly all of the 31.24 GiB of HBM per chip,
# so small MaxText or XLA changes make it fail to compile with an HBM OOM. The scanned one needs about 23 GiB.
python3 -m maxtext.trainers.pre_train.train \
    base_output_directory=${BASE_OUTPUT_DIRECTORY}/train \
    dataset_type=grain \
    grain_file_type=tfrecord \
    dataset_path=${DATASET_PATH} tokenizer_type="huggingface" \
    load_parameters_path=${SCANNED_CKPT_PATH} \
    per_device_batch_size=1 run_name=${run_id} \
    max_target_length=2048 steps=2 async_checkpointing=false \
    checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
    model_name=${MODEL_NAME} scan_layers=true use_multimodal=${USE_MULTIMODAL} \
    ici_tensor_parallelism=4 \
    allow_split_physical_axes=True

# Step 3: Run inference on the checkpoint generated from the previous run, which is scanned like the training run
if [ ${USE_MULTIMODAL} == true ]; then
    python3 -m maxtext.inference.decode \
    model_name=${MODEL_NAME} tokenizer_type="huggingface" \
    load_parameters_path=${BASE_OUTPUT_DIRECTORY}/train/${run_id}/checkpoints/1/items \
    per_device_batch_size=1 run_name=${run_id} \
    max_prefill_predict_length=272 max_target_length=300 steps=1 async_checkpointing=false \
    scan_layers=true use_multimodal=true \
    checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
    prompt=\'Describe\ image\ \<start_of_image\>\' image_path=\'tests/assets/test_image.jpg\' attention=\'dot_product\'
else
    python3 -m maxtext.inference.decode \
    model_name=${MODEL_NAME} tokenizer_type="huggingface" \
    load_parameters_path=${BASE_OUTPUT_DIRECTORY}/train/${run_id}/checkpoints/1/items \
    per_device_batch_size=1 run_name=${run_id} \
    max_prefill_predict_length=8 max_target_length=16 steps=1 async_checkpointing=false \
    checkpoint_storage_use_zarr3=False checkpoint_storage_use_ocdbt=False \
    scan_layers=true prompt='I love to' attention=\'dot_product\'
fi