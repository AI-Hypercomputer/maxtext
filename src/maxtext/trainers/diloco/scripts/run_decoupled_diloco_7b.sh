#!/bin/bash
# ==============================================================================
# Decoupled DiLoCo, 7B class: ML-quality reference runs (M6.4)
# ==============================================================================
# Llama 3.1 8B trained with Decoupled DiLoCo on K = NUM_SLICES TPU slices, or with
# its lockstep streaming DiLoCo baseline (DILOCO_POLICY=streaming), on the same
# iso-tokens budget. P = H = 33: one fragment per decoder layer plus the embedding
# fragment. See run_decoupled_diloco.sh for every setting, the required environment
# variables, examples and --dry-run.
#
# Example (K = 2, 4, 8 sweep):
#   for k in 2 4 8; do
#     CLUSTER="your-cluster-name" LOCATION="your-cluster-location" PROJECT="your-project-id" \
#     NUM_SLICES="${k}" BASE_OUTPUT_DIRECTORY="gs://your-bucket/maxtext-logs" \
#     DATASET_PATH="gs://your-bucket/maxtext-datasets" \
#     bash src/maxtext/trainers/diloco/scripts/run_decoupled_diloco_7b.sh
#   done
# ==============================================================================
set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-llama3.1-8b}"
export DILOCO_NUM_FRAGMENTS="${DILOCO_NUM_FRAGMENTS:-33}"
export DEVICE_TYPE="${DEVICE_TYPE:-v5p-128}"
export PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-2}"
export GRACE_WINDOW_MAX_SECONDS="${GRACE_WINDOW_MAX_SECONDS:-2.0}"
export TARGET_TOKENS="${TARGET_TOKENS:-160000000000}" # About 20 tokens per parameter.

exec bash "$(dirname "${BASH_SOURCE[0]}")/run_decoupled_diloco.sh" "$@"
