#!/bin/bash
# ==============================================================================
# Decoupled DiLoCo, 70B: systems sweeps (M6.5)
# ==============================================================================
# Llama 3.1 70B trained with Decoupled DiLoCo on K = NUM_SLICES TPU slices, or with
# its lockstep streaming DiLoCo baseline (DILOCO_POLICY=streaming), to measure the
# step overhead of the syncer (tau >= 2) and the realized goodput. P = H = 41: two
# decoder layers per fragment plus the embedding fragment. See
# run_decoupled_diloco.sh for every setting, the required environment variables,
# examples and --dry-run.
#
# Example (K = 8, synthetic data, a short budget):
#   CLUSTER="your-cluster-name" LOCATION="your-cluster-location" PROJECT="your-project-id" \
#   NUM_SLICES="8" BASE_OUTPUT_DIRECTORY="gs://your-bucket/maxtext-logs" \
#   DATASET_TYPE="synthetic" TARGET_TOKENS="20000000000" \
#   bash src/maxtext/trainers/diloco/scripts/run_decoupled_diloco_70b.sh
# ==============================================================================
set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-llama3.1-70b}"
export DILOCO_NUM_FRAGMENTS="${DILOCO_NUM_FRAGMENTS:-41}"
export DEVICE_TYPE="${DEVICE_TYPE:-v5p-512}"
export PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
export GRACE_WINDOW_MAX_SECONDS="${GRACE_WINDOW_MAX_SECONDS:-10.0}"
export TARGET_TOKENS="${TARGET_TOKENS:-1400000000000}" # About 20 tokens per parameter.

exec bash "$(dirname "${BASH_SOURCE[0]}")/run_decoupled_diloco.sh" "$@"
