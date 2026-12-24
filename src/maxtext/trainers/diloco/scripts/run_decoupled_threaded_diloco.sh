#!/bin/bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Launches Decoupled Threaded Streaming DiLoCo training with quorum-based fault
# isolation, weighted/decoupled outer parameter merging, and optional Orbax
# outer-state checkpointing.
#
# Example:
#   RUN_NAME="decoupled-diloco-01" \
#   BASE_OUTPUT_DIRECTORY="gs://your-bucket/maxtext-logs" \
#   OUTER_CKPT_DIR="gs://your-bucket/maxtext-logs/outer_ckpt" \
#   STEPS=1000 \
#   DILOCO_SYNC_PERIOD=36 \
#   MIN_READY_LEARNERS=2 \
#   WEIGHT_STRATEGY="fragment_effective_tokens" \
#   USE_DECOUPLED_LERP=true \
#   bash src/maxtext/trainers/diloco/scripts/run_decoupled_threaded_diloco.sh

set -euo pipefail

CONFIG_PATH="${CONFIG_PATH:-src/maxtext/configs/base.yml}"
RUN_NAME="${RUN_NAME:-decoupled-diloco-$(date +%Y%m%d-%H%M%S)}"
BASE_OUTPUT_DIRECTORY="${BASE_OUTPUT_DIRECTORY:?BASE_OUTPUT_DIRECTORY must be set (e.g. gs://your-bucket/maxtext-logs)}"
OUTER_CKPT_DIR="${OUTER_CKPT_DIR:-}"
STEPS="${STEPS:-100}"
DILOCO_SYNC_PERIOD="${DILOCO_SYNC_PERIOD:-36}"
NUM_FRAGMENTS="${NUM_FRAGMENTS:-5}"
MIN_READY_LEARNERS="${MIN_READY_LEARNERS:-2}"
WEIGHT_STRATEGY="${WEIGHT_STRATEGY:-fragment_effective_tokens}"
USE_DECOUPLED_LERP="${USE_DECOUPLED_LERP:-true}"
DECOUPLED_LERP_EPS="${DECOUPLED_LERP_EPS:-1e-8}"

EXTRA_CKPT_ARGS=()
if [[ -n "${OUTER_CKPT_DIR}" ]]; then
  OUTER_CKPT_PERIOD="${OUTER_CKPT_PERIOD:-1}"
  EXTRA_CKPT_ARGS+=("diloco_outer_checkpoint_dir=${OUTER_CKPT_DIR}")
else
  OUTER_CKPT_PERIOD="${OUTER_CKPT_PERIOD:-0}"
fi

exec python3 -m maxtext.trainers.pre_train.train \
  "${CONFIG_PATH}" \
  "run_name=${RUN_NAME}" \
  "base_output_directory=${BASE_OUTPUT_DIRECTORY}" \
  "steps=${STEPS}" \
  "enable_checkpointing=false" \
  "enable_diloco=true" \
  "enable_streaming_diloco=true" \
  "enable_threaded_diloco=true" \
  "ici_diloco_parallelism=${ICI_DILOCO_PARALLELISM:-2}" \
  "dcn_diloco_parallelism=${DCN_DILOCO_PARALLELISM:-1}" \
  "diloco_sync_period=${DILOCO_SYNC_PERIOD}" \
  "num_diloco_fragments=${NUM_FRAGMENTS}" \
  "diloco_min_ready_learners=${MIN_READY_LEARNERS}" \
  "diloco_weight_strategy=${WEIGHT_STRATEGY}" \
  "diloco_use_decoupled_lerp=${USE_DECOUPLED_LERP}" \
  "diloco_decoupled_lerp_eps=${DECOUPLED_LERP_EPS}" \
  "diloco_outer_checkpoint_period=${OUTER_CKPT_PERIOD}" \
  "${EXTRA_CKPT_ARGS[@]}" \
  "$@"
