#!/bin/bash
# ==============================================================================
# Decoupled DiLoCo Runner (threaded trainer on Pathways)
# ==============================================================================
# Builds a container image with the local MaxText workspace code and submits a
# threaded DiLoCo run (enable_threaded_diloco: one learner thread per TPU slice and
# an outer syncer, all in one Pathways controller) via Cluster Toolkit
# (gcluster --pathways). See docs/run_maxtext/run_maxtext_via_pathways.md.
#
# Reference Paper:
#   "Decoupled DiLoCo", https://arxiv.org/abs/2604.21428
#
# Defaults follow the paper's main setting (§5.1): K = NUM_SLICES learners (one per
# slice), H = P (one fragment sent per inner step), tau >= 2 overlapping steps,
# alpha = 0, a minimum quorum of 1 with an adaptive grace window, tokens^2/steps
# merge weights, radial direction averaging, and an iso-tokens budget of
# TARGET_TOKENS. DILOCO_POLICY=streaming runs the lockstep streaming DiLoCo
# baseline (every learner in every outer step, uniform weights) on the same budget.
#
# Model defaults come from run_decoupled_diloco_7b.sh / run_decoupled_diloco_70b.sh,
# which call this script. Pass --dry-run to print the commands instead of building,
# pushing and submitting.
#
# Note: TPU reservations are configured on the cluster's node pools when the cluster
# is created, so there is no per-workload reservation flag.
#
# ------------------------------------------------------------------------------
# Example Invocations:
# ------------------------------------------------------------------------------
# 1. 7B Decoupled DiLoCo, K = 4 learners on 4x v5p-128:
#      CLUSTER="your-cluster-name" LOCATION="your-cluster-location" PROJECT="your-project-id" \
#      NUM_SLICES="4" BASE_OUTPUT_DIRECTORY="gs://your-bucket/maxtext-logs" \
#      DATASET_PATH="gs://your-bucket/maxtext-datasets" \
#      bash src/maxtext/trainers/diloco/scripts/run_decoupled_diloco_7b.sh
#
# 2. Its fault-free lockstep baseline on the same token budget:
#      ... DILOCO_POLICY="streaming" bash src/maxtext/trainers/diloco/scripts/run_decoupled_diloco_7b.sh
#
# 3. Print the commands of a 70B K = 8 synthetic-data systems run without submitting:
#      ... NUM_SLICES="8" DATASET_TYPE="synthetic" TARGET_TOKENS="20000000000" \
#      bash src/maxtext/trainers/diloco/scripts/run_decoupled_diloco_70b.sh --dry-run
# ==============================================================================
set -euo pipefail

DRY_RUN=false
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=true ;;
    *)
      echo "Error: unknown argument '${arg}' (only --dry-run is accepted)."
      exit 1
      ;;
  esac
done

require() {
  for var in "$@"; do
    if [ -z "${!var:-}" ]; then
      echo "Error: ${var} is not set. Please set it as an environment variable."
      exit 1
    fi
  done
}

require_positive_int() {
  for var in "$@"; do
    if ! [[ "${!var}" =~ ^[1-9][0-9]*$ ]]; then
      echo "Error: ${var} must be a positive integer, got '${!var}'."
      exit 1
    fi
  done
}

# The image is built from the repository this script is in, wherever it is run from.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
if [ ! -d "${REPO_ROOT}/src/maxtext" ]; then
  echo "Error: ${REPO_ROOT} is not a MaxText repository; run the script from its place in one."
  exit 1
fi

# Required: GKE cluster name, project, and cluster location
# (LOCATION is the cluster's region for regional clusters, or its zone for zonal ones),
# where outputs go, and the model (set by the 7B / 70B scripts).
require CLUSTER PROJECT LOCATION BASE_OUTPUT_DIRECTORY MODEL_NAME DILOCO_NUM_FRAGMENTS

# -------------------------- Topology --------------------------
: "${DEVICE_TYPE:=v5p-128}"
: "${NUM_SLICES:=2}" # K learners, one per slice; the M6 sweeps use 2, 4 and 8.
if [ -z "${DEVICES_PER_SLICE:-}" ]; then
  # JAX devices per slice: v4 and v5p run one megacore device per two TensorCores, which their names count.
  case "${DEVICE_TYPE}" in
    v4-* | v5p-*) DEVICES_PER_SLICE=$(( ${DEVICE_TYPE##*-} / 2 )) ;;
    *) DEVICES_PER_SLICE="${DEVICE_TYPE##*-}" ;;
  esac
fi
: "${PRIORITY:=medium}"
: "${MAX_RESTARTS:=0}"

# -------------------------- Data & Tokenizer --------------------------
: "${DATASET_TYPE:=grain}"
: "${DATASET_NAME:=c4/en:3.0.1}"
: "${TOKENIZER_TYPE:=tiktoken}"
: "${TOKENIZER_PATH:=maxtext/assets/tokenizers/tokenizer_llama3.tiktoken}"
: "${MAX_TARGET_LENGTH:=4096}"
: "${PER_DEVICE_BATCH_SIZE:=2}" # An integer: the token budget arithmetic below is in integers.

# -------------------------- Decoupled DiLoCo --------------------------
: "${DILOCO_POLICY:=minimum_ready}" # Or streaming: the lockstep baseline.
: "${DILOCO_SYNC_PERIOD:=${DILOCO_NUM_FRAGMENTS}}" # H = P: one fragment per inner step.
: "${DILOCO_NUM_COMM_OVERLAP_STEPS:=2}"            # tau.
: "${DILOCO_OUTER_LR:=0.7}"
: "${DILOCO_OUTER_MOMENTUM:=0.9}"
: "${MIN_READY_LEARNERS:=1}"
: "${GRACE_WINDOW_MIN_SECONDS:=0.005}"
: "${GRACE_WINDOW_MAX_SECONDS:=2.0}" # About one inner step (§5.1).
: "${DILOCO_WEIGHTING_MODE:=fragment_tokens_squared_per_step}"
: "${DILOCO_OUTER_MERGE_METHOD:=radial_direction_average}"
# Split the embedding and output matrices across the layer fragments: fragment 0 otherwise carries ~1.05B parameters on
# Llama 3.1 8B against ~218M per layer fragment. Needs P >= 3 and no Zero-1 (shard_optimizer_over_data).
: "${DILOCO_BUCKETIZE:=true}"
: "${TARGET_TOKENS:=}"
require TARGET_TOKENS
require_positive_int NUM_SLICES DEVICES_PER_SLICE MAX_TARGET_LENGTH PER_DEVICE_BATCH_SIZE DILOCO_NUM_FRAGMENTS \
  DILOCO_SYNC_PERIOD DILOCO_NUM_COMM_OVERLAP_STEPS TARGET_TOKENS
if ! [[ "${MIN_READY_LEARNERS}" =~ ^[0-9]+$ ]]; then # 0: every online learner.
  echo "Error: MIN_READY_LEARNERS must be a non-negative integer, got '${MIN_READY_LEARNERS}'."
  exit 1
fi
if [ "${NUM_SLICES}" -lt 2 ]; then
  echo "Error: NUM_SLICES (K learners, one per slice) must be >= 2, got ${NUM_SLICES}."
  exit 1
fi
if [ "${DILOCO_NUM_COMM_OVERLAP_STEPS}" -lt 2 ]; then
  echo "Error: DILOCO_NUM_COMM_OVERLAP_STEPS (tau) must be >= 2 so that syncs stay off the critical path."
  exit 1
fi
case "${DILOCO_BUCKETIZE}" in
  true) if [ "${DILOCO_NUM_FRAGMENTS}" -lt 3 ]; then
    echo "Error: DILOCO_BUCKETIZE=true needs DILOCO_NUM_FRAGMENTS >= 3, got ${DILOCO_NUM_FRAGMENTS}."
    exit 1
  fi ;;
  false) ;;
  *)
    echo "Error: DILOCO_BUCKETIZE must be true or false, got '${DILOCO_BUCKETIZE}'."
    exit 1
    ;;
esac

# -------------------------- Budget & Optimizer --------------------------
# iso_tokens: training ends once the merged learner steps processed TARGET_TOKENS tokens. STEPS, the inner learning
# rate horizon, is the number of global batches holding them.
GLOBAL_BATCH_TOKENS=$(( PER_DEVICE_BATCH_SIZE * DEVICES_PER_SLICE * NUM_SLICES * MAX_TARGET_LENGTH ))
STEPS=$(( (TARGET_TOKENS + GLOBAL_BATCH_TOKENS - 1) / GLOBAL_BATCH_TOKENS ))
: "${LEARNING_RATE:=3.0e-4}"
: "${WARMUP_STEPS_FRACTION:=0.01}"
: "${REMAT_POLICY:=full}"
: "${EXTRA_ARGS:=}" # Further key=value overrides, appended last (so they win).

# -------------------------- Run Names --------------------------
case "${DILOCO_POLICY}" in
  minimum_ready) POLICY_TAG=mr ;;
  streaming) POLICY_TAG=st ;;
  *)
    echo "Error: DILOCO_POLICY must be minimum_ready or streaming, got '${DILOCO_POLICY}'."
    exit 1
    ;;
esac
MODEL_TAG="${MODEL_NAME##*-}" # e.g. 8b for llama3.1-8b.
: "${RUNNAME:=dd${MODEL_TAG}-k${NUM_SLICES}-${POLICY_TAG}-$(date +%m%d%H%M)}"
: "${WORKLOAD_NAME:=${RUNNAME}}" # gcluster limits workload names to 28 characters
if [ "${#WORKLOAD_NAME}" -gt 28 ]; then
  echo "Error: WORKLOAD_NAME '${WORKLOAD_NAME}' exceeds the 28-character limit for gcluster workload names."
  exit 1
fi
: "${DOCKER_IMAGE_BASE:=us-docker.pkg.dev/cloud-tpu-images/maxtext-images/tpu_pre_training:latest}"
: "${MY_IMAGE:=gcr.io/${PROJECT}/$(whoami)-runner:${WORKLOAD_NAME}}"

# -------------------------- MaxText Overrides --------------------------
TRAIN_ARGS=(
  "run_name=${RUNNAME}"
  "base_output_directory=${BASE_OUTPUT_DIRECTORY}"
  "model_name=${MODEL_NAME}"
  "tokenizer_type=${TOKENIZER_TYPE}"
  "tokenizer_path=${TOKENIZER_PATH}"
  "per_device_batch_size=${PER_DEVICE_BATCH_SIZE}"
  "max_target_length=${MAX_TARGET_LENGTH}"
  "remat_policy=${REMAT_POLICY}"
  "learning_rate=${LEARNING_RATE}"
  "warmup_steps_fraction=${WARMUP_STEPS_FRACTION}"
  "steps=${STEPS}"
  "enable_single_controller=true"
  # Coordinated checkpoints are off; to take them, pass EXTRA_ARGS="enable_checkpointing=true checkpoint_period=N",
  # where N counts outer steps under the threaded trainer.
  "enable_checkpointing=false"
  "enable_diloco=true"
  "enable_streaming_diloco=true"
  "enable_threaded_diloco=true"
  "dcn_diloco_parallelism=${NUM_SLICES}"
  "num_diloco_fragments=${DILOCO_NUM_FRAGMENTS}"
  "diloco_sync_period=${DILOCO_SYNC_PERIOD}"
  "diloco_bucketize_non_scanned=${DILOCO_BUCKETIZE}"
  "num_communication_overlapping_steps=${DILOCO_NUM_COMM_OVERLAP_STEPS}"
  "communication_overlapping_alpha=0.0"
  "diloco_outer_lr=${DILOCO_OUTER_LR}"
  "diloco_outer_momentum=${DILOCO_OUTER_MOMENTUM}"
  "diloco_policy=${DILOCO_POLICY}"
)
if [ "${DILOCO_POLICY}" = "minimum_ready" ]; then
  TRAIN_ARGS+=(
    "diloco_endpoint_mode=pull" # Learners stage snapshots; the syncer pulls the fragment a quorum merges.
    "diloco_min_ready_learners=${MIN_READY_LEARNERS}"
    "diloco_grace_window_min_seconds=${GRACE_WINDOW_MIN_SECONDS}"
    "diloco_grace_window_max_seconds=${GRACE_WINDOW_MAX_SECONDS}"
    "diloco_weighting_mode=${DILOCO_WEIGHTING_MODE}"
    "diloco_outer_merge_method=${DILOCO_OUTER_MERGE_METHOD}"
    "diloco_completion_mode=iso_tokens"
    "diloco_target_tokens=${TARGET_TOKENS}"
  )
fi
if [ "${DATASET_TYPE}" = "synthetic" ]; then
  TRAIN_ARGS+=("dataset_type=synthetic")
else
  require DATASET_PATH
  TRAIN_ARGS+=(
    "dataset_type=${DATASET_TYPE}"
    "grain_file_type=tfrecord"
    "dataset_path=${DATASET_PATH}"
    "dataset_name=${DATASET_NAME}"
    "eval_dataset_name=${DATASET_NAME}"
  )
fi
if [ -n "${EXTRA_ARGS}" ]; then # An empty array expansion fails under `set -u` before bash 4.4.
  read -r -a EXTRA <<< "${EXTRA_ARGS}"
  TRAIN_ARGS+=("${EXTRA[@]}")
fi

CMD="export PYTHONPATH=/app/src:\${PYTHONPATH:-} && unset XLA_FLAGS && cd /app/src && python3 -m maxtext.trainers.pre_train.train maxtext/configs/base.yml $(printf '%q ' "${TRAIN_ARGS[@]}")"

GCLUSTER_ARGS=(
  --name "${WORKLOAD_NAME}"
  --image "${MY_IMAGE}"
  --command "${CMD}"
  --pathways
  --pathways-gcs-location "${BASE_OUTPUT_DIRECTORY}"
  --num-slices "${NUM_SLICES}"
  --priority "${PRIORITY}"
  --restarts "${MAX_RESTARTS}"
  --verbose
  --cluster "${CLUSTER}"
  --compute-type "${DEVICE_TYPE}"
  --project "${PROJECT}"
  --location "${LOCATION}"
)

echo "Decoupled DiLoCo: ${MODEL_NAME}, policy ${DILOCO_POLICY}, K=${NUM_SLICES} x ${DEVICE_TYPE}," \
  "P=${DILOCO_NUM_FRAGMENTS}, H=${DILOCO_SYNC_PERIOD}, tau=${DILOCO_NUM_COMM_OVERLAP_STEPS}," \
  "${TARGET_TOKENS} tokens (${STEPS} steps)."
if [ "${DRY_RUN}" = "true" ]; then
  echo "Dry run; would run:"
  echo "docker build -t ${MY_IMAGE} (FROM ${DOCKER_IMAGE_BASE}, ${REPO_ROOT} at /app)"
  echo "docker push ${MY_IMAGE}"
  echo "gcluster job submit $(printf '%q ' "${GCLUSTER_ARGS[@]}")"
  exit 0
fi

# 1. Build and push the docker image containing your local changes
echo "Building docker image containing local changes..."
docker build -t "${MY_IMAGE}" -f - "${REPO_ROOT}" <<EOF
FROM ${DOCKER_IMAGE_BASE}
WORKDIR /app
COPY . .
RUN find /app -name "*.pyc" -delete && find /app -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
EOF

echo "Pushing image ${MY_IMAGE}..."
docker push "${MY_IMAGE}"

# 2. Submit the workload on Pathways using Cluster Toolkit (gcluster)
echo "Submitting workload: ${WORKLOAD_NAME}"
gcluster job submit "${GCLUSTER_ARGS[@]}"
