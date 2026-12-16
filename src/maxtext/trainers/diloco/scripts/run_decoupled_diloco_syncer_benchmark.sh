#!/bin/bash
# ==============================================================================
# Decoupled DiLoCo: outer syncer placement benchmark on Pathways (M2.6)
# ==============================================================================
# Builds one container image with the local MaxText workspace code and submits, for
# every K in K_VALUES and every arm in ARMS, a threaded DiLoCo run (enable_threaded_diloco)
# via Cluster Toolkit (gcluster --pathways), named after its arm and K so that their step
# times can be compared. The arms place the outer syncer:
#
#   colocated  Baseline: on the learners' colocated CPU devices (diloco_syncer_device_type
#              colocated_cpu, the default).
#   tpu        Option 1: on one dedicated compact TPU syncer slice per learner (stacked
#              cells, one cross-cell all-reduce per outer step): K more slices of DEVICE_TYPE.
#   cpu        Option 2: on one dedicated CPU-only syncer slice per learner, with the Pathways
#              flag pathways_experimental_cpu_only_mxla for cross-slice XLA:CPU collectives.
#              UNVERIFIED on Cloud Pathways: whether the flag works there, how CPU-only slices
#              are provisioned (CPU_SYNCER_GCLUSTER_ARGS) and which slice indices and devices they
#              get (CPU_SYNCER_SLICE_INDICES, CPU_SYNCER_MESH_SHAPE) are open questions.
#
# Each learner spans LEARNER_SLICES slices (dcn_data_parallelism), so a one-slice syncer
# cell is compact: SYNCER_MESH_SHAPE collapses the learners' data axis to 1. Fragments are
# collapsed onto a learner's first slice (its colocated CPUs, with jax.device_put) before
# each transfer, and results are scattered back from there over DCN with
# pathwaysutils.experimental.reshard, which has not run on Cloud Pathways yet.
#
# Step overhead: compare each learner run's steady-state step time (TensorBoard
# perf/step_time_seconds, past the first steps that compile) between arms of the same K:
# overhead = step_time(arm) / step_time(colocated) - 1 (target < 1%).
#
# Reference Paper:
#   "Decoupled DiLoCo", https://arxiv.org/abs/2604.21428
#
# Note: TPU reservations are configured on the cluster's node pools when the cluster
# is created, so there is no per-workload reservation flag.
#
# ------------------------------------------------------------------------------
# Example Invocations:
# ------------------------------------------------------------------------------
# 1. The full sweep (3 arms x K = 2, 4) for Llama 3.1 8B on v5p-128 slices:
#      CLUSTER="your-cluster-name" LOCATION="your-cluster-location" PROJECT="your-project-id" \
#      BASE_OUTPUT_DIRECTORY="gs://your-bucket/maxtext-logs" \
#      bash src/maxtext/trainers/diloco/scripts/run_decoupled_diloco_syncer_benchmark.sh
#
# 2. Option 1 against the baseline only, K = 2, printing the commands without submitting:
#      ... ARMS="colocated tpu" K_VALUES="2" \
#      bash src/maxtext/trainers/diloco/scripts/run_decoupled_diloco_syncer_benchmark.sh --dry-run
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

# "[first,first+1,...]": count consecutive slice indices.
index_list() {
  local first=$1 count=$2 list="" i
  for ((i = first; i < first + count; i++)); do
    list+="${list:+,}${i}"
  done
  echo "[${list}]"
}

# The image is built from the repository this script is in, wherever it is run from.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
if [ ! -d "${REPO_ROOT}/src/maxtext" ]; then
  echo "Error: ${REPO_ROOT} is not a MaxText repository; run the script from its place in one."
  exit 1
fi

# Required: GKE cluster name, project, and cluster location
# (LOCATION is the cluster's region for regional clusters, or its zone for zonal ones), and where outputs go.
require CLUSTER PROJECT LOCATION BASE_OUTPUT_DIRECTORY

# -------------------------- Sweep & Topology --------------------------
: "${ARMS:=colocated tpu cpu}"
: "${K_VALUES:=2 4}" # K learners.
: "${DEVICE_TYPE:=v5p-128}"
: "${LEARNER_SLICES:=2}" # Slices per learner: more than one makes a one-slice syncer cell compact.
if [ -z "${DEVICES_PER_SLICE:-}" ]; then
  # JAX devices per slice: v4 and v5p run one megacore device per two TensorCores, which their names count.
  case "${DEVICE_TYPE}" in
    v4-* | v5p-*) DEVICES_PER_SLICE=$(( ${DEVICE_TYPE##*-} / 2 )) ;;
    *) DEVICES_PER_SLICE="${DEVICE_TYPE##*-}" ;;
  esac
fi
: "${PRIORITY:=medium}"
: "${MAX_RESTARTS:=0}"
# A syncer cell's mesh, one size per learner mesh axis: base.yml's mesh_axes without 'diloco' (data, stage, fsdp,
# fsdp_transpose, context, context_usp_ulysses, context_autoregressive, tensor, tensor_sequence, expert,
# autoregressive). The default is one slice holding a learner's fsdp shards, its data axis collapsed.
: "${SYNCER_MESH_SHAPE:=[1,1,${DEVICES_PER_SLICE},1,1,1,1,1,1,1,1]}"
# Option 2 (unverified): extra gcluster arguments that provision the CPU-only slices, their slice indices (default:
# right after the K * LEARNER_SLICES TPU slices) and mesh shape, and the Pathways flag, passed to the proxy, server
# and workers.
: "${CPU_SYNCER_GCLUSTER_ARGS:=}"
: "${CPU_SYNCER_SLICE_INDICES:=}"
: "${CPU_SYNCER_MESH_SHAPE:=${SYNCER_MESH_SHAPE}}"
: "${CPU_MXLA_FLAG:=--pathways_experimental_cpu_only_mxla=true}"

# -------------------------- Model, Data & DiLoCo --------------------------
: "${MODEL_NAME:=llama3.1-8b}"
: "${DILOCO_NUM_FRAGMENTS:=33}" # One fragment per decoder layer plus the embedding fragment.
: "${DILOCO_SYNC_PERIOD:=${DILOCO_NUM_FRAGMENTS}}" # H = P: one fragment per inner step.
: "${DILOCO_NUM_COMM_OVERLAP_STEPS:=2}"            # tau.
: "${DILOCO_POLICY:=streaming}"                    # Or minimum_ready (which pulls).
: "${STEPS:=200}"
: "${PER_DEVICE_BATCH_SIZE:=2}"
: "${MAX_TARGET_LENGTH:=4096}"
: "${DATASET_TYPE:=synthetic}" # A systems benchmark; another type needs DATASET_PATH.
: "${TOKENIZER_TYPE:=tiktoken}"
: "${TOKENIZER_PATH:=maxtext/assets/tokenizers/tokenizer_llama3.tiktoken}"
: "${REMAT_POLICY:=full}"
: "${EXTRA_ARGS:=}" # Further key=value overrides, appended last (so they win).
require_positive_int LEARNER_SLICES DEVICES_PER_SLICE DILOCO_NUM_FRAGMENTS DILOCO_SYNC_PERIOD \
  DILOCO_NUM_COMM_OVERLAP_STEPS STEPS PER_DEVICE_BATCH_SIZE MAX_TARGET_LENGTH
case "${DILOCO_POLICY}" in
  streaming) ENDPOINT_MODE=push ;;
  minimum_ready) ENDPOINT_MODE=pull ;;
  *)
    echo "Error: DILOCO_POLICY must be streaming or minimum_ready, got '${DILOCO_POLICY}'."
    exit 1
    ;;
esac
for K in ${K_VALUES}; do
  require_positive_int K
  if [ "${K}" -lt 2 ]; then
    echo "Error: every K in K_VALUES must be >= 2 learners, got ${K}."
    exit 1
  fi
done
for ARM in ${ARMS}; do
  case "${ARM}" in
    colocated | tpu | cpu) ;;
    *)
      echo "Error: ARMS may only list colocated, tpu and cpu, got '${ARM}'."
      exit 1
      ;;
  esac
done

: "${RUN_PREFIX:=ddsync}"
STAMP="$(date +%m%d%H%M)"
: "${DOCKER_IMAGE_BASE:=us-docker.pkg.dev/cloud-tpu-images/maxtext-images/tpu_pre_training:latest}"
: "${MY_IMAGE:=gcr.io/${PROJECT}/$(whoami)-runner:${RUN_PREFIX}-${STAMP}}"

COMMON_ARGS=(
  "base_output_directory=${BASE_OUTPUT_DIRECTORY}"
  "model_name=${MODEL_NAME}"
  "tokenizer_type=${TOKENIZER_TYPE}"
  "tokenizer_path=${TOKENIZER_PATH}"
  "per_device_batch_size=${PER_DEVICE_BATCH_SIZE}"
  "max_target_length=${MAX_TARGET_LENGTH}"
  "remat_policy=${REMAT_POLICY}"
  "steps=${STEPS}"
  "enable_single_controller=true"
  "enable_checkpointing=false" # A throughput benchmark: coordinated checkpoint saves would only skew it.
  "enable_diloco=true"
  "enable_streaming_diloco=true"
  "enable_threaded_diloco=true"
  "dcn_data_parallelism=${LEARNER_SLICES}"
  "num_diloco_fragments=${DILOCO_NUM_FRAGMENTS}"
  "diloco_sync_period=${DILOCO_SYNC_PERIOD}"
  "num_communication_overlapping_steps=${DILOCO_NUM_COMM_OVERLAP_STEPS}"
  "communication_overlapping_alpha=0.0"
  "diloco_policy=${DILOCO_POLICY}"
  "diloco_endpoint_mode=${ENDPOINT_MODE}"
)
if [ "${DATASET_TYPE}" = "synthetic" ]; then
  COMMON_ARGS+=("dataset_type=synthetic")
else
  require DATASET_PATH
  COMMON_ARGS+=("dataset_type=${DATASET_TYPE}" "dataset_path=${DATASET_PATH}")
fi

if [ "${DRY_RUN}" = "true" ]; then
  echo "Dry run; would run:"
  echo "docker build -t ${MY_IMAGE} (FROM ${DOCKER_IMAGE_BASE}, ${REPO_ROOT} at /app)"
  echo "docker push ${MY_IMAGE}"
else
  # 1. Build and push one docker image containing your local changes, for every run of the sweep.
  echo "Building docker image containing local changes..."
  docker build -t "${MY_IMAGE}" -f - "${REPO_ROOT}" <<EOF
FROM ${DOCKER_IMAGE_BASE}
WORKDIR /app
COPY . .
RUN find /app -name "*.pyc" -delete && find /app -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
EOF
  echo "Pushing image ${MY_IMAGE}..."
  docker push "${MY_IMAGE}"
fi

# 2. Submit one workload per K and arm on Pathways using Cluster Toolkit (gcluster).
for K in ${K_VALUES}; do
  LEARNER_TPU_SLICES=$(( K * LEARNER_SLICES ))
  for ARM in ${ARMS}; do
    TRAIN_ARGS=("${COMMON_ARGS[@]}" "dcn_diloco_parallelism=${K}")
    ARM_GCLUSTER_ARGS=()
    NUM_SLICES="${LEARNER_TPU_SLICES}"
    case "${ARM}" in
      colocated) TAG=col ;;
      tpu)
        TAG=tpu
        NUM_SLICES=$(( LEARNER_TPU_SLICES + K )) # The syncer cells are the last K slices of the job.
        TRAIN_ARGS+=(
          "diloco_syncer_device_type=tpu"
          "diloco_syncer_slice_indices=$(index_list "${LEARNER_TPU_SLICES}" "${K}")"
          "diloco_syncer_mesh_shape=${SYNCER_MESH_SHAPE}"
        )
        ;;
      cpu)
        TAG=cpu
        echo "Warning: the cpu arm (pathways_experimental_cpu_only_mxla) is unverified on Cloud Pathways."
        TRAIN_ARGS+=(
          "diloco_syncer_device_type=cpu"
          "diloco_syncer_slice_indices=${CPU_SYNCER_SLICE_INDICES:-$(index_list "${LEARNER_TPU_SLICES}" "${K}")}"
          "diloco_syncer_mesh_shape=${CPU_SYNCER_MESH_SHAPE}"
        )
        ARM_GCLUSTER_ARGS+=(
          --pathways-proxy-args "${CPU_MXLA_FLAG}"
          --pathways-server-args "${CPU_MXLA_FLAG}"
          --pathways-worker-args "${CPU_MXLA_FLAG}"
        )
        if [ -n "${CPU_SYNCER_GCLUSTER_ARGS}" ]; then
          read -r -a EXTRA_GCLUSTER <<< "${CPU_SYNCER_GCLUSTER_ARGS}"
          ARM_GCLUSTER_ARGS+=("${EXTRA_GCLUSTER[@]}")
        fi
        ;;
    esac
    RUNNAME="${RUN_PREFIX}-${TAG}-k${K}-${STAMP}"
    if [ "${#RUNNAME}" -gt 28 ]; then # gcluster limits workload names to 28 characters.
      echo "Error: workload name '${RUNNAME}' exceeds the 28-character limit; shorten RUN_PREFIX."
      exit 1
    fi
    TRAIN_ARGS+=("run_name=${RUNNAME}")
    if [ -n "${EXTRA_ARGS}" ]; then # An empty array expansion fails under `set -u` before bash 4.4.
      read -r -a EXTRA <<< "${EXTRA_ARGS}"
      TRAIN_ARGS+=("${EXTRA[@]}")
    fi
    CMD="export PYTHONPATH=/app/src:\${PYTHONPATH:-} && unset XLA_FLAGS && cd /app/src && python3 -m maxtext.trainers.pre_train.train maxtext/configs/base.yml $(printf '%q ' "${TRAIN_ARGS[@]}")"
    GCLUSTER_ARGS=(
      --name "${RUNNAME}"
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
    if [ "${#ARM_GCLUSTER_ARGS[@]}" -gt 0 ]; then
      GCLUSTER_ARGS+=("${ARM_GCLUSTER_ARGS[@]}")
    fi
    echo "Syncer benchmark ${RUNNAME}: arm ${ARM}, ${MODEL_NAME}, K=${K} x ${LEARNER_SLICES} x ${DEVICE_TYPE}," \
      "${NUM_SLICES} slices, policy ${DILOCO_POLICY}, P=${DILOCO_NUM_FRAGMENTS}, tau=${DILOCO_NUM_COMM_OVERLAP_STEPS}."
    if [ "${DRY_RUN}" = "true" ]; then
      echo "gcluster job submit $(printf '%q ' "${GCLUSTER_ARGS[@]}")"
    else
      gcluster job submit "${GCLUSTER_ARGS[@]}"
    fi
  done
done
