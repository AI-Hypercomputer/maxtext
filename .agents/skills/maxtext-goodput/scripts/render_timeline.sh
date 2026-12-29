#!/usr/bin/env bash
# Renders the Goodput timeline page of one run from its Cloud Logging Goodput
# log (goodput_<RUN_NAME>), with the timeline tool of ml-goodput-measurement.
#
# Usage:
#   bash render_timeline.sh <RUN_NAME> <START_UTC> <END_UTC> [OUT_DIR [TOOL_FLAGS...]]
#   START/END: ISO 8601 UTC, e.g. 2026-12-17T06:28:00Z: the job's own time
#   range, padded a few minutes on both sides; without a start time, Cloud
#   Logging only returns 24 hours.
#   OUT_DIR: default ./timeline_out. Relative paths are relative to the current
#   folder, where the tool also creates empty outputs/compare and outputs/timeline.
#   TOOL_FLAGS: more flags for the timeline tool, passed as is.
# Writes <OUT_DIR>/<RUN_NAME>_timeline.html and caches the log entries in
# <OUT_DIR>/cache/<RUN_NAME>.json.
#
# TIMELINE_PY: a Python with `pip install "ml-goodput-measurement[timeline]"`,
# e.g. a separate venv so plotly / pandas don't change the training env.
# PROJECT: the GCP project of the logs (default: gcloud's project).
# REFRESH_CACHE (default false): the tool reuses the cached log entries when the
# cached time range covers the requested one, which saves slow Cloud Logging
# reads (its --refresh_cache also defaults to false). Set it to true only for a
# job that was still running when it was last rendered, to read the new entries.
set -eu
RUN_NAME=$1
START=$2
END=$3
OUT_DIR=${4:-timeline_out}
TIMELINE_PY=${TIMELINE_PY:-python3}
PROJECT=${PROJECT:-$(gcloud config get-value project 2>/dev/null)}
REFRESH_CACHE=${REFRESH_CACHE:-false}

mkdir -p "${OUT_DIR}"
"${TIMELINE_PY}" -m ml_goodput_measurement.timeline --command=export \
  --project_id="${PROJECT}" \
  --workload_id="${RUN_NAME}" \
  --start_time="${START}" \
  --end_time="${END}" \
  --entries_cache_dir="${OUT_DIR}/cache" \
  --refresh_cache="${REFRESH_CACHE}" \
  --output_path="${OUT_DIR}/${RUN_NAME}_timeline.html" \
  "${@:5}"
