#!/usr/bin/env bash
# Renders the Goodput timeline page of one run from its Cloud Logging Goodput
# log (goodput_<RUN_NAME>), with the timeline tool of ml-goodput-measurement.
#
# Usage: bash render_timeline.sh <RUN_NAME> <START_UTC> <END_UTC> [OUT_DIR]
#   START/END: ISO 8601 UTC, e.g. 2026-12-17T06:28:00Z. Pad a few minutes on
#   both sides; without a start time, Cloud Logging only returns 24 hours.
# Writes <OUT_DIR>/<RUN_NAME>_timeline.html and caches the log entries in
# <OUT_DIR>/cache/<RUN_NAME>.json (verify_timeline.py reads them).
#
# TIMELINE_PY: a Python with `pip install "ml-goodput-measurement[timeline]"`,
# e.g. a separate venv so plotly / pandas don't change the training env.
# PROJECT: the GCP project of the logs (default: gcloud's project).
set -eu
RUN_NAME=$1
START=$2
END=$3
OUT_DIR=${4:-$PWD/timeline_out}
TIMELINE_PY=${TIMELINE_PY:-python3}
# The script changes directory below: make a relative interpreter path absolute.
case "${TIMELINE_PY}" in */*) TIMELINE_PY=$(realpath -s "${TIMELINE_PY}") ;; esac
PROJECT=${PROJECT:-$(gcloud config get-value project 2>/dev/null)}

mkdir -p "${OUT_DIR}"
cd "${OUT_DIR}"  # The tool also creates outputs/ in the current directory.
"${TIMELINE_PY}" -m ml_goodput_measurement.timeline --command=export \
  --project_id="${PROJECT}" \
  --workload_id="${RUN_NAME}" \
  --start_time="${START}" \
  --end_time="${END}" \
  --entries_cache_dir="${OUT_DIR}/cache" \
  --output_path="${OUT_DIR}/${RUN_NAME}_timeline.html"
