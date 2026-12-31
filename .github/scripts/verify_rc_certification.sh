#!/bin/bash

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Checks that a Release Candidate (RC) Docker image carries the certification
# tags (verified-ci, verified-e2e, and verified-perf when CHECK_PERF is true) and
# no failure tags on the exact digest of its RC tag, and writes that digest to
# the rc_digest step output. Used by release_pipeline.yml before publishing and
# by promote_release_images.yml before promoting.

set -euo pipefail

PROJECT_NAME="${PROJECT_NAME:-}"
DOCKER_IMAGE_NAME="${DOCKER_IMAGE_NAME:-}"
RC_SHA="${RC_SHA:-}"
TAG_PREFIX="${TAG_PREFIX:-}"
CHECK_PERF="${CHECK_PERF:-false}"

if [[ -z "${PROJECT_NAME}" || -z "${DOCKER_IMAGE_NAME}" || -z "${RC_SHA}" ]]; then
  echo "::error::PROJECT_NAME, DOCKER_IMAGE_NAME, and RC_SHA must be non-empty."
  exit 1
fi

SOURCE_IMAGE="us-docker.pkg.dev/${PROJECT_NAME}/maxtext-images/${DOCKER_IMAGE_NAME}"
# TPU images are tagged <sha>, the amd64-only GPU image amd64-<sha>.
RC_TAG="${TAG_PREFIX}${RC_SHA}"

# Resolve RC_TAG to its exact image digest. Keep stderr visible so auth/API errors are never masked.
if ! RC_DIGEST="$(gcloud container images describe "${SOURCE_IMAGE}:${RC_TAG}" --format='value(image_summary.digest)')"; then
  echo "::error::Failed to resolve ${SOURCE_IMAGE}:${RC_TAG} in Artifact Registry."
  exit 1
fi
if [[ ! "${RC_DIGEST}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "::error::Unexpected digest '${RC_DIGEST}' returned for ${SOURCE_IMAGE}:${RC_TAG}."
  exit 1
fi
echo "Resolved ${SOURCE_IMAGE}:${RC_TAG} -> ${RC_DIGEST}"

# Fetch all tags attached to this exact digest so stale tags on older digests cannot satisfy the gate.
if ! DIGEST_TAGS="$(gcloud container images list-tags "${SOURCE_IMAGE}" \
  --limit=unlimited \
  --filter="digest=\"${RC_DIGEST}\"" \
  --flatten='tags[]' \
  --format='value(tags)')"; then
  echo "::error::Failed to list tags for ${SOURCE_IMAGE}@${RC_DIGEST}."
  exit 1
fi

has_tag() {
  grep -Fxq -- "$1" <<< "${DIGEST_TAGS}"
}

if ! has_tag "${RC_TAG}"; then
  echo "::error::Tag '${RC_TAG}' was not found on ${SOURCE_IMAGE}@${RC_DIGEST} (possible concurrent re-tag)."
  exit 1
fi

echo "Tags on ${SOURCE_IMAGE}@${RC_DIGEST}:"
while IFS= read -r tag; do
  if [[ -n "${tag}" ]]; then
    echo "  ${tag}"
  fi
done <<< "${DIGEST_TAGS}"

FAIL_TAGS=("failed-e2e-${RC_TAG}" "unknown-e2e-${RC_TAG}")
REQ_TAGS=("verified-ci-${RC_TAG}" "verified-e2e-${RC_TAG}")
if [[ "${CHECK_PERF}" == "true" ]]; then
  FAIL_TAGS+=("failed-perf-${RC_TAG}" "failed-run-${RC_TAG}")
  REQ_TAGS+=("verified-perf-${RC_TAG}")
fi

PRESENT_FAIL_TAGS=()
for tag in "${FAIL_TAGS[@]}"; do
  if has_tag "${tag}"; then
    PRESENT_FAIL_TAGS+=("${tag}")
  fi
done
if [[ ${#PRESENT_FAIL_TAGS[@]} -ne 0 ]]; then
  echo "::error::Failure tag(s) present on ${SOURCE_IMAGE}:${RC_TAG} (${RC_DIGEST}): ${PRESENT_FAIL_TAGS[*]}"
  exit 1
fi

MISSING_TAGS=()
for tag in "${REQ_TAGS[@]}"; do
  if ! has_tag "${tag}"; then
    MISSING_TAGS+=("${tag}")
  fi
done
if [[ ${#MISSING_TAGS[@]} -ne 0 ]]; then
  echo "::error::${SOURCE_IMAGE}:${RC_TAG} (${RC_DIGEST}) is missing required certification tag(s): ${MISSING_TAGS[*]}"
  exit 1
fi

echo "All required certification tags are present on ${SOURCE_IMAGE}:${RC_TAG} (${RC_DIGEST})."
echo "rc_digest=${RC_DIGEST}" >> "${GITHUB_OUTPUT:-/dev/null}"
