#!/bin/bash

# Copyright 2023-2026 Google LLC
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

# Resolves RELEASE_SHA, RC_SHA (parent 7-char SHA), and PACKAGE_VERSION for a
# release tag, validating tag naming, and PyPI availability.
#
# publish and force-publish runs must build exactly the maxtext-v* tag that the
# workflow runs from (GITHUB_REF_TYPE, GITHUB_REF_NAME, and GITHUB_SHA, which
# the runner sets and workflow env cannot override), because the "release"
# environment approves deployments by that ref.
#
# promote runs (promote_release_images.yml, on main) resolve an already
# published release from its tag and require its version to be on PyPI.

set -euo pipefail

RELEASE_TAG="${RELEASE_TAG:?Error: RELEASE_TAG is required.}"
MODE="${MODE:-dry-run}"
case "${MODE}" in
  dry-run|publish|force-publish|promote) ;;
  *) echo "Error: Invalid MODE '${MODE}' (expected dry-run, publish, force-publish, or promote)."; exit 1 ;;
esac
# The force-publish reason is free text that release approvers read in the job summary, where it is shown as one line
# in a double-backtick code span, which GitHub renders literally (no HTML, links, or emphasis). Control characters
# become spaces, and backtick runs are collapsed so that the reason cannot close the code span.
FORCE_PUBLISH_REASON="${FORCE_PUBLISH_REASON:-}"
FORCE_PUBLISH_REASON=$(sed -E 's/`+/`/g' <<< "${FORCE_PUBLISH_REASON//[[:cntrl:]]/ }")

if [[ "${MODE}" == "publish" || "${MODE}" == "force-publish" ]]; then
  if [[ "${GITHUB_REF_TYPE:-}" != "tag" || "${GITHUB_REF_NAME:-}" != maxtext-v* ]]; then
    echo "Error: ${MODE} must run from a maxtext-v* tag (select it under 'Use workflow from'), not ${GITHUB_REF_TYPE:-ref} '${GITHUB_REF_NAME:-}'."
    exit 1
  fi
  if [[ "${RELEASE_TAG}" != "${GITHUB_REF_NAME}" ]]; then
    echo "Error: Release tag '${RELEASE_TAG}' does not match the tag this run started from ('${GITHUB_REF_NAME}')."
    exit 1
  fi
  if [[ ! "${GITHUB_SHA:-}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Error: GITHUB_SHA '${GITHUB_SHA:-}' is not a 40-character commit SHA."
    exit 1
  fi
fi
if [[ "${MODE}" == "force-publish" && -z "${FORCE_PUBLISH_REASON//[[:space:]]/}" ]]; then
  echo "Error: force-publish requires force_publish_reason, which is shown to release approvers."
  exit 1
fi

# On real publishes and promotions, fetch explicitly from refs/tags/ so branches cannot shadow tags.
if [[ "${MODE}" != "dry-run" ]]; then
  git fetch --no-tags --depth=2 origin "+refs/tags/${RELEASE_TAG}:refs/tags/${RELEASE_TAG}"
else
  git fetch --no-tags --depth=2 origin "${RELEASE_TAG}"
fi

RELEASE_SHA=$(git rev-parse "FETCH_HEAD^{commit}")
# Fail if the tag no longer points to the commit this run started from (e.g., it was moved after the run started).
if [[ "${MODE}" == "publish" || "${MODE}" == "force-publish" ]]; then
  RUN_COMMIT=$(git rev-parse --verify --quiet "${GITHUB_SHA}^{commit}" || true)
  if [[ "${RELEASE_SHA}" != "${RUN_COMMIT}" ]]; then
    echo "Error: Tag '${RELEASE_TAG}' points to ${RELEASE_SHA}, but this run started from ${GITHUB_SHA}."
    exit 1
  fi
fi
RC_FULL_SHA=$(git rev-parse "${RELEASE_SHA}~1")
RC_SHA="${RC_FULL_SHA:0:7}"

PACKAGE_VERSION=$(git show "${RELEASE_SHA}:src/maxtext/version.py" | sed -nE "s/^__version__[[:space:]]*=[[:space:]]*['\"]([^'\"]+)['\"].*/\1/p")
: "${PACKAGE_VERSION:?Error: Could not parse __version__ from src/maxtext/version.py.}"

echo "Release Commit: ${RELEASE_SHA} (version: ${PACKAGE_VERSION}, RC image tag: ${RC_SHA})"

# Ensure RELEASE_TAG matches maxtext-v<version> in version.py (allow branch/SHA names only during dry-runs).
if [[ "${MODE}" != "dry-run" || "${RELEASE_TAG}" == maxtext-v* ]] && [[ "${RELEASE_TAG}" != "maxtext-v${PACKAGE_VERSION}" ]]; then
  echo "Error: Release tag '${RELEASE_TAG}' does not match version '${PACKAGE_VERSION}' (expected 'maxtext-v${PACKAGE_VERSION}')."
  exit 1
fi

# On real publishes, fail fast before manual approval if this version is already published on PyPI. Promotions only
# apply to a published version, and release runs start them right after the upload, so they wait up to 2 minutes for
# PyPI to show the version (as publish_readthedocs.sh does).
if [[ "${MODE}" != "dry-run" ]]; then
  for attempt in {1..24}; do
    HTTP_STATUS=$(curl -sS --retry 3 --retry-delay 5 -o /dev/null -w "%{http_code}" "https://pypi.org/pypi/maxtext/${PACKAGE_VERSION}/json")
    if [[ "${MODE}" != "promote" || "${HTTP_STATUS}" == "200" || "${attempt}" -eq 24 ]]; then
      break
    fi
    echo "maxtext ${PACKAGE_VERSION} is not on PyPI yet (HTTP ${HTTP_STATUS}); checking again in 5 seconds."
    sleep 5
  done
  if [[ "${MODE}" == "promote" && "${HTTP_STATUS}" != "200" ]]; then
    echo "Error: maxtext ${PACKAGE_VERSION} is not on PyPI (HTTP ${HTTP_STATUS}); only published releases can be promoted."
    exit 1
  elif [[ "${MODE}" != "promote" && "${HTTP_STATUS}" == "200" ]]; then
    echo "Error: maxtext ${PACKAGE_VERSION} already exists on PyPI."
    exit 1
  fi
fi

# Ensure the release commit has identical runtime code to its parent RC_SHA (certified Docker image) by allowing changes only to version.py and release_notes.md.
EXPECTED_FILES=$'docs/release_notes.md\nsrc/maxtext/version.py'
CHANGED_FILES=$(git diff --name-only "${RC_FULL_SHA}" "${RELEASE_SHA}" | LC_ALL=C sort)
if [[ "${CHANGED_FILES}" != "${EXPECTED_FILES}" ]]; then
  ACTUAL_FILES="${CHANGED_FILES//$'\n'/, }"
  MSG="Release commit must modify exactly docs/release_notes.md and src/maxtext/version.py (found: ${ACTUAL_FILES:-none})."
  if [[ "${MODE}" == "force-publish" ]]; then
    echo "::warning::${MSG} Proceeding because force-publish is enabled."
  else
    echo "Error: ${MSG}"
    exit 1
  fi
fi

{
  echo "release_sha=${RELEASE_SHA}"
  echo "rc_sha=${RC_SHA}"
  echo "package_version=${PACKAGE_VERSION}"
} >> "${GITHUB_OUTPUT:-/dev/null}"

# Show release approvers what they are approving before the "release" environment deployment.
{
  printf '### MaxText release (%s)\n\n' "${MODE}"
  printf -- '- Release tag: `%s`\n' "${RELEASE_TAG}"
  printf -- '- Release commit: `%s`\n' "${RELEASE_SHA}"
  printf -- '- PyPI version: `%s`\n' "${PACKAGE_VERSION}"
  printf -- '- RC image tag: `%s`\n' "${RC_SHA}"
  if [[ "${MODE}" == "force-publish" ]]; then
    printf -- '- Force-publish reason: `` %s ``\n' "${FORCE_PUBLISH_REASON}"
  fi
} >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
