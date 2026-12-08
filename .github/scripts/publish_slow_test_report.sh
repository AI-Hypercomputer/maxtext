#!/bin/bash

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Publishes the slow-test report that tools/dev/process_test_results.py wrote (REPORT_FILE, absent when there is
# nothing to report) for the PR's HEAD_SHA:
# - as the "Slow Test Report" check run, which Copybara mirrors into internal code review as a non-blocking warning
#   for exported changes. The check run is created on every PR run, even with nothing to report, because Copybara
#   waits for it. Its conclusion is `neutral` when there is something to report, or when track_performance failed or
#   was cancelled without a report (shown as a warning), and `success` otherwise.
# - as one comment on the PR, edited on later runs instead of adding a comment per push.
# TRACK_RESULT is the result of the track_performance job (success, failure, cancelled or skipped), and HAS_REPORT
# whether it wrote a report.

set -euo pipefail

if [[ ! "${GITHUB_REPOSITORY:-}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] ||
  [[ ! "${HEAD_SHA:-}" =~ ^[0-9a-f]{40}$ ]] ||
  [[ ! "${PR_NUMBER:-}" =~ ^[0-9]+$ ]]; then
  echo "::error::Invalid repository ('${GITHUB_REPOSITORY:-}'), HEAD_SHA ('${HEAD_SHA:-}'), or PR_NUMBER ('${PR_NUMBER:-}')."
  exit 1
fi

CHECK_NAME="Slow Test Report"
# Must match REPORT_MARKER in tools/dev/process_test_results.py.
MARKER='<!-- maxtext-slow-test-report -->'
# GitHub rejects a check run summary over 65535 characters.
MAX_SUMMARY_CHARS=65000

if [ -f "${REPORT_FILE}" ]; then
  CONCLUSION="neutral"
  # The report's section headings, e.g. "3 new test(s) taking more than 20s (95s in total on PR runs)".
  TITLE=$(sed -n 's/^### //p' "${REPORT_FILE}" | paste -sd ';' - | sed 's/;/; /g')
  SUMMARY_FILE="${REPORT_FILE}"
  cat "${REPORT_FILE}" >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
else
  CONCLUSION="success"
  case "${TRACK_RESULT:-}" in
    success) TITLE="No new slow or slowed-down tests" ;;
    skipped) TITLE="No test results to check" ;;
    # Failed or cancelled without a report: shown as a warning, so a broken check does not look green.
    *)
      CONCLUSION="neutral"
      TITLE="No slow-test report (Track Test Performance: ${TRACK_RESULT:-unknown})"
      ;;
  esac
  if [ "${HAS_REPORT:-false}" = "true" ]; then
    # track_performance wrote a report, but its download failed: do not report "nothing to report".
    CONCLUSION="neutral"
    TITLE="The slow-test report could not be downloaded; see the Track Test Duration job"
  fi
  SUMMARY_FILE=$(mktemp)
  printf '%s\n' "${TITLE}." > "${SUMMARY_FILE}"
fi

CHECK_RUN_JSON=$(mktemp)
jq -n \
  --arg name "${CHECK_NAME}" \
  --arg head_sha "${HEAD_SHA}" \
  --arg conclusion "${CONCLUSION}" \
  --arg details_url "${DETAILS_URL:-}" \
  --arg title "${TITLE}" \
  --rawfile summary "${SUMMARY_FILE}" \
  --argjson max "${MAX_SUMMARY_CHARS}" \
  '{name: $name, head_sha: $head_sha, status: "completed", conclusion: $conclusion, output: {title: $title,
    summary: $summary[0:$max]}} + (if $details_url == "" then {} else {details_url: $details_url} end)' \
  > "${CHECK_RUN_JSON}"
# A missing check run keeps the change waiting in code review, so retry transient API failures.
for attempt in 1 2 3; do
  if gh api -X POST "repos/${GITHUB_REPOSITORY}/check-runs" --input "${CHECK_RUN_JSON}" --silent; then
    break
  fi
  if [ "${attempt}" -eq 3 ]; then
    echo "::error::Could not create the '${CHECK_NAME}' check run on ${HEAD_SHA}."
    exit 1
  fi
  sleep $((attempt * 10))
done
echo "Created the '${CHECK_NAME}' check run on ${HEAD_SHA}: ${CONCLUSION}, ${TITLE}."

# The PR comment is best effort: a failure to post it is reported but does not fail the job.
post_comment() {
  local comment_id body_file
  comment_id=$(gh api --paginate "repos/${GITHUB_REPOSITORY}/issues/${PR_NUMBER}/comments" \
    --jq ".[] | select(.user.login == \"github-actions[bot]\" and (.body | contains(\"${MARKER}\"))) | .id" |
    tail -n 1) || return 1
  if [ -f "${REPORT_FILE}" ]; then
    body_file="${REPORT_FILE}"
  elif [ -n "${comment_id}" ] && [ "${CONCLUSION}" = "success" ] && [ "${TRACK_RESULT:-}" = "success" ]; then
    # An earlier run reported slow tests and this one checked and found none: say so rather than leave a stale report.
    # A run that checked nothing (track_performance failed, was cancelled or was skipped) leaves the earlier report.
    body_file=$(mktemp)
    printf '%s\n## ⏱️ Slow test report\n\n✅ The latest run (%s) has nothing to report: %s.\n' \
      "${MARKER}" "${HEAD_SHA::8}" "${TITLE}" > "${body_file}"
  else
    echo "Nothing new to post on the PR."
    return 0
  fi
  if [ -n "${comment_id}" ]; then
    gh api -X PATCH "repos/${GITHUB_REPOSITORY}/issues/comments/${comment_id}" -F body=@"${body_file}" --silent
  else
    gh api -X POST "repos/${GITHUB_REPOSITORY}/issues/${PR_NUMBER}/comments" -F body=@"${body_file}" --silent
  fi
}

if ! post_comment; then
  echo "::warning::Could not post the slow-test report on PR #${PR_NUMBER}."
fi
