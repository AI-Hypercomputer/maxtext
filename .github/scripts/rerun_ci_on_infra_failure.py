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

"""Detects `MaxText Package Tests` runs that failed only because self-hosted runners or pods dropped.

`.github/workflows/rerun_ci_on_infra_failure.yml` runs this after a `MaxText Package Tests` run fails. The
failed jobs are re-run only when every failed job is a self-hosted test job that dropped mid-run. Any doubt
(a test failure marker, an uploaded test result, a GitHub-hosted job, an unreadable job) skips the rerun.
In dry-run mode (the default) the decision is only written to the step summary.
"""

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import Any, NamedTuple

CI_WORKFLOW_FILE = "ci_pipeline.yml"
CI_WORKFLOW_PATH = f".github/workflows/{CI_WORKFLOW_FILE}"
DEFAULT_RETRY_DELAYS = (5, 15)
GH_TIMEOUT_SECONDS = 60
# Stop reading job logs after this long so that the 10-minute step timeout never cuts off the decision.
LOG_READING_BUDGET_SECONDS = 7 * 60
# GitHub can return 404 for a job log for a few seconds after the job ends, so those retries wait less.
LOG_NOT_READY_MAX_WAIT_SECONDS = 3

REPO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
POSITIVE_INT_PATTERN = re.compile(r"^[1-9][0-9]*$")
SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
HTTP_STATUS_PATTERN = re.compile(r"\bHTTP\s+(\d{3})\b")
# Matches sharded test job names such as "TPU / Execute Tests (2) / tpu-unit" (shard 2 of flavor tpu-unit).
SHARD_JOB_NAME_PATTERN = re.compile(r"(?:Execute Tests )?\((\d+)\)\s*/\s*([A-Za-z0-9_-]+)\s*$")
ANSI_ESCAPE_PATTERN = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")

# Jobs whose failure only follows from other jobs (aggregate gates, notifications, and test reports that run
# on GitHub-hosted runners after the test jobs), so they neither block nor justify a rerun.
IGNORED_JOB_NAMES = frozenset(
    (
        "All Required Tests Passed",
        "All Notebooks Passed",
        "Notify failed build",
        "Publish Slow Test Report",
    )
)
# Reusable-workflow jobs are named "<caller job name> / <job name>".
IGNORED_JOB_NAME_PREFIXES = ("Track Test Performance / ",)
IGNORED_JOB_NAME_SUFFIXES = ("/ investigate",)

OK_CONCLUSIONS = ("success", "skipped", "neutral")
RERUNNABLE_CONCLUSIONS = ("failure", "cancelled", "timed_out")
NOT_CHECKED = "not checked (another job already blocks the rerun)"

_UNAVAILABLE_STATUS = r'Status\(StatusCode="Unavailable",\s*Detail="'
# Log lines that GitHub or the runner writes when a self-hosted runner or its workflow pod goes away.
DROP_SIGNATURES = (
    ("runner_shutdown", re.compile(r"##\[error\]The runner has received a shutdown signal\.")),
    (
        "pod_response_ended",
        re.compile(rf"##\[error\]{_UNAVAILABLE_STATUS}Error reading next message\.[^\r\n]*ResponseEnded"),
    ),
    (
        "pod_connection_refused",
        re.compile(rf"##\[warning\]Failed to upload[^\r\n]*{_UNAVAILABLE_STATUS}[^\r\n]*Connection refused"),
    ),
    ("lost_communication", re.compile(r"The self-hosted runner(?:: [^\r\n]+)? lost communication with the server")),
)
# Any of these means a test ran and failed, so the job is not a pure infrastructure drop.
TEST_FAILURE_SIGNATURES = (
    ("pytest_failures_header", re.compile(r"={3,}\s+(?:FAILURES|ERRORS)\s+={3,}")),
    ("pytest_short_summary", re.compile(r"={3,}\s+short test summary info\s+={3,}")),
    ("pytest_failed_count", re.compile(r"\b[1-9]\d*\s+failed(?:,\s+[^;\r\n]+)?\s+in\s+\d+(?:\.\d+)?s\b")),
    # `pytest -v` prints each result as the test finishes, so this also catches failures before a mid-run drop.
    ("pytest_result_line", re.compile(r"\S+\.py::\S+\s+(?:FAILED|ERROR)\b|\b(?:FAILED|ERROR)\s+\S+\.py::\S+")),
    # Exit codes 130 and 143 come from SIGINT and SIGTERM, which a runner shutdown sends to the test process.
    ("nonzero_exit_code", re.compile(r"##\[error\]Process completed with exit code (?!130\b|143\b)[1-9]\d*")),
)
# A job log shows each check-run annotation as a line with this prefix.
ANNOTATION_LOG_PREFIXES = {"failure": "##[error]", "warning": "##[warning]", "notice": "##[notice]"}


class ApiError(RuntimeError):
  """Raised when a `gh api` call fails."""

  def __init__(self, status_code: int | None, message: str):
    super().__init__(message)
    self.status_code = status_code


class RunEligibility(NamedTuple):
  """Whether a workflow run may be re-run, and the PR and commit it ran for."""

  skip_reason: str | None
  pr_number: int | None
  head_sha: str


class JobDecision(NamedTuple):
  """Whether one failed job is a pure infrastructure drop, and why."""

  name: str
  is_drop: bool
  detail: str


def _run_gh(command: list[str]) -> tuple[int, str, str]:
  """Run one `gh` command and return `(returncode, stdout, stderr)`."""
  try:
    process = subprocess.run(command, capture_output=True, text=False, timeout=GH_TIMEOUT_SECONDS, check=False)
  except subprocess.TimeoutExpired as exc:
    raise ApiError(None, f"gh api timed out: {exc}") from exc
  stdout = process.stdout.decode("utf-8", errors="replace")
  stderr = process.stderr.decode("utf-8", errors="replace")
  return process.returncode, stdout, stderr


def _gh_api_output(endpoint: str, options: list[str], method: str, retry_delays: tuple[int, ...]) -> str:
  """Return the output of `gh api`, retrying rate limits, server errors, and job logs that are not ready."""
  is_log_request = endpoint.split("?", 1)[0].endswith("/logs")
  for delay in (*retry_delays, None):
    returncode, stdout, stderr = _run_gh(["gh", "api", *options, endpoint])
    if returncode != 0 and method == "GET" and "--allow-escape-sequences" in stderr:
      # `gh` refuses to print a response with terminal escape sequences (such as a colored job log) without it.
      returncode, stdout, stderr = _run_gh(["gh", "api", "--allow-escape-sequences", *options, endpoint])
    if returncode == 0:
      return stdout
    statuses = HTTP_STATUS_PATTERN.findall(stderr) or HTTP_STATUS_PATTERN.findall(stdout)
    status = int(statuses[-1]) if statuses else None
    log_not_ready = status == 404 and is_log_request
    retryable = log_not_ready or status == 429 or (status is not None and 500 <= status < 600)
    if delay is None or not retryable:
      raise ApiError(status, (stderr or stdout).strip() or f"gh exited with code {returncode}")
    wait_seconds = min(delay, LOG_NOT_READY_MAX_WAIT_SECONDS) if log_not_ready else delay
    if wait_seconds > 0:
      time.sleep(wait_seconds)
  raise AssertionError("unreachable")


def gh_api(
    endpoint: str,
    *,
    method: str = "GET",
    paginate_key: str | None = None,
    list_response: bool = False,
    text: bool = False,
    retry_delays: tuple[int, ...] = DEFAULT_RETRY_DELAYS,
) -> Any:
  """Call the GitHub REST API through `gh api`, with bounded retries and a timeout per call.

  Args:
    endpoint: REST path, optionally with a query string.
    method: HTTP method.
    paginate_key: For paginated endpoints that return an object, the key of the item list to concatenate.
    list_response: For paginated endpoints that return a JSON array; the pages are concatenated.
    text: Return the raw response text instead of parsed JSON.
    retry_delays: Seconds to wait before each retry of a retryable error.

  Returns:
    The response text, the parsed JSON object, or the concatenated items of all pages.
  """
  options = ["-X", method] if method != "GET" else []
  if paginate_key or list_response:
    options += ["--paginate", "--slurp"]
  output = _gh_api_output(endpoint, options, method, retry_delays)
  if text:
    return output
  try:
    data = json.loads(output) if output.strip() else {}
  except json.JSONDecodeError as exc:
    raise ApiError(None, f"gh api returned invalid JSON for {endpoint}: {exc}") from exc
  if list_response:
    if not isinstance(data, list) or not all(isinstance(page, list) for page in data):
      raise ApiError(None, f"gh api expected JSON array pages for {endpoint}")
    return [item for page in data for item in page]
  pages = (data if isinstance(data, list) else [data]) if paginate_key else [data]
  if not all(isinstance(page, dict) for page in pages):
    raise ApiError(None, f"gh api expected a JSON object for {endpoint}")
  if paginate_key:
    return [item for page in pages for item in (page.get(paginate_key) or [])]
  return data


def job_name(job: dict[str, Any]) -> str:
  return str(job.get("name") or "").strip()


def is_ignored_job(name: str) -> bool:
  return (
      name in IGNORED_JOB_NAMES or name.startswith(IGNORED_JOB_NAME_PREFIXES) or name.endswith(IGNORED_JOB_NAME_SUFFIXES)
  )


def failed_jobs(jobs: list[dict[str, Any]], *, ok_conclusions: tuple[str, ...] = OK_CONCLUSIONS) -> list[dict[str, Any]]:
  """Return the jobs that did not end in `ok_conclusions`, leaving out ignored jobs."""
  return [job for job in jobs if job.get("conclusion") not in ok_conclusions and not is_ignored_job(job_name(job))]


def is_self_hosted_test_runner(job: dict[str, Any]) -> bool:
  """Return True for jobs on self-hosted test runners; GitHub-hosted and buildkit (image build) runners are not."""
  group = str(job.get("runner_group_name") or "")
  runner = str(job.get("runner_name") or "")
  labels = [str(label) for label in (job.get("labels") or [])]
  if group == "GitHub Actions" or any(label.lower() == "ubuntu-latest" for label in labels):
    return False
  if "buildkit" in f"{group} {runner} {' '.join(labels)}".lower():
    return False
  if group == "ml-actions-platform" or group.startswith("ml-central1-") or runner.startswith("ai-hypercomputer-"):
    return True
  return any(label.startswith("linux-x86-") for label in labels)


def matching_test_artifact(name: str, run_id: int, artifact_names: set[str]) -> str | None:
  """Return the name of an uploaded `test-results-*` artifact of the job called `name`, if any."""
  if shard := SHARD_JOB_NAME_PATTERN.search(name):
    shard_index, flavor = shard.group(1), shard.group(2)
    prefix = f"test-results-{flavor}-{shard_index}-"
    if f"{prefix}{run_id}" in artifact_names:
      return f"{prefix}{run_id}"
    return next((artifact for artifact in sorted(artifact_names) if artifact.startswith(prefix)), None)
  prefix = f"test-results-{name.rsplit('/', maxsplit=1)[-1].strip()}-"
  return next(
      (
          artifact
          for artifact in sorted(artifact_names)
          if artifact.startswith(prefix) and artifact[len(prefix) :][:1].isdigit()
      ),
      None,
  )


def precheck_block_reason(job: dict[str, Any], run_id: int, artifacts: list[dict[str, Any]]) -> str | None:
  """Return why a failed job blocks the rerun, judging only from job metadata and the run's artifacts."""
  conclusion = job.get("conclusion")
  if conclusion not in RERUNNABLE_CONCLUSIONS:
    return f"ineligible conclusion ({conclusion})"
  if not is_self_hosted_test_runner(job):
    return "not a self-hosted test runner"
  # An artifact from before this job started belongs to an earlier attempt, and an expired one cannot clash.
  started_at = str(job.get("started_at") or "")
  current_artifacts = {
      str(artifact["name"])
      for artifact in artifacts
      if artifact.get("name")
      and not artifact.get("expired")
      and (not started_at or str(artifact.get("created_at") or "") >= started_at)
  }
  if artifact := matching_test_artifact(job_name(job), run_id, current_artifacts):
    return f"test results were uploaded ({artifact})"
  return None


def annotation_lines(repo: str, job_id: int, *, retry_delays: tuple[int, ...]) -> str:
  """Return the job's check-run annotations as the `##[error]`-style lines that a job log shows.

  GitHub reports some drops, such as a self-hosted runner that lost communication, only as an annotation, and
  the log of such a job is often cut short or missing. A job ID is also its check-run ID.
  """
  try:
    annotations = gh_api(
        f"repos/{repo}/check-runs/{job_id}/annotations?per_page=100", list_response=True, retry_delays=retry_delays
    )
  except ApiError:
    return ""
  return "\n".join(
      f"{ANNOTATION_LOG_PREFIXES.get(annotation.get('annotation_level'), '')}{annotation.get('message') or ''}"
      for annotation in annotations
      if isinstance(annotation, dict)
  )


def inspect_job_output(repo: str, job: dict[str, Any], *, retry_delays: tuple[int, ...]) -> JobDecision:
  """Classify a failed job from its log and annotations: a drop needs a drop signature and no failure marker."""
  name, job_id = job_name(job), int(job["id"])
  log_error = None
  try:
    log = gh_api(f"repos/{repo}/actions/jobs/{job_id}/logs", text=True, retry_delays=retry_delays)
  except ApiError as exc:
    log, log_error = "", f"job log unavailable (HTTP {exc.status_code or 'error'})"
  log = ANSI_ESCAPE_PATTERN.sub("", log)
  # Annotations are only needed when the log itself shows no test failure.
  if not any(pattern.search(log) for _, pattern in TEST_FAILURE_SIGNATURES):
    log += "\n" + ANSI_ESCAPE_PATTERN.sub("", annotation_lines(repo, job_id, retry_delays=retry_delays))
  output = log
  if failures := [key for key, pattern in TEST_FAILURE_SIGNATURES if pattern.search(output)]:
    return JobDecision(name, False, f"test failure marker(s): {', '.join(failures)}")
  drops = [key for key, pattern in DROP_SIGNATURES if pattern.search(output)]
  if not drops:
    return JobDecision(name, False, log_error or "no runner/pod drop signature")
  suffix = f"; {log_error}, so only annotations were checked" if log_error else ""
  return JobDecision(name, True, f"infra drop ({', '.join(drops)}){suffix}")


def pr_skip_reason(repo: str, pr_number: int, head_sha: str, *, retry_delays: tuple[int, ...]) -> str | None:
  """Return why the PR no longer allows a rerun (closed, or new commits pushed), or None."""
  pr = gh_api(f"repos/{repo}/pulls/{pr_number}", retry_delays=retry_delays)
  if pr.get("state") != "open" or (pr.get("head") or {}).get("sha") != head_sha:
    return f"PR #{pr_number} closed or head SHA moved"
  return None


def first_attempt_skip_reason(repo: str, run_id: int, *, retry_delays: tuple[int, ...]) -> str | None:
  """Return why attempt 2 of a PR run must not be re-run, or None.

  Attempt 2 is a fresh run only when attempt 1 ran no failing self-hosted test job: either attempt 1 was
  cancelled (ci_label_trigger.yml cancels and re-runs the pipeline when `skip-ci-tests` is removed), or the
  heavy-test gate failed `All Required Tests Passed` while the jobs that ran passed. Otherwise attempt 2 is
  already a rerun (ours or a person's) and is left alone.
  """
  attempts = f"repos/{repo}/actions/runs/{run_id}/attempts/1"
  first_attempt = gh_api(attempts, retry_delays=retry_delays)
  jobs = gh_api(f"{attempts}/jobs?per_page=100", paginate_key="jobs", retry_delays=retry_delays)
  if not jobs:
    return "attempt 1 has no jobs"
  if failed_jobs(jobs, ok_conclusions=(*OK_CONCLUSIONS, "cancelled")):
    return "attempt 1 has a failed job, so attempt 2 is already a rerun"
  if first_attempt.get("conclusion") != "cancelled":
    for job in jobs:
      if is_self_hosted_test_runner(job) and job.get("conclusion") not in OK_CONCLUSIONS:
        return f"attempt 1 job '{job_name(job)}' ended '{job.get('conclusion')}', so attempt 2 is already a rerun"
  return None


def check_run_eligibility(
    repo: str,
    run_id: int,
    run_event: str | None,
    head_sha: str | None,
    pr_number: int | None,
    *,
    retry_delays: tuple[int, ...],
) -> RunEligibility:
  """Check the run itself: workflow, status, event, commit, repository, attempt, PR state, and newer runs."""
  actions = f"repos/{repo}/actions"
  run = gh_api(f"{actions}/runs/{run_id}", retry_delays=retry_delays)
  live_event, live_sha = str(run.get("event") or ""), str(run.get("head_sha") or "")
  event = live_event if run_event is None else run_event
  sha = live_sha if head_sha is None else head_sha

  def skip(reason: str, pr: int | None = None) -> RunEligibility:
    return RunEligibility(reason, pr, sha)

  path, status, conclusion = run.get("path"), run.get("status"), run.get("conclusion")
  if path != CI_WORKFLOW_PATH or status != "completed" or conclusion != "failure":
    return skip(f"not a failed {CI_WORKFLOW_FILE} run (path={path}, status={status}, conclusion={conclusion})")
  if event not in ("pull_request", "schedule") or live_event != event:
    return skip(f"ineligible event ({live_event})")
  if not SHA_PATTERN.match(sha) or live_sha != sha:
    return skip(f"head SHA does not match the run ({live_sha})")
  if (run.get("head_repository") or {}).get("full_name") != repo:
    return skip("run is from a fork or another repository")
  attempt = int(run.get("run_attempt") or 0)
  if attempt == 2 and event == "pull_request":
    if reason := first_attempt_skip_reason(repo, run_id, retry_delays=retry_delays):
      return skip(reason)
  elif attempt != 1:
    return skip(f"run_attempt={attempt} is not eligible on '{event}'")

  newer_runs_query = "event=schedule&branch=main&per_page=100"
  pr = None
  if event == "pull_request":
    pr = pr_number or next((int(p["number"]) for p in (run.get("pull_requests") or []) if p.get("number")), None)
    if pr is None:
      return skip("no pull request is associated with the run")
    if reason := pr_skip_reason(repo, pr, sha, retry_delays=retry_delays):
      return skip(reason, pr)
    newer_runs_query = f"head_sha={sha}&event=pull_request&per_page=100"
  runs = gh_api(f"{actions}/workflows/{CI_WORKFLOW_FILE}/runs?{newer_runs_query}", retry_delays=retry_delays)
  if any(int(other["id"]) > run_id for other in (runs.get("workflow_runs") or [])):
    return skip(f"a newer {CI_WORKFLOW_FILE} run already exists", pr)
  return RunEligibility(None, pr, sha)


def classify_failed_jobs(
    repo: str,
    run_id: int,
    jobs: list[dict[str, Any]],
    artifacts: list[dict[str, Any]],
    *,
    retry_delays: tuple[int, ...],
    time_budget_seconds: float,
) -> list[JobDecision]:
  """Classify each failed job, stopping at the first job that blocks the rerun.

  Metadata checks run first for every job because they need no API call; job logs are then read one at a
  time, and the jobs after a blocking one are reported as not checked. A job whose log is not read within
  `time_budget_seconds` blocks the rerun.
  """
  deadline = time.monotonic() + time_budget_seconds
  decisions: list[JobDecision | None] = [None] * len(jobs)
  for index, job in enumerate(jobs):
    if reason := precheck_block_reason(job, run_id, artifacts):
      decisions[index] = JobDecision(job_name(job), False, reason)
  if all(decision is None for decision in decisions):
    for index, job in enumerate(jobs):
      if time.monotonic() >= deadline:
        decisions[index] = JobDecision(job_name(job), False, f"not checked within {time_budget_seconds:.0f} s")
        break
      decisions[index] = inspect_job_output(repo, job, retry_delays=retry_delays)
      if not decisions[index].is_drop:
        break
  return [decision or JobDecision(job_name(job), False, NOT_CHECKED) for decision, job in zip(decisions, jobs)]


def _summary_text(value: str) -> str:
  return value.replace("|", "/").replace("\n", " ")


def finish(
    summary_path: str | None,
    repo: str,
    run_id: int,
    action: str,
    reason: str,
    exit_code: int = 0,
    decisions: Sequence[JobDecision] = (),
) -> tuple[str, str, int]:
  """Append the decision to the step summary (if any) and return `(action, reason, exit_code)`."""
  if summary_path:
    rows = "".join(
        f"\n- {_summary_text(d.name)}: {'drop' if d.is_drop else 'no'} ({_summary_text(d.detail)})" for d in decisions
    )
    with open(summary_path, "a", encoding="utf-8") as summary:
      summary.write(
          f"## Rerun CI on Infra Failure (`{repo}` run `{run_id}`)\n- **Decision:** `{action}` — {reason}{rows}\n"
      )
  return action, reason, exit_code


def evaluate_and_rerun(
    *,
    repo: str,
    run_id: int,
    run_event: str | None = None,
    head_sha: str | None = None,
    pr_number: int | None = None,
    dry_run: bool = True,
    summary_path: str | os.PathLike[str] | None = None,
    retry_delays: tuple[int, ...] = DEFAULT_RETRY_DELAYS,
    time_budget_seconds: float = LOG_READING_BUDGET_SECONDS,
) -> tuple[str, str, int]:
  """Check the run, classify every failed job, and re-run the failed jobs only if all of them dropped.

  Returns:
    `(action, reason, exit_code)`, where action is one of `skipped`, `dry_run_would_rerun`,
    `rerun_triggered`, `rerun_rejected`, or `rerun_failed`.
  """
  summary = os.fspath(summary_path) if summary_path else None
  run_endpoint = f"repos/{repo}/actions/runs/{run_id}"
  eligibility = check_run_eligibility(repo, run_id, run_event, head_sha, pr_number, retry_delays=retry_delays)
  if eligibility.skip_reason:
    return finish(summary, repo, run_id, "skipped", eligibility.skip_reason)
  jobs = gh_api(f"{run_endpoint}/jobs?filter=latest&per_page=100", paginate_key="jobs", retry_delays=retry_delays)
  if not (failed := failed_jobs(jobs)):
    return finish(summary, repo, run_id, "skipped", "no failed jobs apart from ignored ones")
  artifacts = gh_api(f"{run_endpoint}/artifacts?per_page=100", paginate_key="artifacts", retry_delays=retry_delays)
  decisions = classify_failed_jobs(
      repo, run_id, failed, artifacts, retry_delays=retry_delays, time_budget_seconds=time_budget_seconds
  )
  if blocking := [d for d in decisions if not d.is_drop and d.detail != NOT_CHECKED]:
    reason = "; ".join(f"{d.name}: {d.detail}" for d in blocking)
    return finish(summary, repo, run_id, "skipped", reason, 0, decisions)
  if dry_run:
    reason = f"dry run, {len(decisions)} dropped job(s): " + "; ".join(f"{d.name}: {d.detail}" for d in decisions)
    return finish(summary, repo, run_id, "dry_run_would_rerun", reason, 0, decisions)
  # Check the PR again right before re-running: it may have been closed or updated while the logs were read.
  if eligibility.pr_number is not None:
    if reason := pr_skip_reason(repo, eligibility.pr_number, eligibility.head_sha, retry_delays=retry_delays):
      return finish(summary, repo, run_id, "skipped", reason, 0, decisions)
  try:
    gh_api(f"{run_endpoint}/rerun-failed-jobs", method="POST", retry_delays=retry_delays)
  except ApiError as exc:
    if exc.status_code == 422:  # GitHub refuses the rerun, e.g. because the run is too old.
      return finish(summary, repo, run_id, "rerun_rejected", f"HTTP 422: {exc}", 0, decisions)
    if exc.status_code == 403:  # The workflow lacks `actions: write`: fail so that the misconfiguration shows.
      return finish(summary, repo, run_id, "rerun_rejected", f"HTTP 403: {exc}", 1, decisions)
    return finish(summary, repo, run_id, "rerun_failed", str(exc), 1, decisions)
  return finish(
      summary, repo, run_id, "rerun_triggered", f"triggered a rerun of the failed jobs of {run_id}", 0, decisions
  )


def main() -> int:
  """Validate the environment variables set by the workflow and run `evaluate_and_rerun`."""
  env = {key: value.strip() for key, value in os.environ.items()}
  repo, run_id, pr_number = env.get("GITHUB_REPOSITORY", ""), env.get("RUN_ID", ""), env.get("PR_NUMBER", "")
  run_event, head_sha, dry_run = env.get("RUN_EVENT", ""), env.get("HEAD_SHA", ""), env.get("DRY_RUN", "").lower()
  is_manual = env.get("TRIGGER_EVENT", "") == "workflow_dispatch"
  valid_ids = POSITIVE_INT_PATTERN.match(run_id) and (not pr_number or POSITIVE_INT_PATTERN.match(pr_number))
  # A manual run only has the run ID; the event and commit are then read from the run itself.
  valid_event = is_manual or (run_event in ("pull_request", "schedule") and SHA_PATTERN.match(head_sha))
  valid_repo = REPO_PATTERN.match(repo) and ".." not in repo
  if dry_run not in ("", "true", "false") or not valid_repo or not valid_ids or not valid_event:
    print(f"::error::Invalid inputs for repo='{repo}' run_id='{run_id}'.", file=sys.stderr)
    return 1
  try:
    action, reason, exit_code = evaluate_and_rerun(
        repo=repo,
        run_id=int(run_id),
        run_event=None if (is_manual and not run_event) else run_event,
        head_sha=None if (is_manual and not head_sha) else head_sha,
        pr_number=int(pr_number) if pr_number else None,
        dry_run=dry_run != "false",
        summary_path=env.get("GITHUB_STEP_SUMMARY") or None,
    )
  except ApiError as exc:
    print(f"::error::GitHub API error: {exc}", file=sys.stderr)
    return 1
  print(f"[rerun_ci_on_infra_failure] {action}: {reason}", file=sys.stderr if exit_code else sys.stdout)
  return exit_code


if __name__ == "__main__":
  sys.exit(main())
