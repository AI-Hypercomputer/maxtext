# Copyright 2023–2027 Google LLC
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

"""Unit tests for `.github/scripts/rerun_ci_on_infra_failure.py`."""

import dataclasses
import importlib.util
import json
import pathlib
import subprocess
from typing import Any
from unittest import mock

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "rerun_ci_on_infra_failure", _ROOT / ".github" / "scripts" / "rerun_ci_on_infra_failure.py"
)
rerun_ci = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rerun_ci)

REPO = "AI-Hypercomputer/maxtext"
SHA = "a" * 40
OTHER_SHA = "b" * 40
RUN_ID = 123456
PR_NUMBER = 42

SHUTDOWN_LOG = "2026-11-23T18:14Z ##[error]The runner has received a shutdown signal.\n"
POD_DROP_LOG = (
    '##[error]Status(StatusCode="Unavailable", Detail="Error reading next message. ResponseEnded")\n'
    "##[warning]Failed to upload event payload to workflow pod: "
    'Status(StatusCode="Unavailable", Detail="Connection refused")\n'
)
LOST_RUNNER_MESSAGE = (
    "The self-hosted runner: ai-hypercomputer-ct6e-7 lost communication with the server. Verify the machine is"
    " running and has a healthy network connection."
)


@dataclasses.dataclass
class Reply:
  """One `gh api` result: a JSON body (or text), or a failure."""

  body: Any = None
  returncode: int = 0
  stderr: str = ""
  raises: Exception | None = None
  needs_escape_flag: bool = False


class Replies:
  """Successive replies of one endpoint; the last one repeats."""

  def __init__(self, *replies):
    self._replies = list(replies)

  def next(self) -> Reply:
    reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
    return reply if isinstance(reply, Reply) else Reply(body=reply)


def _reply(spec) -> Reply:
  if isinstance(spec, Replies):
    return spec.next()
  return spec if isinstance(spec, Reply) else Reply(body=spec)


def make_run(**overrides) -> dict[str, Any]:
  """Return a failed `ci_pipeline.yml` run of a same-repo PR."""
  event = overrides.get("event", "pull_request")
  run = {
      "id": RUN_ID,
      "path": ".github/workflows/ci_pipeline.yml",
      "status": "completed",
      "conclusion": "failure",
      "run_attempt": 1,
      "event": event,
      "head_sha": SHA,
      "head_repository": {"full_name": REPO},
      "pull_requests": [{"number": PR_NUMBER}] if event == "pull_request" else [],
  }
  return run | overrides


def make_job(job_id, name, conclusion="failure", group="ml-actions-platform", runner="ai-hypercomputer-ct6e-1", **extra):
  job = {"id": job_id, "name": name, "conclusion": conclusion, "runner_group_name": group, "runner_name": runner}
  return {"labels": [], **job, **extra}


TPU_SHARD_2 = make_job(1, "TPU / Execute Tests (2) / tpu-unit")
CPU_SHARD_1 = make_job(
    2, "CPU / Execute Tests (1) / cpu-integration", group="ml-central1-general-b", runner="", labels=["linux-x86-n2-32"]
)
PATHWAYS_UNIT = make_job(3, "TPU Pathways (1) / tpu-pathways-unit")
REQUIRED_GATE = make_job(9, "All Required Tests Passed", group="GitHub Actions")


class FakeGitHub:
  """Patches `subprocess.run` to serve canned `gh api` replies by endpoint and records every call."""

  def __init__(
      self,
      monkeypatch,
      *,
      run=None,
      jobs=(),
      logs=None,
      annotations=None,
      artifacts=(),
      pr=None,
      ci_runs=None,
      rerun=None,
      first_attempt=None,
      first_attempt_jobs=(),
  ):
    self.run = make_run() if run is None else run
    self.jobs, self.logs, self.annotations, self.artifacts = jobs, logs or {}, annotations or {}, artifacts
    self.pr = {"state": "open", "head": {"sha": SHA}} if pr is None else pr
    self.ci_runs = [{"id": RUN_ID}] if ci_runs is None else ci_runs
    self.rerun = Reply(body={}) if rerun is None else rerun
    self.first_attempt = {"conclusion": "failure"} if first_attempt is None else first_attempt
    self.first_attempt_jobs = first_attempt_jobs
    self.calls: list[tuple[str, str, bool]] = []  # (method, endpoint, used --allow-escape-sequences)
    self.commands: list[list[str]] = []
    self.sleeps: list[float] = []
    monkeypatch.setattr(rerun_ci.subprocess, "run", self._run)
    monkeypatch.setattr(rerun_ci.time, "sleep", self.sleeps.append)

  def count(self, method="GET", contains=""):
    return sum(1 for call_method, endpoint, _ in self.calls if call_method == method and contains in endpoint)

  @property
  def posts(self) -> int:
    return self.count("POST")

  def _route(self, method: str, endpoint: str):
    """Return the reply spec of one REST endpoint."""
    path = endpoint.split("?", 1)[0]
    if method == "POST" and path.endswith("/rerun-failed-jobs"):
      return self.rerun
    if path.endswith(f"/runs/{RUN_ID}"):
      return self.run
    if path.endswith(f"/runs/{RUN_ID}/attempts/1"):
      return self.first_attempt
    if path.endswith("/attempts/1/jobs"):
      return [{"jobs": list(self.first_attempt_jobs)}]
    if path.endswith("/annotations"):
      annotations = self.annotations.get(int(path.split("/")[-2]), [])
      return annotations if isinstance(annotations, (Reply, Replies)) else [annotations]
    if "/pulls/" in path:
      return self.pr
    if "/workflows/" in path:
      return {"workflow_runs": self.ci_runs}
    if path.endswith(f"/runs/{RUN_ID}/jobs"):
      return self.jobs if isinstance(self.jobs, (Reply, Replies)) else [{"jobs": list(self.jobs)}]
    if path.endswith("/artifacts"):
      return [{"artifacts": list(self.artifacts)}]
    if path.endswith("/logs"):
      return self.logs[int(path.split("/")[-2])]
    raise KeyError(endpoint)

  def _run(self, command, **_kwargs):
    """Stand in for `subprocess.run` of one `gh api` command."""
    method = command[command.index("-X") + 1] if "-X" in command else "GET"
    used_escape_flag = "--allow-escape-sequences" in command
    endpoint = command[-1]
    self.commands.append(list(command))
    self.calls.append((method, endpoint, used_escape_flag))
    reply = _reply(self._route(method, endpoint))
    if reply.raises:
      raise reply.raises
    if reply.needs_escape_flag and not used_escape_flag:
      return subprocess.CompletedProcess(command, 1, b"", b"pass --allow-escape-sequences to output it anyway")
    body = reply.body if reply.body is not None or reply.returncode else {}
    stdout = body.encode() if isinstance(body, str) else json.dumps(body).encode()
    return subprocess.CompletedProcess(command, reply.returncode, stdout, reply.stderr.encode())


def evaluate(event="pull_request", pr_number=PR_NUMBER, **overrides):
  """Run `evaluate_and_rerun` in live mode (dry_run=False) without retry delays."""
  arguments = {
      "repo": REPO,
      "run_id": RUN_ID,
      "run_event": event,
      "head_sha": SHA,
      "pr_number": pr_number,
      "dry_run": False,
      "retry_delays": (0, 0),
  }
  return rerun_ci.evaluate_and_rerun(**(arguments | overrides))


def assert_skipped(github: FakeGitHub, expected_reason: str = "", **evaluate_kwargs):
  action, reason, exit_code = evaluate(**evaluate_kwargs)
  assert (action, exit_code, github.posts) == ("skipped", 0, 0), reason
  assert expected_reason in reason


# Drop detection.


@pytest.mark.parametrize(
    "job, log, annotations, artifacts",
    [
        pytest.param(TPU_SHARD_2, POD_DROP_LOG, [], [{"name": f"test-results-tpu-unit-1-{RUN_ID}"}], id="pod-drop"),
        pytest.param(
            CPU_SHARD_1,
            f"\x1b[31m{SHUTDOWN_LOG}\x1b[0m##[error]Process completed with exit code 143.\n",
            [],
            [],
            id="colored-shutdown-sigterm",
        ),
        pytest.param(
            PATHWAYS_UNIT,
            f"short test summary info prose\n{LOST_RUNNER_MESSAGE}\n##[error]Process completed with exit code 130.\n",
            [],
            [],
            id="lost-runner-in-log-sigint",
        ),
        pytest.param(
            PATHWAYS_UNIT,
            "Run pytest\ncollected 12 items\n",
            [{"annotation_level": "failure", "message": LOST_RUNNER_MESSAGE}],
            [],
            id="lost-runner-only-in-annotation",
        ),
        pytest.param(
            TPU_SHARD_2,
            Reply(returncode=1, stderr="HTTP 404"),
            [{"annotation_level": "failure", "message": LOST_RUNNER_MESSAGE}],
            [],
            id="lost-runner-annotation-and-no-log",
        ),
        pytest.param(
            TPU_SHARD_2,
            "Run pytest\n",
            [{"annotation_level": "failure", "message": "The runner has received a shutdown signal. This can happen..."}],
            [],
            id="shutdown-only-in-annotation",
        ),
        pytest.param(TPU_SHARD_2, Reply(body=SHUTDOWN_LOG, needs_escape_flag=True), [], [], id="log-with-escape-codes"),
    ],
)
def test_reruns_when_every_failed_job_dropped(monkeypatch, tmp_path, job, log, annotations, artifacts):
  passing = make_job(50, "Code Quality", conclusion="success")
  investigate = make_job(98, "Investigate failed build / investigate", group="GitHub Actions")
  github = FakeGitHub(
      monkeypatch,
      jobs=[passing, job, REQUIRED_GATE, investigate],
      logs={job["id"]: log},
      annotations={job["id"]: annotations},
      artifacts=artifacts,
  )
  summary = tmp_path / "summary.md"
  action, reason, exit_code = evaluate(summary_path=summary)
  assert (action, exit_code, github.posts) == ("rerun_triggered", 0, 1), reason
  assert "rerun_triggered" in summary.read_text(encoding="utf-8")


def test_annotation_only_drop_says_the_log_was_unavailable(monkeypatch, tmp_path):
  annotations = {1: [{"annotation_level": "failure", "message": LOST_RUNNER_MESSAGE}]}
  FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2], logs={1: Reply(returncode=1, stderr="HTTP 404")}, annotations=annotations)
  summary = tmp_path / "summary.md"
  evaluate(dry_run=True, summary_path=summary)
  text = summary.read_text(encoding="utf-8")
  assert "lost_communication" in text and "job log unavailable (HTTP 404), so only annotations were checked" in text


# Jobs whose output shows a test failure, or no drop.


@pytest.mark.parametrize(
    "log, annotations, expected_reason",
    [
        pytest.param(f"{SHUTDOWN_LOG}=== FAILURES ===\n", [], "pytest_failures_header", id="failures-header"),
        pytest.param(f"{SHUTDOWN_LOG}=== short test summary info ===\n", [], "pytest_short_summary", id="short-summary"),
        pytest.param(
            f"{SHUTDOWN_LOG}\x1b[31m1\x1b[0m \x1b[31mfailed\x1b[0m, 450 subtests passed in 12.3s\n",
            [],
            "pytest_failed_count",
            id="colored-failed-count",
        ),
        pytest.param(
            "tests/unit/foo_test.py::FooTest::test_bar FAILED                       [ 10%]\n" + SHUTDOWN_LOG,
            [],
            "pytest_result_line",
            id="verbose-failed-line-before-drop",
        ),
        pytest.param(
            "[gw1] [ 10%] FAILED tests/unit/foo_test.py::FooTest::test_bar\n" + SHUTDOWN_LOG,
            [],
            "pytest_result_line",
            id="xdist-failed-line-before-drop",
        ),
        pytest.param(
            "tests/unit/foo_test.py::test_baz ERROR                                  [ 11%]\n" + SHUTDOWN_LOG,
            [],
            "pytest_result_line",
            id="verbose-error-line-before-drop",
        ),
        pytest.param(
            f"{SHUTDOWN_LOG}##[error]Process completed with exit code 1.\n", [], "nonzero_exit_code", id="exit-code-1"
        ),
        pytest.param(
            f"{SHUTDOWN_LOG}##[error]Process completed with exit code 137.\n", [], "nonzero_exit_code", id="exit-code-137"
        ),
        pytest.param(
            SHUTDOWN_LOG,
            [{"annotation_level": "failure", "message": "Process completed with exit code 1."}],
            "nonzero_exit_code",
            id="exit-code-1-annotation",
        ),
        pytest.param("", [], "no runner/pod drop signature", id="empty-log"),
        pytest.param("cancelled manually\n", [], "no runner/pod drop signature", id="no-drop-signature"),
        pytest.param(Reply(returncode=1, stderr="HTTP 404"), [], "job log unavailable (HTTP 404)", id="log-404"),
        pytest.param(Reply(raises=subprocess.TimeoutExpired("gh", 60)), [], "job log unavailable", id="log-timeout"),
    ],
)
def test_skips_when_job_output_is_not_a_pure_drop(monkeypatch, log, annotations, expected_reason):
  github = FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2], logs={1: log}, annotations={1: annotations})
  assert_skipped(github, expected_reason)


def test_unreadable_annotations_fall_back_to_the_log(monkeypatch):
  annotations = {1: Reply(returncode=1, stderr="HTTP 403")}
  FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2], logs={1: SHUTDOWN_LOG}, annotations=annotations)
  assert evaluate()[0] == "rerun_triggered"


# Jobs that block the rerun before any log is read.


@pytest.mark.parametrize(
    "job, expected_reason",
    [
        pytest.param(
            make_job(1, "Code Quality", group="GitHub Actions", labels=["ubuntu-latest"]),
            "not a self-hosted test runner",
            id="github-hosted",
        ),
        pytest.param(
            make_job(1, "Build MaxText Package / Build Wheel", runner="ai-hypercomputer-n4-16-buildkit-1"),
            "not a self-hosted test runner",
            id="buildkit-runner",
        ),
        pytest.param(
            make_job(1, "Build", labels=["linux-x86-n4-16-buildkit"]),
            "not a self-hosted test runner",
            id="buildkit-label",
        ),
        pytest.param(
            make_job(1, "Investigate failed build", group="GitHub Actions"),
            "not a self-hosted test runner",
            id="investigate-caller",
        ),
        pytest.param(make_job(1, "TPU / unit", "startup_failure"), "ineligible conclusion", id="startup-failure"),
        pytest.param(make_job(1, "TPU / unit", "action_required"), "ineligible conclusion", id="action-required"),
        pytest.param(make_job(1, "TPU / unit", "stale"), "ineligible conclusion", id="stale"),
        pytest.param(make_job(1, "TPU / unit", None), "ineligible conclusion", id="no-conclusion"),
    ],
)
def test_skips_without_reading_logs_for_ineligible_jobs(monkeypatch, job, expected_reason):
  github = FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2, job], logs={1: SHUTDOWN_LOG})
  assert_skipped(github, expected_reason)
  assert github.count(contains="/logs") == 0


def test_skips_when_the_dropped_shard_uploaded_its_test_results(monkeypatch):
  github = FakeGitHub(
      monkeypatch, jobs=[TPU_SHARD_2], logs={1: SHUTDOWN_LOG}, artifacts=[{"name": f"test-results-tpu-unit-2-{RUN_ID}"}]
  )
  assert_skipped(github, "test results were uploaded")


def test_stops_reading_logs_after_the_first_blocking_job(monkeypatch):
  second = make_job(4, "TPU / Execute Tests (3) / tpu-unit")
  github = FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2, second], logs={1: "=== FAILURES ===\n", 4: SHUTDOWN_LOG})
  action, reason, _ = evaluate()
  assert action == "skipped" and "pytest_failures_header" in reason
  assert (github.count(contains="/jobs/1/logs"), github.count(contains="/jobs/4/logs")) == (1, 0)


def test_skips_when_logs_cannot_be_read_within_the_time_budget(monkeypatch):
  github = FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2], logs={1: SHUTDOWN_LOG})
  assert_skipped(github, "not checked within 0 s", time_budget_seconds=0)
  assert github.count(contains="/logs") == 0


def test_reads_annotations_only_when_the_log_shows_no_test_failure(monkeypatch):
  github = FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2], logs={1: f"{SHUTDOWN_LOG}=== FAILURES ===\n"})
  assert_skipped(github, "pytest_failures_header")
  assert github.count(contains="/annotations") == 0


@pytest.mark.parametrize(
    "ignored_job",
    [
        pytest.param(REQUIRED_GATE, id="required-gate"),
        pytest.param(make_job(8, "All Notebooks Passed", group="GitHub Actions"), id="notebook-gate"),
        pytest.param(make_job(8, "Notify failed build", group="GitHub Actions"), id="notify"),
        pytest.param(make_job(8, "Track Test Performance / Track Test Duration", group="GitHub Actions"), id="track"),
        pytest.param(make_job(8, "Publish Slow Test Report", group="GitHub Actions"), id="slow-test-report"),
        pytest.param(make_job(8, "Investigate failed build / investigate", group="GitHub Actions"), id="investigate"),
    ],
)
def test_ignores_jobs_that_only_follow_other_jobs(monkeypatch, ignored_job):
  github = FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2, ignored_job], logs={1: SHUTDOWN_LOG})
  assert (evaluate()[0], github.posts) == ("rerun_triggered", 1)
  github = FakeGitHub(monkeypatch, jobs=[ignored_job])
  assert_skipped(github, "no failed jobs apart from ignored ones")


@pytest.mark.parametrize(
    "artifact, blocks",
    [
        pytest.param({"expired": True, "created_at": "2026-12-04T02:01:00Z"}, False, id="expired"),
        pytest.param({"expired": False, "created_at": "2026-12-04T01:30:00Z"}, False, id="from-earlier-attempt"),
        pytest.param({"expired": False}, False, id="no-created-at"),
        pytest.param({"expired": False, "created_at": "2026-12-04T02:00:00Z"}, True, id="from-this-attempt"),
    ],
)
def test_only_current_test_artifacts_block_the_rerun(monkeypatch, artifact, blocks):
  job = make_job(1, "TPU / Execute Tests (2) / tpu-unit", started_at="2026-12-04T02:00:00Z")
  artifact = {"name": f"test-results-tpu-unit-2-{RUN_ID}"} | artifact
  github = FakeGitHub(monkeypatch, jobs=[job], logs={1: SHUTDOWN_LOG}, artifacts=[artifact])
  assert (evaluate()[0], github.posts) == (("skipped", 0) if blocks else ("rerun_triggered", 1))


# Run eligibility.


@pytest.mark.parametrize(
    "run_overrides",
    [
        pytest.param({"head_repository": {"full_name": "fork/maxtext"}}, id="fork"),
        pytest.param({"head_repository": None}, id="no-head-repository"),
        pytest.param({"path": None}, id="no-path"),
        pytest.param({"path": ".github/workflows/other.yml"}, id="other-workflow"),
        pytest.param({"status": "in_progress"}, id="in-progress"),
        pytest.param({"conclusion": "cancelled"}, id="cancelled"),
        pytest.param({"head_sha": OTHER_SHA}, id="sha-mismatch"),
        pytest.param({"run_attempt": 3}, id="attempt-3"),
        pytest.param({"event": "workflow_dispatch"}, id="dispatch-event"),
    ],
)
def test_skips_ineligible_runs(monkeypatch, run_overrides):
  github = FakeGitHub(monkeypatch, run=make_run(**run_overrides), jobs=[TPU_SHARD_2], logs={1: SHUTDOWN_LOG})
  assert_skipped(github)


def test_skips_attempt_2_of_a_scheduled_run(monkeypatch):
  github = FakeGitHub(monkeypatch, run=make_run(event="schedule", run_attempt=2), jobs=[TPU_SHARD_2])
  assert_skipped(github, "run_attempt=2", event="schedule", pr_number=None)


@pytest.mark.parametrize(
    "pr",
    [
        pytest.param({"state": "closed", "head": {"sha": SHA}}, id="closed"),
        pytest.param({"state": "open", "head": {"sha": OTHER_SHA}}, id="new-commits"),
    ],
)
def test_skips_when_the_pr_moved_on(monkeypatch, pr):
  github = FakeGitHub(monkeypatch, pr=pr, jobs=[TPU_SHARD_2], logs={1: SHUTDOWN_LOG})
  assert_skipped(github, "closed or head SHA moved")


@pytest.mark.parametrize("event, pr_number", [("pull_request", PR_NUMBER), ("schedule", None)])
def test_skips_when_a_newer_ci_run_exists(monkeypatch, event, pr_number):
  github = FakeGitHub(
      monkeypatch,
      run=make_run(event=event),
      ci_runs=[{"id": RUN_ID}, {"id": RUN_ID + 1}],
      jobs=[TPU_SHARD_2],
      logs={1: SHUTDOWN_LOG},
  )
  assert_skipped(github, "newer ci_pipeline.yml run", event=event, pr_number=pr_number)


CPU_PRETRAIN_PASSED = make_job(20, "CPU Pretrain Tests / cpu-unit", conclusion="success", group="ml-central1-general-b")


@pytest.mark.parametrize(
    "first_attempt_conclusion, first_attempt_jobs, expected_reason",
    [
        pytest.param("failure", [REQUIRED_GATE, CPU_PRETRAIN_PASSED], None, id="heavy-test-gate"),
        pytest.param(
            "cancelled",
            [REQUIRED_GATE, make_job(21, "CPU Pretrain Tests / cpu-unit", "cancelled")],
            None,
            id="cancelled-by-label-trigger",
        ),
        pytest.param(
            "failure",
            [REQUIRED_GATE, make_job(21, "TPU / Execute Tests (2) / tpu-unit", "cancelled")],
            "ended 'cancelled', so attempt 2 is already a rerun",
            id="attempt-1-dropped",
        ),
        pytest.param(
            "failure", [REQUIRED_GATE, make_job(21, "CPU / unit", "timed_out")], "has a failed job", id="timed-out"
        ),
        pytest.param(
            "failure", [REQUIRED_GATE, make_job(21, "CPU / unit", "startup_failure")], "has a failed job", id="startup"
        ),
        pytest.param("failure", [], "attempt 1 has no jobs", id="no-jobs"),
    ],
)
def test_attempt_2_is_rerun_only_after_a_clean_first_attempt(
    monkeypatch, first_attempt_conclusion, first_attempt_jobs, expected_reason
):
  github = FakeGitHub(
      monkeypatch,
      run=make_run(run_attempt=2),
      first_attempt={"conclusion": first_attempt_conclusion},
      first_attempt_jobs=first_attempt_jobs,
      jobs=[TPU_SHARD_2],
      logs={1: SHUTDOWN_LOG},
  )
  if expected_reason is None:
    assert (evaluate()[0], github.posts) == ("rerun_triggered", 1)
  else:
    assert_skipped(github, expected_reason)


# Live mode, dry-run mode, and the rerun request.


@pytest.mark.parametrize(
    "pr_on_recheck",
    [
        pytest.param({"state": "closed", "head": {"sha": SHA}}, id="closed"),
        pytest.param({"state": "open", "head": {"sha": OTHER_SHA}}, id="new-commits"),
    ],
)
def test_rechecks_the_pr_right_before_rerunning(monkeypatch, pr_on_recheck):
  open_pr = {"state": "open", "head": {"sha": SHA}}
  github = FakeGitHub(monkeypatch, pr=Replies(open_pr, pr_on_recheck), jobs=[TPU_SHARD_2], logs={1: SHUTDOWN_LOG})
  assert_skipped(github, "closed or head SHA moved")
  assert github.count(contains="/pulls/") == 2


def test_dry_run_never_rechecks_the_pr_or_reruns(monkeypatch):
  closed_pr = {"state": "closed", "head": {"sha": SHA}}
  open_pr = {"state": "open", "head": {"sha": SHA}}
  github = FakeGitHub(monkeypatch, pr=Replies(open_pr, closed_pr), jobs=[TPU_SHARD_2], logs={1: SHUTDOWN_LOG})
  action, _, exit_code = evaluate(dry_run=True)
  assert (action, exit_code, github.count(contains="/pulls/"), github.posts) == ("dry_run_would_rerun", 0, 1, 0)


@pytest.mark.parametrize(
    "rerun_reply, expected_action, expected_exit_code, expected_posts",
    [
        pytest.param(Replies(Reply(returncode=1, stderr="HTTP 500"), {}), "rerun_triggered", 0, 2, id="retried-500"),
        pytest.param(Reply(returncode=1, stderr="HTTP 500"), "rerun_failed", 1, 3, id="persistent-500"),
        pytest.param(Reply(returncode=1, stderr="HTTP 403"), "rerun_rejected", 1, 1, id="no-permission"),
        pytest.param(Reply(returncode=1, stderr="HTTP 422"), "rerun_rejected", 0, 1, id="refused-by-github"),
    ],
)
def test_rerun_request_outcomes(monkeypatch, rerun_reply, expected_action, expected_exit_code, expected_posts):
  github = FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2], logs={1: SHUTDOWN_LOG}, rerun=rerun_reply)
  action, _, exit_code = evaluate()
  assert (action, exit_code, github.posts) == (expected_action, expected_exit_code, expected_posts)


# `gh_api`.


@pytest.mark.parametrize(
    "run_replies, expected_sleeps",
    [
        pytest.param([Reply(returncode=1, stderr="body: HTTP 200 ok\ngh: HTTP 502 Bad Gateway")], [5], id="502"),
        pytest.param([Reply(returncode=1, stderr="HTTP 429")] * 2, [5, 15], id="429-twice"),
    ],
)
def test_gh_api_retries_rate_limits_and_server_errors(monkeypatch, run_replies, expected_sleeps):
  github = FakeGitHub(monkeypatch, run=Replies(*run_replies, make_run()))
  assert rerun_ci.gh_api(f"repos/{REPO}/actions/runs/{RUN_ID}")["id"] == RUN_ID
  assert github.sleeps == expected_sleeps


@pytest.mark.parametrize(
    "bad_reply, expected_status",
    [
        pytest.param(Reply(returncode=1, stderr="HTTP 404"), 404, id="404"),
        pytest.param(Reply(raises=subprocess.TimeoutExpired("gh", 60)), None, id="timeout"),
        pytest.param(Reply(body="{bad"), None, id="invalid-json"),
        pytest.param(Reply(body="null"), None, id="not-an-object"),
    ],
)
def test_gh_api_fails_fast_on_other_errors(monkeypatch, bad_reply, expected_status):
  github = FakeGitHub(monkeypatch, run=bad_reply)
  with pytest.raises(rerun_ci.ApiError) as error:
    rerun_ci.gh_api(f"repos/{REPO}/actions/runs/{RUN_ID}")
  assert (error.value.status_code, github.count(contains=f"/runs/{RUN_ID}"), github.sleeps) == (expected_status, 1, [])


def test_gh_api_retries_a_job_log_that_is_not_ready_yet(monkeypatch):
  github = FakeGitHub(monkeypatch, logs={1: Replies(Reply(returncode=1, stderr="HTTP 404"), SHUTDOWN_LOG)})
  assert rerun_ci.gh_api(f"repos/{REPO}/actions/jobs/1/logs?tail=1", text=True, retry_delays=(5,)) == SHUTDOWN_LOG
  assert github.sleeps == [3]


def test_gh_api_paginates_with_the_escape_sequence_fallback(monkeypatch):
  pages = [{"jobs": [TPU_SHARD_2]}, {"jobs": [REQUIRED_GATE]}]
  github = FakeGitHub(monkeypatch, jobs=Reply(body=pages, needs_escape_flag=True))
  jobs = rerun_ci.gh_api(f"repos/{REPO}/actions/runs/{RUN_ID}/jobs?filter=latest&per_page=100", paginate_key="jobs")
  assert jobs == [TPU_SHARD_2, REQUIRED_GATE] and len(github.commands) == 2
  assert {"--allow-escape-sequences", "--paginate", "--slurp"} <= set(github.commands[1])


def test_gh_api_concatenates_pages_of_array_responses(monkeypatch):
  FakeGitHub(monkeypatch, annotations={1: [{"message": "a"}, {"message": "b"}]})
  annotations = rerun_ci.gh_api(f"repos/{REPO}/check-runs/1/annotations?per_page=100", list_response=True)
  assert annotations == [{"message": "a"}, {"message": "b"}]


def test_gh_api_never_uses_the_escape_fallback_for_writes(monkeypatch):
  github = FakeGitHub(monkeypatch, run=Reply(returncode=1, stderr="HTTP 404 pass --allow-escape-sequences"))
  with pytest.raises(rerun_ci.ApiError) as error:
    rerun_ci.gh_api(f"repos/{REPO}/actions/runs/{RUN_ID}", method="DELETE")
  assert (error.value.status_code, len(github.commands), github.commands[0][:4]) == (
      404,
      1,
      ["gh", "api", "-X", "DELETE"],
  )


def test_gh_api_rejects_a_non_object_page(monkeypatch):
  FakeGitHub(monkeypatch, jobs=Reply(body=[None]))
  with pytest.raises(rerun_ci.ApiError):
    rerun_ci.gh_api(f"repos/{REPO}/actions/runs/{RUN_ID}/jobs?per_page=100", paginate_key="jobs", retry_delays=())


# Command line and workflow.

CLI_PUSH_ENV = {"GITHUB_REPOSITORY": REPO, "RUN_ID": str(RUN_ID), "RUN_EVENT": "pull_request", "HEAD_SHA": SHA}
CLI_MANUAL_ENV = {"GITHUB_REPOSITORY": REPO, "TRIGGER_EVENT": "workflow_dispatch", "RUN_ID": str(RUN_ID)}


@pytest.mark.parametrize(
    "trigger_env", [pytest.param(CLI_PUSH_ENV, id="workflow-run"), pytest.param(CLI_MANUAL_ENV, id="manual")]
)
@pytest.mark.parametrize(
    "dry_run, expected_action, expected_posts",
    [
        pytest.param(None, "dry_run_would_rerun", 0, id="default"),
        pytest.param("true", "dry_run_would_rerun", 0, id="dry-run"),
        pytest.param("false", "rerun_triggered", 1, id="live"),
    ],
)
def test_cli_defaults_to_dry_run(monkeypatch, tmp_path, capsys, trigger_env, dry_run, expected_action, expected_posts):
  github = FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2], logs={1: POD_DROP_LOG})
  summary = tmp_path / "summary.md"
  env = trigger_env | {"GITHUB_STEP_SUMMARY": str(summary)} | ({"DRY_RUN": dry_run} if dry_run else {})
  with mock.patch.dict(rerun_ci.os.environ, env, clear=True):
    assert rerun_ci.main() == 0
  summary_text = summary.read_text("utf-8")
  assert github.posts == expected_posts
  assert expected_action in capsys.readouterr().out and expected_action in summary_text
  assert "pod_response_ended" in summary_text


def test_evaluate_and_rerun_defaults_to_dry_run(monkeypatch):
  github = FakeGitHub(monkeypatch, jobs=[TPU_SHARD_2], logs={1: POD_DROP_LOG})
  result = rerun_ci.evaluate_and_rerun(repo=REPO, run_id=RUN_ID, run_event="pull_request", head_sha=SHA, pr_number=42)
  assert (result[0], result[2], github.posts) == ("dry_run_would_rerun", 0, 0)


@pytest.mark.parametrize(
    "bad_env",
    [{"GITHUB_REPOSITORY": "../bad"}, {"GITHUB_REPOSITORY": "a/.."}, {"RUN_ID": "0"}, {"DRY_RUN": "maybe"}],
)
def test_cli_rejects_invalid_inputs(bad_env):
  with mock.patch.dict(rerun_ci.os.environ, CLI_PUSH_ENV | bad_env, clear=True):
    assert rerun_ci.main() == 1


@pytest.mark.parametrize(
    "run_reply",
    [
        pytest.param(Reply(returncode=1, stderr="HTTP 500"), id="500"),
        pytest.param(Reply(raises=subprocess.TimeoutExpired("gh", 60)), id="timeout"),
    ],
)
def test_cli_reports_api_errors(monkeypatch, capsys, run_reply):
  FakeGitHub(monkeypatch, run=run_reply)
  with mock.patch.dict(rerun_ci.os.environ, CLI_PUSH_ENV, clear=True):
    assert rerun_ci.main() == 1
  assert "::error::GitHub API error:" in capsys.readouterr().err


def test_workflow_stays_read_only_in_dry_run_mode():
  workflow = (_ROOT / ".github/workflows/rerun_ci_on_infra_failure.yml").read_text("utf-8")
  code = "\n".join(line.split("#", 1)[0] for line in workflow.splitlines())
  assert "actions: read" in code and "checks: read" in code
  assert ": write" not in code and "write-all" not in code
  assert "DRY_RUN: 'true'" in code and "DRY_RUN: 'false'" not in code
  # The kill switch must cover manual runs too, so it is checked before the event-specific conditions.
  assert code.index("vars.DISABLE_RERUN_CI_ON_INFRA_FAILURE != 'true'") < code.index(
      "github.event_name == 'workflow_dispatch'"
  )
