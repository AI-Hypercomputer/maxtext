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

"""Unit tests for `.github/scripts/ci_infra_retry.py`."""

import importlib.util
import json
import pathlib
import subprocess
from unittest import mock

_SPEC = importlib.util.spec_from_file_location(
    "ci_infra_retry", pathlib.Path(__file__).resolve().parents[2] / ".github" / "scripts" / "ci_infra_retry.py"
)
ci_retry = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci_retry)

_REPO, _SHA, _SHA2, _RUN = "AI-Hypercomputer/maxtext", "a" * 40, "b" * 40, 123456
_SHUT = "2026-11-23T18:14Z ##[error]The runner has received a shutdown signal.\n"
_POD = (
    '##[error]Status(StatusCode="Unavailable", Detail="Error reading next message. ResponseEnded")\n'
    "##[warning]Failed to upload event payload to workflow pod: "
    'Status(StatusCode="Unavailable", Detail="Connection refused")\n'
)


def _run(**kw):
  """Build a mock workflow run payload."""
  ev, repo = kw.get("event", "pull_request"), kw.get("repo", _REPO)
  r = {"id": _RUN, "path": ".github/workflows/ci_pipeline.yml", "status": "completed", "conclusion": "failure"}
  r |= {"run_attempt": kw.get("attempt", 1), "event": ev, "head_sha": kw.get("sha", _SHA)}
  hr = None if repo is None else {"full_name": repo}
  r |= {"head_repository": hr, "pull_requests": [{"number": 42}] if ev == "pull_request" else []}
  return r | {k: kw[k] for k in ("path", "status", "conclusion") if k in kw}


def _job(jid, name, conclusion="failure", group="ml-actions-platform", runner="ai-hypercomputer-ct6e-1", labels=()):
  d = {"id": jid, "name": name, "conclusion": conclusion, "runner_group_name": group, "runner_name": runner}
  return {**d, "labels": list(labels)}


def _setup(monkeypatch, jobs=(), logs=(), arts=(), run_obj=None, pr_obj=None, wf_runs=None, rerun=None, att1=None):
  """Patch `subprocess.run` to serve stateful GitHub REST API responses."""
  calls, logs_map, rerun_q = [], dict(logs), list(rerun or [{"body": {}}])

  def route(method, ep):
    """Route mocked GitHub REST endpoint."""
    if method == "POST" and ep.endswith("/rerun-failed-jobs"):
      return rerun_q.pop(0) if len(rerun_q) > 1 else rerun_q[0]
    if ep.endswith(f"/runs/{_RUN}"):
      return (
          run_obj
          if isinstance(run_obj, dict) and ("rc" in run_obj or "raise" in run_obj)
          else {"body": run_obj or _run()}
      )
    if "/pulls/" in ep:
      return {"body": pr_obj or {"state": "open", "head": {"sha": _SHA}}}
    if "/workflows/" in ep:
      return {"body": {"workflow_runs": [{"id": _RUN}] if wf_runs is None else wf_runs}}
    if "/attempts/1/jobs" in ep:
      return {"body": [{"jobs": att1 or []}]}
    if "/jobs?" in ep:
      return {"body": jobs if (jobs and isinstance(jobs[0], dict) and "jobs" in jobs[0]) else [{"jobs": list(jobs)}]}
    if "/artifacts?" in ep:
      return {"body": [{"artifacts": list(arts)}]}
    if ep.endswith("/logs"):
      val = logs_map[int(ep.split("/")[-2])]
      return val if isinstance(val, dict) else {"body": val}
    raise KeyError(ep)

  def fake_run(cmd, **_kw):
    method, esc, ep = (cmd[cmd.index("-X") + 1] if "-X" in cmd else "GET"), "--allow-escape-sequences" in cmd, cmd[-1]
    calls.append((method, ep, esc))
    s = route(method, ep)
    if exc := s.get("raise"):
      raise exc
    if s.get("require_esc") and not esc:
      return subprocess.CompletedProcess(cmd, 1, b"", b"pass --allow-escape-sequences to output it anyway")
    b = s.get("body", {})
    raw = b.encode() if isinstance(b, str) else json.dumps(b).encode()
    return subprocess.CompletedProcess(cmd, s.get("rc", 0), raw, s.get("stderr", "").encode())

  monkeypatch.setattr(ci_retry.subprocess, "run", fake_run)
  return calls


def _eval(ev="pull_request", pr=42, summary=None):
  return ci_retry.evaluate_and_rerun(
      repo=_REPO, run_id=_RUN, run_event=ev, head_sha=_SHA, pr_number=pr, summary_path=summary, retry_delays=(0, 0)
  )


def _assert_skip(monkeypatch, ev="pull_request", pr=42, **kw):
  calls = _setup(monkeypatch, **kw)
  assert (_eval(ev=ev, pr=pr)[0], sum(c[0] == "POST" for c in calls)) == ("skipped", 0), kw


_CPU_N2 = _job(
    2,
    "CPU / Execute Tests (1) / cpu-integration",
    group="ml-central1-general-b",
    runner="linux-x86-n2-32-x",
    labels=("linux-x86-n2-32",),
)
_TPU_U2 = _job(1, "TPU / Execute Tests (2) / tpu-unit")
_PW_U1 = _job(3, "TPU Pathways (1) / tpu-pathways-unit")
_GATE = _job(9, "All Required Tests Passed", group="GitHub Actions")


def test_reruns_on_verified_infra_drops(monkeypatch, tmp_path):
  lost = "The self-hosted runner lost communication with the server.\n##[error]Process completed with exit code 130.\n"
  drops = [
      (_TPU_U2, _POD, {"arts": [{"name": f"test-results-tpu-unit-1-{_RUN}"}]}),
      (_CPU_N2, f"\x1b[31m{_SHUT}\x1b[0m##[error]Process completed with exit code 143.\n", {}),
      (_PW_U1, f"short test summary info prose\n{lost}", {}),
      (_TPU_U2, {"body": _SHUT, "require_esc": True}, {"run_obj": _run(attempt=2), "att1": [_GATE]}),
  ]
  for i, (job, log, extra) in enumerate(drops):
    j_ok, j_inv = _job(50, "ok", conclusion="success"), _job(98, "Custom / investigate", group="GitHub Actions")
    calls = _setup(monkeypatch, [{"jobs": [j_ok]}, {"jobs": [job, _GATE, j_inv]}], {job["id"]: log}, **extra)
    assert (_eval(summary=tmp_path / f"s{i}.md")[:3:2], sum(c[0] == "POST" for c in calls)) == (("rerun_triggered", 0), 1)
    assert "rerun_triggered" in (tmp_path / f"s{i}.md").read_text(encoding="utf-8")
    if isinstance(log, dict) and log.get("require_esc"):
      assert ("GET", f"repos/{_REPO}/actions/jobs/{job['id']}/logs", True) in calls


def test_blocks_ineligible_stale_and_rerun_errors(monkeypatch):
  for rk in ({"repo": "fork/maxtext"}, {"repo": None}, {"path": None}, {"path": ""}, {"path": "x.yml"}):
    _assert_skip(monkeypatch, run_obj=_run(**rk))
  for rk in ({"status": "in_progress"}, {"conclusion": "cancelled"}, {"sha": _SHA2}, {"attempt": 3}):
    _assert_skip(monkeypatch, run_obj=_run(**rk))
  for rk in ({"event": "workflow_dispatch"}, {"attempt": 2, "event": "schedule"}):
    _assert_skip(monkeypatch, ev="schedule" if rk.get("event") == "schedule" else "pull_request", run_obj=_run(**rk))
  for kw in ({"run_obj": _run(attempt=2), "att1": [_TPU_U2]}, {"run_obj": _run(attempt=2), "att1": []}):
    _assert_skip(monkeypatch, **kw)
  _assert_skip(monkeypatch, pr_obj={"state": "closed", "head": {"sha": _SHA}})
  _assert_skip(monkeypatch, pr_obj={"state": "open", "head": {"sha": _SHA2}})
  r2 = [{"id": _RUN}, {"id": _RUN + 1}]
  _assert_skip(monkeypatch, wf_runs=r2)
  _assert_skip(monkeypatch, ev="schedule", pr=None, run_obj=_run(event="schedule"), wf_runs=r2)
  c5 = _setup(monkeypatch, [_TPU_U2], {1: _SHUT}, rerun=[{"rc": 1, "stderr": "HTTP 502"}, {"body": {}}])
  assert (_eval()[0], sum(c[0] == "POST" for c in c5)) == ("rerun_triggered", 2)
  c4 = _setup(monkeypatch, [_TPU_U2], {1: _SHUT}, rerun=[{"rc": 1, "stderr": "HTTP 422"}])
  assert (_eval()[:3:2], sum(c[0] == "POST" for c in c4)) == (("rerun_rejected", 0), 1)


def test_blocks_non_infra_leaf_jobs(monkeypatch):
  buildkit = _job(1, "Build", runner="ai-hypercomputer-n4-16-buildkit-1", labels=("linux-x86-n4-16-buildkit",))
  hosted = _job(1, "Code Quality", group="GitHub Actions", labels=("ubuntu-latest",))
  for kw in ({"jobs": [_GATE]}, {"jobs": [hosted], "logs": {1: _SHUT}}, {"jobs": [buildkit], "logs": {1: _SHUT}}):
    _assert_skip(monkeypatch, **kw)
  _assert_skip(monkeypatch, jobs=[_TPU_U2], logs={1: _SHUT}, arts=[{"name": f"test-results-tpu-unit-2-{_RUN}"}])
  _assert_skip(monkeypatch, jobs=[_TPU_U2, _job(2, "tpu-integration")], logs={1: _SHUT, 2: "=== FAILURES ===\n"})
  for log in (
      {"rc": 1, "stderr": "HTTP 404"},
      {"raise": subprocess.TimeoutExpired("gh", 60)},
      "",
      "=== FAILURES ===\n",
      "=== short test summary info ===\n",
  ):
    _assert_skip(monkeypatch, jobs=[_TPU_U2], logs={1: log if (isinstance(log, dict) or not log) else f"{_SHUT}{log}"})
  for log in ("##[error]Process completed with exit code 1.\n", "##[error]Process completed with exit code 137.\n"):
    _assert_skip(monkeypatch, jobs=[_TPU_U2], logs={1: f"{_SHUT}{log}"})
  fail_log = f"{_SHUT}\x1b[31m1\x1b[0m \x1b[31mfailed\x1b[0m, 450 subtests passed in 12.3s\n"
  _assert_skip(monkeypatch, jobs=[_TPU_U2], logs={1: fail_log})


def test_cli_workflow_dispatch_dry_run_and_validation(monkeypatch, tmp_path, capsys):
  for dry_val, expected_posts in ((None, 0), ("true", 0), ("false", 1)):
    calls = _setup(monkeypatch, [_TPU_U2], {1: _POD})
    env = {"GITHUB_REPOSITORY": _REPO, "TRIGGER_EVENT": "workflow_dispatch", "RUN_ID": str(_RUN)}
    env["GITHUB_STEP_SUMMARY"] = str(tmp_path / "s.md")
    if dry_val is not None:
      env["DRY_RUN"] = dry_val
    with mock.patch.dict(ci_retry.os.environ, env, clear=True):
      assert ci_retry.main() == 0
    assert sum(c[0] == "POST" for c in calls) == expected_posts
  base = {"GITHUB_REPOSITORY": _REPO, "RUN_ID": str(_RUN), "RUN_EVENT": "pull_request", "HEAD_SHA": _SHA}
  for bad in ({"GITHUB_REPOSITORY": "../bad"}, {"GITHUB_REPOSITORY": "a/.."}, {"RUN_ID": "0"}, {"DRY_RUN": "maybe"}):
    with mock.patch.dict(ci_retry.os.environ, {**base, **bad}, clear=True):
      assert ci_retry.main() == 1
  for obj in ({"rc": 1, "stderr": "HTTP 500"}, {"raise": subprocess.TimeoutExpired("gh", 60)}):
    _setup(monkeypatch, run_obj=obj)
    with mock.patch.dict(ci_retry.os.environ, base, clear=True):
      assert ci_retry.main() == 1
    assert "::error::GitHub API error:" in capsys.readouterr().err
