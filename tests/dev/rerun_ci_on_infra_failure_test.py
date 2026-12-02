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

"""Unit tests for `.github/scripts/rerun_ci_on_infra_failure.py`."""

import importlib.util
import json
import pathlib
import subprocess
from unittest import mock

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "rerun_ci_on_infra_failure", _ROOT / ".github" / "scripts" / "rerun_ci_on_infra_failure.py"
)
rerun_ci = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rerun_ci)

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


def _job(jid, name, conclusion="failure", group="ml-actions-platform", runner="ai-hypercomputer-ct6e-1", labels=(), **kw):
  d = {"id": jid, "name": name, "conclusion": conclusion, "runner_group_name": group, "runner_name": runner}
  return {**d, "labels": list(labels), **kw}


def _resp(val):
  if isinstance(val, list):
    val = val.pop(0) if len(val) > 1 else val[0]
  return val if isinstance(val, dict) and any(k in val for k in ("rc", "raise", "body", "require_esc")) else {"body": val}


def _setup(monkeypatch, jobs=(), logs=(), arts=(), run_obj=None, pr_obj=None, wf_runs=None, rerun=None, att1=None, **kw):
  """Patch `subprocess.run` and `time.sleep` to serve stateful GitHub API responses."""
  sleeps, cmds = kw.get("sleeps"), kw.get("cmds")
  calls, logs_map = [], {k: (list(v) if isinstance(v, list) else v) for k, v in dict(logs).items()}
  run_q = list(run_obj) if isinstance(run_obj, list) else (run_obj or _run())
  pr_q = list(pr_obj) if isinstance(pr_obj, list) else (pr_obj or {"state": "open", "head": {"sha": _SHA}})
  rerun_q = list(rerun or [{"body": {}}])

  def route(method, ep):
    """Route mocked GitHub REST endpoint."""
    if method == "POST" and ep.endswith("/rerun-failed-jobs"):
      return _resp(rerun_q)
    if ep.endswith(f"/runs/{_RUN}"):
      return _resp(run_q)
    if "/pulls/" in ep:
      return _resp(pr_q)
    if "/workflows/" in ep:
      return {"body": {"workflow_runs": [{"id": _RUN}] if wf_runs is None else wf_runs}}
    if "/attempts/1/jobs" in ep:
      return {"body": [{"jobs": att1 or []}]}
    if "/jobs?" in ep:
      if isinstance(jobs, dict):
        return _resp(jobs)
      return {"body": jobs if (jobs and isinstance(jobs[0], dict) and "jobs" in jobs[0]) else [{"jobs": list(jobs)}]}
    if "/artifacts?" in ep:
      return {"body": [{"artifacts": list(arts)}]}
    if (ep_p := ep.split("?", 1)[0]).endswith("/logs"):
      return _resp(logs_map[int(ep_p.split("/")[-2])])
    raise KeyError(ep)

  def fake_run(cmd, **_kw):
    """Simulate `gh api` subprocess execution."""
    method, esc, ep = (cmd[cmd.index("-X") + 1] if "-X" in cmd else "GET"), "--allow-escape-sequences" in cmd, cmd[-1]
    if cmds is not None:
      cmds.append(list(cmd))
    calls.append((method, ep, esc))
    s = route(method, ep)
    if exc := s.get("raise"):
      raise exc
    if s.get("require_esc") and not esc:
      return subprocess.CompletedProcess(cmd, 1, b"", b"pass --allow-escape-sequences to output it anyway")
    b = s.get("body", {})
    raw = b.encode() if isinstance(b, str) else json.dumps(b).encode()
    return subprocess.CompletedProcess(cmd, s.get("rc", 0), raw, s.get("stderr", "").encode())

  monkeypatch.setattr(rerun_ci.subprocess, "run", fake_run)
  monkeypatch.setattr(rerun_ci.time, "sleep", sleeps.append if sleeps is not None else lambda _s: None)
  return calls


def _eval(ev="pull_request", pr=42, summary=None, **kw):
  args = {"repo": _REPO, "run_id": _RUN, "run_event": ev, "head_sha": _SHA, "pr_number": pr, "summary_path": summary}
  return rerun_ci.evaluate_and_rerun(**(args | {"dry_run": False, "retry_delays": (0, 0)} | kw))


def _assert_skip(monkeypatch, ev="pull_request", pr=42, **kw):
  calls = _setup(monkeypatch, **kw)
  assert (_eval(ev=ev, pr=pr)[0], sum(c[0] == "POST" for c in calls)) == ("skipped", 0), kw


_CPU_N2 = _job(
    2, "CPU / Execute Tests (1) / cpu-integration", group="ml-central1-general-b", runner="", labels=("linux-x86-n2-32",)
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
  base = {"GITHUB_REPOSITORY": _REPO, "RUN_ID": str(_RUN), "RUN_EVENT": "pull_request", "HEAD_SHA": _SHA}
  for idx, t_env in enumerate(
      ({"GITHUB_REPOSITORY": _REPO, "TRIGGER_EVENT": "workflow_dispatch", "RUN_ID": str(_RUN)}, base)
  ):
    for dry_val, expected_posts in ((None, 0), ("true", 0), ("false", 1)):
      calls, s_path = _setup(monkeypatch, [_TPU_U2], {1: _POD}), tmp_path / f"s_{idx}_{dry_val}.md"
      env = {**t_env, "GITHUB_STEP_SUMMARY": str(s_path), **({"DRY_RUN": dry_val} if dry_val else {})}
      with mock.patch.dict(rerun_ci.os.environ, env, clear=True):
        assert rerun_ci.main() == 0
      out, summ = capsys.readouterr().out, s_path.read_text("utf-8")
      exp_act = "dry_run_would_rerun" if expected_posts == 0 else "rerun_triggered"
      assert sum(c[0] == "POST" for c in calls) == expected_posts and exp_act in out and exp_act in summ
      assert "pod_response_ended" in summ and (expected_posts or "pod_response_ended" in out)
  calls = _setup(monkeypatch, [_TPU_U2], {1: _POD})
  res = rerun_ci.evaluate_and_rerun(repo=_REPO, run_id=_RUN, run_event="pull_request", head_sha=_SHA, pr_number=42)
  assert (res[0], res[2], sum(c[0] == "POST" for c in calls)) == ("dry_run_would_rerun", 0, 0)
  wf_raw = (_ROOT / ".github/workflows/rerun_ci_on_infra_failure.yml").read_text("utf-8")
  wf_code = "\n".join(line.split("#", 1)[0] for line in wf_raw.splitlines())
  assert "actions: read" in wf_code and ": write" not in wf_code and "write-all" not in wf_code
  assert "DRY_RUN: 'true'" in wf_code and "DRY_RUN: 'false'" not in wf_code
  for bad in ({"GITHUB_REPOSITORY": "../bad"}, {"GITHUB_REPOSITORY": "a/.."}, {"RUN_ID": "0"}, {"DRY_RUN": "maybe"}):
    with mock.patch.dict(rerun_ci.os.environ, {**base, **bad}, clear=True):
      assert rerun_ci.main() == 1
  for obj in ({"rc": 1, "stderr": "HTTP 500"}, {"raise": subprocess.TimeoutExpired("gh", 60)}):
    _setup(monkeypatch, run_obj=obj)
    with mock.patch.dict(rerun_ci.os.environ, base, clear=True):
      assert rerun_ci.main() == 1
    assert "::error::GitHub API error:" in capsys.readouterr().err


def test_attempt_and_job_conclusion_eligibility(monkeypatch):
  """Attempt 2 needs attempt-1 jobs all success/skipped/neutral/cancelled; leaves must be failure/cancelled/timed_out."""
  a1_bad = ("timed_out", "startup_failure", "action_required", None)
  for c1, exp in [("cancelled", ("rerun_triggered", 1)), *((c, ("skipped", 0)) for c in a1_bad)]:
    calls = _setup(monkeypatch, [_TPU_U2], {1: _SHUT}, run_obj=_run(attempt=2), att1=[_GATE, _job(10, "CPU / unit", c1)])
    assert (_eval()[0], sum(c[0] == "POST" for c in calls)) == exp
  a2_bad = ("startup_failure", "action_required", "stale", None)
  for c2, msg in [("cancelled", "no runner/pod drop signature"), *((c, "ineligible conclusion") for c in a2_bad)]:
    j4 = _job(4, "TPU / Execute Tests (3) / tpu-unit", conclusion=c2)
    c3 = _setup(monkeypatch, [_TPU_U2, j4], {1: _SHUT, 4: "cancelled manually\n"}, run_obj=_run(attempt=2), att1=[_GATE])
    act, rsn, rc = _eval()
    assert (act, rc, sum(c[0] == "POST" for c in c3)) == ("skipped", 0, 0) and msg in rsn
  for c2 in ("startup_failure", None):
    c3 = _setup(monkeypatch, [_job(1, "TPU / unit", c2)], {1: _SHUT})
    act, rsn, rc = _eval()
    assert (act, rc, sum(c[0] == "POST" for c in c3)) == ("skipped", 0, 0) and "ineligible conclusion" in rsn


def test_ignores_expired_or_pre_start_artifacts(monkeypatch):
  """Only non-expired test-results artifacts created at/after the job start block a rerun."""
  started, art = "2026-12-04T02:00:00Z", f"test-results-tpu-unit-2-{_RUN}"
  j2 = _job(1, "TPU / Execute Tests (2) / tpu-unit", started_at=started)
  for exp_f, ts in ((True, "2026-12-04T02:01:00Z"), (False, "2026-12-04T01:30:00Z"), (False, "")):
    calls = _setup(
        monkeypatch, [j2], {1: _SHUT}, arts=[{"name": art, "expired": exp_f} | ({"created_at": ts} if ts else {})]
    )
    assert (_eval()[0], sum(c[0] == "POST" for c in calls)) == ("rerun_triggered", 1)
  calls = _setup(monkeypatch, [j2], {1: _SHUT}, arts=[{"name": art, "expired": False, "created_at": started}])
  act, rsn, rc = _eval()
  assert (act, rc, sum(c[0] == "POST" for c in calls)) == ("skipped", 0, 0) and "matching artifact uploaded" in rsn


def test_reverifies_pr_before_rerun_but_not_in_dry_run(monkeypatch):
  """The PR is re-checked right before the POST; dry-run never re-checks or posts."""
  open_pr = {"state": "open", "head": {"sha": _SHA}}
  for second in ({"state": "closed", "head": {"sha": _SHA}}, {"state": "open", "head": {"sha": _SHA2}}):
    calls = _setup(monkeypatch, [_TPU_U2], {1: _SHUT}, pr_obj=[open_pr, second])
    act, rsn, rc = _eval()
    assert (act, rc, sum("/pulls/" in c[1] for c in calls), sum(c[0] == "POST" for c in calls)) == ("skipped", 0, 2, 0)
    assert "closed or head SHA moved" in rsn
  calls = _setup(monkeypatch, [_TPU_U2], {1: _SHUT}, pr_obj=[open_pr, {"state": "closed", "head": {"sha": _SHA}}])
  act, _, rc = _eval(dry_run=True)
  n_pr, n_post = sum("/pulls/" in c[1] for c in calls), sum(c[0] == "POST" for c in calls)
  assert (act, rc, n_pr, n_post) == ("dry_run_would_rerun", 0, 1, 0)


def test_gh_api_retries_transient_errors_and_fails_fast_otherwise(monkeypatch):
  """`gh_api` retries 429/5xx and log 404s with bounded delays, raises at once otherwise; POST 403/422 is rejected."""

  def run_eval(delays=(5, 15), logs=None, **kw):
    """Run `evaluate_and_rerun` with recorded sleep schedule."""
    sleeps = []
    calls = _setup(monkeypatch, [_TPU_U2], {1: _SHUT} if logs is None else logs, sleeps=sleeps, **kw)
    return _eval(retry_delays=delays), calls, sleeps

  (act, _, rc), calls, sleeps = run_eval(
      run_obj=[{"rc": 1, "stderr": "body: HTTP 200 ok\ngh: HTTP 502 Bad Gateway"}, _run()]
  )
  assert (act, rc, sum(c[1].endswith(f"/runs/{_RUN}") for c in calls), sleeps) == ("rerun_triggered", 0, 2, [5])
  (act, _, rc), calls, sleeps = run_eval(run_obj=[{"rc": 1, "stderr": "HTTP 429"}] * 2 + [_run()])
  assert (act, rc, sum(c[1].endswith(f"/runs/{_RUN}") for c in calls), sleeps) == ("rerun_triggered", 0, 3, [5, 15])
  for bad, code in (
      ({"rc": 1, "stderr": "HTTP 404"}, 404),
      ({"raise": subprocess.TimeoutExpired("gh", 60)}, None),
      ({"body": "{bad"}, None),
      ({"body": None}, None),
  ):
    sleeps = []
    calls = _setup(monkeypatch, run_obj=bad, sleeps=sleeps)
    with pytest.raises(rerun_ci.ApiError) as exc:
      _eval(retry_delays=(5, 15))
    assert (exc.value.status_code, sum(c[1].endswith(f"/runs/{_RUN}") for c in calls), sleeps) == (code, 1, [])
  (act, _, rc), calls, sleeps = run_eval(logs={1: [{"rc": 1, "stderr": "HTTP 404"}, _SHUT]})
  assert (act, rc, sum("/logs" in c[1] for c in calls), sleeps) == ("rerun_triggered", 0, 2, [3])
  sleeps = []
  _setup(monkeypatch, jobs={"body": [None]}, logs={1: [{"rc": 1, "stderr": "HTTP 404"}, _SHUT]}, sleeps=sleeps)
  assert rerun_ci.gh_api(f"repos/{_REPO}/actions/jobs/1/logs?tail=1", text=True, retry_delays=(5,)) == _SHUT
  assert sleeps == [3]
  with pytest.raises(rerun_ci.ApiError):
    rerun_ci.gh_api(f"repos/{_REPO}/actions/runs/{_RUN}/jobs?per_page=100", paginate_key="jobs", retry_delays=())
  (act, rsn, rc), calls, sleeps = run_eval(delays=(0, 0), logs={1: [{"rc": 1, "stderr": "HTTP 404"}]})
  assert (act, rc, sum("/logs" in c[1] for c in calls), sleeps) == ("skipped", 0, 3, [])
  assert "log unavailable (HTTP 404)" in rsn
  for rr, e_act, e_rc, posts, exp_s in (
      ([{"rc": 1, "stderr": "HTTP 500"}, {"body": {}}], "rerun_triggered", 0, 2, [5]),
      ([{"rc": 1, "stderr": "HTTP 500"}], "rerun_failed", 1, 3, [5, 15]),
      ([{"rc": 1, "stderr": "HTTP 403"}], "rerun_rejected", 0, 1, []),
      ([{"rc": 1, "stderr": "HTTP 422"}], "rerun_rejected", 0, 1, []),
  ):
    (act, _, rc), calls, sleeps = run_eval(rerun=rr)
    assert (act, rc, sum(c[0] == "POST" for c in calls), sleeps) == (e_act, e_rc, posts, exp_s)


def test_gh_api_escape_fallback_and_non_test_job_filtering(monkeypatch):
  """Paginated GETs retry with `--allow-escape-sequences`; hosted/buildkit jobs block, `/ investigate` jobs are ignored."""
  cmds, sleeps = [], []
  _setup(monkeypatch, jobs={"require_esc": True, "body": [{"jobs": [_TPU_U2]}, {"jobs": [_GATE]}]}, cmds=cmds)
  res = rerun_ci.gh_api(f"repos/{_REPO}/actions/runs/{_RUN}/jobs?filter=latest&per_page=100", paginate_key="jobs")
  assert res == [_TPU_U2, _GATE] and len(cmds) == 2
  assert {"--allow-escape-sequences", "--paginate", "--slurp"} <= set(cmds[1]) and cmds[1][-1].endswith("per_page=100")
  cmds.clear()
  _setup(monkeypatch, run_obj={"rc": 1, "stderr": "HTTP 404 pass --allow-escape-sequences"}, sleeps=sleeps, cmds=cmds)
  with pytest.raises(rerun_ci.ApiError) as exc:
    rerun_ci.gh_api(f"repos/{_REPO}/actions/runs/{_RUN}", method="DELETE")
  assert (exc.value.status_code, len(cmds), cmds[0][:4], sleeps) == (404, 1, ["gh", "api", "-X", "DELETE"], [])
  bk = _job(1, "Build MaxText Package / Build Wheel", runner="ai-hypercomputer-n4-16-buildkit-1")
  for j in [*(_job(1, x, group="GitHub Actions") for x in ("Build MaxText Package", "Investigate failed build")), bk]:
    _setup(monkeypatch, jobs=[j], logs={1: _SHUT})
    act, rsn, rc = _eval()
    assert (act, rc) == ("skipped", 0) and "not a self-hosted test runner" in rsn
  inv = _job(2, "Investigate failed build / investigate", group="GitHub Actions")
  calls = _setup(monkeypatch, [_TPU_U2, inv], {1: _SHUT})
  assert (_eval()[0], sum(c[0] == "POST" for c in calls)) == ("rerun_triggered", 1)
