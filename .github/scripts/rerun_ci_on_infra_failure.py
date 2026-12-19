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

"""Fail-closed detector and auto-rerun helper for `MaxText Package Tests` infra drops (defaults to dry-run)."""

import json
import os
import re
import subprocess
import sys
import time
from typing import Any

_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_POS_INT_RE, _SHA_RE = re.compile(r"^[1-9][0-9]*$"), re.compile(r"^[0-9a-f]{40}$")
_HTTP_RE = re.compile(r"\bHTTP\s+(\d{3})\b")
_SHARD_RE = re.compile(r"(?:Execute Tests )?\((\d+)\)\s*/\s*([A-Za-z0-9_-]+)\s*$")
_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_SUM_TR = str.maketrans({"|": "/", "\n": " "})
_IGNORED = frozenset(("All Required Tests Passed", "All Notebooks Passed", "Notify failed build"))
_UNAVAIL = r'Status\(StatusCode="Unavailable",\s*Detail="'
_DROP_RES = (
    ("runner_shutdown", re.compile(r"##\[error\]The runner has received a shutdown signal\.")),
    ("pod_response_ended", re.compile(rf"##\[error\]{_UNAVAIL}Error reading next message\.[^\r\n]*ResponseEnded")),
    ("pod_conn_refused", re.compile(rf"##\[warning\]Failed to upload[^\r\n]*{_UNAVAIL}[^\r\n]*Connection refused")),
    ("lost_communication", re.compile(r"The self-hosted runner(?:: [^\r\n]+)? lost communication with the server")),
)
_FAIL_RES = (
    ("pytest_header", re.compile(r"={3,}\s+(?:FAILURES|ERRORS)\s+={3,}")),
    ("short_summary", re.compile(r"={3,}\s+short test summary info\s+={3,}")),
    ("failed_count", re.compile(r"\b[1-9]\d*\s+failed(?:,\s+[^;\r\n]+)?\s+in\s+\d+(?:\.\d+)?s\b")),
    ("nonzero_exit", re.compile(r"##\[error\]Process completed with exit code (?!130\b|143\b)[1-9]\d*")),
)


class ApiError(RuntimeError):
  """Raised when a `gh api` invocation fails."""

  def __init__(self, status_code: int | None, message: str):
    super().__init__(message)
    self.status_code = status_code


def gh_api(
    ep: str,
    *,
    method: str = "GET",
    paginate_key: str | None = None,
    text: bool = False,
    retry_delays: tuple[int, ...] = (5, 15),
) -> Any:
  """Call `gh api` with bounded transient retries, 60s timeout, pagination, and ANSI fallback."""
  args = ["-X", method] if method != "GET" else []
  cmd = ["gh", "api", *args, *(("--paginate", "--slurp", ep) if paginate_key else (ep,))]
  ep_path, out = ep.split("?", 1)[0], ""
  for delay in (*retry_delays, None):
    proc, err = None, ""
    for extra in ([], ["--allow-escape-sequences"]):
      arg = ["gh", "api", *extra, *cmd[2:]] if extra else cmd
      try:
        proc = subprocess.run(arg, capture_output=True, text=False, timeout=60, check=False)
      except subprocess.TimeoutExpired as exc:
        raise ApiError(None, f"gh api timed out: {exc}") from exc
      err, out = proc.stderr.decode("utf-8", errors="replace"), proc.stdout.decode("utf-8", errors="replace")
      if proc.returncode == 0 or extra or method != "GET" or "--allow-escape-sequences" not in err:
        break
    if proc.returncode == 0:
      break
    matches = _HTTP_RE.findall(err) or _HTTP_RE.findall(out)
    code = int(matches[-1]) if matches else None
    logs_404 = code == 404 and ep_path.endswith("/logs")
    if delay is None or not (logs_404 or code == 429 or (code is not None and 500 <= code < 600)):
      raise ApiError(code, (err or out).strip() or f"gh rc={proc.returncode}")
    if (wait := min(delay, 3) if logs_404 else delay) > 0:
      time.sleep(wait)
  if text:
    return out
  try:
    data = json.loads(out) if out.strip() else {}
  except json.JSONDecodeError as exc:
    raise ApiError(None, f"gh api invalid JSON: {exc}") from exc
  pages = (data if isinstance(data, list) else [data]) if paginate_key else [data]
  if any(not isinstance(p, dict) for p in pages):
    raise ApiError(None, f"gh api expected JSON object for {ep}")
  return [x for p in pages for x in (p.get(paginate_key) or [])] if paginate_key else data


def _failed_leaf(
    jobs: list[dict[str, Any]], *, ok_conclusions: tuple[str, ...] = ("success", "skipped", "neutral")
) -> list[dict[str, Any]]:
  """Return non-aggregate leaf jobs not in `ok_conclusions`."""
  out = [j for j in jobs if j.get("conclusion") not in ok_conclusions]
  return [j for j in out if (n := str(j.get("name") or "").strip()) not in _IGNORED and not n.endswith("/ investigate")]


def is_self_hosted_test_runner(job: dict[str, Any]) -> bool:
  """Return True for self-hosted test runners, excluding GitHub-hosted and buildkit pools."""
  grp, rnr = str(job.get("runner_group_name") or ""), str(job.get("runner_name") or "")
  lbls = [str(x) for x in (job.get("labels") or [])]
  bad = grp == "GitHub Actions" or any(x.lower() == "ubuntu-latest" for x in lbls)
  if bad or "buildkit" in f"{grp} {rnr} {' '.join(lbls)}".lower():
    return False
  ok = grp == "ml-actions-platform" or grp.startswith("ml-central1-") or rnr.startswith("ai-hypercomputer-")
  return ok or any(x.startswith("linux-x86-") for x in lbls)


def matching_test_artifact(job_name: str, run_id: int, names: set[str]) -> str | None:
  """Return an uploaded `test-results-*` artifact name matching `job_name`, if any."""
  if m := _SHARD_RE.search(job_name):
    pfx = f"test-results-{m.group(2)}-{m.group(1)}-"
    return f"{pfx}{run_id}" if f"{pfx}{run_id}" in names else next((n for n in sorted(names) if n.startswith(pfx)), None)
  pfx = f"test-results-{job_name.rsplit('/', maxsplit=1)[-1].strip()}-"
  return next((n for n in sorted(names) if n.startswith(pfx) and n[len(pfx) :][:1].isdigit()), None)


def _classify_leaf(
    repo: str, run_id: int, job: dict[str, Any], arts: list[dict[str, Any]], *, retry_delays=(5, 15)
) -> tuple[bool, str]:
  """Classify one failed leaf job; fail-closed unless pure self-hosted infra drop."""
  if job.get("conclusion") not in ("failure", "cancelled", "timed_out"):
    return False, f"ineligible conclusion ({job.get('conclusion')})"
  if not is_self_hosted_test_runner(job):
    return False, "not a self-hosted test runner"
  started = str(job.get("started_at") or "")
  artifacts = {
      str(a["name"])
      for a in arts
      if a.get("name") and not a.get("expired") and (not started or str(a.get("created_at") or "") >= started)
  }
  if (art := matching_test_artifact(str(job.get("name") or ""), run_id, artifacts)) is not None:
    return False, f"matching artifact uploaded ({art})"
  log_ep = f"repos/{repo}/actions/jobs/{int(job['id'])}/logs"
  try:
    clean = _ANSI_RE.sub("", gh_api(log_ep, text=True, retry_delays=retry_delays))
  except ApiError as exc:
    return False, f"log unavailable (HTTP {exc.status_code or 'err'})"
  if fails := [k for k, pat in _FAIL_RES if pat.search(clean)]:
    return False, f"test failure marker(s): {', '.join(fails)}"
  drops = [k for k, pat in _DROP_RES if pat.search(clean)]
  return (True, f"infra drop ({', '.join(drops)})") if drops else (False, "no runner/pod drop signature")


def _check_pr(repo: str, pr_id: int, sha: str, *, retry_delays: tuple[int, ...] = (5, 15)) -> str | None:
  """Return a skip reason if live PR is no longer open at `sha`."""
  pr = gh_api(f"repos/{repo}/pulls/{pr_id}", retry_delays=retry_delays)
  if pr.get("state") != "open" or (pr.get("head") or {}).get("sha") != sha:
    return f"PR #{pr_id} closed or head SHA moved"
  return None


def _check_run(
    repo: str, run_id: int, run_ev: str | None, head_sha: str | None, pr_num: int | None, *, retry_delays=(5, 15)
) -> tuple[str | None, int | None, str]:
  """Return `(skip_reason, pr_id, sha)` after run metadata, attempt cap, and freshness checks."""
  base = f"repos/{repo}/actions"
  meta = gh_api(f"{base}/runs/{run_id}", retry_delays=retry_delays)
  live_ev, live_sha = str(meta.get("event") or ""), str(meta.get("head_sha") or "")
  ev, sha = (live_ev if run_ev is None else run_ev), (live_sha if head_sha is None else head_sha)
  wp = ".github/workflows/ci_pipeline.yml"
  if meta.get("path") != wp or meta.get("status") != "completed" or meta.get("conclusion") != "failure":
    return f"ineligible run path/status/conclusion ({meta.get('path')})", None, sha
  if ev not in ("pull_request", "schedule") or live_ev != ev or not _SHA_RE.match(sha) or live_sha != sha:
    return f"ineligible event/sha ({live_ev}, {live_sha})", None, sha
  if (meta.get("head_repository") or {}).get("full_name") != repo:
    return "head_repository mismatch or fork PR", None, sha
  att = int(meta.get("run_attempt") or 0)
  if att == 2 and ev == "pull_request":
    a1 = gh_api(f"{base}/runs/{run_id}/attempts/1/jobs?per_page=100", paginate_key="jobs", retry_delays=retry_delays)
    if not a1 or _failed_leaf(a1, ok_conclusions=("success", "skipped", "neutral", "cancelled")):
      return "attempt 1 was not a clean skip-ci-tests gate", None, sha
  elif att != 1:
    return f"run_attempt={att} ineligible on '{ev}'", None, sha
  pr_id, q = None, "event=schedule&branch=main&per_page=100"
  if ev == "pull_request":
    pr_id = pr_num or next((int(p["number"]) for p in (meta.get("pull_requests") or []) if p.get("number")), None)
    if pr_id is None:
      return "no pull request number associated with run", None, sha
    if skip := _check_pr(repo, pr_id, sha, retry_delays=retry_delays):
      return skip, pr_id, sha
    q = f"head_sha={sha}&event=pull_request&per_page=100"
  runs = gh_api(f"{base}/workflows/ci_pipeline.yml/runs?{q}", retry_delays=retry_delays).get("workflow_runs") or []
  skip = "newer ci_pipeline.yml run already exists" if any(int(r["id"]) > run_id for r in runs) else None
  return skip, pr_id, sha


def _finish(sp: str | None, repo: str, rid: int, act: str, rsn: str, rc: int = 0, rows=()) -> tuple[str, str, int]:
  """Write step summary if configured and return `(action, reason, rc)`."""
  if sp:
    rows_s = "".join(f"\n- {n.translate(_SUM_TR)}: {'ok' if ok else 'no'} ({d.translate(_SUM_TR)})" for n, ok, d in rows)
    with open(sp, "a", encoding="utf-8") as fh:
      fh.write(f"## Rerun CI on Infra Failure (`{repo}` run `{rid}`)\n- **Decision:** `{act}` — {rsn}{rows_s}\n")
  return act, rsn, rc


def evaluate_and_rerun(
    *,
    repo: str,
    run_id: int,
    run_event: str | None = None,
    head_sha: str | None = None,
    pr_number: int | None = None,
    dry_run: bool = True,
    summary_path: Any = None,
    retry_delays: tuple[int, ...] = (5, 15),
) -> tuple[str, str, int]:
  """Verify guards, classify every failed leaf job, and rerun only on 100% infra drops."""
  sp, base = os.fspath(summary_path) if summary_path else None, f"repos/{repo}/actions/runs/{run_id}"
  skip, pr_id, sha = _check_run(repo, run_id, run_event, head_sha, pr_number, retry_delays=retry_delays)
  if skip:
    return _finish(sp, repo, run_id, "skipped", skip)
  jobs = gh_api(f"{base}/jobs?filter=latest&per_page=100", paginate_key="jobs", retry_delays=retry_delays)
  if not (leaf := _failed_leaf(jobs)):
    return _finish(sp, repo, run_id, "skipped", "no failed leaf jobs")
  arts = gh_api(f"{base}/artifacts?per_page=100", paginate_key="artifacts", retry_delays=retry_delays)
  rows = [(str(j.get("name") or ""), *_classify_leaf(repo, run_id, j, arts, retry_delays=retry_delays)) for j in leaf]
  if bad := [(n, d) for n, ok, d in rows if not ok]:
    return _finish(sp, repo, run_id, "skipped", "; ".join(f"{n}: {d}" for n, d in bad), 0, rows)
  if dry_run:
    detail = "; ".join(f"{n}: {d}" for n, _, d in rows)
    return _finish(sp, repo, run_id, "dry_run_would_rerun", f"dry run ({len(rows)}): {detail}", 0, rows)
  if pr_id is not None and (skip := _check_pr(repo, pr_id, sha, retry_delays=retry_delays)):
    return _finish(sp, repo, run_id, "skipped", skip, 0, rows)
  try:
    gh_api(f"{base}/rerun-failed-jobs", method="POST", retry_delays=retry_delays)
    return _finish(sp, repo, run_id, "rerun_triggered", f"triggered rerun for {run_id}", 0, rows)
  except ApiError as exc:
    if exc.status_code in (403, 422):
      return _finish(sp, repo, run_id, "rerun_rejected", f"HTTP {exc.status_code}: {exc}", 0, rows)
    return _finish(sp, repo, run_id, "rerun_failed", str(exc), 1, rows)


def main() -> int:
  """Validate environment variables and execute `evaluate_and_rerun`."""
  e = {k: v.strip() for k, v in os.environ.items()}
  repo, run_raw, pr_raw = e.get("GITHUB_REPOSITORY", ""), e.get("RUN_ID", ""), e.get("PR_NUMBER", "")
  ev_raw, sha_raw, dry_raw = e.get("RUN_EVENT", ""), e.get("HEAD_SHA", ""), e.get("DRY_RUN", "").lower()
  is_manual = e.get("TRIGGER_EVENT", "") == "workflow_dispatch"
  ok_id = _POS_INT_RE.match(run_raw) and (not pr_raw or _POS_INT_RE.match(pr_raw))
  ok_ev = is_manual or (ev_raw in ("pull_request", "schedule") and _SHA_RE.match(sha_raw))
  if dry_raw not in ("", "true", "false") or not _REPO_RE.match(repo) or ".." in repo or not ok_id or not ok_ev:
    print(f"::error::Invalid inputs for repo='{repo}' run_id='{run_raw}'.", file=sys.stderr)
    return 1
  try:
    act, reason, rc = evaluate_and_rerun(
        repo=repo,
        run_id=int(run_raw),
        run_event=None if (is_manual and not ev_raw) else ev_raw,
        head_sha=None if (is_manual and not sha_raw) else sha_raw,
        pr_number=int(pr_raw) if pr_raw else None,
        dry_run=(dry_raw != "false"),
        summary_path=e.get("GITHUB_STEP_SUMMARY") or None,
    )
  except ApiError as exc:
    print(f"::error::GitHub API error: {exc}", file=sys.stderr)
    return 1
  print(f"[rerun_ci_on_infra_failure] {act}: {reason}", file=sys.stderr if rc else sys.stdout)
  return rc


if __name__ == "__main__":
  sys.exit(main())
