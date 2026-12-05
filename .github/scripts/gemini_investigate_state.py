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

"""Deterministic `prepare` helper for `.github/workflows/gemini_investigate.yml`."""

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

MAX_JOBS, MAX_JOB_B, MAX_TOTAL_B, MAX_RAW_B = 8, 10_000, 40_000, 500 * 1024
_DELIM_RE = re.compile(r"---\s*(?:BEGIN|END)\s+UNTRUSTED\s+CI\s+LOGS\s*---", re.I)
_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")


def validate_repo(repo):
  """Validates `owner/repo` strictly."""
  cleaned = (repo or "").strip()
  if not cleaned or ".." in cleaned or not _REPO_RE.fullmatch(cleaned):
    raise ValueError(f"invalid repository: {repo!r}")
  return cleaned


def parse_run_id(value, field="run_id"):
  """Parses an optional positive int or GitHub `/actions/runs/<id>` URL."""
  text = ("" if value is None else str(value)).strip()
  if not text or re.fullmatch(r"[1-9][0-9]*", text):
    return int(text) if text else None
  url_re = r"https://github\.com/[^/]+/[^/]+/actions/runs/([1-9][0-9]*)(?:[/?#].*)?"
  if field == "run_id" and (match := re.fullmatch(url_re, text)):
    return int(match.group(1))
  raise ValueError(f"invalid {field}: {value!r}")


def gh_cmd(args, timeout=60, check=True):
  """Runs `gh <args>` with timeout and returns UTF-8-safe stdout."""
  try:
    res = subprocess.run(["gh", *args], capture_output=True, text=False, check=False, timeout=timeout)
    if res.returncode == 0:
      return (res.stdout or b"").decode("utf-8", errors="replace")
    err = (res.stderr or b"").decode("utf-8", errors="replace").strip()
  except subprocess.TimeoutExpired as exc:
    err = str(exc)
  if check:
    raise RuntimeError(f"gh {' '.join(args[:3])} failed: {err}")
  return ""


def gh_api(path, paginate=False, text=False, default=None):
  """Calls `gh api` returning JSON or raw text (`--allow-escape-sequences` with fallback)."""
  try:
    if text:
      return gh_cmd(["api", "--allow-escape-sequences", path])
    data = json.loads(gh_cmd(["api", path, *(["--paginate", "--slurp"] if paginate else [])]) or "null")
    if paginate and isinstance(data, list):
      return [item for page in data for item in (page if isinstance(page, list) else [page])]
    return data
  except (RuntimeError, ValueError) as err:
    if text and "unknown flag: --allow-escape-sequences" in str(err):
      return gh_cmd(["api", path], check=False)
    return default


def strip_ansi(text):
  """Strips ANSI codes, BOMs, and CRs."""
  cleaned = (text or "").replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "")
  return re.sub(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))", "", cleaned)


def extract_excerpt(log_text, failed_steps=None):
  """Extracts pytest failures, tracebacks, pre-`##[error]` context, and tail fallback."""
  row_re = re.compile(r"^(?:([^\t]+)\t([^\t]+)\t)?\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z ?(.*)$")
  # Match job/step prefix only alongside GitHub's UTC timestamp so native tabs inside logs stay intact.
  rows = [
      (m.group(2), m.group(3)) if (m := row_re.match(line)) else (None, line)
      for line in strip_ansi(log_text).splitlines()
  ]
  py_end = r"^={3,}.*={3,}$|^=+\s+.*(?:failed|passed|errors?|in\s+[0-9.]+s).*\s+=+$"
  signal_re = r"##\[error\]|ERROR:|AssertionError|FAILED |FATAL|OOM|Killed|ResponseEnded|Connection refused"
  total, selected, has_signal, pytest_state = len(rows), set(), False, ()
  for idx, (step_name, msg) in enumerate(rows):
    stripped = msg.strip()
    if pytest_state and (pytest_state[0] is None or step_name == pytest_state[0]):
      end_match = re.match(py_end, stripped, re.I)
      # Keep `short test summary info` open across section headers so individual FAILED lines are captured.
      if not end_match or pytest_state[1] == "short test summary info":
        selected.add(idx)
      if not end_match:
        continue
    if hdr_match := re.match(r"^=+\s*(FAILURES|ERRORS|short test summary info)\s*=+$", stripped):
      pytest_state, has_signal = (step_name, hdr_match.group(1)), True
      selected.add(idx)
    else:
      pytest_state = ()
    if "Traceback (most recent call last):" in msg:
      has_signal = True
      selected.update(range(idx, min(total, idx + 31)))
    if re.search(signal_re, msg):
      # Exit-code lines alone lack root-cause context, so do not let them suppress the fallback tail.
      has_signal = has_signal or not stripped.startswith("##[error]Process completed with exit code")
      ctx_rng = range(max(0, idx - 15), min(total, idx + 6))
      selected.update(ctx for ctx in ctx_rng if step_name is None or rows[ctx][0] == step_name)
  if not has_signal and total:
    failed_set = set(failed_steps or ())
    step_indices = [idx for idx, (step_name, _) in enumerate(rows) if step_name in failed_set]
    selected.update((step_indices or list(range(total)))[-80:])
  ordered = sorted(selected)
  return "\n".join(
      rows[idx][1] if not pos or idx == prev_idx + 1 else f"...\n{rows[idx][1]}"
      for pos, (prev_idx, idx) in enumerate(zip([0, *ordered], ordered))
  )


def build_summary(failed_jobs, logs_by_job):
  """Builds bounded `.gemini/investigate_summary.md` (`<= 10KB/job`, `<= 40KB` total)."""
  if not failed_jobs and not logs_by_job:
    return "No failed jobs or logs were found for this run.\n"
  jobs = list(failed_jobs) or [{"name": name, "conclusion": "failure", "failedSteps": []} for name in logs_by_job]
  sections, used_bytes = [], 0
  for job in jobs[:MAX_JOBS]:
    name = job.get("name") or "unknown"
    safe_name = _DELIM_RE.sub("[redacted]", str(name)).replace("`", "'").replace("<", "&lt;")
    header = f"### Failed Job: `{safe_name}` ({job.get('conclusion') or 'failure'})\n\n"
    budget = min(MAX_JOB_B, MAX_TOTAL_B - 48 - used_bytes - (1 if sections else 0)) - len(header.encode()) - 15
    if budget < 40:
      break
    excerpt = extract_excerpt(logs_by_job.get(name, ""), job.get("failedSteps")) or "(No logs.)"
    encoded = _DELIM_RE.sub("[redacted]", excerpt).replace("```", "'''").replace("<", "&lt;").encode("utf-8")
    if len(encoded) > budget:
      marker = b"\n... [middle truncated] ...\n"
      head_len = int((budget - len(marker)) * 0.4)
      encoded = encoded[:head_len] + marker + encoded[-(budget - len(marker) - head_len) :]
    section = f"{header}```text\n{encoded.decode('utf-8', 'ignore')}\n```\n"
    sections.append(section)
    used_bytes += (1 if len(sections) > 1 else 0) + len(section.encode("utf-8"))
  omitted = f"\n... +{len(jobs) - len(sections)} failed job(s) omitted.\n" if len(sections) < len(jobs) else ""
  return "\n".join(sections) + omitted


def prepare(args):
  """Resolves failed run, extracts bounded sanitized logs, and writes `.gemini/*` outputs."""
  (out_dir := pathlib.Path(args.output_dir)).mkdir(parents=True, exist_ok=True)
  env = os.environ
  repo, run_id = validate_repo(env.get("REPO") or env.get("REPOSITORY")), parse_run_id(env.get("RUN_ID"))
  pr_num, tracking = parse_run_id(env.get("PR_NUMBER"), "pr"), parse_run_id(env.get("TRACKING_ISSUE_NUMBER"), "issue")
  sha, branch = (env.get("SHA") or "").strip(), (env.get("BRANCH") or "").strip()
  if run_id is None:
    pr = (gh_api(f"repos/{repo}/pulls/{pr_num}", default={}) or {}) if pr_num and not (sha and branch) else {}
    sha = sha or (pr.get("headRefOid") or (pr.get("head") or {}).get("sha") or "").strip()
    branch = branch or (pr.get("headRefName") or (pr.get("head") or {}).get("ref") or "").strip()
    base = ["run", "list", "--workflow", "MaxText Package Tests", "--status", "failure", "--limit", "1", "--repo", repo]
    for flag, val in (("--commit", sha), ("--branch", "" if branch.startswith("-") else branch)):
      if val and run_id is None:
        if runs := json.loads(gh_cmd([*base, flag, val, "--json", "databaseId"], check=False) or "[]"):
          run_id = parse_run_id(runs[0].get("databaseId"), field="id")
  fields = "workflowName,displayTitle,event,headBranch,headSha,url"
  cmd = ["run", "view", str(run_id), "--repo", repo, "--json", f"{fields},jobs"]
  run_data = json.loads((gh_cmd(cmd, check=True) if run_id else "{}") or "{}")
  failed_states = frozenset({"failure", "timed_out", "startup_failure", "action_required"})
  skip_names = ("Investigate failed build", "Notify failed build")
  jobs = []
  for job in run_data.get("jobs") or []:
    job_name = str(job.get("name") or "").strip()
    if job.get("conclusion") not in failed_states or job_name in skip_names or job_name.endswith("/ investigate"):
      continue
    steps = [step.get("name") for step in (job.get("steps") or []) if step.get("conclusion") in failed_states]
    jobs.append({**{key: job.get(key) for key in ("databaseId", "name", "conclusion", "url")}, "failedSteps": steps})
  if tracking is None and pr_num is None and run_data.get("event") not in ("pull_request", "pull_request_target"):
    # Tracking issues say "Image Build", whereas workflow names end in "Images Pipeline".
    needle = (run_data.get("workflowName") or "").strip().lower().replace("images pipeline", "image build")
    for issue in (gh_api(f"repos/{repo}/issues?state=open&per_page=100", True, default=[]) or []) if needle else []:
      labels = " ".join((lbl.get("name") or "") for lbl in (issue.get("labels") or []))
      if "pull_request" not in issue and needle in f"{issue.get('title') or ''} {labels}".lower().replace("-", " "):
        tracking = parse_run_id(issue.get("number"), field="issue")
        break
  logs_by_job = {}
  raw_logs = gh_cmd(["run", "view", str(run_id), "--log-failed", "--repo", repo], check=False) if run_id else ""
  if raw_logs.strip():
    grouped, current_job = {}, None
    job_re = re.compile(r"^([^\t]+)\t[^\t]+\t\d{4}-\d{2}-\d{2}T")
    for line in raw_logs.splitlines():
      current_job = match.group(1) if (match := job_re.match(line)) else current_job
      grouped.setdefault(current_job or "", []).append(line)
    logs_by_job = {job["name"]: "\n".join(grouped[job["name"]]) + "\n" for job in jobs if job.get("name") in grouped}
    logs_by_job = logs_by_job or ({jobs[0].get("name") or "unknown": raw_logs} if jobs else {"workflow": raw_logs})
  elif run_id is not None:
    for job in jobs[:MAX_JOBS]:
      if job_id := parse_run_id(job.get("databaseId"), field="job"):
        if (job_log := gh_api(f"repos/{repo}/actions/jobs/{job_id}/logs", text=True, default="")).strip():
          logs_by_job[job["name"]] = job_log
    raw_logs = "\n".join(f"===== Logs of failed job: {name} =====\n{text}" for name, text in logs_by_job.items())
  meta = {**{key: run_data.get(key) for key in fields.split(",")}, "failedJobs": jobs}
  meta_text = _DELIM_RE.sub("[redacted]", json.dumps(meta, indent=2)).replace("`", "\\u0060").replace("<", "&lt;") + "\n"
  tail = strip_ansi(raw_logs).encode("utf-8")[-MAX_RAW_B:].decode("utf-8", "ignore") or "No failed logs.\n"
  (out_dir / "failed_run.json").write_text(meta_text, "utf-8")
  (out_dir / "investigate_summary.md").write_text(build_summary(jobs, logs_by_job), "utf-8")
  (out_dir / "failed_logs.txt").write_text(tail, "utf-8")
  (out_dir / "tracking_issue_number.txt").write_text(f"{tracking}\n" if tracking is not None else "", "utf-8")
  print(out_line := f"has_logs={str(bool(raw_logs.strip())).lower()}")
  if gh_out := env.get("GITHUB_OUTPUT"):
    with open(gh_out, "a", encoding="utf-8") as fh:
      fh.write(f"{out_line}\n")


def main(argv=None):
  parser = argparse.ArgumentParser()
  sub = parser.add_subparsers(dest="command", required=True)
  sub.add_parser("prepare").add_argument("--output-dir", default=".gemini")
  try:
    return prepare(parser.parse_args(argv)) or 0
  except (RuntimeError, ValueError) as exc:
    print(f"::error::{exc}")
    return 1


if __name__ == "__main__":
  sys.exit(main())
