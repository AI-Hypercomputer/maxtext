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

"""Deterministic state and log gathering for the MaxText Gemini Failure Investigator.

Used by `.github/workflows/gemini_investigate.yml`, with these subcommands:

* `gather` resolves the failed workflow run, downloads and ANSI-strips failed
  logs (falling back to per-job `gh api --allow-escape-sequences` when a
  calling run is still in progress), appends selective un-ignore rules to the
  checkout's `.gitignore`, writes `context.json`, `failed_run.json`, and
  `failed_logs.txt`, and records the run start timestamp.
* `classify` delegates to `gemini_review_state.classify` to classify the model
  step failure (`rate_limited`, `unavailable`, `network_error`, `turn_limit`,
  or `other`).
* `before-retry` checks whether the failed attempt already posted a bot comment
  on the target issue or pull request, skipping the retry if so or if comments
  cannot be read.

SECURITY: treats all workflow run metadata and log text as untrusted data and
escapes backticks in JSON files embedded into Markdown prompt fences.

Only the Python standard library and the `gh` CLI are used, so that the script
runs on a stock GitHub runner.
"""

import argparse
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

_SPEC = importlib.util.spec_from_file_location(
    "gemini_review_state",
    pathlib.Path(__file__).resolve().with_name("gemini_review_state.py"),
)
review_state = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(review_state)

FAILED_CONCLUSIONS = frozenset({"failure", "timed_out", "startup_failure", "action_required"})
_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\^_])|[\x80-\x9f]")
NO_FAILED_RUNS_TEXT = "No failed runs found.\n"
REPORT_HEADER = "### 🤖 CI Failure Investigation Report"
GITIGNORE_UNIGNORE_ENTRIES = (
    "!.gemini/context.json",
    "!.gemini/failed_run.json",
    "!.gemini/failed_logs.txt",
)
DEFAULT_RETRY_DELAY_SECONDS = 60


def strip_ansi(text):
  """Strips ANSI CSI/OSC/Fe escape sequences and C1 control characters from `text`."""
  return _ANSI_RE.sub("", text or "")


def extract_failed_run_metadata(raw_run):
  """Extracts compact run metadata and failed jobs/steps from `gh run view --json` output."""
  if not isinstance(raw_run, dict):
    return {}
  failed_jobs = []
  for job in raw_run.get("jobs") or []:
    if not isinstance(job, dict) or job.get("conclusion") not in FAILED_CONCLUSIONS:
      continue
    failed_steps = [
        step.get("name")
        for step in (job.get("steps") or [])
        if isinstance(step, dict) and step.get("conclusion") in FAILED_CONCLUSIONS and step.get("name")
    ]
    failed_jobs.append(
        {
            "databaseId": job.get("databaseId"),
            "name": job.get("name"),
            "conclusion": job.get("conclusion"),
            "url": job.get("url"),
            "failedSteps": failed_steps,
        }
    )
  return {
      "workflowName": raw_run.get("workflowName"),
      "displayTitle": raw_run.get("displayTitle"),
      "event": raw_run.get("event"),
      "headBranch": raw_run.get("headBranch"),
      "headSha": raw_run.get("headSha"),
      "url": raw_run.get("url"),
      "failedJobs": failed_jobs,
  }


def run_gh(args):
  """Runs the `gh` CLI with `args` and returns the `CompletedProcess`."""
  return subprocess.run(
      ["gh", *args],
      capture_output=True,
      text=True,
      encoding="utf-8",
      errors="replace",
      check=False,
  )


def supports_allow_escape_sequences():
  """Returns whether the installed `gh api` supports `--allow-escape-sequences`."""
  res = run_gh(["api", "--help"])
  return "--allow-escape-sequences" in (res.stdout or "")


def find_posted_comment(comments, bot_login, since_epoch, required_marker=REPORT_HEADER):
  """Returns the latest report comment by `bot_login` at or after `since_epoch`, or None."""
  posted = [
      comment
      for comment in (comments or [])
      if isinstance(comment, dict)
      and review_state.is_same_login((comment.get("user") or {}).get("login"), bot_login)
      and review_state.parse_epoch(comment.get("created_at")) >= since_epoch
      and (not required_marker or required_marker in (comment.get("body") or ""))
  ]
  return posted[-1] if posted else None


def _find_failed_run_id(repo, filter_flag, filter_value):
  """Returns the latest failed `ci_pipeline.yml` run ID matching `filter_flag`, or empty string."""
  res = run_gh(
      [
          "run",
          "list",
          "--workflow",
          "ci_pipeline.yml",
          "--status",
          "failure",
          filter_flag,
          filter_value,
          "--limit",
          "1",
          "--json",
          "databaseId",
          "--repo",
          repo,
      ]
  )
  if res.returncode != 0 or not res.stdout.strip():
    return ""
  try:
    runs = json.loads(res.stdout)
  except ValueError:
    return ""
  if isinstance(runs, list) and runs and isinstance(runs[0], dict) and runs[0].get("databaseId") is not None:
    return str(runs[0]["databaseId"])
  return ""


def _resolve_target_run_id(args, is_pr):
  """Resolves the failed workflow run ID from explicit inputs or PR metadata."""
  run_id = str(args.run_id or "").strip()
  if run_id.isdigit():
    return run_id
  if run_id:
    print("::warning::Ignoring a non-numeric failed run ID; looking up the failed run from the PR instead.")
  repo = args.repository
  sha = args.sha
  branch = args.branch
  if not sha and args.pr_number and is_pr:
    print(f"Retrieving SHA and BRANCH for PR #{args.pr_number}")
    pr_res = run_gh(["pr", "view", args.pr_number, "--repo", repo, "--json", "headRefOid,headRefName"])
    if pr_res.returncode == 0 and pr_res.stdout.strip():
      try:
        pr_data = json.loads(pr_res.stdout)
        if isinstance(pr_data, dict):
          sha = pr_data.get("headRefOid") or ""
          branch = pr_data.get("headRefName") or ""
      except ValueError:
        pass
  if sha:
    print(f"Searching for failed runs for commit: {sha}")
    run_id = _find_failed_run_id(repo, "--commit", sha)
    if run_id:
      return run_id
  if branch:
    print(f"Searching for failed runs on branch: {branch}")
    return _find_failed_run_id(repo, "--branch", branch)
  return ""


def _download_failed_job_logs(repo, failed_jobs):
  """Downloads ANSI-stripped logs for each job in `failed_jobs`, emitting warnings on failure."""
  print("Downloading the logs of the failed jobs instead")
  api_flags = ["--allow-escape-sequences"] if supports_allow_escape_sequences() else []
  sections = []
  for job in failed_jobs:
    job_id = job.get("databaseId")
    if job_id is None or not str(job_id):
      continue
    job_name = job.get("name") or ""
    header = f"===== Logs of failed job: {job_name} (id: {job_id}) ====="
    res = run_gh(["api", *api_flags, f"repos/{repo}/actions/jobs/{job_id}/logs"])
    cleaned = strip_ansi(res.stdout)
    if res.returncode == 0 and cleaned.strip():
      sections.append(f"{header}\n{cleaned.rstrip()}\n\n")
    else:
      print(f"::warning::Failed to download logs for job {job_name} ({job_id})")
      sections.append(f"{header}\n[Failed to download logs for job {job_id}.]\n\n")
  return "".join(sections)


def _update_gitignore(ignore_path):
  """Ensures `ignore_path` un-ignores only the three investigator artifacts."""
  existing_lines = []
  if os.path.exists(ignore_path):
    with open(ignore_path, encoding="utf-8") as f:
      existing_lines = [line.rstrip("\r\n") for line in f]
  missing = [entry for entry in GITIGNORE_UNIGNORE_ENTRIES if entry not in existing_lines]
  if not missing and os.path.exists(ignore_path):
    return
  parent = os.path.dirname(ignore_path)
  if parent:
    os.makedirs(parent, exist_ok=True)
  with open(ignore_path, "w", encoding="utf-8") as f:
    for line in [*existing_lines, *missing]:
      f.write(f"{line}\n")


def gather(args):
  """Gathers context metadata and failed job logs into `args.output_dir`."""
  os.makedirs(args.output_dir, exist_ok=True)
  _update_gitignore(args.gitignore_path)

  is_pr = str(args.is_pull_request or "").lower() == "true"
  pr_or_issue = args.pr_number or ""
  review_state.write_json(
      os.path.join(args.output_dir, "context.json"),
      {
          "repository": args.repository,
          "pull_request_number": pr_or_issue if is_pr else "",
          "issue_number": "" if is_pr else pr_or_issue,
          "is_pull_request": is_pr,
          "tracking_issue_number": args.tracking_issue_number or "",
      },
  )

  run_id = _resolve_target_run_id(args, is_pr)
  print(f"Gathering logs for failed run: {run_id}")

  failed_run = {}
  failed_logs = NO_FAILED_RUNS_TEXT
  if run_id:
    meta_res = run_gh(
        [
            "run",
            "view",
            run_id,
            "--repo",
            args.repository,
            "--json",
            "workflowName,displayTitle,event,headBranch,headSha,url,jobs",
        ]
    )
    if meta_res.returncode == 0 and meta_res.stdout.strip():
      try:
        failed_run = extract_failed_run_metadata(json.loads(meta_res.stdout))
      except ValueError:
        failed_run = {}

    log_res = run_gh(["run", "view", run_id, "--log-failed", "--repo", args.repository])
    cleaned_logs = strip_ansi(log_res.stdout)
    if log_res.returncode == 0 and cleaned_logs.strip():
      failed_logs = cleaned_logs
    elif failed_run.get("failedJobs"):
      failed_logs = _download_failed_job_logs(args.repository, failed_run["failedJobs"])
    elif "failedJobs" in failed_run:
      failed_logs = f"No failed jobs found for run {run_id}.\n"
    else:
      print(f"::warning::Failed to fetch run metadata or logs for run {run_id}")
      failed_logs = f"[Failed to fetch metadata or logs for run {run_id}.]\n"

  if not failed_logs:
    failed_logs = NO_FAILED_RUNS_TEXT

  review_state.write_json(os.path.join(args.output_dir, "failed_run.json"), failed_run)
  with open(os.path.join(args.output_dir, "failed_logs.txt"), "w", encoding="utf-8") as f:
    f.write(failed_logs)

  line_count = len(failed_logs.splitlines())
  byte_count = len(failed_logs.encode("utf-8"))
  print(f"Collected {line_count} lines ({byte_count} bytes) of failed logs.")
  review_state.write_output("started_at", int(time.time()))


def before_retry(args):
  """Checks whether the failed attempt already commented before sleeping and allowing a retry."""
  try:
    with open(os.path.join(args.output_dir, "context.json"), encoding="utf-8") as f:
      ctx = json.load(f)
  except (OSError, ValueError):
    ctx = {}
  if not isinstance(ctx, dict):
    ctx = {}

  repo = ctx.get("repository") or args.repository or ""
  target_num = str(
      ctx.get("tracking_issue_number") or ctx.get("pull_request_number") or ctx.get("issue_number") or ""
  ).strip()
  try:
    since_epoch = int(args.since) if str(args.since or "").strip() else 0
  except ValueError:
    since_epoch = 0

  if not (repo and target_num.isdigit() and since_epoch > 0):
    print(
        "::warning::Cannot check existing comments without a target issue/PR and start timestamp; "
        "skipping retry to avoid duplicate reports."
    )
    review_state.write_output("already_posted", "unknown")
    return
  since_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(since_epoch))
  try:
    comments = review_state.gh_api(
        f"repos/{repo}/issues/{target_num}/comments?per_page=100&since={since_iso}",
        paginate=True,
    )
  except review_state.GitHubError as error:
    print(f"::warning::Could not check existing comments on #{target_num}, so the investigation is not retried: {error}")
    review_state.write_output("already_posted", "unknown")
    return
  if find_posted_comment(comments, args.bot_login, since_epoch) is not None:
    print("The failed attempt already posted a comment; not retrying.")
    review_state.write_output("already_posted", "true")
    return

  shutil.rmtree("gemini-artifacts", ignore_errors=True)
  if args.retry_delay > 0:
    time.sleep(args.retry_delay)
  review_state.write_output("already_posted", "false")


def main(argv=None):
  """CLI entrypoint for `gather`, `classify`, and `before-retry` subcommands."""
  parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
  subparsers = parser.add_subparsers(dest="command", required=True)
  for name in ("gather", "classify", "before-retry"):
    sub = subparsers.add_parser(name)
    sub.add_argument("--output-dir", default=".gemini")

  gather_sub = subparsers.choices["gather"]
  gather_sub.add_argument("--gitignore-path", default=".gitignore")
  gather_sub.add_argument("--repository", default=os.environ.get("REPO") or "")
  gather_sub.add_argument("--run-id", default=os.environ.get("RUN_ID") or "")
  gather_sub.add_argument("--tracking-issue-number", default=os.environ.get("TRACKING_ISSUE_NUMBER") or "")
  gather_sub.add_argument("--branch", default=os.environ.get("BRANCH") or "")
  gather_sub.add_argument("--sha", default=os.environ.get("SHA") or "")
  gather_sub.add_argument("--pr-number", default=os.environ.get("PR_NUMBER") or "")
  gather_sub.add_argument("--is-pull-request", default=os.environ.get("IS_PULL_REQUEST") or "false")

  retry_sub = subparsers.choices["before-retry"]
  retry_sub.add_argument("--repository", default=os.environ.get("REPOSITORY") or "")
  retry_sub.add_argument("--bot-login", default=os.environ.get("BOT_LOGIN") or "github-actions[bot]")
  retry_sub.add_argument("--since", default=os.environ.get("STARTED_AT") or "0")
  try:
    default_delay = int(os.environ.get("RETRY_DELAY_SECONDS", str(DEFAULT_RETRY_DELAY_SECONDS)))
  except ValueError:
    default_delay = DEFAULT_RETRY_DELAY_SECONDS
  retry_sub.add_argument("--retry-delay", type=int, default=default_delay)
  review_state.add_classify_arguments(subparsers.choices["classify"])

  args = parser.parse_args(argv)
  commands = {
      "gather": gather,
      "classify": review_state.classify,
      "before-retry": before_retry,
  }
  commands[args.command](args)
  return 0


if __name__ == "__main__":
  sys.exit(main())
