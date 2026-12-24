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

"""Collects Gemini PR review metrics from GitHub Actions into CI Pulse JSON views.

Reads non-skipped `gemini_dispatch.yml` workflow runs via the GitHub REST API,
filters out non-review dispatches (`investigate` / `invoke`), left-joins
`gemini-review-telemetry-*` artifacts (supporting `schema_version` 1, PR #7148
`cli_attempts` v2, and Phase 1 partial-review fields), merges incrementally with
existing monthly JSON files, and writes `meta.json` + `reviews-YYYY-MM.json`.

Uses only the Python standard library so it runs directly on `ubuntu-latest`
without installing extra packages.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

API_BASE = "https://api.github.com"
WORKFLOW_FILE = "gemini_dispatch.yml"
QUERY_STATUSES = ("success", "failure", "cancelled", "timed_out")
TELEMETRY_ARTIFACT_PREFIX = "gemini-review-telemetry"
MAX_ARTIFACT_BYTES = 5 * 1024 * 1024  # Telemetry zips are ~600 bytes; cap at 5 MiB.
MONTH_FILE_RE = re.compile(r"^reviews-(\d{4}-(?:0[1-9]|1[0-2]))\.json$")

COLUMNS = [
    "run_id",
    "run_attempt",
    "created_at",
    "day",
    "pr",
    "html_url",
    "event",
    "trigger",
    "conclusion",
    "outcome",
    "failure_stage",
    "first_attempt",
    "first_failure_type",
    "retried",
    "retry_attempt",
    "requested_mode",
    "mode",
    "mode_reason",
    "prior_bot_reviews",
    "delta_files",
    "delta_lines",
    "partial",
    "timed_out",
    "files_reviewed",
    "files_total",
    "findings_total",
    "findings_posted",
    "job_seconds",
    "review_seconds",
    "cli_attempts_count",
    "cli_api_errors",
    "cli_api_429",
    "cli_api_seconds",
    "cli_tool_seconds",
    "cli_last_event",
    "api_requests",
    "tokens_prompt",
    "tokens_cached",
    "tokens_candidates",
    "tokens_thoughts",
    "tokens_total",
    "inline_comments",
    "earlier_threads",
    "thread_replies",
    "threads_resolved",
    "v_fixed",
    "v_still_open",
    "v_disputed_accept",
    "v_disputed_reject",
]


class GitHubAPIError(RuntimeError):
  """Raised when a GitHub REST API call fails permanently."""

  def __init__(self, message: str, status: int | None = None):
    super().__init__(message)
    self.status = status


class StripAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
  """Strips Authorization header when GitHub redirects artifact downloads to storage hosts."""

  def redirect_request(self, req, fp, code, msg, headers, newurl):
    new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
    if new_req is None:
      return None
    old_host = urllib.parse.urlparse(req.full_url).hostname
    new_host = urllib.parse.urlparse(newurl).hostname
    if old_host != new_host:
      new_req.remove_header("Authorization")
      new_req.remove_header("authorization")
    return new_req


def sanitize_url(url: str) -> str:
  """Removes query string so signed download tokens never reach logs."""
  parsed = urllib.parse.urlsplit(url)
  return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


class GitHubClient:
  """Minimal, read-only GitHub REST API client using stdlib urllib."""

  def __init__(self, token: str | None = None, max_attempts: int = 3, timeout: int = 30):
    self._token = (token or "").strip() or None
    self._max_attempts = max_attempts
    self._timeout = timeout
    self._opener = urllib.request.build_opener(StripAuthOnCrossHostRedirect())

  @property
  def authenticated(self) -> bool:
    """Returns True when a GitHub API token is configured."""
    return self._token is not None

  def _headers_for(self, url: str) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "maxtext-review-metrics-collector",
    }
    if self._token and urllib.parse.urlparse(url).hostname == "api.github.com":
      headers["Authorization"] = f"Bearer {self._token}"
    return headers

  def _request(self, url: str, max_bytes: int | None = None) -> tuple[bytes, dict[str, str]]:
    """Performs a GET request with retry/backoff and optional response size cap."""
    last_err: Exception | None = None
    for attempt in range(1, self._max_attempts + 1):
      req = urllib.request.Request(url, headers=self._headers_for(url), method="GET")
      try:
        with self._opener.open(req, timeout=self._timeout) as resp:
          resp_headers = {k.lower(): v for k, v in resp.headers.items()}
          if max_bytes is not None:
            content_len = resp_headers.get("content-length")
            if content_len and content_len.isdigit() and int(content_len) > max_bytes:
              raise GitHubAPIError(f"Response from {sanitize_url(url)} exceeds {max_bytes} bytes ({content_len})")
            chunks = []
            total = 0
            while True:
              chunk = resp.read(65536)
              if not chunk:
                break
              total += len(chunk)
              if total > max_bytes:
                raise GitHubAPIError(f"Response from {sanitize_url(url)} exceeded {max_bytes} bytes")
              chunks.append(chunk)
            return b"".join(chunks), resp_headers
          return resp.read(), resp_headers
      except urllib.error.HTTPError as err:
        status = err.code
        err_headers = {k.lower(): v for k, v in (err.headers.items() if err.headers else [])}
        retryable = status >= 500 or status == 429 or (status == 403 and err_headers.get("x-ratelimit-remaining") == "0")
        if not retryable or attempt == self._max_attempts:
          raise GitHubAPIError(f"HTTP {status} for {sanitize_url(url)}", status=status) from err
        retry_after = err_headers.get("retry-after")
        delay = int(retry_after) if (retry_after and retry_after.isdigit()) else (2**attempt)
        time.sleep(min(delay, 60))
        last_err = err
      except urllib.error.URLError as err:
        if attempt == self._max_attempts:
          raise GitHubAPIError(f"Network error for {sanitize_url(url)}: {err.reason}") from err
        time.sleep(2**attempt)
        last_err = err
    raise GitHubAPIError(f"Failed to fetch {sanitize_url(url)}: {last_err}")

  def get_json(self, path_or_url: str) -> tuple[dict, dict[str, str]]:
    url = path_or_url if path_or_url.startswith("https://") else f"{API_BASE}/{path_or_url.lstrip('/')}"
    body, headers = self._request(url)
    return json.loads(body.decode("utf-8")), headers

  def get_bytes(self, path_or_url: str, max_bytes: int = MAX_ARTIFACT_BYTES) -> bytes:
    url = path_or_url if path_or_url.startswith("https://") else f"{API_BASE}/{path_or_url.lstrip('/')}"
    body, _ = self._request(url, max_bytes=max_bytes)
    return body

  def paginate_list(self, path: str, list_key: str) -> list[dict]:
    """Fetches all pages via GitHub's Link rel="next" header."""
    items: list[dict] = []
    next_url: str | None = f"{API_BASE}/{path.lstrip('/')}"
    while next_url:
      data, headers = self.get_json(next_url)
      items.extend(data.get(list_key) or [])
      next_url = parse_next_link(headers.get("link", ""))
    return items


def parse_next_link(link_header: str) -> str | None:
  """Extracts the `rel="next"` URL from a GitHub REST API Link header."""
  for part in link_header.split(","):
    pieces = [p.strip() for p in part.split(";")]
    if len(pieces) >= 2 and 'rel="next"' in pieces[1:]:
      url = pieces[0]
      if url.startswith("<") and url.endswith(">"):
        return url[1:-1]
  return None


def classify_dispatch(run: dict, jobs: list[dict], telemetry: dict | None) -> tuple[str, str]:
  """Classifies a `gemini_dispatch.yml` run into (kind, failure_stage).

  Args:
    run: Workflow run dict from GitHub API.
    jobs: Jobs list for the workflow run.
    telemetry: Parsed telemetry JSON dict, or None if no artifact was uploaded.

  Returns:
    `(kind, failure_stage)` where `kind` is `'review'`, `'investigate'`,
    `'invoke'`, or `'unknown'`, and `failure_stage` is `''`, `'review'`,
    `'dispatch'`, `'startup'`, or `'cancelled'`.
  """
  if telemetry is not None:
    kind = "review"
  else:
    ran_names = {j["name"].split(" / ")[0].strip().lower() for j in jobs if j.get("conclusion") not in ("skipped", None)}
    if "review" in ran_names:
      kind = "review"
    elif "investigate" in ran_names:
      kind = "investigate"
    elif "invoke" in ran_names:
      kind = "invoke"
    elif run.get("event") in ("pull_request", "pull_request_target"):
      # Automatic PR events in gemini_dispatch.yml only target review.
      kind = "review"
    else:
      kind = "unknown"

  conclusion = run.get("conclusion") or ""
  if conclusion == "success":
    return kind, ""
  if conclusion == "cancelled":
    return kind, "cancelled"
  if not jobs:
    return kind, "startup"

  failed_jobs = {
      j["name"].split(" / ")[0].strip().lower() for j in jobs if j.get("conclusion") in ("failure", "timed_out")
  }
  if "review" in failed_jobs:
    return kind, "review"
  if "dispatch" in failed_jobs:
    return kind, "dispatch"
  return kind, "startup"


def _summarize_cli_attempts(
    cli_attempts: list[dict] | None,
) -> tuple[int | None, int | None, int | None, float | None, float | None, str]:
  """Summarizes PR #7148 `cli_attempts` list into flat columnar fields."""
  if not cli_attempts:
    return None, None, None, None, None, ""
  api_errors = sum(int(a.get("api_errors") or 0) for a in cli_attempts if isinstance(a, dict))
  api_429 = sum(int(a.get("api_429") or 0) for a in cli_attempts if isinstance(a, dict))
  api_seconds = round(sum(float(a.get("api_seconds") or 0.0) for a in cli_attempts if isinstance(a, dict)), 1)
  tool_seconds = round(sum(float(a.get("tool_seconds") or 0.0) for a in cli_attempts if isinstance(a, dict)), 1)
  last_event = ""
  for attempt in reversed(cli_attempts):
    if isinstance(attempt, dict) and attempt.get("last_event"):
      last_event = str(attempt["last_event"])
      break
  return len(cli_attempts), api_errors, api_429, api_seconds, tool_seconds, last_event


def _as_optional_bool(value) -> bool | None:
  if isinstance(value, bool):
    return value
  return None


def build_review_row(run: dict, telemetry: dict | None, failure_stage: str) -> list:
  """Converts a workflow run + optional telemetry dict into a `COLUMNS`-ordered row."""
  tel = telemetry or {}
  tokens = tel.get("tokens") if isinstance(tel.get("tokens"), dict) else {}
  verdicts = tel.get("verdicts") if isinstance(tel.get("verdicts"), dict) else {}
  cli_attempts = tel.get("cli_attempts") if isinstance(tel.get("cli_attempts"), list) else None

  created_at = str(run.get("created_at") or "")
  day = created_at[:10]
  conclusion = str(run.get("conclusion") or "")

  outcome = tel.get("outcome")
  if not outcome:
    if conclusion == "failure":
      outcome = "failed"
    elif conclusion == "cancelled":
      outcome = "cancelled"
    elif conclusion == "success":
      outcome = "succeeded_no_telemetry"
    else:
      outcome = conclusion or "unknown"

  job_seconds = tel.get("job_seconds")
  if job_seconds is None and run.get("run_started_at") and run.get("updated_at"):
    try:
      t0 = datetime.datetime.fromisoformat(str(run["run_started_at"]).replace("Z", "+00:00"))
      t1 = datetime.datetime.fromisoformat(str(run["updated_at"]).replace("Z", "+00:00"))
      job_seconds = max(0, int((t1 - t0).total_seconds()))
    except ValueError:
      job_seconds = None

  cli_count, cli_err, cli_429, cli_api_s, cli_tool_s, cli_last = _summarize_cli_attempts(cli_attempts)

  still_open = None
  if verdicts:
    still_open = int(verdicts.get("still_open_unchanged") or 0) + int(verdicts.get("still_open_changed") or 0)

  pr_number = tel.get("pull_request")
  if pr_number is None:
    prs = run.get("pull_requests") or []
    if prs and isinstance(prs[0], dict):
      pr_number = prs[0].get("number")

  return [
      run["id"],
      int(run.get("run_attempt") or 1),
      created_at,
      day,
      pr_number,
      run.get("html_url") or "",
      run.get("event") or "",
      tel.get("trigger") or "",
      conclusion,
      outcome,
      failure_stage,
      tel.get("first_attempt") or "",
      tel.get("first_failure_type") or "",
      _as_optional_bool(tel.get("retried")),
      tel.get("retry_attempt") or "",
      tel.get("requested_mode") or "",
      tel.get("mode") or "",
      tel.get("mode_reason") or "",
      tel.get("prior_bot_reviews"),
      tel.get("delta_files"),
      tel.get("delta_lines"),
      _as_optional_bool(tel.get("partial")),
      _as_optional_bool(tel.get("timed_out")),
      tel.get("files_reviewed"),
      tel.get("files_total"),
      tel.get("findings_total"),
      tel.get("findings_posted"),
      job_seconds,
      tel.get("review_seconds"),
      cli_count,
      cli_err,
      cli_429,
      cli_api_s,
      cli_tool_s,
      cli_last,
      tokens.get("requests"),
      tokens.get("prompt"),
      tokens.get("cached"),
      tokens.get("candidates"),
      tokens.get("thoughts"),
      tokens.get("total"),
      tel.get("inline_comments"),
      tel.get("earlier_threads"),
      tel.get("thread_replies"),
      tel.get("threads_resolved"),
      verdicts.get("fixed"),
      still_open,
      verdicts.get("disputed_accept"),
      verdicts.get("disputed_reject"),
  ]


def load_existing_rows(existing_dir: Path | None) -> dict[tuple[int, int], list]:
  """Loads previously published `reviews-YYYY-MM.json` rows, remapping columns if evolved."""
  rows_by_key: dict[tuple[int, int], list] = {}
  if not existing_dir or not existing_dir.is_dir():
    return rows_by_key
  for path in sorted(existing_dir.glob("reviews-*.json")):
    if not MONTH_FILE_RE.match(path.name):
      continue
    doc = json.loads(path.read_text(encoding="utf-8"))
    table = (doc.get("tables") or {}).get("reviews") or {}
    old_cols = table.get("columns") or []
    old_rows = table.get("rows") or []
    col_index = {name: i for i, name in enumerate(old_cols)}
    for raw_row in old_rows:
      mapped = [raw_row[col_index[c]] if c in col_index and col_index[c] < len(raw_row) else None for c in COLUMNS]
      run_id = mapped[0]
      run_attempt = mapped[1] or 1
      if isinstance(run_id, int):
        rows_by_key[(run_id, int(run_attempt))] = mapped
  return rows_by_key


def parse_telemetry_zip(raw_zip: bytes) -> dict | None:
  """Extracts and parses the JSON telemetry payload from an artifact zip."""
  try:
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
      names = [n for n in zf.namelist() if n.endswith(".json")]
      if not names:
        return None
      return json.loads(zf.read(names[0]).decode("utf-8"))
  except (zipfile.BadZipFile, UnicodeDecodeError, ValueError):
    return None


def fetch_run_row(client: GitHubClient, repo: str, run: dict) -> tuple[str, list | None]:
  """Fetches jobs + telemetry artifact for one workflow run and builds its row."""
  run_id = run["id"]
  jobs = client.paginate_list(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100", "jobs")
  telemetry = None
  if client.authenticated:
    artifacts = client.paginate_list(f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100", "artifacts")
    matching = [a for a in artifacts if str(a.get("name") or "").startswith(TELEMETRY_ARTIFACT_PREFIX)]
    if matching:
      art = matching[-1]
      if not art.get("expired"):
        try:
          raw_zip = client.get_bytes(f"repos/{repo}/actions/artifacts/{art['id']}/zip")
          telemetry = parse_telemetry_zip(raw_zip)
        except GitHubAPIError as err:
          print(f"::warning::Could not download telemetry artifact for run {run_id}: {err}", file=sys.stderr)

  kind, stage = classify_dispatch(run, jobs, telemetry)
  if kind != "review":
    return kind, None
  return kind, build_review_row(run, telemetry, stage)


def list_non_skipped_runs(client: GitHubClient, repo: str, since_day: str) -> list[dict]:
  """Lists `gemini_dispatch.yml` runs since `since_day`, querying by status to avoid the 96% skipped cap."""
  seen: dict[tuple[int, int], dict] = {}
  for status in QUERY_STATUSES:
    path = f"repos/{repo}/actions/workflows/{WORKFLOW_FILE}/runs?created=>={since_day}&status={status}&per_page=100"
    for run in client.paginate_list(path, "workflow_runs"):
      key = (int(run["id"]), int(run.get("run_attempt") or 1))
      seen[key] = run
  return sorted(seen.values(), key=lambda r: (str(r.get("created_at") or ""), int(r["id"])))


def write_views(out_dir: Path, rows_by_key: dict[tuple[int, int], list], generated_at: str) -> dict:
  """Writes `reviews-YYYY-MM.json` monthly files and `meta.json` into `out_dir`."""
  out_dir.mkdir(parents=True, exist_ok=True)
  by_month: dict[str, list[list]] = defaultdict(list)
  for row in rows_by_key.values():
    day = str(row[3] or "")
    if len(day) >= 7:
      by_month[day[:7]].append(row)

  months_sorted = sorted(by_month.keys())
  month_row_counts: dict[str, dict[str, int]] = {}
  total_rows = 0
  for month in months_sorted:
    month_rows = sorted(by_month[month], key=lambda r: (str(r[2] or ""), int(r[0]), int(r[1] or 1)))
    doc = {
        "schema": 1,
        "group": "reviews",
        "month": month,
        "tables": {
            "reviews": {
                "columns": COLUMNS,
                "rows": month_rows,
            }
        },
    }
    (out_dir / f"reviews-{month}.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    month_row_counts[month] = {"reviews": len(month_rows)}
    total_rows += len(month_rows)

  meta = {
      "schema": 1,
      "generated_at": generated_at,
      "groups": {
          "reviews": {
              "months": months_sorted,
              "rows": month_row_counts,
          }
      },
      "totals": {
          "reviews": total_rows,
      },
  }
  (out_dir / "meta.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
  return meta


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Collect Gemini PR review telemetry into CI Pulse JSON views.")
  parser.add_argument("--repo", default=os.environ.get("REPOSITORY", "AI-Hypercomputer/maxtext"))
  parser.add_argument("--days", type=int, default=90, help="Lookback window in days (default: 90).")
  parser.add_argument(
      "--existing-dir",
      type=Path,
      default=None,
      help="Directory with previously published reviews-*.json for incremental merging.",
  )
  parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for meta.json and reviews-*.json.")
  parser.add_argument("--workers", type=int, default=6, help="Concurrent GitHub API fetch workers.")
  args = parser.parse_args(argv)

  token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
  client = GitHubClient(token=token)
  if not client.authenticated:
    print("::warning::No GITHUB_TOKEN set; artifact downloads will be skipped.", file=sys.stderr)

  now_utc = datetime.datetime.now(datetime.timezone.utc)
  since_day = (now_utc - datetime.timedelta(days=args.days)).strftime("%Y-%m-%d")

  rows_by_key = load_existing_rows(args.existing_dir)
  existing_count = len(rows_by_key)

  runs = list_non_skipped_runs(client, args.repo, since_day)
  to_fetch = [r for r in runs if (int(r["id"]), int(r.get("run_attempt") or 1)) not in rows_by_key]
  print(
      f"Found {len(runs)} non-skipped dispatch runs since {since_day}; "
      f"{existing_count} cached, {len(to_fetch)} new to fetch."
  )

  fetched_reviews = 0
  skipped_non_review = 0
  fetch_errors = 0
  with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
    futs = {pool.submit(fetch_run_row, client, args.repo, r): r for r in to_fetch}
    for fut in as_completed(futs):
      run = futs[fut]
      try:
        _, row = fut.result()
      except GitHubAPIError as err:
        fetch_errors += 1
        print(f"::warning::Skipping run {run['id']} after API error (will retry next tick): {err}", file=sys.stderr)
        continue
      if row is not None:
        rows_by_key[(int(run["id"]), int(run.get("run_attempt") or 1))] = row
        fetched_reviews += 1
      else:
        skipped_non_review += 1

  generated_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
  if fetched_reviews == 0 and args.existing_dir:
    existing_meta = args.existing_dir / "meta.json"
    if existing_meta.is_file():
      try:
        prev = json.loads(existing_meta.read_text(encoding="utf-8")).get("generated_at")
        if prev:
          generated_at = str(prev)
      except (OSError, ValueError):
        pass

  meta = write_views(args.out_dir, rows_by_key, generated_at)
  print(
      f"Wrote {meta['totals']['reviews']} total review rows across "
      f"{len(meta['groups']['reviews']['months'])} month(s) "
      f"(+{fetched_reviews} new reviews, {skipped_non_review} non-review skipped, {fetch_errors} errors)."
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
