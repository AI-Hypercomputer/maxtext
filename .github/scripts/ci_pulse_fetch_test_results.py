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

"""Fetches the test-result zips of recent MaxText Package Tests runs for CI Pulse.

Used by the fetch job of `.github/workflows/ci_pulse_test_results.yml`. For each
`ci_pipeline.yml` run that finished since the last successful scheduled run of
that workflow started (minus 15 minutes, and at most `--hours` back), it downloads
the `merged-test-results-<run_id>-<run_attempt>` artifact uploaded by `track_performance.yml`
when available (falling back to the per-worker `test-results-*` artifacts when
`track_performance` was skipped or the merged zip is unusable) and writes, for
the upload job to copy to the bucket:

* `<out>/<run_id>/<sha256>.zip`: an artifact's zip, byte for byte as GitHub
  serves it, named after its SHA-256 (the artifact's digest without `sha256:`).
* `<out>/<run_id>/attempt-<run_attempt>.done`: empty, once every zip of the run
  is in `<out>` or was skipped for good (expired or deleted, too big, wrong digest).

The zips are untrusted (fork pull requests make them too): they are hashed and
stored, never opened. The token goes to api.github.com only, never to the
storage host that downloads redirect to. GitHub's rate limit, or a request that
fails 3 times, stops the fetch; the runs done by then are still handed off, and
the `stopped=true` output makes the workflow fail the run, so the next run starts
from the same place and fetches the rest.
"""

import argparse
import datetime
import hashlib
import http.client
import json
import os
import pathlib
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.github.com"
# The workflow that runs this script. A fetch starts from its last successful scheduled run, minus OVERLAP for the
# runs that finished while that run was listing them.
WORKFLOW = "ci_pulse_test_results.yml"
OVERLAP = datetime.timedelta(minutes=15)
# The collector's limits; it checks the zips again when it reads them.
MAX_RUN_ARTIFACTS = 200
MAX_ARTIFACT_BYTES = 50 * 1024 * 1024
MAX_RUN_ARTIFACT_BYTES = 200 * 1024 * 1024
MAX_RUN_PAGES = 10  # GitHub lists at most 1,000 runs for a filtered query.
TRIES = 3
DIGEST = re.compile(r"sha256:([0-9a-f]{64})")


class StopFetching(Exception):
  """GitHub's rate limit, or a request that failed TRIES times: stop, and hand off what is done."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
  """Raises HTTPError for a redirect, which urllib would follow with the Authorization header."""

  def redirect_request(self, req, fp, code, msg, headers, newurl):
    return None


def build_opener():
  return urllib.request.build_opener(_NoRedirect)


def warn(message):
  print(f"::warning::{message}")


class GitHub:
  """The API calls of a fetch, each tried up to TRIES times."""

  def __init__(self, repo, token, opener=None, sleep=time.sleep):
    self.repo, self._token, self._opener, self._sleep = repo, token, opener or build_opener(), sleep

  def _open(self, url, token=None):
    headers = {"User-Agent": "maxtext-ci-pulse"}
    if token:
      headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    return self._opener.open(urllib.request.Request(url, headers=headers), timeout=60)

  def _try(self, what, action):
    """Returns action(), retrying 5xx answers and network errors; stops on GitHub's rate limit."""
    for attempt in range(1, TRIES + 1):
      try:
        return action()
      except urllib.error.HTTPError as error:
        text = error.read(1000).decode("utf-8", "replace").lower()
        out_of_requests = error.headers.get("x-ratelimit-remaining") == "0" or "rate limit" in text
        if error.code == 429 or (error.code == 403 and out_of_requests):
          raise StopFetching(f"GitHub's rate limit ({what})") from error
        if error.code < 500:
          raise
        problem = f"HTTP {error.code}"
      except (urllib.error.URLError, http.client.HTTPException, OSError) as error:  # After HTTPError, a URLError.
        problem = str(error)
      if attempt == TRIES:
        raise StopFetching(f"{what} failed {TRIES} times, last with {problem}")
      self._sleep(5 * attempt)
    raise AssertionError("unreachable")

  def get(self, path, **params):
    url = f"{API}/repos/{self.repo}/{path}?{urllib.parse.urlencode(params)}"

    def action():
      with self._open(url, self._token) as response:
        return json.load(response)

    return self._try(path, action)

  def download(self, artifact_id, dest):
    """Streams an artifact's zip to `dest`; returns (size, SHA-256), or (None, why) if it is too big or gone."""
    url = f"{API}/repos/{self.repo}/actions/artifacts/{artifact_id}/zip"

    def action():
      try:
        response = self._open(url, self._token)
      except urllib.error.HTTPError as error:
        if error.code in (404, 410):  # Expired or deleted since it was listed: skip it, not the whole fetch.
          return None, f"GitHub answered HTTP {error.code}, so it is gone"
        location = urllib.parse.urljoin(url, error.headers.get("Location") or "")
        if error.code not in (301, 302, 303, 307, 308) or not location.startswith("https://"):
          raise
        error.close()
        try:
          response = self._open(location)  # Without the token, which is for api.github.com only.
        except urllib.error.HTTPError as storage_error:  # E.g. an expired storage URL: the next try gets a new one.
          raise ConnectionError(f"the storage host answered HTTP {storage_error.code}") from storage_error
      with response, open(dest, "wb") as out:
        digest, size = hashlib.sha256(), 0
        while chunk := response.read(1024 * 1024):
          size += len(chunk)
          if size > MAX_ARTIFACT_BYTES:
            return None, f"it is over {MAX_ARTIFACT_BYTES:,} bytes"
          digest.update(chunk)
          out.write(chunk)
        return size, digest.hexdigest()

    return self._try(f"artifact {artifact_id}", action)


def lookback_start(github, now, hours):
  """Returns when the last successful scheduled run started, minus OVERLAP, but at most `hours` before `now`.

  A run that failed, or stopped early, leaves this start where it was, so the next run fetches what it missed.
  """
  floor = now - datetime.timedelta(hours=hours)
  last = github.get(f"actions/workflows/{WORKFLOW}/runs", status="success", event="schedule", branch="main", per_page=1)
  started = last["workflow_runs"][0].get("run_started_at") if last["workflow_runs"] else None
  if not started:
    return floor
  return max(floor, datetime.datetime.fromisoformat(started.replace("Z", "+00:00")) - OVERLAP)


def recent_runs(github, now, since):
  """Returns the completed ci_pipeline.yml runs last updated at or after `since`, oldest first."""
  # test-results-* artifacts are kept for 1 day, so older runs have nothing left.
  created = (now - datetime.timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")
  updated = since.strftime("%Y-%m-%dT%H:%M:%SZ")
  params = {"status": "completed", "created": f">={created}", "exclude_pull_requests": "true", "per_page": 100}
  runs = {}
  for page in range(1, MAX_RUN_PAGES + 1):
    batch = github.get("actions/workflows/ci_pipeline.yml/runs", **params, page=page)["workflow_runs"]
    # GitHub's timestamps (2026-12-17T08:10:36Z) sort as text.
    runs.update({run["id"]: run for run in batch if (run.get("updated_at") or "") >= updated})
    if len(batch) < 100:
      break
  else:
    warn(f"Read {MAX_RUN_PAGES} pages of runs, the most GitHub lists; older runs are left out.")
  return sorted(runs.values(), key=lambda run: run["updated_at"])


def _usable_digest(run_id, artifact):
  """Returns the artifact's SHA-256 hex if it can be downloaded, else None after warning."""
  digest = DIGEST.fullmatch(str(artifact.get("digest")))
  size = artifact.get("size_in_bytes")
  if artifact.get("expired"):
    warn(f"Run {run_id}: skipping {artifact['name']!r}: it has expired.")
  elif not digest:
    warn(f"Run {run_id}: skipping {artifact['name']!r}: it has no SHA-256 digest.")
  elif not isinstance(size, int) or size > min(MAX_ARTIFACT_BYTES, MAX_RUN_ARTIFACT_BYTES):
    warn(f"Run {run_id}: skipping {artifact['name']!r}: its size {size!r} is over the limit.")
  else:
    return digest.group(1)
  return None


def select(run_id, artifacts, pattern):
  """Returns usable artifacts whose name matches `pattern` as (artifact, SHA-256) pairs."""
  kept = []
  for artifact in artifacts:
    if not pattern.fullmatch(str(artifact.get("name"))):
      continue
    sha256 = _usable_digest(run_id, artifact)
    if sha256:
      kept.append((artifact, sha256))
  return kept


def _fetch_artifact(github, run_id, artifact, sha256, run_dir, partial_dir, counts):
  """Downloads and verifies one artifact zip into `run_dir`; returns True on success."""
  partial = partial_dir / f"{artifact['id']}.zip"
  size, actual = github.download(artifact["id"], partial)
  if size is not None and actual == sha256:
    os.replace(partial, run_dir / f"{sha256}.zip")
    counts["zips"] += 1
    counts["bytes"] += size
    return True
  problem = actual if size is None else f"its SHA-256 {actual} is not the listed digest"
  warn(f"Run {run_id}: skipping {artifact['name']!r}: {problem}.")
  return False


def fetch_run(github, run, out, partial_dir, counts):
  """Fetches one run's zips into `out`, then writes its marker."""
  run_id, attempt = int(run["id"]), int(run["run_attempt"])
  data = github.get(f"actions/runs/{run_id}/artifacts", per_page=100, page=1)
  artifacts = data["artifacts"]
  if data["total_count"] > MAX_RUN_ARTIFACTS:
    warn(f"Run {run_id} lists {data['total_count']} artifacts, over the limit of {MAX_RUN_ARTIFACTS}; copying none.")
    artifacts = []
  elif data["total_count"] > 100:
    artifacts += github.get(f"actions/runs/{run_id}/artifacts", per_page=100, page=2)["artifacts"]

  run_dir = out / str(run_id)
  run_dir.mkdir()
  merged = select(run_id, artifacts, re.compile(rf"merged-test-results-{run_id}-{attempt}"))
  if merged and _fetch_artifact(github, run_id, *merged[0], run_dir, partial_dir, counts):
    counts["merged_runs"] += 1
  else:
    kept = select(run_id, artifacts, re.compile(rf"test-results-.+-{run_id}"))
    run_bytes = sum(artifact["size_in_bytes"] for artifact, _ in kept)
    if run_bytes > MAX_RUN_ARTIFACT_BYTES:
      warn(f"Run {run_id} has {run_bytes:,} bytes of test results, over the limit; copying none.")
      kept = []
    zips_before = counts["zips"]
    for artifact, sha256 in kept:
      _fetch_artifact(github, run_id, artifact, sha256, run_dir, partial_dir, counts)
    if counts["zips"] > zips_before:
      counts["fallback_runs"] += 1
  (run_dir / f"attempt-{attempt}.done").touch()
  counts["runs"] += 1


def fetch(github, out, now, hours):
  """Fetches the runs since lookback_start() into the new folder `out`; returns counts for the summary."""
  out.mkdir(parents=True)
  counts = {
      "since": None,
      "runs": 0,
      "merged_runs": 0,
      "fallback_runs": 0,
      "left": 0,
      "zips": 0,
      "bytes": 0,
      "stopped": False,
  }
  try:
    since = lookback_start(github, now, hours)
    counts["since"] = since.strftime("%Y-%m-%d %H:%M UTC")
    runs = recent_runs(github, now, since)
    # Downloads wait here, outside `out`, until their digest is checked.
    with tempfile.TemporaryDirectory(dir=out.parent) as partial_dir:
      for index, run in enumerate(runs):
        counts["left"] = len(runs) - index
        fetch_run(github, run, out, pathlib.Path(partial_dir), counts)
      counts["left"] = 0
  except StopFetching as error:
    counts["stopped"] = True
    warn(f"Stopped early: {error}. What is done is still copied; then the run fails, so the next run fetches the rest.")
  if counts["fallback_runs"] and not counts["merged_runs"]:
    warn(
        f"None of the {counts['fallback_runs']} run(s) with test results had a merged-test-results artifact; "
        "all fell back to per-worker zips."
    )
  return counts


def main(argv=None):
  parser = argparse.ArgumentParser(description="Fetches the test-result zips of recent ci_pipeline.yml runs.")
  parser.add_argument("--repo", required=True, help="owner/name")
  parser.add_argument(
      "--hours",
      type=int,
      choices=range(1, 24),
      default=3,
      help="the most to look back, in hours; a fetch starts from the last successful scheduled run when that is later",
  )
  parser.add_argument("--out", type=pathlib.Path, required=True, help="a new folder for the hand-off files")
  parser.add_argument("--dry-run", action="store_true", help="only changes the summary")
  args = parser.parse_args(argv)
  github = GitHub(args.repo, os.environ["GITHUB_TOKEN"])
  try:
    counts = fetch(github, args.out, datetime.datetime.now(datetime.timezone.utc), args.hours)
  except urllib.error.HTTPError as error:  # E.g. 403: the token lacks the actions: read permission.
    print(f"::error::{error.url} answered HTTP {error.code}.")
    return 1
  files = sum(1 for path in args.out.rglob("*") if path.is_file())
  outcome = "Nothing to copy." if not files else "Not copying them (dry run)." if args.dry_run else "Copying them."
  line = (
      f"CI Pulse test results since {counts['since'] or 'an unknown start'}: {counts['runs']} runs done "
      f"({counts['merged_runs']} via merged zip, {counts['fallback_runs']} via per-worker fallback), "
      f"{counts['left']} left for a later run; {counts['zips']} zips ({counts['bytes']:,} bytes) and {counts['runs']} "
      f"markers. {outcome}"
  )
  if counts["stopped"]:
    line += " The fetch stopped early, so the run fails and the next run fetches the rest."
  print(line)
  output = f"count={files}\nstopped={'true' if counts['stopped'] else 'false'}"
  for variable, text in (("GITHUB_OUTPUT", output), ("GITHUB_STEP_SUMMARY", line)):
    if os.environ.get(variable):
      with open(os.environ[variable], "a", encoding="utf-8") as f:
        f.write(text + "\n")
  return 0


if __name__ == "__main__":
  sys.exit(main())
