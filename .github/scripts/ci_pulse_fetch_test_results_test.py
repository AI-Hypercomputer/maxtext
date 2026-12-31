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

"""Tests for ci_pulse_fetch_test_results.py against a fake GitHub API, without network.

Run with `python3 .github/scripts/ci_pulse_fetch_test_results_test.py`.
Uses Python standard library only so it runs without installing dependencies.
"""

import contextlib
import datetime
import email.message
import hashlib
import http.server
import importlib.util
import io
import json
import os
import pathlib
import re
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from unittest import mock

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("fetch", _SCRIPTS_DIR / "ci_pulse_fetch_test_results.py")
fetch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch)

REPO, TOKEN = "AI-Hypercomputer/maxtext", "test-token"
NOW = datetime.datetime(2026, 12, 17, 9, 5, tzinfo=datetime.timezone.utc)
API = f"https://api.github.com/repos/{REPO}/actions"
BLOB = "https://blob.example.net"


def http_error(url, code, headers=None, body=b""):
  message = email.message.Message()
  for key, value in (headers or {}).items():
    message[key] = value
  return urllib.error.HTTPError(url, code, "error", message, io.BytesIO(body))


class FakeGitHub:
  """Stands in for the urllib opener, so it sees each request as sent, token included."""

  def __init__(self):
    self.runs, self.artifacts, self.blobs, self.failures, self.requests = [], {}, {}, [], []
    self.last_success = []  # The fetch workflow's last successful scheduled run, if any.

  def set_last_success(self, minutes_ago):
    """Makes the fetch workflow's last successful scheduled run one that started `minutes_ago` before NOW."""
    started = (NOW - datetime.timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    self.last_success = [{"id": 1, "run_started_at": started}]

  def add_run(self, run_id, minutes_ago, attempt=1, now=NOW):
    """Adds a completed run, last updated `minutes_ago` before `now`, at the top of the list."""
    updated = (now - datetime.timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    self.runs.insert(0, {"id": run_id, "run_attempt": attempt, "status": "completed", "updated_at": updated})
    self.artifacts.setdefault(run_id, [])

  def add_artifact(self, run_id, artifact_id, name, body=b"zip", **overrides):
    """Adds an artifact whose zip is `body`, listed with its true size and digest unless overridden."""
    digest = "sha256:" + hashlib.sha256(body).hexdigest()
    artifact = {"id": artifact_id, "name": name, "size_in_bytes": len(body), "expired": False, "digest": digest}
    self.artifacts[run_id].append({**artifact, **overrides})
    self.blobs[artifact_id] = body

  def open(self, request, timeout=None):
    """Answers like urllib: returns a response, or raises HTTPError."""
    del timeout
    url, auth = request.full_url, request.get_header("Authorization")
    self.requests.append((url, auth))
    for index, (prefix, error) in enumerate(self.failures):
      if url.startswith(prefix):
        del self.failures[index]
        raise error
    if url.startswith(BLOB):
      return io.BytesIO(self.blobs[int(urllib.parse.urlsplit(url).path.strip("/"))])
    assert auth == f"Bearer {TOKEN}", url
    path, _, query = url.removeprefix(API).partition("?")
    page = int(dict(urllib.parse.parse_qsl(query)).get("page", 1))
    if path == "/workflows/ci_pulse_test_results.yml/runs":
      return io.BytesIO(json.dumps({"workflow_runs": self.last_success}).encode())
    if path == "/workflows/ci_pipeline.yml/runs":
      return io.BytesIO(json.dumps({"workflow_runs": self.runs[(page - 1) * 100 : page * 100]}).encode())
    if match := re.fullmatch(r"/runs/(\d+)/artifacts", path):
      items = self.artifacts[int(match.group(1))]
      return io.BytesIO(
          json.dumps({"total_count": len(items), "artifacts": items[(page - 1) * 100 : page * 100]}).encode()
      )
    if match := re.fullmatch(r"/artifacts/(\d+)/zip", path):
      raise http_error(url, 302, {"Location": f"{BLOB}/{match.group(1)}?sig=secret"})
    raise AssertionError(url)


def zip_name(body):
  return hashlib.sha256(body).hexdigest() + ".zip"


class FetchTest(unittest.TestCase):
  """Tests fetches into a temporary folder."""

  def setUp(self):
    super().setUp()
    self.github = FakeGitHub()
    self.out = pathlib.Path(tempfile.mkdtemp()) / "out"
    self.addCleanup(shutil.rmtree, self.out.parent)
    self.log = ""

  def fetch(self, hours=3):
    with contextlib.redirect_stdout(io.StringIO()) as log:
      counts = fetch.fetch(fetch.GitHub(REPO, TOKEN, self.github, sleep=lambda _: None), self.out, NOW, hours)
    self.log = log.getvalue()
    return counts

  def assert_files(self, expected):
    files = sorted(path.relative_to(self.out).as_posix() for path in self.out.rglob("*") if path.is_file())
    self.assertEqual(files, sorted(expected))

  def downloads(self):
    return [url for url, _ in self.github.requests if url.endswith("/zip")]

  def query(self, path):
    """Returns the parameters of the first request to `path`."""
    url = next(url for url, _ in self.github.requests if urllib.parse.urlsplit(url).path.endswith(path))
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))

  def test_starts_from_the_last_successful_scheduled_run(self):
    self.github.set_last_success(minutes_ago=60)
    self.github.add_run(101, minutes_ago=80)  # Before the start: the last successful run fetched it.
    self.github.add_run(102, minutes_ago=70)  # In the 15 minutes of overlap.
    self.github.add_run(103, minutes_ago=10)
    counts = self.fetch()
    self.assert_files(["102/attempt-1.done", "103/attempt-1.done"])
    self.assertEqual(counts["since"], "2026-12-17 07:50 UTC")
    query = self.query("/workflows/ci_pulse_test_results.yml/runs")
    self.assertEqual(query, {"status": "success", "event": "schedule", "branch": "main", "per_page": "1"})

  def test_starts_at_most_hours_back(self):
    self.github.set_last_success(minutes_ago=5 * 60)  # E.g. after 4 failed runs.
    self.github.add_run(101, minutes_ago=4 * 60)
    self.github.add_run(102, minutes_ago=2 * 60)
    counts = self.fetch(hours=3)
    self.assert_files(["102/attempt-1.done"])
    self.assertEqual(counts["since"], "2026-12-17 06:05 UTC")

  def test_layout_and_markers(self):
    self.github.add_run(101, minutes_ago=30)
    self.github.add_artifact(101, 1, "test-results-cpu-unit-1-101", b"one")
    self.github.add_artifact(101, 2, "test-results-tpu-integration-2-101", b"two")
    self.github.add_artifact(101, 3, "maxtext-wheel")
    self.github.add_artifact(101, 4, "ci-test-metadata-101")
    self.github.add_run(102, minutes_ago=20, attempt=2)  # No test results: a marker only.
    self.github.add_run(103, minutes_ago=4 * 60)  # Before the lookback.
    counts = self.fetch()
    self.assert_files(["101/attempt-1.done", f"101/{zip_name(b'one')}", f"101/{zip_name(b'two')}", "102/attempt-2.done"])
    self.assertEqual((self.out / "101" / zip_name(b"one")).read_bytes(), b"one")
    self.assertEqual((self.out / "101" / "attempt-1.done").read_bytes(), b"")
    self.assertEqual(self.downloads(), [f"{API}/artifacts/1/zip", f"{API}/artifacts/2/zip"])
    self.assertEqual(
        counts,
        {
            "since": "2026-12-17 06:05 UTC",
            "runs": 2,
            "merged_runs": 0,
            "fallback_runs": 1,
            "left": 0,
            "zips": 2,
            "bytes": 6,
            "stopped": False,
        },
    )
    self.assertEqual(os.listdir(self.out.parent), ["out"])  # The partial downloads are gone.
    query = self.query("/workflows/ci_pipeline.yml/runs")
    self.assertEqual((query["status"], query["created"]), ("completed", ">=2026-12-16T09:05:00Z"))
    # The upload job copies exactly these paths.
    workflow = (_SCRIPTS_DIR.parent / "workflows" / "ci_pulse_test_results.yml").read_text(encoding="utf-8")
    pattern = re.compile(re.search(r"allowed='(.+?)'", workflow).group(1))
    for path in [p.relative_to(self.out).as_posix() for p in self.out.rglob("*") if p.is_file()]:
      self.assertRegex(path, pattern)
    for path in ("1/" + "A" * 64 + ".zip", "1/attempt-.done", "../1/attempt-1.done", "1/2/attempt-1.done"):
      self.assertNotRegex(path, pattern)

  def test_keeps_only_the_runs_usable_test_results(self):
    self.github.add_run(101, minutes_ago=30)
    self.github.add_artifact(101, 1, "test-results-cpu-unit-1-101", b"good")
    self.github.add_artifact(101, 2, "test-results-cpu-unit-1-1011")  # Another run's.
    self.github.add_artifact(101, 3, "test-results--101")
    self.github.add_artifact(101, 4, "xtest-results-cpu-unit-1-101")
    self.github.add_artifact(101, 5, "test-results-cpu-unit-2-101", expired=True)
    self.github.add_artifact(101, 6, "test-results-cpu-unit-3-101", digest=None)
    self.github.add_artifact(101, 7, "test-results-cpu-unit-4-101", digest="sha256:" + "A" * 64)
    self.github.add_artifact(101, 8, "test-results-cpu-unit-5-101", size_in_bytes=fetch.MAX_ARTIFACT_BYTES + 1)
    self.fetch()
    self.assert_files(["101/attempt-1.done", f"101/{zip_name(b'good')}"])
    self.assertEqual(self.downloads(), [f"{API}/artifacts/1/zip"])
    # 4 unusable per-worker artifacts + 1 per-fetch warning because no run had a merged zip.
    self.assertEqual(self.log.count("::warning::"), 5)

  def test_digest_mismatch_skips_the_zip(self):
    self.github.add_run(101, minutes_ago=30)
    self.github.add_artifact(101, 1, "test-results-cpu-unit-1-101", b"served", digest="sha256:" + "0" * 64)
    self.fetch()
    self.assert_files(["101/attempt-1.done"])
    self.assertIn("not the listed digest", self.log)

  def test_artifact_gone_since_it_was_listed_skips_only_that_zip(self):
    self.github.add_run(101, minutes_ago=30)
    self.github.add_artifact(101, 1, "test-results-cpu-unit-1-101", b"gone")
    self.github.add_artifact(101, 2, "test-results-cpu-unit-2-101", b"kept")
    self.github.failures.append((f"{API}/artifacts/1/zip", http_error(f"{API}/artifacts/1/zip", 410)))
    counts = self.fetch()
    self.assert_files(["101/attempt-1.done", f"101/{zip_name(b'kept')}"])
    self.assertEqual(counts["zips"], 1)
    self.assertIn("HTTP 410", self.log)

  def test_redirect_is_followed_without_the_token(self):
    self.github.add_run(101, minutes_ago=30)
    self.github.add_artifact(101, 7, "test-results-cpu-unit-1-101")
    self.fetch()
    self.assertEqual(
        self.github.requests[-2:], [(f"{API}/artifacts/7/zip", f"Bearer {TOKEN}"), (f"{BLOB}/7?sig=secret", None)]
    )

  def test_real_opener_does_not_follow_redirects(self):
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
      """Redirects every request to /next."""

      def do_GET(self):  # pylint: disable=invalid-name
        seen.append((self.path, self.headers.get("Authorization")))
        self.send_response(302)
        self.send_header("Location", "/next")
        self.send_header("Content-Length", "0")
        self.end_headers()

      def log_message(self, *args):
        del args

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    self.addCleanup(server.server_close)
    self.addCleanup(server.shutdown)
    request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/start", headers={"Authorization": "x"})
    with self.assertRaises(urllib.error.HTTPError) as caught:
      fetch.build_opener().open(request, timeout=10)
    caught.exception.close()
    self.assertEqual((caught.exception.code, seen), (302, [("/start", "x")]))

  def test_size_caps(self):
    self.github.add_run(101, minutes_ago=50)
    for artifact_id in range(1, fetch.MAX_RUN_ARTIFACTS + 2):
      self.github.add_artifact(101, artifact_id, f"test-results-cpu-unit-{artifact_id}-101")
    self.github.add_run(102, minutes_ago=40)
    self.github.add_artifact(102, 1001, "test-results-cpu-unit-1-102", b"a" * 6)
    self.github.add_artifact(102, 1002, "test-results-cpu-unit-2-102", b"b" * 6)
    self.github.add_run(103, minutes_ago=30)
    self.github.add_artifact(103, 1003, "test-results-cpu-unit-1-103", b"c" * 11, size_in_bytes=5)  # Larger than listed.
    with mock.patch.object(fetch, "MAX_RUN_ARTIFACT_BYTES", 10), mock.patch.object(fetch, "MAX_ARTIFACT_BYTES", 10):
      self.fetch()
    # Each run is complete, with no zip to copy.
    self.assert_files(["101/attempt-1.done", "102/attempt-1.done", "103/attempt-1.done"])
    self.assertEqual(self.downloads(), [f"{API}/artifacts/1003/zip"])
    for message in ("201 artifacts, over the limit", "12 bytes of test results", "it is over 10 bytes"):
      self.assertIn(message, self.log)

  def test_retries_then_stops_on_the_rate_limit_keeping_what_is_done(self):
    self.github.add_run(101, minutes_ago=30)
    self.github.add_artifact(101, 1, "test-results-cpu-unit-1-101", b"done")
    self.github.add_run(102, minutes_ago=20)
    self.github.failures = [
        (f"{API}/workflows/ci_pipeline.yml/", http_error(API, 502)),
        (BLOB, urllib.error.URLError("connection reset")),
        (f"{API}/runs/102/", http_error(API, 403, {"x-ratelimit-remaining": "0"})),
    ]
    counts = self.fetch()
    self.assert_files(["101/attempt-1.done", f"101/{zip_name(b'done')}"])
    self.assertEqual((counts["runs"], counts["left"], counts["stopped"]), (1, 1, True))
    self.assertIn("rate limit", self.log)

  def test_stopping_before_the_run_list_is_a_stop_too(self):
    # Otherwise the run would succeed with nothing fetched, and the next run would start after the missed runs.
    self.github.add_run(101, minutes_ago=30)
    self.github.failures = [(f"{API}/workflows/ci_pulse_test_results.yml/", http_error(API, 429))]
    counts = self.fetch()
    self.assert_files([])
    self.assertEqual((counts["since"], counts["runs"], counts["stopped"]), (None, 0, True))

  def test_main_writes_the_count_and_fails_on_a_rejected_token(self):
    # main() reads the real clock, so this run is dated from it rather than from NOW.
    self.github.add_run(101, minutes_ago=30, now=datetime.datetime.now(datetime.timezone.utc))
    self.github.add_artifact(101, 1, "test-results-cpu-unit-1-101")
    output = self.out.parent / "output"
    env = {"GITHUB_TOKEN": TOKEN, "GITHUB_OUTPUT": str(output)}
    with mock.patch.dict(os.environ, env), mock.patch.object(fetch, "build_opener", return_value=self.github):
      with contextlib.redirect_stdout(io.StringIO()):
        self.assertEqual(fetch.main(["--repo", REPO, "--hours", "23", "--out", str(self.out), "--dry-run"]), 0)
      self.assertEqual(output.read_text(encoding="utf-8"), "count=2\nstopped=false\n")
      self.github.failures = [(f"{API}/workflows/", http_error(API, 403, body=b"Resource not accessible"))]
      with contextlib.redirect_stdout(io.StringIO()) as log:
        self.assertEqual(fetch.main(["--repo", REPO, "--out", str(self.out.parent / "again")]), 1)
    self.assertIn("answered HTTP 403", log.getvalue())

  def test_prefers_merged_artifact_over_per_worker_zips(self):
    self.github.add_run(101, minutes_ago=30)
    self.github.add_artifact(101, 1, "test-results-cpu-unit-1-101", b"worker1")
    self.github.add_artifact(101, 2, "test-results-cpu-unit-2-101", b"worker2")
    self.github.add_artifact(101, 3, "merged-test-results-101-1", b"all-workers")
    self.github.add_artifact(101, 4, "merged-test-results-1011-1", b"other-run")
    self.github.add_artifact(101, 5, "merged-test-results-101", b"no-attempt")
    counts = self.fetch()
    self.assert_files(["101/attempt-1.done", f"101/{zip_name(b'all-workers')}"])
    self.assertEqual(self.downloads(), [f"{API}/artifacts/3/zip"])
    self.assertEqual(
        (counts["runs"], counts["merged_runs"], counts["fallback_runs"], counts["zips"], counts["bytes"]),
        (1, 1, 0, 1, len(b"all-workers")),
    )
    self.assertEqual(self.log, "")

  def test_rerun_attempt_ignores_stale_merged_artifact_from_earlier_attempt(self):
    # Attempt 2 where attempt 1 uploaded merged-test-results-101-1 (and track_performance did not re-run):
    # must ignore attempt 1's merged zip and fall back to attempt 2's per-worker zips.
    self.github.add_run(101, minutes_ago=40, attempt=2)
    self.github.add_artifact(101, 1, "merged-test-results-101-1", b"stale-attempt-1")
    self.github.add_artifact(101, 2, "merged-test-results-101", b"stale-no-attempt")
    self.github.add_artifact(101, 3, "test-results-cpu-unit-1-101", b"fresh-attempt-2")
    # Attempt 2 where track_performance did upload merged-test-results-102-2: must pick attempt 2's zip.
    self.github.add_run(102, minutes_ago=30, attempt=2)
    self.github.add_artifact(102, 4, "merged-test-results-102-1", b"stale-102-attempt-1")
    self.github.add_artifact(102, 5, "merged-test-results-102-2", b"fresh-102-attempt-2")
    self.github.add_artifact(102, 6, "test-results-cpu-unit-1-102", b"worker-102")
    counts = self.fetch()
    self.assert_files(
        [
            "101/attempt-2.done",
            f"101/{zip_name(b'fresh-attempt-2')}",
            "102/attempt-2.done",
            f"102/{zip_name(b'fresh-102-attempt-2')}",
        ]
    )
    self.assertEqual(self.downloads(), [f"{API}/artifacts/3/zip", f"{API}/artifacts/5/zip"])
    self.assertEqual((counts["runs"], counts["merged_runs"], counts["fallback_runs"]), (2, 1, 1))

  def test_falls_back_to_per_worker_zips_when_merged_is_unusable(self):
    self.github.add_run(101, minutes_ago=40)
    self.github.add_artifact(101, 1, "merged-test-results-101-1", b"exp", expired=True)
    self.github.add_artifact(101, 2, "test-results-cpu-unit-1-101", b"w1")
    self.github.add_run(102, minutes_ago=30)
    self.github.add_artifact(102, 3, "merged-test-results-102-1", b"nodig", digest=None)
    self.github.add_artifact(102, 4, "test-results-cpu-unit-1-102", b"w2")
    self.github.add_run(103, minutes_ago=20)
    self.github.add_artifact(103, 5, "merged-test-results-103-1", b"big", size_in_bytes=fetch.MAX_ARTIFACT_BYTES + 1)
    self.github.add_artifact(103, 6, "test-results-cpu-unit-1-103", b"w3")
    self.fetch()
    self.assert_files(
        [
            "101/attempt-1.done",
            f"101/{zip_name(b'w1')}",
            "102/attempt-1.done",
            f"102/{zip_name(b'w2')}",
            "103/attempt-1.done",
            f"103/{zip_name(b'w3')}",
        ]
    )
    self.assertEqual(self.downloads(), [f"{API}/artifacts/2/zip", f"{API}/artifacts/4/zip", f"{API}/artifacts/6/zip"])
    # 3 unusable merged artifacts + 1 per-fetch warning because no run used a merged zip.
    self.assertEqual(self.log.count("::warning::"), 4)
    self.assertIn("None of the 3 run(s) with test results had a merged-test-results artifact", self.log)

  def test_falls_back_to_per_worker_zips_when_merged_download_fails(self):
    self.github.add_run(101, minutes_ago=30)
    self.github.add_artifact(101, 1, "merged-test-results-101-1", b"gone")
    self.github.add_artifact(101, 2, "test-results-cpu-unit-1-101", b"fallback1")
    self.github.add_run(102, minutes_ago=20)
    self.github.add_artifact(102, 3, "merged-test-results-102-1", b"corrupt", digest="sha256:" + "0" * 64)
    self.github.add_artifact(102, 4, "test-results-cpu-unit-1-102", b"fallback2")
    self.github.failures = [(f"{API}/artifacts/1/zip", http_error(f"{API}/artifacts/1/zip", 410))]
    self.fetch()
    self.assert_files(
        [
            "101/attempt-1.done",
            f"101/{zip_name(b'fallback1')}",
            "102/attempt-1.done",
            f"102/{zip_name(b'fallback2')}",
        ]
    )
    self.assertEqual(
        self.downloads(),
        [f"{API}/artifacts/1/zip", f"{API}/artifacts/2/zip", f"{API}/artifacts/3/zip", f"{API}/artifacts/4/zip"],
    )
    self.assertIn("HTTP 410", self.log)
    self.assertIn("not the listed digest", self.log)

  def test_merged_artifact_name_does_not_match_track_performance_download_pattern(self):
    # A re-run of track_performance downloads `pattern: test-results-*-<run_id>`; the merged upload
    # must use a distinct prefix (including run_attempt so re-runs never fetch a stale attempt-1 zip),
    # and must gate on `success()` (never `!cancelled()`) so a failed download never uploads partial XMLs.
    track = (_SCRIPTS_DIR.parent / "workflows" / "track_performance.yml").read_text(encoding="utf-8")
    dl = re.search(r"pattern:\s*(\S+)", track).group(1)
    up = re.search(r"name:\s*(merged-test-results-.+)", track).group(1).strip()
    self.assertFalse(up.startswith(dl.split("*")[0]))
    self.assertEqual(up, "merged-test-results-${{ github.run_id }}-${{ github.run_attempt }}")
    step = re.search(r"- name: Upload merged test results\n(.*?)\n\s*- name:", track, re.DOTALL).group(1)
    if_line = re.search(r"^\s*if:\s*(.+)$", step, re.MULTILINE).group(1)
    self.assertIn("success()", if_line)
    self.assertNotIn("!cancelled()", if_line)

  def test_summary_and_warning_for_merged_and_fallback_runs(self):
    now = datetime.datetime.now(datetime.timezone.utc)
    # 1. Mixed fetch (1 merged + 1 fallback + 1 empty): summary breaks down counts and emits no warning.
    self.github.add_run(101, minutes_ago=40, now=now)
    self.github.add_artifact(101, 1, "merged-test-results-101-1", b"merged")
    self.github.add_run(102, minutes_ago=30, now=now)
    self.github.add_artifact(102, 2, "test-results-cpu-unit-1-102", b"worker")
    self.github.add_run(103, minutes_ago=20, now=now)  # No test artifacts at all.
    summary = self.out.parent / "summary_mixed"
    env = {"GITHUB_TOKEN": TOKEN, "GITHUB_STEP_SUMMARY": str(summary)}
    with mock.patch.dict(os.environ, env), mock.patch.object(fetch, "build_opener", return_value=self.github):
      with contextlib.redirect_stdout(io.StringIO()) as log:
        self.assertEqual(fetch.main(["--repo", REPO, "--hours", "23", "--out", str(self.out / "mixed")]), 0)
    self.assertIn("3 runs done (1 via merged zip, 1 via per-worker fallback)", summary.read_text(encoding="utf-8"))
    self.assertNotIn("::warning::", log.getvalue())

    # 2. All-fallback fetch (2 per-worker fallback runs, 0 merged): emits exactly 1 warning for the fetch.
    fallback_gh = FakeGitHub()
    fallback_gh.add_run(201, minutes_ago=30, now=now)
    fallback_gh.add_artifact(201, 1, "test-results-cpu-unit-1-201", b"w1")
    fallback_gh.add_run(202, minutes_ago=20, now=now)
    fallback_gh.add_artifact(202, 2, "test-results-cpu-unit-1-202", b"w2")
    with (
        mock.patch.dict(os.environ, {"GITHUB_TOKEN": TOKEN}),
        mock.patch.object(fetch, "build_opener", return_value=fallback_gh),
    ):
      with contextlib.redirect_stdout(io.StringIO()) as log:
        self.assertEqual(fetch.main(["--repo", REPO, "--hours", "23", "--out", str(self.out / "fallback")]), 0)
    self.assertIn("2 runs done (0 via merged zip, 2 via per-worker fallback)", log.getvalue())
    self.assertEqual(log.getvalue().count("::warning::"), 1)
    self.assertIn("None of the 2 run(s) with test results had a merged-test-results artifact", log.getvalue())

    # 3. Empty-only fetch (runs with no test artifacts at all): does not emit a false-alarm warning.
    empty_gh = FakeGitHub()
    empty_gh.add_run(301, minutes_ago=20, now=now)
    with (
        mock.patch.dict(os.environ, {"GITHUB_TOKEN": TOKEN}),
        mock.patch.object(fetch, "build_opener", return_value=empty_gh),
    ):
      with contextlib.redirect_stdout(io.StringIO()) as log:
        self.assertEqual(fetch.main(["--repo", REPO, "--hours", "23", "--out", str(self.out / "empty")]), 0)
    self.assertIn("1 runs done (0 via merged zip, 0 via per-worker fallback)", log.getvalue())
    self.assertNotIn("::warning::", log.getvalue())

  def test_main_reports_a_fetch_that_stopped_early(self):
    self.github.failures = [(f"{API}/workflows/", http_error(API, 403, {"x-ratelimit-remaining": "0"}))]
    output = self.out.parent / "output"
    env = {"GITHUB_TOKEN": TOKEN, "GITHUB_OUTPUT": str(output)}
    with mock.patch.dict(os.environ, env), mock.patch.object(fetch, "build_opener", return_value=self.github):
      with contextlib.redirect_stdout(io.StringIO()) as log:
        self.assertEqual(fetch.main(["--repo", REPO, "--out", str(self.out)]), 0)  # The hand-off still runs.
    self.assertEqual(output.read_text(encoding="utf-8"), "count=0\nstopped=true\n")
    self.assertIn("stopped early, so the run fails", log.getvalue())


if __name__ == "__main__":
  unittest.main()
