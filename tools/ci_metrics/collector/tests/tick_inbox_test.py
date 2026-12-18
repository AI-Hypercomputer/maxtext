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

"""Offline tests for a tick that reads test zips from an inbox directory (`--tests-dir`).

The Cloud Run job copies the bucket's inbox, `<run_id>/<sha256>.zip` plus `<run_id>/attempt-<n>.done`, into a
directory and hands it to the tick. The tick reads the zips from there instead of downloading them, which GitHub
refuses without a token. The inbox is filled once an hour, so a finished run with no marker yet is left for a later
tick, for at most `--tests-wait-minutes`, at the cost of no request. Fake clients fail on anything a test does not
expect, so nothing here reaches GitHub.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

# The collector package's parent, so the import stays inside tools/ci_metrics.
_PACKAGE_PARENT = str(Path(__file__).resolve().parents[2])
if _PACKAGE_PARENT not in sys.path:
  sys.path.insert(0, _PACKAGE_PARENT)

from collector import junit
from collector import rows
from collector import runs
from collector import store
from collector import tick

# These tests drive the tick's private steps one at a time.
# pylint: disable=protected-access

FIXTURES = Path(__file__).resolve().parent / "fixtures"
NOW = datetime(2026, 12, 17, 9, 20, 0, tzinfo=timezone.utc)


def iso(moment: datetime) -> str:
  """Formats a moment the way GitHub does."""
  return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def finished_run(minutes_ago: float = 10, **extra: Any) -> dict[str, Any]:
  """A ci_pipeline.yml run, as the runs listing shows it, that finished a while before NOW."""
  run = {
      "id": 401,
      "status": "completed",
      "run_attempt": 1,
      "path": runs.CI_PIPELINE_PATH,
      "created_at": iso(NOW - timedelta(minutes=minutes_ago + 50)),
      "updated_at": iso(NOW - timedelta(minutes=minutes_ago)),
  }
  run.update(extra)
  return run


class BudgetClient:
  """Answers the budget question with plenty left and counts the readings. Anything else fails the test."""

  def __init__(self) -> None:
    self.remaining_hint: int | None = None
    self.budget_reads = 0

  def rate_limit(self) -> dict[str, int]:
    """Reports 60 of 60 left."""
    self.budget_reads += 1
    return {"limit": 60, "remaining": 60, "reset": 0}

  def __getattr__(self, name: str) -> Any:
    raise AssertionError(f"the tick asked the fake client for {name!r}; these tests must not reach GitHub")


class ArtifactListingClient(BudgetClient):
  """Also answers the artifacts listing of a run; a download fails the test."""

  def __init__(self, entries: list[dict[str, Any]]) -> None:
    super().__init__()
    self.entries = entries
    self.listed: list[str] = []

  def paginate(self, path: str, key: str, *, max_items: int | None = None, **params: object) -> list:
    """Returns the scripted artifacts of the run."""
    del key, max_items, params
    self.listed.append(path)
    return [dict(entry) for entry in self.entries]

  def get_bytes(self, url: str, *, max_bytes: int | None = None) -> bytes:
    """Fails: with --tests-dir nothing is downloaded."""
    raise AssertionError(f"downloaded {url} (max_bytes={max_bytes}); the zips must come from the inbox")


class InboxTickTestCase(unittest.TestCase):
  """Gives each test an empty store and an empty inbox directory."""

  def setUp(self) -> None:
    super().setUp()
    self.tmp = Path(tempfile.mkdtemp(prefix="ci-metrics-inbox-tick-"))
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    self.out = self.tmp / "store"
    self.out.mkdir()
    self.inbox = self.tmp / "inbox"
    self.inbox.mkdir()

  def make_tick(self, client: Any, **option_values: Any) -> tick.Tick:
    """Returns a tick over the empty store whose clock reads NOW."""
    row_store = store.Store(self.out)
    options = tick.Options(out=self.out, backfill_days=1, rate_floor=15, **option_values)
    subject = tick.Tick(options, client, row_store, row_store.load_state(), tick.TickReport())
    subject.now = NOW
    return subject

  def put(self, run_id: int, name: str, data: bytes = b"") -> None:
    """Writes one file into the inbox directory, as the job's copy would."""
    path = self.inbox / str(run_id) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class WaitForTestZipsTest(InboxTickTestCase):
  """A finished run whose inbox marker is missing waits, with no request, for at most the wait."""

  def setUp(self) -> None:
    super().setUp()
    patch = mock.patch.object(tick.Tick, "_collect_run")
    self.collect_run = patch.start()
    self.addCleanup(patch.stop)

  def test_a_run_with_its_marker_is_read(self):
    self.put(401, "attempt-1.done")
    subject = self.make_tick(BudgetClient(), tests_dir=self.inbox)

    self.assertTrue(subject._collect_one(finished_run()))

    self.collect_run.assert_called_once()
    self.assertEqual(subject.report.runs_waiting_for_tests, 0)

  def test_a_run_without_its_marker_waits_without_a_request(self):
    client = BudgetClient()
    subject = self.make_tick(client, tests_dir=self.inbox)

    self.assertTrue(subject._collect_one(finished_run(minutes_ago=89)))

    self.collect_run.assert_not_called()
    self.assertEqual(client.budget_reads, 0, "not even the budget is read")
    self.assertEqual(subject.report.runs_waiting_for_tests, 1)
    self.assertEqual(subject.report.runs_deferred, 0, "a finished run is not counted as running")
    self.assertEqual(subject.report.attempts_pending, 0)
    self.assertIn((401, 1), subject.state.pending, "kept in flight, so a later tick reads it")
    self.assertEqual(subject.state.pending[(401, 1)].status, "completed")
    self.assertIn(401, subject._read_this_tick, "the in-flight pass of this tick does not read it either")

  def test_a_run_waits_no_longer_than_the_wait(self):
    subject = self.make_tick(BudgetClient(), tests_dir=self.inbox)

    self.assertTrue(subject._collect_one(finished_run(minutes_ago=90)))

    self.collect_run.assert_called_once()
    self.assertEqual(subject.report.runs_waiting_for_tests, 0)

  def test_the_wait_can_be_set(self):
    # The run finished 30 minutes ago.
    for minutes, waits in ((0, False), (30, False), (31, True)):
      with self.subTest(minutes=minutes):
        self.collect_run.reset_mock()
        subject = self.make_tick(BudgetClient(), tests_dir=self.inbox, tests_wait_minutes=minutes)
        self.assertTrue(subject._collect_one(finished_run(minutes_ago=30)))
        self.assertEqual(self.collect_run.called, not waits)
        self.assertEqual(subject.report.runs_waiting_for_tests, int(waits))

  def test_only_the_marker_of_the_listed_attempt_counts(self):
    self.put(401, "attempt-1.done")
    subject = self.make_tick(BudgetClient(), tests_dir=self.inbox)

    self.assertTrue(subject._collect_one(finished_run(run_attempt=2)))

    self.collect_run.assert_not_called()
    self.assertIn((401, 2), subject.state.pending)

  def test_runs_whose_tests_are_not_read_never_wait(self):
    other_workflow = finished_run(path=".github/workflows/tpu_docker_images_pipeline.yml")
    superseded = finished_run(**{runs.SUPERSEDED_FIELD: True})
    older_than_its_artifacts = finished_run(
        created_at=iso(NOW - timedelta(hours=tick.ARTIFACT_LIFETIME_HOURS, minutes=1))
    )
    for name, listed in (
        ("other workflow", other_workflow),
        ("superseded", superseded),
        ("older than a day", older_than_its_artifacts),
    ):
      with self.subTest(name):
        self.collect_run.reset_mock()
        subject = self.make_tick(BudgetClient(), tests_dir=self.inbox)
        self.assertTrue(subject._collect_one(listed))
        self.collect_run.assert_called_once()
        self.assertEqual(subject.report.runs_waiting_for_tests, 0)

  def test_a_run_with_no_finish_time_is_read(self):
    subject = self.make_tick(BudgetClient(), tests_dir=self.inbox)

    self.assertTrue(subject._collect_one(finished_run(updated_at=None)))

    self.collect_run.assert_called_once()

  def test_without_an_inbox_nothing_waits(self):
    subject = self.make_tick(BudgetClient())

    self.assertTrue(subject._collect_one(finished_run()))

    self.collect_run.assert_called_once()
    self.assertIsNone(subject.inbox)

  def test_a_running_run_is_still_left_to_defer_running(self):
    subject = self.make_tick(BudgetClient(), tests_dir=self.inbox, defer_running=True)

    self.assertTrue(subject._collect_one(finished_run(status="in_progress")))

    self.collect_run.assert_not_called()
    self.assertEqual(subject.report.runs_deferred, 1)
    self.assertEqual(subject.report.runs_waiting_for_tests, 0)

  def test_a_waiting_run_is_read_by_the_tick_that_sees_its_marker(self):
    subject = self.make_tick(BudgetClient(), tests_dir=self.inbox)
    subject._collect_one(finished_run())
    subject.store.save_state(subject.state)

    self.put(401, "attempt-1.done")
    later = self.make_tick(BudgetClient(), tests_dir=self.inbox)
    self.assertEqual(later._pending_at_start, [401])
    self.assertTrue(later._collect_one(finished_run()))

    self.collect_run.assert_called_once()
    self.assertEqual(later.report.runs_waiting_for_tests, 0)


class HarvestFromInboxTest(InboxTickTestCase):
  """A collected run gets its suite counts and test rows from the inbox."""

  def setUp(self) -> None:
    super().setUp()
    self.run = json.loads((FIXTURES / "run.json").read_text(encoding="utf-8"))
    self.jobs = json.loads((FIXTURES / "jobs.json").read_text(encoding="utf-8"))["jobs"]
    self.run_id = self.run["id"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
      archive.write(FIXTURES / "tpu-post-training-integration-1.xml", "tpu-post-training-integration-1.xml")
    self.zip = buffer.getvalue()
    self.digest = hashlib.sha256(self.zip).hexdigest()

  def entry(self, flavor: str, worker: int, digest: str, size: int) -> dict[str, Any]:
    """One entry of the artifacts listing."""
    return {
        "name": f"test-results-{flavor}-{worker}-{self.run_id}",
        "id": worker,
        "expired": False,
        "size_in_bytes": size,
        "archive_download_url": "https://api.github.com/repos/o/r/actions/artifacts/1/zip",
        "digest": f"sha256:{digest}",
    }

  def collect(self, client: ArtifactListingClient) -> tick.Tick:
    """Collects the fixture run an hour after it was created."""
    subject = self.make_tick(client, tests_dir=self.inbox)
    subject.now = datetime(2026, 9, 1, 5, 6, 1, tzinfo=timezone.utc)
    with mock.patch.object(tick.runs, "resolve_pull_request", return_value=None):
      with mock.patch.object(tick.runs, "get_jobs", return_value=self.jobs):
        subject._collect_run(self.run, self.run_id)
    return subject

  def test_counts_and_test_rows_come_from_the_inbox(self):
    self.put(self.run_id, f"{self.digest}.zip", self.zip)
    self.put(self.run_id, "attempt-1.done")
    absent = "ab" * 32
    client = ArtifactListingClient(
        [
            self.entry("tpu-post-training-integration", 1, self.digest, len(self.zip)),
            self.entry("tpu-unit", 1, absent, 99),
        ]
    )

    subject = self.collect(client)

    self.assertEqual(client.listed, [f"actions/runs/{self.run_id}/artifacts"])
    suites = {row["suite_id"]: row for row in subject.store.read(rows.KIND_SUITE, ["2026-09"])}
    read = suites["tpu-post-training-integration"]
    self.assertIsNone(read["reason"])
    self.assertEqual((read["collected"], read["skipped"]), (9, 7), "the fixture's nine cases, seven skipped")
    self.assertEqual(suites["tpu-unit"]["reason"], junit.REASON_NOT_IN_INBOX)
    self.assertEqual(suites["tpu-unit"]["missing_workers"], [{"worker": 1, "reason": junit.REASON_NOT_IN_INBOX}])
    self.assertIsNone(suites["tpu-unit"]["collected"], "missing is None, never zero")
    tests = subject.store.read(rows.KIND_TEST, ["2026-09"])
    self.assertEqual(len(tests), 9, "the day's scheduled main run keeps every test row")
    report = subject.report
    self.assertEqual(report.runs_tests_harvested, 1)
    self.assertEqual((report.inbox_zips_read, report.inbox_zips_missing, report.inbox_files_unmatched), (1, 1, 0))
    self.assertEqual(report.problems, [])

  def test_a_forged_file_is_reported_as_matching_nothing(self):
    self.put(self.run_id, f"{self.digest}.zip", b"PK forged bytes under the real name")
    client = ArtifactListingClient([self.entry("tpu-post-training-integration", 1, self.digest, len(self.zip))])

    subject = self.collect(client)

    suites = {row["suite_id"]: row for row in subject.store.read(rows.KIND_SUITE, ["2026-09"])}
    self.assertEqual(suites["tpu-post-training-integration"]["reason"], junit.REASON_NOT_IN_INBOX)
    self.assertEqual(subject.store.read(rows.KIND_TEST, ["2026-09"]), [])
    report = subject.report
    self.assertEqual((report.inbox_zips_read, report.inbox_zips_missing, report.inbox_files_unmatched), (0, 1, 1))


class CommandLineTest(unittest.TestCase):
  """--tests-dir and --tests-wait-minutes on the command line."""

  def setUp(self) -> None:
    super().setUp()
    self.tmp = tempfile.mkdtemp(prefix="ci-metrics-inbox-cli-")
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    self.inbox = str(Path(self.tmp) / "inbox")
    Path(self.inbox).mkdir()

  def options(self, *extra: str) -> tick.Options:
    """Parses a command line with the given extra arguments."""
    return tick.build_options(tick.parse_args(["--out", str(Path(self.tmp) / "store"), *extra]))

  def test_defaults(self):
    options = self.options()
    self.assertIsNone(options.tests_dir)
    self.assertEqual(options.tests_wait_minutes, tick.DEFAULT_TESTS_WAIT_MINUTES)
    self.assertEqual(tick.DEFAULT_TESTS_WAIT_MINUTES, 90)

  def test_the_options_are_parsed(self):
    options = self.options("--tests-dir", self.inbox, "--tests-wait-minutes", "120")
    self.assertEqual(options.tests_dir, Path(self.inbox))
    self.assertEqual(options.tests_wait_minutes, 120)

  def test_tests_dir_with_skip_tests_is_a_usage_error(self):
    with self.assertRaisesRegex(tick.UsageError, r"--tests-dir .* --skip-tests"):
      self.options("--tests-dir", self.inbox, "--skip-tests")
    with contextlib.redirect_stderr(io.StringIO()) as printed:
      code = tick.main(["--out", str(Path(self.tmp) / "store"), "--tests-dir", self.inbox, "--skip-tests"])
    self.assertEqual(code, tick.EXIT_USAGE)
    self.assertIn("--skip-tests", printed.getvalue())

  def test_impossible_values_are_usage_errors(self):
    for extra in (
        ("--tests-dir", str(Path(self.tmp) / "absent")),
        ("--tests-dir", ""),
        ("--tests-wait-minutes", "30"),
        ("--tests-dir", self.inbox, "--tests-wait-minutes", "-1"),
        ("--tests-dir", self.inbox, "--tests-wait-minutes", str(tick.ARTIFACT_LIFETIME_HOURS * 60 + 1)),
    ):
      with self.subTest(extra=extra):
        with self.assertRaises(tick.UsageError):
          self.options(*extra)

  def test_the_report_names_the_inbox_counts_only_with_the_option(self):
    report = tick.TickReport(inbox_zips_read=54, inbox_zips_missing=2, inbox_files_unmatched=3, runs_waiting_for_tests=4)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
      tick.print_report(report, self.options("--tests-dir", self.inbox))
    self.assertIn("Test zips from the inbox   54 read, 2 missing, 3 file(s) that matched nothing", printed.getvalue())
    self.assertIn("Runs waiting for tests     4, left for a later tick: no inbox marker yet", printed.getvalue())

    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
      tick.print_report(report, self.options())
    self.assertNotIn("Test zips from the inbox", printed.getvalue())
    self.assertNotIn("Runs waiting for tests", printed.getvalue())

  def test_the_summary_line_names_the_inbox_counts(self):
    report = tick.TickReport(inbox_zips_read=54, inbox_zips_missing=2, inbox_files_unmatched=3, runs_waiting_for_tests=4)
    line = tick.summary_line(report, self.options("--tests-dir", self.inbox))
    self.assertIn(" | inbox: 54 zip(s) read, 2 missing, 3 unmatched | 4 run(s) waiting for tests", line)
    self.assertNotIn("inbox:", tick.summary_line(report, self.options()))


if __name__ == "__main__":
  unittest.main()
