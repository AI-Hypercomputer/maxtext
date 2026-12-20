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

"""Tests for collect_review_metrics.py. Run with `python3 .github/scripts/collect_review_metrics_test.py`."""

import importlib.util
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock
import urllib.request
import zipfile

_SPEC = importlib.util.spec_from_file_location(
    "collect_review_metrics", pathlib.Path(__file__).with_name("collect_review_metrics.py")
)
collector = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(collector)

COL = {name: i for i, name in enumerate(collector.COLUMNS)}


def _run(run_id=100, conclusion="success", event="pull_request", created_at="2026-12-15T10:00:00Z", **extra):
  """Builds a minimal workflow run dict for unit tests."""
  base = {
      "id": run_id,
      "run_attempt": 1,
      "event": event,
      "conclusion": conclusion,
      "created_at": created_at,
      "run_started_at": "2026-12-15T10:00:05Z",
      "updated_at": "2026-12-15T10:05:05Z",
      "html_url": f"https://github.com/AI-Hypercomputer/maxtext/actions/runs/{run_id}",
  }
  base.update(extra)
  return base


class ClassifyDispatchTest(unittest.TestCase):

  def test_telemetry_always_classifies_as_review(self):
    kind, stage = collector.classify_dispatch(_run(event="issue_comment"), [], {"outcome": "posted"})
    self.assertEqual((kind, stage), ("review", ""))

  def test_excludes_investigate_and_invoke_runs(self):
    jobs_inv = [
        {"name": "dispatch", "conclusion": "success"},
        {"name": "investigate / run", "conclusion": "failure"},
    ]
    kind_inv, _ = collector.classify_dispatch(_run(conclusion="failure", event="issue_comment"), jobs_inv, None)
    self.assertEqual(kind_inv, "investigate")

    jobs_cmd = [{"name": "dispatch", "conclusion": "success"}, {"name": "invoke", "conclusion": "success"}]
    self.assertEqual(collector.classify_dispatch(_run(event="issue_comment"), jobs_cmd, None)[0], "invoke")

  def test_failure_stages_without_telemetry(self):
    # 0 jobs -> startup failure (pull_request event still maps to review).
    self.assertEqual(collector.classify_dispatch(_run(conclusion="failure"), [], None), ("review", "startup"))

    # dispatch failed before review ran.
    jobs_disp = [{"name": "dispatch", "conclusion": "failure"}, {"name": "review", "conclusion": "skipped"}]
    self.assertEqual(collector.classify_dispatch(_run(conclusion="failure"), jobs_disp, None), ("review", "dispatch"))

    # review job itself failed.
    jobs_rev = [{"name": "dispatch", "conclusion": "success"}, {"name": "review / review", "conclusion": "failure"}]
    self.assertEqual(collector.classify_dispatch(_run(conclusion="failure"), jobs_rev, None), ("review", "review"))

    # timed_out review job without telemetry still maps to review stage.
    jobs_to = [{"name": "dispatch", "conclusion": "success"}, {"name": "review / review", "conclusion": "timed_out"}]
    self.assertEqual(collector.classify_dispatch(_run(conclusion="timed_out"), jobs_to, None), ("review", "review"))

    # cancelled run.
    self.assertEqual(collector.classify_dispatch(_run(conclusion="cancelled"), jobs_rev, None), ("review", "cancelled"))


class BuildReviewRowTest(unittest.TestCase):

  def test_schema_v1_posted_row(self):
    tel = {
        "schema_version": 1,
        "pull_request": 7016,
        "run_attempt": 1,
        "trigger": "pull_request.opened",
        "requested_mode": "full",
        "mode": "full",
        "mode_reason": "review explicitly requested",
        "prior_bot_reviews": 1,
        "delta_files": 3,
        "delta_lines": 120,
        "earlier_threads": 2,
        "outcome": "posted",
        "first_attempt": "failure",
        "first_failure_type": "unavailable",
        "retried": True,
        "retry_attempt": "success",
        "inline_comments": 4,
        "verdicts": {"fixed": 1, "still_open_unchanged": 1, "still_open_changed": 2, "disputed_accept": 1},
        "thread_replies": 2,
        "threads_resolved": 1,
        "job_seconds": 310,
        "review_seconds": 300,
        "tokens": {"requests": 20, "prompt": 1000, "cached": 800, "candidates": 100, "thoughts": 50, "total": 1150},
    }
    row = collector.build_review_row(_run(run_id=42), tel, "")
    self.assertEqual(len(row), len(collector.COLUMNS))
    self.assertEqual(row[COL["run_id"]], 42)
    self.assertEqual(row[COL["pr"]], 7016)
    self.assertEqual(row[COL["outcome"]], "posted")
    self.assertTrue(row[COL["retried"]])
    self.assertEqual(row[COL["v_fixed"]], 1)
    self.assertEqual(row[COL["v_still_open"]], 3)
    self.assertEqual(row[COL["v_disputed_accept"]], 1)
    self.assertEqual(row[COL["tokens_cached"]], 800)
    self.assertIsNone(row[COL["partial"]])
    self.assertIsNone(row[COL["cli_attempts_count"]])

  def test_schema_v2_cli_attempts_and_phase1_partial_fields(self):
    tel = {
        "schema_version": 2,
        "pull_request": 7148,
        "outcome": "posted",
        "partial": True,
        "timed_out": True,
        "files_reviewed": 6,
        "files_total": 10,
        "findings_total": 5,
        "findings_posted": 4,
        "first_failure_type": "timed_out",
        "cli_attempts": [
            {
                "api_requests": 10,
                "api_calls": 9,
                "api_errors": 2,
                "api_429": 2,
                "api_seconds": 40.2,
                "tool_seconds": 5.1,
                "last_event": "api_error",
            },
            {
                "api_requests": 8,
                "api_calls": 7,
                "api_errors": 1,
                "api_429": 1,
                "api_seconds": 55.3,
                "tool_seconds": 12.4,
                "last_event": "api_request",
            },
        ],
    }
    row = collector.build_review_row(_run(run_id=99), tel, "")
    self.assertEqual(row[COL["outcome"]], "posted")
    self.assertTrue(row[COL["partial"]])
    self.assertTrue(row[COL["timed_out"]])
    self.assertEqual(row[COL["files_reviewed"]], 6)
    self.assertEqual(row[COL["files_total"]], 10)
    self.assertEqual(row[COL["findings_total"]], 5)
    self.assertEqual(row[COL["findings_posted"]], 4)
    self.assertEqual(row[COL["cli_attempts_count"]], 2)
    self.assertEqual(row[COL["cli_api_errors"]], 3)
    self.assertEqual(row[COL["cli_api_429"]], 3)
    self.assertAlmostEqual(row[COL["cli_api_seconds"]], 95.5)
    self.assertAlmostEqual(row[COL["cli_tool_seconds"]], 17.5)
    self.assertEqual(row[COL["cli_last_event"]], "api_request")

  def test_pre_telemetry_success_and_missing_telemetry_failure(self):
    ok_row = collector.build_review_row(_run(conclusion="success"), None, "")
    self.assertEqual(ok_row[COL["outcome"]], "succeeded_no_telemetry")
    self.assertEqual(ok_row[COL["job_seconds"]], 300)

    fail_row = collector.build_review_row(_run(conclusion="failure", pull_requests=[{"number": 7099}]), None, "dispatch")
    self.assertEqual(fail_row[COL["outcome"]], "failed")
    self.assertEqual(fail_row[COL["failure_stage"]], "dispatch")
    self.assertEqual(fail_row[COL["pr"]], 7099)

  def test_row_uses_workflow_run_attempt_for_idempotent_key(self):
    row = collector.build_review_row(_run(run_id=55, run_attempt=2), {"run_attempt": 1, "outcome": "posted"}, "")
    self.assertEqual((row[COL["run_id"]], row[COL["run_attempt"]]), (55, 2))


class IncrementalStoreAndViewsTest(unittest.TestCase):

  def test_load_existing_remaps_evolved_columns_and_writes_monthly_views(self):
    with tempfile.TemporaryDirectory() as tmp:
      existing = pathlib.Path(tmp) / "existing"
      out = pathlib.Path(tmp) / "out"
      existing.mkdir()

      # Older file with a subset of columns.
      old_doc = {
          "schema": 1,
          "group": "reviews",
          "month": "2026-10",
          "tables": {
              "reviews": {
                  "columns": ["run_id", "run_attempt", "created_at", "day", "outcome"],
                  "rows": [[1, 1, "2026-10-10T00:00:00Z", "2026-10-10", "posted"]],
              }
          },
      }
      (existing / "reviews-2026-10.json").write_text(json.dumps(old_doc), encoding="utf-8")

      rows_by_key = collector.load_existing_rows(existing)
      self.assertIn((1, 1), rows_by_key)
      self.assertEqual(len(rows_by_key[(1, 1)]), len(collector.COLUMNS))
      self.assertEqual(rows_by_key[(1, 1)][COL["outcome"]], "posted")
      self.assertIsNone(rows_by_key[(1, 1)][COL["cli_api_429"]])

      # Add a December row and write views.
      new_row = collector.build_review_row(_run(run_id=2, created_at="2026-12-15T10:00:00Z"), {"outcome": "posted"}, "")
      rows_by_key[(2, 1)] = new_row
      meta = collector.write_views(out, rows_by_key, "2026-12-18T00:00:00Z")

      self.assertEqual(meta["groups"]["reviews"]["months"], ["2026-10", "2026-12"])
      self.assertEqual(meta["totals"]["reviews"], 2)
      self.assertTrue((out / "reviews-2026-10.json").is_file())
      self.assertTrue((out / "reviews-2026-12.json").is_file())
      self.assertTrue((out / "meta.json").is_file())

  def test_main_preserves_generated_at_on_zero_new_and_survives_single_run_api_error(self):
    with tempfile.TemporaryDirectory() as tmp:
      existing = pathlib.Path(tmp) / "existing"
      out = pathlib.Path(tmp) / "out"
      existing.mkdir()
      prev_ts = "2026-12-19T12:00:00Z"
      collector.write_views(
          existing,
          {(1, 1): collector.build_review_row(_run(run_id=1), {"outcome": "posted"}, "")},
          prev_ts,
      )

      def fake_fetch(_client, _repo, run):
        if run["id"] == 2:
          raise collector.GitHubAPIError("transient 502", status=502)
        return "review", collector.build_review_row(run, {"outcome": "posted"}, "")

      with (
          mock.patch.object(collector, "list_non_skipped_runs", return_value=[_run(run_id=1), _run(run_id=2)]),
          mock.patch.object(collector, "fetch_run_row", side_effect=fake_fetch),
      ):
        rc = collector.main(["--existing-dir", str(existing), "--out-dir", str(out), "--workers", "1"])

      self.assertEqual(rc, 0)
      meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
      # Run 2 failed transiently and was skipped (not cached); 0 new reviews -> generated_at preserved.
      self.assertEqual(meta["totals"]["reviews"], 1)
      self.assertEqual(meta["generated_at"], prev_ts)


class HttpAndZipHelpersTest(unittest.TestCase):

  def test_cross_host_redirect_strips_authorization_header(self):
    handler = collector.StripAuthOnCrossHostRedirect()
    req = urllib.request.Request(
        "https://api.github.com/repos/org/repo/actions/artifacts/1/zip",
        headers={"Authorization": "Bearer secret-token", "Accept": "application/vnd.github+json"},
    )
    redirected = handler.redirect_request(
        req, None, 302, "Found", {}, "https://pipelines.actions.githubusercontent.com/dl?sig=abc"
    )
    self.assertIsNone(redirected.get_header("Authorization"))

    same_host = handler.redirect_request(req, None, 302, "Found", {}, "https://api.github.com/other")
    self.assertEqual(same_host.get_header("Authorization"), "Bearer secret-token")

  def test_sanitize_url_and_next_link_and_zip(self):
    self.assertEqual(
        collector.sanitize_url("https://storage.example/blob?sig=secret&exp=123"),
        "https://storage.example/blob",
    )
    link = '<https://api.github.com/r?page=2>; rel="next", <https://api.github.com/r?page=5>; rel="last"'
    self.assertEqual(collector.parse_next_link(link), "https://api.github.com/r?page=2")
    self.assertIsNone(collector.parse_next_link('<https://api.github.com/r?page=5>; rel="last"'))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
      zf.writestr("subdir/", "")
      zf.writestr("README.txt", "ignored")
      zf.writestr("subdir/gemini-review-telemetry.json", json.dumps({"outcome": "posted"}))
    self.assertEqual(collector.parse_telemetry_zip(buf.getvalue()), {"outcome": "posted"})
    self.assertIsNone(collector.parse_telemetry_zip(b"not a zip"))


if __name__ == "__main__":
  unittest.main()
