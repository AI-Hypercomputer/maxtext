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

"""Tests for multi_model.cli: each subcommand, and the whole pipeline end to end in dry-run mode."""

import contextlib
import io
import json
import os
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

from multi_model import cli
from multi_model import poster
from multi_model import schema
from multi_model.poster_test import BOT, FakeGh, pages

DIFF = "\n".join(
    [
        "diff --git a/src/m.py b/src/m.py",
        "--- a/src/m.py",
        "+++ b/src/m.py",
        "@@ -10,3 +10,4 @@",
        "   a = 1",
        "-  b = 2",
        "+  b = tokens // n",
        "+  c = 3",
        "   return a",
        "",
    ]
)
PULL = {"head": {"sha": "h1"}, "base": {"sha": "b1"}, "additions": 2, "deletions": 1, "changed_files": 2}


def _response(tag: str, data: object) -> str:
  return f"Done.\n```json {tag}\n{json.dumps(data)}\n```\n"


def _raw_finding(number: int, line: int, quote: str) -> dict:
  return {
      "id": number,
      "path": "src/m.py",
      "line": line,
      "severity": "high",
      "category": "Bug",
      "body": f"Problem {number} on line {line}.",
      "evidence": {"line": line, "quote": quote},
  }


class CliTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(tempfile.mkdtemp())
    self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
    self.enterContext(mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(self.dir / "github_output.txt")}))
    self.stdout = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
    self._write("pr.diff", DIFF)
    self._write("previous_threads.json", "[]")

  def _path(self, name: str) -> str:
    return str(self.dir / name)

  def _write(self, name: str, text: str) -> str:
    (self.dir / name).write_text(text, encoding="utf-8")
    return self._path(name)

  def _json(self, name: str) -> dict:
    return json.loads((self.dir / name).read_text(encoding="utf-8"))

  def _outputs(self) -> dict[str, str]:
    lines = (self.dir / "github_output.txt").read_text(encoding="utf-8").split("\n")
    return dict(line.split("=", 1) for line in lines if line)

  def _validate(self, reviewer: str, response_path: str, out_name: str, diff: str = "pr.diff") -> dict:
    argv = ["validate", "--reviewer", reviewer, "--response", response_path, "--diff", self._path(diff)]
    argv += ["--previous-threads", self._path("previous_threads.json"), "--out", self._path(out_name)]
    self.assertEqual(cli.main(argv), 0)
    return self._json(out_name)

  def _post_argv(self, *extra: str, checks: str = "checks.txt", merge: str = "merge.txt") -> list[str]:
    argv = ["combine-and-post", "--repository", "o/r", "--pr", "7", "--head-sha", "h1", "--run-id", "99"]
    argv += ["--bot-login", BOT, "--mode", "full", "--primary", self._path("primary.json")]
    argv += ["--secondary", self._path("secondary.json"), "--checks-response", self._path(checks)]
    return argv + ["--merge-response", self._path(merge), "--result-out", self._path("result.json"), *extra]

  def _prepare(self, gh: FakeGh) -> pathlib.Path:
    out_dir = self.dir / "out"
    with mock.patch.object(poster, "run_gh", gh):
      self.assertEqual(cli.main(["prepare-diff", "--repository", "o/r", "--pr", "7", "--out-dir", str(out_dir)]), 0)
    return out_dir

  def test_prepare_diff_writes_the_diff_and_pr_info(self):
    entries = [
        {"filename": "src/m.py", "status": "modified", "patch": "@@ -1,2 +1,2 @@\n a\n-b\n+c"},
        {"filename": "img.png", "status": "added"},
    ]
    gh = FakeGh((0, json.dumps(PULL), ""), pages(*entries), (0, json.dumps(PULL), ""))
    out_dir = self._prepare(gh)
    info = json.loads((out_dir / "pr.json").read_text(encoding="utf-8"))
    expected = {
        "number": 7,
        "head_sha": "h1",
        "base_sha": "b1",
        "changed_files": 2,
        "listed_files": 2,
        "changed_lines": 3,
        "files_without_patch": ["img.png"],
    }
    self.assertEqual(info, expected)
    self.assertIn("+c", (out_dir / "pr.diff").read_text(encoding="utf-8"))
    self.assertEqual(gh.calls[1][0], ["api", "--paginate", "--slurp", "repos/o/r/pulls/7/files?per_page=100"])
    self.assertEqual(self._outputs()["head_sha"], "h1")

  def test_prepare_diff_keeps_line_separators_and_carriage_returns_inside_a_line(self):
    # A file read back in universal-newlines mode would split line 3 at the lone "\r" and shift line 4.
    patch = "@@ -1,2 +1,5 @@\n a\n+b = 'p\u2028q'\n+c = '\r'\n+d = 4\n e"
    gh = FakeGh((0, json.dumps(PULL), ""), pages({"filename": "src/m.py", "status": "modified", "patch": patch}))
    gh.results.append((0, json.dumps(PULL), ""))
    self._prepare(gh)
    response = self._write("p.txt", _response(schema.REVIEW_TAG, {"findings": [_raw_finding(1, 4, "d = 4")]}))
    review = self._validate(schema.PRIMARY, response, "primary.json", diff="out/pr.diff")
    self.assertEqual(([finding["line"] for finding in review["findings"]], review["dropped"]), ([4], {}))

  def test_prepare_diff_fails_if_the_head_moves_and_warns_about_unlisted_files(self):
    moved = dict(PULL, head={"sha": "h2"})
    gh = FakeGh((0, json.dumps(PULL), ""), pages(), (0, json.dumps(moved), ""))
    with self.assertRaisesRegex(poster.GitHubError, "head moved from h1 to h2"):
      self._prepare(gh)
    self._prepare(FakeGh((0, json.dumps(PULL), ""), pages(), (0, json.dumps(PULL), "")))
    self.assertIn("::warning::The files API listed 0 of the 2 changed files.", self.stdout.getvalue())

  def test_validate_reports_missing_and_unparsed_responses(self):
    for response, status in ((self._path("missing.txt"), "missing"), (self._write("bad.txt", "No block."), "unparsed")):
      with self.subTest(status=status):
        self.assertEqual(self._validate(schema.PRIMARY, response, "primary.json")["status"], status)
        self.assertEqual(self._outputs()["status"], status)

  def test_inputs_other_than_model_responses_must_exist(self):
    response = self._write("p.txt", _response(schema.REVIEW_TAG, {"findings": []}))
    base = ["validate", "--reviewer", "primary", "--response", response, "--out", self._path("primary.json")]
    with self.assertRaises(FileNotFoundError):
      cli.main(base + ["--diff", self._path("nope.diff"), "--previous-threads", self._path("previous_threads.json")])
    with self.assertRaises(FileNotFoundError):
      cli.main(base + ["--diff", self._path("pr.diff"), "--previous-threads", self._path("nope.json")])
    self._validate(schema.PRIMARY, response, "primary.json")
    crosscheck = ["build-crosscheck", "--theirs", self._path("primary.json"), "--out", self._path("x.md")]
    with self.assertRaises(FileNotFoundError):
      cli.main(crosscheck + ["--mine", self._path("nope.json")])
    with self.assertRaisesRegex(schema.SchemaError, "holds the primary review, not the secondary review"):
      cli.main(crosscheck + ["--mine", self._path("primary.json")])

  def test_full_pipeline_dry_run_and_telemetry(self):
    primary_response = self._write(
        "primary.txt",
        _response(
            schema.REVIEW_TAG,
            {
                "findings": [_raw_finding(1, 11, "b = tokens // n"), _raw_finding(2, 12, "c = 3")],
                "summary": {"verdict": "Two issues.", "top_issues": [{"category": "Bug", "text": "x", "finding": 1}]},
            },
        ),
    )
    secondary_response = self._write(
        "secondary.txt",
        _response(schema.REVIEW_TAG, {"findings": [_raw_finding(1, 11, "tokens // n"), _raw_finding(2, 12, "made up")]}),
    )
    self.assertEqual(len(self._validate(schema.PRIMARY, primary_response, "primary.json")["findings"]), 2)
    secondary = self._validate(schema.SECONDARY, secondary_response, "secondary.json")
    self.assertEqual([finding["key"] for finding in secondary["findings"]], ["S1"])
    self.assertEqual(secondary["dropped"], {"quote_mismatch": 1})

    argv = ["build-crosscheck", "--theirs", self._path("primary.json"), "--mine", self._path("secondary.json")]
    self.assertEqual(cli.main(argv + ["--out", self._path("crosscheck.md")]), 0)
    crosscheck = (self.dir / "crosscheck.md").read_text(encoding="utf-8")
    self.assertIn('"id": "P2"', crosscheck)
    self.assertIn('"id": "S1"', crosscheck)

    checks_response = self._write(
        "checks.txt",
        _response(
            schema.CHECKS_TAG,
            {
                "checks": [
                    {"id": "P1", "verdict": "real", "same_as_mine": "S1"},
                    {"id": "P2", "verdict": "not_real", "reason": "c is used later."},
                ]
            },
        ),
    )
    argv = ["build-merge", "--primary", self._path("primary.json"), "--secondary", self._path("secondary.json")]
    argv += ["--checks-response", checks_response, "--out", self._path("merge.md")]
    self.assertEqual(cli.main(argv), 0)
    merge_input = (self.dir / "merge.md").read_text(encoding="utf-8")
    self.assertIn('"reason": "c is used later."', merge_input)
    self.assertIn("<untrusted_second_findings>\n(none)\n</untrusted_second_findings>", merge_input)

    self._write(
        "merge.txt",
        _response(
            schema.MERGE_TAG,
            {
                "second_findings": [],
                "contested": [{"id": "P2", "verdict": "not_real"}],
                "summary": {
                    "verdict": "One bug, cc @here.",
                    "top_issues": [{"category": "Bug", "text": "Division by zero.", "finding": "P1"}],
                },
            },
        ),
    )
    argv = self._post_argv("--dry-run")
    self.assertEqual(cli.main(argv), 0)
    result = self._json("result.json")
    self.assertEqual((result["post"]["status"], result["fallback"]), ("dry_run", "none"))
    self.assertEqual([comment["line"] for comment in result["payload"]["comments"]], [11])
    self.assertEqual(result["payload"]["commit_id"], "h1")
    self.assertIn("**Verdict:** One bug, cc @\u200bhere.", result["payload"]["body"])
    self.assertIn("<!-- maxtext-review:multi-model run=99 -->", result["payload"]["body"])
    self.assertEqual((result["counts"]["found_by_both"], result["counts"]["dropped_not_real"]), (1, 1))
    self.assertEqual(result["validation"]["secondary"]["dropped"], {"quote_mismatch": 1})
    self.assertEqual(self._outputs()["post_status"], "dry_run")

    base = self._write("base.json", json.dumps({"schema_version": 2, "outcome": "posted"}))
    argv = ["telemetry", "--result", self._path("result.json"), "--base", base, "--primary-model", "pro"]
    self.assertEqual(cli.main(argv + ["--secondary-model", "flash", "--out", self._path("telemetry.json")]), 0)
    telemetry = self._json("telemetry.json")
    self.assertEqual((telemetry["schema_version"], telemetry["outcome"]), (2, "posted"))
    section = telemetry["multi_model"]
    self.assertEqual(section["models"], {"primary": "pro", "secondary": "flash"})
    self.assertEqual((section["fallback"], section["post"]["status"]), ("none", "dry_run"))
    self.assertEqual(section["counts"]["found_by_both"], 1)
    self.assertEqual(section["validation"]["primary"], {"status": "ok", "dropped": {}, "evidence_unverified": 0})

  def test_a_failed_primary_reviewer_falls_back_to_the_secondary_review(self):
    primary = self._validate(schema.PRIMARY, self._path("missing.txt"), "primary.json")
    self.assertFalse(primary["parsed"])
    secondary_response = self._write(
        "secondary.txt", _response(schema.REVIEW_TAG, {"findings": [_raw_finding(1, 11, "b = tokens // n")]})
    )
    self._validate(schema.SECONDARY, secondary_response, "secondary.json")
    argv = ["build-crosscheck", "--theirs", self._path("primary.json"), "--mine", self._path("secondary.json")]
    self.assertEqual(cli.main(argv + ["--out", self._path("crosscheck.md")]), 0)
    self.assertEqual(self._outputs()["status"], "skipped")
    self.assertEqual(cli.main(self._post_argv("--dry-run")), 0)
    result = self._json("result.json")
    self.assertEqual(result["fallback"], "secondary_only")
    self.assertEqual(len(result["payload"]["comments"]), 1)

  def test_both_reviewers_failing_is_an_error(self):
    self._validate(schema.PRIMARY, self._path("missing.txt"), "primary.json")
    self._validate(schema.SECONDARY, self._path("missing.txt"), "secondary.json")
    with mock.patch.object(poster, "run_gh", FakeGh()):  # Any `gh` call would fail the test.
      self.assertEqual(cli.main(self._post_argv()), 1)
    result = self._json("result.json")
    self.assertEqual((result["post"]["status"], result["fallback"]), ("nothing_to_post", "nothing_to_post"))
    self.assertIn("::error::Both reviewers failed", self.stdout.getvalue())

  def test_a_failed_post_still_writes_the_result(self):
    response = self._write("p.txt", _response(schema.REVIEW_TAG, {"findings": [_raw_finding(1, 11, "b = tokens // n")]}))
    self._validate(schema.PRIMARY, response, "primary.json")
    self._validate(schema.SECONDARY, self._path("missing.txt"), "secondary.json")
    with mock.patch.object(poster, "run_gh", FakeGh(pages(), (1, "", "gh: Server Error (HTTP 502)"))):
      with self.assertRaises(poster.GitHubError):
        cli.main(self._post_argv())
    result = self._json("result.json")
    self.assertEqual((result["post"], result["fallback"]), ({"status": "failed", "http_status": 502}, "primary_only"))
    self.assertEqual(result["counts"]["primary_findings"], 1)
    self.assertEqual(self._outputs()["post_status"], "failed")

  def test_combine_and_post_needs_every_step_named(self):
    # A workflow that leaves out a step must fail, not quietly post a single review; the files may still be missing.
    argv = self._post_argv()
    for flag in ("--mode", "--checks-response", "--merge-response"):
      with self.subTest(flag=flag):
        index = argv.index(flag)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
          cli.main(argv[:index] + argv[index + 2 :])

  def test_telemetry_without_a_result_or_base_and_with_a_bad_base(self):
    argv = ["telemetry", "--result", self._path("missing.json"), "--out", self._path("telemetry.json")]
    self.assertEqual(cli.main(argv + ["--base", self._path("no_base.json")]), 0)
    self.assertEqual(self._json("telemetry.json")["multi_model"]["post"], {"status": "no_result"})
    with self.assertRaisesRegex(ValueError, "must hold a JSON object"):
      cli.main(argv + ["--base", self._write("base.json", "[]")])


if __name__ == "__main__":
  unittest.main()
