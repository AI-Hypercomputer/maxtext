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

"""Tests for multi_model.poster."""

import contextlib
import io
import json
import subprocess
import unittest
from unittest import mock

from multi_model import combiner
from multi_model import poster
from multi_model import schema

BOT = "maxtext-review[bot]"


class FakeGh:
  """Stands in for `poster.run_gh`: returns the queued `(returncode, stdout, stderr)` results (or raises the queued
  exceptions) in order, and records each call's `(args, stdin, timeout)`."""

  def __init__(self, *results: tuple[int, str, str] | Exception):
    self.results = list(results)
    self.calls: list[tuple[list[str], str | None, float]] = []

  def __call__(self, args: list[str], stdin: str | None, timeout: float) -> subprocess.CompletedProcess:
    self.calls.append((args, stdin, timeout))
    result = self.results.pop(0)
    if isinstance(result, Exception):
      raise result
    returncode, stdout, stderr = result
    return subprocess.CompletedProcess(["gh", *args], returncode, stdout, stderr)


def pages(*items: dict) -> tuple[int, str, str]:
  """Returns the `gh api --paginate --slurp` result for a list with `items` (on one page)."""
  return 0, json.dumps([list(items)]), ""


def _finding(key: str = "P1", **overrides) -> schema.Finding:
  """Returns a valid primary finding on line 10 of `src/m.py`, with `overrides` applied."""
  values = {
      "key": key,
      "reviewer": schema.PRIMARY,
      "path": "src/m.py",
      "side": "RIGHT",
      "start_line": 10,
      "line": 10,
      "severity": "high",
      "category": "Bug",
      "body": f"Problem {key}.",
      "evidence": schema.Evidence("src/m.py", 10, "code"),
      "suggestion": None,
  }
  values.update(overrides)
  return schema.Finding(**values)


def _combined(inline=(), fallback=combiner.FALLBACK_NONE, summary=None) -> combiner.Combined:
  return combiner.Combined(fallback=fallback, inline=tuple(inline), summary=summary or schema.Summary("One bug."))


class RenderTest(unittest.TestCase):

  def test_comment_with_a_suggestion_uses_a_longer_fence(self):
    text = poster.render_comment(_finding(suggestion="x = ```y```"))
    self.assertTrue(text.startswith("🟠 Problem P1."))
    self.assertIn("\n\n````suggestion\nx = ```y```\n````", text)

  def test_no_suggestion_on_removed_lines(self):
    self.assertNotIn("suggestion", poster.render_comment(_finding(side="LEFT", suggestion="x = 1")))

  def test_comment_text_is_sanitized_again(self):
    self.assertEqual(poster.render_comment(_finding(body="Hi @bob <!-- x -->")), "🟠 Hi @\u200bbob")

  def test_summary_format_and_marker(self):
    summary = schema.Summary(
        "Spec partially met.",
        (schema.SummaryItem("Description", "Says only the bug ID."), schema.SummaryItem("Bug", "Crash -> guard it.")),
        spec_markdown="| R1 | ✅ |",
    )
    body = poster.render_summary(_combined(summary=summary, fallback=combiner.FALLBACK_PRIMARY_ONLY), 42, False)
    self.assertTrue(body.startswith("## 📋 Review Summary\n\n**Verdict:** Spec partially met.\n"))
    self.assertIn("1. ⚠️ **[Description]** Says only the bug ID.", body)
    self.assertIn("2. **[Bug]** Crash -> guard it.", body)
    self.assertIn("<summary>Inferred spec &amp; validation</summary>", body)
    self.assertIn("the second review, the cross-check, or the merge pass did not finish", body)
    self.assertTrue(body.rstrip().endswith("<!-- maxtext-review:multi-model run=42 -->"))
    self.assertNotIn("<details>", poster.render_summary(_combined(summary=summary), 42, incremental=True))

  def test_moved_comments_are_listed_in_the_summary(self):
    body = poster.render_summary(_combined(), 1, False, moved=[_finding(path="a`b.py")])
    self.assertIn("**Comments that could not be placed inline:**\n- 🟠 `a'b.py` line 10: Problem P1.", body)

  def test_payload_is_pinned_to_the_head_commit(self):
    ranged = _finding("P2", start_line=8, line=10)
    payload = poster.build_payload([_finding(), ranged], head_sha="abc", body="b")
    self.assertEqual((payload["event"], payload["commit_id"], payload["body"]), ("COMMENT", "abc", "b"))
    self.assertEqual(payload["comments"][0], {"path": "src/m.py", "line": 10, "side": "RIGHT", "body": "🟠 Problem P1."})
    self.assertEqual((payload["comments"][1]["start_line"], payload["comments"][1]["start_side"]), (8, "RIGHT"))


class CallGhTest(unittest.TestCase):

  def test_runs_gh_with_a_timeout_and_utf8(self):
    completed = subprocess.CompletedProcess(["gh"], 0, "ok", "")
    with mock.patch.object(subprocess, "run", return_value=completed) as run:
      self.assertEqual(poster.call_gh(["api", "user"]), "ok")
    self.assertEqual(run.call_args.args[0], ["gh", "api", "user"])
    self.assertEqual((run.call_args.kwargs["timeout"], run.call_args.kwargs["encoding"]), (60, "utf-8"))

  def test_failures_and_timeouts_become_github_errors_with_the_http_status(self):
    cases = (
        ((1, "", "gh: Server Error (HTTP 502)"), r"failed: gh: Server Error", 502),
        ((1, "", "gh: Not Found (HTTP 404)"), r"Not Found", 404),
        # GitHub's error body, which says what it rejected, arrives on stdout, often as indented JSON.
        (
            (1, json.dumps({"errors": ["line must be part of the diff"]}, indent=2), "gh: Validation Failed (HTTP 422)"),
            r"part of the diff",
            422,
        ),
        (subprocess.TimeoutExpired(["gh"], 60), r"timed out after 60 s", None),
    )
    for result, pattern, status in cases:
      with self.subTest(pattern=pattern):
        with mock.patch.object(poster, "run_gh", FakeGh(result)):
          with self.assertRaisesRegex(poster.GitHubError, pattern) as raised:
            poster.call_gh(["api", "user"])
        self.assertEqual((raised.exception.status, raised.exception.not_found), (status, status == 404))
        self.assertNotIn("\n", str(raised.exception))  # One line, for a workflow annotation.

  def test_list_all_reads_every_page_with_a_longer_timeout(self):
    gh = FakeGh((0, json.dumps([[{"n": 1}, {"n": 2}], [{"n": 3}]]), ""))
    with mock.patch.object(poster, "run_gh", gh):
      self.assertEqual(poster.list_all("repos/o/r/pulls/7/files"), [{"n": 1}, {"n": 2}, {"n": 3}])
    args, _, timeout = gh.calls[0]
    self.assertEqual(args, ["api", "--paginate", "--slurp", "repos/o/r/pulls/7/files?per_page=100"])
    self.assertEqual(timeout, poster.GH_PAGINATED_TIMEOUT_SECONDS)


class PublishTest(unittest.TestCase):

  def _publish(self, combined: combiner.Combined, gh: FakeGh, dry_run: bool = False):
    with mock.patch.object(poster, "run_gh", gh):
      return poster.publish(combined, "o/r", 7, "abc", 99, BOT, incremental=False, dry_run=dry_run)

  def test_dry_run_calls_nothing(self):
    gh = FakeGh()
    result, payload = self._publish(_combined([_finding()]), gh, dry_run=True)
    self.assertEqual(result, poster.PostResult(poster.DRY_RUN, inline_posted=1))
    self.assertEqual(gh.calls, [])
    self.assertEqual(len(payload["comments"]), 1)

  def test_posts_summary_and_comments_in_one_call(self):
    gh = FakeGh(pages(), (0, json.dumps({"id": 123}), ""))
    result, payload = self._publish(_combined([_finding()]), gh)
    self.assertEqual(result, poster.PostResult(poster.POSTED, 123, 1, 0))
    self.assertEqual(gh.calls[0][0][:4], ["api", "--paginate", "--slurp", "repos/o/r/pulls/7/reviews?per_page=100"])
    args, stdin, _ = gh.calls[1]
    self.assertEqual(args, ["api", "--method", "POST", "repos/o/r/pulls/7/reviews", "--input", "-"])
    self.assertEqual(json.loads(stdin), payload)
    self.assertEqual(payload["commit_id"], "abc")

  def test_skips_when_the_bot_already_posted_this_run(self):
    body = "## 📋 Review Summary\n<!-- maxtext-review:multi-model run=99 -->\n"
    for login in (BOT, BOT.upper()):  # Logins are case-insensitive.
      with self.subTest(login=login):
        gh = FakeGh(pages({"user": {"login": login}, "body": body}))
        self.assertEqual(self._publish(_combined([_finding()]), gh), (poster.PostResult(poster.ALREADY_POSTED), None))
        self.assertEqual(len(gh.calls), 1)

  def test_only_the_bots_review_that_ends_with_this_runs_marker_counts(self):
    marker = "<!-- maxtext-review:multi-model run=99 -->"
    others = (
        {"user": {"login": "someone"}, "body": f"LGTM {marker}"},  # Anyone can type the hidden marker.
        {"user": {"login": BOT.removesuffix("[bot]"), "type": "User"}, "body": marker},  # An account named like the App.
        {"user": None, "body": marker},  # A deleted account.
        {"user": {"login": BOT}, "body": "<!-- maxtext-review:multi-model run=98 -->"},
        {"user": {"login": BOT}, "body": f"Quoting {marker} in the middle.\nDone."},
    )
    gh = FakeGh(pages(*others), (0, json.dumps({"id": 1}), ""))
    self.assertEqual(self._publish(_combined(), gh)[0].status, poster.POSTED)

  def test_http_422_moves_inline_comments_into_the_summary(self):
    gh = FakeGh(pages(), (1, "", "gh: Validation Failed (HTTP 422)"), (0, json.dumps({"id": 5}), ""))
    with contextlib.redirect_stdout(io.StringIO()) as stdout:
      result, payload = self._publish(_combined([_finding()]), gh)
    self.assertEqual(result, poster.PostResult(poster.POSTED_WITHOUT_INLINE, 5, 0, 1))
    self.assertEqual(payload["comments"], [])
    self.assertIn("**Comments that could not be placed inline:**", payload["body"])
    self.assertIn("::warning::GitHub rejected the inline comments", stdout.getvalue())

  def test_other_errors_and_a_422_without_inline_comments_propagate(self):
    cases = (
        (_combined([_finding()]), "gh: Server Error (HTTP 502)", 502),
        (_combined(), "gh: Validation Failed (HTTP 422)", 422),
    )
    for combined, stderr, status in cases:
      with self.subTest(stderr=stderr):
        gh = FakeGh(pages(), (1, "", stderr))
        with self.assertRaises(poster.GitHubError) as raised:
          self._publish(combined, gh)
        self.assertEqual((raised.exception.status, len(gh.calls)), (status, 2))

  def test_a_second_422_propagates(self):
    rejected = (1, "", "gh: Validation Failed (HTTP 422)")
    gh = FakeGh(pages(), rejected, rejected)
    with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(poster.GitHubError) as raised:
      self._publish(_combined([_finding()]), gh)
    self.assertEqual((raised.exception.status, len(gh.calls)), (422, 3))

  def test_warns_when_github_reports_another_author(self):
    # A wrong --bot-login would let a re-run post again, so the first post says so.
    gh = FakeGh(pages(), (0, json.dumps({"id": 7, "user": {"login": "github-actions[bot]"}}), ""))
    with contextlib.redirect_stdout(io.StringIO()) as stdout:
      self.assertEqual(self._publish(_combined(), gh)[0], poster.PostResult(poster.POSTED, 7, 0, 0))
    self.assertIn(f"::warning::The review was posted as github-actions[bot], not {BOT}", stdout.getvalue())

  def test_a_posted_review_without_json_output_still_counts_as_posted(self):
    gh = FakeGh(pages(), (0, "Created.", ""))
    self.assertEqual(self._publish(_combined(), gh)[0], poster.PostResult(poster.POSTED, None, 0, 0))

  def test_nothing_to_post(self):
    result = self._publish(combiner.Combined(fallback=combiner.FALLBACK_NOTHING), FakeGh())
    self.assertEqual(result, (poster.PostResult(poster.NOTHING_TO_POST), None))

  def test_rejects_invalid_arguments(self):
    cases = (
        (("o/r/x", 7, "abc", 99, BOT), "invalid repository"),
        (("o/r\n", 7, "abc", 99, BOT), "invalid repository"),
        (("o/r", 0, "abc", 99, BOT), "must be positive"),
        (("o/r", 7, "", 99, BOT), "are required"),
        (("o/r", 7, "abc", 99, ""), "are required"),
    )
    for args, pattern in cases:
      with self.subTest(args=args):
        with self.assertRaisesRegex(ValueError, pattern):
          poster.publish(_combined(), *args, incremental=False, dry_run=True)


if __name__ == "__main__":
  unittest.main()
