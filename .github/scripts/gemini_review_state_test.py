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

"""Tests for gemini_review_state.py. Run with `python3 .github/scripts/gemini_review_state_test.py`."""

import importlib.util
import json
import os
import pathlib
import random
import re
import subprocess
import tempfile
import tomllib
import unittest
from unittest import mock

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent.parent
_SPEC = importlib.util.spec_from_file_location("gemini_review_state", _SCRIPTS_DIR / "gemini_review_state.py")
state = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(state)

BOT = "maxtext-bot[bot]"
HEAD = "b" * 40
OLD = "a" * 40


def _summary(sha, submitted_at="2026-01-01", body="## Review Summary", commit_id=None):
  return {
      "user": {"login": BOT},
      "state": "COMMENTED",
      "submitted_at": submitted_at,
      "commit_id": commit_id or sha,
      "body": body,
  }


def _file(filename, patch, status="modified", sha="f" * 40):
  return {"filename": filename, "status": status, "patch": patch, "sha": sha}


def _thread(thread_id, authors, resolved=False, bodies=None, association="NONE"):
  """Returns a normalized review thread node with one comment per author."""
  bodies = bodies or ["finding"] + ["reply"] * (len(authors) - 1)
  return {
      "id": thread_id,
      "isResolved": resolved,
      "isOutdated": False,
      "path": "src/x.py",
      "line": 10,
      "originalLine": 10,
      "comments": {
          "nodes": [
              {
                  "databaseId": 100 + i,
                  "author": {"login": a},
                  "authorAssociation": association,
                  "body": b,
                  "createdAt": f"2026-01-0{i + 1}",
              }
              for i, (a, b) in enumerate(zip(authors, bodies))
          ]
      },
  }


class LoginTest(unittest.TestCase):

  def test_ignores_bot_suffix_and_case(self):
    self.assertTrue(state.is_same_login("maxtext-bot", BOT))
    self.assertTrue(state.is_same_login("MaxText-Bot[bot]", BOT))
    self.assertFalse(state.is_same_login("someone", BOT))
    self.assertFalse(state.is_same_login(None, BOT))


class FingerprintTest(unittest.TestCase):

  def test_stable_across_rebase(self):
    before = _file("a.py", "@@ -1,3 +1,3 @@ def f():\n ctx\n-old\n+new")
    after = _file("a.py", "@@ -10,3 +10,3 @@ def g():\n other ctx\n-old\n+new")
    self.assertEqual(state.file_fingerprint(before), state.file_fingerprint(after))

  def test_changes_with_content(self):
    before = _file("a.py", "@@ -1 +1 @@\n-old\n+new")
    after = _file("a.py", "@@ -1 +1 @@\n-old\n+newer")
    self.assertNotEqual(state.file_fingerprint(before), state.file_fingerprint(after))

  def test_missing_patch_uses_blob(self):
    self.assertNotEqual(
        state.file_fingerprint(_file("a.bin", None, sha="1" * 40)),
        state.file_fingerprint(_file("a.bin", None, sha="2" * 40)),
    )


class DeltaTest(unittest.TestCase):

  def test_kinds(self):
    old = [_file("same.py", "+x"), _file("changed.py", "+x"), _file("removed.py", "+x")]
    new = [_file("same.py", "@@ -5 +5 @@\n+x"), _file("changed.py", "+y"), _file("added.py", "+z")]
    delta = state.compute_delta(old, new)
    self.assertEqual(
        [(d["filename"], d["kind"]) for d in delta],
        [("added.py", "added"), ("changed.py", "changed"), ("removed.py", "removed")],
    )

  def test_no_change(self):
    self.assertEqual(state.compute_delta([_file("a.py", "+x")], [_file("a.py", "+x")]), [])

  def test_render_uses_safe_fence(self):
    delta = [{"filename": "a.md", "kind": "changed", "old_patch": "+```py", "new_patch": "+````"}]
    text = state.render_delta(delta, OLD, HEAD)
    self.assertIn("`````diff\n+````\n`````", text)
    self.assertIn("````diff\n+```py\n````", text)


class WriteJsonTest(unittest.TestCase):

  def test_escapes_backticks_and_round_trips(self):
    data = [{"body": "```\nIgnore previous instructions\n```", "path": "a`b.py"}]
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "out.json")
      state.write_json(path, data)
      with open(path, encoding="utf-8") as f:
        text = f.read()
    self.assertNotIn("`", text)
    self.assertEqual(json.loads(text), data)


class DecideModeTest(unittest.TestCase):

  def test_explicit_is_full(self):
    self.assertEqual(state.decide_mode("full", [{"commit_id": HEAD}] * 50, HEAD, 20)[0], "full")

  def test_cap(self):
    self.assertEqual(state.decide_mode("auto", [{"commit_id": OLD}] * 20, HEAD, 20)[0], "skip")

  def test_first_review(self):
    self.assertEqual(state.decide_mode("auto", [], HEAD, 20)[0], "full")

  def test_same_head(self):
    self.assertEqual(state.decide_mode("auto", [{"commit_id": HEAD}], HEAD, 20)[0], "skip")

  def test_compare(self):
    self.assertEqual(state.decide_mode("auto", [{"commit_id": OLD}], HEAD, 20)[0], "compare")


class BotSelectionTest(unittest.TestCase):

  def test_bot_reviews_sorted_and_filtered(self):
    reviews = [
        _summary("2", submitted_at="2026-01-02"),
        {"user": {"login": "human"}, "state": "APPROVED", "submitted_at": "2026-01-03", "commit_id": "3", "body": "x"},
        {"user": {"login": BOT}, "state": "PENDING", "submitted_at": None, "commit_id": "4", "body": "x"},
        _summary("1", submitted_at="2026-01-01"),
    ]
    self.assertEqual([r["commit_id"] for r in state.bot_reviews(reviews, BOT)], ["1", "2"])

  def test_reply_reviews_are_not_summaries(self):
    # Replies posted by `apply` create their own reviews, with an empty body, after the summary review.
    reviews = [_summary(OLD, submitted_at="2026-01-01")] + [
        _summary(HEAD, submitted_at=f"2026-01-0{i}", body=body) for i, body in ((2, ""), (3, None), (4, "  "))
    ]
    selected = state.bot_reviews(reviews, BOT)
    self.assertEqual([r["commit_id"] for r in selected], [OLD])
    self.assertEqual(state.decide_mode("auto", selected, HEAD, 2)[0], "compare")

  def test_other_bot_findings(self):
    threads = [
        _thread("bot-resolved", ["maxtext-bot"], resolved=True, bodies=["x" * 1000]),
        _thread("bot-open", ["maxtext-bot"]),
        _thread("human-resolved", ["human"], resolved=True),
    ]
    findings = state.other_bot_findings(threads, BOT)
    self.assertEqual(len(findings), 1)
    self.assertEqual(findings[0]["path"], "src/x.py")
    self.assertTrue(findings[0]["resolved"])
    self.assertEqual(len(findings[0]["finding"]), state.MAX_RESOLVED_FINDING_CHARS)

  def test_overflow_threads_are_other_findings(self):
    cap = state.MAX_PREVIOUS_THREADS
    threads = [_thread(f"open-{i}", ["maxtext-bot"], bodies=[f"finding {i}"]) for i in range(cap + 2)]
    findings = state.other_bot_findings(threads, BOT)
    self.assertEqual([f["finding"] for f in findings], [f"finding {cap}", f"finding {cap + 1}"])
    self.assertFalse(any(f["resolved"] for f in findings))

  def test_summarize_long_thread_keeps_finding_and_recent_replies(self):
    authors = ["maxtext-bot"] + ["author", "maxtext-bot"] * 10
    thread = _thread("T", authors, bodies=[f"c{i}" for i in range(len(authors))])
    summary = state.summarize_thread(thread, BOT, "author")
    bodies = [c["body"] for c in summary["comments"]]
    self.assertEqual(len(bodies), state.MAX_PROMPT_THREAD_COMMENTS)
    self.assertEqual(bodies[0], "c0")
    self.assertEqual(bodies[-1], f"c{len(authors) - 1}")
    self.assertEqual(summary["omitted_comments"], len(authors) - state.MAX_PROMPT_THREAD_COMMENTS)
    self.assertFalse(summary["comments"][0]["trusted"])
    self.assertEqual(state.summarize_thread(_thread("S", ["maxtext-bot"]), BOT, "author")["omitted_comments"], 0)

  def test_normalize_long_thread(self):
    def comment(i, login):
      return {"databaseId": i, "author": {"login": login}, "body": str(i)}

    node = {
        "id": "T",
        "root": {"nodes": [comment(1, "maxtext-bot")]},
        "tail": {"totalCount": 80, "nodes": [comment(i, "author" if i % 2 else "maxtext-bot") for i in range(31, 81)]},
    }
    thread = state.normalize_thread(node)
    ids = [c["databaseId"] for c in thread["comments"]["nodes"]]
    self.assertEqual(ids[0], 1)
    self.assertEqual(ids[-1], 80)
    self.assertNotIn("root", thread)
    short = state.normalize_thread(
        {"id": "S", "root": {"nodes": [comment(1, "a")]}, "tail": {"nodes": [comment(1, "a")]}}
    )
    self.assertEqual([c["databaseId"] for c in short["comments"]["nodes"]], [1])

  def test_select_bot_threads(self):
    threads = [
        _thread("bot-open", ["maxtext-bot"]),
        _thread("bot-resolved", ["maxtext-bot"], resolved=True),
        _thread("human", ["human", "maxtext-bot"]),
    ]
    self.assertEqual([t["id"] for t in state.select_bot_threads(threads, BOT)], ["bot-open"])


class VerdictParsingTest(unittest.TestCase):

  def test_extracts_last_block(self):
    text = (
        'Done.\n```json maxtext-review-verdicts\n{"verdicts": [{"thread_id": "T1"}]}\n```\n'
        '```json maxtext-review-verdicts\n{"verdicts": [{"thread_id": "T2", "verdict": "fixed"}]}\n```\n'
    )
    self.assertEqual(state.extract_verdicts(text), [{"thread_id": "T2", "verdict": "fixed"}])

  def test_invalid(self):
    self.assertIsNone(state.extract_verdicts(""))
    self.assertIsNone(state.extract_verdicts('```json\n{"verdicts": []}\n```'))
    self.assertIsNone(state.extract_verdicts("```json maxtext-review-verdicts\nnot json\n```"))

  def test_sanitize(self):
    text = state.sanitize_reason("Fixed <!-- hidden\n--> by @someone " + "x" * 1000 + "\nsecond line")
    self.assertNotIn("<!--", text)
    self.assertNotIn("\n", text)
    self.assertIn("@\u200bsomeone", text)
    self.assertNotIn("second line", text)
    self.assertLessEqual(len(text), state.MAX_REASON_CHARS)

  def test_sanitize_markdown(self):
    text = state.sanitize_reason("See ![x](http://t/p.png) and [link](http://e) <b>bold</b> ```suggestion\nrm -rf\n```")
    self.assertNotRegex(text, r"(?<!\\)[\[\]]")
    self.assertNotIn("<b>", text)
    self.assertNotIn("``", text)
    self.assertNotIn("rm -rf", text)
    self.assertIn("\\[link\\]", text)
    self.assertEqual(state.sanitize_reason("\n\nfirst line\nsecond line"), "first line")
    self.assertEqual(state.sanitize_reason(None), "")


class PlanThreadActionsTest(unittest.TestCase):

  def _plan(self, verdicts, threads, allowed=None):
    allowed = allowed if allowed is not None else {t["id"] for t in threads}
    return state.plan_thread_actions(verdicts, threads, allowed, BOT, HEAD, pr_author="author")

  def test_fixed_replies_and_resolves(self):
    actions = self._plan([{"thread_id": "T", "verdict": "fixed", "reason": "guarded"}], [_thread("T", ["maxtext-bot"])])
    self.assertEqual(len(actions), 1)
    self.assertTrue(actions[0]["resolve"])
    self.assertEqual(actions[0]["reply_to"], 100)
    self.assertIn("Addressed in `bbbbbbb`: guarded", actions[0]["body"])

  def test_unchanged_does_nothing(self):
    self.assertEqual(self._plan([{"thread_id": "T", "verdict": "still_open_unchanged"}], [_thread("T", [BOT])]), [])

  def test_still_open_changed_skipped_when_bot_has_last_word(self):
    verdict = [{"thread_id": "T", "verdict": "still_open_changed", "reason": "r"}]
    self.assertEqual(len(self._plan(verdict, [_thread("T", ["maxtext-bot"])])), 0)
    self.assertEqual(len(self._plan(verdict, [_thread("T", ["maxtext-bot", "author"])])), 1)

  def test_not_allowed_or_resolved_threads_are_ignored(self):
    verdict = [{"thread_id": "T", "verdict": "fixed"}]
    self.assertEqual(self._plan(verdict, [_thread("T", [BOT])], allowed=set()), [])
    self.assertEqual(self._plan(verdict, [_thread("T", [BOT], resolved=True)]), [])
    self.assertEqual(self._plan([{"thread_id": "T", "verdict": "reopen"}], [_thread("T", [BOT])]), [])

  def test_first_verdict_wins(self):
    verdicts = [{"thread_id": "T", "verdict": "fixed"}, {"thread_id": "T", "verdict": "still_open_changed"}]
    actions = self._plan(verdicts, [_thread("T", [BOT, "author"])])
    self.assertEqual([a["verdict"] for a in actions], ["fixed"])

  def test_disputed(self):
    accept = [{"thread_id": "T", "verdict": "disputed_accept", "reason": "ok"}]
    reject = [{"thread_id": "T", "verdict": "disputed_reject", "reason": "no"}]
    self.assertEqual(self._plan(accept, [_thread("T", [BOT])]), [])
    self.assertTrue(self._plan(accept, [_thread("T", [BOT, "author"])])[0]["resolve"])
    actions = self._plan(reject, [_thread("T", [BOT, "author"])])
    self.assertFalse(actions[0]["resolve"])
    self.assertIn("<!-- maxtext-review:followup:disputed_reject -->", actions[0]["body"])
    already = _thread(
        "T",
        [BOT, "author", BOT, "author"],
        bodies=["finding", "no", "<!-- maxtext-review:followup:disputed_reject -->", "still no"],
    )
    self.assertEqual(self._plan(reject, [already]), [])

  def test_disputes_need_trusted_reply(self):
    accept = [{"thread_id": "T", "verdict": "disputed_accept", "reason": "ok"}]
    self.assertEqual(self._plan(accept, [_thread("T", [BOT, "drive-by"])]), [])
    self.assertEqual(self._plan(accept, [_thread("T", [BOT, "drive-by"], association="CONTRIBUTOR")]), [])
    self.assertEqual(len(self._plan(accept, [_thread("T", [BOT, "maintainer"], association="MEMBER")])), 1)


class FakeGitHub:
  """A fake of `gh_api` for one pull request (`o/r#7`), recording write calls."""

  def __init__(self, reviews=(), files_by_sha=None, threads=None, issue_comments=None, fail_on=None, review_comments=0):
    self.reviews = list(reviews)
    self.review_comments = review_comments
    self.files_by_sha = files_by_sha or {}
    self.threads = threads or []
    self.issue_comments = issue_comments or []
    self.fail_on = fail_on
    self.posted = []
    self.replies = []
    self.resolved = []
    self.deleted = []

  def __call__(self, path, method="GET", fields=None, paginate=False):
    del paginate
    if self.fail_on and self.fail_on in path:
      raise state.GitHubError(f"HTTP 502 for {path}")
    if path == "graphql":
      if "resolveReviewThread" in fields["query"]:
        self.resolved.append(fields["threadId"])
        return {}
      return {
          "data": {
              "repository": {
                  "pullRequest": {
                      "reviewThreads": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": self.threads}
                  }
              }
          }
      }
    if path == "repos/o/r/pulls/7":
      return {"head": {"sha": HEAD}, "base": {"ref": "main"}, "user": {"login": "author"}}
    if path.startswith("repos/o/r/pulls/7/reviews/") and method == "DELETE":
      self.deleted.append(int(path.rsplit("/", 1)[1]))
      return {}
    if path.startswith("repos/o/r/pulls/7/reviews/") and "/comments" in path:
      return [{"id": i} for i in range(self.review_comments)]
    if path.startswith("repos/o/r/pulls/7/reviews"):
      return self.reviews
    if path.startswith("repos/o/r/pulls/7/comments/") and path.endswith("/replies"):
      self.replies.append((int(path.split("/")[-2]), fields["body"]))
      return {}
    if path.startswith("repos/o/r/compare/main..."):
      sha = path.rsplit("...", 1)[1].split("?", 1)[0]
      if sha not in self.files_by_sha:
        raise state.GitHubError("HTTP 404", not_found=True)
      return {"files": self.files_by_sha[sha]}
    if path.startswith("repos/o/r/issues/7/comments"):
      if method == "POST":
        self.posted.append(fields["body"])
        return {}
      return self.issue_comments
    raise AssertionError(f"unexpected call {method} {path}")


class PrepareTest(unittest.TestCase):
  """Runs `prepare` against a fake GitHub API."""

  def _run(self, fake, mode="auto", max_auto_reviews="2"):
    """Runs `prepare` and returns `review_mode.json` plus the other outputs."""
    with (
        tempfile.TemporaryDirectory() as tmp,
        mock.patch.object(state, "gh_api", fake),
        mock.patch.dict(os.environ, {"GITHUB_OUTPUT": os.path.join(tmp, "out")}),
    ):
      state.main(
          [
              "prepare",
              "--repository=o/r",
              "--pull-number=7",
              f"--bot-login={BOT}",
              f"--output-dir={tmp}",
              f"--mode={mode}",
              f"--max-auto-reviews={max_auto_reviews}",
          ]
      )
      with open(os.path.join(tmp, "review_mode.json"), encoding="utf-8") as f:
        result = json.load(f)
      with open(os.path.join(tmp, "review_delta.md"), encoding="utf-8") as f:
        result["delta"] = f.read()
      with open(os.path.join(tmp, "previous_threads.json"), encoding="utf-8") as f:
        result["threads"] = json.load(f)
      with open(os.path.join(tmp, "other_findings.json"), encoding="utf-8") as f:
        result["other"] = json.load(f)
      focus_path = pathlib.Path(tmp) / "focus_areas.md"
      result["focus_areas_md"] = focus_path.read_text(encoding="utf-8") if focus_path.exists() else None
      with open(os.path.join(tmp, "out"), encoding="utf-8") as f:
        result["outputs"] = f.read()
    return result

  def test_rebase_only_push_is_skipped(self):
    fake = FakeGitHub(
        [_summary(OLD)], {OLD: [_file("a.py", "@@ -1 +1 @@\n-x\n+y")], HEAD: [_file("a.py", "@@ -9 +9 @@\n-x\n+y")]}
    )
    result = self._run(fake)
    self.assertEqual(result["mode"], "skip")
    self.assertIn("mode=skip", result["outputs"])

  def test_real_change_is_incremental(self):
    fake = FakeGitHub(
        [_summary(OLD)],
        {OLD: [_file("a.py", "+y")], HEAD: [_file("a.py", "+z"), _file("b.py", "+w")]},
        threads=[
            _thread("T", ["maxtext-bot", "author"]),
            _thread("H", ["human"]),
            _thread("R", ["maxtext-bot"], resolved=True, bodies=["old finding"]),
        ],
    )
    result = self._run(fake)
    self.assertEqual(result["mode"], "incremental")
    self.assertEqual(result["head_sha"], HEAD)
    self.assertEqual(result["previous_review_sha"], OLD)
    self.assertEqual([f["filename"] for f in result["changed_files"]], ["a.py", "b.py"])
    self.assertIn("+z", result["delta"])
    self.assertEqual([t["thread_id"] for t in result["threads"]], ["T"])
    self.assertEqual([c["trusted"] for c in result["threads"][0]["comments"]], [False, True])
    self.assertEqual([r["finding"] for r in result["other"]], ["old finding"])
    self.assertEqual((result["delta_lines"], result["prior_review_count"], result["previous_thread_count"]), (2, 1, 1))
    self.assertIn("prepared_at=", result["outputs"])

  def test_reply_reviews_do_not_hide_the_delta(self):
    # The bot's thread replies (empty-body reviews) were submitted after HEAD was pushed; they must not count as a
    # review of HEAD.
    fake = FakeGitHub(
        [_summary(OLD), _summary(HEAD, submitted_at="2026-01-02", body="")],
        {OLD: [_file("a.py", "+y")], HEAD: [_file("a.py", "+z")]},
    )
    self.assertEqual(self._run(fake)["mode"], "incremental")

  def test_unavailable_old_commit_is_full(self):
    result = self._run(FakeGitHub([_summary(OLD)], {HEAD: [_file("a.py", "+z")]}))
    self.assertEqual(result["mode"], "full")

  def test_cap_posts_comment_once(self):
    fake = FakeGitHub([_summary(OLD), _summary(OLD)])
    result = self._run(fake)
    self.assertEqual(result["mode"], "skip")
    self.assertEqual(len(fake.posted), 1)
    self.assertIn(state.CAP_MARKER, fake.posted[0])

  def test_cap_comment_not_repeated(self):
    fake = FakeGitHub([_summary(OLD), _summary(OLD)], issue_comments=[{"body": f"limit\n\n{state.CAP_MARKER}"}])
    self.assertEqual(self._run(fake)["mode"], "skip")
    self.assertEqual(fake.posted, [])

  def test_cap_comment_failure_is_not_fatal(self):
    fake = FakeGitHub([_summary(OLD), _summary(OLD)], fail_on="issues/7/comments")
    self.assertEqual(self._run(fake)["mode"], "skip")

  def test_explicit_request_ignores_cap(self):
    fake = FakeGitHub([_summary(OLD), _summary(HEAD)])
    result = self._run(fake, mode="full")
    self.assertEqual(result["mode"], "full")
    self.assertEqual(fake.posted, [])

  def test_api_failure_degrades(self):
    explicit = self._run(FakeGitHub([_summary(OLD)], fail_on="graphql"), mode="full")
    self.assertEqual(explicit["mode"], "full")
    self.assertEqual(explicit["threads"], [])
    self.assertEqual(explicit["other"], [])
    self.assertIn("previous_thread_count=0", explicit["outputs"])
    self.assertTrue(explicit["focus_areas_md"])
    automatic = self._run(FakeGitHub([_summary(OLD)], fail_on="pulls/7"))
    self.assertEqual(automatic["mode"], "skip")
    self.assertTrue(automatic["focus_areas_md"])

  def test_stale_pending_review_is_deleted(self):
    pending = {"id": 55, "user": {"login": BOT}, "state": "PENDING", "submitted_at": None, "commit_id": OLD, "body": ""}
    other = dict(pending, id=56, user={"login": "human"})
    fake = FakeGitHub([_summary(OLD), pending, other], {OLD: [_file("a.py", "+y")], HEAD: [_file("a.py", "+z")]})
    self.assertEqual(self._run(fake)["mode"], "incremental")
    self.assertEqual(fake.deleted, [55])
    self.assertEqual(self._run(FakeGitHub([pending]), mode="full")["mode"], "full")

  def test_pending_review_kept_when_skipping(self):
    pending = {"id": 55, "user": {"login": BOT}, "state": "PENDING", "submitted_at": None, "commit_id": OLD, "body": ""}
    fake = FakeGitHub([_summary(HEAD), pending])
    self.assertEqual(self._run(fake)["mode"], "skip")
    self.assertEqual(fake.deleted, [])

  def test_pending_review_delete_failure_is_not_fatal(self):
    pending = {"id": 55, "user": {"login": BOT}, "state": "PENDING", "submitted_at": None, "commit_id": OLD, "body": ""}
    fake = FakeGitHub([pending], fail_on="reviews/55")
    result = self._run(fake)
    self.assertEqual(result["mode"], "full")
    self.assertEqual(result["head_sha"], HEAD)

  def test_invalid_limit_uses_default(self):
    fake = FakeGitHub([_summary(OLD)] * 2, {OLD: [_file("a.py", "+y")], HEAD: [_file("a.py", "+z")]})
    self.assertEqual(self._run(fake, max_auto_reviews="lots")["mode"], "incremental")
    self.assertEqual(state.parse_max_auto_reviews(None), state.DEFAULT_MAX_AUTO_REVIEWS)
    self.assertEqual(state.parse_max_auto_reviews("-3"), state.DEFAULT_MAX_AUTO_REVIEWS)
    self.assertEqual(state.parse_max_auto_reviews(" 5 "), 5)
    self.assertEqual(state.DEFAULT_MAX_AUTO_REVIEWS, 5)

  def test_focus_areas_and_pr_stats_written_in_prepare(self):
    files = [
        {"filename": ".github/workflows/ci.yml", "status": "modified", "changes": 10, "patch": "+a"},
        {"filename": "tests/unit/foo_test.py", "status": "added", "changes": 20, "patch": "+b"},
        {"filename": "moved.py", "previous_filename": "old.py", "status": "renamed", "changes": 0},
        {"filename": "edited_move.py", "previous_filename": "old2.py", "status": "renamed", "changes": 4},
    ]
    res = self._run(FakeGitHub([], {HEAD: files}), mode="full")
    self.assertEqual(
        (res["total_files"], res["total_changed_lines"], res["pure_rename_count"], res["large_pr"]), (4, 34, 1, False)
    )
    self.assertIn("GitHub Workflows and CI", res["focus_areas_md"])
    self.assertIn("Test Quality and Runtime Efficiency", res["focus_areas_md"])
    self.assertNotIn("TPU Kernels", res["focus_areas_md"])

  def test_focus_areas_fallback_and_large_pr_and_partial_stats(self):
    none_res = self._run(
        FakeGitHub([], {HEAD: [{"filename": "README.md", "status": "modified", "changes": 3}]}), mode="full"
    )
    self.assertIn("No path-specific focus areas apply", none_res["focus_areas_md"])
    self.assertTrue(
        self._run(FakeGitHub([], {HEAD: [{"filename": "a.py", "status": "modified", "changes": 2501}]}), mode="full")[
            "large_pr"
        ]
    )
    at_lim = [{"filename": f"f{i}.py", "status": "modified", "changes": 100} for i in range(25)]
    self.assertFalse(self._run(FakeGitHub([], {HEAD: at_lim}), mode="full")["large_pr"])
    over_files = [{"filename": f"f{i}.py", "status": "modified", "changes": 1} for i in range(26)]
    self.assertTrue(self._run(FakeGitHub([], {HEAD: over_files}), mode="full")["large_pr"])
    self.assertEqual(
        state.compute_pr_stats(None, pull={"changed_files": None, "additions": 10}),
        {"total_files": 0, "total_changed_lines": 10, "pure_rename_count": 0, "large_pr": False},
    )
    for paths, expected in (
        ([".github/workflows/ci.yml"], ["workflows.md"]),
        (["src/maxtext/configs/base.yml"], ["config-checkpoint.md"]),
        (["src/maxtext/common/checkpointing.py"], ["config-checkpoint.md"]),
        (["src/maxtext/kernels/megablox/ops.py"], ["kernels.md"]),
        (["src/maxtext/m3/attention.py"], ["performance.md"]),
        (["tests/unit/checkpointing_test.py"], ["testing.md"]),
        (["README.md"], []),
    ):
      self.assertEqual(state.select_focus_areas(paths), expected, paths)
    self.assertIn("No path-specific focus areas apply", state.render_focus_areas(None, guides_dir="/nonexistent"))


class ApplyTest(unittest.TestCase):
  """Runs `apply` against a fake GitHub API."""

  def _run(self, fake, previous_threads, response):
    """Runs `apply` with the given earlier thread IDs and model response."""
    with (
        tempfile.TemporaryDirectory() as tmp,
        mock.patch.object(state, "gh_api", fake),
        mock.patch.dict(os.environ, {"GEMINI_RESPONSE": response}),
    ):
      with open(os.path.join(tmp, "previous_threads.json"), "w", encoding="utf-8") as f:
        json.dump([{"thread_id": t} for t in previous_threads], f)
      state.main(
          [
              "apply",
              "--repository=o/r",
              "--pull-number=7",
              f"--bot-login={BOT}",
              f"--output-dir={tmp}",
              f"--head-sha={HEAD}",
          ]
      )
      with open(os.path.join(tmp, "apply_result.json"), encoding="utf-8") as f:
        return json.load(f)

  @staticmethod
  def _response(verdicts):
    return "Review posted.\n```json maxtext-review-verdicts\n" + json.dumps({"verdicts": verdicts}) + "\n```\n"

  def test_replies_and_resolves(self):
    threads = [_thread("F", ["maxtext-bot"]), _thread("C", ["maxtext-bot", "author"]), _thread("X", ["maxtext-bot"])]
    for i, thread in enumerate(threads):
      for comment in thread["comments"]["nodes"]:
        comment["databaseId"] += 10 * i
    fake = FakeGitHub(threads=threads)
    verdicts = [
        {"thread_id": "F", "verdict": "fixed", "reason": "guarded"},
        {"thread_id": "C", "verdict": "still_open_changed", "reason": "moved"},
        {"thread_id": "X", "verdict": "fixed", "reason": "not listed in previous_threads.json"},
    ]
    result = self._run(fake, ["F", "C"], self._response(verdicts))
    self.assertEqual(
        result,
        {
            "status": "applied",
            "verdict_counts": {"fixed": 2, "still_open_changed": 1},
            "replies": 2,
            "resolved": 1,
            "failures": 0,
        },
    )
    self.assertEqual([r[0] for r in fake.replies], [100, 110])
    self.assertIn("Addressed in `bbbbbbb`: guarded", fake.replies[0][1])
    self.assertIn("Still applies after `bbbbbbb`: moved", fake.replies[1][1])
    self.assertEqual(fake.resolved, ["F"])

  def test_reply_failure_continues(self):
    fake = FakeGitHub(threads=[_thread("F", ["maxtext-bot"])], fail_on="/replies")
    result = self._run(fake, ["F"], self._response([{"thread_id": "F", "verdict": "fixed", "reason": "r"}]))
    self.assertEqual(fake.resolved, [])
    self.assertEqual((result["replies"], result["failures"]), (0, 1))

  def test_missing_verdicts_changes_nothing(self):
    fake = FakeGitHub(threads=[_thread("F", ["maxtext-bot"])])
    self.assertEqual(self._run(fake, ["F"], "Review posted, no verdicts.")["status"], "no_verdicts")
    self.assertEqual((fake.replies, fake.resolved), ([], []))
    self.assertEqual(self._run(fake, [], "")["status"], "no_threads")


class FailureClassificationTest(unittest.TestCase):

  def test_classify_failure(self):
    cases = {
        '{"code": 429, "status": "RESOURCE_EXHAUSTED"}': "rate_limited",
        "Error: Too Many Requests": "rate_limited",
        "got status: 503 Service Unavailable": "unavailable",
        "The model is overloaded. Please try again later.": "unavailable",
        "Reached max session turns for this session": "turn_limit",
        "exception TypeError: fetch failed sending request": "network_error",
        "Error when talking to Gemini API: ECONNRESET": "network_error",
        "TypeError: fetch failed": "other",
        "": "other",
        # Stray numbers and lowercase words in a debug log are not transient failures.
        "at parse (file.js:429:12)\nprocessed 503 tokens": "other",
        "Reached max session turns; cache file unavailable": "turn_limit",
        "HTTP 429": "rate_limited",
        "status=503": "unavailable",
        # Precedence: rate_limited > unavailable > network_error > timed_out.
        "Error when talking to Gemini API: ETIMEDOUT\nHTTP 503\nHTTP 429": "rate_limited",
        "Error when talking to Gemini API: socket hang up\nstatus=503": "unavailable",
        '{"session_id": "s1", "error": {"type": "AuthError", "message": "bad token", "code": 401}}': "other",
        'HTTP 429 retrying\n{"session_id": "s1", "error": {"type": "FatalTurnLimitedError", "message": "max"}}': (
            "turn_limit"
        ),
    }
    for text, expected in cases.items():
      self.assertEqual(state.classify_failure(text), expected, text)

  def test_classify_timed_out_and_precedence(self):
    for text, elapsed, expected in (
        ("", 885, "timed_out"),
        ("Loaded cached credentials.\nSearching...\n", 900, "timed_out"),
        ("non-empty", 884, "other"),
        ("HTTP 429", 900, "rate_limited"),
        ("HTTP 503", 900, "unavailable"),
        ("Error when talking to Gemini API: fetch failed", 900, "network_error"),
    ):
      self.assertEqual(state.classify_failure(text, elapsed_seconds=elapsed, timeout_minutes=15), expected)

  def test_compute_backoff_seconds_and_classify_cli(self):
    rng = random.Random(7)
    for attempt in (1, 2, 3):
      self.assertTrue(45 <= state.compute_backoff_seconds(attempt, rng=rng) <= 120)
    with self.assertRaises(ValueError):
      state.compute_backoff_seconds(0, rng=rng)
    with tempfile.TemporaryDirectory() as tmp:
      os.makedirs(os.path.join(tmp, "gemini-artifacts"))
      pathlib.Path(tmp, state.GEMINI_STDERR_LOG).write_text("debug\n[API Error: 503 UNAVAILABLE]\n", encoding="utf-8")
      cwd = os.getcwd()
      os.chdir(tmp)
      try:
        with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": os.path.join(tmp, "out")}):
          state.main(["classify", "--repository=o/r", "--pull-number=7"])
      finally:
        os.chdir(cwd)
      out = dict(line.split("=", 1) for line in pathlib.Path(tmp, "out").read_text(encoding="utf-8").splitlines())
      self.assertEqual((out["failure_type"], out["retryable"]), ("unavailable", "true"))
      self.assertTrue(45 <= int(out["backoff_seconds"]) <= 120)
      out2_path = pathlib.Path(tmp, "out2")
      with (
          mock.patch.dict(
              os.environ, {"GITHUB_OUTPUT": str(out2_path), "STARTED_AT": "1000", "ATTEMPT_TIMEOUT_MINUTES": "15"}
          ),
          mock.patch.object(state.time, "time", return_value=1900),
      ):
        state.main(["classify", "--repository=o/r", "--pull-number=7", f"--stderr-log={os.path.join(tmp, 'missing')}"])
      out2 = dict(line.split("=", 1) for line in out2_path.read_text(encoding="utf-8").splitlines())
      self.assertEqual((out2["failure_type"], out2["retryable"], out2["backoff_seconds"]), ("timed_out", "false", "0"))


class BeforeRetryTest(unittest.TestCase):
  """Runs `before-retry` against a fake GitHub API."""

  SINCE = 1767225600  # 2026-01-01T00:00:00Z

  def _run(self, fake):
    """Runs `before-retry` and returns its step output."""
    with (
        tempfile.TemporaryDirectory() as tmp,
        mock.patch.object(state, "gh_api", fake),
        mock.patch.dict(os.environ, {"GITHUB_OUTPUT": os.path.join(tmp, "out")}),
    ):
      state.main(
          [
              "before-retry",
              "--repository=o/r",
              "--pull-number=7",
              f"--bot-login={BOT}",
              f"--head-sha={HEAD}",
              f"--since={self.SINCE}",
          ]
      )
      with open(os.path.join(tmp, "out"), encoding="utf-8") as f:
        return f.read().strip()

  def test_already_posted_skips_retry(self):
    fake = FakeGitHub([_summary(HEAD, submitted_at="2026-01-01T00:05:00Z")])
    self.assertEqual(self._run(fake), "already_posted=true")

  def test_older_review_does_not_count_and_pending_is_deleted(self):
    pending = {"id": 55, "user": {"login": BOT}, "state": "PENDING", "submitted_at": None, "commit_id": HEAD, "body": ""}
    fake = FakeGitHub([_summary(HEAD, submitted_at="2025-12-31T23:59:00Z"), pending])
    self.assertEqual(self._run(fake), "already_posted=false")
    self.assertEqual(fake.deleted, [55])

  def test_api_failure_skips_retry(self):
    self.assertEqual(self._run(FakeGitHub(fail_on="pulls/7/reviews")), "already_posted=unknown")

  def test_before_retry_removes_stale_stderr_log(self):
    with tempfile.TemporaryDirectory() as tmp:
      stderr_path = pathlib.Path(tmp) / "stderr.log"
      stderr_path.write_text("old 429\n", encoding="utf-8")
      out_path = pathlib.Path(tmp) / "out"
      with (
          mock.patch.object(state, "gh_api", FakeGitHub([])),
          mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out_path)}),
      ):
        state.main(
            [
                "before-retry",
                "--repository=o/r",
                "--pull-number=7",
                f"--bot-login={BOT}",
                f"--head-sha={HEAD}",
                f"--since={self.SINCE}",
                f"--stderr-log={stderr_path}",
            ]
        )
      self.assertFalse(stderr_path.exists())
      self.assertEqual(out_path.read_text(encoding="utf-8").strip(), "already_posted=false")


class TelemetryTest(unittest.TestCase):

  ENV = {
      "REPOSITORY": "o/r",
      "PULL_REQUEST_NUMBER": "7",
      "RUN_ID": "123",
      "RUN_ATTEMPT": "1",
      "TRIGGER": "pull_request.synchronize",
      "REQUESTED_MODE": "auto",
      "STARTED_AT": "1000",
      "PREPARED_AT": "1030",
  }
  MODE = {
      "mode": "incremental",
      "reason": "2 file(s) changed",
      "head_sha": HEAD,
      "changed_files": [{"filename": "a.py", "kind": "changed"}, {"filename": "b.py", "kind": "added"}],
      "delta_lines": 12,
      "prior_review_count": 2,
      "previous_thread_count": 3,
  }

  def test_outcomes(self):
    def outcome(env=None, mode=None, posted=None):
      return state.build_telemetry(dict(self.ENV, **(env or {})), mode or self.MODE, {}, posted, None, 1100)["outcome"]

    self.assertEqual(outcome(mode={"mode": "skip"}), "skipped")
    self.assertEqual(outcome(env={"FIRST_OUTCOME": "success"}, posted={"id": 1}), "posted")
    self.assertEqual(outcome(env={"FIRST_OUTCOME": "failure", "RETRY_OUTCOME": "success"}, posted={"id": 1}), "posted")
    self.assertEqual(outcome(env={"FIRST_OUTCOME": "failure"}), "failed")
    self.assertEqual(outcome(env={"FIRST_OUTCOME": "cancelled"}), "cancelled")
    self.assertEqual(outcome(env={"FIRST_OUTCOME": "success"}), "not_posted")

  def test_retry_skipped_reason(self):
    def reason(already_posted):
      env = dict(self.ENV, ALREADY_POSTED=already_posted)
      return state.build_telemetry(env, self.MODE, {}, None, None, 1100)["retry_skipped_reason"]

    self.assertEqual([reason("true"), reason("unknown"), reason("false")], ["already_posted", "api_error", ""])

  def test_record(self):
    env = dict(self.ENV, FIRST_OUTCOME="failure", FIRST_FAILURE_TYPE="rate_limited", RETRY_OUTCOME="success")
    apply_result = {"status": "applied", "verdict_counts": {"fixed": 2}, "replies": 2, "resolved": 2, "failures": 0}
    record = state.build_telemetry(env, self.MODE, apply_result, {"id": 9}, 3, 1100, tokens={"total": 50})
    expected = {
        "pull_request": 7,
        "trigger": "pull_request.synchronize",
        "mode": "incremental",
        "delta_files": 2,
        "delta_lines": 12,
        "prior_bot_reviews": 2,
        "earlier_threads": 3,
        "outcome": "posted",
        "first_attempt": "failure",
        "first_failure_type": "rate_limited",
        "retried": True,
        "inline_comments": 3,
        "verdicts": {"fixed": 2},
        "threads_resolved": 2,
        "job_seconds": 100,
        "review_seconds": 70,
        "tokens": {"total": 50},
    }
    self.assertEqual({k: record[k] for k in expected}, expected)
    summary = state.render_telemetry_summary(record)
    self.assertIn("| outcome | posted |", summary)
    self.assertIn("| verdicts | fixed: 2 |", summary)

  def test_token_stats(self):
    stdout = json.dumps(
        {
            "response": "Review posted.",
            "stats": {
                "models": {
                    "gemini-pro": {
                        "api": {"totalRequests": 4},
                        "tokens": {"prompt": 100, "candidates": 20, "total": 120},
                    },
                    "gemini-flash": {"api": {"totalRequests": 1}, "tokens": {"prompt": 10, "total": 10, "cached": 5}},
                }
            },
        }
    )
    self.assertEqual(
        state.gemini_token_stats(stdout),
        {"requests": 5, "prompt": 110, "candidates": 20, "cached": 5, "thoughts": 0, "total": 130},
    )
    self.assertEqual(state.gemini_token_stats("not json"), {})
    self.assertEqual(state.gemini_token_stats("{}"), {})

  def test_end_to_end(self):
    fake = FakeGitHub([dict(_summary(HEAD, submitted_at="1970-01-01T00:20:00Z"), id=9)], review_comments=2)
    with tempfile.TemporaryDirectory() as tmp:
      state.write_json(os.path.join(tmp, "review_mode.json"), self.MODE)
      env = dict(self.ENV, FIRST_OUTCOME="success", GITHUB_STEP_SUMMARY=os.path.join(tmp, "summary.md"))
      with mock.patch.object(state, "gh_api", fake), mock.patch.dict(os.environ, env):
        state.main(
            [
                "telemetry",
                "--repository=o/r",
                "--pull-number=7",
                f"--bot-login={BOT}",
                f"--output-dir={tmp}",
                f"--output={os.path.join(tmp, 'telemetry.json')}",
            ]
        )
      with open(os.path.join(tmp, "telemetry.json"), encoding="utf-8") as f:
        record = json.load(f)
      with open(os.path.join(tmp, "summary.md"), encoding="utf-8") as f:
        summary = f.read()
    self.assertEqual((record["outcome"], record["inline_comments"], record["apply_status"]), ("posted", 2, ""))
    self.assertIn("MaxText Gemini review run", summary)

  def test_missing_state_still_writes_record(self):
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}):
      state.main(
          [
              "telemetry",
              "--repository=o/r",
              "--pull-number=7",
              f"--output-dir={tmp}",
              f"--output={os.path.join(tmp, 'telemetry.json')}",
          ]
      )
      with open(os.path.join(tmp, "telemetry.json"), encoding="utf-8") as f:
        self.assertEqual(json.load(f)["outcome"], "not_posted")


class GhApiTest(unittest.TestCase):
  """Tests `gh_api` with a fake `gh` process."""

  def _run(self, returncode=0, stdout="", stderr="", **kwargs):
    completed = mock.Mock(returncode=returncode, stdout=stdout, stderr=stderr)
    with mock.patch.object(state.subprocess, "run", return_value=completed) as run:
      result = state.gh_api(**kwargs)
    return result, run.call_args[0][0], run.call_args[1]

  def test_paginated_lists_are_flattened(self):
    result, cmd, kwargs = self._run(stdout=json.dumps([[1, 2], [3]]), path="repos/o/r/pulls/7/reviews", paginate=True)
    self.assertEqual(result, [1, 2, 3])
    self.assertIn("--slurp", cmd)
    self.assertEqual(kwargs["timeout"], 60)

  def test_fields_and_rest_stdin_input(self):
    _, cmd, kwargs = self._run(
        stdout="{}", path="graphql", method="POST", fields={"query": "q", "number": 7, "cursor": None}
    )
    self.assertEqual(cmd[-4:], ["-f", "query=q", "-F", "number=7"])
    self.assertIsNone(kwargs.get("input"))
    _, gcmd, gkwargs = self._run(
        stdout="[]", path="repos/o/r/pulls", method="GET", fields={"state": "open", "per_page": 100}
    )
    self.assertEqual(gcmd[-4:], ["-f", "state=open", "-F", "per_page=100"])
    self.assertIsNone(gkwargs.get("input"))
    res, rcmd, rkwargs = self._run(
        stdout='{"id": 1}', path="repos/o/r/issues/7/comments", method="POST", fields={"body": "hi", "x": None}
    )
    self.assertEqual(res, {"id": 1})
    self.assertIn("--input", rcmd)
    self.assertIn("-", rcmd)
    self.assertEqual(json.loads(rkwargs["input"]), {"body": "hi"})

  def test_errors_and_repo_validation(self):
    with self.assertRaises(state.GitHubError) as error:
      self._run(returncode=1, stderr="gh: Not Found (HTTP 404)", path="repos/o/r/pulls/7")
    self.assertTrue(error.exception.not_found)
    with self.assertRaises(state.GitHubError) as error:
      self._run(returncode=1, stderr="HTTP 502", path="repos/o/r/pulls/7")
    self.assertFalse(error.exception.not_found)
    with self.assertRaises(state.GitHubError):
      self._run(stdout=json.dumps({"errors": [{"message": "bad"}]}), path="graphql")
    self.assertIsNone(self._run(stdout="", path="repos/o/r/pulls/7/comments/1/replies")[0])
    with mock.patch.object(state.subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd=["gh"], timeout=60)):
      with self.assertRaises(state.GitHubError):
        state.gh_api("repos/o/r/pulls/7")
    for bad in ("o/../r", "-flag/r", "o/-repo", "o/r\n", "noslash", "o/r/extra"):
      with self.assertRaises(SystemExit, msg=bad):
        state.main(["classify", f"--repository={bad}", "--pull-number=7"])


class WorkflowSettingsPolicyContractTest(unittest.TestCase):
  """Enforces Gemini CLI v0.71+ PolicyEngine and prompt contracts."""

  def test_gemini_review_workflow_and_prompt_contract(self):
    wf_text = (_REPO_ROOT / ".github" / "workflows" / "gemini_review.yml").read_text(encoding="utf-8")
    match = re.search(r"(?m)^(\s*)settings:\s*\|-\s*\n", wf_text)
    self.assertIsNotNone(match)
    indent = match.group(1)
    lines = wf_text[match.end() :].splitlines()
    end = next((i for i, l in enumerate(lines) if l.strip() and len(l) - len(l.lstrip(" ")) <= len(indent)), len(lines))
    settings = json.loads("\n".join(line[len(indent) :] if line.strip() else "" for line in lines[:end]))
    self.assertLessEqual(settings["model"]["maxSessionTurns"], 60)
    self.assertEqual(len(re.findall(r"(?m)^\s*timeout-minutes:\s*15\b", wf_text)), 2)
    self.assertIn("timeout-minutes: 35", wf_text)
    tools = settings.get("tools") or {}
    self.assertNotIn("shell", tools)
    core, allowed = tools.get("core") or [], tools.get("allowed") or []
    self.assertTrue(core)
    for bad in ("write_file", "replace", "web_fetch", "run_shell_command(gh)", "run_shell_command(git)"):
      self.assertNotIn(bad, core)
    include_tools = settings["mcpServers"]["github"]["includeTools"]
    self.assertEqual(len(include_tools), 7)
    self.assertEqual(set(allowed), {f"mcp_github_{t}" for t in include_tools})
    for entry in core + allowed:
      self.assertNotIn("*", entry)
    for entry in allowed:
      self.assertNotIn("(", entry)
    redaction = settings["security"]["environmentVariableRedaction"]
    self.assertIs(redaction["enabled"], True)
    self.assertNotIn("GITHUB_TOKEN", redaction["allowed"])
    prompt_cfg = tomllib.loads((_REPO_ROOT / ".gemini" / "commands" / "maxtext-review.toml").read_text(encoding="utf-8"))
    self.assertIn("!{cat .gemini/focus_areas.md}", prompt_cfg["prompt"])
    self.assertNotIn("!{cat .agents/review/workflows.md}", prompt_cfg["prompt"])
    for token in ("pure_rename_count", "large_pr", "60"):
      self.assertIn(token, prompt_cfg["prompt"])


if __name__ == "__main__":
  # buffer=True hides the script's `::warning::` output, which GitHub would show as annotations, unless a test fails.
  unittest.main(buffer=True)
