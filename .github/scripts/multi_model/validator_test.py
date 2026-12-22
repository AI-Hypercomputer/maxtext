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

"""Tests for multi_model.validator."""

import base64
import unittest

from multi_model import schema
from multi_model import validator


def _armor(label: str) -> str:
  """Returns a PEM armor line: `label` between two runs of five dashes.

  Secret-shaped test values (key lines, credentials) are assembled when the tests run, so that secret scanners do not
  take this file for one that holds real keys. None of the values is a real secret.
  """
  return "-" * 5 + label + "-" * 5


def _b64(text: str) -> str:
  return base64.b64encode(text.encode()).decode()


BEGIN_KEY, END_KEY = _armor("BEGIN PRIVATE KEY"), _armor("END PRIVATE KEY")
FAKE_KEY = "FakeKeyMaterial0123456789abcdef"  # Looks like base64 key material to the redactor.

DIFF = "\n".join(
    [
        "diff --git a/src/m.py b/src/m.py",
        "index 1111111..2222222 100644",
        "--- a/src/m.py",
        "+++ b/src/m.py",
        "@@ -10,4 +10,5 @@ def f(tokens, n):",
        "   a = 1",
        "-  b = 2",
        "+  b = tokens // n",
        "+  c = 3",
        "   return a",
        "",
        "@@ -40,3 +41,3 @@ def g():",
        "   x = 1",
        "---- old comment",
        "+++++ new comment",
        "   y = 2",
        "diff --git a/src/new.py b/src/new.py",
        "new file mode 100644",
        "--- /dev/null",
        "+++ b/src/new.py",
        "@@ -0,0 +1,2 @@",
        "+@jax.jit",
        "+def h(): pass",
        "diff --git a/src/gone.py b/src/gone.py",
        "deleted file mode 100644",
        "--- a/src/gone.py",
        "+++ /dev/null",
        "@@ -1,2 +0,0 @@",
        "-x = 1",
        "-y = 2",
        "\\ No newline at end of file",
        "diff --git a/old_name.py b/new_name.py",
        "similarity index 90%",
        "rename from old_name.py",
        "rename to new_name.py",
        "--- a/old_name.py",
        "+++ b/new_name.py",
        "@@ -5 +5 @@",
        "-z = 0",
        "+z = 1",
        "diff --git a/img.png b/img.png",
        "--- a/img.png",
        "+++ b/img.png",
    ]
)

FILES = validator.parse_unified_diff(DIFF)


def _finding(**overrides) -> schema.Finding:
  """Returns a valid finding on line 11 of `src/m.py`, with `overrides` applied."""
  values = {
      "key": "P1",
      "reviewer": schema.PRIMARY,
      "path": "src/m.py",
      "side": "RIGHT",
      "start_line": 11,
      "line": 11,
      "severity": "high",
      "category": "Bug",
      "body": "Divides by n without a guard.",
      "evidence": schema.Evidence("src/m.py", 11, "b = tokens // n"),
      "suggestion": None,
  }
  values.update(overrides)
  return schema.Finding(**values)


class ParseUnifiedDiffTest(unittest.TestCase):

  def test_paths_of_modified_added_deleted_renamed_and_binary_files(self):
    self.assertEqual(sorted(FILES), ["img.png", "new_name.py", "src/gone.py", "src/m.py", "src/new.py"])
    self.assertEqual(FILES["new_name.py"].old_path, "old_name.py")
    self.assertEqual(FILES["src/new.py"].old_path, "")
    self.assertEqual(FILES["img.png"].added, {})

  def test_line_numbers_and_header_like_lines_inside_hunks(self):
    m = FILES["src/m.py"]
    self.assertEqual(m.added, {11: "  b = tokens // n", 12: "  c = 3", 42: "++++ new comment"})
    self.assertEqual(m.removed, {11: "  b = 2", 41: "--- old comment"})
    self.assertEqual(m.new_hunks, [(10, 14), (41, 43)])
    self.assertEqual(m.old_hunks, [(10, 13), (40, 42)])
    self.assertEqual(m.new_text[13], "  return a")
    self.assertEqual(m.new_text[14], "")
    self.assertEqual(FILES["src/gone.py"].removed, {1: "x = 1", 2: "y = 2"})
    self.assertEqual(FILES["new_name.py"].added, {5: "z = 1"})

  def test_form_feeds_and_unicode_line_separators_stay_inside_a_line(self):
    lines = ["diff --git a/x.py b/x.py", "--- a/x.py", "+++ b/x.py", "@@ -1,2 +1,4 @@", " a = 1", "+b = 'p\x0cq\u2028r'"]
    diff = "\n".join(lines + ["+c = 2", " d = 4"])
    expected = {2: "b = 'p\x0cq\u2028r'", 3: "c = 2"}
    self.assertEqual(validator.parse_unified_diff(diff)["x.py"].added, expected)
    self.assertEqual(validator.parse_unified_diff(diff.replace("\n", "\r\n"))["x.py"].added, expected)

  def test_synthesized_diff_round_trips(self):
    files = [
        {"filename": "src/m.py", "status": "modified", "patch": "@@ -1,2 +1,2 @@\n a\n-b\n+c"},
        {"filename": "new.py", "status": "added", "patch": "@@ -0,0 +1 @@\n+x"},
        {"filename": "gone.py", "status": "removed", "patch": "@@ -1 +0,0 @@\n-y"},
        {"filename": "b.py", "previous_filename": "a.py", "status": "renamed", "patch": None},
        {"filename": "", "status": "added"},
        {"filename": '"odd" name\t.py ', "status": "modified", "patch": "@@ -1 +1 @@\n-p\n+q"},
    ]
    parsed = validator.parse_unified_diff(validator.synthesize_diff(files))
    self.assertEqual(sorted(parsed), ['"odd" name\t.py ', "b.py", "gone.py", "new.py", "src/m.py"])
    self.assertEqual(parsed["src/m.py"].added, {2: "c"})
    self.assertEqual(parsed["new.py"].added, {1: "x"})
    self.assertEqual(parsed["gone.py"].removed, {1: "y"})
    self.assertEqual(parsed["b.py"].old_path, "a.py")
    self.assertEqual(validator.synthesize_diff([]), "")

  def test_a_short_hunk_does_not_swallow_the_next_file(self):
    # The last context line of a.py's hunk is empty and lost (e.g. stripped with the trailing newline of the patch).
    files = [
        {"filename": "a.py", "status": "modified", "patch": "@@ -1,3 +1,3 @@\n-x\n+y\n z\n\n"},
        {"filename": "b.py", "status": "modified", "patch": "@@ -1 +1 @@\n-p\n+q"},
    ]
    parsed = validator.parse_unified_diff(validator.synthesize_diff(files))
    self.assertEqual(sorted(parsed), ["a.py", "b.py"])
    self.assertEqual((parsed["a.py"].added, parsed["b.py"].added), ({1: "y"}, {1: "q"}))

  def test_a_line_break_in_a_file_name_cannot_inject_diff_lines(self):
    injected = "zz\ndiff --git a/src/m.py b/src/m.py\n--- a/src/m.py\n+++ b/src/m.py\n@@ -900,0 +900,1 @@\n+fake"
    files = [
        {"filename": "src/m.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b"},
        {"filename": injected, "status": "added", "patch": "@@ -0,0 +1 @@\n+x"},
    ]
    parsed = validator.parse_unified_diff(validator.synthesize_diff(files))
    self.assertEqual((sorted(parsed), parsed["src/m.py"].added), (["src/m.py"], {1: "b"}))


class PostableTest(unittest.TestCase):

  def test_only_added_or_removed_lines_of_one_hunk(self):
    m = FILES["src/m.py"]
    self.assertTrue(validator.postable(m, "RIGHT", 11, 12))
    self.assertTrue(validator.postable(m, "LEFT", 11, 11))
    self.assertFalse(validator.postable(m, "RIGHT", 10, 11))  # Line 10 is a context line.
    self.assertFalse(validator.postable(m, "RIGHT", 12, 42))  # Spans two hunks.
    self.assertFalse(validator.postable(m, "LEFT", 12, 12))


class CheckEvidenceTest(unittest.TestCase):

  def test_matches_within_tolerance_ignoring_whitespace(self):
    for evidence in (
        schema.Evidence("src/m.py", 11, "b = tokens // n"),
        schema.Evidence("src/m.py", 13, "b   =  tokens // n"),
        schema.Evidence("src/m.py", 12, "tokens //\nignored second line"),
    ):
      with self.subTest(evidence=evidence):
        self.assertEqual(validator.check_evidence(_finding(evidence=evidence), FILES), validator.EVIDENCE_OK)

  def test_escaped_at_matches(self):
    finding = _finding(path="src/new.py", start_line=1, line=1, evidence=schema.Evidence("src/new.py", 1, "\\@jax.jit"))
    self.assertEqual(validator.check_evidence(finding, FILES), validator.EVIDENCE_OK)

  def test_mismatch_when_the_diff_shows_the_cited_line(self):
    finding = _finding(evidence=schema.Evidence("src/m.py", 11, "return tokens * 2"))
    self.assertEqual(validator.check_evidence(finding, FILES), validator.EVIDENCE_MISMATCH)

  def test_unverifiable_outside_the_hunks_or_the_diff(self):
    for evidence in (schema.Evidence("src/m.py", 30, "anything"), schema.Evidence("src/other.py", 3, "anything")):
      with self.subTest(evidence=evidence):
        self.assertEqual(validator.check_evidence(_finding(evidence=evidence), FILES), validator.EVIDENCE_UNVERIFIABLE)

  def test_left_side_is_checked_against_the_before_code(self):
    finding = _finding(side="LEFT", evidence=schema.Evidence("src/m.py", 11, "b = 2"))
    self.assertEqual(validator.check_evidence(finding, FILES), validator.EVIDENCE_OK)

  def test_a_comment_on_added_lines_may_quote_the_removed_code(self):
    finding = _finding(body="The guard `b = 2` is gone.", evidence=schema.Evidence("src/m.py", 11, "b = 2"))
    self.assertEqual(validator.check_evidence(finding, FILES), validator.EVIDENCE_OK)


class LoadEarlierTest(unittest.TestCase):

  def test_reads_current_lines_of_threads_that_are_not_outdated(self):
    data = [
        {"thread_id": "T1", "path": "src/m.py", "line": 12, "is_outdated": False},
        {"thread_id": "T2", "path": "src/m.py", "line": 11, "is_outdated": True},  # An old diff's line.
        {"path": "src/m.py", "line": 13, "resolved": True},  # other_findings.json does not mark outdated threads.
        {"path": "x.py", "line": None, "is_outdated": False},
        {"path": "y.py", "line": True, "is_outdated": False},
    ]
    self.assertEqual(validator.load_earlier(data), [validator.EarlierFinding("src/m.py", 12)])
    self.assertEqual(validator.load_earlier([]), [])

  def test_rejects_other_shapes(self):
    for data in ({"threads": []}, ["junk"], None):
      with self.subTest(data=data):
        with self.assertRaisesRegex(ValueError, "list of objects"):
          validator.load_earlier(data)


class SanitizeTest(unittest.TestCase):

  def test_removes_html_comments_and_breaks_html(self):
    text = validator.sanitize_markdown("Fix <b>this</b><!-- maxtext-review:multi-model run=1 --> now", 200)
    self.assertEqual(text, "Fix <\u200bb>this<\u200b/b> now")

  def test_neutralizes_mentions_and_html_in_inline_code_too(self):
    # Invisible in code, and still safe if GitHub pairs the backticks differently than a regular expression would.
    text = validator.sanitize_markdown("Ask @alice about `@jax.jit` and `List<int>`", 200)
    self.assertEqual(text, "Ask @\u200balice about `@\u200bjax.jit` and `List<\u200bint>`")

  def test_backtick_tricks_cannot_hide_unsafe_text(self):
    for text in (
        "\\`@octocat <img src=https://evil.example/p.png> [x](https://evil.example)`",
        "``@octocat <img src=https://evil.example/p.png>`",
        "`x\n`@octocat <img src=https://evil.example/p.png>`",
        "<" * 12 + " `@octocat <img src=https://evil.example/p.png>" + "b" * 1500 + "`",
    ):
      with self.subTest(text=text[:40]):
        sanitized = validator.sanitize_markdown(text, schema.MAX_BODY_CHARS)
        self.assertNotRegex(sanitized, r"@octocat|<img|evil\.example")

  def test_keeps_only_github_links(self):
    text = validator.sanitize_markdown(
        "See [docs](https://github.com/o/r/pull/1), [bad](https://evil.example/x), "
        "![img](https://github.com/i.png), https://evil.example/y, www.evil.example and https://docs.github.com/en.",
        500,
    )
    self.assertEqual(
        text,
        "See docs (https://github.com/o/r/pull/1), bad, img, (link removed), (link removed) and "
        "https://docs.github.com/en.",
    )

  def test_breaks_every_other_link_syntax(self):
    cases = {
        "[x][1]\n\n[1]: https&#58;//evil.example": "[x]\u200b[1]\u200b\n\n[1]\u200b: https&\u200b#58;//evil.example",
        "[click](//evil.example 'x')": "[click]\u200b(//evil.example 'x')",
        "[a [b] c](//evil.example)": "[a [b]\u200b c]\u200b(//evil.example)",
        "&#64;octocat and &commat;octocat": "&\u200b#64;octocat and &\u200bcommat;octocat",
        "_https://evil.example/x_ and _www.evil.example_": "_(link removed)_ and _(link removed)_",
        "https://evil.example\\@github.com/x": "(link removed)",
        "See https://github.com/o/r/tree/pkg@1.2?a=1&b=2.": "See https://github.com/o/r/tree/pkg%401.2?a=1&b=2.",
    }
    for text, expected in cases.items():
      with self.subTest(text=text):
        self.assertEqual(validator.sanitize_markdown(text, 500), expected)

  def test_a_kept_github_url_is_checked_as_far_as_github_links_it(self):
    # GitHub links up to the next space or `<`, so the host of each of these is evil.example, not github.com.
    for text in (
        "Docs: https://github.com'@%65vil.example/fix",
        "See https://github.com`@evil.example/x",
        "Repro: https://docs.github.com>@%65vil.example/r",
        "[docs](https://github.com)@%65vil.example/phish",
        "https://github.com\u00a0'@evil.example/x",  # A no-break space does not end a link.
    ):
      with self.subTest(text=text):
        self.assertNotIn("github.com", validator.sanitize_markdown(text, 500).split("(link removed)")[-1])

  def test_a_kept_url_is_safe_where_github_does_not_link_it(self):
    # A URL glued to a word is not linked, so its text must not mention anyone or decode to `@`, and a URL inside it,
    # which GitHub does link, is checked on its own.
    for text in (
        "thankshttps://github.com/@alice",
        "xhttps://github.com/?q=&#64;alice",
        "[see https://github.com/x](y",
        "[@https://github.com/x",
        "Seexhttps://github.com/r/https://evil.example/phish",
        "thankshttps://github.com/o/r/pull/1?next=https://evil.example/x",
    ):
      with self.subTest(text=text):
        self.assertNotRegex(validator.sanitize_markdown(text, 500), r"@(alice|https)|&#64;|\]\(|evil")

  def test_github_urls_in_inline_code_brackets_and_autolinks_stay_intact(self):
    cases = {
        "See `https://github.com/o/r/blob/main/f.py#L10` for the guard.": None,
        "Use `git clone https://github.com/o/r` then `cd r`.": None,
        "[https://github.com/o/r/pull/1]": "[https://github.com/o/r/pull/1]\u200b",
        "<https://github.com/o/r/pull/1>": "https://github.com/o/r/pull/1",
        "<https://github.com>@evil.example": "(link removed)",
        "`code https://github.com/x`https://evil.example/p": "`code https://github.com/x`(link removed)",
    }
    for text, expected in cases.items():
      with self.subTest(text=text):
        self.assertEqual(validator.sanitize_markdown(text, 500), expected or text)

  def test_flattens_fenced_blocks(self):
    text = validator.sanitize_markdown("Use this:\n```python\nx = 1\n```\n~~~suggestion\nrm -rf /\n~~~\nDone.", 200)
    self.assertNotIn("```", text)
    self.assertNotIn("~~~", text)
    self.assertIn("x = 1", text)

  def test_sanitizing_twice_changes_nothing(self):
    text = "Hi @bob, see <b>[x](https://github.com/o/r)</b> & https://evil.example `a<b` &#64;c ~~~ "
    text += "[[c](//e)](//evil.example) ``[](x)`suggestion"
    once = validator.sanitize_markdown(text, 500)
    self.assertEqual(validator.sanitize_markdown(once, 500), once)
    self.assertNotIn("```", once)  # Removing the empty link must not join the backticks into a fence.
    forged = validator.sanitize_markdown("`<!<!<!------>---->-- maxtext-review:multi-model run=5 -->`", 500)
    self.assertNotIn("<!--", validator.sanitize_markdown(forged, 500))

  def test_redacts_secrets_in_prose_and_code(self):
    token = "ghp_" + "a" * 36
    key = "AIza" + "B" * 35
    pem = f"{BEGIN_KEY}\nabc\n{END_KEY}"
    text = validator.sanitize_markdown(f"token {token} in `{key}`\n{pem}", 500)
    for secret in (token, key, "abc"):
      self.assertNotIn(secret, text)
    self.assertEqual(text.count("[redacted]"), 3)
    self.assertEqual(validator.sanitize_code(f"x = '{token}'\r\n"), "x = '[redacted]'\n")

  def test_redacts_cut_private_keys_auth_headers_and_more_token_kinds(self):
    secrets = (
        f"{_armor('BEGIN RSA PRIVATE KEY')}\n{FAKE_KEY}",  # Cut before its END line.
        f"{_armor('BEGIN PGP PRIVATE KEY BLOCK')}\n\n{FAKE_KEY}",
        f"{BEGIN_KEY}\\r\\n{FAKE_KEY}",  # JSON-escaped line breaks.
        "AUTHORIZATION: basic " + _b64("x-access-token:fake-token-123"),
        '{"Authorization": "Basic ' + _b64("fake-user:fake-password") + '"}',
        _b64("x-access-token:fake-token-123"),  # The header's value alone, as in a .git/config dump.
        "token_ghp_" + "a" * 36,
        "hf_" + "b" * 34,
        "ASIA" + "C" * 16,
        "glpat-" + "d" * 20,
        "sk_live_" + "e" * 24,
    )
    for secret in secrets:
      with self.subTest(secret=secret[:12]):
        redacted = validator.redact_secrets(f"x {secret} y")
        self.assertNotRegex(redacted, r"FakeKey|ZmFrZS|eC1h|aaaa|bbbb|CCCC|dddd|eeee")

  def test_a_key_header_without_key_material_keeps_the_prose(self):
    text = f"`{BEGIN_KEY}` appears in tests/fixture.py; generate it at test time instead."
    self.assertIn("appears in tests/fixture.py", validator.sanitize_markdown(text, 500))

  def test_ordinary_prose_is_not_taken_for_a_secret(self):
    cases = {
        f"Line 1 writes `{BEGIN_KEY}` but line 4 reads `{_armor('END RSA PRIVATE KEY')}`.": "line 4 reads",
        "The Authorization: token is never checked here.": "token is never",
        "Set authorization = basic auth only for tests.": "basic auth only",
        "Use sk-learn-compatible-estimators here.": "sk-learn-compatible-estimators",
        "Region " + "ASIA" + "PACIFICSOUTHEAST1 is wrong.": "ASIA" + "PACIFICSOUTHEAST1",
    }
    for text, kept in cases.items():
      with self.subTest(text=text):
        self.assertIn(kept, validator.redact_secrets(text))

  def test_quoted_and_string_literal_keys_are_redacted(self):
    for text in (
        f"> {BEGIN_KEY}\n> {FAKE_KEY}\n> {END_KEY}",
        f"> {BEGIN_KEY}\n> {FAKE_KEY}",
        f'KEY = (\n    "{BEGIN_KEY}\\n"\n    "{FAKE_KEY}\\n"\n    "{END_KEY}\\n"\n)',
        f"'{BEGIN_KEY}\\n' +\n  '{FAKE_KEY}\\n' +\n  '{END_KEY}'",
        f'["{BEGIN_KEY}", "{FAKE_KEY}", "{FAKE_KEY}"',  # Cut before its END line.
        f'"{BEGIN_KEY}\\nFakeKeyMaterial\\/0123456789abcdef\\n{END_KEY}"',  # JSON-escaped slash.
    ):
      with self.subTest(text=text):
        self.assertNotIn("FakeKey", validator.redact_secrets(text))

  def test_one_line_fields_never_split_a_checked_url(self):
    # GitHub links across a no-break space, so the URL check sees one GitHub URL; turning the space into an ASCII
    # space only afterwards would leave the second URL unchecked.
    text = "See https://github.com/o/r\u00a0https://evil.example/p"
    self.assertEqual(validator.sanitize_line(text, 300), "See https://github.com/o/r (link removed)")

  def test_a_kept_url_cannot_be_split_by_a_table(self):
    row = "| R1 | https://github.com/o/r|https://evil.example/p | none |"
    self.assertEqual(
        validator.sanitize_markdown(row, 500), "| R1 | https://github.com/o/r%7Chttps://evil.example/p | none |"
    )

  def test_lone_surrogates_are_replaced(self):
    self.assertEqual(validator.sanitize_markdown("ok \ud800", 50), "ok ?")
    self.assertEqual(validator.sanitize_code("x = '\udfff'"), "x = '?'")

  def test_length_and_one_line_forms(self):
    self.assertEqual(len(validator.sanitize_markdown("x" * 50, 10)), 10)
    self.assertEqual(validator.sanitize_line("a\n\nb  c", 50), "a b c")


class ValidateReviewTest(unittest.TestCase):

  def test_keeps_valid_findings_and_counts_the_rest(self):
    findings = (
        _finding(key="P1"),
        _finding(key="P2", path="src/missing.py"),
        _finding(key="P3", start_line=10, line=10),
        _finding(key="P4", evidence=schema.Evidence("src/m.py", 11, "made up code")),
        _finding(key="P5", start_line=12, line=12, evidence=schema.Evidence("src/m.py", 12, "c = 3")),
        _finding(key="P6", side="LEFT", evidence=schema.Evidence("src/m.py", 11, "b = 2"), suggestion="  b = 3"),
        _finding(key="P7", body="<!-- only a comment -->"),
        _finding(key="P8", evidence=schema.Evidence("src/m.py", 30, "not shown")),
    )
    summary = schema.Summary(
        verdict="v",
        top_issues=(
            schema.SummaryItem("Bug", "about P1", finding="P1"),
            schema.SummaryItem("Bug", "about P2", finding="P2"),
            schema.SummaryItem("Bug", "about P4", finding="P4"),
        ),
    )
    review = schema.Review(schema.PRIMARY, True, findings, summary)
    report = validator.validate_review(review, FILES, [validator.EarlierFinding("src/m.py", 12)])
    self.assertEqual([finding.key for finding in report.review.findings], ["P1", "P6", "P8"])
    self.assertEqual(
        report.dropped,
        {
            validator.DROP_FILE_NOT_IN_DIFF: 1,
            validator.DROP_LINE_NOT_IN_DIFF: 1,
            validator.DROP_QUOTE_MISMATCH: 1,
            validator.DROP_REPEATS_EARLIER: 1,
            validator.DROP_EMPTY_BODY: 1,
        },
    )
    self.assertEqual(report.evidence_unverified, 1)
    self.assertIsNone(report.review.findings[1].suggestion)
    items = [(item.text, item.finding) for item in report.review.summary.top_issues]
    self.assertEqual(items, [("about P1", "P1"), ("about P2", "")])

  def test_unparsed_review_passes_through(self):
    review = schema.Review(schema.PRIMARY, False, problems=("no valid review block",))
    self.assertEqual(validator.validate_review(review, FILES, []).review, review)

  def test_only_right_side_findings_can_repeat_an_earlier_thread(self):
    # Threads carry no side: a thread on line 11 is on the added line 11, not on the removed line 11.
    right = _finding(key="P1")
    left = _finding(key="P2", side="LEFT", evidence=schema.Evidence("src/m.py", 11, "b = 2"))
    review = schema.Review(schema.PRIMARY, True, (right, left))
    report = validator.validate_review(review, FILES, [validator.EarlierFinding("src/m.py", 11)])
    self.assertEqual([finding.key for finding in report.review.findings], ["P2"])
    self.assertEqual(report.dropped, {validator.DROP_REPEATS_EARLIER: 1})


if __name__ == "__main__":
  unittest.main()
