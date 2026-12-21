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

"""Tests for multi_model.schema."""

import json
import unittest
from unittest import mock

from multi_model import schema


def _response(tag: str, data: object, prose: str = "Notes.") -> str:
  return f"{prose}\n```json {tag}\n{json.dumps(data)}\n```\n"


def _raw_finding(**overrides) -> dict:
  """Returns a valid model-written finding, with `overrides` applied."""
  raw = {
      "id": 1,
      "path": "src/m.py",
      "side": "RIGHT",
      "start_line": 11,
      "line": 12,
      "severity": "high",
      "category": "Bug",
      "body": "Breaks when n is 0.",
      "evidence": {"line": 11, "quote": "b = tokens // n"},
  }
  raw.update(overrides)
  return raw


class ExtractBlockTest(unittest.TestCase):

  def test_last_fence_with_the_tag_wins(self):
    text = _response(schema.REVIEW_TAG, {"draft": True}) + _response(schema.REVIEW_TAG, {"findings": []})
    self.assertEqual(schema.extract_block(text, schema.REVIEW_TAG), {"findings": []})

  def test_windows_and_old_mac_line_endings(self):
    for newline in ("\r\n", "\r"):
      with self.subTest(newline=repr(newline)):
        text = _response(schema.REVIEW_TAG, {"findings": []}).replace("\n", newline)
        self.assertEqual(schema.extract_block(text, schema.REVIEW_TAG), {"findings": []})

  def test_other_tags_invalid_json_and_non_objects_are_ignored(self):
    self.assertIsNone(schema.extract_block(_response(schema.CHECKS_TAG, {"checks": []}), schema.REVIEW_TAG))
    self.assertIsNone(schema.extract_block(f"```json {schema.REVIEW_TAG}\n{{not json\n```", schema.REVIEW_TAG))
    self.assertIsNone(schema.extract_block(_response(schema.REVIEW_TAG, [1, 2]), schema.REVIEW_TAG))
    self.assertIsNone(schema.extract_block("", schema.REVIEW_TAG))

  def test_raw_line_breaks_and_tabs_inside_strings_are_accepted(self):
    body = '{"findings": [], "summary": {"verdict": "One\tissue.", "spec_markdown": "| R1 |\n| --- |"}}'
    block = schema.extract_block(f"```json {schema.REVIEW_TAG}\n{body}\n```", schema.REVIEW_TAG)
    self.assertEqual(block["summary"], {"verdict": "One\tissue.", "spec_markdown": "| R1 |\n| --- |"})


class ParseReviewTest(unittest.TestCase):

  def _parse(self, data: object, reviewer: str = schema.PRIMARY) -> schema.Review:
    return schema.parse_review(_response(schema.REVIEW_TAG, data), reviewer)

  def test_keys_come_from_the_reviewer_and_defaults_apply(self):
    raw = _raw_finding(severity="🔴", category="perf")
    del raw["side"], raw["start_line"]
    review = self._parse({"findings": [raw]}, schema.SECONDARY)
    self.assertTrue(review.parsed)
    finding = review.findings[0]
    self.assertEqual((finding.key, finding.reviewer, finding.side), ("S1", schema.SECONDARY, "RIGHT"))
    self.assertEqual((finding.start_line, finding.line), (12, 12))
    self.assertEqual((finding.severity, finding.category), ("critical", "Perf"))
    self.assertEqual(finding.evidence, schema.Evidence("src/m.py", 11, "b = tokens // n"))

  def test_invalid_findings_are_dropped_with_reasons(self):
    findings = [
        _raw_finding(id=1),
        _raw_finding(id=2, severity="low"),
        _raw_finding(id=3, start_line=13, line=12),
        _raw_finding(id=4, body="  "),
        _raw_finding(id=5, path="../etc/passwd"),
        _raw_finding(id=1),
        _raw_finding(id=6, evidence={"line": 11}),
        _raw_finding(id=7, line=True),
        "not an object",
    ]
    review = self._parse({"findings": findings})
    self.assertEqual([finding.key for finding in review.findings], ["P1"])
    self.assertEqual(len(review.problems), 8)
    self.assertRegex(review.problems[0], r"^findings\[1\]: `severity`")
    self.assertRegex(review.problems[4], r"^findings\[5\]: duplicate id")

  def test_unknown_category_is_cleared_not_fatal(self):
    review = self._parse({"findings": [_raw_finding(category="Style")]})
    self.assertEqual(review.findings[0].category, "")

  def test_bracketed_categories_are_accepted(self):
    summary = {
        "verdict": "v",
        "top_issues": [{"category": "[Bug]", "text": "a"}, {"category": "**[Spec]**", "text": "b"}],
    }
    review = self._parse({"findings": [_raw_finding(category="**[Perf]**")], "summary": summary})
    self.assertEqual(review.findings[0].category, "Perf")
    self.assertEqual([item.category for item in review.summary.top_issues], ["Bug", "Spec"])
    self.assertEqual(review.problems, ())

  def test_null_optional_fields_fall_back_to_defaults(self):
    raw = _raw_finding(side=None, start_line=None, category=None, suggestion=None)
    review = self._parse({"findings": [raw, _raw_finding(id=2, line=None)]})
    finding = review.findings[0]
    self.assertEqual((finding.side, finding.start_line, finding.line), ("RIGHT", 12, 12))
    self.assertEqual((finding.category, finding.suggestion), ("", None))
    # A required field that is null still drops the finding.
    self.assertEqual([f.key for f in review.findings], ["P1"])
    self.assertRegex(review.problems[0], r"^findings\[1\]: `line`")

  def test_severity_variants_are_accepted(self):
    variants = ["**High**", "[critical]", "🟠 high", "🔴", " medium "]
    findings = [_raw_finding(id=i, severity=variant) for i, variant in enumerate(variants, start=1)]
    review = self._parse({"findings": findings + [_raw_finding(id=9, severity="🟢 low")]})
    self.assertEqual([f.severity for f in review.findings], ["high", "critical", "high", "critical", "medium"])
    self.assertEqual(len(review.problems), 1)  # 🟢 is still rejected: the protocol bans it.

  def test_quoted_numbers_are_accepted(self):
    raw = _raw_finding(id="3", start_line="11", line=" 12 ", evidence={"line": "11", "quote": "b"})
    review = self._parse({"findings": [raw, _raw_finding(id=4, line="12a")]})
    finding = review.findings[0]
    self.assertEqual((finding.key, finding.start_line, finding.line, finding.evidence.line), ("P3", 11, 12, 11))
    self.assertEqual(len(review.findings), 1)
    self.assertRegex(review.problems[0], r"^findings\[1\]: `line`")

  def test_findings_beyond_the_cap_are_dropped(self):
    review = self._parse({"findings": [_raw_finding(id=i) for i in range(1, schema.MAX_FINDINGS + 3)]})
    self.assertEqual(len(review.findings), schema.MAX_FINDINGS)
    self.assertIn(f"only the first {schema.MAX_FINDINGS} findings are kept", review.problems)

  def test_long_text_is_truncated_and_a_long_suggestion_dropped(self):
    raw = _raw_finding(body="x" * (schema.MAX_BODY_CHARS + 50), suggestion="y" * (schema.MAX_SUGGESTION_CHARS + 1))
    review = self._parse({"findings": [raw]})
    finding = review.findings[0]
    self.assertEqual(len(finding.body), schema.MAX_BODY_CHARS)
    self.assertTrue(finding.body.endswith("…"))
    self.assertIsNone(finding.suggestion)
    self.assertIn("findings[0]: suggestion dropped (too long)", review.problems)

  def test_suggestion_keeps_its_indentation(self):
    review = self._parse({"findings": [_raw_finding(suggestion="    return x\r\n")]})
    self.assertEqual(review.findings[0].suggestion, "    return x")

  def test_missing_block_means_the_reviewer_failed(self):
    review = schema.parse_review("I ran out of time.", schema.PRIMARY)
    self.assertFalse(review.parsed)
    self.assertEqual(review.findings, ())
    self.assertIsNone(review.summary)

  def test_summary_items_and_references(self):
    summary = {
        "verdict": " Two bugs. ",
        "top_issues": [
            {"category": "bug", "text": "First.", "finding": 2, "severity": "critical"},
            {"category": "Style", "text": "Nit."},
            {"category": "Tests", "text": "No test.", "finding": "x"},
            {"category": "Perf", "text": "Slow.", "finding": 7},
        ],
        "spec_markdown": "| R1 | ✅ |",
    }
    review = self._parse({"findings": [_raw_finding(id=2)], "summary": summary})
    self.assertEqual(review.summary.verdict, "Two bugs.")
    items = [(item.category, item.finding, item.severity) for item in review.summary.top_issues]
    # There is no finding 7 (never reported, or it failed to parse), so that item points to no finding.
    self.assertEqual(items, [("Bug", "P2", "critical"), ("Tests", "", ""), ("Perf", "", "")])
    self.assertEqual(review.summary.spec_markdown, "| R1 | ✅ |")
    self.assertEqual(len(review.problems), 1)
    self.assertRegex(review.problems[0], r"summary.top_issues\[1\]: `category`")

  def test_quoted_finding_references_are_accepted(self):
    summary = {"verdict": "v", "top_issues": [{"category": "Bug", "text": "t", "finding": " 2 "}]}
    review = self._parse({"findings": [_raw_finding(id=2)], "summary": summary})
    self.assertEqual(review.summary.top_issues[0].finding, "P2")

  def test_digits_other_than_ascii_are_rejected_without_crashing(self):
    # "²".isdigit() is True, but int("²") raises.
    summary = {"verdict": "v", "top_issues": [{"category": "Bug", "text": "t", "finding": "\u00b2"}]}
    review = self._parse({"findings": [_raw_finding(id="\u00b2"), _raw_finding(id=2, line="\u00b2")], "summary": summary})
    self.assertEqual(review.findings, ())
    self.assertEqual([problem.split(":")[0] for problem in review.problems], ["findings[0]", "findings[1]"])
    self.assertEqual(review.summary.top_issues[0].finding, "")

  def test_huge_numbers_drop_only_their_items(self):
    # int() raises for more than 4,300 digits.
    huge = "9" * 5000
    findings = [
        json.dumps(_raw_finding()).replace('"id": 1', f'"id": {huge}'),
        json.dumps(_raw_finding(id=f"{huge}")),
        json.dumps(_raw_finding(id=3)).replace('"line": 12', f'"line": -{huge}'),
        json.dumps(_raw_finding(id=4)),
    ]
    summary = {"verdict": "v", "top_issues": [{"category": "Bug", "text": "t", "finding": huge}]}
    body = '{"findings": [' + ", ".join(findings) + '], "summary": ' + json.dumps(summary) + "}"
    review = schema.parse_review(f"```json {schema.REVIEW_TAG}\n{body}\n```", schema.PRIMARY)
    self.assertEqual([finding.key for finding in review.findings], ["P4"])
    self.assertEqual(len(review.problems), 3)
    self.assertEqual(review.summary.top_issues[0].finding, "")

  def test_deep_nesting_cannot_crash_parsing(self):
    # Whether the parser gives up depends on the stack (Python 3.14 parses this with a large one), so either outcome is
    # fine as long as nothing raises and no finding comes out of it.
    nested = "[" * 100_000 + "]" * 100_000
    review = schema.parse_review(f'```json {schema.REVIEW_TAG}\n{{"findings": {nested}}}\n```', schema.PRIMARY)
    self.assertEqual(review.findings, ())
    with mock.patch.object(schema.json, "loads", side_effect=RecursionError("too deep")):
      self.assertIsNone(schema.extract_block(_response(schema.REVIEW_TAG, {"findings": []}), schema.REVIEW_TAG))

  def test_ids_above_the_key_range_are_dropped(self):
    review = self._parse(
        {"findings": [_raw_finding(id=schema.MAX_FINDING_ID), _raw_finding(id=schema.MAX_FINDING_ID + 1)]}
    )
    self.assertEqual([finding.key for finding in review.findings], ["P9999"])
    self.assertRegex(review.problems[0], r"^findings\[1\]: `id` must be at most 9999")
    self.assertEqual(schema.review_from_json(schema.review_to_json(review)), review)

  def test_unknown_reviewer_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "unknown reviewer"):
      schema.parse_review("", "third")


class ParseChecksTest(unittest.TestCase):

  def test_valid_and_invalid_checks(self):
    checks = [
        {"id": "P1", "verdict": "real", "same_as_mine": "S2", "reason": "Line  12\n divides."},
        {"id": "P2", "verdict": "not_real", "same_as_mine": "S9", "reason": "Guarded."},
        {"id": "P3", "verdict": "maybe"},
        {"id": "P7", "verdict": "real"},
        {"id": "P1", "verdict": "unsure"},
    ]
    parsed = schema.parse_checks(_response(schema.CHECKS_TAG, {"checks": checks}), {"P1", "P2", "P3"}, {"S1", "S2"})
    self.assertIsNotNone(parsed)
    result, problems = parsed
    expected = (
        schema.Check("P1", schema.VERDICT_REAL, "S2", "Line 12 divides."),
        schema.Check("P2", schema.VERDICT_NOT_REAL, "", "Guarded."),
    )
    self.assertEqual(result, expected)
    self.assertEqual(len(problems), 4)

  def test_missing_or_malformed_block_means_the_cross_check_failed(self):
    self.assertIsNone(schema.parse_checks("timed out", {"P1"}, set()))
    self.assertIsNone(schema.parse_checks(_response(schema.CHECKS_TAG, {"checks": "none"}), {"P1"}, set()))

  def test_verdict_and_key_spelling_variants_are_accepted(self):
    checks = [
        {"id": "P1", "verdict": "Real", "same_as_mine": " s1 "},
        {"id": " p2 ", "verdict": "Not real"},
        {"id": "P3", "verdict": "NOT-REAL"},
        {"id": "P4", "verdict": " **Unsure** "},
        {"id": "P5", "verdict": "maybe"},
    ]
    text = _response(schema.CHECKS_TAG, {"checks": checks})
    result, problems = schema.parse_checks(text, {"P1", "P2", "P3", "P4", "P5"}, {"S1"})
    self.assertEqual(
        [(check.key, check.verdict, check.same_as) for check in result],
        [("P1", "real", "S1"), ("P2", "not_real", ""), ("P3", "not_real", ""), ("P4", "unsure", "")],
    )
    self.assertEqual(len(problems), 1)


class ParseMergeTest(unittest.TestCase):

  def test_verdicts_contested_and_summary(self):
    data = {
        "second_findings": [
            {"id": "S1", "verdict": "real", "same_as": "P1"},
            {"id": "S2", "verdict": "real", "same_as": ""},
            {"id": "P1", "verdict": "real"},
        ],
        "contested": [{"id": "P2", "verdict": "not_real", "reason": "Guard at line 80."}],
        "summary": {
            "verdict": "OK.",
            "top_issues": [
                {"category": "Bug", "text": "x", "finding": "S2"},
                {"category": "Bug", "text": "y", "finding": "S9"},
            ],
        },
    }
    merge = schema.parse_merge(_response(schema.MERGE_TAG, data), {"P1", "P2"}, {"S1", "S2"})
    self.assertEqual([check.key for check in merge.second_findings], ["S1", "S2"])
    self.assertEqual(merge.second_findings[0].same_as, "P1")
    self.assertEqual(merge.contested, (schema.Check("P2", schema.VERDICT_NOT_REAL, "", "Guard at line 80."),))
    self.assertEqual([item.finding for item in merge.summary.top_issues], ["S2", ""])
    self.assertEqual(len(merge.problems), 1)

  def test_missing_block_means_the_merge_pass_failed(self):
    self.assertIsNone(schema.parse_merge("no answer", {"P1"}, {"S1"}))


class ReviewJsonTest(unittest.TestCase):

  def _review(self) -> schema.Review:
    data = {
        "findings": [_raw_finding(suggestion="  x = 1")],
        "summary": {"verdict": "v", "top_issues": [{"category": "Bug", "text": "t", "finding": 1}]},
    }
    return schema.parse_review(_response(schema.REVIEW_TAG, data), schema.PRIMARY)

  def test_round_trip(self):
    review = self._review()
    data = json.loads(json.dumps(schema.review_to_json(review)))
    self.assertEqual(schema.review_from_json(data), review)

  def test_rejects_keys_of_the_other_reviewer(self):
    data = schema.review_to_json(self._review())
    data["reviewer"] = schema.SECONDARY
    with self.assertRaisesRegex(schema.SchemaError, "invalid finding key"):
      schema.review_from_json(data)

  def test_reference_to_a_missing_finding_is_cleared_on_load(self):
    data = json.loads(json.dumps(schema.review_to_json(self._review())))
    data["summary"]["top_issues"].append({"category": "Bug", "text": "x", "finding": "P9"})
    review = schema.review_from_json(data)
    self.assertEqual([item.finding for item in review.summary.top_issues], ["P1", ""])


if __name__ == "__main__":
  unittest.main()
