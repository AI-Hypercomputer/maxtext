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

"""Data formats of the multi-model review: findings, cross-checks, merge results, and summaries.

Each model response ends with one fenced JSON block, tagged with `REVIEW_TAG`, `CHECKS_TAG`, or `MERGE_TAG`. Model
output is untrusted: the parsers here check every type, enum, and range, drop the items that do not conform, and record
why, so that one malformed item never blocks the rest of the review. Finding keys (`P1`, `S2`, ...) are assigned here
from the reviewer role, never taken from a model, so that the two reviewers' numbering cannot collide.
"""

from collections.abc import Callable
import dataclasses
import json
import re

PRIMARY = "primary"
SECONDARY = "secondary"
KEY_PREFIX = {PRIMARY: "P", SECONDARY: "S"}

SEVERITY_EMOJI = {"critical": "🔴", "high": "🟠", "medium": "🟡"}
SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2}
CATEGORIES = ("Description", "Bug", "Spec", "Tests", "Alignment", "Complexity", "Size", "Perf", "Security")
SIDES = ("RIGHT", "LEFT")

VERDICT_REAL = "real"
VERDICT_NOT_REAL = "not_real"
VERDICT_UNSURE = "unsure"
VERDICTS = (VERDICT_REAL, VERDICT_NOT_REAL, VERDICT_UNSURE)

REVIEW_TAG = "maxtext-multi-model-review"
CHECKS_TAG = "maxtext-multi-model-checks"
MERGE_TAG = "maxtext-multi-model-merge"

MAX_FINDINGS = 30
MAX_CHECKS = 2 * MAX_FINDINGS
MAX_SUMMARY_ITEMS_PARSED = 10
MAX_PATH_CHARS = 300
MAX_BODY_CHARS = 1_500
MAX_SUGGESTION_CHARS = 3_000
MAX_QUOTE_CHARS = 500
MAX_REASON_CHARS = 300
MAX_VERDICT_CHARS = 300
MAX_ITEM_CHARS = 600
MAX_SPEC_CHARS = 6_000
# Finding keys are `P1` to `P9999` (and `S...`), as `_KEY_RE` checks when a review is read back.
MAX_FINDING_ID = 9_999
# Longer integers in model output stay text, so that an integer field rejects only that item: `int` raises for more than
# 4,300 digits, which would lose the whole response.
_MAX_INT_DIGITS = 9

_EMOJI_SEVERITY = {emoji: name for name, emoji in SEVERITY_EMOJI.items()}
_CATEGORY_BY_LOWER = {category.lower(): category for category in CATEGORIES}
_KEY_RE = re.compile(r"^[PS][1-9][0-9]{0,3}$")


class SchemaError(ValueError):
  """A model-written item is missing a required value or has a value of the wrong type or range."""


@dataclasses.dataclass(frozen=True)
class Evidence:
  """The code that a finding rests on, quoted from the pull request."""

  path: str
  line: int
  quote: str


@dataclasses.dataclass(frozen=True)
class Finding:
  """One problem reported by a reviewer, anchored to lines of the diff.

  Attributes:
    key: Unique key across both reviewers (`P<id>` or `S<id>`), assigned by this module.
    reviewer: `PRIMARY` or `SECONDARY`.
    path: Repository path of the commented file.
    side: `RIGHT` for added lines (after-side line numbers) or `LEFT` for removed lines (before-side line numbers).
    start_line: First commented line; equal to `line` for a single-line comment.
    line: Last commented line.
    severity: A key of `SEVERITY_EMOJI`.
    category: One of `CATEGORIES`, or "" if the model gave none.
    body: The comment text.
    evidence: The code that the finding rests on.
    suggestion: Replacement for lines `start_line` to `line`, or None.
  """

  key: str
  reviewer: str
  path: str
  side: str
  start_line: int
  line: int
  severity: str
  category: str
  body: str
  evidence: Evidence
  suggestion: str | None = None


@dataclasses.dataclass(frozen=True)
class SummaryItem:
  """One "Top issues" entry of the review summary; `finding` is the key of the finding it points to, or ""."""

  category: str
  text: str
  severity: str = ""
  finding: str = ""


@dataclasses.dataclass(frozen=True)
class Summary:
  """The review summary: a one-line verdict, the top issues, and (in full reviews) the inferred spec table."""

  verdict: str
  top_issues: tuple[SummaryItem, ...] = ()
  spec_markdown: str = ""


@dataclasses.dataclass(frozen=True)
class Review:
  """One reviewer's output. `parsed` is False when the response had no usable review block (the reviewer failed)."""

  reviewer: str
  parsed: bool
  findings: tuple[Finding, ...] = ()
  summary: Summary | None = None
  problems: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Check:
  """A verdict on one finding.

  Attributes:
    key: Key of the finding that was checked.
    verdict: One of `VERDICTS`.
    same_as: Key of the checker's own finding that is the same problem, or "".
    reason: One short sentence naming the lines that decide it.
  """

  key: str
  verdict: str
  same_as: str = ""
  reason: str = ""


@dataclasses.dataclass(frozen=True)
class Merge:
  """The fresh primary pass that finishes the review.

  Attributes:
    second_findings: Verdicts on the secondary findings; `same_as` names the matching primary finding, or "".
    contested: Re-checks of the primary findings that the secondary reviewer marked `not_real` or `unsure`.
    summary: The summary of the final review, or None.
    problems: Why items were dropped while parsing.
  """

  second_findings: tuple[Check, ...] = ()
  contested: tuple[Check, ...] = ()
  summary: Summary | None = None
  problems: tuple[str, ...] = ()


def truncate(text: str, max_chars: int) -> str:
  """Shortens `text` to at most `max_chars` characters, ending with an ellipsis when it was cut."""
  return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def _json_int(text: str) -> int | str:
  return int(text) if len(text.lstrip("-")) <= _MAX_INT_DIGITS else text


def extract_block(text: str, tag: str) -> dict | None:
  """Returns the JSON object of the last ```json <tag> fence in a model response, or None if it is missing or invalid.

  Only the last fence counts, so that a draft earlier in the response cannot replace the final answer.
  """
  if not text:
    return None
  # Responses may use Windows or old Mac line endings; the fence pattern expects "\n". JSON strings cannot contain a
  # raw carriage return, so this changes only line breaks.
  text = text.replace("\r\n", "\n").replace("\r", "\n")
  blocks = re.findall(r"```json[ \t]+" + re.escape(tag) + r"[ \t]*\n(.*?)\n[ \t]*```", text, flags=re.DOTALL)
  if not blocks:
    return None
  try:
    # `strict=False` accepts raw line breaks and tabs inside strings, which models often write in long text such as a
    # spec table or a code suggestion; strict parsing would lose the whole response.
    data = json.loads(blocks[-1], strict=False, parse_int=_json_int)
  except (ValueError, RecursionError):  # Invalid JSON, or nested too deeply to parse.
    return None
  return data if isinstance(data, dict) else None


def _text(raw: dict, name: str, max_chars: int) -> str:
  value = raw.get(name)
  if not isinstance(value, str) or not value.strip():
    raise SchemaError(f"`{name}` must be a non-empty string")
  return truncate(value.strip(), max_chars)


def _quoted_int(value: object) -> object:
  """Returns a quoted number such as " 12 ", which models sometimes write, as an int; anything else unchanged.

  Only ASCII digits count: `str.isdigit` also accepts characters such as "²", which `int` rejects.
  """
  digits = value.strip() if isinstance(value, str) else ""
  if digits.isascii() and digits.isdigit() and len(digits) <= _MAX_INT_DIGITS:
    return int(digits)
  return value


def _positive_int(raw: dict, name: str, default: int | None = None) -> int:
  value = raw.get(name)
  if value is None:  # Missing or JSON null: an optional field falls back to its default.
    value = default
  value = _quoted_int(value)
  if isinstance(value, bool) or not isinstance(value, int) or value < 1:
    raise SchemaError(f"`{name}` must be a positive integer")
  return value


def _path(value: object) -> str:
  if not isinstance(value, str) or not value.strip():
    raise SchemaError("`path` must be a non-empty string")
  path = value.strip()
  if len(path) > MAX_PATH_CHARS or path.startswith("/") or "\\" in path:
    raise SchemaError("`path` must be a relative repository path")
  if any(part in ("", ".", "..") for part in path.split("/")):
    raise SchemaError("`path` must be a relative repository path")
  return path


def _severity(value: object) -> str:
  if isinstance(value, str):
    # Accept the forms a model may copy from the protocol, e.g. "🟠", "🟠 High", "**high**", or "[critical]".
    cleaned = value.strip().strip("[]*").strip()
    name = _EMOJI_SEVERITY.get(cleaned[:1]) or cleaned.lower()
    if name in SEVERITY_RANK:
      return name
  raise SchemaError("`severity` must be critical, high, or medium")


def _category(value: object) -> str:
  if not isinstance(value, str):
    return ""
  # Also accept the summary template's form, e.g. "[Bug]" or "**[Bug]**".
  return _CATEGORY_BY_LOWER.get(value.strip().strip("[]*").strip().lower(), "")


def _suggestion(value: object) -> str | None:
  """Returns the suggested code, or None if there is none or it is too long to post safely."""
  if value is None or value == "":
    return None
  if not isinstance(value, str):
    raise SchemaError("`suggestion` must be a string")
  code = value.replace("\r\n", "\n").rstrip("\n")
  return code if len(code) <= MAX_SUGGESTION_CHARS else None


def _evidence(value: object, default_path: str) -> Evidence:
  """Parses the evidence object; a quote over `MAX_QUOTE_CHARS` is cut to its first line."""
  if not isinstance(value, dict):
    raise SchemaError("`evidence` must be an object with `line` and `quote`")
  path = _path(value.get("path") or default_path)
  line = _positive_int(value, "line")
  quote = value.get("quote")
  if not isinstance(quote, str) or not quote.strip():
    raise SchemaError("`evidence.quote` must be a non-empty string")
  quote = quote.replace("\r\n", "\n").strip("\n")
  if len(quote) > MAX_QUOTE_CHARS:
    quote = quote.splitlines()[0][:MAX_QUOTE_CHARS]
  return Evidence(path=path, line=line, quote=quote)


def parse_finding(raw: object, reviewer: str) -> Finding:
  """Parses one model-written finding; `raw["id"]` is the reviewer's own number for it.

  Raises:
    SchemaError: If a required field is missing or invalid.
  """
  if not isinstance(raw, dict):
    raise SchemaError("finding must be an object")
  number = _positive_int(raw, "id")
  if number > MAX_FINDING_ID:
    raise SchemaError(f"`id` must be at most {MAX_FINDING_ID}")
  path = _path(raw.get("path"))
  side = str(raw.get("side") or "RIGHT").strip().upper()
  if side not in SIDES:
    raise SchemaError("`side` must be RIGHT or LEFT")
  line = _positive_int(raw, "line")
  start_line = _positive_int(raw, "start_line", default=line)
  if start_line > line:
    raise SchemaError("`start_line` must not be after `line`")
  return Finding(
      key=f"{KEY_PREFIX[reviewer]}{number}",
      reviewer=reviewer,
      path=path,
      side=side,
      start_line=start_line,
      line=line,
      severity=_severity(raw.get("severity")),
      category=_category(raw.get("category")),
      body=_text(raw, "body", MAX_BODY_CHARS),
      evidence=_evidence(raw.get("evidence"), default_path=path),
      suggestion=_suggestion(raw.get("suggestion")),
  )


def _summary_item(raw: object, ref: Callable[[object], str]) -> SummaryItem:
  if not isinstance(raw, dict):
    raise SchemaError("must be an object")
  category = _category(raw.get("category"))
  if not category:
    raise SchemaError(f"`category` must be one of {', '.join(CATEGORIES)}")
  severity = raw.get("severity")
  return SummaryItem(
      category=category,
      text=_text(raw, "text", MAX_ITEM_CHARS),
      severity="" if severity in (None, "") else _severity(severity),
      finding=ref(raw.get("finding")),
  )


def _parse_summary(raw: object, ref: Callable[[object], str]) -> tuple[Summary | None, list[str]]:
  """Parses a summary object; `ref` maps a `finding` reference to a finding key, or "" if it names none."""
  if raw is None:
    return None, []
  if not isinstance(raw, dict):
    return None, ["`summary` must be an object"]
  verdict = raw.get("verdict")
  if not isinstance(verdict, str) or not verdict.strip():
    return None, ["`summary.verdict` must be a non-empty string"]
  problems = []
  raw_items = raw.get("top_issues") or []
  if not isinstance(raw_items, list):
    problems.append("`summary.top_issues` must be a list")
    raw_items = []
  if len(raw_items) > MAX_SUMMARY_ITEMS_PARSED:
    problems.append(f"only the first {MAX_SUMMARY_ITEMS_PARSED} top issues are kept")
  items = []
  for index, item in enumerate(raw_items[:MAX_SUMMARY_ITEMS_PARSED]):
    try:
      items.append(_summary_item(item, ref))
    except SchemaError as error:
      problems.append(f"summary.top_issues[{index}]: {error}")
  spec = raw.get("spec_markdown") or ""
  if not isinstance(spec, str):
    problems.append("`summary.spec_markdown` must be a string")
    spec = ""
  summary = Summary(
      verdict=truncate(verdict.strip(), MAX_VERDICT_CHARS),
      top_issues=tuple(items),
      spec_markdown=truncate(spec.strip(), MAX_SPEC_CHARS),
  )
  return summary, problems


def parse_review(text: str, reviewer: str) -> Review:
  """Parses a reviewer's response; the result has `parsed=False` if the response has no valid review block."""
  if reviewer not in KEY_PREFIX:
    raise ValueError(f"unknown reviewer: {reviewer}")
  block = extract_block(text, REVIEW_TAG)
  if block is None:
    return Review(reviewer=reviewer, parsed=False, problems=("no valid review block",))
  problems = []
  raw_findings = block.get("findings") or []
  if not isinstance(raw_findings, list):
    problems.append("`findings` must be a list")
    raw_findings = []
  if len(raw_findings) > MAX_FINDINGS:
    problems.append(f"only the first {MAX_FINDINGS} findings are kept")
  findings, seen = [], set()
  for index, raw in enumerate(raw_findings[:MAX_FINDINGS]):
    try:
      finding = parse_finding(raw, reviewer)
    except SchemaError as error:
      problems.append(f"findings[{index}]: {error}")
      continue
    if finding.key in seen:
      problems.append(f"findings[{index}]: duplicate id")
      continue
    if finding.suggestion is None and raw.get("suggestion"):
      problems.append(f"findings[{index}]: suggestion dropped (too long)")
    seen.add(finding.key)
    findings.append(finding)

  prefix = KEY_PREFIX[reviewer]

  def ref(value: object) -> str:
    # Only findings that parsed can be referenced, as in `parse_merge`. Like ids, references may be quoted numbers.
    value = _quoted_int(value)
    key = f"{prefix}{value}" if isinstance(value, int) and not isinstance(value, bool) else ""
    return key if key in seen else ""

  summary, summary_problems = _parse_summary(block.get("summary"), ref)
  return Review(
      reviewer=reviewer,
      parsed=True,
      findings=tuple(findings),
      summary=summary,
      problems=tuple(problems + summary_problems),
  )


def _key(value: object) -> str:
  """Normalizes a model-written finding key such as " p1 " to "P1"; returns "" for anything else."""
  return value.strip().upper() if isinstance(value, str) else ""


def _verdict(value: object) -> str | None:
  """Returns the verdict, accepting variants such as "Real", "Not real", or "NOT-REAL"; None if it is none of them."""
  if not isinstance(value, str):
    return None
  name = re.sub(r"[\s-]+", "_", value.strip().strip("[]*").strip().lower())
  return name if name in VERDICTS else None


def _parse_check_list(
    raw: object, label: str, checked_keys: set[str], same_as_keys: set[str], same_as_field: str
) -> tuple[tuple[Check, ...], list[str]]:
  """Parses a list of verdicts; returns `(checks, problems)`. An invalid `same_as` is cleared, not fatal."""
  if raw is None:
    return (), []
  if not isinstance(raw, list):
    return (), [f"`{label}` must be a list"]
  checks, problems, seen = [], [], set()
  for index, item in enumerate(raw[:MAX_CHECKS]):
    where = f"{label}[{index}]"
    if not isinstance(item, dict):
      problems.append(f"{where}: must be an object")
      continue
    key = _key(item.get("id"))
    if key not in checked_keys:
      problems.append(f"{where}: `id` must name a listed finding")
      continue
    if key in seen:
      problems.append(f"{where}: duplicate id")
      continue
    verdict = _verdict(item.get("verdict"))
    if verdict is None:
      problems.append(f"{where}: `verdict` must be one of {', '.join(VERDICTS)}")
      continue
    same_as = _key(item.get(same_as_field))
    if same_as and same_as not in same_as_keys:
      problems.append(f"{where}: `{same_as_field}` does not name a listed finding")
      same_as = ""
    reason = item.get("reason")
    reason = truncate(" ".join(reason.split()), MAX_REASON_CHARS) if isinstance(reason, str) else ""
    seen.add(key)
    checks.append(Check(key=key, verdict=verdict, same_as=same_as, reason=reason))
  return tuple(checks), problems


def parse_checks(
    text: str, checked_keys: set[str], own_keys: set[str]
) -> tuple[tuple[Check, ...], tuple[str, ...]] | None:
  """Parses a cross-check response.

  Args:
    text: The checker's response.
    checked_keys: Keys of the findings that the checker was asked to check.
    own_keys: Keys of the checker's own findings, which `same_as_mine` may name.

  Returns:
    `(checks, problems)`, or None if the response has no valid checks block (the cross-check failed).
  """
  block = extract_block(text, CHECKS_TAG)
  if block is None or not isinstance(block.get("checks"), list):
    return None
  checks, problems = _parse_check_list(block["checks"], "checks", checked_keys, own_keys, "same_as_mine")
  return checks, tuple(problems)


def parse_merge(text: str, primary_keys: set[str], secondary_keys: set[str]) -> Merge | None:
  """Parses the merge pass response, or returns None if it has no valid merge block (the merge pass failed)."""
  block = extract_block(text, MERGE_TAG)
  if block is None:
    return None
  second, second_problems = _parse_check_list(
      block.get("second_findings"), "second_findings", secondary_keys, primary_keys, "same_as"
  )
  contested, contested_problems = _parse_check_list(block.get("contested"), "contested", primary_keys, set(), "same_as")
  all_keys = primary_keys | secondary_keys

  def ref(value: object) -> str:
    key = _key(value)
    return key if key in all_keys else ""

  summary, summary_problems = _parse_summary(block.get("summary"), ref)
  return Merge(
      second_findings=second,
      contested=contested,
      summary=summary,
      problems=tuple(second_problems + contested_problems + summary_problems),
  )


def review_to_json(review: Review) -> dict:
  """Returns the JSON form of a review, as read back by `review_from_json`."""
  return dataclasses.asdict(review)


def review_from_json(data: object) -> Review:
  """Reads a review written by `review_to_json`, checking every field again with the same rules as model output."""
  if not isinstance(data, dict) or data.get("reviewer") not in KEY_PREFIX:
    raise SchemaError("review must be an object with a known `reviewer`")
  reviewer = data["reviewer"]
  findings = []
  for raw in data.get("findings") or []:
    key = raw.get("key") if isinstance(raw, dict) else None
    if not isinstance(key, str) or not _KEY_RE.match(key) or key[0] != KEY_PREFIX[reviewer]:
      raise SchemaError(f"invalid finding key: {key!r}")
    findings.append(parse_finding({**raw, "id": int(key[1:])}, reviewer))
  keys = {finding.key for finding in findings}

  def ref(value: object) -> str:
    # Only findings in this review can be referenced, as in `parse_review` and `parse_merge`.
    return value if isinstance(value, str) and value in keys else ""

  summary, _ = _parse_summary(data.get("summary"), ref)
  return Review(
      reviewer=reviewer,
      parsed=bool(data.get("parsed")),
      findings=tuple(findings),
      summary=summary,
      problems=tuple(str(problem) for problem in data.get("problems") or []),
  )
