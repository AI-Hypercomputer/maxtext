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

"""Builds the cross-check and merge prompt inputs, and merges two reviews into one under the review budget.

Flow: both reviewers review independently; the secondary reviewer checks every primary finding (`real`, `not_real`,
or `unsure`, with `same_as_mine` for a problem it also found); then a fresh primary pass verifies the remaining
secondary findings, re-checks the disputed primary findings, and rewrites the verdict and top issues of its first
summary. `combine` turns those verdicts into the final comments with fixed rules, so the outcome is reproducible and
testable:

- A primary finding stays unless the secondary reviewer disputed it and the primary pass then agreed that it is not
  real. A disputed finding that stays unresolved is kept only if it is critical.
- A secondary finding stays only if the primary pass marked it real, critical or not: the primary reviewer leads, and
  an unchecked secondary review must not post `🔴` comments past the budget.
- A problem both reviewers found is posted once, as the primary finding, and ranked first. It takes the secondary
  finding's higher severity only if the primary pass made the link, for the same reason. A link between two findings
  counts only from a `real` verdict, and not to a primary finding that the primary pass rejected.
- If the secondary review, the cross-check, or the merge pass is missing, the primary review is posted alone; if only
  the primary review is missing, the secondary review is posted alone.
- The summary is the merge pass's verdict and top issues with the primary review's inferred spec, which the merge pass
  is not asked to write again; without a merge summary, it is the primary review's summary.
- The review protocol's budget applies to the result: at most 6 inline comments and 5 top issues (3 and 3 in
  incremental mode), `🔴` critical findings exempt; `🟡` comments only at the location of a top issue; one comment per
  line.

This run's model-written text enters a prompt only inside `<untrusted_...>` tags, one item (finding, objection, or
summary line) per line, as ASCII JSON with `<`, `>`, and backticks escaped so that no item can close a tag or a fence.
Each line stays under Gemini CLI's limit of 2,000 characters per line for `@{...}` file injection.
"""

from collections.abc import Iterable
import collections
import dataclasses
import json

from multi_model import schema

MAX_INLINE = 6
MAX_INLINE_INCREMENTAL = 3
MAX_SUMMARY_ITEMS = 5
MAX_SUMMARY_ITEMS_INCREMENTAL = 3
MAX_PROMPT_LINE_CHARS = 1_800

FALLBACK_NONE = "none"
FALLBACK_PRIMARY_ONLY = "primary_only"
FALLBACK_SECONDARY_ONLY = "secondary_only"
FALLBACK_NOTHING = "nothing_to_post"

KEPT = "kept"
DROPPED = "dropped"
DUPLICATE = "duplicate"


@dataclasses.dataclass(frozen=True)
class Decision:
  """What happened to one finding: `outcome` is KEPT, DROPPED, or DUPLICATE; `reason` says why (or, for a
  duplicate, the key of the primary finding it matched)."""

  key: str
  outcome: str
  reason: str


@dataclasses.dataclass(frozen=True)
class Combined:
  """The final review.

  Attributes:
    fallback: One of the `FALLBACK_*` values.
    inline: Findings to post as inline comments, highest priority first.
    summary: The final summary (top issues capped), or None when there is nothing to post.
    over_budget: Keys of kept findings that are not posted (budget, `🟡` rule, or a second comment on one line).
    decisions: One entry per finding of either reviewer.
    counts: Telemetry counts (counts only, no text).
  """

  fallback: str
  inline: tuple[schema.Finding, ...] = ()
  summary: schema.Summary | None = None
  over_budget: tuple[str, ...] = ()
  decisions: tuple[Decision, ...] = ()
  counts: dict[str, int] = dataclasses.field(default_factory=dict)


def _prompt_json(view: dict) -> str:
  # ASCII only, so that line lengths are the same in any encoding and no Unicode line separator splits a line. `<`,
  # `>`, and backticks are escaped (still valid JSON) so that model-written text cannot close the surrounding
  # `<untrusted_...>` tag or a Markdown fence in the prompt.
  return json.dumps(view).replace("<", "\\u003c").replace(">", "\\u003e").replace("`", "\\u0060")


def _bounded_line(view: dict, trimmable: tuple[str, ...]) -> str:
  """Renders `view` as one JSON line of at most `MAX_PROMPT_LINE_CHARS`, shortening the `trimmable` string fields,
  longest first."""
  view = dict(view)
  for name in sorted(trimmable, key=lambda field: len(_prompt_json(view[field])), reverse=True):
    excess = len(_prompt_json(view)) - MAX_PROMPT_LINE_CHARS
    if excess <= 0:
      break
    # Escaping makes a character take 1 to 12 characters of the line, so the cut is measured escaped; the
    # ellipsis itself takes 6 (`\u2026`).
    value, cut, removed = view[name], len(view[name]), 0
    while cut > 0 and removed < excess + 6:
      cut -= 1
      removed += len(_prompt_json(value[cut])) - 2
    if removed > 6:  # Otherwise the ellipsis would save nothing.
      view[name] = value[:cut] + "…"
  line = _prompt_json(view)
  if len(line) > MAX_PROMPT_LINE_CHARS:
    raise ValueError("the fixed fields alone exceed the prompt line limit")
  return line


def _finding_line(finding: schema.Finding) -> str:
  """Renders the prompt view of a finding (no category or suggestion) as one bounded JSON line."""
  lines = str(finding.line) if finding.start_line == finding.line else f"{finding.start_line}-{finding.line}"
  view = {
      "id": finding.key,
      "path": finding.path,
      "side": finding.side,
      "lines": lines,
      "severity": finding.severity,
      "body": finding.body,
      "evidence": finding.evidence.quote,
  }
  return _bounded_line(view, ("body", "evidence", "path"))


def _block(tag: str, lines: Iterable[str]) -> str:
  lines = list(lines)
  return f"<{tag}>\n" + ("\n".join(lines) if lines else "(none)") + f"\n</{tag}>"


def _same_problem(checks: Iterable[schema.Check]) -> list[tuple[str, str]]:
  """Returns `(checked key, linked key)` for each check that says the finding is real and the same problem as another.

  A `same_as` link on a `not_real` or `unsure` verdict contradicts the verdict, so it is ignored: the checked finding
  stays disputed and the linked finding stays unmatched.
  """
  return [(check.key, check.same_as) for check in checks if check.verdict == schema.VERDICT_REAL and check.same_as]


def _summary_lines(summary: schema.Summary | None) -> list[str]:
  """Renders the prompt view of a summary (no inferred spec): the verdict, then one bounded JSON line per top issue."""
  if summary is None:
    return []
  lines = [_bounded_line({"verdict": summary.verdict}, ("verdict",))]
  for item in summary.top_issues:
    view = {"category": item.category, "severity": item.severity, "text": item.text, "finding": item.finding}
    lines.append(_bounded_line(view, ("text",)))
  return lines


def build_crosscheck_input(theirs: schema.Review, mine: schema.Review) -> str:
  """Returns the data section of the cross-check prompt.

  Args:
    theirs: The review whose findings are checked (the primary review).
    mine: The checker's own review (the secondary review), for `same_as_mine`.
  """
  sections = [
      "### Findings to check",
      _block("untrusted_findings_to_check", map(_finding_line, theirs.findings)),
      "### Your own findings",
      _block("untrusted_own_findings", map(_finding_line, mine.findings)),
  ]
  return "\n\n".join(sections) + "\n"


def build_merge_input(primary: schema.Review, secondary: schema.Review, checks: tuple[schema.Check, ...]) -> str:
  """Returns the data section of the merge prompt: the primary findings and summary, the secondary reviewer's
  objections to the primary findings, and the secondary findings that do not match a primary finding."""
  matched = {secondary_key for _, secondary_key in _same_problem(checks)}
  objections = [check for check in checks if check.verdict != schema.VERDICT_REAL]
  objection_lines = (
      _bounded_line({"id": check.key, "verdict": check.verdict, "reason": check.reason}, ("reason",))
      for check in objections
  )
  extra = [finding for finding in secondary.findings if finding.key not in matched]
  sections = [
      "### Your findings",
      _block("untrusted_primary_findings", map(_finding_line, primary.findings)),
      "### Your summary",
      _block("untrusted_primary_summary", _summary_lines(primary.summary)),
      "### Objections from the second reviewer",
      _block("untrusted_second_objections", objection_lines),
      "### Findings only the second reviewer reported",
      _block("untrusted_second_findings", map(_finding_line, extra)),
  ]
  return "\n\n".join(sections) + "\n"


def _cap_summary(items: list[schema.SummaryItem], limit: int) -> tuple[schema.SummaryItem, ...]:
  """Keeps at most `limit` top issues: a Description Alert first and never dropped, critical items exempt from the
  cap, then the others in the model's order."""
  description = [i for i, item in enumerate(items) if item.category == "Description"][:1]
  critical = [i for i, item in enumerate(items) if item.severity == "critical" and i not in description]
  room = max(limit - len(description) - len(critical), 0)
  rest = [i for i in range(len(items)) if i not in description and i not in critical][:room]
  keep = set(critical) | set(rest)
  return tuple(items[i] for i in description + [i for i in range(len(items)) if i in keep])


def _final_summary(
    summary: schema.Summary | None, kept: list[schema.Finding], decisions: list[Decision], incremental: bool
) -> schema.Summary:
  """Drops the top issues about dropped findings, points those about a duplicate to the posted finding, and caps them.

  Without a summary, returns one with an empty verdict, which `_finish` fills in.
  """
  if summary is None:
    return schema.Summary(verdict="")
  kept_keys = {finding.key for finding in kept}
  dropped = {decision.key for decision in decisions if decision.outcome == DROPPED}
  posted_as = {decision.key: decision.reason for decision in decisions if decision.outcome == DUPLICATE}
  items = []
  for item in summary.top_issues:
    key = posted_as.get(item.finding, item.finding)
    if key in dropped:
      continue
    items.append(dataclasses.replace(item, finding=key if key in kept_keys else ""))
  limit = MAX_SUMMARY_ITEMS_INCREMENTAL if incremental else MAX_SUMMARY_ITEMS
  return dataclasses.replace(summary, top_issues=_cap_summary(items, limit))


def _select_inline(
    kept: list[schema.Finding], found_by_both: set[str], summary: schema.Summary, incremental: bool
) -> tuple[tuple[schema.Finding, ...], tuple[str, ...]]:
  """Picks the inline comments by priority: severity, then found by both, then primary before secondary."""
  cap = MAX_INLINE_INCREMENTAL if incremental else MAX_INLINE
  referenced = {item.finding for item in summary.top_issues if item.finding}
  ranked = sorted(
      kept,
      key=lambda f: (
          schema.SEVERITY_RANK[f.severity],
          f.key not in found_by_both,
          f.reviewer != schema.PRIMARY,
          f.path,
          f.line,
      ),
  )
  inline, over, taken, non_critical = [], [], set(), 0
  for finding in ranked:
    location = (finding.path, finding.side, finding.line)
    if location in taken:
      over.append(finding.key)
      continue
    if finding.severity != "critical":
      if (finding.severity == "medium" and finding.key not in referenced) or non_critical >= cap:
        over.append(finding.key)
        continue
      non_critical += 1
    inline.append(finding)
    taken.add(location)
  return tuple(inline), tuple(over)


def _verdict_counts(prefix: str, checks: Iterable[schema.Check]) -> dict[str, int]:
  counter = collections.Counter(check.verdict for check in checks)
  return {f"{prefix}_{verdict}": counter[verdict] for verdict in schema.VERDICTS}


def _finish(
    fallback: str,
    primary: schema.Review | None,
    secondary: schema.Review | None,
    kept: list[schema.Finding],
    found_by_both: set[str],
    decisions: list[Decision],
    summary: schema.Summary | None,
    incremental: bool,
    checks: tuple[schema.Check, ...] = (),
    merge: schema.Merge | None = None,
) -> Combined:
  """Applies the summary and inline budgets to the kept findings and computes the telemetry counts."""
  final_summary = _final_summary(summary, kept, decisions, incremental)
  inline, over = _select_inline(kept, found_by_both, final_summary, incremental)
  if not final_summary.verdict:
    verdict = "See the inline comments." if inline else "No significant issues found."
    final_summary = dataclasses.replace(final_summary, verdict=verdict)
  reasons = collections.Counter(decision.reason for decision in decisions if decision.outcome == DROPPED)
  counts = {
      "primary_findings": len(primary.findings) if primary else 0,
      "secondary_findings": len(secondary.findings) if secondary else 0,
      "kept_primary": sum(f.reviewer == schema.PRIMARY for f in kept),
      "kept_secondary": sum(f.reviewer == schema.SECONDARY for f in kept),
      "found_by_both": len(found_by_both),
      "duplicates": sum(decision.outcome == DUPLICATE for decision in decisions),
      "dropped_not_real": reasons["not_real"],
      "dropped_disputed": reasons["disputed"],
      "dropped_not_verified": reasons["not_verified"],
      "inline": len(inline),
      "over_budget": len(over),
      "summary_items": len(final_summary.top_issues),
      **_verdict_counts("checks", checks),
      **_verdict_counts("merge", merge.second_findings + merge.contested if merge else ()),
  }
  return Combined(
      fallback=fallback,
      inline=inline,
      summary=final_summary,
      over_budget=over,
      decisions=tuple(decisions),
      counts=counts,
  )


def _single(review: schema.Review, fallback: str, incremental: bool, other: schema.Review | None) -> Combined:
  decisions = [Decision(finding.key, KEPT, "single_reviewer") for finding in review.findings]
  primary, secondary = (review, other) if review.reviewer == schema.PRIMARY else (other, review)
  return _finish(fallback, primary, secondary, list(review.findings), set(), decisions, review.summary, incremental)


def _matches(
    checks: tuple[schema.Check, ...], merge: schema.Merge, primary: schema.Review, secondary: schema.Review
) -> tuple[dict[str, str], set[str]]:
  """Returns the secondary key -> primary key map of the same problems, and the primary keys the merge pass rejected.

  A disputed primary finding that the primary pass also marks `not_real` is dropped, so a merge-pass link to it is
  ignored and the linked secondary finding is judged on its own verdict.
  """
  disputed = {check.key for check in checks if check.verdict != schema.VERDICT_REAL}
  rejected = {check.key for check in merge.contested if check.verdict == schema.VERDICT_NOT_REAL} & disputed
  primary_keys = {finding.key for finding in primary.findings}
  secondary_keys = {finding.key for finding in secondary.findings}
  matched = {}
  for primary_key, secondary_key in _same_problem(checks):
    matched.setdefault(secondary_key, primary_key)
  for secondary_key, primary_key in _same_problem(merge.second_findings):
    if primary_key not in rejected:
      matched.setdefault(secondary_key, primary_key)
  return {s: p for s, p in matched.items() if s in secondary_keys and p in primary_keys}, rejected


def combine(
    primary: schema.Review | None,
    secondary: schema.Review | None,
    checks: tuple[schema.Check, ...] | None,
    merge: schema.Merge | None,
    incremental: bool,
) -> Combined:
  """Merges the two validated reviews with the cross-check and merge verdicts (see the module docstring).

  Args:
    primary: The validated primary review, or None (or unparsed) if the primary reviewer failed.
    secondary: The validated secondary review, or None (or unparsed) if the secondary reviewer failed.
    checks: The secondary reviewer's verdicts on the primary findings, or None if the cross-check failed.
    merge: The primary pass's verdicts and summary, or None if the merge pass failed.
    incremental: Whether this is an incremental review (smaller inline and summary budgets).

  Returns:
    The final review.
  """
  primary = primary if primary is not None and primary.parsed else None
  secondary = secondary if secondary is not None and secondary.parsed else None
  if primary is None and secondary is None:
    return Combined(fallback=FALLBACK_NOTHING)
  if primary is None:
    return _single(secondary, FALLBACK_SECONDARY_ONLY, incremental, other=None)
  if secondary is None or checks is None or merge is None:
    return _single(primary, FALLBACK_PRIMARY_ONLY, incremental, other=secondary)

  check_of = {check.key: check for check in checks}
  recheck_of = {check.key: check.verdict for check in merge.contested}
  verdict_of = {check.key: check.verdict for check in merge.second_findings}
  severity_of = {finding.key: finding.severity for finding in secondary.findings}
  matched, rejected = _matches(checks, merge, primary, secondary)
  found_by_both = set(matched.values())
  merge_links = set(_same_problem(merge.second_findings))  # (secondary key, primary key) pairs.

  kept, decisions = [], []
  for finding in primary.findings:
    check = check_of.get(finding.key)
    if finding.key in rejected:
      decisions.append(Decision(finding.key, DROPPED, "not_real"))
      continue
    if finding.key in found_by_both:
      reason = "found_by_both"
      links = [s for s, p in matched.items() if p == finding.key and (s, p) in merge_links]
      severities = [finding.severity] + [severity_of[s] for s in links]
      finding = dataclasses.replace(finding, severity=min(severities, key=schema.SEVERITY_RANK.__getitem__))
    elif check is None:
      reason = "unchallenged"
    elif check.verdict == schema.VERDICT_REAL:
      reason = "confirmed"
    elif recheck_of.get(finding.key) == schema.VERDICT_REAL:
      reason = "upheld"
    elif finding.severity == "critical":
      reason = "disputed_critical"
    else:
      decisions.append(Decision(finding.key, DROPPED, "disputed"))
      continue
    kept.append(finding)
    decisions.append(Decision(finding.key, KEPT, reason))

  for finding in secondary.findings:
    verdict = verdict_of.get(finding.key)
    if finding.key in matched:
      decisions.append(Decision(finding.key, DUPLICATE, matched[finding.key]))
      continue
    if verdict == schema.VERDICT_REAL:
      kept.append(finding)
      decisions.append(Decision(finding.key, KEPT, "verified"))
    else:
      reason = "not_real" if verdict == schema.VERDICT_NOT_REAL else "not_verified"
      decisions.append(Decision(finding.key, DROPPED, reason))

  summary = primary.summary
  if merge.summary is not None:
    summary = dataclasses.replace(merge.summary, spec_markdown=primary.summary.spec_markdown if primary.summary else "")
  return _finish(FALLBACK_NONE, primary, secondary, kept, found_by_both, decisions, summary, incremental, checks, merge)
