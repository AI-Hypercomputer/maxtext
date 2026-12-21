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

"""Renders the combined review and posts it to GitHub as one COMMENT review.

The poster runs no model, and it sanitizes every model-written string again before sending it. It creates the review
with a single `gh api` call (summary and inline comments together), so a failure cannot leave a half-built pending
review behind, and it never approves or requests changes. A hidden marker with the workflow run ID, in a review by the
bot, makes posting idempotent across retries and re-runs. If GitHub rejects the inline comments (HTTP 422, e.g. a line
outside the diff), the review is posted once more with those comments moved into the summary.

`gemini_review_state.gh_api` is not used here: it sends fields with `-f`/`-F`, which cannot carry the review's list of
comments, and it has no timeout. `call_gh` sends a JSON body on stdin, applies a timeout, and reports the HTTP status.
"""

from collections.abc import Iterable
import dataclasses
import json
import re
import subprocess

import gemini_review_state as review_state
from multi_model import combiner, schema, validator

GH_TIMEOUT_SECONDS = 60
# A paginated read makes one request per page: up to 30 pages for the 3,000 files that the files API lists at most.
GH_PAGINATED_TIMEOUT_SECONDS = 300
MARKER_TEMPLATE = "<!-- maxtext-review:multi-model run={run_id} -->"

POSTED = "posted"
POSTED_WITHOUT_INLINE = "posted_without_inline"
ALREADY_POSTED = "already_posted"
NOTHING_TO_POST = "nothing_to_post"
DRY_RUN = "dry_run"

_REPOSITORY_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_HTTP_STATUS_RE = re.compile(r"\bHTTP (\d{3})\b")
_FALLBACK_NOTES = {
    combiner.FALLBACK_NONE: "Two reviewers checked each other's findings.",
    combiner.FALLBACK_PRIMARY_ONLY: "Only the first reviewer's review is shown: the second review, the cross-check, or "
    "the merge pass did not finish.",
    combiner.FALLBACK_SECONDARY_ONLY: "Only the second reviewer's review is shown: the first review did not finish.",
}


class GitHubError(review_state.GitHubError):
  """A `gh` command failed or timed out; `status` is the HTTP status that `gh` reported, or None."""

  def __init__(self, message: str, status: int | None = None):
    super().__init__(message, not_found=status == 404)
    self.status = status


@dataclasses.dataclass(frozen=True)
class PostResult:
  """What `publish` did; `status` is one of POSTED, POSTED_WITHOUT_INLINE, ALREADY_POSTED, NOTHING_TO_POST, DRY_RUN."""

  status: str
  review_id: int | None = None
  inline_posted: int = 0
  moved_to_summary: int = 0


def run_gh(args: list[str], stdin: str | None, timeout: float) -> subprocess.CompletedProcess:
  """Runs `gh` with `args`, authenticated by the `GH_TOKEN` environment variable."""
  return subprocess.run(
      ["gh", *args],
      input=stdin,
      capture_output=True,
      text=True,
      encoding="utf-8",
      errors="replace",
      timeout=timeout,
      check=False,
  )


def call_gh(args: list[str], stdin: str | None = None, timeout: float = GH_TIMEOUT_SECONDS) -> str:
  """Runs a `gh` command and returns its standard output.

  Raises:
    GitHubError: If the command fails or times out.
  """
  command = f"gh {' '.join(args[:4])}"
  try:
    result = run_gh(args, stdin, timeout)
  except subprocess.TimeoutExpired as error:
    raise GitHubError(f"{command} timed out after {timeout} s") from error
  if result.returncode != 0:
    stderr = (result.stderr or "").strip()
    match = _HTTP_STATUS_RE.search(stderr)
    # `gh api` writes GitHub's error body (e.g., which comment was rejected) to stdout. One line, so that it fits in a
    # workflow annotation.
    details = " ".join(f"{stderr[:500]} {(result.stdout or '')[:500]}".split())
    raise GitHubError(f"{command} failed: {details}", status=int(match.group(1)) if match else None)
  return result.stdout or ""


def list_all(path: str) -> list:
  """Returns every item of a paginated GitHub REST list, 100 per page; `path` has no query string."""
  pages = json.loads(
      call_gh(["api", "--paginate", "--slurp", f"{path}?per_page=100"], timeout=GH_PAGINATED_TIMEOUT_SECONDS)
  )
  return [item for page in pages for item in page]


def check_repository(repository: str) -> None:
  """Raises ValueError unless `repository` looks like `owner/name`."""
  if not _REPOSITORY_RE.fullmatch(repository):
    raise ValueError(f"invalid repository: {repository!r}")


def render_comment(finding: schema.Finding) -> str:
  """Renders one inline comment: the severity marker, the text, and a `suggestion` block if there is one."""
  text = f"{schema.SEVERITY_EMOJI[finding.severity]} {validator.sanitize_markdown(finding.body, schema.MAX_BODY_CHARS)}"
  if finding.suggestion is not None and finding.side == "RIGHT":
    suggestion = validator.sanitize_code(finding.suggestion)
    fence = review_state.code_fence(suggestion)
    text += f"\n\n{fence}suggestion\n{suggestion}\n{fence}"
  return text


def render_summary(
    combined: combiner.Combined, run_id: int, incremental: bool, moved: Iterable[schema.Finding] = ()
) -> str:
  """Renders the review body in the MaxText review summary format, ending with the hidden run marker.

  Args:
    combined: The final review.
    run_id: The workflow run ID, for the idempotency marker.
    incremental: Whether this is an incremental review (no inferred-spec section).
    moved: Findings that could not be posted inline and are listed in the summary instead.
  """
  summary = combined.summary
  lines = [
      "## 📋 Review Summary",
      "",
      f"**Verdict:** {validator.sanitize_line(summary.verdict, schema.MAX_VERDICT_CHARS)}",
  ]
  if summary.top_issues:
    lines += ["", "**Top issues:**"]
    for number, item in enumerate(summary.top_issues, start=1):
      alert = "⚠️ " if item.category == "Description" else ""
      lines.append(f"{number}. {alert}**[{item.category}]** {validator.sanitize_line(item.text, schema.MAX_ITEM_CHARS)}")
  if summary.spec_markdown and not incremental:
    spec = validator.sanitize_markdown(summary.spec_markdown, schema.MAX_SPEC_CHARS)
    lines += ["", "<details>", "<summary>Inferred spec &amp; validation</summary>", "", spec, "", "</details>"]
  moved = list(moved)
  if moved:
    lines += ["", "**Comments that could not be placed inline:**"]
    for finding in moved:
      path = finding.path.replace("`", "'")
      text = validator.sanitize_line(finding.body, 300)
      lines.append(f"- {schema.SEVERITY_EMOJI[finding.severity]} `{path}` line {finding.line}: {text}")
  note = _FALLBACK_NOTES[combined.fallback]
  lines += ["", f"<sub>Multi-model review. {note}</sub>", MARKER_TEMPLATE.format(run_id=run_id)]
  return "\n".join(lines) + "\n"


def build_payload(inline: Iterable[schema.Finding], head_sha: str, body: str) -> dict:
  """Returns the JSON body of GitHub's "create a review for a pull request" call (always `event: COMMENT`).

  `commit_id` pins the comments to the commit whose diff they were checked against, even if the author pushed since.
  """
  comments = []
  for finding in inline:
    comment = {"path": finding.path, "line": finding.line, "side": finding.side, "body": render_comment(finding)}
    if finding.start_line != finding.line:
      comment["start_line"] = finding.start_line
      comment["start_side"] = finding.side
    comments.append(comment)
  return {"commit_id": head_sha, "event": "COMMENT", "body": body, "comments": comments}


def _author(item: dict) -> str:
  """Returns the lowercase login of a REST item's `user`, or "" for a deleted account."""
  return ((item.get("user") or {}).get("login") or "").lower()


def already_posted(repository: str, number: int, run_id: int, bot_login: str) -> bool:
  """Returns whether the bot already posted a review of the pull request that ends with this run's marker.

  Only reviews by `bot_login` itself count: anyone can type the marker. The REST API names an App `<slug>[bot]`, which
  no account can register, so the login is compared exactly (unlike `is_same_login`, which also accepts `<slug>`).
  """
  marker = MARKER_TEMPLATE.format(run_id=run_id)
  return any(
      _author(review) == bot_login.lower() and (review.get("body") or "").rstrip().endswith(marker)
      for review in list_all(f"repos/{repository}/pulls/{number}/reviews")
  )


def post_review(repository: str, number: int, payload: dict, bot_login: str) -> int | None:
  """Creates and submits the review in one call; returns its ID, or None if the response has none.

  Warns if GitHub reports an author other than `bot_login`: `already_posted` would then miss this review on a re-run.
  """
  stdout = call_gh(
      ["api", "--method", "POST", f"repos/{repository}/pulls/{number}/reviews", "--input", "-"], json.dumps(payload)
  )
  try:
    data = json.loads(stdout)
  except json.JSONDecodeError:
    return None  # The review is posted; its ID is only for the result record.
  if not isinstance(data, dict):
    return None
  if _author(data) and _author(data) != bot_login.lower():
    print(f"::warning::The review was posted as {_author(data)}, not {bot_login}, so a re-run would post it again.")
  review_id = data.get("id")
  return review_id if isinstance(review_id, int) and not isinstance(review_id, bool) else None


def publish(
    combined: combiner.Combined,
    repository: str,
    number: int,
    head_sha: str,
    run_id: int,
    bot_login: str,
    incremental: bool,
    dry_run: bool,
) -> tuple[PostResult, dict | None]:
  """Posts the combined review, unless this run already posted it or there is nothing to post.

  Args:
    combined: The final review.
    repository: `owner/name`.
    number: Pull request number.
    head_sha: The commit whose diff the findings were checked against.
    run_id: The workflow run ID, for the idempotency marker.
    bot_login: The login that posts the review, to find this run's earlier post.
    incremental: Whether this is an incremental review.
    dry_run: If True, build the payload but call nothing.

  Returns:
    `(result, payload)`, where `payload` is the request body that was (or, in a dry run, would be) sent, or None.

  Raises:
    GitHubError: If a `gh` call fails, or GitHub rejects the review for a reason other than an invalid inline comment,
      or rejects it twice.
  """
  check_repository(repository)
  if number < 1 or run_id < 1:
    raise ValueError("the pull request number and run ID must be positive")
  if not head_sha or not bot_login:
    raise ValueError("the head commit and the bot login are required")
  if combined.fallback == combiner.FALLBACK_NOTHING:
    return PostResult(NOTHING_TO_POST), None
  payload = build_payload(combined.inline, head_sha, render_summary(combined, run_id, incremental))
  if dry_run:
    return PostResult(DRY_RUN, inline_posted=len(combined.inline)), payload
  if already_posted(repository, number, run_id, bot_login):
    return PostResult(ALREADY_POSTED), None
  try:
    review_id = post_review(repository, number, payload, bot_login)
    return PostResult(POSTED, review_id, len(combined.inline)), payload
  except GitHubError as error:
    if error.status != 422 or not combined.inline:
      raise
    print(f"::warning::GitHub rejected the inline comments, so they are listed in the summary instead: {error}")
  payload = build_payload((), head_sha, render_summary(combined, run_id, incremental, moved=combined.inline))
  review_id = post_review(repository, number, payload, bot_login)
  return PostResult(POSTED_WITHOUT_INLINE, review_id, 0, len(combined.inline)), payload
