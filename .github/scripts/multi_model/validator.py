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

"""Checks reviewer findings against the pull request diff, and makes model-written text safe to post.

A finding is kept only if:

- its lines are added (`+`, RIGHT side) or removed (`-`, LEFT side) lines of a single diff hunk, as the review
  protocol requires (GitHub rejects comments outside the diff);
- its evidence quote matches the code wherever the diff shows that code (models often cite wrong lines or code that
  does not exist); and
- it does not repeat an unresolved bot thread on the same lines.

All model-written prose is sanitized before it is posted under the bot identity: no HTML, no mentions, no images, no
links other than bare GitHub URLs, no fenced blocks (the poster renders code suggestions itself), and no secrets. The
rules apply inside inline code too, because GitHub pairs backticks by Markdown rules that a regular expression cannot
follow: a span that looks like code here may render as prose there. Thread replies keep using `sanitize_reason` in
`gemini_review_state.py`, which allows one plain line only; review comments need multi-line Markdown.
"""

import collections
import dataclasses
import re
import urllib.parse

from multi_model import schema

LINE_TOLERANCE = 2
ALLOWED_LINK_HOSTS = frozenset({"github.com", "docs.github.com"})

EVIDENCE_OK = "ok"
EVIDENCE_MISMATCH = "mismatch"
EVIDENCE_UNVERIFIABLE = "unverifiable"

DROP_FILE_NOT_IN_DIFF = "file_not_in_diff"
DROP_LINE_NOT_IN_DIFF = "line_not_in_diff"
DROP_QUOTE_MISMATCH = "quote_mismatch"
DROP_REPEATS_EARLIER = "repeats_earlier_finding"
DROP_EMPTY_BODY = "empty_after_sanitizing"

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_SECRET_PATTERNS = (
    # Private keys, also quoted (`>`), JSON-escaped, or split into string literals; between BEGIN and END only key
    # material and string-literal syntax, so that prose naming both lines in backticks survives. Without an END line (the
    # text may have been cut), only the key material after BEGIN goes.
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY[A-Z ]*-----"
        r"(?:(?:[A-Za-z0-9+/=:,.;\s>\"'()\[\]-]|\\[rn/])*?-----END [A-Z0-9 ]*PRIVATE KEY[A-Z ]*-----"
        r"|(?:(?:[\s>\"',;+()\[\]]|\\[rn/])*[A-Za-z0-9+/=]{16,})*)"
    ),
    # HTTP credentials, such as the token header that actions/checkout stores in .git/config, also as JSON.
    re.compile(r"(?i)\b(?:proxy-)?authorization[\"']?\s*[:=]\s*[\"']?(?:basic|bearer|token)\s+[A-Za-z0-9+/=._~-]{16,}"),
    # Tokens by prefix, not inside a longer word: `_` and `-` around them do not count as part of the word.
    re.compile(
        r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,}|glpat-[A-Za-z0-9_-]{20,}"
        r"|AIza[0-9A-Za-z_-]{35}|ya29\.[0-9A-Za-z_-]{20,}|GOCSPX-[0-9A-Za-z_-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}"
        r"|xox[abprs]-[0-9A-Za-z-]{10,}|xapp-[0-9A-Za-z-]{10,}|sk-(?:ant-)?(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{32,}"
        r"|[rs]k_live_[0-9A-Za-z]{20,}|hf_[A-Za-z0-9]{30,}|npm_[A-Za-z0-9]{36}|pypi-[A-Za-z0-9_-]{50,}"
        r"|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
        r"|eC1hY2Nlc3MtdG9rZW46[A-Za-z0-9+/]*=*)"  # Base64 of "x-access-token:", the start of a checkout token header.
        r"(?![A-Za-z0-9])"
    ),
)
_MARKDOWN_LINK_RE = re.compile(r"(!?)\[([^\]\n]*)\]\(\s*<?([^)\s>]*)>?(?:\s+\"[^\"\n]*\")?\s*\)")
# A URL-like run as GitHub's autolinks see it: up to an ASCII space or `<`, after a scheme that does not follow a letter
# (cmark-gfm would read `xhttps` as the scheme and link nothing), or after `www.`.
_URL_RE = re.compile(r"(?:(?<![A-Za-z])(?:https?|ftp)://|www\.)[^ \t\n\r\f\v<]+", re.IGNORECASE)
_URL_UNSAFE_RE = re.compile(r"[@\[|]|&(?=#|[A-Za-z0-9]+;)")  # `|` would split the URL in a table row.
# The syntax that could embed, link, or notify, in prose or code alike: `<` starts a tag or an autolink, `&` an entity
# (`&#64;` renders as `@`), `@` a mention (also of a kept URL's text, `\x00` below), and `]` the end of a link text, an
# image, or a reference definition.
_UNSAFE_RE = re.compile(r"[<\]](?!\u200b)|&(?=[#A-Za-z])|@(?=[A-Za-z0-9_\x00-])")
_KEPT_URL_RE = re.compile("\x00([0-9]+)\x00")


@dataclasses.dataclass
class FileDiff:
  """The commentable lines and the visible code of one file in the diff.

  Attributes:
    path: Path of the file after the change (before it, for a deleted file); comments use this path.
    old_path: Path of the file before the change, or "" for an added file.
    added: After-side line number to text, for `+` lines (commentable on the RIGHT side).
    removed: Before-side line number to text, for `-` lines (commentable on the LEFT side).
    new_text: After-side lines that the hunks show (`+` and context lines).
    old_text: Before-side lines that the hunks show (`-` and context lines).
    new_hunks: After-side `(first, last)` line range of each hunk.
    old_hunks: Before-side `(first, last)` line range of each hunk.
  """

  path: str
  old_path: str = ""
  added: dict[int, str] = dataclasses.field(default_factory=dict)
  removed: dict[int, str] = dataclasses.field(default_factory=dict)
  new_text: dict[int, str] = dataclasses.field(default_factory=dict)
  old_text: dict[int, str] = dataclasses.field(default_factory=dict)
  new_hunks: list[tuple[int, int]] = dataclasses.field(default_factory=list)
  old_hunks: list[tuple[int, int]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class EarlierFinding:
  """Location of an unresolved review thread that the bot already started on this pull request."""

  path: str
  line: int


@dataclasses.dataclass(frozen=True)
class ValidationReport:
  """The review with only the findings that passed, and why the others were dropped."""

  review: schema.Review
  dropped: dict[str, int]
  evidence_unverified: int


def _diff_path(value: str, prefix: str) -> str:
  # File names are taken as they are, spaces, tabs, and quotes included: `synthesize_diff` does not quote them.
  return "" if value == "/dev/null" else value.removeprefix(prefix)


def parse_unified_diff(text: str) -> dict[str, FileDiff]:
  """Parses the unified diff that `synthesize_diff` writes into a map of path to `FileDiff`.

  Each file needs its `---` and `+++` lines, as `synthesize_diff` and `git diff` write them; `git diff` output with
  quoted file names or without those lines (binary files, pure renames) is not supported.

  Hunk lines are counted against the hunk header, so a removed line that starts with `--` or an added line that starts
  with `++` is never mistaken for a file header. A line that cannot be part of a hunk ends it early.
  """
  files: list[FileDiff] = []
  current: FileDiff | None = None
  old_line = new_line = old_left = new_left = 0
  # Split on "\n" only: `str.splitlines` also splits on form feeds and Unicode line separators, which can appear
  # inside a line of code and would shift every later line number of the hunk.
  for raw in text.replace("\r\n", "\n").split("\n"):
    if current is not None and (old_left > 0 or new_left > 0):
      if raw.startswith("\\"):  # "\ No newline at end of file"
        continue
      if raw.startswith("+"):
        current.added[new_line] = current.new_text[new_line] = raw[1:]
        new_line, new_left = new_line + 1, new_left - 1
        continue
      if raw.startswith("-"):
        current.removed[old_line] = current.old_text[old_line] = raw[1:]
        old_line, old_left = old_line + 1, old_left - 1
        continue
      if raw.startswith(" ") or not raw:  # Context line; some tools strip the leading space of an empty one.
        current.new_text[new_line] = current.old_text[old_line] = raw[1:]
        new_line, new_left = new_line + 1, new_left - 1
        old_line, old_left = old_line + 1, old_left - 1
        continue
      old_left = new_left = 0  # E.g. the next file's header after a hunk that lost its last, empty context line.
    if raw.startswith("diff --git "):
      current = FileDiff(path="")
      files.append(current)
      continue
    if current is None:
      continue
    if raw.startswith("--- "):
      current.old_path = _diff_path(raw[4:], "a/")
    elif raw.startswith("+++ "):
      current.path = _diff_path(raw[4:], "b/") or current.old_path
    elif match := _HUNK_RE.match(raw):
      old_line, new_line = int(match.group(1)), int(match.group(3))
      old_left = int(match.group(2)) if match.group(2) is not None else 1
      new_left = int(match.group(4)) if match.group(4) is not None else 1
      if new_left:
        current.new_hunks.append((new_line, new_line + new_left - 1))
      if old_left:
        current.old_hunks.append((old_line, old_line + old_left - 1))
  return {file_diff.path: file_diff for file_diff in files if file_diff.path}


def synthesize_diff(files: list[dict]) -> str:
  """Builds a unified diff from the entries of GitHub's "list pull request files" API.

  Unlike the single-diff media type, this API works for pull requests of any size; files without a `patch` (binary or
  very large files) get a header only, so they have no commentable lines. A file whose name has a line break is left
  out, since the name would add lines to the diff.
  """
  chunks = []
  for entry in files:
    new_path = entry.get("filename")
    if not isinstance(new_path, str) or not new_path:
      continue
    old_path = entry.get("previous_filename") or new_path
    if any(char in new_path + old_path for char in "\r\n"):
      continue
    status = entry.get("status")
    lines = [
        f"diff --git a/{old_path} b/{new_path}",
        "--- /dev/null" if status == "added" else f"--- a/{old_path}",
        "+++ /dev/null" if status == "removed" else f"+++ b/{new_path}",
    ]
    patch = entry.get("patch")
    if isinstance(patch, str) and patch:
      lines.append(patch.rstrip("\n"))
    chunks.append("\n".join(lines))
  return "\n".join(chunks) + ("\n" if chunks else "")


def postable(file_diff: FileDiff, side: str, start_line: int, line: int) -> bool:
  """Returns whether lines `start_line` to `line` on `side` can carry one review comment."""
  lines = file_diff.added if side == "RIGHT" else file_diff.removed
  hunks = file_diff.new_hunks if side == "RIGHT" else file_diff.old_hunks
  if start_line not in lines or line not in lines:
    return False
  return any(first <= start_line and line <= last for first, last in hunks)


def _normalize_code(code: str) -> str:
  # A `\` before `@` undoes Gemini CLI's escaping of `@` (which otherwise means "attach this file").
  return " ".join(code.replace("\\@", "@").split())


def check_evidence(finding: schema.Finding, files: dict[str, FileDiff]) -> str:
  """Checks the first line of a finding's evidence quote against the code that the diff shows.

  The quote may come from either side of the diff: a comment on an added line may quote the removed code it replaces.

  Returns:
    `EVIDENCE_OK` if the quote appears within `LINE_TOLERANCE` lines of the cited line, `EVIDENCE_MISMATCH` if the
    diff shows the cited line and the quote is not there, and `EVIDENCE_UNVERIFIABLE` if the diff does not show the
    cited line (e.g., unchanged code outside the hunks, or another file).
  """
  evidence = finding.evidence
  file_diff = files.get(evidence.path)
  if file_diff is None:
    return EVIDENCE_UNVERIFIABLE
  quote = next((code for code in map(_normalize_code, evidence.quote.split("\n")) if code), "")
  if not quote:
    return EVIDENCE_MISMATCH
  window = range(evidence.line - LINE_TOLERANCE, evidence.line + LINE_TOLERANCE + 1)
  for visible in (file_diff.new_text, file_diff.old_text):
    if any(number in visible and quote in _normalize_code(visible[number]) for number in window):
      return EVIDENCE_OK
  side = finding.side if evidence.path == finding.path else "RIGHT"
  shown = file_diff.new_text if side == "RIGHT" else file_diff.old_text
  return EVIDENCE_MISMATCH if evidence.line in shown else EVIDENCE_UNVERIFIABLE


def load_earlier(data: object) -> list[EarlierFinding]:
  """Reads the thread locations in `previous_threads.json` (from `gemini_review_state.py prepare`).

  Outdated threads are skipped: for them the file gives the line in the diff that the comment was made on, which may
  now hold other code. `other_findings.json` is not read for the same reason, since it does not mark outdated threads;
  the review prompt still lists those findings so that the models do not raise them again.

  Raises:
    ValueError: If `data` is not a list of objects.
  """
  if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
    raise ValueError("previous threads must be a list of objects")
  earlier = []
  for item in data:
    path, line = item.get("path"), item.get("line")
    if (
        item.get("is_outdated") is False
        and isinstance(path, str)
        and isinstance(line, int)
        and not isinstance(line, bool)
    ):
      earlier.append(EarlierFinding(path=path, line=line))
  return earlier


def _repeats_earlier(finding: schema.Finding, earlier: list[EarlierFinding]) -> bool:
  """Returns whether an earlier thread is on the finding's lines.

  Threads carry no side, so only RIGHT-side findings are compared: their line numbers are those of the code after the
  change, like the line of a thread on an added line. A finding on a removed line is never taken for a repeat.
  """
  if finding.side != "RIGHT":
    return False
  return any(e.path == finding.path and finding.start_line <= e.line <= finding.line for e in earlier)


def redact_secrets(text: str) -> str:
  """Replaces strings that look like credentials (tokens, API keys, private keys) with `[redacted]`."""
  for pattern in _SECRET_PATTERNS:
    text = pattern.sub("[redacted]", text)
  return text


def _allowed_url(url: str) -> bool:
  try:
    parts = urllib.parse.urlsplit(url)
  except ValueError:
    return False
  # No user info and no backslash: browsers read `https://evil.example\@github.com/` as a page on evil.example.
  if "@" in parts.netloc or "\\" in url:
    return False
  return parts.scheme.lower() == "https" and (parts.hostname or "").lower() in ALLOWED_LINK_HOSTS


def _autolink(url: str) -> str:
  """Returns the part of a URL-like run that GitHub links: without trailing punctuation, an unmatched `)`, or a final
  entity, as cmark-gfm trims them."""
  while url:
    if url[-1] in "?!.,:*_~'\"":
      url = url[:-1]
    elif url[-1] == ")" and url.count(")") > url.count("("):
      url = url[:-1]
    elif url[-1] == ";" and (entity := re.search(r"&[A-Za-z0-9]+;$", url)):
      url = url[: entity.start()]
    else:
      break
  return url


def sanitize_markdown(text: str, max_chars: int) -> str:
  """Makes model-written Markdown safe to post under the bot identity, and caps its length.

  Removes HTML comments (which could hide text or forge the poster's marker) and redacts secrets. A Markdown link to
  GitHub becomes its text and the bare URL; other links and all images become their text, and other bare URLs are
  removed. Fenced blocks become plain text (only the poster adds `suggestion` blocks). Then an invisible zero-width
  space after each `<`, `&`, `@`, and `]` that could start HTML, an entity, a mention, or a link breaks that syntax,
  in prose and code alike. Kept GitHub URLs get `@`, `[`, and entity-like `&` percent-encoded instead, so that they
  stay links and are safe even where GitHub does not link them.
  """
  # Lone surrogates (from JSON escapes) are not valid Unicode, and GitHub may reject a body that has one.
  text = text.encode("utf-8", "replace").decode("utf-8")
  text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
  text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
  text = redact_secrets(text)
  # An autolink in angle brackets becomes a bare URL for the rules below; with its `<` broken, GitHub would link the
  # closing `>` too.
  text = re.sub(r"<((?:https?|ftp)://[^\s<>]+)>", r"\1", text, flags=re.IGNORECASE)
  kept: list[str] = []

  def link(match: re.Match) -> str:
    image, label, url = match.groups()
    return f"{label} ({url})" if not image and _allowed_url(url) else label

  def bare_url(match: re.Match) -> str:
    url = _autolink(match.group(0))
    rest = match.group(0)[len(url) :]
    # The whole run is checked, as GitHub links it: `https://github.com'@evil.example` opens evil.example.
    if not _allowed_url(url if "://" in url else "https://" + url):
      return "(link removed)" + rest
    # A backtick or `]` in a GitHub URL most likely closes a code span or a bracket around it: the URL ends there, and
    # what follows is checked on its own.
    if cut := re.search(r"[`\]]", url):
      head = _autolink(url[: cut.start()])
      url, rest = head, _URL_RE.sub(bare_url, url[len(head) :]) + rest
    kept.append(_URL_UNSAFE_RE.sub(lambda char: f"%{ord(char.group(0)):02X}", url))
    return f"\x00{len(kept) - 1}\x00{rest}"

  text = _URL_RE.sub(bare_url, _MARKDOWN_LINK_RE.sub(link, text))
  # After the links: removing an empty link can join two backtick runs into a fence.
  text = re.sub(r"([`~])\1{2,}", r"\1", text)
  text = _UNSAFE_RE.sub(lambda match: match.group(0) + "\u200b", text)
  text = _KEPT_URL_RE.sub(lambda match: kept[int(match.group(1))], text)
  return schema.truncate(text.strip(), max_chars)


def sanitize_line(text: str, max_chars: int) -> str:
  """Like `sanitize_markdown`, for one-line fields such as the verdict or a summary item."""
  # Whitespace is collapsed first: GitHub links across Unicode spaces, so turning them into ASCII spaces after the URL
  # check could split a checked URL in two.
  return schema.truncate(" ".join(sanitize_markdown(" ".join(text.split()), max_chars + 100).split()), max_chars)


def sanitize_code(code: str) -> str:
  """Prepares suggested code for a `suggestion` block: replaces lone surrogates, normalizes newlines, redacts secrets.

  The poster renders the code inside a fence longer than any backtick run in it, so Markdown in it is not interpreted.
  """
  code = code.encode("utf-8", "replace").decode("utf-8")
  return redact_secrets(code.replace("\r\n", "\n").replace("\r", "\n"))


def sanitize_summary(
    summary: schema.Summary | None, kept_keys: set[str] | None = None, banned_keys: frozenset[str] = frozenset()
) -> schema.Summary | None:
  """Sanitizes a summary, and drops or detaches top issues that point to findings that did not survive.

  Args:
    summary: The summary to sanitize.
    kept_keys: Keys of the findings that survived, or None to keep every `finding` reference as is.
    banned_keys: Keys of findings shown to be wrong (e.g., a quote mismatch); top issues pointing to them are dropped.

  Returns:
    The sanitized summary, or None if `summary` is None.
  """
  if summary is None:
    return None
  items = []
  for item in summary.top_issues:
    if item.finding in banned_keys:
      continue
    finding = item.finding if kept_keys is None or item.finding in kept_keys else ""
    text = sanitize_line(item.text, schema.MAX_ITEM_CHARS)
    if text:
      items.append(dataclasses.replace(item, text=text, finding=finding))
  return schema.Summary(
      verdict=sanitize_line(summary.verdict, schema.MAX_VERDICT_CHARS) or "Review complete.",
      top_issues=tuple(items),
      spec_markdown=sanitize_markdown(summary.spec_markdown, schema.MAX_SPEC_CHARS),
  )


def _sanitize_finding(finding: schema.Finding) -> schema.Finding:
  # GitHub applies suggestions to after-side lines only.
  suggestion = sanitize_code(finding.suggestion) if finding.suggestion is not None and finding.side == "RIGHT" else None
  return dataclasses.replace(
      finding,
      body=sanitize_markdown(finding.body, schema.MAX_BODY_CHARS),
      suggestion=suggestion,
      evidence=dataclasses.replace(finding.evidence, quote=redact_secrets(finding.evidence.quote)),
  )


def validate_review(review: schema.Review, files: dict[str, FileDiff], earlier: list[EarlierFinding]) -> ValidationReport:
  """Keeps the findings that pass the diff, evidence, and repeat checks, sanitized; counts why the others failed."""
  if not review.parsed:
    return ValidationReport(review=review, dropped={}, evidence_unverified=0)
  kept, dropped, unverified, wrong = [], collections.Counter(), 0, set()
  for finding in review.findings:
    file_diff = files.get(finding.path)
    if file_diff is None:
      dropped[DROP_FILE_NOT_IN_DIFF] += 1
      continue
    if not postable(file_diff, finding.side, finding.start_line, finding.line):
      dropped[DROP_LINE_NOT_IN_DIFF] += 1
      continue
    evidence = check_evidence(finding, files)
    if evidence == EVIDENCE_MISMATCH:
      dropped[DROP_QUOTE_MISMATCH] += 1
      wrong.add(finding.key)
      continue
    if _repeats_earlier(finding, earlier):
      dropped[DROP_REPEATS_EARLIER] += 1
      wrong.add(finding.key)
      continue
    sanitized = _sanitize_finding(finding)
    if not sanitized.body:
      dropped[DROP_EMPTY_BODY] += 1
      continue
    unverified += evidence == EVIDENCE_UNVERIFIABLE
    kept.append(sanitized)
  summary = sanitize_summary(review.summary, kept_keys={f.key for f in kept}, banned_keys=frozenset(wrong))
  return ValidationReport(
      review=dataclasses.replace(review, findings=tuple(kept), summary=summary),
      dropped=dict(dropped),
      evidence_unverified=unverified,
  )
