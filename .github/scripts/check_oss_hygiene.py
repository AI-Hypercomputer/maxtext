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

"""Checks repository files and PR metadata for internal links, IDs, and unsafe permissions.

Output intentionally reports only file path, line number, and rule name so no
matched
values are echoed in public CI logs.
"""

import argparse
import os
import pathlib
import re
import sys

RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal_corp_url", re.compile(r"corp\.google\.com", re.IGNORECASE)),
    ("internal_googleplex_url", re.compile(r"googleplex\.com", re.IGNORECASE)),
    ("internal_monorepo_path", re.compile(r"\bgoogle" + "3/")),
    (
        "internal_shortn_link",
        re.compile(
            r"(?:^|[\s(\[<\"'`]|https?://)short" + r"n/[A-Za-z0-9_-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "internal_go_link",
        re.compile(r"(?:^|[\s(\[<\"'`]|https?://)go/[A-Za-z0-9_-]+", re.IGNORECASE),
    ),
    (
        "internal_cl_id",
        re.compile(r"(?:^|[\s(\[<\"'=`-]|https?://)cl/[0-9]{5,}\b", re.IGNORECASE),
    ),
    (
        "internal_xid",
        re.compile(r"(?:^|[\s(\[<\"'`]|https?://)xids?/[0-9]+\b", re.IGNORECASE),
    ),
    (
        "world_writable_chmod",
        re.compile(r"\bchmod\s+(?:-[A-Za-z]+\s+)*0?777\b|\.chmod\([^)\n]*\b0o?777\b"),
    ),
    (
        "developer_home_path",
        re.compile(r"(?:^|[\s\"'=:(\[<`])/usr/local/google/home/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*/"),
    ),
)

PR_METADATA_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, pattern) for name, pattern in RULES if name != "world_writable_chmod"
)

SELF_EXEMPT_FILES = frozenset(
    {
        ".github/scripts/check_oss_hygiene.py",
        "tests/dev/oss_hygiene_test.py",
    }
)

SKIP_DIR_NAMES = frozenset({".git", ".venv", "venv", "__pycache__", ".pytest_cache"})

_TODO_OWNER_PATTERN = r"@?[a-zA-Z][a-zA-Z0-9_.-]*(?:@[a-zA-Z0-9.-]*)?"
_TODO_USERNAME_TOKEN_PATTERN = rf"{_TODO_OWNER_PATTERN}(?:/{_TODO_OWNER_PATTERN})*"
_TODO_ALLOWED_ITEM_PATTERN = r"(?:" r"b/\d+" r"|https?://[^\s,]+" r"|[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+#\d+" r"|#\d+" r")"
_TODO_BARE_ITEM_PATTERN = rf"(?:(?i:{_TODO_ALLOWED_ITEM_PATTERN})|{_TODO_USERNAME_TOKEN_PATTERN})"
_TODO_PAREN_RE = re.compile(r"\bTODO\s*\(([^)]+)\)")
_TODO_BARE_OWNER_RE = re.compile(
    rf"\bTODO\s+({_TODO_BARE_ITEM_PATTERN}" rf"(?:\s*,\s*{_TODO_BARE_ITEM_PATTERN})*)\s*:(?!//)"
)
_ALLOWED_TODO_TAGS = frozenset({"m3"})
_ALLOWED_TODO_ITEM_RE = re.compile(
    rf"^{_TODO_ALLOWED_ITEM_PATTERN}$",
    re.IGNORECASE,
)
_TODO_USERNAME_TOKEN_RE = re.compile(rf"^{_TODO_USERNAME_TOKEN_PATTERN}$")


def _is_disallowed_todo_item(item: str) -> bool:
  if not item or item.lower() in _ALLOWED_TODO_TAGS or _ALLOWED_TODO_ITEM_RE.fullmatch(item):
    return False
  return bool(_TODO_USERNAME_TOKEN_RE.fullmatch(item))


def _has_todo_username(line: str) -> bool:
  for pattern in (_TODO_PAREN_RE, _TODO_BARE_OWNER_RE):
    for match in pattern.finditer(line):
      for raw_item in match.group(1).split(","):
        if _is_disallowed_todo_item(raw_item.strip()):
          return True
  return False


def scan_text(rel_path: str, text: str) -> list[str]:
  """Scans text content and returns rule-only violation messages without matched values."""
  if rel_path in SELF_EXEMPT_FILES:
    return []
  violations = []
  for line_no, line in enumerate(text.splitlines(), 1):
    for rule_name, pattern in RULES:
      if pattern.search(line):
        violations.append(f"{rel_path}:{line_no}: matched rule '{rule_name}'")
    if _has_todo_username(line):
      violations.append(f"{rel_path}:{line_no}: matched rule 'todo_personal_username'")
  return violations


def scan_pr_metadata(title: str | None, body: str | None) -> list[str]:
  """Scans PR title and body text and returns rule-only violation messages."""
  violations = []
  if title:
    for rule_name, pattern in PR_METADATA_RULES:
      if pattern.search(title):
        violations.append(f"PR_TITLE: matched rule '{rule_name}'")
  if body:
    for line_no, line in enumerate(body.splitlines(), 1):
      for rule_name, pattern in PR_METADATA_RULES:
        if pattern.search(line):
          violations.append(f"PR_BODY:{line_no}: matched rule '{rule_name}'")
  return violations


def _iter_repo_files(root: pathlib.Path, exclude_prefixes: tuple[str, ...]) -> list[tuple[str, pathlib.Path]]:
  """Collects non-skipped repository files sorted by relative POSIX path."""
  collected = []
  for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES)
    base = pathlib.Path(dirpath)
    for filename in sorted(filenames):
      file_path = base / filename
      rel_path = file_path.relative_to(root).as_posix()
      if rel_path in SELF_EXEMPT_FILES:
        continue
      if any(rel_path == p or rel_path.startswith(p) for p in exclude_prefixes):
        continue
      collected.append((rel_path, file_path))
  return collected


def _read_text_file(path: pathlib.Path) -> str | None:
  """Reads a text file, returning None for binary or non-UTF-8 files."""
  try:
    raw = path.read_bytes()
  except OSError:
    return None
  if b"\x00" in raw:
    return None
  try:
    return raw.decode("utf-8")
  except UnicodeDecodeError:
    return None


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
  file_group = parser.add_mutually_exclusive_group()
  file_group.add_argument("--files", nargs="*", default=None)
  file_group.add_argument("--files-from-stdin0", action="store_true")
  parser.add_argument("--exclude-prefix", action="append", default=[])
  parser.add_argument("--check-pr-env", action="store_true")
  args = parser.parse_args(argv)

  root = args.root.resolve()
  exclude_prefixes = tuple(args.exclude_prefix)
  all_violations: list[str] = []

  if args.files is not None or args.files_from_stdin0:
    raw_files = args.files if args.files is not None else [entry for entry in sys.stdin.read().split("\0") if entry]
    targets = []
    for raw_file in raw_files:
      p = pathlib.Path(raw_file)
      full_path = p if p.is_absolute() else (root / p)
      try:
        rel_path = full_path.resolve().relative_to(root).as_posix()
      except ValueError:
        rel_path = p.as_posix()
      if rel_path in SELF_EXEMPT_FILES:
        continue
      if any(rel_path == pref or rel_path.startswith(pref) for pref in exclude_prefixes):
        continue
      targets.append((rel_path, full_path))
  else:
    targets = _iter_repo_files(root, exclude_prefixes)

  for rel_path, file_path in targets:
    text = _read_text_file(file_path)
    if text is not None:
      all_violations.extend(scan_text(rel_path, text))

  if args.check_pr_env:
    all_violations.extend(scan_pr_metadata(os.environ.get("PR_TITLE"), os.environ.get("PR_BODY")))

  for entry in all_violations:
    print(entry)
  return 1 if all_violations else 0


if __name__ == "__main__":
  sys.exit(main())
