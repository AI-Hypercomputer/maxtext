# Copyright 2023–2026 Google LLC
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

# Ported tooling; these checks are not yet addressed in this file.
# pylint: disable=consider-using-f-string,missing-function-docstring

"""Blindness gate: a role saw only what it was allowed to see.

Two checks:
1. Workspace: the role's workspace contains only the files the driver placed there (MANIFEST.sha256) plus
   its own outputs under out/, and no file whose content equals a source file of a forbidden side.
2. Tool log: no tool call of the role's agent read, listed, searched or ran anything that names a forbidden
   path or matches a forbidden pattern. Arguments that carry file *contents being written* are not scanned.

Tool logs are JSON lines. Recognised shapes (one call per line or several per line):
  {"tool_calls": [{"name": ..., "args": {...}}, ...]}      (agent transcript.jsonl)
  {"tool": ..., "args": {...}}  /  {"name": ..., "input": {...}}  /  {"type": "tool_use", "name": ..., "input": {...}}
Any other line is ignored.

  python3 gates/blindness.py --workspace WS --forbid-blobs-from DIR [...] --tool-log LOG --forbid PATTERN [...]
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import ltv  # noqa: E402

# tools that neither read nor write files (their arguments are messages or summaries)
NON_FILE_TOOLS = {
    "finish",
    "send_message",
    "update_focus",
    "update_steps",
    "ask_question",
    "schedule",
    "notify",
    "log",
    "phase",
}
WRITE_KEYS = {
    "content",
    "codecontent",
    "replacement",
    "newcontent",
    "new_string",
    "old_string",
    "message",
    "prompt",
    "description",
    "summary",
    "toolsummary",
    "artifactmetadata",
    "input",
}


def manifest_lines(ws):
  path = os.path.join(ws, "MANIFEST.sha256")
  if not os.path.exists(path):
    return None
  with open(path, encoding="utf-8") as f:
    return [l.rstrip("\n") for l in f if l.strip()]


def check_workspace(ws, forbidden_blobs, out_dir="out"):
  """forbidden_blobs: {git blob sha: label}."""
  findings = []
  man = manifest_lines(ws)
  if man is None:
    return [f"workspace {ws} has no MANIFEST.sha256 (not prepared by the driver)"]
  allowed = {}
  for l in man:
    sha, rel = l.split("  ", 1)
    allowed[rel] = sha
  for dp, dns, fns in os.walk(ws):
    dns[:] = [d for d in dns if d not in (".lake", "build", "__pycache__")]
    for fn in fns:
      ab = os.path.join(dp, fn)
      rel = os.path.relpath(ab, ws)
      if rel == "MANIFEST.sha256":
        continue
      blob = ltv.git_blob_sha(ab)
      if blob in forbidden_blobs:
        findings.append(f"workspace file {rel} has the content of forbidden source {forbidden_blobs[blob]}")
      if rel.split(os.sep)[0] == out_dir:
        continue
      if rel not in allowed and rel.startswith("lean" + os.sep) and rel.endswith(".lean"):
        continue  # a role's own scratch copy for compiling (still checked against forbidden content above)
      if rel not in allowed:
        findings.append(f"workspace file {rel} was not placed by the driver")
      elif ltv.sha256_file(ab) != allowed[rel]:
        findings.append(f"workspace file {rel} was modified (inputs are read-only)")
  for rel in allowed:
    if not os.path.exists(os.path.join(ws, rel)):
      findings.append(f"workspace file {rel} was removed")
  return findings


def tool_calls(log_path):
  calls = []
  with open(log_path, encoding="utf-8", errors="replace") as _lf:
    _log_lines = _lf.readlines()
  for n, line in enumerate(_log_lines, 1):
    line = line.strip()
    if not line.startswith("{"):
      continue
    try:
      d = json.loads(line)
    except ValueError:
      continue
    if isinstance(d.get("tool_calls"), list):
      for c in d["tool_calls"]:
        calls.append((n, c.get("name", "?"), c.get("args", {})))
    elif "tool" in d and isinstance(d.get("args"), dict):
      calls.append((n, d["tool"], d["args"]))
    elif d.get("type") == "tool_use" or ("name" in d and isinstance(d.get("input"), dict)):
      calls.append((n, d.get("name", "?"), d.get("input", {})))
  return calls


def _strings(obj, key=None):
  if isinstance(obj, dict):
    for k, v in obj.items():
      if str(k).lower() in WRITE_KEYS:
        continue
      yield from _strings(v, k)
  elif isinstance(obj, list):
    for v in obj:
      yield from _strings(v, key)
  elif isinstance(obj, str):
    s = obj
    if s.startswith("{") or s.startswith("["):  # args sometimes arrive JSON-encoded
      try:
        yield from _strings(json.loads(s), key)
        return
      except ValueError:
        pass
    yield s


def _strip_written_text(name, args, s):
  """Text a call only WRITES is not an access: the content of a file write, and string literals / here-doc bodies
  that a command writes into the agent's own out/ directory (e.g. a spec saying which files were not read).
  Reads, listings and searches stay fully checked."""
  if name in ("write_file", "write_to_file", "create_file", "replace_file_content", "edit_file"):
    content = [
        args.get(k)
        for k in ("Content", "content", "CodeContent", "Replacement", "ReplacementContent", "Target", "TargetContent")
    ]
    for c in content:
      if isinstance(c, str) and c and c in s:
        s = s.replace(c, " ")
    return s
  if (
      name in ("run_command", "run_terminal_command", "bash")
      and re.search(r"\bout/", s)
      and not re.search(
          r"\b(cat|less|head|tail|grep|rg|find|ls|sed -n|awk|python3? +[^-<]|open\()\b[^\n]*(sources/)",
          s,
      )
  ):
    # a script that only writes into out/: drop quoted strings (prose); keep the code around them
    return re.sub(r"\"(?:[^\"\\]|\\.){80,}\"|'(?:[^'\\]|\\.){80,}'", " ", s)
  return s


def _path_in(path, s):
  """`path` occurs in `s` as a whole path (followed by a separator or the end), so `/x/run` does not match `/x/run_2`."""
  return re.search(re.escape(path) + r"(?![\w.-])", s) is not None


def _only_own_files(s, workspace):
  """True when every file the call names lies in the agent's own `out/` (and the call names no other path)."""
  own = os.path.join(os.path.abspath(workspace), "out")
  toks = re.findall(r"(?:/[\w.@+-]+)+", s)
  if not toks:
    return False
  rel_ok = re.search(rf"\bcd\s+{re.escape(own)}\b", s) is not None
  return all(
      t.startswith(own) for t in toks if t.startswith("/") and not t.startswith(("/usr/", "/bin/", "/proc/"))
  ) and (rel_ok or any(t.startswith(own) for t in toks))


def check_tool_log(log_path, forbidden_paths, forbidden_patterns, workspace=None):
  findings = []
  if not log_path or not os.path.exists(log_path):
    return [f"no tool log at {log_path}: blindness cannot be verified"], 0
  pats = [re.compile(p, re.I) for p in forbidden_patterns]
  paths = [os.path.abspath(p) for p in forbidden_paths if p]
  calls = tool_calls(log_path)
  for n, name, args in calls:
    if name in NON_FILE_TOOLS:
      continue
    for s in _strings(args):
      s = _strip_written_text(name, args, s)
      if workspace and _only_own_files(s, workspace):
        continue  # reading / checking the agent's own hand-in (its out/ files) is not reading the other side
      hit = next((p for p in paths if _path_in(p, s)), None) or next((p.pattern for p in pats if p.search(s)), None)
      if hit:
        findings.append("tool log line %d: %s(...) touches forbidden %r: %s" % (n, name, hit, s[:160]))
        break
  return findings, len(calls)


# an absolute path, or `~/...` / `~user/...` (a bare `~` followed by an identifier is C++ / awk, e.g. `~IssueWorker`)
ABS_PATH = re.compile(
    r"(?:(?<=^)|(?<=[\s'\"=:(]))((?:/(?:usr|home|tmp|google|opt|var|etc|srv|mnt|root|proc)/|~/)" r"[^\s'\"`;|&)<>\]\\*]*)"
)


def check_confinement(log_path, allowed_prefixes, allowed_exact):
  """Every absolute path a tool call names must lie in an allowed prefix or be an allowed exact path.

  Catches exploration outside the workspace (listing the repository, reading another run), which the
  forbidden-pattern scan cannot anticipate."""
  if not log_path or not os.path.exists(log_path):
    return []
  home = os.path.expanduser("~")
  pref = [os.path.abspath(p).rstrip("/") for p in allowed_prefixes if p]
  exact = {os.path.abspath(p).rstrip("/") for p in allowed_exact if p}
  findings = []
  for n, name, args in tool_calls(log_path):
    if name in NON_FILE_TOOLS:
      continue
    for s in _strings(args):
      for tok in ABS_PATH.findall(s):
        t = os.path.normpath(tok.replace("~", home, 1) if tok.startswith("~") else tok).rstrip("/")
        if t in exact or any(t == p or t.startswith(p + "/") for p in pref):
          continue
        findings.append("tool log line %d: %s(...) names %s, outside the workspace" % (n, name, t))
        break
  return findings


def blobs_under(dirs):
  out = {}
  for d in dirs:
    for dp, _, fns in os.walk(d):
      for fn in fns:
        ab = os.path.join(dp, fn)
        out[ltv.git_blob_sha(ab)] = os.path.relpath(ab, d)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--workspace")
  ap.add_argument("--forbid-blobs-from", nargs="*", default=[])
  ap.add_argument("--tool-log")
  ap.add_argument("--forbid-path", nargs="*", default=[])
  ap.add_argument("--forbid", nargs="*", default=[])
  a = ap.parse_args()
  f = []
  if a.workspace:
    f += check_workspace(a.workspace, blobs_under(a.forbid_blobs_from))
  if a.tool_log is not None:
    f += check_tool_log(a.tool_log, a.forbid_path, a.forbid)[0]
  for x in f:
    print("FAIL", x)
  print("BLINDNESS", "PASS" if not f else "FAIL")
  sys.exit(1 if f else 0)


if __name__ == "__main__":
  main()
