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
# pylint: disable=consider-using-f-string,missing-function-docstring,superfluous-parens,unused-variable

"""Citation gate: every transcribed definition cites file:line in its own side's pinned sources.

A transcription file (HF side or MaxText side) must give each `def`, `abbrev`, `structure` and `inductive` a
docstring with at least one citation of the form `path/to/file.py:120` or `path/to/file.py:120-135`. Inside one
docstring, `:140-142` continues the most recently named file. Each citation must
  * name exactly one file of the transcriber's own side (matched by path suffix against the pinned file list),
  * lie within the file, and cover at least one non-blank line,
and no citation may name a file of the other side.

  python3 gates/citations.py --run RUN --side hf FILE.lean
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import ltv  # noqa: E402

DECL = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:noncomputable\s+|private\s+|protected\s+)*"
    r"(def|abbrev|structure|inductive|class)\s+([^\s:({\[]+)",
    re.M,
)
DOC = re.compile(r"/--(.*?)-/", re.S)
CITE = re.compile(r"((?:[\w.-]+/)*[\w.-]+\.(?:py|yml|yaml|json|cc|h|txt)):(\d+)(?:-(\d+))?")
CONT = re.compile(r"(?<![\w./-]):(\d+)(?:-(\d+))?\b")


def source_index(run_cfg, run_path):
  """side -> list of (relative path inside the side's source root, absolute path)."""
  idx = {}
  for s in run_cfg["sources"]:
    idx.setdefault(s["side"], []).append((s["path"], os.path.join(run_path, "sources", s["side"], s["path"])))
  return idx


def resolve(path, files):
  hits = [(rel, ab) for rel, ab in files if rel == path or rel.endswith("/" + path)]
  return hits


def docstrings_before_decls(text):
  """[(decl kind, name, docstring or None, line)] for top-level declarations."""
  out = []
  docs = [(m.start(), m.end(), m.group(1)) for m in DOC.finditer(text)]
  for m in DECL.finditer(text):
    start = m.start()
    doc = None
    for ds, de, body in docs:
      if de <= start and re.sub(r"@\[[^\]]*\]", "", text[de:start]).strip() == "":
        doc = body
    out.append((m.group(1), m.group(2), doc, text.count("\n", 0, start) + 1))
  return out


def decl_citations(lean_file):
  """{declaration name: [(path, first line, last line)]} from the docstrings of a Lean file."""
  with open(lean_file, encoding="utf-8") as f:
    text = f.read()
  out = {}
  for _, name, doc, _ in docstrings_before_decls(text):
    cites = []
    for m in CITE.finditer(doc or ""):
      cites.append((m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))))
      tail = (doc or "")[m.end() :]
      nxt = CITE.search(tail)
      for c in CONT.finditer(tail[: nxt.start()] if nxt else tail):
        cites.append((m.group(1), int(c.group(1)), int(c.group(2) or c.group(1))))
    out[name] = cites
  return out


def covers(cites, path, line=None):
  """True if one citation names `path` (by suffix) and, when given, its range contains `line`."""
  for p, a, b in cites:
    if p == path or path.endswith("/" + p) or p.endswith("/" + path):
      if line is None or a <= line <= b:
        return True
  return False


NUM = re.compile(r"(?<![\w.'])(\d+(?:\.\d+)?(?:e-?\d+)?)(?![\w.'])")
STRUCTURAL = {"0", "1"}


def _strip_comments(src):
  src = re.sub(r"/-.*?-/", lambda m: " " * len(m.group(0)), src, flags=re.S)
  return re.sub(r"--[^\n]*", "", src)


def decl_bodies(text):
  """[(name, body text without comments, docstring)] for top-level def/abbrev declarations."""
  clean = _strip_comments(text)
  starts = [(m.start(), m.group(2)) for m in DECL.finditer(clean) if m.group(1) in ("def", "abbrev")]
  ends = sorted(
      m.start()
      for m in re.finditer(
          r"(?m)^(?:/--|def |abbrev |theorem |structure |inductive |end |"
          r"namespace |section |#|omit |variable |open |instance )",
          clean,
      )
  )
  docs = {name: doc for _, name, doc, _ in docstrings_before_decls(text)}
  out = []
  for s, name in starts:
    e = next((x for x in ends if x > s), len(clean))
    out.append((name, clean[s:e], docs.get(name) or ""))
  return out


def check_constants(lean_file):
  """Every numeric constant other than 0 and 1 in a definition body must be cited: the docstring (or a module doc
  comment `/-! ... -/` of the file) contains the constant and a file:line citation of where it comes from (a config
  field or the definition of a default)."""
  with open(lean_file, encoding="utf-8") as f:
    text = f.read()
  module_docs = [m.group(1) for m in re.finditer(r"/-!(.*?)-/", text, re.S)]
  findings = []
  for name, body, doc in decl_bodies(text):
    for lit in sorted(set(NUM.findall(body)) - STRUCTURAL):
      ok = False
      for d in [doc] + module_docs:
        for line in d.splitlines():
          if re.search(rf"(?<![\w.]){re.escape(lit)}(?![\w])", line) and CITE.search(d):
            ok = True
      if not ok:
        findings.append(
            "%s %s: constant %s has no citation of its source (config field or default definition) in "
            "its docstring" % (os.path.basename(lean_file), name, lit)
        )
  return findings


LOOP = re.compile(r"\b(foldLayers|nsum|vsum|List\.range|Nat\.fold|Fin\.foldl|foldl|foldr|loop|for)\b")
AXIS_WORDS = re.compile(r"\b(axis|dim|dimension|shape\[|row|rows|batch|sequence|seq|head|token|layer|bound)\b", re.I)


def check_loops(lean_file):
  """A definition whose body iterates (nsum/vsum/fold/range/...) must say in its docstring what its bound is and which
  axis it reads, with a citation (`bound: ...shape[0], the sequence axis, file.py:LINE`)."""
  with open(lean_file, encoding="utf-8") as f:
    text = f.read()
  findings = []
  for name, body, doc in decl_bodies(text):
    if LOOP.search(body) and not (CITE.search(doc or "") and AXIS_WORDS.search(doc or "")):
      findings.append(
          "%s %s: iterates but its docstring does not name the loop bound / axis with a citation"
          % (os.path.basename(lean_file), name)
      )
  return findings


def check(lean_file, side, idx, exempt=()):
  findings, n_cites = [], 0
  with open(lean_file, encoding="utf-8") as f:
    text = f.read()
  own = idx.get(side, [])
  others = [f for s, fs in idx.items() if s != side for f in fs]
  lens = {}
  for kind, name, doc, line in docstrings_before_decls(text):
    if name.split(".")[-1] in exempt:
      continue
    where = "%s:%d %s %s" % (os.path.basename(lean_file), line, kind, name)
    if not doc:
      findings.append(f"{where}: no docstring with a source citation")
      continue
    cites, last = [], None
    pos = 0
    for m in CITE.finditer(doc):
      cites.append((m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))))
      last = m.group(1)
      tail = doc[m.end() :]
      nxt = CITE.search(tail)
      seg = tail[: nxt.start()] if nxt else tail
      for c in CONT.finditer(seg):
        cites.append((last, int(c.group(1)), int(c.group(2) or c.group(1))))
      pos = m.end()
    if not cites:
      findings.append(f"{where}: docstring has no file:line citation")
      continue
    for path, a, b in cites:
      n_cites += 1
      if resolve(path, others) and not resolve(path, own):
        findings.append(f"{where}: cites {path}, a file of the other side")
        continue
      hits = resolve(path, own)
      if len(hits) != 1:
        findings.append(f"{where}: {path} matches {len(hits)} pinned {side}-side files")
        continue
      ab = hits[0][1]
      if ab not in lens:
        with open(ab, encoding="utf-8", errors="replace") as f:
          lens[ab] = f.read().splitlines()
      lines = lens[ab]
      if not (1 <= a <= b <= len(lines)):
        findings.append("%s: %s:%d-%d outside the file (%d lines)" % (where, path, a, b, len(lines)))
      elif all(not l.strip() for l in lines[a - 1 : b]):
        findings.append("%s: %s:%d-%d covers only blank lines" % (where, path, a, b))
  findings += check_constants(lean_file)
  findings += check_loops(lean_file)
  return findings, {"citations": n_cites}


def verify_pins(run_cfg, run_path):
  """Every vendored source file still has its pinned git blob sha."""
  bad = []
  for s in run_cfg["sources"]:
    ab = os.path.join(run_path, "sources", s["side"], s["path"])
    if not os.path.isfile(ab):
      bad.append(f"missing source {s['side']}/{s['path']}")
    elif ltv.git_blob_sha(ab) != s["blob"]:
      bad.append(f"source {s['side']}/{s['path']} does not match pinned blob {s['blob']}")
  return bad


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--side", required=True)
  ap.add_argument("files", nargs="+")
  a = ap.parse_args()
  run = ltv.Run(a.run)
  f = verify_pins(run.cfg, run.path)
  for lf in a.files:
    f += check(lf, a.side, source_index(run.cfg, run.path))[0]
  for x in f:
    print("FAIL", x)
  print("CITATIONS", "PASS" if not f else "FAIL")
  sys.exit(1 if f else 0)


if __name__ == "__main__":
  main()
