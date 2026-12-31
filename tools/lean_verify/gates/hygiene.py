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

"""Lean hygiene gate: no unfinished proofs or escape hatches, standard axioms only.

python3 gates/hygiene.py FILE.lean [...] [--axioms-from BUILD_OUTPUT.txt]
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import ltv  # noqa: E402

FORBIDDEN = re.compile(r"\b(sorry|admit|native_decide)\b")
USER_AXIOM = re.compile(r"^\s*(private\s+|protected\s+)?axiom\s", re.M)
UNSAFE = re.compile(r"^\s*(unsafe|@\[implemented_by|@\[extern)", re.M)


def check_sources(paths):
  findings = []
  for p in paths:
    with open(p, encoding="utf-8") as f:
      text = f.read()
    for i, line in enumerate(text.splitlines(), 1):
      m = FORBIDDEN.search(line)
      if m:
        findings.append("%s:%d: forbidden `%s`" % (os.path.basename(p), i, m.group(1)))
    for m in USER_AXIOM.finditer(text):
      findings.append("%s: user-declared axiom at offset %d" % (os.path.basename(p), m.start()))
    for m in UNSAFE.finditer(text):
      findings.append("%s: unsafe/implemented_by/extern at offset %d" % (os.path.basename(p), m.start()))
  return findings


PROP_STRUCT = re.compile(r"^(?:@\[[^\]]*\]\s*)?structure\s+([\w.']+)[^\n]*?:\s*Prop\s+where", re.M)


def premise_structures(text):
  """Names of `structure ... : Prop where` declarations (named premise structures)."""
  return PROP_STRUCT.findall(text)


def check_witnesses(text, exempt=()):
  """Every named premise structure needs a satisfiability witness in the same file: a `def`/`theorem`/`example`
  whose type is the structure (applied to toy arguments) or an existential over it."""
  findings = []
  for name in premise_structures(text):
    short = name.split(".")[-1]
    if short in exempt:
      continue
    pat = re.compile(
        rf"^(?:def|theorem|example|instance)\b[^\n]*:\s*(?:∃[^,]*,\s*)?(?:[\w.]*\.)?{re.escape(short)}\b", re.M
    )
    if not pat.search(text):
      findings.append(
          "premise structure %s has no satisfiability witness in the same file "
          "(e.g. `def %s_witness : %s <toy args> := ...`)" % (name, short, short)
      )
  return findings


def check_axioms(build_output, require=()):
  """Every `#print axioms` result must list only standard axioms; `require` names must be printed."""
  ax = ltv.axioms_in(build_output)
  findings = []
  for thm, axs in sorted(ax.items()):
    bad = [a for a in axs if a not in ltv.STANDARD_AXIOMS]
    if bad:
      findings.append(f"theorem {thm} uses non-standard axioms {bad}")
  for r in require:
    if not any(t == r or t.endswith("." + r) for t in ax):
      findings.append(f"no `#print axioms` line for {r}")
  return findings, ax


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("files", nargs="+")
  ap.add_argument("--axioms-from")
  a = ap.parse_args()
  f = check_sources(a.files)
  if a.axioms_from:
    with open(a.axioms_from, encoding="utf-8") as f:
      f2, _ = check_axioms(f.read())
    f += f2
  for x in f:
    print("FAIL", x)
  print("HYGIENE", "PASS" if not f else "FAIL")
  sys.exit(1 if f else 0)


if __name__ == "__main__":
  main()
