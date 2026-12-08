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

"""Coverage gate: the coverage matrix has no open rows when the run is declared done.

COVERAGE.tsv (tab-separated, header line):
  unit  component  input_path  status  evidence
status is one of
  TODO          not yet covered
  PROVED        equivalence proved for this row (evidence: theorem name)
  DIFFERS       a real difference, refuted and fixed (evidence: refutation and fixed theorem names)
  BOUNDARY      holds within a documented bound (evidence: theorem + assumption id)
  OUT_OF_SCOPE  deliberately not covered (evidence: the reason; required)

  python3 gates/coverage.py COVERAGE.tsv [--final]
"""

import argparse
import sys

STATUSES = {"TODO", "PROVED", "DIFFERS", "BOUNDARY", "OUT_OF_SCOPE"}
COLUMNS = ["unit", "component", "input_path", "status", "evidence"]


def read(path):
  rows = []
  with open(path, encoding="utf-8") as f:
    lines = [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#")]
  head = lines[0].split("\t")
  if head[:5] != COLUMNS:
    raise ValueError(f"COVERAGE.tsv header must start with {COLUMNS}, got {head}")
  for i, l in enumerate(lines[1:], 2):
    cells = l.split("\t") + [""] * 5
    rows.append(dict(zip(COLUMNS, cells[:5]), line=i))
  return rows


def write(path, rows):
  with open(path, "w", encoding="utf-8") as f:
    f.write("\t".join(COLUMNS) + "\n")
    for r in rows:
      f.write("\t".join(r[c] for c in COLUMNS) + "\n")


def check(path, final=False, units=None):
  findings = []
  try:
    rows = read(path)
  except (ValueError, IndexError, OSError) as e:
    return [str(e)], {}
  counts = {}
  for r in rows:
    st = r["status"]
    counts[st] = counts.get(st, 0) + 1
    if st not in STATUSES:
      findings.append("line %d: unknown status %r" % (r["line"], st))
    if st == "OUT_OF_SCOPE" and not r["evidence"].strip():
      findings.append("line %d: OUT_OF_SCOPE needs a reason in the evidence column" % r["line"])
    if st in ("PROVED", "DIFFERS", "BOUNDARY") and not r["evidence"].strip():
      findings.append("line %d: %s needs evidence (theorem names)" % (r["line"], st))
    if units is not None and r["unit"] not in units and st != "OUT_OF_SCOPE":
      findings.append("line %d: unit %r is not declared in SCOPE.json" % (r["line"], r["unit"]))
    if final and st == "TODO":
      findings.append("line %d: %s / %s / %s is still TODO" % (r["line"], r["unit"], r["component"], r["input_path"]))
  if not rows:
    findings.append("coverage matrix is empty")
  return findings, counts


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("path")
  ap.add_argument("--final", action="store_true")
  a = ap.parse_args()
  f, counts = check(a.path, a.final)
  for x in f:
    print("FAIL", x)
  print("COVERAGE", counts, "PASS" if not f else "FAIL")
  sys.exit(1 if f else 0)


if __name__ == "__main__":
  main()
