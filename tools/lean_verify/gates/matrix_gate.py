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

"""Matrix gate: the run's coverage ledger (scope's COVERAGE.tsv, later the report's) covers every cell of the
inventory's units x properties matrix.

MATRIX.tsv (from tools/inventory.py): cell, unit, property, applicability, status, evidence.
SCOPE.json units carry `inventory_unit` (one inventory unit per scope unit; several scope units may map to the same
inventory unit). For every matrix cell (U, P) the ledger needs a row whose unit maps to U and whose `component` is P
(`functional`, `weight_copy`, `config_fit`, `kernel_dispatch`, `engine_state`, or `input:<path>`), with
`input_path` = `<path>` for input cells and `*` otherwise. Status TODO / OUT_OF_SCOPE (reason required; for a
required cell the reason must say why the cell cannot apply) / PROVED / DIFFERS / BOUNDARY. With final=True, TODO
fails. Inventory units mapped by no scope unit must be listed in SCOPE.json `inventory_out_of_scope` {unit: reason};
their cells then count as OUT_OF_SCOPE with that reason.

  python3 gates/matrix_gate.py MATRIX.tsv SCOPE.json COVERAGE.tsv [--final]
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coverage  # noqa: E402


def read_matrix(path):
  with open(path, encoding="utf-8") as f:
    return list(csv.DictReader(f, delimiter="\t"))


def check(matrix_path, scope, coverage_path, final=False):
  findings = []
  cells = read_matrix(matrix_path)
  inv_units = {c["unit"] for c in cells}
  mapped = {}
  for u in scope.get("units", []):
    iu = u.get("inventory_unit")
    if not iu:
      findings.append(f"SCOPE.json unit {u.get('name')}: set inventory_unit (one of {sorted(inv_units)})")
    elif iu not in inv_units:
      findings.append(f"SCOPE.json unit {u.get('name')}: inventory_unit {iu!r} is not an inventory unit")
    else:
      mapped.setdefault(iu, set()).add(u["name"])
  oos = scope.get("inventory_out_of_scope", {}) or {}
  for iu in sorted(inv_units):
    if iu not in mapped and not str(oos.get(iu, "")).strip():
      findings.append(f"inventory unit {iu} is mapped by no scope unit and not in inventory_out_of_scope (reason)")
  try:
    rows = coverage.read(coverage_path)
  except (ValueError, IndexError, OSError) as e:
    return findings + [str(e)], {}
  have = {}
  for r in rows:
    have.setdefault((r["unit"], r["component"], r["input_path"]), []).append(r)
  counts = {}
  for c in cells:
    u, p = c["unit"], c["property"]
    if u not in mapped:
      counts["OUT_OF_SCOPE"] = counts.get("OUT_OF_SCOPE", 0) + 1
      continue
    ip = p.split(":", 1)[1] if p.startswith("input:") else "*"
    hits = [r for su in mapped[u] for r in have.get((su, p, ip), [])]
    if not hits:
      findings.append(
          "matrix cell %s (%s) has no COVERAGE.tsv row (unit in %s, component %r, input_path %r)"
          % (c["cell"], c["applicability"], sorted(mapped[u]), p, ip)
      )
      continue
    for r in hits:
      st = r["status"]
      counts[st] = counts.get(st, 0) + 1
      if final and st == "TODO":
        findings.append("matrix cell %s: COVERAGE.tsv line %d is still TODO" % (c["cell"], r["line"]))
      if st == "OUT_OF_SCOPE" and c["applicability"] == "req" and len(r["evidence"].strip()) < 20:
        findings.append(
            "matrix cell %s is required: OUT_OF_SCOPE on line %d needs a reason why it cannot apply"
            % (c["cell"], r["line"])
        )
  return findings, counts


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("matrix")
  ap.add_argument("scope")
  ap.add_argument("coverage")
  ap.add_argument("--final", action="store_true")
  a = ap.parse_args()
  with open(a.scope, encoding="utf-8") as sf:
    scope_data = json.load(sf)
  f, c = check(a.matrix, scope_data, a.coverage, a.final)
  for x in f:
    print("FAIL", x)
  print("MATRIX", c, "PASS" if not f else "FAIL")
  return 1 if f else 0


if __name__ == "__main__":
  sys.exit(main())
