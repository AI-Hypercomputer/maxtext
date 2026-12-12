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
# pylint: disable=consider-using-f-string,missing-function-docstring,missing-module-docstring

import re

"""Schema checks for the JSON files roles hand in. Hand-written (standard library only)."""

CLASSES = {
    "real_difference",
    "path_divergence",
    "modelling_gap",
    "design_boundary",
    "primitive_boundary",
    "reference_behaviour",
    "config_finding",
    "logged_finding",
}
IMPACTS = {"wrong_output", "crash", "hang", "leak", "data_loss"}
FINDING_CLASSES = ("real_difference", "path_divergence")


def _req(d, keys, where):
  return [f"{where}: missing key {k!r}" for k in keys if k not in d]


def scope(d):
  f = _req(d, ["model", "units", "config_premises", "config_constraints", "interface_module", "config_fit"], "SCOPE.json")
  # missing_sources is handled by the scope gate (pinned mechanically, then a new scope round)
  fit = d.get("config_fit", {})
  if isinstance(fit, dict):
    f += _req(fit, ["fit", "checkpoints", "hf_class_loads"], "SCOPE.json config_fit")
  for i, u in enumerate(d.get("units", [])):
    w = "SCOPE.json units[%d]" % i
    f += _req(u, ["name", "stmt", "hf", "mt", "copy"], w)
  for i, c in enumerate(d.get("config_constraints", [])):
    f += _req(c, ["maxtext", "hf", "relation", "checked_in"], "SCOPE.json config_constraints[%d]" % i)
  for i, a in enumerate(d.get("assumption_premises", [])):
    f += _req(a, ["name", "law", "justification"], "SCOPE.json assumption_premises[%d]" % i)
  names = [u.get("name") for u in d.get("units", [])]
  if len(set(names)) != len(names):
    f.append("SCOPE.json: duplicate unit names")
  return f


def outcome(d, units):
  f = []
  for u in units:
    v = d.get(u)
    if v is None:
      f.append(f"OUTCOME.json: no outcome for unit {u}")
    elif v.get("status") not in ("proved", "refuted", "open"):
      f.append(f"OUTCOME.json: unit {u} status must be proved / refuted / open")
    elif v["status"] in ("proved", "refuted") and not v.get("theorem"):
      f.append(f"OUTCOME.json: unit {u} needs the theorem name")
  return f


def stuck(d):
  f = []
  if not isinstance(d, list):
    return ["STUCK.json must be a list"]
  for i, s in enumerate(d):
    f += _req(s, ["unit", "goal", "attempt"], "STUCK.json[%d]" % i)
  return f


def triage(d, open_or_refuted):
  f = []
  items = d.get("items", [])
  for i, it in enumerate(items):
    w = "TRIAGE.json items[%d]" % i
    f += _req(it, ["unit", "goal", "class", "explanation", "citations"], w)
    if it.get("class") not in CLASSES:
      f.append(f"{w}: class must be one of {sorted(CLASSES)}")
    if it.get("class") == "modelling_gap" and it.get("revise_stage") not in ("hf", "mt"):
      f.append(f"{w}: a modelling gap names revise_stage hf or mt")
    if it.get("class") in FINDING_CLASSES:
      # maintainer bar: reachable from a real entry point under a realistic / default config, concrete user impact,
      # deterministic repro, minimal fix, not already known upstream. Otherwise: class logged_finding (not reported)
      f += _req(it, ["finding_id", "title", "fix_patch", "entry_point", "config", "impact", "repro", "upstream"], w)
      if it.get("impact") and it["impact"] not in IMPACTS:
        f.append(
            "%s: impact must be one of %s (a theoretical / don't-care difference is a logged_finding)"
            % (w, sorted(IMPACTS))
        )
      if it.get("config") and not re.search(r"[\w./-]+\.(yml|yaml|json|py):\d+|default", str(it["config"])):
        f.append(f"{w}: config must cite the shipped / default configuration it occurs under (file:line, or 'default')")
    if it.get("class") == "logged_finding":
      f += _req(it, ["title", "why_not_reported"], w)
    if it.get("class") == "primitive_boundary":
      f += _req(it, ["premise_structure"], w)
    if it.get("class") == "config_finding":
      f += _req(it, ["finding_id", "title", "evidence", "lean_witness"], w)
    if it.get("class") == "path_divergence":
      f += _req(it, ["reference_path"], w)
    if (
        it.get("class") == "design_boundary"
        and it.get("unreachable")
        and not re.search(r"[\w./-]+\.(py|cc|h|yml|yaml):\d+", str(it.get("unreachable")))
    ):
      f.append(
          "%s: `unreachable` must cite (file:line) the producer or caller code that guarantees the excluded region "
          "cannot occur; a prose argument is not enough" % w
      )
    if it.get("class") == "primitive_boundary" and re.search(
        r"(?i)\bcast|dtype|bf16|bfloat16|float32\b", str(it.get("explanation", "")) + str(it.get("title", ""))
    ):
      if not it.get("configuration_row"):
        f.append(
            "%s: a cast / dtype primitive boundary holds only in the compared configuration; give "
            "`configuration_row` (the COVERAGE input path, e.g. a bfloat16 run, where it must still be checked "
            "numerically, or `out_of_scope: <reason>`)" % w
        )
    if it.get("class") == "design_boundary" and not (it.get("unbounded_theorem") or it.get("unreachable")):
      f.append(
          "%s: a design boundary needs `unbounded_theorem` (the fixed code proved without the premise: for engine "
          "paths any batch size, any slot, any prior engine state) or `unreachable` (why no shipped driver or "
          "input reaches the excluded region, with citations)" % w
      )
  covered = {it.get("unit") for it in items if it.get("class") != "config_finding"}
  for u in open_or_refuted:
    if u not in covered:
      f.append(f"TRIAGE.json: unit {u} is open or refuted but has no triage item")
  return f


def numeric(d, finding_ids):
  f = []
  for fid in finding_ids:
    v = d.get(fid)
    if v is None:
      f.append(f"NUMERIC.json: no measurement for {fid}")
      continue
    f += _req(v, ["shipped", "fixed", "tolerance", "command", "configuration"], f"NUMERIC.json {fid}")
    for k in ("shipped", "fixed"):
      if k in v:
        f += _req(v[k], ["max_abs", "ref_abs_max", "frac_of_tolerance"], f"NUMERIC.json {fid}.{k}")
  return f


def testgap(d, finding_ids):
  f = []
  for fid in finding_ids:
    v = d.get(fid)
    if v is None:
      f.append(f"TESTGAP.json: no entry for {fid}")
      continue
    f += _req(v, ["existing_test", "existing_coverage", "catching_test", "base_log", "fixed_log"], f"TESTGAP.json {fid}")
    if v.get("existing_coverage") not in ("below_tolerance", "not_exercised", "absent"):
      f.append(f"TESTGAP.json {fid}: existing_coverage must be below_tolerance / not_exercised / absent")
    if v.get("existing_coverage") == "below_tolerance" and not isinstance(v.get("frac_of_tolerance"), (int, float)):
      f.append(f"TESTGAP.json {fid}: below_tolerance needs frac_of_tolerance")
  return f
