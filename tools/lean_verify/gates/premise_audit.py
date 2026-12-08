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
# pylint: disable=line-too-long,missing-function-docstring

"""Premise audit gate: an equivalence statement may carry only configuration premises.

The statement is elaborated by Lean: the driver generates `Run/Audit.lean`, which opens each statement
`Stmt.<unit> (hf) (mt) (copy) := ∀ …` past its model parameters and prints every binder whose type is a
proposition. Each such
premise must have, as its head constant, one of the configuration-premise structures declared in SCOPE.json
(`config_premises`, e.g. `Iface.CfgMatch`), or a named assumption structure declared by scope after triage
classified a primitive boundary (`assumption_premises`; reported as ASSUMPTION and listed in the report). Range guards between variables (`b < c.nb`) are allowed and reported
as INFO. Everything else fails, classified with the rules of the broken-copy presubmit check:

  EQUATES_PRIMITIVES   `P.f … = P.g …`            two different primitives assumed equal (hides a difference)
  PRIMITIVE_PREMISE    `P.f e = e`, also on part of the domain   a primitive assumed to be the identity
  CAST_IS_IDENTITY     `cast = id`                  a rounding step assumed away
  FIXED_CONSTANT       `c = someConfig`             a variable fixed to a closed constant (a named config)
  FIXED_LITERALS       `x < 5`, `n = 3`            the statement is restricted to small fixed instances
  ASSUMED_MODEL_FACT   mentions a model (parameter or transcribed definition)   an assumption about the models
                       themselves; premises may mention only primitives, configuration fields and inputs
  OTHER_PREMISE        anything else                must become a config constraint or a named, owned assumption

Static flags on the conclusion: REFLEXIVE (`a = a`), NO_MODEL (does not mention both sides' results).
"""

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))

AUDIT_ELAB = r"""import Lean
import Run.Statement

open Lean Meta Elab Command in
/-- Print every propositional binder of a statement (after its model parameters), and its conclusion.
A premise that mentions a model parameter is flagged with `1` in the third column. -/
elab "#audit_premises " id:ident : command => liftTermElabM do
  let n := id.getId
  let some v := (← getConstInfo n).value? | throwError "{n} has no value"
  lambdaTelescope v fun params e0 => do
    let mut e := e0
    for _ in [0:8] do
      match (← unfoldDefinition? e) with
      | some e' => e := e'.headBeta
      | none => break
    forallTelescope e fun xs body => do
      for x in xs do
        let ty ← inferType x
        if ← isProp ty then
          let head := (ty.getAppFn.constName?).getD `_
          let usesModel := params.any (fun p => ty.containsFVar p.fvarId!)
          let closedEq := match ty.eq? with
            | some (_, l, r) => (l.isFVar && !r.hasFVar) || (r.isFVar && !l.hasFVar)
            | none => false
          logInfo m!"PREMISE\t{n}\t{head}\t{if usesModel then "1" else "0"}{if closedEq then "C" else ""}\t{← ppExpr ty}"
      logInfo m!"CONCLUSION\t{n}\t{← ppExpr body}"
"""

PRIM_EQ = re.compile(r"\bP\s*\.\s*(\w+)\b.*=\s*.*\bP\s*\.\s*(\w+)\b")
CAST_ID = re.compile(r"\b(cast\w*|round\w*|astype|to[A-Z]\w*)\b[^=]*=\s*(id\b|[\w']+\s*$)", re.I)
LITERAL = re.compile(r"(<|≤|=|≠|>|≥)\s*\d+\s*$|^\s*\d+\s*(<|≤|=|≠|>|≥)")
RANGE = re.compile(r"^[\w.'\s()+*\-]+(<|≤)[\w.'\s()+*\-]+$")


def primitive_identity(body):
  """`P.f e = e` (possibly under guards): a primitive assumed equal to its argument."""
  rhs_split = re.split(r"\s=\s", body.split("→")[-1].strip(), maxsplit=1)
  if len(rhs_split) != 2:
    return False
  lhs, rhs = (x.strip() for x in rhs_split)
  m = re.match(r"^P\s*\.\s*\w+(?:\s+[\w.]+)*\s*\((.*)\)$|^P\s*\.\s*\w+(?:\s+[\w.]+)*\s+([\w.']+)$", lhs)
  if not m:
    return False
  arg = (m.group(1) or m.group(2) or "").strip()
  return arg == rhs.strip("() ")


def classify(ptxt):
  t = " ".join(ptxt.split())
  body = re.sub(r"^∀[^,]*,\s*", "", t)
  if primitive_identity(body):
    return "FAIL", "PRIMITIVE_PREMISE"
  if PRIM_EQ.search(body):
    m = PRIM_EQ.search(body)
    if m.group(1) != m.group(2):
      return "FAIL", "EQUATES_PRIMITIVES"
  if CAST_ID.search(body):
    return "FAIL", "CAST_IS_IDENTITY"
  if re.search(r"\b(HF|MT|MTFixed|Mut|Orig)\.", body):
    return "FAIL", "ASSUMED_MODEL_FACT"
  if LITERAL.search(body):
    return "FAIL", "FIXED_LITERALS"
  if RANGE.match(body) and not re.search(r"\d", body):
    return "INFO", "RANGE_GUARD"
  return "FAIL", "OTHER_PREMISE"


def parse(output):
  prem, concl = [], {}
  for line in output.splitlines():
    if "PREMISE\t" in line:
      goal, head, uses, ty = line.split("PREMISE\t", 1)[1].split("\t", 3)
      prem.append((goal, head, uses.startswith("1"), ty, uses.endswith("C")))
    elif "CONCLUSION\t" in line:
      goal, ty = line.split("CONCLUSION\t", 1)[1].split("\t", 1)
      concl[goal] = ty
  return prem, concl


def audit(output, allowed_heads, goals, assumption_heads=()):
  """Returns (findings, report)."""
  prem, concl = parse(output)
  findings, report = [], []
  for goal, head, uses_model, ty, closed_eq in prem:
    if closed_eq:
      report.append({"goal": goal, "premise": ty, "level": "FAIL", "kind": "FIXED_CONSTANT"})
      findings.append(f"{goal}: premise `{ty}` fixes a variable to a closed constant (FIXED_CONSTANT)")
      continue
    if head in allowed_heads and not uses_model:
      report.append({"goal": goal, "premise": ty, "level": "OK", "kind": "CONFIG"})
      continue
    if head in assumption_heads and not uses_model:
      report.append({"goal": goal, "premise": ty, "level": "INFO", "kind": "ASSUMPTION"})
      continue
    level, kind = ("FAIL", "ASSUMED_MODEL_FACT") if uses_model else classify(ty)
    report.append({"goal": goal, "premise": ty, "level": level, "kind": kind})
    if level == "FAIL":
      findings.append(f"{goal}: premise `{ty}` is not a configuration constraint ({kind})")
  for g in goals:
    c = concl.get(g)
    if c is None:
      findings.append(f"{g}: not audited (no CONCLUSION line)")
      continue
    sides = [s.strip() for s in re.split(r"\s=\s|\s↔\s", c, maxsplit=1)]
    if len(sides) == 2 and sides[0] == sides[1]:
      findings.append(f"{g}: conclusion is reflexive")
    if not re.search(r"=|↔", c):
      findings.append(f"{g}: conclusion is not an equation between the two models")
  return findings, report
