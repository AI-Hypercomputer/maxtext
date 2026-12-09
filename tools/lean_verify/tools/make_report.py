# pylint: disable=consider-using-f-string,missing-function-docstring,unnecessary-lambda-assignment,unused-variable
#!/usr/bin/env python3
"""Generate the product-facing report of a run (Markdown with permalinks; pastes into a Google Doc).

  make_report.py --run RUN --out REPORT.md [--coverage COVERAGE.tsv] [--aliases Report.lean]

Short format: a link to the reproduction system at the top (run config `system_link`), then the bugs first, each
with source permalinks, the Lean refutation and fixed-code theorems (Lean Code Search links when the run config
gives `lean_code_search`, a URL prefix the name is appended to), impact, repro, fix and catching test, the two Lean
definitions collapsed; equivalent units, assumptions, coverage and test gaps condensed at the end.
Theorems are cited by their stable report
names (`Report.*`, an alias file generated next to the report). The text describes differences and proofs,
not how they were found.
"""
import argparse
import difflib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
sys.path.insert(0, HERE)
import ltv  # noqa: E402
import permalinks  # noqa: E402


def latest_pass_out(run, stage):
  recs = [r for r in run.records(stage) if r["verdict"] == "PASS"]
  return run.p("stages", stage, "r%d" % recs[-1]["round"], "out") if recs else None


def read(path):
  if not path or not os.path.exists(path):
    return ""
  with open(path, encoding="utf-8") as f:
    return f.read()


def lean_def(text, name):
  """Source of `def <name>` (up to the next top-level declaration), without its docstring."""
  m = re.search(r"(?m)^(?:def|abbrev|theorem)\s+%s\b" % re.escape(name), text)
  if not m:
    return ""
  rest = text[m.start() :]
  nxt = re.search(r"(?m)^(?:/--|def |abbrev |theorem |structure |end |namespace |section |#)", rest[1:])
  return rest[: nxt.start() + 1].rstrip() if nxt else rest.rstrip()


def mark(a_lines, b_lines, label):
  """Return a_lines with lines that differ from b_lines marked `-- ◀ <label>`."""
  norm = lambda l: re.sub(r"\b(MTFixed|MT|HF)\.", "", l.strip())  # noqa: E731  (qualified reuse is not a change)
  sm = difflib.SequenceMatcher(None, [norm(l) for l in a_lines], [norm(l) for l in b_lines])
  changed = set()
  for tag, i1, i2, _, _ in sm.get_opcodes():
    if tag != "equal":
      changed.update(range(i1, i2))
  return [l + ("    -- ◀ %s" % label if i in changed else "") for i, l in enumerate(a_lines)]


def alias_file(units, outcome, findings):
  lines = ["import Run.Proofs"]
  if findings:
    lines.append("import Run.ProofsFixed")
  lines += ["", "/-! Stable names for the theorems cited in the report (generated). -/", "", "namespace Report"]
  names = {}
  for u in units:
    v = outcome.get(u["name"], {})
    if v.get("status") == "proved":
      names[u["name"] + "_equiv"] = v["theorem"]
    elif v.get("status") == "refuted":
      f = findings.get(u["name"])
      if f:
        names["%s_refuted" % f["finding_id"]] = v["theorem"]
        names["%s_fixed_equiv" % f["finding_id"]] = "ProofsFixed.%s_fixed_equiv" % u["name"]
  for k, v in names.items():
    lines.append("theorem %s : type_of%% @%s := @%s" % (k, v, v))
  lines += ["end Report", ""] + ["#print axioms Report.%s" % k for k in names] + [""]
  return "\n".join(lines), names


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--coverage")
  ap.add_argument("--aliases")
  a = ap.parse_args()
  run = ltv.Run(a.run)
  sources = run.cfg["sources"]
  scope = ltv.read_json(os.path.join(latest_pass_out(run, "scope"), "SCOPE.json"))
  outcome = ltv.read_json(os.path.join(latest_pass_out(run, "prove"), "OUTCOME.json"))
  tri_dir = latest_pass_out(run, "triage")
  items = ltv.read_json(os.path.join(tri_dir, "TRIAGE.json"))["items"] if tri_dir else []
  real = [it for it in items if it["class"] in ("real_difference", "path_divergence")]
  findings = {it["unit"]: it for it in real}
  numeric = ltv.read_json(os.path.join(latest_pass_out(run, "numeric"), "NUMERIC.json")) if real else {}
  testgap = ltv.read_json(os.path.join(latest_pass_out(run, "testgap"), "TESTGAP.json")) if real else {}
  replay = {"sides": {}}
  for st in ("replay", "replay_fixed"):
    recs = [r for r in run.records(st) if r["verdict"] == "PASS"]
    if recs:
      rp = run.p("stages", st, "r%d" % recs[-1]["round"], "replay", "REPLAY.json")
      if os.path.exists(rp):
        replay["sides"].update(ltv.read_json(rp)["sides"])
  mutants = (
      ltv.read_json(os.path.join(latest_pass_out(run, "mutants"), "MUTANTS.json"))
      if latest_pass_out(run, "mutants")
      else {}
  )
  hf_text = read(os.path.join(latest_pass_out(run, "hf"), "HF.lean"))
  mt_text = read(os.path.join(latest_pass_out(run, "mt"), "MT.lean"))
  fx_text = read(os.path.join(latest_pass_out(run, "fix"), "MTFixed.lean")) if real else ""
  st_text = read(os.path.join(latest_pass_out(run, "statement"), "Statement.lean"))
  alias_src, names = alias_file(scope["units"], outcome, findings)
  if a.aliases:
    with open(a.aliases, "w", encoding="utf-8") as af:
      af.write(alias_src)
  pin = {s["side"]: s for s in sources}
  tol = scope.get("tolerance", {})

  system = run.cfg.get("system_link") or os.environ.get("LTV_SYSTEM_LINK", "")
  lean_cs = run.cfg.get("lean_code_search") or os.environ.get("LTV_LEAN_CODE_SEARCH", "")

  def lean_link(name):
    """Lean Code Search link for a theorem or definition name (a search URL prefix from the run config)."""
    return "[`%s`](%s%s)" % (name, lean_cs, name) if lean_cs else "`%s`" % name

  proved = [u for u, v in outcome.items() if v["status"] == "proved"]
  L = []
  L.append("# %s: MaxText vs the Hugging Face reference" % scope["model"])
  L.append("")
  if system:
    L.append("Reproduce or extend this verification: %s" % system)
    L.append("")
  L.append(
      "MaxText [`%s`](https://github.com/%s/commit/%s) vs transformers [`%s`](https://github.com/%s/commit/%s). "
      "%d unit(s): equivalent %s; differences %s."
      % (
          pin["mt"]["commit"][:10],
          pin["mt"]["repo"],
          pin["mt"]["commit"],
          pin["hf"]["commit"][:10],
          pin["hf"]["repo"],
          pin["hf"]["commit"],
          len(outcome),
          ", ".join(proved) or "none",
          ", ".join(it["finding_id"] for it in real) or "none",
      )
  )
  L.append("")
  if real:
    L.append("| # | What differs | When | Impact | Fix |")
    L.append("|---|---|---|---|---|")
    for it in real:
      n = numeric.get(it["finding_id"], {})
      imp = "max abs %.2g on outputs up to %.2g" % (n["shipped"]["max_abs"], n["shipped"]["ref_abs_max"]) if n else "-"
      L.append(
          "| %s | %s | %s | %s | %s |"
          % (it["finding_id"], it["title"], it.get("when", "-"), imp, it.get("fix_summary", "see below"))
      )
    L.append("")
  # ---------------------------------------------------------------------------------------------- bugs first
  for it in real:
    u = next(x for x in scope["units"] if x["name"] == it["unit"])
    fid = it["finding_id"]
    n = numeric.get(fid)
    t = testgap.get(fid)
    L.append("## %s. %s" % (fid, it["title"]))
    L.append("")
    L.append(it["explanation"])
    L.append("")
    for side, label in (("hf", "Hugging Face"), ("mt", "MaxText")):
      cites = it["citations"].get(side, [])
      if cites:
        L.append("* %s source: %s" % (label, ", ".join("`%s`" % c for c in cites)))
    L.append(
        "* Lean: refutation %s (`¬ %s HF.%s MT.%s MT.%s`); equivalence after the fix %s; definitions %s, %s."
        % (
            lean_link("Report.%s_refuted" % fid),
            u["stmt"],
            u["hf"].split(".")[-1],
            u["mt"].split(".")[-1],
            u["copy"].split(".")[-1],
            lean_link("Report.%s_fixed_equiv" % fid),
            lean_link(u["hf"]),
            lean_link(u["mt"]),
        )
    )
    if it.get("class") == "path_divergence":
      L.append(
          "* Reference: MaxText's own path `%s`, proved equivalent to the reference." % it.get("reference_path", "-")
      )
    if it.get("when"):
      L.append("* When: %s." % it["when"].rstrip("."))
    if n:
      L.append(
          "* Impact: max abs %.3g on outputs up to %.3g; with the fix %.3g. %s"
          % (
              n["shipped"]["max_abs"],
              n["shipped"]["ref_abs_max"],
              n["fixed"]["max_abs"],
              ("Configuration the impact applies to: %s." % n["configuration"].rstrip("."))
              if n.get("configuration")
              else "",
          )
      )
      L.append("* Repro (MaxText root): `%s`" % n["command"])
    if t:
      L.append("* Test: `%s` fails on the pinned commit and passes with the fix." % t.get("test_name", "-"))
    L.append("")
    hf_def = lean_def(hf_text, u["hf"].split(".")[-1]).splitlines()
    mt_def = lean_def(mt_text, u["mt"].split(".")[-1]).splitlines()
    fx_def = lean_def(fx_text, u["mt"].split(".")[-1]).splitlines()
    L.append("<details><summary>Both definitions (Lean), differing lines marked</summary>")
    L.append("")
    L.append("Hugging Face (`%s`):" % u.get("hf_entry", u["hf"]))
    L.append("```lean")
    L += hf_def
    L.append("```")
    L.append("MaxText as shipped (`%s`):" % u.get("mt_entry", u["mt"]).split(";")[0])
    L.append("```lean")
    L += mark(mt_def, fx_def, "differs; changed by the fix") if fx_def else mt_def
    L.append("```")
    L.append("")
    L.append("</details>")
    L.append("")
    patch = os.path.join(tri_dir, it["fix_patch"])
    if os.path.exists(patch):
      L.append("Fix:")
      L.append("```diff")
      L += read(patch).splitlines()
      L.append("```")
      L.append("")
  cfg_items = [it for it in items if it["class"] == "config_finding"]
  if cfg_items:
    L.append("## Config-level findings")
    L.append("")
    for it in cfg_items:
      L.append(
          "* **%s. %s** %s%s"
          % (
              it["finding_id"],
              it["title"],
              it["evidence"],
              (" Fix: `%s`." % it["fix_patch"]) if it.get("fix_patch") else "",
          )
      )
    L.append("")
  # ---------------------------------------------------------------------------------------------- condensed tail
  logged = [it for it in items if it["class"] == "logged_finding"]
  if logged:
    L.append("## Logged, not reported (below the maintainer bar)")
    L.append("")
    L += ["* %s: %s (%s)" % (it.get("unit", "-"), it.get("title", ""), it.get("why_not_reported", "")) for it in logged]
    L.append("")
  others = [it for it in items if it["class"] == "reference_behaviour"]
  if others:
    L.append("## Observations about the reference implementation")
    L.append("")
    L += ["* %s: %s" % (it["unit"], it["explanation"]) for it in others]
    L.append("")
  L.append("## Equivalent units, assumptions, coverage, test gaps")
  L.append("")
  L.append(
      "* Equivalent: %s."
      % (", ".join("`%s` (%s)" % (u, lean_link("Report.%s_equiv" % u)) for u in proved) or "none beyond the fixed units")
  )
  stmt_names = ", ".join(lean_link(u["stmt"]) for u in scope["units"])
  L.append("* Statements: %s, each for all weights, inputs and sizes under the configuration constraints." % stmt_names)
  for side, v in sorted(replay.get("sides", {}).items()):
    L.append(
        "* Model `%s` run beside the real code: %d values, %d disagreements (95%% upper bound %.2g)."
        % (side, v["n"], v["disagreements"], v["upper_bound_95"])
    )
  for side, v in sorted(mutants.get("sides", {}).items()):
    L.append("* Broken copies of `%s`: %d of %d rejected by the statement." % (side, v["caught"], v["live"]))
  assume = [
      "exact arithmetic (rounding measured, not modelled)",
      "the same library function computes the same " "mathematical function on both sides",
  ]
  assume += [
      "MaxText `%s` vs HF %s: %s (`%s`)" % (c["maxtext"], c["hf"], c["relation"], c["checked_in"])
      for c in scope.get("config_constraints", [])
  ]
  assume += [
      "`%s`: %s (%s)" % (a_["name"], a_["law"], a_["justification"]) for a_ in scope.get("assumption_premises", [])
  ]
  L.append("* Assumptions: " + "; ".join(assume) + ".")
  for fid, t_ in sorted(testgap.items()):
    gap = {
        "below_tolerance": "passes using %.1f%% of its tolerance" % (100 * t_.get("frac_of_tolerance", 0)),
        "not_exercised": "never runs this input path",
        "absent": "no existing test",
    }.get(t_.get("existing_coverage"), "-")
    L.append("* Test gap %s: existing test `%s` %s." % (fid, t_.get("existing_test", "-").split(" ")[0], gap))
  if a.coverage and os.path.exists(a.coverage):
    counts = {}
    for line in read(a.coverage).splitlines()[1:]:
      c = line.split("\t") + [""] * 5
      counts[c[3]] = counts.get(c[3], 0) + 1
    L.append(
        "* Coverage rows: %s (full matrix: COVERAGE.tsv next to this report)."
        % ", ".join("%s %d" % (k, v) for k, v in sorted(counts.items()))
    )
  L.append("")
  text = permalinks.link_markdown("\n".join(L) + "\n", sources)
  with open(a.out, "w", encoding="utf-8") as of:
    of.write(text)
  print("REPORT", a.out, "findings", len(real), "aliases", len(names))


if __name__ == "__main__":
  main()
