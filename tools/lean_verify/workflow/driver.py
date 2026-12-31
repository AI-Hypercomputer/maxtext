#!/usr/bin/env python3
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
# pylint: disable=cell-var-from-loop,consider-using-f-string,line-too-long,missing-function-docstring,unnecessary-comprehension,unnecessary-lambda-assignment,unsubscriptable-object,unused-variable

"""driver.py: the stage machine of a translation-verification run, as a plain CLI.

Usable from any agent runtime, by hand, or from a runtime's own orchestration script. Every stage has explicit
inputs and outputs; every hand-in is gated mechanically and recorded with sha256 in RUN/RECORDS.tsv.

  driver.py init     --config CONFIG.json --run-dir RUN [--stage-notes NOTES.json]   create a run (pins and copies
                                                               the sources; notes go into the stages' TASK.md)
  driver.py status   --run RUN                                 stage table and the next action
  driver.py next     --run RUN [--json]                        the next action only
  driver.py ready    --run RUN                                 every stage that could run now (JSON list)
  driver.py prepare  --run RUN --stage S [--json]              build the role workspace + TASK.md for agent stage S
  driver.py selfcheck --run RUN --stage S                      run S's gates on the workspace's out/ (no record)
  driver.py submit   --run RUN --stage S [--tool-log LOG] [--actor ID]   gate the hand-in and record PASS / REVISE
  driver.py run      --run RUN --stage S                       run a mechanical stage (freeze, report, done)
  driver.py auto     --run RUN                                 run mechanical stages until an agent stage is next
  driver.py replay   --example DIR --run-dir RUN               whole run with recorded role outputs (no LLM)

Exit codes: 0 PASS / done, 3 REVISE (gate failed; see the record's findings), 4 BLOCKED (max rounds), 1 error.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lib"))
sys.path.insert(0, REPO)
import ltv  # noqa: E402
from gates import blindness, citations, coverage, hygiene, matrix_gate, premise_audit, schema  # noqa: E402

SPEC = ltv.read_json(os.path.join(REPO, "workflow", "stages.json"))
ORDER = SPEC["order"]
STAGES = SPEC["stages"]
# Lean module name -> (stage that produces it, file name in that stage's out/)
PRODUCED = {
    "Interface": ("scope", "Interface.lean"),
    "HF": ("hf", "HF.lean"),
    "MT": ("mt", "MT.lean"),
    "Statement": ("statement", "Statement.lean"),
    "Proofs": ("prove", "Proofs.lean"),
    "MTFixed": ("fix", "MTFixed.lean"),
    "ProofsFixed": ("prove_fixed", "ProofsFixed.lean"),
}
MODULE_ORDER = [
    "Interface",
    "Samples",
    "HF",
    "MT",
    "Statement",
    "Bind",
    "Proofs",
    "Check",
    "MTFixed",
    "BindFixed",
    "ProofsFixed",
    "CheckFixed",
    "Report",
]
# Text of method documents placed in role workspaces (model-agnostic; no worked examples).
# A run can widen this list with run_config "method_docs" (e.g. the pitfall catalogue BrokenCopies.lean).
METHOD_DOCS = [
    "docs/METHOD.md",
    "skill/templates/lean/Verify/Basic.lean",
    "skill/templates/lean/Verify/Prims.lean",
    "skill/templates/lean/Verify/Component.lean",
    "skill/templates/lean/Verify/ReplayCore.lean",
]
PRODUCT_FORBIDDEN = re.compile(
    r"\b(stuck|attempt(s|ed)?|prover|triage|transcrib\w*|agent|blind\w*|discover\w*|" r"LLM|workflow|rediscover\w*)\b",
    re.I,
)


def _read_text(path):
  with open(path, encoding="utf-8") as f:
    return f.read()


def die(msg, code=1):
  print("ERROR:", msg, file=sys.stderr)
  sys.exit(code)


# ================================================================================================ state machine
def out_dir(run, stage, rnd=None):
  if rnd is None:
    r = last_pass(run, stage)
    if r is None:
      return None
    rnd = r["round"]
  return run.p("stages", stage, "r%d" % rnd, "out")


def last_pass(run, stage):
  recs = [r for r in run.records(stage) if r["verdict"] == "PASS"]
  return recs[-1] if recs else None


def revise_requests(run, stage):
  path = run.p("revise", stage + ".jsonl")
  if not os.path.exists(path):
    return []
  with open(path, encoding="utf-8") as f:
    return [json.loads(l) for l in f if l.strip()]


def pending_revise(run, stage):
  last = run.last(stage)
  reqs = revise_requests(run, stage)
  return [q for q in reqs if last is None or q["utc"] > last["utc"]]


def outcome(run):
  d = out_dir(run, "prove")
  return ltv.read_json(os.path.join(d, "OUTCOME.json")) if d else {}


def findings_items(run):
  d = out_dir(run, "triage")
  if not d:
    return []
  return [
      it
      for it in ltv.read_json(os.path.join(d, "TRIAGE.json")).get("items", [])
      if it.get("class") in schema.FINDING_CLASSES
  ]


def applicable(run, stage):
  if stage in run.cfg.get("skip_stages", []):
    return False
  stop = run.cfg.get("stop_after")
  if stop and stage in ORDER and ORDER.index(stage) > ORDER.index(stop):
    return False
  when = STAGES[stage].get("when")
  if when is None:
    return True
  if when == "rounding_enabled":
    return bool(run.cfg.get("rounding_units"))
  if not current(run, "prove"):
    return True  # unknown yet: keep in the plan
  oc = outcome(run)
  not_proved = [u for u, v in oc.items() if v.get("status") != "proved"]
  if when == "any_unit_not_proved":
    return bool(not_proved)
  if when == "has_findings":
    return bool(not_proved) and (not current(run, "triage") or bool(findings_items(run)))
  if when == "rounding_enabled":
    return bool(run.cfg.get("rounding_units"))
  return True


def current(run, stage, _seen=None):
  r = run.last(stage)
  if r is None or r["verdict"] != "PASS":
    return False
  if pending_revise(run, stage):
    return False
  ups = r.get("upstream", {})
  for d in STAGES[stage]["deps"]:
    if not applicable(run, d):
      continue
    lp = last_pass(run, d)
    if lp is None or not current(run, d) or ups.get(d) != lp["round"]:
      return False
  return True


def failures_in_a_row(run, stage):
  """Consecutive failed rounds of `stage` on the current upstream rounds (a changed upstream resets the count)."""
  cur = upstream_rounds(run, stage)
  n = 0
  for r in reversed(run.records(stage)):
    if r["verdict"] == "PASS" or r.get("upstream", cur) != cur:
      break
    n += 1
  return n


def next_action(run):
  max_rounds = run.cfg.get("max_rounds", 3)
  for s in ORDER:
    if not applicable(run, s):
      continue
    if current(run, s):
      continue
    if any(applicable(run, d) and not current(run, d) for d in STAGES[s]["deps"]):
      continue  # an upstream stage comes first
    if failures_in_a_row(run, s) >= max_rounds:
      return {"action": "blocked", "stage": s, "reason": "%d failed rounds in a row" % max_rounds}
    st = STAGES[s]
    return {
        "action": "agent" if st["kind"] == "agent" else "mech",
        "stage": s,
        "role": st.get("role"),
        "round": run.next_round(s),
        "revise_notes": revise_notes(run, s),
    }
  return {"action": "done"}


def ready_actions(run):
  """Every stage that could run now (its applicable deps are current), in stage order."""
  acts = []
  max_rounds = run.cfg.get("max_rounds", 3)
  for s in ORDER:
    if not applicable(run, s) or current(run, s):
      continue
    if any(applicable(run, d) and not current(run, d) for d in STAGES[s]["deps"]):
      continue
    if failures_in_a_row(run, s) >= max_rounds:
      acts.append({"action": "blocked", "stage": s, "reason": "%d failed rounds in a row" % max_rounds})
      continue
    st = STAGES[s]
    acts.append(
        {
            "action": "agent" if st["kind"] == "agent" else "mech",
            "stage": s,
            "role": st.get("role"),
            "round": run.next_round(s),
        }
    )
  return acts


def revise_notes(run, stage):
  notes = []
  last = run.last(stage)
  if last is not None and last["verdict"] != "PASS":
    notes += ["gate finding (round %d): %s" % (last["round"], f) for f in last["findings"]]
  for q in pending_revise(run, stage):
    notes.append(f"requested by {q['from']}: {q['note']}")
  return notes


# ================================================================================================ init
def source_cache_dir():
  return os.environ.get("LTV_SOURCE_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "ltv-sources")


def fetch_one(s, cache):
  """One pinned file, from the shared cache or by HTTP (raw file at the commit); verified by git blob sha.
  Returns the cached path, or None if it could not be fetched."""
  import urllib.request  # pylint: disable=import-outside-toplevel

  dst = os.path.join(cache, s["blob"][:2], s["blob"])
  if os.path.isfile(dst) and ltv.git_blob_sha(dst) == s["blob"]:
    return dst
  if "://" in s["repo"]:
    return None
  url = f"https://raw.githubusercontent.com/{s['repo']}/{s['commit']}/{s['path']}"
  try:
    with urllib.request.urlopen(url, timeout=120) as r:
      data = r.read()
  except Exception:  # pylint: disable=broad-except
    return None
  os.makedirs(os.path.dirname(dst), exist_ok=True)
  tmp = dst + ".part"
  with open(tmp, "wb") as f:
    f.write(data)
  if ltv.git_blob_sha(tmp) != s["blob"]:
    os.remove(tmp)
    return None
  os.replace(tmp, dst)
  return dst


def fetch_sources(cfg, cache, only=None):
  """Fetch pinned files with git (shallow, by commit); `only`: the sources still missing."""
  by_repo = {}
  for s in only if only is not None else cfg["sources"]:
    by_repo.setdefault((s["repo"], s["commit"]), []).append(s["path"])
  dirs = {}
  for (repo, commit), paths in by_repo.items():
    d = os.path.join(cache, repo.replace("/", "__") + "@" + commit[:12])
    if not os.path.isdir(os.path.join(d, ".git")):
      os.makedirs(d, exist_ok=True)
      url = repo if "://" in repo else f"https://github.com/{repo}"
      subprocess.run(["git", "init", "-q", d], check=True)
      subprocess.run(["git", "-C", d, "remote", "add", "origin", url], check=True)
      subprocess.run(["git", "-C", d, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit], check=True)
    subprocess.run(["git", "-C", d, "checkout", "-q", commit, "--"] + paths, check=True)
    dirs[(repo, commit)] = d
  return dirs


def cmd_init(a):
  cfg_path = os.path.abspath(a.config)
  cfg = ltv.read_json(cfg_path)
  run_dir = os.path.abspath(a.run_dir)
  if os.path.exists(os.path.join(run_dir, "run.json")):
    die(f"run exists: {run_dir}")
  os.makedirs(run_dir, exist_ok=True)
  cfg_dir = os.path.dirname(cfg_path)
  # sources: vendored next to the config (source_dirs), else the shared cache / HTTP by pinned commit, else git
  resolved, missing = {}, []
  for s in cfg["sources"]:
    local = cfg.get("source_dirs", {}).get(s["side"])
    src = os.path.join(cfg_dir, local, s["path"]) if local else None
    if not (src and os.path.isfile(src)):
      src = fetch_one(s, source_cache_dir())
    if src:
      resolved[(s["side"], s["path"])] = src
    else:
      missing.append(s)
  if missing:
    try:
      fetched = fetch_sources(cfg, os.path.join(run_dir, ".cache"), only=missing)
    except (subprocess.CalledProcessError, OSError) as e:
      die(
          "could not fetch %d pinned source file(s) (network?): %s\n  e.g. %s %s@%s\n  Put each file into %s/<blob[:2]>/<blob> "
          "(LTV_SOURCE_CACHE) to run offline."
          % (len(missing), e, missing[0]["repo"], missing[0]["path"], missing[0]["commit"][:12], source_cache_dir())
      )
    for s in missing:
      resolved[(s["side"], s["path"])] = os.path.join(fetched[(s["repo"], s["commit"])], s["path"])
  for s in cfg["sources"]:
    dst = os.path.join(run_dir, "sources", s["side"], s["path"])
    src = resolved[(s["side"], s["path"])]
    ltv.copy_into(src, dst)
    os.chmod(dst, 0o444)
    got = ltv.git_blob_sha(dst)
    if got != s["blob"]:
      die(f"source {s['side']}/{s['path']} has blob {got}, pinned {s['blob']}")
  for fn in ("Basic.lean", "Prims.lean"):
    ltv.copy_into(
        os.path.join(REPO, "skill", "templates", "lean", "Verify", fn), os.path.join(run_dir, "lean", "Verify", fn)
    )
  host = ltv.host_settings(cfg)
  if a.lean:
    host["lean"] = os.path.abspath(a.lean)
  if a.build_lock:
    host["build_lock"] = a.build_lock
  if getattr(a, "forbid", None):
    fb = ltv.read_json(os.path.abspath(a.forbid))
    cfg = dict(
        cfg,
        run_forbidden={
            "paths": [os.path.abspath(os.path.expanduser(x)) for x in fb.get("paths", [])],
            "patterns": fb.get("patterns", []),
            "tools": fb.get("tools", []),
        },
    )
  if a.stage_notes:
    notes = ltv.read_json(os.path.abspath(a.stage_notes))
    cfg = dict(cfg, stage_notes=dict(cfg.get("stage_notes", {}), **notes))
  for k in ("stop_after", "skip_stages"):
    if getattr(a, k, None):
      cfg = dict(cfg, **{k: getattr(a, k) if k == "stop_after" else getattr(a, k).split(",")})
  # mechanical inventory (tools/inventory.py): the matrix scope must fill
  if cfg.get("inventory_dir"):
    inv = os.path.join(cfg_dir, cfg["inventory_dir"])
    for fn in ("ITEMS.tsv", "UNITS.tsv", "MATRIX.tsv", "INVENTORY.json"):
      if not os.path.exists(os.path.join(inv, fn)):
        die(f"inventory_dir {inv} lacks {fn} (run tools/inventory.py)")
      ltv.copy_into(os.path.join(inv, fn), os.path.join(run_dir, "inventory", fn))
  # a blind pattern of one side must not match the other side's own source paths (it would flag every read)
  bp = cfg.get("blind_patterns", {})
  for side, pats in bp.items():
    own = [s["path"] for s in cfg["sources"] if s["side"] != side]
    for pat in pats:
      hit = next((pth for pth in own if re.search(pat, pth, re.I)), None)
      if hit:
        die(
            "blind_patterns[%s] %r also matches the other side's source %s: use a side-qualified pattern "
            "(e.g. 'src/maxtext/...')" % (side, pat, hit)
        )
  run_cfg = dict(cfg, host=host, repo=REPO, config_path=cfg_path, created=ltv.utc())
  ltv.write_json(os.path.join(run_dir, "run.json"), run_cfg)
  print(
      "RUN %s model %r sources %d lean %s lock %s"
      % (run_dir, cfg.get("model"), len(cfg["sources"]), host.get("lean"), host["build_lock"])
  )


# ================================================================================================ Lean assembly
def lean_root_for(run, stage, rnd, extra_out=None):
  """A fresh Lean root for gating `stage`: Basic + current PASS modules + this stage's hand-in + generated files."""
  root = run.p("stages", stage, "r%d" % rnd, "lean")
  if os.path.exists(root):
    shutil.rmtree(root)
  ltv.copy_into(run.p("lean", "Verify", "Basic.lean"), os.path.join(root, "Verify", "Basic.lean"))
  if os.path.exists(run.p("lean", "Verify", "Prims.lean")):
    ltv.copy_into(run.p("lean", "Verify", "Prims.lean"), os.path.join(root, "Verify", "Prims.lean"))
  mods = []
  for mod in MODULE_ORDER:
    if mod in PRODUCED:
      st, fn = PRODUCED[mod]
      src = None
      if st == stage and extra_out:
        cand = os.path.join(extra_out, fn)
        src = cand if os.path.exists(cand) else None
      elif st != stage and last_pass(run, st) is not None and stage_before(st, stage):
        cand = os.path.join(out_dir(run, st), fn)
        src = cand if os.path.exists(cand) else None
      if src:
        ltv.copy_into(src, os.path.join(root, "Run", mod + ".lean"))
        mods.append(mod)
  return root, mods


def stage_before(a, b):
  return ORDER.index(a) < ORDER.index(b)


def compile_modules(run, root, mods, log):
  host = run.cfg["host"]
  findings, outputs = [], {}
  ordered = ["Verify.Basic"] + (["Verify.Prims"] if os.path.exists(os.path.join(root, "Verify", "Prims.lean")) else [])
  ordered += ["Run." + m for m in MODULE_ORDER if m in mods]
  for m in ordered:
    rc, out = ltv.lean_compile(root, m, host)
    outputs[m] = out
    with open(log, "a", encoding="utf-8") as f:
      f.write("== %s (rc %d)\n%s\n" % (m, rc, out))
    if rc != 0:
      findings.append("Lean: %s does not compile:\n%s" % (m, "\n".join(out.splitlines()[:25])))
      break
  return findings, outputs


def write_lean(root, mod, text):
  path = os.path.join(root, "Run", mod + ".lean")
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "w", encoding="utf-8") as f:
    f.write(text)
  return path


def scope_cfg(run):
  sc = ltv.read_json(os.path.join(out_dir(run, "scope"), "SCOPE.json"))
  if "primitive_premises" in sc and "assumption_premises" not in sc:  # accepted alias
    sc["assumption_premises"] = sc["primitive_premises"]
  return sc


def bind_text(scope, fixed=False, mtfixed_names=()):
  lines = [
      "import Run.HF",
      "import Run.MTFixed" if fixed else "import Run.MT",
      "import Run.Statement",
      "",
      "/-! Generated by the driver: each goal is a frozen statement applied to the frozen models. -/",
      "",
      "namespace Goal",
  ]
  for u in scope["units"]:
    mt, cp = u["mt"], u["copy"]
    if fixed:
      if u["mt"].split(".")[-1] in mtfixed_names:
        mt = "MTFixed." + u["mt"].split(".")[-1]
      if u["copy"].split(".")[-1] in mtfixed_names:
        cp = "MTFixed." + u["copy"].split(".")[-1]
    name = u["name"] + ("_fixed" if fixed else "")
    lines.append(f"def {name} : Prop := {u['stmt']} @{u['hf']} @{mt} @{cp}")
  lines += ["end Goal", ""]
  return "\n".join(lines)


def lean_def_text(text, name):
  m = re.search(rf"(?m)^(?:def|abbrev)\s+{re.escape(name)}\b", text)
  if not m:
    return ""
  rest = text[m.start() :]
  nxt = re.search(r"(?m)^(?:/--|def |abbrev |theorem |structure |end )", rest[1:])
  return rest[: nxt.start() + 1] if nxt else rest


def defined_names(path):
  text = _read_text(path)
  return set(re.findall(r"^(?:def|abbrev|theorem)\s+([\w']+)", text, re.M))


# ================================================================================================ workspaces
def blind_paths(run, stage):
  """Absolute paths and patterns the role of `stage` must not touch."""
  paths, pats = [], []
  for item in STAGES[stage].get("blind_to", []):
    kind, name = item.split(":", 1)
    if kind == "sources":
      paths.append(run.p("sources", name))
      pats += run.cfg.get("blind_patterns", {}).get(name, [])
    elif kind == "stage":
      paths.append(run.p("stages", name))
      pats.append(r"\b%s\.lean\b" % {"hf": "HF", "mt": "MT"}.get(name, name))
    elif kind == "ws":
      paths.append(run.p("ws", name))
  return paths, pats


def forbidden_blobs(run, stage):
  blobs = {}
  for item in STAGES[stage].get("blind_to", []):
    kind, name = item.split(":", 1)
    if kind == "sources":
      blobs.update({k: f"sources/{name}/{v}" for k, v in blindness.blobs_under([run.p("sources", name)]).items()})
    elif kind == "stage" and out_dir(run, name):
      blobs.update({k: f"stages/{name}/{v}" for k, v in blindness.blobs_under([out_dir(run, name)]).items()})
  return blobs


def patched_sources(run, dst):
  """MaxText sources with every finding's fix applied (for the fix stage)."""
  shutil.copytree(run.p("sources", "mt"), dst)
  for dp, _, fns in os.walk(dst):
    for fn in fns:
      os.chmod(os.path.join(dp, fn), 0o644)
  for it in findings_items(run):
    patch = os.path.join(out_dir(run, "triage"), it["fix_patch"])
    p = subprocess.run(["patch", "-p1", "-s", "-d", dst, "-i", patch], capture_output=True, text=True, check=False)
    if p.returncode != 0:
      raise RuntimeError(f"fix patch {it['fix_patch']} does not apply: {p.stdout + p.stderr}")


def cmd_prepare(a, quiet=False):
  run = ltv.Run(a.run)
  st = STAGES.get(a.stage)
  if not st or st["kind"] != "agent":
    die(f"{a.stage} is not an agent stage")
  rnd = run.next_round(a.stage)
  ws = run.p("ws", a.stage, "r%d" % rnd)
  if os.path.exists(ws):
    shutil.rmtree(ws)
  os.makedirs(os.path.join(ws, "out"))
  for item in st["sees"]:
    kind, name = item.split(":", 1) if ":" in item else (item, "")
    if kind == "sources" and name == "mt-patched":
      patched_sources(run, os.path.join(ws, "sources", "mt"))
    elif kind == "sources":
      if os.path.isdir(run.p("sources", name)):  # e.g. `hub` exists only after pin-missing
        shutil.copytree(run.p("sources", name), os.path.join(ws, "sources", name))
    elif kind == "lean":
      if name == "Basic":
        for fn in ("Basic.lean", "Prims.lean"):
          if os.path.exists(run.p("lean", "Verify", fn)):
            ltv.copy_into(run.p("lean", "Verify", fn), os.path.join(ws, "lean", "Verify", fn))
      elif name in PRODUCED:
        ltv.copy_into(
            os.path.join(out_dir(run, PRODUCED[name][0]), PRODUCED[name][1]),
            os.path.join(ws, "lean", "Run", name + ".lean"),
        )
      elif name == "Bind":
        write_lean(os.path.join(ws, "lean"), "Bind", bind_text(scope_cfg(run)))
      elif name == "BindFixed":
        names = defined_names(os.path.join(out_dir(run, "fix"), "MTFixed.lean"))
        write_lean(os.path.join(ws, "lean"), "BindFixed", bind_text(scope_cfg(run), True, names))
    elif kind == "scope":
      ltv.copy_into(os.path.join(out_dir(run, "scope"), name), os.path.join(ws, "scope", name))
    elif kind == "inventory":
      if os.path.isdir(run.p("inventory")):
        shutil.copytree(run.p("inventory"), os.path.join(ws, "inventory"))
    elif kind == "previous":
      prev = [r for r in run.records(name) if r["verdict"] == "PASS"]
      if prev:
        src = run.p("stages", name, "r%d" % prev[-1]["round"], "out")
        if os.path.isdir(src):
          shutil.copytree(src, os.path.join(ws, "previous"))
    elif kind == "stage":
      shutil.copytree(out_dir(run, name), os.path.join(ws, "stages", name))
    elif kind == "skill":
      for rel in METHOD_DOCS + run.cfg.get("method_docs", []):
        if os.path.exists(os.path.join(REPO, rel)):
          ltv.copy_into(os.path.join(REPO, rel), os.path.join(ws, "method", os.path.basename(rel)))
    elif kind == "tools":
      for fn in (
          "compare_harness.py",
          "fetch_weights.py",
          "catching_test_template.py",
          "replay.py",
          "kernel_replay.py",
          "engine_replay.py",
      ):
        src_tool = os.path.join(REPO, "tools", fn)
        if os.path.exists(src_tool):
          ltv.copy_into(src_tool, os.path.join(ws, "tools", fn))
  task = render_task(run, a.stage, rnd, ws)
  with open(os.path.join(ws, "TASK.md"), "w", encoding="utf-8") as f:
    f.write(task)
  _, lines = ltv.sha256_tree(ws, exclude=("out", "MANIFEST.sha256"))
  with open(os.path.join(ws, "MANIFEST.sha256"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
  info = {
      "stage": a.stage,
      "round": rnd,
      "role": st["role"],
      "workspace": ws,
      "task": os.path.join(ws, "TASK.md"),
      "outputs": [os.path.join(ws, "out", o) for o in st["outputs"]],
  }
  if not quiet:
    print(
        json.dumps(info, indent=1)
        if getattr(a, "json", False)
        else "PREPARED %s r%d role %s workspace %s" % (a.stage, rnd, st["role"], ws)
    )
  return info


def render_task(run, stage, rnd, ws):
  st = STAGES[stage]
  role_text = _read_text(os.path.join(REPO, "workflow", "roles", st["role"] + ".md"))
  lines = [
      role_text.rstrip(),
      "",
      "---",
      "",
      "# This run",
      "",
      "* Stage `%s`, round %d. Your workspace: `%s`" % (stage, rnd, ws),
      "* Read, list and search only inside the workspace (the repository and other runs count as outside); the "
      "one command outside it you may run is the self-check below. Write your hand-in files into `%s/out/`:" % ws,
  ]
  lines += [f"  * `out/{o}`" for o in st["outputs"]]
  if stage == "prove":
    lines.append("  * `out/attempts/<unit>.lean` for every unit you could not settle (see STUCK.json)")
  if stage == "triage":
    lines.append(
        "  * `out/fixes/<finding_id>.patch` for every real difference (unified diff, `patch -p1` from the "
        "MaxText root)"
    )
  if stage == "testgap":
    lines.append("  * `out/tests/*_test.py` (catching tests) and `out/logs/*.log` (pytest output, base and fixed)")
  if stage in ("hf", "mt", "statement", "prove", "fix", "prove_fixed"):
    lean = run.cfg.get("host", {}).get("lean") or "lean"
    lines.append(
        "* Lean 4.35: `%s` (do not look for other installations). The self-check builds everything. To "
        "compile by hand, work in `%s/lean`: copy your file to `lean/Run/<Module>.lean` and compile the modules "
        "in import order with `%s -R %s/lean -o %s/lean/build/<path>.olean <file>` and "
        "`LEAN_PATH=%s/lean/build`." % (lean, ws, lean, ws, ws, ws)
    )
  host = run.cfg.get("host", {})
  if stage in ("replay", "numeric", "testgap", "coverage_feedback", "rounding") and host.get("replay_python"):
    lines.append(
        "* ML environment for running the real code: python `%s`, PYTHONPATH `%s`%s. Run commands from a "
        "scratch directory, not from the repository."
        % (
            host["replay_python"],
            host.get("replay_pythonpath", ""),
            ("; a MaxText checkout at the pinned commit: `%s` (copy it before patching)" % host["maxtext_root"])
            if host.get("maxtext_root")
            else "",
        )
    )
  lines.append("* Self-check (runs every gate of this stage on your out/ without recording):")
  lines.append(f"  `python3 {REPO}/workflow/driver.py selfcheck --run {run.path} --stage {stage}`")
  if os.path.isdir(os.path.join(ws, "scope")):
    sc = ltv.read_json(os.path.join(ws, "scope", "SCOPE.json"))
    lines += ["", "Units (from scope/SCOPE.json):"]
    lines += [f"* `{u['name']}`: {u.get('description', '')}" for u in sc.get("units", [])]
  sn = run.cfg.get("stage_notes", {})
  extra = [x for x in (sn.get("*"), sn.get(stage)) if x]
  if extra:
    lines += ["", "# Notes for this run", ""] + [x.rstrip() for x in extra]
  notes = revise_notes(run, stage)
  if notes:
    lines += ["", "# Revise: address every item", ""] + ["* " + n.replace("\n", "\n  ") for n in notes]
  return "\n".join(lines) + "\n"


# ================================================================================================ gates
def gate(run, stage, rnd, out, ws, tool_log, check_log=True, own_dir=None):
  """Returns (findings, checks, extra)."""
  fn = globals()["gate_" + stage]
  log = run.p("stages", stage, "r%d" % rnd, "gate.log")
  os.makedirs(os.path.dirname(log), exist_ok=True)
  with open(log, "w", encoding="utf-8"):
    pass
  findings, checks, extra = [], {}, {}
  missing = [o for o in STAGES[stage].get("outputs", []) if not os.path.exists(os.path.join(out, o))]
  if stage == "prove_fixed" and os.path.exists(os.path.join(out, "STUCK.json")):
    missing = []
  if missing:
    return [f"missing hand-in file(s): {', '.join(missing)}"], {}, {}
  f, c, e = fn(run, rnd, out, log)
  findings += f
  checks.update(c)
  extra.update(e)
  if STAGES[stage]["kind"] == "agent" and ws:
    bf = blindness.check_workspace(ws, forbidden_blobs(run, stage))
    # run-level exclusions apply to every agent stage (e.g. earlier results of a reproduction: reports, packages)
    rf = run.cfg.get("run_forbidden", {})
    if (rf.get("paths") or rf.get("patterns")) and check_log:
      tf, _ = blindness.check_tool_log(tool_log, rf.get("paths", []), rf.get("patterns", []))
      bf += ["run-level exclusion: " + x for x in tf]
    if rf.get("tools") and check_log and tool_log and os.path.exists(tool_log):
      bad = sorted({name for _, name, _ in blindness.tool_calls(tool_log) if name in rf["tools"]})
      if bad:
        bf.append(f"run-level exclusion: forbidden tool(s) used: {', '.join(bad)}")
    if STAGES[stage].get("blind_to") and check_log:
      paths, pats = blind_paths(run, stage)
      tf, ncalls = blindness.check_tool_log(tool_log, paths, pats, workspace=ws)
      bf += tf
      # confinement: absolute paths must stay in the workspace (plus the self-check, the toolchain, scratch dirs and
      # the agent's own runtime directory, which holds its tool outputs)
      own = own_dir
      lean = run.cfg["host"].get("lean") or ""
      prefixes = [
          ws,
          own,
          os.path.dirname(os.path.dirname(lean)) if lean else None,
          "/tmp",
          "/dev",
          os.path.expanduser("~/.elan"),
          "/usr/bin",
          "/usr/lib",
          "/usr/local/bin",
          "/proc/sys/fs",
      ]
      exact = [run.path, os.path.join(REPO, "workflow", "driver.py"), lean, sys.executable]
      bf += blindness.check_confinement(tool_log, prefixes, exact)
      checks["tool_calls_checked"] = ncalls
    checks["blindness"] = "PASS" if not bf else "FAIL"
    findings += bf
  return findings, checks, extra


def gate_scope(run, rnd, out, log):
  f = []
  sc = ltv.read_json(os.path.join(out, "SCOPE.json"))
  f += schema.scope(sc)
  miss = [m for m in sc.get("missing_sources", []) if m]
  if miss:
    # pin what the inventory missed (by the run's commits; hub files by sha256), then revise scope with them in view
    have = {(s["side"], s["path"]) for s in run.cfg["sources"]}
    import types  # pylint: disable=import-outside-toplevel

    cmd_pin_missing(types.SimpleNamespace(run=run.path, scope_json=os.path.join(out, "SCOPE.json"), round=rnd))
    run.cfg = ltv.read_json(run.p("run.json"))
    new = [(s["side"], s["path"]) for s in run.cfg["sources"] if (s["side"], s["path"]) not in have]
    still = [m for m in miss if not any(m.endswith(p) for _, p in new)]
    f.append(
        "missing_sources pinned (%s)%s; revise the scope with these files in view and clear missing_sources"
        % (
            ", ".join("%s:%s" % x for x in new) or "none",
            ("; could not pin: %s (drop them or explain in COVERAGE)" % ", ".join(still)) if still else "",
        )
    )
  # a re-scope keeps the earlier unit names (and their stmt / hf / mt names): renaming restarts every proof.
  # Removing or renaming a unit needs `renamed` / `removed` in SCOPE.json, with the note that asked for it.
  prev = [r for r in run.records("scope") if r["verdict"] == "PASS"]
  if prev:
    pout = run.p("stages", "scope", "r%d" % prev[-1]["round"], "out", "SCOPE.json")
    if os.path.exists(pout):
      old = {u["name"] for u in ltv.read_json(pout).get("units", [])}
      new = {u["name"] for u in sc.get("units", [])}
      ren = sc.get("renamed", {}) or {}
      rem = set(sc.get("removed", []) or [])
      gone = sorted(n for n in old - new if n not in ren and n not in rem)
      if gone:
        f.append(
            "re-scope dropped or renamed units without saying so: %s. Keep the earlier unit names (and their "
            "stmt / hf / mt / copy names); add new units if needed; list a deliberate change in `renamed` "
            "{old: new} or `removed` [name] with the note that asked for it" % ", ".join(gone)
        )
  cf, counts = coverage.check(
      os.path.join(out, "COVERAGE.tsv"), final=False, units={u["name"] for u in sc.get("units", [])}
  )
  f += cf
  # lesson: every input path is explicit -- each unit lists its input paths, and the coverage matrix uses them
  if not cf:
    paths = {u["name"]: set(u.get("input_paths", [])) for u in sc.get("units", [])}
    for r in coverage.read(os.path.join(out, "COVERAGE.tsv")):
      if r["status"] != "OUT_OF_SCOPE" and r["unit"] in paths and r["input_path"] not in paths[r["unit"]] | {"*"}:
        f.append(
            "COVERAGE.tsv line %d: input path %r is not listed in SCOPE.json units[%s].input_paths"
            % (r["line"], r["input_path"], r["unit"])
        )
    for u in sc.get("units", []):
      if not u.get("input_paths"):
        f.append(f"SCOPE.json unit {u['name']}: list its input_paths (every behaviour-changing input)")
  if not cf and os.path.exists(run.p("inventory", "MATRIX.tsv")):
    # the inventory's matrix is the scope: every cell has a coverage row (or a reasoned OUT_OF_SCOPE)
    mf, mcounts = matrix_gate.check(run.p("inventory", "MATRIX.tsv"), sc, os.path.join(out, "COVERAGE.tsv"))
    f += mf
    counts = dict(counts, matrix=mcounts)
  f += hygiene.check_sources([os.path.join(out, "Interface.lean")])
  itext = _read_text(os.path.join(out, "Interface.lean"))
  declared = {a["name"].split(".")[-1] for a in sc.get("assumption_premises", [])}
  f += [x for x in hygiene.check_witnesses(itext) if any(f" {d} " in x or f".{d} " in x for d in declared)]
  if f:
    return f, {"coverage": counts}, {}
  root, mods = lean_root_for(run, "scope", rnd, out)
  shutil.copy(os.path.join(out, "Samples.lean"), os.path.join(root, "Run", "Samples.lean"))
  f += hygiene.check_sources([os.path.join(out, "Samples.lean")])
  names = []
  for u in sc["units"]:
    names += [u["hf_sig"], u["mt_sig"], u["copy_sig"]]
  names += sc["config_premises"] + [a["name"] for a in sc.get("assumption_premises", [])]
  chk = "import Run.Interface\nimport Run.Samples\n" + "".join(f"#check @{n}\n" for n in names)
  chk += "".join(f"example : {u['hf_sig']} → {u['hf_sig']} → Bool := @Samples.agree_{u['name']}\n" for u in sc["units"])
  chk += "".join(
      f"example : {u['mt_sig']} → {u['copy_sig']} → {u['hf_sig']} := @Samples.compose_{u['name']}\n" for u in sc["units"]
  )
  write_lean(root, "Check", chk)
  f += compile_modules(run, root, mods + ["Samples", "Check"], log)[0]
  return f, {"coverage": counts, "units": len(sc["units"])}, {}


def gate_side(run, rnd, out, log, side):
  stage = side
  mod = {"hf": "HF", "mt": "MT"}[side]
  lf = os.path.join(out, mod + ".lean")
  f = citations.verify_pins(run.cfg, run.path)
  f += hygiene.check_sources([lf])
  cf, cc = citations.check(lf, side, citations.source_index(run.cfg, run.path))
  f += cf
  notes_text = _read_text(os.path.join(out, "NOTES.md"))
  if not re.search(r"(?im)^#+\s*constructor", notes_text):
    f.append(
        "NOTES.md needs a 'Constructor defaults' section: for every module construction on the path, the "
        "explicit arguments and each defaulted argument it relies on, cited to the default's definition line or "
        "the config field"
    )
  if not re.search(r"(?im)^#+\s*norms", notes_text):
    f.append(
        "NOTES.md needs a 'Norms' section: one row per norm construction with eps source (config field or class "
        "default), value and citation of the default's definition"
    )
  if side == "mt" and not re.search(r"(?im)^#+\s*state layout", notes_text):
    f.append(
        "NOTES.md needs a 'State layout' section: stored axis order of every cache / state array, citing where "
        "a scan adds the layer axis (or 'no state arrays')"
    )
  if side == "mt":
    if not re.search(r"(?im)^#+\s*kernel dispatch", notes_text):
      f.append(
          "NOTES.md needs a 'Kernel dispatch' section: for each unit, which kernel or code path each "
          "configuration selects and which mask / offset arguments it receives"
      )
  root, mods = lean_root_for(run, stage, rnd, out)
  sc = scope_cfg(run)
  checks = []
  for u in sc["units"]:
    if side == "hf":
      checks.append(f"example : {u['hf_sig']} := @{u['hf']}")
    else:
      checks += [f"example : {u['mt_sig']} := @{u['mt']}", f"example : {u['copy_sig']} := @{u['copy']}"]
  # lessons: transcribe from the call site; transcribe the weight-copy path that actually loads the checkpoint
  dc = citations.decl_citations(lf)
  for u in sc["units"]:
    entry = (u["hf"] if side == "hf" else u["mt"]).split(".")[-1]
    site = u.get(f"{side}_call_site")
    if site:
      sp, sl = site.rsplit(":", 1)
      if not citations.covers(dc.get(entry, []), sp, int(sl)):
        f.append(f"{mod}.{entry} must cite the call site {site} (transcribe from the call site, not an inner kernel)")
    ws_ = str(u.get("weight_copy_source") or "")
    if side == "mt" and ws_ and not re.search(r"(?i)\b(no weights|none|n/a|not applicable)\b", ws_):
      cp = u["copy"].split(".")[-1]
      wfile = ws_.split()[0]
      if not citations.covers(dc.get(cp, []), wfile):
        f.append(f"MT.{cp} must cite {wfile}, the weight-copy path that loads the checkpoint")
  write_lean(root, "Check", "import Run.%s\n\n/-! Signature check (generated). -/\n%s\n" % (mod, "\n".join(checks)))
  cf2, outs = compile_modules(run, root, [m for m in mods if m in ("Interface", mod)] + ["Check"], log)
  f += cf2
  return f, {"citations": cc["citations"], "signatures": len(checks)}, {}


def gate_hf(run, rnd, out, log):
  return gate_side(run, rnd, out, log, "hf")


def gate_mt(run, rnd, out, log):
  return gate_side(run, rnd, out, log, "mt")


def gate_statement(run, rnd, out, log):
  lf = os.path.join(out, "Statement.lean")
  text = _read_text(lf)
  f = hygiene.check_sources([lf])
  for imp in re.findall(r"^import\s+(\S+)", text, re.M):
    if imp not in ("Run.Interface", "Verify.Basic", "Verify.Prims"):
      f.append(f"Statement.lean may import only Run.Interface (found import {imp})")
  sc = scope_cfg(run)
  for u in sc["units"]:
    body = lean_def_text(text, u["stmt"].split(".")[-1])
    for ob in u.get("observables", []):
      key = re.split(r"[\s(,]", ob.strip())[0]
      if key and key not in body:
        f.append(f"statement {u['stmt']} does not relate the observable `{key}` listed in SCOPE.json")
  root, mods = lean_root_for(run, "statement", rnd, out)
  sig = [f"example : {u['hf_sig']} → {u['mt_sig']} → {u['copy_sig']} → Prop := @{u['stmt']}" for u in sc["units"]]
  write_lean(root, "Check", "import Run.Statement\n\n/-! Statement types (generated). -/\n%s\n" % "\n".join(sig))
  audit_src = premise_audit.AUDIT_ELAB + "\n" + "\n".join(f"#audit_premises {u['stmt']}" for u in sc["units"]) + "\n"
  write_lean(root, "Audit", audit_src)
  cf, outs = compile_modules(run, root, [m for m in mods if m in ("Interface", "Statement")] + ["Check"], log)
  f += cf
  report = []
  if not cf:
    rc, aout = ltv.lean_compile(root, "Run.Audit", run.cfg["host"], olean=False)
    with open(log, "a", encoding="utf-8") as fh:
      fh.write("== Run.Audit (rc %d)\n%s\n" % (rc, aout))
    if rc != 0:
      f.append("premise audit did not run:\n" + "\n".join(aout.splitlines()[:20]))
    else:
      assume = {a["name"] for a in sc.get("assumption_premises", [])}
      af, report = premise_audit.audit(
          aout, set(sc["config_premises"]), [u["stmt"] for u in sc["units"]], assumption_heads=assume
      )
      f += af
  return f, {"premise_audit": report}, {}


def gate_prove(run, rnd, out, log):
  sc = scope_cfg(run)
  units = [u["name"] for u in sc["units"]]
  f = hygiene.check_sources([os.path.join(out, "Proofs.lean")])
  f += hygiene.check_witnesses(_read_text(os.path.join(out, "Proofs.lean")))
  oc = ltv.read_json(os.path.join(out, "OUTCOME.json"))
  st = ltv.read_json(os.path.join(out, "STUCK.json"))
  f += schema.outcome(oc, units) + schema.stuck(st)
  if f:
    return f, {}, {}
  root, mods = lean_root_for(run, "prove", rnd, out)
  write_lean(root, "Bind", bind_text(sc))
  chk = ["import Run.Proofs", "", "/-! Outcome check (generated). -/"]
  thms = []
  for u in units:
    v = oc[u]
    if v["status"] == "proved":
      chk.append(f"example : Goal.{u} := @{v['theorem']}")
      thms.append(v["theorem"])
    elif v["status"] == "refuted":
      chk.append(f"example : ¬ Goal.{u} := @{v['theorem']}")
      thms.append(v["theorem"])
  chk += [f"#print axioms {t}" for t in thms]
  write_lean(root, "Check", "\n".join(chk) + "\n")
  cf, outs = compile_modules(run, root, mods + ["Bind", "Check"], log)
  f += cf
  if not cf:
    af, ax = hygiene.check_axioms("\n".join(outs.values()), require=thms)
    f += af
  # lesson: general theorems first; a bounded `decide` check must state its scope
  ptext = _read_text(os.path.join(out, "Proofs.lean"))
  for u in units:
    v = oc[u]
    if v["status"] == "proved":
      blk = re.search(
          rf"theorem\s+{re.escape(v['theorem'].split('.')[-1])}\b(.*?)(?=^theorem|^def|^end|\Z)", ptext, re.S | re.M
      )
      if (
          blk
          and "decide" in blk.group(1)
          and re.search(r"List\.(range|all)", blk.group(1))
          and not v.get("bounded_scope")
      ):
        f.append(
            "unit %s: %s is a bounded decide check; state its scope in OUTCOME.json bounded_scope, or prove it "
            "in general" % (u, v["theorem"])
        )
  # stuck-goal log: every open unit has entries, and each recorded goal is reproduced by its attempt file
  reproduced = 0
  for u in units:
    if oc[u]["status"] == "open" and not any(s["unit"] == u for s in st):
      f.append(f"unit {u} is open but STUCK.json has no entry for it")
  for s in st:
    ap = os.path.join(out, s["attempt"])
    if not os.path.exists(ap):
      f.append(f"STUCK.json: attempt file {s['attempt']} missing")
      continue
    if cf:
      continue
    att_mod = "Attempt_" + re.sub(r"\W", "_", s["unit"])
    shutil.copy(ap, os.path.join(root, "Run", att_mod + ".lean"))
    rc, aout = ltv.lean_compile(root, "Run." + att_mod, run.cfg["host"], olean=False)
    with open(log, "a", encoding="utf-8") as fh:
      fh.write("== attempt %s (rc %d)\n%s\n" % (s["attempt"], rc, aout))
    norm = lambda t: " ".join(t.split())  # noqa: E731
    if rc == 0:
      f.append(f"attempt {s['attempt']} compiles; an attempt must end at the recorded unsolved goal")
    elif norm(s["goal"]) not in norm(aout):
      f.append(f"attempt {s['attempt']} does not reproduce the recorded goal")
    else:
      reproduced += 1
  return f, {"outcome": {u: oc[u]["status"] for u in units}, "stuck_goals_reproduced": reproduced}, {}


def gate_triage(run, rnd, out, log):
  oc = outcome(run)
  open_or_refuted = [u for u, v in oc.items() if v["status"] != "proved"]
  tr = ltv.read_json(os.path.join(out, "TRIAGE.json"))
  f = schema.triage(tr, open_or_refuted)
  ids = [it.get("finding_id") for it in tr.get("items", []) if it.get("class") in schema.FINDING_CLASSES]
  # the report quotes these fields verbatim: they must already be in product language
  for it in tr.get("items", []):
    for key in ("title", "explanation", "when", "fix_summary", "shared_code", "configuration"):
      m = PRODUCT_FORBIDDEN.search(str(it.get(key, "")))
      if m:
        f.append(
            "TRIAGE.json %s.%s uses process language %r; the report quotes it (state the difference, not how "
            "it was found)" % (it.get("unit"), key, m.group(0))
        )
  if len(set(ids)) != len(ids):
    f.append("TRIAGE.json: duplicate finding ids")
  for it in tr.get("items", []):
    if it.get("class") in schema.FINDING_CLASSES and it.get("fix_patch"):
      patch = os.path.join(out, it["fix_patch"])
      if not os.path.exists(patch):
        f.append(f"fix patch {it['fix_patch']} missing")
        continue
      tmp = tempfile.mkdtemp(prefix="ltv_patch_")
      try:
        shutil.copytree(run.p("sources", "mt"), os.path.join(tmp, "mt"))
        p = subprocess.run(
            ["patch", "-p1", "--dry-run", "-s", "-d", os.path.join(tmp, "mt"), "-i", patch],
            capture_output=True,
            text=True,
            check=False,
        )
        if p.returncode != 0:
          f.append(
              "fix patch %s does not apply to the pinned MaxText sources: %s"
              % (it["fix_patch"], (p.stdout + p.stderr)[:300])
          )
      finally:
        shutil.rmtree(tmp, ignore_errors=True)
  routing = []
  if not f:
    for it in tr.get("items", []):
      c = it["class"]
      if c == "modelling_gap":
        routing.append(
            {
                "stage": it["revise_stage"],
                "note": "%s: %s (citations: %s)" % (it["unit"], it["explanation"], it["citations"]),
            }
        )
      elif c in schema.FINDING_CLASSES and oc.get(it["unit"], {}).get("status") == "open":
        routing.append(
            {
                "stage": "prove",
                "note": "unit %s: the residual is a real difference (%s). Prove "
                "`¬ Goal.%s` with a concrete instance and report status refuted." % (it["unit"], it["title"], it["unit"]),
            }
        )
      elif (
          c == "primitive_boundary"
          and premise_names(it.get("premise_structure"))
          and premise_names(it.get("premise_structure"))
          <= {x["name"] for x in scope_cfg(run).get("assumption_premises", [])}
          | set(scope_cfg(run).get("config_premises", []))
      ):
        # every named premise is already declared by scope: only the statement changes (no re-scoping, so the
        # transcriptions stay frozen)
        routing.append(
            {
                "stage": "statement",
                "note": "%s: add the declared assumption(s) %s as premises of the unit's "
                "statement (keep every other rule)"
                % (it["unit"], ", ".join("`%s`" % n for n in sorted(premise_names(it["premise_structure"])))),
            }
        )
      elif c == "primitive_boundary":
        routing.append(
            {
                "stage": "scope",
                "note": "%s: primitive boundary. Add the named premise structure `%s` to "
                "Interface.lean and list it in SCOPE.json assumption_premises (name, law, justification); "
                "the statement may then use it. Reason: %s"
                % (it["unit"], it.get("premise_structure", "?"), it["explanation"]),
            }
        )
        routing.append(
            {
                "stage": "statement",
                "note": "%s: once scope declares `%s` in assumption_premises, add it as "
                "a premise of the unit's statement (keep every other rule)"
                % (it["unit"], it.get("premise_structure", "?")),
            }
        )
      elif c == "design_boundary" and not it.get("unreachable"):
        routing.append(
            {
                "stage": "prove",
                "note": "unit %s: design boundary; prove the fixed code without the premise "
                "(%s)" % (it["unit"], it.get("unbounded_theorem", "unbounded theorem")),
            }
        )
  return f, {"items": len(tr.get("items", [])), "findings": ids}, {"routing": routing}


def premise_names(text):
  """Qualified premise names (Iface.X) mentioned in a triage `premise_structure` (which may be prose)."""
  return set(re.findall(r"\bIface\.[A-Za-z_][\w']*", str(text or "")))


def gate_fix(run, rnd, out, log):
  lf = os.path.join(out, "MTFixed.lean")
  f = hygiene.check_sources([lf])
  tmp = tempfile.mkdtemp(prefix="ltv_fix_")
  try:
    patched_sources(run, os.path.join(tmp, "mt"))
    idx = citations.source_index(run.cfg, run.path)
    idx["mt"] = [(rel, os.path.join(tmp, "mt", rel)) for rel, _ in idx.get("mt", [])]
    cf, cc = citations.check(lf, "mt", idx)
    f += cf
  finally:
    shutil.rmtree(tmp, ignore_errors=True)
  sc = scope_cfg(run)
  fixed_units = {it["unit"] for it in findings_items(run)}
  names = defined_names(lf)
  for u in sc["units"]:
    if u["name"] in fixed_units and u["mt"].split(".")[-1] not in names:
      f.append(f"MTFixed.lean does not define {u['mt'].split('.')[-1]} (unit {u['name']} has a fix)")
  root, mods = lean_root_for(run, "fix", rnd, out)
  write_lean(root, "BindFixed", bind_text(sc, True, names))
  f += compile_modules(
      run, root, [m for m in mods if m in ("Interface", "HF", "MT", "Statement", "MTFixed")] + ["BindFixed"], log
  )[0]
  return f, {"citations": cc["citations"]}, {}


def gate_prove_fixed(run, rnd, out, log):
  sc = scope_cfg(run)
  lf = os.path.join(out, "ProofsFixed.lean")
  stuck_path = os.path.join(out, "STUCK.json")
  if os.path.exists(stuck_path):
    st = ltv.read_json(stuck_path)
    if st:
      # the fixed goal is not provable as stated: triage decides (missing named premise, incomplete fix, gap)
      notes = [
          "fixed goal of unit %s does not close; residual: %s (reading: %s)"
          % (s.get("unit"), " ".join(str(s.get("goal", "")).split())[:600], s.get("reading", ""))
          for s in st
      ]
      return (
          ["prove_fixed handed in stuck goals; sent to triage"],
          {"stuck": len(st)},
          {"routing": [{"stage": "triage", "note": n} for n in notes], "route_on_fail": True},
      )
  f = hygiene.check_sources([lf])
  f += hygiene.check_witnesses(_read_text(lf))
  root, mods = lean_root_for(run, "prove_fixed", rnd, out)
  write_lean(root, "Bind", bind_text(sc))
  names = defined_names(os.path.join(out_dir(run, "fix"), "MTFixed.lean"))
  write_lean(root, "BindFixed", bind_text(sc, True, names))
  units = sorted({it["unit"] for it in findings_items(run)})
  thms = [f"ProofsFixed.{u}_fixed_equiv" for u in units]
  chk = ["import Run.ProofsFixed", ""] + [f"example : Goal.{u}_fixed := @{t}" for u, t in zip(units, thms)]
  chk += [f"#print axioms {t}" for t in thms]
  write_lean(root, "CheckFixed", "\n".join(chk) + "\n")
  cf, outs = compile_modules(run, root, mods + ["Bind", "BindFixed", "CheckFixed"], log)
  f += cf
  if not cf:
    f += hygiene.check_axioms("\n".join(outs.values()), require=thms)[0]
  return f, {"fixed_theorems": thms}, {}


def gate_numeric(run, rnd, out, log):
  ids = [it["finding_id"] for it in findings_items(run)]
  d = ltv.read_json(os.path.join(out, "NUMERIC.json"))
  f = schema.numeric(d, ids)
  noise = run.cfg.get("noise_abs", 1e-5)
  tol = scope_cfg(run).get("tolerance", {})
  # every unit, proved or not, is checked with real weights against the real code (proofs are relative to the
  # transcriptions; a transcription can read the wrong default)
  oc = outcome(run)
  units = d.get("units", {})
  real_noise = run.cfg.get("real_weight_noise_rel", 1e-4)
  for u in sorted(oc):
    v = units.get(u)
    if not v:
      f.append(f"NUMERIC.json units.{u}: no real-weight check (required for every unit, also proved ones)")
      continue
    miss = [k for k in ("command", "weights", "max_abs", "ref_abs_max") if k not in v]
    if miss:
      f.append(f"NUMERIC.json units.{u}: missing {miss}")
    elif "random" in str(v["weights"]).lower() and "real" not in str(v["weights"]).lower():
      f.append(f"NUMERIC.json units.{u}: weights must be real checkpoint weights")
    elif oc[u].get("status") == "proved" and v["max_abs"] > real_noise * max(v["ref_abs_max"], 1.0):
      f.append(
          "NUMERIC.json units.%s: proved equal, but the real code differs by %.3g (outputs up to %.3g): a "
          "transcription does not match the code it cites (check constructor defaults, e.g. norm eps)"
          % (u, v["max_abs"], v["ref_abs_max"])
      )
  if not f:
    for fid in ids:
      v = d[fid]
      if tol and any(abs(float(v["tolerance"].get(k, -1)) - float(tol[k])) > 1e-12 for k in ("rtol", "atol") if k in tol):
        f.append(
            "%s: tolerance %s differs from the existing test's tolerance in SCOPE.json %s (the fraction of "
            "tolerance must be measured against the test that missed the difference)"
            % (fid, v["tolerance"], {k: tol[k] for k in ("rtol", "atol") if k in tol})
        )
      if v["fixed"]["max_abs"] > noise:
        f.append(
            "%s: with the fix the difference is %.3g, above the float32 noise bound %.3g: an unmodelled "
            "difference remains" % (fid, v["fixed"]["max_abs"], noise)
        )
      if v["shipped"]["max_abs"] <= max(noise, 2 * v["fixed"]["max_abs"]):
        f.append(f"{fid}: the shipped difference {v['shipped']['max_abs']:.3g} is not distinguishable from noise")
  return f, {"noise_abs": noise}, {}


def gate_testgap(run, rnd, out, log):
  ids = [it["finding_id"] for it in findings_items(run)]
  d = ltv.read_json(os.path.join(out, "TESTGAP.json"))
  f = schema.testgap(d, ids)
  if not f:
    for fid in ids:
      v = d[fid]
      for k in ("catching_test", "base_log", "fixed_log"):
        if not os.path.exists(os.path.join(out, v[k])):
          f.append(f"{fid}: {k} file {v[k]} missing")
      if f:
        continue
      test_name = v.get("test_name") or os.path.basename(v["catching_test"]).rsplit(".", 1)[0]
      base = _read_text(os.path.join(out, v["base_log"]))
      fixed = _read_text(os.path.join(out, v["fixed_log"]))
      if not re.search(rf"FAILED.*{re.escape(test_name)}|{re.escape(test_name)}.*FAILED|\b\d+ failed", base):
        f.append(f"{fid}: base log does not show the catching test failing")
      if re.search(r"\b\d+ failed|FAILED", fixed) or not re.search(r"\b\d+ passed", fixed):
        f.append(f"{fid}: fixed log does not show the catching test passing")
      if v["existing_coverage"] == "below_tolerance" and v["frac_of_tolerance"] >= 1:
        f.append(f"{fid}: frac_of_tolerance >= 1 contradicts below_tolerance")
  return f, {}, {}


def replay_real_source(run, stage):
  """Live real-code run if an ML environment is configured, else the run config's recorded outputs."""
  host = run.cfg.get("host", {})
  if os.environ.get("LTV_REPLAY_PYTHON") or host.get("replay_python"):
    return None, "live"
  rec = run.cfg.get("replay_recorded", {}).get(stage)
  if rec:
    return os.path.join(os.path.dirname(run.cfg["config_path"]), rec), "recorded"
  return None, "missing"


def do_replay(run, stage, rnd, adapter, modules, required_sides, log):
  import importlib.util  # pylint: disable=import-outside-toplevel

  spec = importlib.util.spec_from_file_location("ltv_replay", os.path.join(REPO, "tools", "replay.py"))
  rp = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(rp)
  root, mods = lean_root_for(run, stage, rnd)
  f, _ = compile_modules(run, root, [m for m in mods if m in ("Interface",) + tuple(modules)], log)
  if f:
    return f, {}, {}
  env_overrides = {}
  if "MTFixed" in modules:
    # The fix redefines only what the patch changes; give every unit-level name an MTFixed alias so replay probes
    # written before the fix can name `MTFixed.<mt>` and `MTFixed.<copy>` uniformly.
    have = defined_names(os.path.join(root, "Run", "MTFixed.lean"))
    al = ["import Run.MTFixed", "", "namespace MTFixed"]
    for u in scope_cfg(run)["units"]:
      for full in (u["mt"], u["copy"]):
        nm = full.split(".")[-1]
        if nm not in have:
          al.append(f"abbrev {nm} := @MT.{nm}")
          have.add(nm)
    al += ["end MTFixed", ""]
    write_lean(root, "MTFixedAliases", "\n".join(al))
    rc, o = ltv.lean_compile(root, "Run.MTFixedAliases", run.cfg["host"])
    if rc != 0:
      return ["MTFixed aliases do not compile:\n" + "\n".join(o.splitlines()[:15])], {}, {}
    modules = list(modules) + ["MTFixedAliases"]
    # the real code with the fix: a patched copy of the MaxText tree, put first on the real run's PYTHONPATH
    host = run.cfg.get("host", {})
    if replay_real_source(run, stage)[1] == "live":
      mroot = host.get("maxtext_root") or os.environ.get("LTV_MAXTEXT_ROOT")
      if not mroot:
        return ["replaying the fixed model needs the MaxText checkout (LTV_MAXTEXT_ROOT) to patch"], {}, {}
      ptree = run.p("stages", stage, "r%d" % rnd, "maxtext_fixed")
      if os.path.exists(ptree):
        shutil.rmtree(ptree)
      shutil.copytree(
          mroot,
          ptree,
          ignore=shutil.ignore_patterns(
              ".git",
              "__pycache__",
              "venv*",
              ".venv*",
              ".pytest_cache",
              ".mypy_cache",
              "build",
              "dist",
              "*.egg-info",
          ),
          symlinks=True,
      )
      for it in findings_items(run):
        p = subprocess.run(
            ["patch", "-p1", "-s", "-d", ptree, "-i", os.path.join(out_dir(run, "triage"), it["fix_patch"])],
            capture_output=True,
            text=True,
            check=False,
        )
        if p.returncode != 0:
          return [f"fix patch {it['fix_patch']} does not apply to {mroot}: {p.stdout + p.stderr}"], {}, {}
      with open(os.path.join(ptree, ".git"), "w", encoding="utf-8"):
        pass
      env_overrides = {
          "LTV_REPLAY_PYTHONPATH": f"{os.path.join(ptree, 'src')}:{ptree}",
          "LTV_MAXTEXT_FIXED_ROOT": ptree,
          "MAXTEXT_REPO_ROOT": ptree,  # MaxText finds its root by a .git marker, which the copy omits
      }
  saved_env = {k: os.environ.get(k) for k in env_overrides}
  os.environ.update(env_overrides)
  try:
    rec, src = replay_real_source(run, stage)
    if src == "missing":
      return (
          ["replay needs the real code: set LTV_REPLAY_PYTHON (and LTV_REPLAY_PYTHONPATH) to the ML environment"],
          {},
          {},
      )
    outd = run.p("stages", stage, "r%d" % rnd, "replay")
    argv = [
        "--run",
        run.path,
        "--adapter",
        adapter,
        "--out",
        outd,
        "--lean-root",
        root,
        "--modules",
        ",".join(modules),
        "--probe-modules",
        ",".join(required_sides),
    ]
    if rec:
      argv += ["--real-recorded", rec]
    else:
      argv += ["--record", os.path.join(outd, "recorded_real.json")]
    try:
      rep = rp.main(argv)
    except SystemExit as e:
      return [f"replay failed: {str(e)[:1500]}"], {}, {}
  finally:
    for k, v in saved_env.items():
      if v is None:
        os.environ.pop(k, None)
      else:
        os.environ[k] = v
  f = []
  min_n = run.cfg.get("replay_min_n", 50)
  for side in required_sides:
    s = rep["sides"].get(side)
    if s is None:
      f.append(f"replay has no probe for the {side} model")
    elif s["disagreements"]:
      f.append(
          "replay %s: %d of %d values disagree with the real code beyond the tolerance (max abs %.3g): the "
          "model is not faithful" % (side, s["disagreements"], s["n"], s["max_abs"])
      )
    elif s["n"] < min_n:
      f.append("replay %s: only %d values compared (minimum %d)" % (side, s["n"], min_n))
  checks = {
      side: {k: s[k] for k in ("n", "disagreements", "max_abs", "upper_bound_95")} for side, s in rep["sides"].items()
  }
  checks["real_outputs"] = rep["real_outputs"]
  outp = os.path.join(outd, "REPLAY.json")
  return f, checks, {"outputs": {"REPLAY.json": outp}}


def gate_replay(run, rnd, out, log):
  f, checks, extra = do_replay(
      run, "replay", rnd, os.path.join(out, "replay_adapter.py"), ["HF", "MT"], ["HF", "MT"], log
  )
  rp = extra.get("outputs", {}).get("REPLAY.json")
  if rp and os.path.exists(rp):
    shutil.copy(rp, os.path.join(out, "REPLAY.json"))
  return f, checks, {}


def gate_coverage_feedback(run, rnd, out, log):
  d = ltv.read_json(os.path.join(out, "COVERAGE_FEEDBACK.json"))
  f = []
  if not isinstance(d.get("existing_tests"), list) or not isinstance(d.get("paths"), list):
    return ["COVERAGE_FEEDBACK.json needs lists existing_tests and paths"], {}, {}
  have = {(p.get("unit"), p.get("input_path")) for p in d["paths"]}
  for r in coverage.read(os.path.join(out_dir(run, "scope"), "COVERAGE.tsv")):
    if r["status"] != "OUT_OF_SCOPE" and (r["unit"], r["input_path"]) not in have:
      f.append(f"coverage feedback has no entry for {r['unit']} / {r['input_path']}")
  unexercised = 0
  for p in d["paths"]:
    if not p.get("exercised_by"):
      unexercised += 1
      t = p.get("proposed_test")
      if not t or not os.path.exists(os.path.join(out, t)):
        f.append(
            "%s / %s is never exercised by the existing tests: hand in a proposed test (out/%s)"
            % (p.get("unit"), p.get("input_path"), t or "tests/<name>_test.py")
        )
  return f, {"paths": len(d["paths"]), "unexercised": unexercised}, {}


def gate_rounding(run, rnd, out, log):
  d = ltv.read_json(os.path.join(out, "ROUNDING.json"))
  f = []
  for u in run.cfg.get("rounding_units", []):
    v = d.get(u)
    if not v:
      f.append(f"ROUNDING.json: no entry for {u}")
      continue
    if v.get("method") not in ("proved_bound", "aposteriori_certificate", "not_needed"):
      f.append(f"ROUNDING.json {u}: method must be proved_bound / aposteriori_certificate / not_needed")
    if v.get("method") != "not_needed" and not os.path.exists(os.path.join(out, v.get("evidence", "-"))):
      f.append(f"ROUNDING.json {u}: evidence file missing")
  return f, {}, {}


def run_replay_fixed(run, rnd):
  log = run.p("stages", "replay_fixed", "r%d" % rnd, "gate.log")
  os.makedirs(os.path.dirname(log), exist_ok=True)
  with open(log, "w", encoding="utf-8"):
    pass
  adapter = os.path.join(out_dir(run, "replay"), "replay_adapter.py")
  return do_replay(run, "replay_fixed", rnd, adapter, ["HF", "MT", "MTFixed"], ["MTFixed"], log)


def run_mutants(run, rnd):
  import importlib.util  # pylint: disable=import-outside-toplevel

  spec = importlib.util.spec_from_file_location("ltv_mutants", os.path.join(REPO, "checkers", "mutants.py"))
  mu = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mu)
  log = run.p("stages", "mutants", "r%d" % rnd, "gate.log")
  os.makedirs(os.path.dirname(log), exist_ok=True)
  with open(log, "w", encoding="utf-8"):
    pass
  samples = os.path.join(out_dir(run, "scope"), "Samples.lean")
  if not os.path.exists(samples):
    return ["broken copies need scope/Samples.lean (sampled instances with `agree_<unit>`)"], {}, {}
  sc = scope_cfg(run)
  root, mods = lean_root_for(run, "mutants", rnd)
  shutil.copy(samples, os.path.join(root, "Run", "Samples.lean"))
  texts = {
      m: _read_text(os.path.join(root, "Run", m + ".lean"))
      for m in ("HF", "MT", "MTFixed")
      if os.path.exists(os.path.join(root, "Run", m + ".lean"))
  }
  write_lean(root, "HFOrig", mu.rename_module(texts["HF"], "HF", "HFOrig", [("HF", "HFOrig")]))
  write_lean(root, "MTOrig", mu.rename_module(texts["MT"], "MT", "MTOrig", [("MT", "MTOrig")]))
  if "MTFixed" in texts:
    write_lean(
        root,
        "MTFixedOrig",
        mu.rename_module(texts["MTFixed"], "MTFixed", "MTFixedOrig", [("MTFixed", "MTFixedOrig"), ("MT", "MTOrig")]),
    )
  build = ["Interface", "HF", "MT"] + (["MTFixed"] if "MTFixed" in texts else [])
  f, _ = compile_modules(run, root, build, log)
  host = run.cfg["host"]
  for m in ["Samples", "HFOrig", "MTOrig"] + (["MTFixedOrig"] if "MTFixed" in texts else []):
    if f:
      break
    rc, o = ltv.lean_compile(root, "Run." + m, host)
    if rc != 0:
      f.append("Lean: %s does not compile:\n%s" % (m, "\n".join(o.splitlines()[:20])))
  if f:
    return f, {}, {}
  fixed_units = {it["unit"] for it in findings_items(run)} if applicable(run, "fix") else set()
  mtf_names = defined_names(os.path.join(root, "Run", "MTFixed.lean")) if "MTFixed" in texts else set()
  # the translation as a function of the reference's weights: weights are the third argument of both signatures
  # (Prims, Cfg, Weights, ...); a unit with another shape sets "composite" in SCOPE.json
  tmpl = "fun P c W => {mt} P c ({copy} c W)"
  holding, unit_names = {"_imports": {}}, [u["name"] for u in sc["units"]]
  for u in sc["units"]:
    g, cp = u["mt"].split(".")[-1], u["copy"].split(".")[-1]
    fixed = u["name"] in fixed_units
    gm = "MTFixed" if fixed and g in mtf_names else "MT"
    cm = "MTFixed" if fixed and cp in mtf_names else "MT"
    samples_text = _read_text(samples)
    if re.search(rf"def\s+compose_{re.escape(u['name'])}\b", samples_text):
      utmpl = "(Samples.compose_%s @{mt} @{copy})" % u["name"]
    else:
      utmpl = u.get("composite") or run.cfg.get("mutants_composite", {}).get(u["name"]) or tmpl
    comp = lambda gm_, cm_, t=utmpl: "(%s)" % t.format(mt="%s.%s" % (gm_, g), copy="%s.%s" % (cm_, cp))  # noqa
    orig_mod = {"MT": "MTOrig", "MTFixed": "MTFixedOrig"}
    hf = f"@{u['hf']}"
    holding[u["name"]] = {
        "orig": {
            "HF": f"@HFOrig.{u['hf'].split('.')[-1]}",
            "MT": comp(orig_mod[gm], orig_mod[cm]),
            "MTFixed": comp(orig_mod[gm], orig_mod[cm]),
        },
        "mut": {"HF": hf, "MT": comp(gm, cm), "MTFixed": comp(gm, cm)},
        "other": {"HF": comp(gm, cm), "MT": hf, "MTFixed": hf},
    }
  extra_fixed = ["MTFixed"] if "MTFixed" in texts else []
  holding["_imports"] = {
      "HF": ["HF", "HFOrig", "MT"] + extra_fixed,
      "MT": ["HF", "MT", "MTOrig"] + extra_fixed + (["MTFixedOrig"] if extra_fixed else []),
      "MTFixed": ["HF", "MT", "MTFixed", "MTFixedOrig", "MTOrig"],
  }
  # sanity: the samples agree on the pair the proofs say is equivalent
  sanity = "".join(f"import Run.{m}\n" for m in ["Samples", "HF", "MT"] + extra_fixed)
  sanity += "".join(
      '#eval IO.println s!"SANE\t%s\t{Samples.agree_%s (%s) (%s)}"\n'
      % (n, n, holding[n]["mut"]["HF"], holding[n]["other"]["HF"])
      for n in unit_names
  )
  write_lean(root, "Sanity", sanity)
  rc, o = ltv.lean_compile(root, "Run.Sanity", host, olean=False)
  with open(log, "a", encoding="utf-8") as fh:
    fh.write("== sanity (rc %d)\n%s\n" % (rc, o))
  bad = [l for l in o.splitlines() if l.startswith("SANE\t") and l.endswith("false")]
  if rc != 0 or bad or "SANE" not in o:
    return (
        [
            "samples check failed on the equivalent pair (Samples.agree_* must hold where the proofs hold): %s"
            % (bad or o.splitlines()[:5])
        ],
        {},
        {},
    )
  types = mu.field_types(texts.get("Interface") or _read_text(os.path.join(root, "Run", "Interface.lean")))
  per_op = run.cfg.get("mutants_per_op", 6)
  max_total = run.cfg.get("mutants_max_per_side", 30)
  report = {"sides": {}, "copies": {}}
  for side in ["HF", "MT"] + extra_fixed:
    units = unit_names if side != "MTFixed" else [n for n in unit_names if n in fixed_units]
    if not units:
      continue
    res, n_unique = mu.evaluate_side(run, root, side, texts[side], texts, units, holding, per_op, max_total, log, types)
    sm = mu.summarize(res)
    sm["candidates"] = n_unique
    report["sides"][side] = sm
    report["copies"][side] = res
    if sm["live"] == 0:
      f.append(f"broken copies of {side}: no live copy among {len(res)} (raise mutants_max_per_side)")
    for nc in sm["not_caught"]:
      f.append(f"broken copy of {side} not ruled out by the statement: {nc}")
  path = run.p("stages", "mutants", "r%d" % rnd, "out", "MUTANTS.json")
  ltv.write_json(path, report)
  checks = {
      s: {k: v[k] for k in ("copies", "stillborn", "equivalent", "live", "caught")} for s, v in report["sides"].items()
  }
  routing = []
  surv = [x for x in f if x.startswith("broken copy of")]
  if surv:
    # a surviving broken copy means the statement does not rule it out: the statement writer must strengthen it
    routing.append(
        {
            "stage": "statement",
            "note": "the statement does not rule out these broken copies of the models: %s. "
            "For each, add the input path or quantified case the copy changes (it is equivalent on every input "
            "the statement covers), keeping the configuration-constraint premises only." % " | ".join(surv[:10]),
        }
    )
  return f, checks, {"outputs": {"MUTANTS.json": path}, "routing": routing, "route_on_fail": bool(routing)}


# ================================================================================================ mechanical stages
def run_freeze(run, rnd):
  sc = scope_cfg(run)
  root, mods = lean_root_for(run, "freeze", rnd)
  write_lean(root, "Bind", bind_text(sc))
  log = run.p("stages", "freeze", "r%d" % rnd, "gate.log")
  with open(log, "w", encoding="utf-8"):
    pass
  f, _ = compile_modules(run, root, mods + ["Bind"], log)
  frozen = {}
  for m in ("Interface", "HF", "MT", "Statement"):
    st, fn = PRODUCED[m]
    p = os.path.join(out_dir(run, st), fn)
    frozen[m] = {"path": os.path.relpath(p, run.path), "sha256": ltv.sha256_file(p), "round": last_pass(run, st)["round"]}
  frozen["Bind"] = {"sha256": ltv.sha256_file(os.path.join(root, "Run", "Bind.lean"))}
  path = run.p("stages", "freeze", "r%d" % rnd, "out", "FROZEN.json")
  ltv.write_json(path, frozen)
  return f, {"frozen": {k: v["sha256"][:12] for k, v in frozen.items()}}, {"outputs": {"FROZEN.json": path}}


def final_coverage(run):
  rows = coverage.read(os.path.join(out_dir(run, "scope"), "COVERAGE.tsv"))
  oc = outcome(run)
  fixed = {it["unit"]: it for it in findings_items(run)} if current(run, "triage") else {}
  for r in rows:
    v = oc.get(r["unit"])
    if r["status"] != "TODO" or v is None:
      continue
    if v["status"] == "proved":
      r["status"], r["evidence"] = "PROVED", v["theorem"]
    elif v["status"] == "refuted" and r["unit"] in fixed and current(run, "prove_fixed"):
      r["status"] = "DIFFERS"
      r["evidence"] = "%s (%s); refuted: %s; fixed: ProofsFixed.%s_fixed_equiv" % (
          fixed[r["unit"]]["finding_id"],
          fixed[r["unit"]]["title"],
          v["theorem"],
          r["unit"],
      )
  return rows


def run_report(run, rnd):
  d = run.p("stages", "report", "r%d" % rnd, "out")
  os.makedirs(d, exist_ok=True)
  cov = os.path.join(d, "COVERAGE.tsv")
  coverage.write(cov, final_coverage(run))
  rep = os.path.join(d, "REPORT.md")
  ali = os.path.join(d, "Report.lean")
  p = subprocess.run(
      [
          sys.executable,
          os.path.join(REPO, "tools", "make_report.py"),
          "--run",
          run.path,
          "--out",
          rep,
          "--coverage",
          cov,
          "--aliases",
          ali,
      ],
      capture_output=True,
      text=True,
      check=False,
  )
  f = []
  if p.returncode != 0:
    f.append(f"make_report failed: {(p.stdout + p.stderr)[-800:]}")
    return f, {}, {}
  cf, counts = coverage.check(cov, final=True)
  if os.path.exists(run.p("inventory", "MATRIX.tsv")):
    cf += matrix_gate.check(run.p("inventory", "MATRIX.tsv"), scope_cfg(run), cov, final=True)[0]
  f += cf
  text = _read_text(rep)
  for i, line in enumerate(text.splitlines(), 1):
    m = PRODUCT_FORBIDDEN.search(re.sub(r"\S*/\S*", " ", line))  # paths and URLs are not prose
    if m and not line.startswith("<!--") and not line.startswith("Reproduce or extend this verification:"):
      f.append("REPORT.md:%d uses process language %r (the report states differences and proofs only)" % (i, m.group(0)))
  # stable names: compile the alias file; every Report.* name the report cites must be defined there
  root, mods = lean_root_for(run, "report", rnd)
  sc = scope_cfg(run)
  write_lean(root, "Bind", bind_text(sc))
  if out_dir(run, "fix"):
    write_lean(root, "BindFixed", bind_text(sc, True, defined_names(os.path.join(out_dir(run, "fix"), "MTFixed.lean"))))
  shutil.copy(ali, os.path.join(root, "Run", "Report.lean"))
  log = run.p("stages", "report", "r%d" % rnd, "gate.log")
  with open(log, "w", encoding="utf-8"):
    pass
  extra_mods = ["Bind"] + (["BindFixed"] if out_dir(run, "fix") else [])
  cf2, outs = compile_modules(run, root, mods + extra_mods, log)
  f += cf2
  if not cf2:
    rc, aout = ltv.lean_compile(root, "Run.Report", run.cfg["host"])
    with open(log, "a", encoding="utf-8") as fh:
      fh.write("== Run.Report (rc %d)\n%s\n" % (rc, aout))
    if rc != 0:
      f.append("alias file Report.lean does not compile:\n" + "\n".join(aout.splitlines()[:15]))
    else:
      f += hygiene.check_axioms(aout)[0]
  defined = set(re.findall(r"theorem\s+([\w']+)", _read_text(ali)))
  for name in sorted(set(re.findall(r"`Report\.([\w']+)", text))):
    if name not in defined:
      f.append(f"REPORT.md cites Report.{name}, which the alias file does not define")
  return (
      f,
      {"coverage": counts, "aliases": len(defined)},
      {"outputs": {"REPORT.md": rep, "COVERAGE.tsv": cov, "Report.lean": ali}},
  )


def run_done(run, rnd):
  f = []
  for s in ORDER[:-1]:
    if applicable(run, s) and not current(run, s):
      f.append(f"stage {s} is not current")
  cov = os.path.join(out_dir(run, "report") or "", "COVERAGE.tsv")
  if os.path.exists(cov):
    f += coverage.check(cov, final=True)[0]
  else:
    f.append("no final coverage matrix")
  # Lean is the only source of a reported finding: every finding's unit must be refuted by a kernel-checked theorem
  # (`¬ Goal.<unit>`), and its fixed code proved (prove_fixed); a config finding needs a Lean witness too
  oc = outcome(run)
  for it in findings_items(run):
    st = oc.get(it["unit"], {})
    if st.get("status") != "refuted" or not st.get("theorem"):
      f.append(
          "finding %s (%s) has no Lean refutation of unit %s (status %s): a reported finding must come out of "
          "Lean" % (it["finding_id"], it.get("title", ""), it["unit"], st.get("status"))
      )
  tri = out_dir(run, "triage")
  for it in ltv.read_json(os.path.join(tri, "TRIAGE.json")).get("items", []) if tri else []:
    if it.get("class") == "config_finding" and not it.get("lean_witness"):
      f.append(
          "config finding %s has no `lean_witness` (a Lean `decide` / `#eval` fact over the shipped config "
          "values, e.g. the validator predicate is false for the yml)" % it.get("finding_id")
      )
  summary = {
      "outcome": outcome(run),
      "findings": [it["finding_id"] for it in findings_items(run)],
      "frozen": ltv.read_json(os.path.join(out_dir(run, "freeze"), "FROZEN.json")) if out_dir(run, "freeze") else {},
  }
  path = run.p("stages", "done", "r%d" % rnd, "out", "SUMMARY.json")
  ltv.write_json(path, summary)
  return f, {}, {"outputs": {"SUMMARY.json": path}}


MECH = {
    "freeze": run_freeze,
    "replay_fixed": run_replay_fixed,
    "mutants": run_mutants,
    "report": run_report,
    "done": run_done,
}


def upstream_rounds(run, stage):
  return {d: last_pass(run, d)["round"] for d in STAGES[stage]["deps"] if last_pass(run, d) is not None}


def cmd_run(a):
  run = ltv.Run(a.run)
  if a.stage not in MECH:
    die(f"{a.stage} is not a mechanical stage")
  rnd = run.next_round(a.stage)
  f, checks, extra = MECH[a.stage](run, rnd)
  outputs = extra.pop("outputs", {})
  verdict = "PASS" if not f else "FAIL"
  run.write_record(
      a.stage, rnd, verdict, {}, outputs, checks, f, "driver", dict(extra, upstream=upstream_rounds(run, a.stage))
  )
  print("%s r%d %s %s" % (a.stage.upper(), rnd, verdict, short(checks)))
  for x in f:
    print("  -", x.splitlines()[0])
  return 0 if not f else 3


def short(checks):
  s = json.dumps({k: v for k, v in checks.items() if k not in ("premise_audit",)}, sort_keys=True)
  return s if len(s) < 160 else s[:157] + "..."


def latest_ws(run, stage):
  rnd = run.next_round(stage)
  ws = run.p("ws", stage, "r%d" % rnd)
  if not os.path.isdir(ws):
    die("no prepared workspace for %s round %d (run prepare first)" % (stage, rnd))
  return ws, rnd


def cmd_selfcheck(a):
  run = ltv.Run(a.run)
  ws, rnd = latest_ws(run, a.stage)
  f, checks, _ = gate(run, a.stage, rnd, os.path.join(ws, "out"), ws, None, check_log=False)
  for x in f:
    print("FAIL", x)
  print("SELFCHECK %s r%d %s %s" % (a.stage, rnd, "PASS" if not f else "FAIL", short(checks)))
  return 0 if not f else 3


def cmd_submit(a):
  run = ltv.Run(a.run)
  ws, rnd = latest_ws(run, a.stage)
  dst = run.stage_dir(a.stage, rnd)
  if os.path.exists(os.path.join(dst, "out")):
    shutil.rmtree(os.path.join(dst, "out"))
  shutil.copytree(os.path.join(ws, "out"), os.path.join(dst, "out"))
  tool_log = None
  if a.tool_log:
    tool_log = os.path.join(dst, "TOOL_LOG.jsonl")
    shutil.copy(a.tool_log, tool_log)
  out = os.path.join(dst, "out")
  own = None  # the agent runtime's own directory (tool outputs it reads back), from the original log location
  if a.tool_log and "/.system_generated/" in a.tool_log:
    own = a.tool_log.split("/.system_generated/")[0]
  f, checks, extra = gate(run, a.stage, rnd, out, ws, tool_log, own_dir=own)
  verdict = "PASS" if not f else "REVISE"
  outputs = {}
  for dp, _, fns in os.walk(out):
    for fn in fns:
      outputs[os.path.relpath(os.path.join(dp, fn), out)] = os.path.join(dp, fn)
  inputs = {"TASK.md": os.path.join(ws, "TASK.md"), "MANIFEST.sha256": os.path.join(ws, "MANIFEST.sha256")}
  if tool_log:
    inputs["TOOL_LOG.jsonl"] = tool_log
  run.write_record(
      a.stage,
      rnd,
      verdict,
      inputs,
      outputs,
      checks,
      f,
      a.actor or STAGES[a.stage]["role"],
      dict(extra, upstream=upstream_rounds(run, a.stage)),
  )
  if verdict == "PASS" or extra.get("route_on_fail"):
    for r in extra.get("routing", []):
      os.makedirs(run.p("revise"), exist_ok=True)
      with open(run.p("revise", r["stage"] + ".jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"from": "%s r%d" % (a.stage, rnd), "note": r["note"], "utc": ltv.utc()}) + "\n")
  print("%s r%d %s %s" % (a.stage.upper(), rnd, verdict, short(checks)))
  for x in f:
    print("  -", x.splitlines()[0])
  for r in extra.get("routing", []):
    print(f"  -> REVISE {r['stage']}: {r['note'][:140]}")
  return 0 if verdict == "PASS" else 3


def cmd_next(a):
  run = ltv.Run(a.run)
  act = next_action(run)
  if getattr(a, "json", False):
    print(json.dumps(act))
  else:
    describe(run, act)
  return {"done": 0, "blocked": 4}.get(act["action"], 0)


def describe(run, act):
  if act["action"] == "done":
    print("NEXT done")
  elif act["action"] == "blocked":
    print(f"NEXT blocked at {act['stage']}: {act['reason']}")
  elif act["action"] == "mech":
    print(f"NEXT run: python3 {REPO}/workflow/driver.py run --run {run.path} --stage {act['stage']}")
  else:
    print("NEXT agent role %s for stage %s round %d:" % (act["role"], act["stage"], act["round"]))
    print(f"  1. python3 {REPO}/workflow/driver.py prepare --run {run.path} --stage {act['stage']}")
    print("  2. give a fresh agent the printed TASK.md; it writes into <workspace>/out/")
    print(
        "  3. python3 %s/workflow/driver.py submit --run %s --stage %s --tool-log <agent tool log>"
        % (REPO, run.path, act["stage"])
    )
    for n in act["revise_notes"]:
      print("  revise:", n.splitlines()[0][:150])


def cmd_ready(a):
  run = ltv.Run(a.run)
  print(json.dumps(ready_actions(run)))
  return 0


def cmd_pin_missing(a):
  """Pin the files a scope round listed in `missing_sources` into the run, by the run's commits (repo paths: blob sha
  from git; `hub:<repo>/<file>`: the hub file at its current revision, recorded with its sha256), then mark scope for a
  new round. Mechanical: no agent chooses what to read; scope only says what the inventory missed."""
  import urllib.request  # pylint: disable=import-outside-toplevel

  run = ltv.Run(a.run)
  # the gate passes the hand-in it is checking (a first round has no record yet); the CLI uses the last recorded round
  scope_json, rnd = getattr(a, "scope_json", None), getattr(a, "round", None)
  if not scope_json:
    recs = [r for r in run.records("scope")]
    if not recs:
      die("no scope round yet")
    rnd = recs[-1]["round"]
    scope_json = run.p("stages", "scope", "r%d" % rnd, "out", "SCOPE.json")
  sc = ltv.read_json(scope_json)
  miss = sc.get("missing_sources", [])
  by_side = {s["side"]: s for s in run.cfg["sources"]}
  added = []
  for m in miss:
    m = str(m).strip()
    if m.startswith("hub:"):
      path = m[4:]
      url = (
          f"https://huggingface.co/{path.replace('/config.json', '/raw/main/config.json', 1)}"
          if path.endswith("config.json")
          else f"https://huggingface.co/{path}"
      )
      try:
        with urllib.request.urlopen(url, timeout=120) as r:
          data = r.read()
      except Exception as e:  # pylint: disable=broad-except
        print(f"SKIP {m}: {e}")
        continue
      dst = run.p("sources", "hub", path)
      os.makedirs(os.path.dirname(dst), exist_ok=True)
      if os.path.exists(dst):
        os.chmod(dst, 0o644)
      with open(dst, "wb") as fh:
        fh.write(data)
      os.chmod(dst, 0o444)
      ent = {
          "side": "hub",
          "repo": "huggingface.co",
          "commit": "main",
          "path": path,
          "blob": ltv.git_blob_sha(dst),
          "sha256": ltv.sha256_file(dst),
          "fetched": ltv.utc(),
      }
    else:
      side = (
          "hf"
          if m.startswith("src/transformers/")
          else "mt"
          if m.startswith("src/maxtext/") or m.startswith("tests/")
          else None
      )
      if side is None or side not in by_side:
        print(f"SKIP {m}: unknown side")
        continue
      tmpl = by_side[side]
      ent = {"side": side, "repo": tmpl["repo"], "commit": tmpl["commit"], "path": m, "blob": None}
      data = None
      cache_repo = os.path.join(source_cache_dir(), tmpl["repo"].replace("/", "__") + "@" + tmpl["commit"][:12])
      candidates = [os.path.join(cache_repo, m)]
      if side == "mt":
        mroot = run.cfg.get("host", {}).get("maxtext_root") or os.environ.get("LTV_MAXTEXT_ROOT")
        if mroot:
          candidates.append(os.path.join(mroot, m))
      for cand in candidates:
        if os.path.isfile(cand):
          with open(cand, "rb") as cf:
            data = cf.read()
          break
      if data is None:
        url = f"https://raw.githubusercontent.com/{tmpl['repo']}/{tmpl['commit']}/{m}"
        try:
          with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        except Exception as e:  # pylint: disable=broad-except
          print(f"SKIP {m}: {e}")
          continue
      dst = run.p("sources", side, m)
      os.makedirs(os.path.dirname(dst), exist_ok=True)
      if os.path.exists(dst):
        os.chmod(dst, 0o644)
      with open(dst, "wb") as fh:
        fh.write(data)
      os.chmod(dst, 0o444)
      ent["blob"] = ltv.git_blob_sha(dst)
    if not any(s["side"] == ent["side"] and s["path"] == ent["path"] for s in run.cfg["sources"]):
      run.cfg["sources"].append(ent)
      added.append(f"{ent['side']}:{ent['path']}")
  run.cfg.setdefault("operator_notes", []).append(f"{ltv.utc()} pin-missing after scope r{rnd or 0}: {', '.join(added)}")
  ltv.write_json(run.p("run.json"), run.cfg)
  print(f"PINNED {len(added)}: {', '.join(added)}")
  return 0


def cmd_status(a):
  run = ltv.Run(a.run)
  print(f"RUN {run.path} ({run.cfg.get('model')})")
  for s in ORDER:
    r = run.last(s)
    app = applicable(run, s)
    state = "n/a" if not app else ("current" if current(run, s) else ("stale" if r else "-"))
    print("  %-12s %-8s %s" % (s, state, "" if r is None else "r%d %s" % (r["round"], r["verdict"])))
  describe(run, next_action(run))


def cmd_auto(a):
  run = ltv.Run(a.run)
  while True:
    act = next_action(run)
    if act["action"] != "mech":
      describe(run, act)
      return {"done": 0, "blocked": 4}.get(act["action"], 0)
    a.stage = act["stage"]
    rc = cmd_run(a)
    run = ltv.Run(a.run)
    if rc != 0:
      return rc


# ================================================================================================ replay
def expected_view(run, trace, final):
  """What `make check` compares: the stage/round/verdict sequence and the frozen sha256."""
  got = {"trace": trace, "final": final}
  fz = out_dir(run, "freeze")
  if fz:
    got["frozen"] = {k: v["sha256"] for k, v in ltv.read_json(os.path.join(fz, "FROZEN.json")).items()}
  return got


def cmd_replay(a):
  ex = os.path.abspath(a.example)
  ns = argparse.Namespace(
      config=os.path.join(ex, "run_config.json"),
      run_dir=a.run_dir,
      lean=a.lean,
      build_lock=a.build_lock,
      stage_notes=None,
      forbid=None,
      stop_after=None,
      skip_stages=None,
  )
  cmd_init(ns)
  run_path = os.path.abspath(a.run_dir)
  trace = []
  for _ in range(60):
    run = ltv.Run(run_path)
    act = next_action(run)
    if act["action"] in ("done", "blocked"):
      break
    s = act["stage"]
    if act["action"] == "mech":
      rc = cmd_run(argparse.Namespace(run=run_path, stage=s))
    else:
      info = cmd_prepare(argparse.Namespace(run=run_path, stage=s, json=False), quiet=True)
      fx = os.path.join(ex, "fixtures", s, "r%d" % info["round"])
      if not os.path.isdir(fx):
        die("no fixture for %s round %d" % (s, info["round"]))
      shutil.rmtree(os.path.join(info["workspace"], "out"))
      shutil.copytree(os.path.join(fx, "out"), os.path.join(info["workspace"], "out"))
      tl = None
      if os.path.exists(os.path.join(fx, "TOOL_LOG.jsonl")):
        tl = os.path.join(tempfile.mkdtemp(prefix="ltv_tl_"), "TOOL_LOG.jsonl")
        text = _read_text(os.path.join(fx, "TOOL_LOG.jsonl"))
        text = text.replace("${WS}", info["workspace"]).replace("${RUN}", run_path).replace("${REPO}", REPO)
        with open(tl, "w", encoding="utf-8") as f:
          f.write(text)
      rc = cmd_submit(argparse.Namespace(run=run_path, stage=s, tool_log=tl, actor="replay:" + act["role"]))
    run = ltv.Run(run_path)
    r = run.last(s)
    trace.append([s, r["round"], r["verdict"]])
  run = ltv.Run(run_path)
  final = next_action(run)
  print("END", final["action"], "after", len(trace), "steps")
  exp_path = os.path.join(ex, "EXPECTED.json")
  got = expected_view(run, trace, final["action"])
  if a.write_expected:
    ltv.write_json(exp_path, got)
    print("EXPECTED written", exp_path)
  elif os.path.exists(exp_path):
    exp = ltv.read_json(exp_path)
    bad = [k for k in exp if exp[k] != got.get(k)]
    if bad:
      for k in bad:
        print(f"MISMATCH {k}:\n  expected {exp[k]}\n  got      {got.get(k)}")
      print("CHECK FAIL", run_path)
      return 1
    print("CHECK PASS", run_path)
  return 0 if final["action"] == "done" else 1


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  p = sub.add_parser("init")
  p.add_argument("--config", required=True)
  p.add_argument("--run-dir", required=True)
  p.add_argument(
      "--stage-notes",
      help="JSON {stage or '*': text} added to every TASK.md of that stage (scope " "restriction, host notes)",
  )
  p.add_argument("--stop-after", help="last stage to run (e.g. triage when no ML environment is available)")
  p.add_argument("--skip-stages", help="comma-separated stages to skip")
  p.add_argument(
      "--forbid",
      help="JSON {paths: [...], patterns: [...]}: nothing any role reads, lists or searches "
      "may touch these (e.g. earlier results, for a blind reproduction)",
  )
  p.add_argument("--lean")
  p.add_argument("--build-lock")
  for name in ("status", "next", "auto", "ready"):
    p = sub.add_parser(name)
    p.add_argument("--run", required=True)
    p.add_argument("--json", action="store_true")
  for name in ("prepare", "selfcheck", "run"):
    p = sub.add_parser(name)
    p.add_argument("--run", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--json", action="store_true")
  p = sub.add_parser("submit")
  p.add_argument("--run", required=True)
  p.add_argument("--stage", required=True)
  p.add_argument("--tool-log")
  p.add_argument("--actor")
  p = sub.add_parser("pin-missing")
  p.add_argument("--run", required=True)
  p = sub.add_parser("replay")
  p.add_argument("--example", required=True)
  p.add_argument("--run-dir", required=True)
  p.add_argument("--lean")
  p.add_argument("--build-lock")
  p.add_argument("--write-expected", action="store_true")
  a = ap.parse_args()
  fn = {
      "init": cmd_init,
      "status": cmd_status,
      "next": cmd_next,
      "auto": cmd_auto,
      "ready": cmd_ready,
      "prepare": cmd_prepare,
      "selfcheck": cmd_selfcheck,
      "run": cmd_run,
      "submit": cmd_submit,
      "replay": cmd_replay,
      "pin-missing": cmd_pin_missing,
  }[a.cmd]
  rc = fn(a)
  sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == "__main__":
  main()
