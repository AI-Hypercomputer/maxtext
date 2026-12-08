#!/usr/bin/env python3
"""Replay: run the frozen Lean models as executables beside the real code and compare, probe by probe.

The Lean models are written over `SemiringOps α`, so they evaluate at `Float`. A model-specific adapter
(`replay_adapter.py`; see the role prompt workflow/roles/replay.md) says how to generate inputs, how to state them in
Lean, which probes (final outputs and intermediate states) to compare, and how to run the real code.

Two scalar choices (adapter attribute `SCALAR`): "Float" (default; models written over the operations only) or
"Rat" (exact rationals from `Verify/ReplayCore.lean`: Float64 primitives converted back exactly, casts as exact
round-to-nearest-even; probe expressions then have type `Rat` and are printed through `Replay.toFloat`).

Inputs are generated only after the models are frozen: the seed is derived from the sha256 of FROZEN.json, so
inputs cannot be chosen with the models in view.

  replay.py --run RUN --adapter ADAPTER.py --out DIR [--sides HF,MT] [--real-recorded FILE] [--record FILE]

Real outputs come from running the adapter in the ML environment (`<python> ADAPTER.py real --data D --out R`,
host settings `replay_python` and `replay_pythonpath` in run.json, or env LTV_REPLAY_PYTHON /
LTV_REPLAY_PYTHONPATH), or from a recorded file for offline checks (`--real-recorded`; the record says so).

Output: DIR/REPLAY.json with, per side: compared values n, disagreements beyond the tolerance, max abs
difference, and the one-sided 95% upper bound on the disagreement rate (Clopper-Pearson).
"""
import argparse
import importlib.util
import json
import math
import os
import random
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
sys.path.insert(0, HERE)  # adapters may import tools/kernel_replay.py (kernel paths in interpret mode)
import ltv  # noqa: E402

LEAN_HELPERS = r"""
namespace ReplayIO
/-- Print a probe of shape (a, b) as lines `R <tag> <sample> <i> <j> <bits>` (exact Float transfer). -/
def dump2 (tag : String) (k a b : Nat) (f : Nat → Nat → Float) : IO Unit := do
  for i in [0:a] do
    for j in [0:b] do
      IO.println s!"R\t{tag}\t{k}\t{i}\t{j}\t{(f i j).toBits}"
/-- Read entry `i` of a flat array (0 outside). -/
def at! (xs : Array Float) (i : Nat) : Float := xs.getD i 0.0
end ReplayIO
"""


def bits(x):
  return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def unbits(b):
  return struct.unpack("<d", struct.pack("<Q", int(b)))[0]


def lean_array(name, values):
  """Lean definition of a flat Float array with exact values (`Float.ofBits`)."""
  body = ", ".join(f"Float.ofBits {bits(v)}" for v in values)
  return f"def {name} : Array Float := #[{body}]\n"


def lean_array_rat(name, values):
  """Lean definition of a flat Rat array holding exactly the given float64 values."""
  body = ", ".join(f"Replay.ofFloat (Float.ofBits {bits(v)})" for v in values)
  return f"def {name} : Array Rat := #[{body}]\n"


def clopper_pearson_upper(d, n, alpha=0.05):
  """One-sided upper confidence bound on a binomial rate after d events in n trials."""
  if n == 0:
    return 1.0
  if d >= n:
    return 1.0

  def cdf(p):
    return sum(
        math.exp(
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + (k * math.log(p) if k else 0.0)
            + ((n - k) * math.log1p(-p) if n - k else 0.0)
        )
        for k in range(d + 1)
    )

  lo, hi = d / n, 1.0
  for _ in range(100):
    mid = (lo + hi) / 2
    if cdf(mid) > alpha:
      lo = mid
    else:
      hi = mid
  return hi


def load_adapter(path):
  spec = importlib.util.spec_from_file_location("replay_adapter", path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def seed_from_freeze(run):
  recs = [r for r in run.records("freeze") if r["verdict"] == "PASS"]
  if not recs:
    raise SystemExit("replay needs a frozen run (no PASS freeze record)")
  frozen = run.p("stages", "freeze", f"r{recs[-1]['round']}", "out", "FROZEN.json")
  return int(ltv.sha256_file(frozen)[:12], 16), ltv.sha256_file(frozen)


def lean_eval(run, root, modules, text, out_log, extra_imports=()):
  """Evaluate Lean replay probes and parse dumped Float values."""
  path = os.path.join(root, "Run", "Replay.lean")
  with open(path, "w", encoding="utf-8") as f:
    f.write(
        "".join(f"import {m}\n" for m in extra_imports)
        + "".join(f"import Run.{m}\n" for m in modules)
        + LEAN_HELPERS
        + text
    )
  rc, out = ltv.lean_compile(root, "Run.Replay", run.cfg["host"], olean=False, timeout=3600)
  with open(out_log, "w", encoding="utf-8") as f:
    f.write(out)
  if rc != 0:
    raise SystemExit("Lean replay failed:\n" + "\n".join(out.splitlines()[:30]))
  vals = {}
  for line in out.splitlines():
    if line.startswith("R\t"):
      _, tag, k, i, j, b = line.split("\t")
      vals.setdefault(tag, {}).setdefault(k, {})[(int(i), int(j))] = unbits(b)
  return vals


def compare(probes, lean_vals, real_vals, tol_abs, tol_rel):
  """Compare Lean probe outputs against real Python/JAX/PyTorch outputs."""
  sides = {}
  details = {}
  for pr in probes:
    s = sides.setdefault(pr["side"], {"n": 0, "disagreements": 0, "max_abs": 0.0, "probes": []})
    s["probes"].append(pr["name"])
    worst = 0.0
    for k, mat in sorted(lean_vals.get(pr["name"], {}).items()):
      real = real_vals[pr["name"]][str(k)]
      for (i, j), lv in mat.items():
        rv = real[i][j]
        d = abs(lv - rv)
        s["n"] += 1
        worst = max(worst, d)
        if not d <= tol_abs + tol_rel * abs(rv):
          s["disagreements"] += 1
    s["max_abs"] = max(s["max_abs"], worst)
    details[pr["name"]] = {"max_abs": worst}
  for s in sides.values():
    s["tolerance"] = tol_abs
    s["upper_bound_95"] = clopper_pearson_upper(s["disagreements"], s["n"])
  return sides, details


def run_real(adapter_path, data_path, out_path, python, pythonpath):
  """Execute the replay adapter in the ML Python environment."""
  env = dict(os.environ)  # LTV_REPLAY_FIX_PATCH (set by the driver for the fixed model) passes through
  if pythonpath:
    env["PYTHONPATH"] = pythonpath + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
  env["PYTHONPATH"] = (env["PYTHONPATH"] + ":" if env.get("PYTHONPATH") else "") + HERE  # tools/kernel_replay.py
  env.setdefault("JAX_PLATFORMS", "cpu")
  p = subprocess.run(
      [python, adapter_path, "real", "--data", data_path, "--out", out_path],
      env=env,
      capture_output=True,
      text=True,
      timeout=3600,
      cwd=os.path.dirname(os.path.abspath(out_path)),
      check=False,
  )
  if p.returncode != 0:
    raise SystemExit("real-code run failed:\n" + (p.stdout + p.stderr)[-3000:])


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--adapter", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--lean-root", required=True, help="a built Lean root containing the frozen modules")
  ap.add_argument("--modules", default="HF,MT")
  ap.add_argument("--probe-modules", default=None, help="compare only probes of these modules (default: --modules)")
  ap.add_argument("--real-recorded")
  ap.add_argument("--record", help="also write the real outputs here (to replay offline later)")
  a = ap.parse_args(argv)
  run = ltv.Run(a.run)
  ad = load_adapter(a.adapter)
  os.makedirs(a.out, exist_ok=True)
  seed, frozen_sha = seed_from_freeze(run)
  rng = random.Random(seed)
  data = ad.generate(rng)
  data_path = os.path.join(a.out, "data.json")
  with open(data_path, "w", encoding="utf-8") as f:
    json.dump(data, f)
  modules = [m for m in a.modules.split(",") if m]
  wanted = a.probe_modules.split(",") if a.probe_modules else modules
  probes = [p for p in ad.probes() if p["module"] in modules and p["module"] in wanted]
  modules = [m for m in modules if m != "MTFixedAliases"] + (["MTFixedAliases"] if "MTFixedAliases" in modules else [])
  scalar = getattr(ad, "SCALAR", "Float")
  extra = []
  if scalar == "Rat":
    # exact rationals: compile the replay core (CRing Rat, exact conversions and roundings, tables) into the root
    core = os.path.join(os.path.dirname(HERE), "skill", "templates", "lean", "Verify")
    for fn in ("Prims.lean", "ReplayCore.lean"):
      dst = os.path.join(a.lean_root, "Verify", fn)
      if not os.path.exists(dst):
        with open(os.path.join(core, fn), encoding="utf-8") as src, open(dst, "w", encoding="utf-8") as out:
          out.write(src.read())
    for mod in ("Verify.Prims", "Verify.ReplayCore"):
      rc, o = ltv.lean_compile(a.lean_root, mod, run.cfg["host"])
      if rc != 0:
        raise SystemExit("replay core does not compile:\n" + "\n".join(o.splitlines()[:20]))
    extra = ["Verify.ReplayCore"]
  text = ad.lean_prelude() + ad.lean_data(data, lean_array_rat if scalar == "Rat" else lean_array)
  wrap = "Replay.toFloat (%s)" if scalar == "Rat" else "%s"
  for pr in probes:
    for k in range(data["n_samples"]):
      expr = wrap % pr["lean"].replace("{k}", str(k))
      text += f'#eval ReplayIO.dump2 "{pr["name"]}" {k} {pr["shape"][0]} {pr["shape"][1]} (fun i j => {expr})\n'
  lean_vals = lean_eval(run, a.lean_root, modules, text, os.path.join(a.out, "lean_eval.log"), extra)
  real_path = os.path.join(a.out, "real.json")
  source = "recorded"
  if a.real_recorded:
    with open(a.real_recorded, encoding="utf-8") as f:
      rec = json.load(f)
    if rec.get("seed") != seed:
      raise SystemExit(f"recorded real outputs are for seed {rec.get('seed')}, this run needs {seed}")
    real = rec["outputs"]
  else:
    host = run.cfg.get("host", {})
    python = os.environ.get("LTV_REPLAY_PYTHON") or host.get("replay_python") or sys.executable
    pythonpath = os.environ.get("LTV_REPLAY_PYTHONPATH") or host.get("replay_pythonpath", "")
    run_real(a.adapter, data_path, real_path, python, pythonpath)
    with open(real_path, encoding="utf-8") as f:
      real = json.load(f)
    source = "live"
    if a.record:
      with open(a.record, "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "frozen_sha256": frozen_sha, "outputs": real}, f)
  missing = [p["name"] for p in probes if p["name"] not in real]
  if missing:
    raise SystemExit(f"real outputs missing probes {missing}")
  sides, details = compare(probes, lean_vals, real, ad.TOL_ABS, ad.TOL_REL)
  report = {
      "seed": seed,
      "frozen_sha256": frozen_sha,
      "real_outputs": source,
      "n_samples": data["n_samples"],
      "scalar": scalar,
      "tolerance": {"abs": ad.TOL_ABS, "rel": ad.TOL_REL},
      "sides": sides,
      "probes": details,
  }
  ltv.write_json(os.path.join(a.out, "REPLAY.json"), report)
  for side, s in sorted(sides.items()):
    print(
        f"REPLAY {side:<8} n {s['n']} disagreements {s['disagreements']}"
        f" max_abs {s['max_abs']:.3g} upper95 {s['upper_bound_95']:.3g} ({source})"
    )
  return report


if __name__ == "__main__":
  main()
