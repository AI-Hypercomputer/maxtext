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
# pylint: disable=cell-var-from-loop,consider-using-f-string,missing-function-docstring,redefined-outer-name,superfluous-parens,unnecessary-lambda-assignment,unused-variable

"""Broken copies: mutate a frozen Lean model and check that the equivalence statement rejects every live copy.

Operators (applied to one occurrence at a time, only inside `def`/`abbrev` bodies, never in comments, strings or
theorems). NATOP, VARSWAP and PRIMSWAP follow the exploratory operators of the broken-copy evaluation (bc_eval
xgen); the rest are the rule-based classes plus the translation pitfalls:

  NATOP      swap among the integer operators  *  /  %          (index arithmetic: GQA tile vs repeat_interleave,
                                                                 qkv split order, scan index, RoPE layout)
  VARSWAP    one occurrence of a bound name -> another bound name of the same def (same-type swaps survive typing)
  PRIMSWAP   one primitive field access P.f -> P.g               (activation variant, dtype cast vs none)
  ARITH      +  ->  *   and   -  ->  +
  CONST      numeral n -> n + 1 (and 1 -> 0)                     (position ids, offsets)
  REL        <  <->  ≤ ,  =  ->  ≠   inside conditions          (masks, segmentation)
  BOOL       true <-> false                                      (flags passed to library calls)
  TRANSPOSE  fun a b => X b a   ->   fun a b => X a b            (forgot the transpose)
  ONEPLUS    1 + e  ->  e                                         ((1 + w) norm scale)
  FIELDSWAP  W.f -> W.g for two fields of the same structure     (gate/up swap, q/k swap)
  CASTDROP   P.<cast> e -> e for a rounding / cast primitive      (one-sided rounding, e.g. in a converter)

A copy is STILLBORN if it does not compile, EQUIVALENT if the sample check cannot tell it from the original
(`Samples.agree_<unit>`), LIVE otherwise. A live copy is CAUGHT if it no longer agrees with the other side, i.e.
the statement is false for it. Catch rate = caught / live; it ranks statement strength (bc_eval: rank correlation
0.95 with independent bugs), while the premise audit checks that the statement does not assume differences away.
"""

import argparse
import hashlib
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import ltv  # noqa: E402

KEYWORDS = set(
    """def abbrev theorem fun let in if then else match with do for return where structure namespace end
open by have show from at Nat Int Prop Type true false List Option some none decide Fin Float""".split()
)
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_'!?]*")


def mask_comments(src):
  """Blank out comments, docstrings and string literals (same length, newlines kept)."""
  out = list(src)
  i, n = 0, len(src)
  while i < n:
    if src.startswith("--", i):
      j = src.find("\n", i)
      j = n if j < 0 else j
      for k in range(i, j):
        out[k] = " "
      i = j
    elif src.startswith("/-", i):
      d, j = 1, i + 2
      while j < n and d:
        if src.startswith("/-", j):
          d, j = d + 1, j + 2
        elif src.startswith("-/", j):
          d, j = d - 1, j + 2
        else:
          j += 1
      for k in range(i, j):
        if out[k] != "\n":
          out[k] = " "
      i = j
    elif src[i] == '"':
      j = i + 1
      while j < n and src[j] != '"':
        j += 2 if src[j] == "\\" else 1
      for k in range(i + 1, min(j, n)):
        out[k] = " "
      i = j + 1
    else:
      i += 1
  return "".join(out)


def decls(m):
  """(name, sig_start, body_start, end) for top-level def/abbrev (theorems are never mutated)."""
  starts = [x.start() for x in re.finditer(r"(?m)^(?:def|abbrev)\s", m)]
  ends = [x.start() for x in re.finditer(r"(?m)^\S", m)]
  res = []
  for s in starts:
    e = next((x for x in ends if x > s), len(m))
    seg = m[s:e]
    depth, k, body = 0, 0, None
    while k < len(seg) - 1:
      c = seg[k]
      if c in "([{⟨":
        depth += 1
      elif c in ")]}⟩":
        depth -= 1
      elif seg.startswith(":=", k) and depth == 0:
        body = k + 2
        break
      k += 1
    name = IDENT.match(seg, len(re.match(r"(?:def|abbrev)\s+", seg).group(0))).group(0)
    if body is not None:
      res.append((name, s, s + body, e))
  return res


def binder_names(sig, body):
  names = set()
  for grp in re.findall(r"[({⦃]\s*([A-Za-z_][\w' ]*?)\s*:", sig):
    names.update(grp.split())
  names.update(re.findall(r"\blet\s+([A-Za-z_][\w']*)", body))
  for grp in re.findall(r"\bfun\s+(?:\{[^}]*\}\s*|\[[^\]]*\]\s*)*([A-Za-z_][\w' ]*?)\s*=>", body):
    names.update(grp.split())
  return {x for x in names if x not in KEYWORDS and x not in ("_", "P")}


def field_types(interface_text):
  """field name -> type text, for every structure in the interface (used to keep swaps well-typed)."""
  m = mask_comments(interface_text)
  types = {}
  for blk in re.finditer(r"(?ms)^structure\s+(\w+).*?where\n(.*?)(?=^\S)", m + "\nEND"):
    fields = re.findall(r"(?m)^\s+([A-Za-z_][\w']*)\s*:\s*(.+?)\s*$", blk.group(2))
    for name, ty in fields:
      types[name] = " ".join(ty.split())
    if blk.group(1) == "Prims":
      types["__prims__"] = [n for n, _ in fields]
  return types


def candidates(src, types=None):
  types = types or {}
  same = lambda a, b: (a not in types and b not in types) or types.get(a) == types.get(b)  # noqa: E731
  m = mask_comments(src)
  prims = sorted(set(re.findall(r"\bP\.([A-Za-z_][\w']*)", m)) | set(types.get("__prims__", [])))
  fields = {}
  for obj, fld in re.findall(r"\b([A-Z])\.([A-Za-z_][\w']*)\b", m):
    if obj != "P":
      fields.setdefault(obj, set()).add(fld)
  out = []
  line_of = lambda off: src.count("\n", 0, off) + 1  # noqa: E731
  for name, s, b, e in decls(m):
    sig, body = m[s:b], m[b:e]
    names = sorted(binder_names(sig, body))

    def add(op, off, end, orig, rep):
      out.append((op, name, off, end, orig, rep, line_of(off)))

    for x in re.finditer(r"(?<![*/%<>=:\-|])([*/%])(?![*/%=>|])", body):
      off = b + x.start(1)
      if m[off - 1 : off + 2].strip() in ("/-", "-/"):
        continue
      for r in "*/%":
        if r != x.group(1):
          add("NATOP", off, off + 1, x.group(1), r)
    for x in re.finditer(r"(?<=\s)\+(?=\s)", body):
      add("ARITH", b + x.start(), b + x.end(), "+", "*")
    for x in re.finditer(r"(?<=\s)-(?=\s)", body):
      add("ARITH", b + x.start(), b + x.end(), "-", "+")
    for x in re.finditer(r"(?<![\w.])(\d+)(?![\w.])", body):
      v = int(x.group(1))
      add("CONST", b + x.start(), b + x.end(), x.group(1), str(v + 1))
      if v == 1:
        add("CONST", b + x.start(), b + x.end(), "1", "0")
    for x in re.finditer(r"(?<=\s)(<|≤)(?=\s)", body):
      add("REL", b + x.start(), b + x.end(), x.group(1), "≤" if x.group(1) == "<" else "<")
    for x in re.finditer(r"\b(true|false)\b", body):
      add("BOOL", b + x.start(), b + x.end(), x.group(1), "false" if x.group(1) == "true" else "true")
    for x in re.finditer(r"fun\s+(\w+)\s+(\w+)\s*=>\s*([\w.]+)\s+(\w+)\s+(\w+)", body):
      a1, a2, f, u, v = x.groups()
      if u == a2 and v == a1:
        off = b + x.start(4)
        add("TRANSPOSE", off, b + x.end(5), f"{u} {v}", f"{a1} {a2}")
    for x in re.finditer(r"\b1\s*\+\s*", body):
      add("ONEPLUS", b + x.start(), b + x.end(), x.group(0), "")
    for x in IDENT.finditer(body):
      tok = x.group(0)
      off = b + x.start()
      if m[off - 1] == "." or m[off - 1].isalnum() or tok not in names:
        continue
      nxt = m[b + x.end() : b + x.end() + 3]
      if nxt.lstrip().startswith(":") and not nxt.lstrip().startswith(":="):
        continue
      if re.search(r"(fun|let)\s*$", m[max(b, off - 5) : off]):
        continue
      for r in names:
        if r != tok:
          add("VARSWAP", off, off + len(tok), tok, r)
    for x in re.finditer(r"\bP\.((?:round|cast|to[A-Z]|quant|lowp|fp8)\w*)\s+", body):
      add("CASTDROP", b + x.start(), b + x.end(), x.group(0), "")
    for x in re.finditer(r"\bP\.([A-Za-z_][\w']*)", body):
      off = b + x.start(1)
      for r in prims:
        if r != x.group(1) and same(r, x.group(1)):
          add("PRIMSWAP", off, off + len(x.group(1)), x.group(1), r)
    for x in re.finditer(r"\b([A-Z])\.([A-Za-z_][\w']*)\b", body):
      obj, fld = x.groups()
      if obj == "P":
        continue
      off = b + x.start(2)
      for r in sorted(fields.get(obj, ())):
        if r != fld and same(r, fld):
          add("FIELDSWAP", off, off + len(fld), fld, r)
  return out


def select(src, cands, per_op_cap, max_mutants, seed=0):
  seen, uniq = set(), []
  for c in cands:
    t = src[: c[2]] + c[5] + src[c[3] :]
    h = hashlib.sha256(t.encode()).hexdigest()
    if h in seen or t == src:
      continue
    seen.add(h)
    uniq.append((c, t, h))
  key = lambda u: hashlib.sha256(("%d|%s|%d|%s" % (seed, u[0][0], u[0][2], u[0][5])).encode()).hexdigest()  # noqa
  per = {}
  for u in sorted(uniq, key=key):
    per.setdefault(u[0][0], []).append(u)
  picked = []
  for op in sorted(per):
    picked += per[op][:per_op_cap]
  return sorted(picked, key=key)[:max_mutants], len(uniq)


def rename_module(text, old, new, renames):
  """Copy of a module under another namespace (for evaluating original and mutant side by side)."""
  t = re.sub(rf"\bnamespace {old}\b", f"namespace {new}", text)
  t = re.sub(rf"\bend {old}\b", f"end {new}", t)
  for a, b in renames:
    t = re.sub(rf"\bimport Run\.{a}\b", f"import Run.{b}", t)
    t = re.sub(rf"(?<![\w.]){a}\.", f"{b}.", t)
  return t


def evaluate_side(run, base_root, side, model_text, mod_texts, units, holding, max_per_op, max_total, log, types=None):
  """Mutate module `side` (HF, MT or MTFixed); return per-copy outcomes."""
  host = run.cfg["host"]
  cands = candidates(model_text, types)
  picked, n_unique = select(model_text, cands, max_per_op, max_total)
  results = []
  for i, (c, mutant, h) in enumerate(picked, 1):
    mid = "%s-%03d" % (side, i)
    root = os.path.join(os.path.dirname(base_root), "mut", mid)
    if os.path.exists(root):
      shutil.rmtree(root)
    os.makedirs(os.path.join(root, "Run"))
    rebuilt = [side]
    with open(os.path.join(root, "Run", side + ".lean"), "w", encoding="utf-8") as f:
      f.write(mutant)
    if side == "MT" and "MTFixed" in mod_texts:
      shutil.copy(os.path.join(base_root, "Run", "MTFixed.lean"), os.path.join(root, "Run", "MTFixed.lean"))
      rebuilt.append("MTFixed")
    # Lean maps the top-level package `Run` to one search-path entry, so the mutant's build directory gets links
    # to every unchanged olean of the base build, and the rebuilt modules are compiled into it.
    base_build = os.path.join(base_root, "build")
    for dp, _, fns in os.walk(base_build):
      for fn in fns:
        rel = os.path.relpath(os.path.join(dp, fn), base_build)
        if rel.split(".")[0].replace(os.sep, ".") in ["Run." + r for r in rebuilt]:
          continue
        dst = os.path.join(root, "build", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(os.path.join(dp, fn), dst)
    checks = []
    for u in units:
      orig_c = holding[u]["orig"]
      mut_c = holding[u]["mut"][side]
      other = holding[u]["other"][side]
      checks.append(
          '#eval IO.println s!"MUT\\t%s\\t{Samples.agree_%s (%s) (%s)}\\t{Samples.agree_%s (%s) (%s)}"'
          % (u, u, orig_c[side], mut_c, u, mut_c, other)
      )
    imports = sorted(set(["Run.Samples"] + ["Run." + m for m in holding["_imports"][side]]))
    with open(os.path.join(root, "Run", "Check.lean"), "w", encoding="utf-8") as f:
      f.write("".join(f"import {m}\n" for m in imports) + "\n".join(checks) + "\n")
    status, outcome = "OK", {}
    for mod in rebuilt + ["Check"]:
      rc, out = ltv.lean_compile(root, "Run." + mod, host, olean=(mod != "Check"))
      if rc != 0:
        status = "STILLBORN"
        break
      if mod == "Check":
        for line in out.splitlines():
          if line.startswith("MUT\t"):
            _, u, same_as_orig, agrees_other = line.split("\t")
            outcome[u] = (same_as_orig == "true", agrees_other == "true")
    live = status == "OK" and any(not v[0] for v in outcome.values())
    caught = live and any((not v[0]) and (not v[1]) for v in outcome.values())
    results.append(
        {
            "id": mid,
            "op": c[0],
            "def": c[1],
            "line": c[6],
            "original": c[4],
            "replacement": c[5],
            "status": status if status != "OK" else ("LIVE" if live else "EQUIVALENT"),
            "caught": bool(caught),
        }
    )
    with open(log, "a", encoding="utf-8") as f:
      f.write(
          "%s %s %s:%d %r -> %r : %s%s\n"
          % (mid, c[0], c[1], c[6], c[4], c[5], results[-1]["status"], " caught" if caught else "")
      )
    shutil.rmtree(root, ignore_errors=True)
  return results, n_unique


def summarize(results):
  live = [r for r in results if r["status"] == "LIVE"]
  caught = [r for r in live if r["caught"]]
  by_op = {}
  for r in live:
    d = by_op.setdefault(r["op"], {"live": 0, "caught": 0})
    d["live"] += 1
    d["caught"] += int(r["caught"])
  return {
      "copies": len(results),
      "stillborn": sum(r["status"] == "STILLBORN" for r in results),
      "equivalent": sum(r["status"] == "EQUIVALENT" for r in results),
      "live": len(live),
      "caught": len(caught),
      "catch_rate": (len(caught) / len(live)) if live else None,
      "by_operator": by_op,
      "not_caught": [
          "%s %s:%d %r -> %r" % (r["op"], r["def"], r["line"], r["original"], r["replacement"])
          for r in live
          if not r["caught"]
      ],
  }


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("model")
  ap.add_argument("--list", action="store_true", help="list candidate copies only")
  ap.add_argument("--interface", help="Interface.lean, to keep primitive / field swaps well-typed")
  a = ap.parse_args()
  with open(a.model, encoding="utf-8") as f:
    src = f.read()
  if a.interface:
    with open(a.interface, encoding="utf-8") as f:
      types = field_types(f.read())
  else:
    types = None
  picked, n = select(src, candidates(src, types), 1000, 100000)
  cnt = {}
  for c, _, _ in picked:
    cnt[c[0]] = cnt.get(c[0], 0) + 1
  print("candidates", n, cnt)
  if a.list:
    for c, _, _ in picked:
      print("%-9s %-14s line %-4d %r -> %r" % (c[0], c[1], c[6], c[4], c[5]))
