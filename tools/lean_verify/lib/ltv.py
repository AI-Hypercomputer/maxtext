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
# pylint: disable=consider-using-f-string,missing-function-docstring,unsubscriptable-object

"""Shared helpers: hashing, records, run directories, Lean builds. Standard library only (Python >= 3.9)."""

import contextlib
import datetime
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


# ------------------------------------------------------------------------------------------------- hashing
def sha256_bytes(b):
  return hashlib.sha256(b).hexdigest()


def sha256_file(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def git_blob_sha(path):
  """`git hash-object` of a file, without git: sha1(b"blob <len>\\0" + content)."""
  with open(path, "rb") as f:
    data = f.read()
  return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256_tree(root, exclude=()):
  """Deterministic sha256 over all files under `root` (relative path + content sha)."""
  lines = []
  for dp, dns, fns in os.walk(root):
    dns[:] = sorted(d for d in dns if d not in exclude)
    for fn in sorted(fns):
      p = os.path.join(dp, fn)
      rel = os.path.relpath(p, root)
      if rel in exclude or fn in exclude:
        continue
      lines.append(f"{sha256_file(p)}  {rel}")
  return sha256_bytes("\n".join(lines).encode()), lines


# ------------------------------------------------------------------------------------------------- json
def canon(obj):
  return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def read_json(path):
  with open(path, encoding="utf-8") as f:
    return json.load(f)


def write_json(path, obj):
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  with open(path, "w", encoding="utf-8") as f:
    f.write(canon(obj))


def utc():
  return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


# ------------------------------------------------------------------------------------------------- run dir
class Run:
  """A run directory: run.json (config + host settings), stages/, records/, ws/, lean/, RECORDS.tsv."""

  def __init__(self, path):
    self.path = os.path.abspath(path)
    self.cfg = read_json(os.path.join(self.path, "run.json"))

  def p(self, *parts):
    return os.path.join(self.path, *parts)

  # stage outputs -------------------------------------------------------------------------------
  def stage_dir(self, stage, rnd):
    return self.p("stages", stage, "r%d" % rnd)

  def records(self, stage=None):
    out = []
    led = self.p("RECORDS.tsv")
    if not os.path.exists(led):
      return out
    with open(led, encoding="utf-8") as _lf:
      _lines = _lf.readlines()
    for line in _lines:
      parts = line.rstrip("\n").split("\t")
      if len(parts) < 5 or parts[0] == "utc":
        continue
      rec = read_json(self.p(parts[4]))
      if stage is None or rec["stage"] == stage:
        out.append(rec)
    return out

  def last(self, stage):
    recs = self.records(stage)
    return recs[-1] if recs else None

  def passed(self, stage):
    r = self.last(stage)
    return r is not None and r["verdict"] == "PASS" and not r.get("invalidated")

  def next_round(self, stage):
    recs = self.records(stage)
    return (max(r["round"] for r in recs) + 1) if recs else 1

  def write_record(self, stage, rnd, verdict, inputs, outputs, checks, findings, actor, extra=None):
    rec = {
        "stage": stage,
        "round": rnd,
        "verdict": verdict,
        "actor": actor,
        "utc": utc(),
        "inputs": {
            k: {"path": os.path.relpath(v, self.path), "sha256": sha256_file(v)}
            for k, v in sorted(inputs.items())
            if v and os.path.isfile(v)
        },
        "outputs": {
            k: {"path": os.path.relpath(v, self.path), "sha256": sha256_file(v)}
            for k, v in sorted(outputs.items())
            if v and os.path.isfile(v)
        },
        "checks": checks,
        "findings": findings,
    }
    if extra:
      rec.update(extra)
    rel = os.path.join("records", stage, "r%d.json" % rnd)
    write_json(self.p(rel), rec)
    os.chmod(self.p(rel), 0o444)
    led = self.p("RECORDS.tsv")
    new = not os.path.exists(led)
    with open(led, "a", encoding="utf-8") as f:
      if new:
        f.write("utc\tstage\tround\tverdict\trecord\tsha256\n")
      f.write("%s\t%s\t%d\t%s\t%s\t%s\n" % (rec["utc"], stage, rnd, verdict, rel, sha256_file(self.p(rel))))
    return rec


# ------------------------------------------------------------------------------------------------- Lean
def find_lean(explicit=None):
  for cand in (
      explicit,
      os.environ.get("LEAN"),
      os.path.join(os.environ["LEAN_HOME"], "bin", "lean") if os.environ.get("LEAN_HOME") else None,
      shutil.which("lean"),
  ):
    if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
      return cand
  return None


@contextlib.contextmanager
def build_lock(path):
  """Host-wide lock shared by every Lean build (flock)."""
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  with open(path, "a", encoding="utf-8") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    try:
      yield
    finally:
      fcntl.flock(f, fcntl.LOCK_UN)


def wait_file_nr(limit, timeout=1800):
  """Wait while the system file table (/proc/sys/fs/file-nr) is at or above `limit`."""
  path = "/proc/sys/fs/file-nr"
  if not os.path.exists(path) or not limit:
    return
  t0 = time.time()
  while True:
    with open(path, encoding="utf-8") as f:
      n = int(f.read().split()[0])
    if n < limit:
      return
    if time.time() - t0 > timeout:
      raise RuntimeError("file-nr %d >= %d for %ds" % (n, limit, timeout))
    print("file-nr %d >= %d; waiting" % (n, limit), file=sys.stderr)
    time.sleep(15)


def host_settings(cfg=None):
  h = dict((cfg or {}).get("host", {}))
  h.setdefault(
      "build_lock",
      os.environ.get("LTV_BUILD_LOCK", os.path.join(os.environ.get("TMPDIR", "/tmp"), "ltv-lean-build.lock")),
  )
  h.setdefault("file_nr_max", int(os.environ.get("LTV_FILE_NR_MAX", "600000")))
  h.setdefault("nice", int(os.environ.get("LTV_NICE", "19")))
  h.setdefault("threads", int(os.environ.get("LTV_LEAN_THREADS", "2")))
  h.setdefault("lean", find_lean(os.environ.get("LEAN")))
  for key, env in (
      ("replay_python", "LTV_REPLAY_PYTHON"),
      ("replay_pythonpath", "LTV_REPLAY_PYTHONPATH"),
      ("maxtext_root", "LTV_MAXTEXT_ROOT"),
  ):
    if os.environ.get(env):
      h.setdefault(key, os.environ[env])
  return h


def lean_compile(lean_root, module, host, olean=True, timeout=1800, extra_path=()):
  """Compile one module (single file, `lean -R root -o build/<module>.olean`). Returns (rc, output)."""
  lean = host.get("lean") or find_lean()
  if not lean:
    return 127, "Lean not found: set LEAN=/path/to/bin/lean (Lean 4.35.0) or put lean on PATH"
  src = os.path.join(lean_root, module.replace(".", "/") + ".lean")
  build = os.path.join(lean_root, "build")
  cmd = ["nice", "-n", str(host["nice"]), lean, "-R", lean_root]
  if olean:
    out = os.path.join(build, module.replace(".", "/") + ".olean")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd += ["-o", out]
  cmd.append(src)
  env = dict(os.environ, LEAN_PATH=":".join([build] + list(extra_path)), LEAN_NUM_THREADS=str(host["threads"]))
  with build_lock(host["build_lock"]):
    wait_file_nr(host["file_nr_max"])
    try:
      p = subprocess.run(cmd, cwd=lean_root, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as e:
      # a timeout is a result (e.g. a broken copy that makes `decide` diverge), not a crash of the caller;
      # subprocess.run has already killed the Lean process it started
      out = (e.stdout or b"") + (e.stderr or b"")
      out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
      return 124, f"TIMEOUT after {timeout}s: {' '.join(cmd[-1:])}\n{out[-2000:]}"
  return p.returncode, (p.stdout + p.stderr)


def axioms_in(output):
  """Parse `#print axioms` output lines -> {theorem: [axioms]}."""
  res = {}
  for m in re.finditer(r"'([^']+)' depends on axioms: \[([^\]]*)\]", output):
    res[m.group(1)] = [a.strip() for a in m.group(2).split(",") if a.strip()]
  for m in re.finditer(r"'([^']+)' does not depend on any axioms", output):
    res[m.group(1)] = []
  return res


def copy_into(src, dst):
  os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
  shutil.copy2(src, dst)
