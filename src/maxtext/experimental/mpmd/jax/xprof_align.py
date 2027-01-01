# Copyright 2023–2027 Google LLC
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

"""Every host of a multi-host profile in ONE XProf session, on one clock.

Each host's `jax.profiler.trace` writes `<logdir>/plugins/profile/<its own
timestamp>/<host>.xplane.pb`, and every timeline in it -- TPU devices,
SparseCores, host threads -- counts from that host's own
`profile_start_time` (a stat of the 'Task Environment' plane; the device
lines carry timestamp_ns = 0).  XProf's trace viewer merges the hosts of one
session (`hosts=a,b,...`) but takes each file's times as they are, so hosts
that started tracing at different moments land shifted against each other.
On the v6e-256 runs the four stage leaders started one stage drain apart --
+26.7, +53.4, +83.1 ms -- which in an MPMD timeline puts a stage's forward
before the copy that feeds it.

This rebases every host onto one origin -- each line's timestamp_ns moves by
(that host's profile_start_time - origin), and profile_start_time becomes the
origin -- and writes the hosts side by side in one session:

    python3 -m maxtext.experimental.mpmd.jax.xprof_align SRC [SRC ...] --out LOGDIR --session NAME

SRC: xplane files, or directories (local or gs://) holding `*.xplane.pb` at
any depth; LOGDIR/plugins/profile/NAME/ gets one `<host>.xplane.pb` each.
`xprof --logdir LOGDIR` then lists session NAME, and its trace viewer takes
every host at once.  Checked on the v6e-256 ppermute run: the boundary
collective-permutes, which end at the same instant on both stages, line up
across hosts to within 50 us after the shift (26.7 ms apart before it).

`ds_ep_pipeline --distributed --profile` does this as it writes
(`export_into_session`): every traced host joins one session, rebased to an
origin process 0 picks.

XProf caches what it converts from each host's xplane beside it (<host>.SSTABLE,
...) and serves that while the session's cache_version.txt is current.  Both
writers therefore remove the caches of every host they write, and
cache_version.txt, so re-aligning into a session XProf has shown takes effect.

What a traced host captures, and the name it is listed under (in stage order),
are profiling.py's.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import contextlib
import functools
import glob
import mmap
import multiprocessing
import os
import sys
import tempfile
import warnings

from maxtext.experimental.mpmd.jax import pathways

START_STAT = "profile_start_time"


def _xplane_pb2():
  """`xprof`'s xplane messages, built from their descriptor: never tensorflow's, whose import would cost each process
  that parses a capture -- every worker `align` spawns, a pipeline host exporting its trace -- some 10 s and 0.7 GB."""
  from maxtext.experimental.mpmd.jax import xprof_utils as xprof  # pylint: disable=import-outside-toplevel

  return xprof._xplane_pb2()  # pylint: disable=protected-access


# ------------------------------------------------------------------- I/O
def storage_errors():
  """What this module's reads, writes and deletes raise where the storage refuses: the OS's errors for a local
  path; for gs:// google-cloud-storage's too, google.api_core's and google.auth's, which are no OSError.  Without
  google-cloud-storage only the OS's (a gs:// path then raises ImportError)."""
  try:
    from google.api_core import exceptions as api_exceptions  # pylint: disable=import-outside-toplevel
    from google.auth import exceptions as auth_exceptions  # pylint: disable=import-outside-toplevel
  except ImportError:
    return (OSError,)
  return (OSError, api_exceptions.GoogleAPIError, auth_exceptions.GoogleAuthError)


@functools.cache
def _client():
  """This process's google-cloud-storage client, made on first use and kept: making one looks up the credentials
  and the project (on GCE, a metadata server round trip), and every gs:// read, write, delete and listing here
  needs one -- align's per capture: its size, its start, its rebase and its write, then the session's caches."""
  from google.cloud import storage  # pylint: disable=import-outside-toplevel

  return storage.Client()


def _blob(url):
  bucket, _, name = url[5:].partition("/")
  return _client().bucket(bucket).blob(name)


def read_bytes(path):
  if path.startswith("gs://"):
    return _blob(path).download_as_bytes()
  with open(path, "rb") as f:
    return f.read()


def write_bytes(path, data):
  """`data` into the file `path` (local or gs://), whole or not at all.  A gs:// object is replaced whole by its
  upload.  A local file is written under a name of its own beside it, then renamed over it (os.replace, atomic
  within a filesystem): a reader -- XProf, another host's export into the session -- never sees half a file, and a
  write that fails or is cut short leaves the file as it was.  Where `path` is a symlink, the file it names is the
  one replaced, as open() would write it."""
  if path.startswith("gs://"):
    _blob(path).upload_from_string(data)
    return
  path = os.path.realpath(path)  # a symlink's file, beside itself; a bare file name's directory, the working one
  d = os.path.dirname(path)
  os.makedirs(d, exist_ok=True)
  # not tempfile's: it makes the file 0600, and the final one should have the mode open() gives a new file
  tmp = os.path.join(d, f".{os.path.basename(path)}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
  try:
    with open(tmp, "xb") as f:
      f.write(data)
    os.replace(tmp, path)
  finally:
    with contextlib.suppress(FileNotFoundError):  # there only if the write or the rename failed
      os.remove(tmp)


def delete(path):
  """Remove the file `path` (local or gs://)."""
  if path.startswith("gs://"):
    _blob(path).delete()
    return
  os.remove(path)


def find_xplanes(src):
  """Every `*.xplane.pb` at or below `src` (a file or a directory, local or gs://)."""
  if src.endswith(".xplane.pb"):
    return [src]
  if src.startswith("gs://"):
    bucket, _, prefix = src[5:].partition("/")
    prefix = prefix.rstrip("/") + "/" if prefix else ""
    return sorted(
        f"gs://{bucket}/{b.name}" for b in _client().list_blobs(bucket, prefix=prefix) if b.name.endswith(".xplane.pb")
    )
  # escaped: a capture directory may be named after a label with glob characters in it, `hybrid[noguard]`, and an
  # unescaped `[...]` is a character class that matches nothing here (as in xprof.find_xplane)
  return sorted(glob.glob(os.path.join(glob.escape(src), "**", "*.xplane.pb"), recursive=True))


# ---------------------------------------------------------------- the shift
def _start_stat(space):
  """(plane, stat) holding the host's profile_start_time, or (None, None)."""
  for pl in space.planes:
    names = {k: v.name for k, v in pl.stat_metadata.items()}
    for s in pl.stats:
      if names.get(s.metadata_id) == START_STAT:
        return pl, s
  return None, None


def start_time_ns(space):
  """The host's absolute profile start (ns since the epoch)."""
  _, s = _start_stat(space)
  if s is None:
    raise ValueError(f"no {START_STAT} stat in this xplane: cannot place it on a common clock")
  return int(s.int64_value or s.uint64_value)


def rebase(space, origin_ns):
  """Move every timeline of `space` from its own profile start onto
  `origin_ns` (ns since the epoch, at or before the start) -> the shift (ns)."""
  start = start_time_ns(space)
  shift = start - origin_ns
  if shift < 0:
    raise ValueError(f"origin {origin_ns} is after this host's profile start {start}")
  for pl in space.planes:
    for ln in pl.lines:
      ln.timestamp_ns += shift
  _, s = _start_stat(space)
  if s.HasField("uint64_value"):
    s.uint64_value = origin_ns
  else:
    s.int64_value = origin_ns
  return shift


def _load(path):
  space = _xplane_pb2().XSpace()
  space.ParseFromString(read_bytes(path))
  return space


# The fields `_plane_stats` reads, by their numbers in xplane.proto: XSpace.planes, and an XPlane's name, stat
# metadata and stats.  The rest of a plane -- its lines and event metadata -- is nearly all of a capture.
_SPACE_PLANES = 1
_PLANE_FIELDS = (2, 5, 6)


def _varint(buf, i, end):
  """The base-128 varint at buf[i] (before `end`) -> (its value, the index past it)."""
  value, shift, start = 0, 0, i
  while i < end:
    b = buf[i]
    value |= (b & 0x7F) << shift
    i += 1
    if b < 0x80:
      return value, i
    shift += 7
  raise ValueError(f"the varint at byte {start} runs past byte {end}: a truncated or corrupt xplane")


def _fields(buf, start, end):
  """The fields of the message serialized in buf[start:end], in order -> (number, wire type, start of the field's
  record, start of its value, end of its value).  A length-delimited value is stepped over by its length, whatever
  it holds: walking a plane costs a step a line and a metadata entry, none an event."""
  i = start
  while i < end:
    rec = i
    key, i = _varint(buf, i, end)
    if key >> 3 == 0:  # no field has number 0: protobuf's own parser refuses it too
      raise ValueError(f"field number 0 at byte {rec}: not a serialized XSpace")
    wire = key & 7
    if wire == 0:
      _, stop = _varint(buf, i, end)
    elif wire == 1:
      stop = i + 8
    elif wire == 2:
      n, i = _varint(buf, i, end)
      stop = i + n
    elif wire == 5:
      stop = i + 4
    else:  # 3 and 4 are groups, which xplane.proto has none of; 6 and 7 are no wire type
      raise ValueError(f"wire type {wire} at byte {rec}: not a serialized XSpace")
    if stop > end:
      raise ValueError(f"field {key >> 3} at byte {rec} runs past byte {end}: a truncated or corrupt xplane")
    yield key >> 3, wire, rec, i, stop
    i = stop


def _plane_stats(buf):
  """The XSpace serialized in `buf` (bytes, or a mapped file) with only each plane's name, stat metadata and stats
  parsed -- all `start_time_ns` reads -- out of the wire format: the planes' lines and event metadata are stepped
  over by their lengths, never parsed (a 1.93 GB TPU capture parses to 11.5 GB)."""
  space = _xplane_pb2().XSpace()
  for num, wire, rec, lo, hi in _fields(buf, 0, len(buf)):
    if num != _SPACE_PLANES:
      continue
    if wire != 2:
      raise ValueError(f"XSpace.planes at byte {rec} is no message (wire type {wire}): not a serialized XSpace")
    kept = b"".join(buf[r:e] for n, _, r, _, e in _fields(buf, lo, hi) if n in _PLANE_FIELDS)
    space.planes.add().ParseFromString(kept)
  return space


def _start_of(path):
  """The profile start of the xplane at `path` (`start_time_ns`), off its planes' stats alone (`_plane_stats`):
  align reads every capture's before the rebase, which then parses each one whole -- once, not twice.  A local
  file is mapped, so only the bytes the walk steps on are read; a gs:// one is downloaded."""
  if path.startswith("gs://"):
    return start_time_ns(_plane_stats(read_bytes(path)))
  with open(path, "rb") as f:
    if os.fstat(f.fileno()).st_size == 0:  # mmap refuses an empty file
      return start_time_ns(_plane_stats(b""))
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
      return start_time_ns(_plane_stats(m))


def _size(path):
  if path.startswith("gs://"):
    b = _blob(path)
    b.reload()
    return b.size or 0
  return os.path.getsize(path)


def _pool_size(paths, workers):
  """`workers`, fewer for big xplanes: each worker holds one parsed XSpace, some
  8x its file (a 1.93 GB TPU capture: 11.5 GB parsed, 15.7 GB while rebased)."""
  try:
    with open("/proc/meminfo", encoding="ascii") as f:
      avail = next(int(ln.split()[1]) * 1024 for ln in f if ln.startswith("MemAvailable:"))
  except (OSError, StopIteration, ValueError):
    return min(workers, len(paths))
  return max(1, min(workers, len(paths), avail // (8 * max(map(_size, paths)) + 1)))


def _rebase_into(path, origin_ns, dst):
  space = _load(path)
  shift = rebase(space, origin_ns)
  write_bytes(dst, space.SerializeToString())
  return shift


def _labels(paths, names):
  """The host XProf lists each xplane under (its file's name before
  `.xplane.pb`): names[its path, or the nearest directory above it in names],
  else names[the host jax wrote], else that host.  Captures that would share
  one get their directory's name appended (jax's capture timestamp), then a
  count: a session holds one file per host."""

  def norm(p):
    return p.rstrip("/") if p.startswith("gs://") else os.path.abspath(p)

  def host(p):
    return os.path.basename(p)[: -len(".xplane.pb")]

  def label(p):
    under = [(len(norm(k)), v) for k, v in names.items() if (norm(p) + "/").startswith(norm(k) + "/")]
    return max(under)[1] if under else names.get(host(p), host(p))

  labels = [label(p) for p in paths]
  shared = collections.Counter(labels)
  labels = [f"{l}-{os.path.basename(os.path.dirname(p))}" if shared[l] > 1 else l for p, l in zip(paths, labels)]
  seen = set()
  for i, l in enumerate(labels):
    k = 1
    while labels[i] in seen:
      labels[i] = f"{l}-{k}"
      k += 1
    seen.add(labels[i])
  return labels


def _drop_xprof_caches(session_dir, labels):
  """Remove XProf's caches of the hosts `labels` in session_dir (every
  `<label>.*` but an xplane) and the session's cache_version.txt, without which
  XProf converts afresh.  Run after writing their xplanes: a view while they
  are written would cache the old ones again."""
  heads = tuple(f"{l}." for l in labels)

  def stale(n):
    return n == "cache_version.txt" or (n.startswith(heads) and not n.endswith(".xplane.pb"))

  if session_dir.startswith("gs://"):
    from google.api_core.exceptions import NotFound  # pylint: disable=import-outside-toplevel

    bucket, _, prefix = session_dir[5:].partition("/")
    for b in _client().list_blobs(bucket, prefix=f"{prefix}/", delimiter="/"):
      if stale(b.name[len(prefix) + 1 :]):
        with contextlib.suppress(NotFound):  # another host of the session was first
          b.delete()
  elif os.path.isdir(session_dir):
    for n in os.listdir(session_dir):
      p = os.path.join(session_dir, n)
      if stale(n) and os.path.isfile(p):  # XProf's caches are files: a directory of that name is no cache
        with contextlib.suppress(FileNotFoundError):  # another host of the session was first
          os.remove(p)


def _session_dir(out_logdir, session, flag):
  """out_logdir/plugins/profile/session, the directory XProf lists session `session` of logdir `out_logdir` (local
  or gs://) from.  Raises ValueError, naming `flag` (the logdir's), for a logdir that is empty or a gs:// URL with no
  bucket (pathways.check_bucket: `gs://` was taken for a local directory 'gs:'), and for a session that is no one
  directory name -- XProf lists the directories one level under plugins/profile; slashes around one are dropped."""
  if not out_logdir.strip():
    raise ValueError(f"{flag} {out_logdir!r}: no directory")
  pathways.check_bucket(out_logdir, flag)
  name = session.strip("/")
  if not name or "/" in name or name in (".", ".."):
    raise ValueError(f"--session {session!r}: want one directory name (XProf's sessions are those under plugins/profile)")
  return f'{out_logdir.rstrip("/")}/plugins/profile/{name}'


def align(paths, out_logdir, session, workers=8, names=None):
  """Rebase the xplanes `paths` (one per host) onto their earliest profile
  start and write them to out_logdir/plugins/profile/session/ -> {host file:
  shift in ms}.  `names`: {host, or an xplane's path or a directory above it:
  label} -- XProf takes a file's name before `.xplane.pb` as its host, so a
  label such as `s0-p0-<host>` lists the hosts by stage.  Two captures of one
  host (two processes of one machine, or two runs) get distinct labels
  (`_labels`).

  Two or more workers are processes it spawns, and a spawned process imports
  the caller's main module afresh: call `align` from a script under
  `if __name__ == '__main__':`.  One worker (`workers=1`, one path, or
  captures too big for two in memory) runs in this process.

  The earliest start comes off each capture's planes' stats alone (`_start_of`), so each is parsed whole once, to
  be rebased.  A logdir with no bucket or a session that is no directory name is a ValueError (`_session_dir`)."""
  dst_dir = _session_dir(out_logdir, session, "--out")
  labels = _labels(paths, names or {})
  pool = _pool_size(paths, workers)
  with contextlib.ExitStack() as stack:
    run = map  # one worker: a pool of one would only add a process start
    if pool > 1:
      # spawn, not fork: the caller may be multithreaded -- a jax process, a pytest-xdist worker -- and fork can
      # deadlock one; the workers (_start_of, _rebase_into) are module-level and pickle.
      run = stack.enter_context(cf.ProcessPoolExecutor(pool, mp_context=multiprocessing.get_context("spawn"))).map
    starts = list(run(_start_of, paths))
    origin = min(starts)
    shifts = list(run(_rebase_into, paths, [origin] * len(paths), [f"{dst_dir}/{l}.xplane.pb" for l in labels]))
  _drop_xprof_caches(dst_dir, labels)
  return {f"{l}.xplane.pb": s / 1e6 for l, s in zip(labels, shifts)}


# ------------------------------------------------ inside a multi-host run
def export_into_session(local_logdir, out_logdir, session, origin_ns, host=None):
  """After `jax.profiler.stop_trace()` into `local_logdir` on one host: its
  xplane, rebased to `origin_ns` (one every traced host shares), ->
  out_logdir/plugins/profile/session/<host>.xplane.pb (`host`: the name XProf
  lists it under; default the hostname jax wrote).  -> the destination.  A
  logdir with no bucket, or a session that is no directory name, is a
  ValueError before anything is read (`_session_dir`)."""
  dst_dir = _session_dir(out_logdir, session, "--profile")
  found = find_xplanes(local_logdir)
  if len(found) != 1:
    raise RuntimeError(f"expected one xplane under {local_logdir}, found {found}")
  space = _load(found[0])
  try:
    rebase(space, origin_ns)
  except ValueError as e:  # a clock far off the origin's: keep the data, unaligned
    warnings.warn(f"{found[0]}: written unaligned ({e})", RuntimeWarning)
  name = f"{host}.xplane.pb" if host else os.path.basename(found[0])
  write_bytes(f"{dst_dir}/{name}", space.SerializeToString())
  try:  # a fresh session has no caches: the export stands without this
    _drop_xprof_caches(dst_dir, [name[: -len(".xplane.pb")]])
  except storage_errors() as e:
    warnings.warn(f"{dst_dir}: XProf caches not removed ({type(e).__name__}: {e})", RuntimeWarning)
  return f"{dst_dir}/{name}"


def local_trace_dir():
  return tempfile.mkdtemp(prefix="mpmd_xprof_")


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
  ap.add_argument("src", nargs="+", help="xplane files or directories (local or gs://)")
  ap.add_argument("--out", required=True, help="the XProf logdir to write (local or gs://)")
  ap.add_argument("--session", required=True, help="the session (run) name inside it")
  ap.add_argument(
      "--name",
      action="append",
      default=[],
      metavar="HOST=LABEL",
      help="list HOST under LABEL in XProf (e.g. a stage prefix: s0-p0-HOST); HOST may "
      "also be an xplane or a directory above it; repeatable",
  )
  ap.add_argument("--workers", type=int, default=8)
  a = ap.parse_args(argv)
  names = {}
  for n in a.name:
    k, _, v = n.partition("=")
    if not (k and v):
      ap.error(f"--name {n!r}: want HOST=LABEL")
    names[k] = v
  try:  # said before any capture is looked for, as align would say it after
    dst_dir = _session_dir(a.out, a.session, "--out")
  except ValueError as e:
    ap.error(str(e))
  paths = [p for s in a.src for p in find_xplanes(s)]
  if not paths:
    sys.exit(f"no *.xplane.pb under {a.src}")
  shifts = align(paths, a.out, a.session, a.workers, names=names)
  for n, ms in shifts.items():
    print(f"  {n}: +{ms:.3f} ms")
  print(f"{len(paths)} hosts -> {dst_dir}/")


if __name__ == "__main__":
  main()
