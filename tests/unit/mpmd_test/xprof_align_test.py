# Copyright 2026 Google LLC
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

"""Tests for xprof_align: many hosts' xplanes in one XProf session, on one clock.

Synthetic XSpaces from `xprof`'s descriptor-built messages (no tensorflow, no
jax): a 'Task Environment' plane holding profile_start_time, and a device
plane whose lines the rebase moves.  gs:// paths go to an in-memory stand-in
for google.cloud.storage, put in sys.modules for the test.
"""

# The module's private helpers (the parse, the labels, the pool size, the shift's stat) are tested directly.
# pylint: disable=protected-access

import concurrent.futures as cf
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
from unittest import mock

import pytest

from maxtext.experimental.mpmd.jax import testing
from maxtext.experimental.mpmd.jax import xprof_align as xa


# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_xprof_align_test")

try:  # the descriptor-built messages xprof_align parses with: protobuf, no tensorflow
  xa._xplane_pb2()
  HAVE_PB = True
except ImportError:  # pragma: no cover
  HAVE_PB = False

S = 1_000_000_000  # ns


def space(start_ns, line_ts=(0, 5_000), stat="uint64_value"):
  """A host's capture: its profile start, and two device lines at `line_ts`."""
  sp = xa._xplane_pb2().XSpace()
  env = sp.planes.add(name="Task Environment", id=1)
  env.stat_metadata[7].id = 7
  env.stat_metadata[7].name = xa.START_STAT
  setattr(env.stats.add(metadata_id=7), stat, start_ns)
  dev = sp.planes.add(name="/device:TPU:0", id=2)
  dev.event_metadata[1].name = "fusion.1"
  for i, t in enumerate(line_ts):
    ln = dev.lines.add(id=i, timestamp_ns=t)
    ln.events.add(metadata_id=1, offset_ps=1_000 * (i + 1), duration_ps=500)
  return sp


def lines(sp):
  return [ln.timestamp_ns for pl in sp.planes for ln in pl.lines]


def offsets(sp):
  return [ev.offset_ps for pl in sp.planes for ln in pl.lines for ev in ln.events]


def write(path, sp):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "wb") as f:
    f.write(sp.SerializeToString())
  return path


def touch(path):
  """An empty file at `path`."""
  with open(path, "wb"):
    pass


@unittest.skipUnless(HAVE_PB, "needs protobuf for the xplane protobuf")
class RebaseTest(unittest.TestCase):

  def test_lines_move_events_stay(self):
    sp = space(1_000, (0, 5))
    self.assertEqual(xa.rebase(sp, 400), 600)
    self.assertEqual(lines(sp), [600, 605])
    self.assertEqual(offsets(sp), [1_000, 2_000])  # relative to their line: untouched
    self.assertEqual(xa.start_time_ns(sp), 400)
    self.assertEqual(xa._start_stat(sp)[1].WhichOneof("value"), "uint64_value")

  def test_an_int64_start_stays_int64(self):
    sp = space(1_000, stat="int64_value")
    xa.rebase(sp, 250)
    self.assertEqual(xa._start_stat(sp)[1].WhichOneof("value"), "int64_value")
    self.assertEqual(xa.start_time_ns(sp), 250)

  def test_an_origin_after_the_start_raises_and_changes_nothing(self):
    sp = space(1_000, (0, 5))
    with self.assertRaisesRegex(ValueError, "after this host"):
      xa.rebase(sp, 1_001)
    self.assertEqual((lines(sp), xa.start_time_ns(sp)), ([0, 5], 1_000))

  def test_no_start_stat_raises(self):
    with self.assertRaisesRegex(ValueError, xa.START_STAT):
      xa.rebase(xa._xplane_pb2().XSpace(), 0)

  def test_the_start_is_read_off_the_planes_stats_alone(self):
    """`_plane_stats`, how align reads each capture's start before the rebase: every plane's name, stat metadata and
    stats parsed, none of its lines or event metadata (nearly all of a capture, some 8x its file once parsed),
    whatever else the file holds -- fields no xplane message has, of each wire type, are stepped over.  Not an
    xplane, or cut short: a ValueError."""
    sp = space(1_234)
    sp.planes[1].stat_metadata[3].name = "peak_teraflops_per_second"
    sp.planes[1].stats.add(metadata_id=3).double_value = 946.7
    whole = sp.SerializeToString()
    data = whole + b"\x98\x06\x2a" + b"\xa1\x06" + bytes(8) + b"\xad\x06" + bytes(4)  # fields 99, 100 and 101
    got = xa._plane_stats(data)
    self.assertEqual(
        [(pl.name, len(pl.lines), len(pl.event_metadata), len(pl.stats)) for pl in got.planes],
        [("Task Environment", 0, 0, 1), ("/device:TPU:0", 0, 0, 1)],
    )
    self.assertEqual(got.planes[1].stats[0].double_value, 946.7)
    self.assertEqual((xa.start_time_ns(got), xa.start_time_ns(xa._xplane_pb2().XSpace.FromString(data))), (1_234, 1_234))
    for bad, why in (
        (whole[:-3], "runs past"),
        (b"\x80", "runs past"),
        (b"\x0f", "wire type 7"),
        (b"\x00\x00", "number 0"),
    ):
      with self.subTest(bad=bad[-3:]), self.assertRaisesRegex(ValueError, why):
        xa._plane_stats(bad)


@unittest.skipUnless(HAVE_PB, "needs protobuf for the xplane protobuf")
class AlignTest(unittest.TestCase):

  def setUp(self):
    self.d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with

  def session(self, name="sess"):
    return f"{self.d}/out/plugins/profile/{name}"

  def test_every_host_onto_the_earliest_start(self):
    """The v6e-256 leaders' case: starts 26.7 and 83.1 ms after the first, in two spawned workers."""
    starts = {"hostA": S, "hostB": S + 26_700_000, "hostC": S + 83_100_000}
    for h, s in starts.items():
      write(f"{self.d}/raw/{h}/plugins/profile/2026_10_05/{h}.xplane.pb", space(s))
    with mock.patch.object(cf, "ProcessPoolExecutor", wraps=cf.ProcessPoolExecutor) as pool:
      shifts = xa.align(
          xa.find_xplanes(f"{self.d}/raw"), f"{self.d}/out", "sess", workers=2, names={"hostB": "s1-p1-hostB"}
      )
    self.assertEqual(pool.call_args.args[0], 2)
    self.assertEqual(pool.call_args.kwargs["mp_context"].get_start_method(), "spawn")  # fork can deadlock jax
    self.assertEqual(shifts, {"hostA.xplane.pb": 0.0, "s1-p1-hostB.xplane.pb": 26.7, "hostC.xplane.pb": 83.1})
    self.assertEqual(sorted(os.listdir(self.session())), sorted(shifts))
    for f, ms in shifts.items():
      sp = xa._load(f"{self.session()}/{f}")
      self.assertEqual(xa.start_time_ns(sp), S)
      self.assertEqual(lines(sp), [round(ms * 1e6), round(ms * 1e6) + 5_000])

  def test_names_by_path_and_by_directory(self):
    a = write(f"{self.d}/runA/plugins/profile/t1/h.xplane.pb", space(S))
    b = write(f"{self.d}/runB/plugins/profile/t2/h.xplane.pb", space(S + 1_000_000))
    c = write(f"{self.d}/runC/plugins/profile/t3/g.xplane.pb", space(S + 2_000_000))
    names = {a: "s0-h", f"{self.d}/runB/": "outer", f"{self.d}/runB/plugins": "s1-h", "g": "s2-g"}
    shifts = xa.align([a, b, c], f"{self.d}/out", "sess", workers=1, names=names)
    self.assertEqual(shifts, {"s0-h.xplane.pb": 0.0, "s1-h.xplane.pb": 1.0, "s2-g.xplane.pb": 2.0})
    self.assertEqual(xa._labels([a, b], {f"{self.d}/runB": "s1-h"}), ["h", "s1-h"])  # the nearest directory wins

  def test_two_captures_of_one_host_get_distinct_labels(self):
    """Two processes of one machine, or two runs: the capture directory, then a count."""
    a = write(f"{self.d}/runA/plugins/profile/2026_01/h.xplane.pb", space(S))
    b = write(f"{self.d}/runB/plugins/profile/2026_02/h.xplane.pb", space(S + 1_000_000))
    shifts = xa.align([a, b], f"{self.d}/out", "sess", workers=2)
    self.assertEqual(shifts, {"h-2026_01.xplane.pb": 0.0, "h-2026_02.xplane.pb": 1.0})
    same_dir = [f"{self.d}/{r}/plugins/profile/t/h.xplane.pb" for r in ("x", "y", "z")]
    self.assertEqual(xa._labels(same_dir, {}), ["h-t", "h-t-1", "h-t-2"])
    self.assertEqual(xa._labels([a, b], {"h": "s0"}), ["s0-2026_01", "s0-2026_02"])

  def test_rewriting_a_session_drops_its_xprof_caches(self):
    """XProf would keep drawing a rewritten host from <host>.SSTABLE & co.  Files only: a directory named like a
    cache stays (os.remove raised IsADirectoryError on it, after the xplanes were written)."""
    sess = self.session()
    os.makedirs(sess)
    stale = ["hostA.SSTABLE", "hostA.metadata.SSTABLE", "hostA.trie.SSTABLE", "cache_version.txt"]
    kept = ["hostB.SSTABLE", "hostAB.SSTABLE", "hostB.xplane.pb", "hostA.b.xplane.pb"]
    for f in stale + kept:
      touch(f"{sess}/{f}")
    os.makedirs(f"{sess}/hostA.d")
    p = write(f"{self.d}/raw/hostA.xplane.pb", space(S))
    xa.align([p], f"{self.d}/out", "sess", workers=1)
    self.assertEqual(sorted(os.listdir(sess)), sorted(kept + ["hostA.d", "hostA.xplane.pb"]))

  def test_each_capture_is_parsed_once(self):
    """The origin comes off each capture's planes' stats (`_start_of`: a local file mapped, only the bytes the read
    steps on touched), so a capture is read and parsed whole once, to be rebased -- not also once for its start."""
    paths = [write(f"{self.d}/raw/h{i}.xplane.pb", space(S + i * 1_000_000)) for i in range(2)]
    with (
        mock.patch.object(xa, "_load", wraps=xa._load) as load,
        mock.patch.object(xa, "read_bytes", wraps=xa.read_bytes) as read,
    ):
      self.assertEqual(xa.align(paths, f"{self.d}/out", "s", workers=1), {"h0.xplane.pb": 0.0, "h1.xplane.pb": 1.0})
    self.assertEqual([c.args[0] for c in load.call_args_list], paths)
    self.assertEqual([c.args[0] for c in read.call_args_list], paths)
    self.assertEqual([xa._start_of(p) for p in paths], [S, S + 1_000_000])
    touch(f"{self.d}/empty.xplane.pb")
    with self.assertRaisesRegex(ValueError, xa.START_STAT):
      xa._start_of(f"{self.d}/empty.xplane.pb")

  def test_gs_captures_into_a_gs_session(self):
    """gs:// captures aligned into a gs:// session, through one storage client, each capture parsed once; slashes
    around the session dropped (a gs:// session's files went under 'sess//' for '/sess/')."""
    store = {("bkt", f"raw/{h}.xplane.pb"): space(s).SerializeToString() for h, s in (("hA", S), ("hB", S + 2_000_000))}
    clients = []
    with fake_gcs(store, clients=clients), mock.patch.object(xa, "_load", wraps=xa._load) as load:
      paths = xa.find_xplanes("gs://bkt/raw/")
      self.assertEqual(xa.align(paths, "gs://bkt/out/", "/sess/", workers=1), {"hA.xplane.pb": 0.0, "hB.xplane.pb": 2.0})
    self.assertEqual((len(clients), [c.args[0] for c in load.call_args_list]), (1, paths))
    for h, ms in (("hA", 0), ("hB", 2)):
      sp = xa._xplane_pb2().XSpace.FromString(store[("bkt", f"out/plugins/profile/sess/{h}.xplane.pb")])
      self.assertEqual((xa.start_time_ns(sp), lines(sp)), (S, [ms * 1_000_000, ms * 1_000_000 + 5_000]))

  def test_the_logdir_and_the_session_are_checked_first(self):
    """Refused before anything is written: a gs:// logdir that names no bucket (pathways.check_bucket: gs:// was
    written to a local directory 'gs:'), an empty one, and a session that is no one directory name -- XProf lists a
    logdir's sessions one level under plugins/profile; slashes around one are dropped."""
    p = write(f"{self.d}/raw/h.xplane.pb", space(S))
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(self.d)
    refused = (("gs://", "--out gs://: no bucket name"), ("gs:///x", "--out gs:///x: no bucket name"), (" ", "no dir"))
    for out, why in refused:
      with self.subTest(out=out), self.assertRaisesRegex(ValueError, why):
        xa.align([p], out, "s", workers=1)
    for session in ("", "/", "a/b", ".", ".."):
      with self.subTest(session=session), self.assertRaisesRegex(ValueError, r"^--session .*: want one directory name"):
        xa.align([p], f"{self.d}/out", session, workers=1)
    self.assertEqual(os.listdir(self.d), ["raw"])
    self.assertEqual(xa.align([p], f"{self.d}/out", "/s/", workers=1), {"h.xplane.pb": 0.0})
    self.assertEqual(os.listdir(self.session("s")), ["h.xplane.pb"])
    err = io.StringIO()
    with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
      xa.main([f"{self.d}/raw", "--out", "gs://", "--session", "s"])
    self.assertEqual(e.exception.code, 2)
    self.assertIn("--out gs://: no bucket name", err.getvalue())

  def test_cli(self):
    for h, s in (("hostA", S), ("hostB", S + 3_000_000)):
      write(f"{self.d}/raw/{h}.xplane.pb", space(s))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      xa.main([f"{self.d}/raw", "--out", f"{self.d}/out", "--session", "s", "--name", "hostB=s1-hostB", "--workers", "2"])
    self.assertIn("s1-hostB.xplane.pb: +3.000 ms", out.getvalue())
    self.assertEqual(sorted(os.listdir(self.session("s"))), ["hostA.xplane.pb", "s1-hostB.xplane.pb"])
    for bad in ("hostB", "hostB=", "=s1"):
      err = io.StringIO()
      with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
        xa.main([f"{self.d}/raw", "--out", f"{self.d}/out", "--session", "s", "--name", bad])
      self.assertEqual(e.exception.code, 2)
      self.assertIn("want HOST=LABEL", err.getvalue())

  @unittest.skipUnless(os.path.exists("/proc/meminfo"), "reads MemAvailable")
  def test_workers_fit_in_memory(self):
    paths = [write(f"{self.d}/raw/h{i}.xplane.pb", space(S)) for i in range(3)]
    self.assertEqual(xa._pool_size(paths, 8), 3)
    with mock.patch.object(xa, "_size", return_value=10**15):  # a petabyte capture: one at a time
      self.assertEqual(xa._pool_size(paths, 8), 1)

  def test_one_worker_runs_in_this_process(self):
    """workers=1, one path, or room for one parsed capture: no process to start, and no __main__ guard to need."""
    paths = [write(f"{self.d}/raw/h{i}.xplane.pb", space(S + i * 1_000_000)) for i in range(2)]
    both = {"h0.xplane.pb": 0.0, "h1.xplane.pb": 1.0}
    with mock.patch.object(cf, "ProcessPoolExecutor", side_effect=AssertionError("a process pool")):
      self.assertEqual(xa.align(paths, f"{self.d}/out", "a", workers=1), both)
      self.assertEqual(xa.align(paths[1:], f"{self.d}/out", "b"), {"h1.xplane.pb": 0.0})
      with mock.patch.object(xa, "_pool_size", return_value=1):
        self.assertEqual(xa.align(paths, f"{self.d}/out", "c"), both)
    self.assertEqual(xa.start_time_ns(xa._load(self.session("c") + "/h1.xplane.pb")), S)

  def test_a_worker_imports_no_tensorflow(self):
    """What a spawned worker runs -- read, rebase, write -- in a fresh interpreter.  Importing tensorflow, where it is
    installed, would add some 10 s and 0.7 GB to every worker.  The worker's first import finder records every import
    of tensorflow and refuses it with a RuntimeError, which no `except ImportError` fallback swallows: so an attempt
    fails the test whether tensorflow is installed or not (CI installs none)."""
    p = write(f"{self.d}/raw/h.xplane.pb", space(S))
    code = (
        "import sys\n"
        "class Refuse:\n"
        "  tried = []\n"
        "  def find_spec(self, name, path=None, target=None):\n"
        "    if name.split('.')[0] == 'tensorflow':\n"
        "      Refuse.tried.append(name)\n"
        '      raise RuntimeError(f"a worker imports {name}")\n'
        "    return None\n"
        "sys.meta_path.insert(0, Refuse())\n"
        "from maxtext.experimental.mpmd.jax import xprof_align as xa\n"
        "xa._rebase_into(sys.argv[1], xa._start_of(sys.argv[1]) - 1_000, sys.argv[2])\n"
        "print(Refuse.tried, 'tensorflow' in sys.modules)\n"
    )
    env = dict(os.environ, PYTHONPATH=testing.child_pythonpath(__name__))
    r = subprocess.run(
        [sys.executable, "-c", code, p, f"{self.d}/h.xplane.pb"],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    self.assertEqual((r.returncode, r.stdout.strip()), (0, "[] False"), r.stderr)
    self.assertEqual(lines(xa._load(f"{self.d}/h.xplane.pb")), [1_000, 6_000])


@unittest.skipUnless(HAVE_PB, "needs protobuf for the xplane protobuf")
class ExportTest(unittest.TestCase):

  def setUp(self):
    self.d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    write(f"{self.d}/local/plugins/profile/2026_10_05/raw-host.xplane.pb", space(1_000, (0, 5)))

  def test_rebased_into_the_session_under_its_name(self):
    sess = f"{self.d}/out/plugins/profile/sess"
    os.makedirs(sess)
    for f in ("s0-p0-h.SSTABLE", "cache_version.txt", "s1-p1-h.SSTABLE"):
      touch(f"{sess}/{f}")
    dst = xa.export_into_session(f"{self.d}/local", f"{self.d}/out/", "sess", 400, host="s0-p0-h")
    self.assertEqual(dst, f"{sess}/s0-p0-h.xplane.pb")
    sp = xa._load(dst)
    self.assertEqual((xa.start_time_ns(sp), lines(sp)), (400, [600, 605]))
    self.assertEqual(sorted(os.listdir(sess)), ["s0-p0-h.xplane.pb", "s1-p1-h.SSTABLE"])

  def test_a_clock_past_the_origin_is_written_unaligned_with_a_warning(self):
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      dst = xa.export_into_session(f"{self.d}/local", f"{self.d}/out", "sess", 1_500)
    self.assertTrue(dst.endswith("/sess/raw-host.xplane.pb"), dst)
    self.assertEqual([x.category for x in w], [RuntimeWarning])
    self.assertIn("written unaligned", str(w[0].message))
    sp = xa._load(dst)
    self.assertEqual((xa.start_time_ns(sp), lines(sp)), (1_000, [0, 5]))

  def test_gs_session(self):
    """The gs:// branch: written through the client, caches listed and deleted
    (one another host deleted first is no error)."""
    store = {
        ("bkt", "x/plugins/profile/sess/h.SSTABLE"): b"",
        ("bkt", "x/plugins/profile/sess/cache_version.txt"): b"",
        ("bkt", "x/plugins/profile/sess/g.SSTABLE"): b"",
        ("bkt", "x/plugins/profile/sess/sub/h.SSTABLE"): b"",
    }
    with fake_gcs(store, gone={"x/plugins/profile/sess/cache_version.txt"}):
      dst = xa.export_into_session(f"{self.d}/local", "gs://bkt/x", "sess", 400, host="h")
    self.assertEqual(dst, "gs://bkt/x/plugins/profile/sess/h.xplane.pb")
    self.assertEqual(
        sorted(n for _, n in store),
        [
            "x/plugins/profile/sess/g.SSTABLE",
            "x/plugins/profile/sess/h.xplane.pb",
            "x/plugins/profile/sess/sub/h.SSTABLE",
        ],
    )
    sp = xa._xplane_pb2().XSpace()
    sp.ParseFromString(store[("bkt", "x/plugins/profile/sess/h.xplane.pb")])
    self.assertEqual(xa.start_time_ns(sp), 400)


class StorageTest(unittest.TestCase):
  """The storage I/O that align and export_into_session write a session with, and that the pipeline's run records
  and chunk files and pathways' write probe go through: local, and gs:// (the in-memory stand-in)."""

  def setUp(self):
    self.d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with

  def test_a_local_write_replaces_the_file_whole(self):
    """Written under a name of its own beside the file, then renamed over it: a reader that opened the file before
    reads it whole (open(path, 'wb') emptied that very file first), a write that fails leaves it as it was and nothing
    beside it; the file gets the mode open() gives a new one, and a symlink's file is the one replaced."""
    p = f"{self.d}/sub/h.xplane.pb"
    xa.write_bytes(p, b"first")
    with open(p, "rb") as before:
      xa.write_bytes(p, b"second")
      self.assertEqual(before.read(), b"first")
    self.assertEqual(xa.read_bytes(p), b"second")
    with mock.patch.object(xa.os, "replace", side_effect=OSError(28, "No space left on device")):
      with self.assertRaisesRegex(OSError, "No space left"):
        xa.write_bytes(p, b"third")
    self.assertEqual((xa.read_bytes(p), os.listdir(f"{self.d}/sub")), (b"second", ["h.xplane.pb"]))
    touch(f"{self.d}/new")
    self.assertEqual(os.stat(p).st_mode & 0o7777, os.stat(f"{self.d}/new").st_mode & 0o7777)
    os.symlink("sub/h.xplane.pb", f"{self.d}/link.xplane.pb")
    xa.write_bytes(f"{self.d}/link.xplane.pb", b"fourth")
    self.assertTrue(os.path.islink(f"{self.d}/link.xplane.pb"))
    self.assertEqual((xa.read_bytes(p), os.listdir(f"{self.d}/sub")), (b"fourth", ["h.xplane.pb"]))

  def test_a_bare_file_name_is_written_in_the_working_directory(self):
    """No directory to make (os.makedirs('') raised FileNotFoundError)."""
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(self.d)
    xa.write_bytes("h.xplane.pb", b"x")
    self.assertEqual((os.listdir(self.d), xa.read_bytes(f"{self.d}/h.xplane.pb")), (["h.xplane.pb"], b"x"))

  def test_xplanes_under_a_directory_named_with_brackets(self):
    """A capture directory may carry a label's brackets, DIR/mpmd-<schedule>-<label> (hybrid[noguard]): a path, not a
    glob pattern, whose `[...]` matched nothing (xprof.find_xplane escapes it too)."""
    p = write(f"{self.d}/mpmd-1f1b-hybrid[noguard]/plugins/profile/t/h.xplane.pb", space(S))
    self.assertEqual(xa.find_xplanes(f"{self.d}/mpmd-1f1b-hybrid[noguard]"), [p])

  def test_one_storage_client_a_process(self):
    """Every gs:// read, write, delete and listing goes through one google-cloud-storage client: a client looks up
    its credentials and project when it is made (on GCE, a metadata server round trip)."""
    store, clients = {}, []
    with fake_gcs(store, clients=clients):
      xa.write_bytes("gs://b/x/a.xplane.pb", b"a")
      xa.write_bytes("gs://b/x/b.xplane.pb", b"b")
      self.assertEqual(xa.read_bytes("gs://b/x/a.xplane.pb"), b"a")
      self.assertEqual(xa.find_xplanes("gs://b/x"), ["gs://b/x/a.xplane.pb", "gs://b/x/b.xplane.pb"])
      xa.delete("gs://b/x/a.xplane.pb")
    self.assertEqual((len(clients), list(store)), (1, [("b", "x/b.xplane.pb")]))


@contextlib.contextmanager
def fake_gcs(store, gone=(), clients=None):
  """google.cloud.storage over `store` ({(bucket, name): bytes}); deleting a
  name in `gone` raises NotFound, as when another host deleted it first.  Each
  client made is appended to `clients`.  xprof_align's cached client is
  dropped as the stand-in comes in and again as it goes: the stand-in's is the
  one used, and none outlives it."""

  class NotFound(Exception):
    pass

  class Blob:
    """One object of `store`, as google.cloud.storage.Blob reads, writes and deletes one."""

    def __init__(self, bucket, name):
      self.bucket, self.name, self.size = bucket, name, None

    def reload(self):
      self.size = len(store[(self.bucket, self.name)])

    def download_as_bytes(self):
      return store[(self.bucket, self.name)]

    def upload_from_string(self, data):
      store[(self.bucket, self.name)] = bytes(data)

    def delete(self):
      store.pop((self.bucket, self.name))
      if self.name in gone:
        raise NotFound(self.name)

  class Client:
    """google.cloud.storage.Client over `store`, recorded in `clients` when made."""

    def __init__(self):
      if clients is not None:
        clients.append(self)

    def bucket(self, b):
      return types.SimpleNamespace(blob=lambda n: Blob(b, n))

    def list_blobs(self, b, prefix="", delimiter=None):
      return [
          Blob(bb, n)
          for bb, n in sorted(store)
          if bb == b and n.startswith(prefix) and not (delimiter and delimiter in n[len(prefix) :])
      ]

  cloud, storage = types.ModuleType("google.cloud"), types.ModuleType("google.cloud.storage")
  cloud.storage, storage.Client = storage, Client
  exceptions = types.ModuleType("google.api_core.exceptions")
  exceptions.NotFound = NotFound
  xa._client.cache_clear()
  try:
    with mock.patch.dict(
        sys.modules, {"google.cloud": cloud, "google.cloud.storage": storage, "google.api_core.exceptions": exceptions}
    ):
      yield
  finally:
    xa._client.cache_clear()


if __name__ == "__main__":
  unittest.main()
