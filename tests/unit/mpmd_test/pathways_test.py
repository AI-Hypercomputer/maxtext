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

"""Tests for Pathways (JAX_PLATFORMS=proxy) support: single-controller JAX, one client process driving every device
through the IFRT proxy -- pathways.py's helpers, and what the MPMD pipeline does in that mode.  Each class's
docstring says what it holds and what it needs.  Those without a TPU marker run on CPU, with fakes where a test
stands in for Pathways (its client, pathwaysutils, google-cloud-storage):

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \\
        python3 -m pytest -q tests/unit/mpmd_test/pathways_test.py

A tpu_only class's docstring says how to run it on TPUs, Pathways' or a TPU VM's own.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import jax
import pytest
from maxtext.experimental.mpmd.jax import pathways
from maxtext.experimental.mpmd.jax import testing
from maxtext.experimental.mpmd.jax import xprof_align


# The zero-bubble schedules' contract on a TPU's compiler, measured on a tpu7x-8 (TPU7x; jax 0.12.0.1; McJAX with libtpu
# 0.0.50.1 and local docker Pathways 20261117) at SplitBackwardOnTpu's emb 1024 (two seeds) and on OnTpu's TINY.  A
# chunk's backward cut into I and W -- or the fused last chunk cut into AI and W -- is not the program it is cut from
# bit for bit there, as it is on CPU: XLA:TPU fuses each half by itself and, under its default options, keeps bf16
# intermediates at higher precision across the fusions it makes (excess precision).  Under the default options every
# output leaf, dx and each gradient, is within TPU_SPLIT_DEFAULT_TOL of the fused program's, relative to the leaf's
# largest value (seen: up to 1.14%, a few bf16 roundings).  With excess precision off (testing.NO_EXCESS_PRECISION) the
# halves were bit for bit on that tpu7x-8 -- dx, the loss and every gradient -- but for MLA's q_norm and kv_norm scales
# (up to 1.46%) and the sum of squares the chunk's own reduce-scatter adds over its gradients (up to 2.5e-4); on MaxText
# CI's tpu7x-8 runner dx came out 8.5e-4 and a post-attention RMSNorm scale 7.2e-3 apart.  So with it off every leaf is
# held to TPU_SPLIT_NEP_TOL, an RMSNorm scale (a ['scale'] leaf) to TPU_SPLIT_NORM_TOL and that sum of squares to
# TPU_SPLIT_SUMSQ_TOL.  SplitBackwardOnTpu runs on TPU7x only: on a v6e MaxText's SparseCore unsort kernel takes emb
# 2048, not its 1024 (tpu7x_only), and the contract is unmeasured there.  The pipeline, zbh1 / zbh2 against 1F1B: the
# first loss bit for bit (the same forward programs on the same weights; not where the last chunk splits, whose loss its
# AI computes: about 2.9e-6 apart), each loss within ZB_TPU_LOSS_RTOL and each gradient norm within ZB_TPU_GNORM_RTOL
# (OnTpu's TINY over three warmup steps: up to 4.0e-4 and 6.8e-3, the latter Pathways' at four stages with the last
# chunk split, the AdamW updates carrying the gradients' last bits into the next step); zbh2 is zbh1 bit for bit (the
# same programs, each chunk's gradients added in microbatch order), and at two stages, where nothing splits, both are
# 1F1B bit for bit.  Each bound is 2.5 to 5 times the largest seen on either backend.
TPU_SPLIT_DEFAULT_TOL = 0.03
TPU_SPLIT_NEP_TOL = 0.01
TPU_NORM_SCALE = "['scale']"
TPU_SPLIT_NORM_TOL = 0.04
TPU_SPLIT_SUMSQ_TOL = 1e-3


def tpu_split_tol(name, mode):
  """The TPU contract of a split chunk against the program it is cut from (ds_ep_test.check_split's and
  check_split_last's `tol`): under XLA's default options every leaf within TPU_SPLIT_DEFAULT_TOL; with excess
  precision off every leaf within TPU_SPLIT_NEP_TOL, an RMSNorm scale within TPU_SPLIT_NORM_TOL and the sum of squares
  over the gradients ('sumsq', rs_self's) within TPU_SPLIT_SUMSQ_TOL."""
  if mode == "default":
    return TPU_SPLIT_DEFAULT_TOL
  if name.endswith(TPU_NORM_SCALE):
    return TPU_SPLIT_NORM_TOL
  return TPU_SPLIT_SUMSQ_TOL if name == "sumsq" else TPU_SPLIT_NEP_TOL


def tpu7x_only(kinds):
  """Why SplitBackwardOnTpu does not run on devices of these device_kinds, else None: it is measured on TPU7x only,
  and on a v6e MaxText's SparseCore unsort (ragged_gather_reduce_v2) asserts num_row_partitions <= num_simd_lanes at
  its emb 1024 (16 > 8; emb 2048 would take 8)."""
  kinds = sorted(set(kinds))
  if kinds == ["TPU7x"]:
    return None
  return (
      f"measured on TPU7x only, not {kinds}: on a v6e MaxText's SparseCore unsort kernel asserts num_row_partitions <= "
      "num_simd_lanes at this emb 1024 (16 > 8), and the split's contract is unmeasured there"
  )


@dataclasses.dataclass
class Client:
  """A jax client as pathways reads one: its runtime type and platform version."""

  runtime_type: str = "proxy/pathways"
  platform_version: str = "Pathways\ncl/42"


@dataclasses.dataclass(frozen=True)
class Dev:
  id: int
  client: object = None


@contextlib.contextmanager
def modules(**mods):
  """sys.modules with `mods` in place of those names for the block (dots as '__'), and only those restored after:
  mock.patch.dict on sys.modules would drop every module first imported inside the block, and the next import of jax
  then loads jaxlib's extension a second time (absl aborts the process)."""
  mods = {k.replace("__", "."): v for k, v in mods.items()}
  saved = {k: sys.modules[k] for k in mods if k in sys.modules}
  sys.modules.update(mods)
  try:
    yield
  finally:
    for k in mods:
      if k in saved:
        sys.modules[k] = saved[k]
      else:
        sys.modules.pop(k, None)


@contextlib.contextmanager
def env(**kv):
  """os.environ with `kv` set (a None value unset) for the block."""
  with mock.patch.dict(os.environ):
    for k, v in kv.items():
      if v is None:
        os.environ.pop(k, None)
      else:
        os.environ[k] = v
    yield


# The classes that run on every PR alone share one CI worker (xdist_group): a worker that enters another test module
# clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.  The classes
# with scheduled tests are left to spread over the workers, so that a scheduled run does not serialize them.
@pytest.mark.xdist_group(name="pathways_test.every_pr")
class Mode(unittest.TestCase):
  """Which process and which devices are Pathways', asked without starting a backend."""

  def test_is_proxy(self):
    """'proxy' the first of JAX_PLATFORMS's platforms, the one jax makes its default backend: what Pipeline then
    finds its devices to be (is_proxy_device).  Further down the list another platform's devices are the default."""
    for platforms, want in (
        ("proxy", True),
        ("proxy,cpu", True),
        (" Proxy ,cpu", True),
        ("cpu,proxy", False),
        ("cpu", False),
        ("tpu", False),
        ("", False),
        ("proxyish", False),
    ):
      with self.subTest(platforms=platforms), env(JAX_PLATFORMS=platforms):
        self.assertEqual(pathways.is_proxy(platforms), want)
        self.assertEqual(pathways.is_proxy(), want)
    with env(JAX_PLATFORMS=None):
      self.assertFalse(pathways.is_proxy())

  def test_is_proxy_device(self):
    """By the device's client: 'proxy/pathways' through the IFRT proxy, 'pjrt_ifrt' on a TPU VM's own client."""
    self.assertTrue(pathways.is_proxy_device(Dev(0, Client())))
    self.assertFalse(pathways.is_proxy_device(Dev(0, Client(runtime_type="pjrt_ifrt"))))
    self.assertFalse(pathways.is_proxy_device(Dev(0)))
    self.assertFalse(pathways.is_proxy_device(object()))

  def test_multi_controller(self):
    """The one rule for the pipeline's multi-controller logic: several processes (jax.process_count() > 1) -- not
    this test's one process, never Pathways' one client (a proxy reporting several processes is refused); a device
    set by its processes, the IFRT proxy's devices one client's without a look at the others."""
    self.assertFalse(pathways.multi_controller())
    with env(JAX_PLATFORMS="proxy"):
      self.assertFalse(pathways.multi_controller())
    with mock.patch.object(jax, "process_count", lambda: 4):
      self.assertTrue(pathways.multi_controller())
      with env(JAX_PLATFORMS="proxy"), self.assertRaisesRegex(RuntimeError, r"\(Pathways\) reports 4 processes"):
        pathways.multi_controller()
    hosts = [types.SimpleNamespace(process_index=q) for q in (0, 0, 1)]
    self.assertFalse(pathways.multi_controller(hosts[:2]))
    self.assertTrue(pathways.multi_controller(iter(hosts[1:])))
    self.assertFalse(pathways.multi_controller([]))
    self.assertFalse(pathways.multi_controller([Dev(0, Client()), object()]))  # the second never looked at


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class Initialize(unittest.TestCase):
  """pathwaysutils.initialize() once, under JAX_PLATFORMS=proxy only, before any backend use -- or, where the
  backends are up already, its profiler patch and its cache switch alone (its backend factory would raise), and only
  on the IFRT proxy's devices."""

  def setUp(self):
    self.calls = []
    pw = types.ModuleType("pathwaysutils")
    pw.initialize = lambda: self.calls.append("initialize")
    prof = types.ModuleType("pathwaysutils.profiling")
    prof.monkey_patch_jax = lambda: self.calls.append("monkey_patch_jax")
    pw.profiling = prof
    self.enterContext(modules(pathwaysutils=pw, pathwaysutils__profiling=prof))
    self.enterContext(mock.patch.object(pathways, "_initialized", False))

  def test_off_proxy_nothing(self):
    with env(JAX_PLATFORMS="cpu"):
      self.assertFalse(pathways.initialize())
    self.assertEqual(self.calls, [])

  def test_once_under_proxy(self):
    from jax._src import xla_bridge  # pylint: disable=import-outside-toplevel

    with env(JAX_PLATFORMS="proxy"), mock.patch.object(xla_bridge, "backends_are_initialized", lambda: False):
      self.assertTrue(pathways.initialize())
      self.assertTrue(pathways.initialize())
    self.assertEqual(self.calls, ["initialize"])

  def test_backends_up_already(self):
    from jax._src import xla_bridge  # pylint: disable=import-outside-toplevel

    updates = []
    with (
        env(JAX_PLATFORMS="proxy"),
        mock.patch.object(xla_bridge, "backends_are_initialized", lambda: True),
        mock.patch.object(jax, "devices", lambda: [Dev(0, Client())]),
        mock.patch.object(jax.config, "update", lambda k, v: updates.append((k, v))),
    ):
      self.assertTrue(pathways.initialize())
    self.assertEqual(self.calls, ["monkey_patch_jax"])
    self.assertEqual(updates, [("jax_enable_compilation_cache", False)])

  def test_backends_up_on_other_devices_refused(self):
    """JAX_PLATFORMS=proxy, but the backends came up before initialize() on devices that are not the IFRT proxy's
    (runtime type 'pjrt_ifrt': a TPU VM's own client's, or this CPU session's): a RuntimeError, and jax's profiler
    left alone -- patched, it sent every trace of this process to Pathways workers it has none of."""
    from jax._src import xla_bridge  # pylint: disable=import-outside-toplevel

    updates = []
    with (
        env(JAX_PLATFORMS="proxy"),
        mock.patch.object(xla_bridge, "backends_are_initialized", lambda: True),
        mock.patch.object(jax, "devices", lambda: [Dev(0, Client(runtime_type="pjrt_ifrt"))]),
        mock.patch.object(jax.config, "update", lambda k, v: updates.append((k, v))),
    ):
      with self.assertRaisesRegex(RuntimeError, r"^JAX_PLATFORMS=proxy, but .* not the IFRT proxy's \('pjrt_ifrt'\)"):
        pathways.initialize()
    self.assertEqual((self.calls, updates, pathways._initialized), ([], [], False))  # pylint: disable=protected-access

  def test_without_pathwaysutils_a_warning(self):
    with env(JAX_PLATFORMS="proxy"), modules(pathwaysutils=None):
      with testing.assert_warns_regex(self, RuntimeWarning, r"without pathwaysutils .* a profile records no"):
        self.assertTrue(pathways.initialize())


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class Transport(unittest.TestCase):
  """check_transport: the relay and xfer move arrays between processes, which a Pathways run has none of -- a
  ValueError saying so and naming the two transports it takes; any other transport passes."""

  def test_check_transport(self):
    for transport in ("relay", "xfer"):
      with (
          self.subTest(transport=transport),
          self.assertRaisesRegex(
              ValueError,
              rf"^--transport {transport}: under Pathways \(JAX_PLATFORMS=proxy\) one client process drives every "
              r"device, .*: use --transport native \(.*\) or ppermute \(collective-permute programs\)$",
          ),
      ):
        pathways.check_transport(transport)
    for transport in ("native", "ppermute"):
      self.assertIsNone(pathways.check_transport(transport))


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class FlagSets(unittest.TestCase):
  """The libtpu flag sets (libtpu_flags/<set>.flags) and the flags a Pathways run gives its servers: read_flag_set,
  server_flags (a set's flags, the launchers' MPMD flags, then extra ones, each flag once, a later value in the
  earlier one's place), joined and server_args (one argument value, which xpk splits on ' '), client_flags_note, and
  main, the `flags` command line that prints them."""

  def test_read_flag_set(self):
    """A set's flags in file order -- '#' starting a comment, any whitespace between flags, as the launchers read a
    set -- and the sets the directory holds; a name that is no set, or that leaves the directory, is a ValueError
    listing the sets.  A directory of its own here, then the package's three."""
    d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    with open(f"{d}/mine.flags", "w", encoding="utf-8") as f:
      f.write("# a comment line\n--xla_a=1 --xla_b=2  # two on a line\n\n\t--xla_c=x#y\n#--xla_off=1\n")
    with open(f"{d}/notes.txt", "w", encoding="utf-8") as f:
      f.write("--xla_not_a_set=1\n")
    with mock.patch.object(pathways, "flags_dir", lambda: d):
      self.assertEqual(pathways.flag_sets(), ["mine"])
      self.assertEqual(pathways.read_flag_set("mine"), ["--xla_a=1", "--xla_b=2", "--xla_c=x"])
      for bad in ("notes", "missing", "../mine", ""):
        with (
            self.subTest(bad=bad),
            self.assertRaisesRegex(ValueError, r"^no libtpu flag set .*: the sets are \['mine'\]"),
        ):
          pathways.read_flag_set(bad)
    self.assertEqual(pathways.flag_sets(), ["tpu7x", "v5p", "v5p_fsdp_extra"])
    self.assertEqual(len(pathways.read_flag_set("tpu7x")), 30)

  def test_a_set_by_its_name_and_extra_flags_as_one_string(self):
    """None is no set and any other name must be one: '' is refused (it was taken for none).  `extra` may be one
    string of flags (it was walked a character at a time: "'x' is not a flag")."""
    self.assertEqual(pathways.server_flags(None), list(pathways.MPMD_FLAGS))
    with self.assertRaisesRegex(ValueError, r"^no libtpu flag set '': the sets are \['tpu7x', "):
      pathways.server_flags("")
    mpmd = list(pathways.MPMD_FLAGS)
    self.assertEqual(pathways.server_flags(None, "--xla_a=1  --xla_b=2"), mpmd + ["--xla_a=1", "--xla_b=2"])
    self.assertEqual(pathways.server_flags(None, ["--xla_a=1 --xla_b=2", "--xla_a=3"]), mpmd + ["--xla_a=3", "--xla_b=2"])

  def test_each_flag_once_the_last_value_in_its_place(self):
    vmem = "--xla_tpu_scoped_vmem_limit_kib=32768"
    flags = pathways.server_flags("tpu7x", [vmem, "--xla_new=1 --xla_newer=2"])
    names = [f.split("=")[0] for f in flags]
    self.assertEqual(len(names), len(set(names)))
    self.assertEqual(flags[1], vmem)
    self.assertEqual(flags[-2:], ["--xla_new=1", "--xla_newer=2"])
    with self.assertRaisesRegex(ValueError, "'xla_x=1' is not a flag"):
      pathways.server_flags(None, ["xla_x=1"])
    with self.assertRaisesRegex(ValueError, r"no libtpu flag set 'tpu9': the sets are \['tpu7x', 'v5p'"):
      pathways.server_flags("tpu9")
    with self.assertRaisesRegex(ValueError, "no libtpu flag set"):
      pathways.read_flag_set("../libtpu_flags/tpu7x")

  def test_one_value_xpk_splits_on_single_spaces(self):
    """xpk splits each --custom-pathways-*-args value on ' ' (its pathways workload template): single spaces, no
    empty token, no flag holding whitespace; the same value for the proxy server, the resource manager and the
    workers."""
    value = pathways.joined(pathways.server_flags("tpu7x", ["  --xla_a=1   --xla_b=2 "]))
    self.assertEqual(value, value.strip())
    self.assertNotIn("  ", value)
    self.assertTrue(all(value.split(" ")))
    self.assertEqual(value.split(" "), value.split())
    args = pathways.server_args(value.split())
    self.assertEqual(list(args), list(pathways.SERVER_OPTIONS))
    self.assertEqual(set(args.values()), {value})
    for bad in ([""], ["--xla_a=1 --xla_b=2"], ["--xla_a=1\t"]):
      with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "empty or holding whitespace"):
        pathways.joined(bad)

  def test_command_line(self):
    """`flags SET` prints the flags as one argument value, `--xpk` xpk's three options; `none` is no set, and a set
    that does not exist, or an --extra word that is no flag, stops it, saying why."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      got = pathways.main(["flags", "v5p", "--extra=--xla_x=1"])
      pathways.main(["flags", "none", "--xpk"])
    line, xpk = out.getvalue().splitlines()
    self.assertEqual(line.split(" "), pathways.server_flags("v5p", ["--xla_x=1"]))
    self.assertEqual(got, line.split(" "))
    self.assertEqual(xpk, " ".join(f"{o}={pathways.MPMD_FLAGS[0]}" for o in pathways.SERVER_OPTIONS))
    with self.assertRaisesRegex(SystemExit, "pathways flags: no libtpu flag set 'v4'"):
      pathways.main(["flags", "v4"])
    with self.assertRaisesRegex(SystemExit, "pathways flags: 'xla_x=1' is not a flag"):
      pathways.main(["flags", "none", "--extra=--xla_y=1 xla_x=1"])

  def test_client_flags_note(self):
    """Under Pathways the client's LIBTPU_INIT_ARGS configures no compiler: a note where it holds more than jax's own
    launch-barrier flag (jax's cloud TPU init adds that one wherever libtpu is installed)."""
    self.assertIsNone(pathways.client_flags_note(""))
    self.assertIsNone(pathways.client_flags_note(" --xla_tpu_use_enhanced_launch_barrier=true"))
    note = pathways.client_flags_note(pathways.joined(pathways.server_flags("tpu7x")))
    self.assertRegex(note, r"^note: LIBTPU_INIT_ARGS sets 31 flag\(s\) in this client: .* reach no compiler")


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class DeviceMemory(unittest.TestCase):
  """A device's memory as the pipeline and mem_probe ask for it: memory_stats -- d.memory_stats(), or why the
  backend keeps none (through the IFRT proxy it raises) -- and hbm_bytes, the HBM by device kind that stands in for
  a bytes_limit there.  Devices faked."""

  def test_memory_stats(self):
    """The device's statistics ({} for none: CPU's), else {} and why: through the IFRT proxy jax raises
    (INVALID_ARGUMENT), said in one line of at most 160 characters."""

    class Proxied:

      def memory_stats(self):
        raise RuntimeError("INVALID_ARGUMENT: MemoryStats is only supported for addressable PjRt devices.")

    class Cpu:

      def memory_stats(self):
        return None

    class Reports:

      def memory_stats(self):
        return {"bytes_limit": 5 * 2**30}

    class Verbose:

      def memory_stats(self):
        raise RuntimeError("INVALID_ARGUMENT:\n  " + "x" * 300)

    self.assertEqual(pathways.memory_stats(Cpu()), ({}, None))
    self.assertEqual(pathways.memory_stats(Reports()), ({"bytes_limit": 5 * 2**30}, None))
    stats, why = pathways.memory_stats(Proxied())
    self.assertEqual(stats, {})
    self.assertEqual(why, "RuntimeError: INVALID_ARGUMENT: MemoryStats is only supported for addressable PjRt devices.")
    self.assertEqual(pathways.memory_stats(Verbose()), ({}, "RuntimeError: " + ("INVALID_ARGUMENT: " + "x" * 300)[:160]))

  def test_hbm_bytes(self):
    """By device kind: the TPU7x entry the bytes_limit libtpu 0.0.50.1 reports on a tpu7x-8, v5p's under both its
    names (libtpu's 'TPU v5', Pathways' 'TPU v5p'), None for a kind not in the table."""
    self.assertEqual(pathways.hbm_bytes("TPU7x"), 101_724_450_816)
    self.assertEqual(pathways.hbm_bytes("TPU v5p"), pathways.hbm_bytes("TPU v5"))
    self.assertIsNone(pathways.hbm_bytes("cpu"))


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class TraceSession(unittest.TestCase):
  """pathways.trace, a profile under Pathways: gs:// only (check_trace_dir), pathwaysutils' start_trace with
  max_num_hosts and the profiler options, a settle, the body, stop_trace whatever way the body ends -- a trace that
  does not start or does not stop a TraceError; and session_id, the name jax and pathwaysutils give a session.
  pathwaysutils faked (`modules`), the settle recorded instead of slept."""

  def setUp(self):
    self.calls = []
    prof = types.ModuleType("pathwaysutils.profiling")
    prof.start_trace = lambda d, profiler_options=None, max_num_hosts=1: self.calls.append(
        ("start", d, profiler_options, max_num_hosts)
    )
    prof.stop_trace = lambda: self.calls.append(("stop",))
    pw = types.ModuleType("pathwaysutils")
    pw.profiling = prof
    self.enterContext(modules(pathwaysutils=pw, pathwaysutils__profiling=prof))
    self.enterContext(mock.patch.object(pathways.time, "sleep", lambda s: self.calls.append(("sleep", s))))

  def test_gs_only(self):
    for bad in ("/tmp/xprof", "xprof", "gcs://b/x", ""):
      with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "under Pathways a trace goes to a gs:// directory"):
        with pathways.trace(bad):
          pass
    self.assertEqual(self.calls, [])
    pathways.check_trace_dir("gs://bucket/traces/run")

  def test_start_settle_body_stop(self):
    opts = object()  # the profiler options, passed on as they are
    with pathways.trace("gs://b/t", opts, max_num_hosts=3):
      self.calls.append(("body",))
    self.assertEqual(
        self.calls, [("start", "gs://b/t", opts, 3), ("sleep", pathways.TRACE_SETTLE_S), ("body",), ("stop",)]
    )
    self.calls.clear()
    with self.assertRaisesRegex(RuntimeError, "boom"), pathways.trace("gs://b/t"):
      raise RuntimeError("boom")
    self.assertEqual([c[0] for c in self.calls], ["start", "sleep", "stop"])

  def test_session_id(self):
    """A session's name as jax and pathwaysutils make one: XProf sorts the sessions of a logdir by it."""
    self.assertRegex(pathways.session_id(), r"^\d{4}_\d\d_\d\d_\d\d_\d\d_\d\d$")

  def test_failures_are_trace_errors(self):
    """A trace that does not start (the body never runs, nothing to stop) or does not stop is a TraceError, which
    main records and goes on from; the body's own error stays its own, a failed stop a note on it."""
    prof = sys.modules["pathwaysutils.profiling"]

    def boom(*a, **kw):
      raise RuntimeError("no such bucket")

    with mock.patch.object(prof, "start_trace", boom):
      with self.assertRaisesRegex(pathways.TraceError, r"did not start \(RuntimeError: no such bucket\)"):
        with pathways.trace("gs://b/t"):
          self.calls.append(("body",))
    self.assertEqual(self.calls, [])
    with mock.patch.object(prof, "stop_trace", boom):
      with self.assertRaisesRegex(pathways.TraceError, r"did not stop \(RuntimeError: no such bucket\)"):
        with pathways.trace("gs://b/t"):
          self.calls.append(("body",))
      self.assertEqual([c[0] for c in self.calls], ["start", "sleep", "body"])
      with self.assertRaisesRegex(ValueError, "the body's") as cm, pathways.trace("gs://b/t"):
        raise ValueError("the body's")
    self.assertEqual(cm.exception.__notes__, ["and stopping the Pathways trace failed: RuntimeError: no such bucket"])
    with modules(pathwaysutils=None, pathwaysutils__profiling=None):
      with self.assertRaisesRegex(pathways.TraceError, "needs pathwaysutils"), pathways.trace("gs://b/t"):
        pass


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class ProbeTraceDir(unittest.TestCase):
  """Before anything starts, main writes an object into the --profile directory and deletes it: a trace into a
  directory the client cannot write -- a bucket that does not exist -- never stops, and leaves the proxy refusing
  the next clients.  Local directories stand in for gs:// (xprof_align's I/O takes either)."""

  def test_written_and_deleted(self):
    d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    seen = []
    write = xprof_align.write_bytes
    with mock.patch.object(xprof_align, "write_bytes", lambda p, b: (seen.append(p), write(p, b))):
      pathways.probe_trace_dir(d + "/")
    self.assertEqual(len(seen), 1)
    self.assertEqual(os.path.dirname(seen[0]), d)
    self.assertRegex(os.path.basename(seen[0]), r"^\.mpmd_write_probe\.\d+\.\d+$")
    self.assertEqual(os.listdir(d), [])

  def test_unwritable_is_an_error(self):
    with self.assertRaisesRegex(ValueError, r"--profile /proc/x: this client cannot write there \(\w+Error: .*hang"):
      pathways.probe_trace_dir("/proc/x")

  def test_an_empty_path_is_refused(self):
    """'' or whitespace names no directory: a ValueError before any write (the probe went to
    /.mpmd_write_probe.*, into the root directory, or into a directory '   ' in the working directory)."""
    written = []
    with mock.patch.object(xprof_align, "write_bytes", lambda path, data: written.append(path)):
      for path in ("", "   ", "\t"):
        with self.subTest(path=path), self.assertRaisesRegex(ValueError, r"^--profile '.*': no directory"):
          pathways.probe_trace_dir(path)
    self.assertEqual(written, [])

  def test_a_url_without_bucket_is_refused(self):
    """A gs:// URL that names no bucket -- gs://, gs:///traces/run (`gs://$BUCKET/...` with BUCKET unset) -- is a
    ValueError that says so, before any write (check_bucket); check_trace_dir refuses it too.  (The probe joined gs://
    into gs:/.mpmd_write_probe.*, a local name: it wrote a directory gs: in the working directory and passed, and
    gs:///x failed on google-cloud-storage's IndexError, 'string index out of range'.)"""
    d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(d)
    written = []
    write = xprof_align.write_bytes

    def local_only(path, data):  # no gs:// write leaves the test
      written.append(path)
      if path.startswith("gs://"):
        raise RuntimeError("no storage in this test")
      write(path, data)

    with mock.patch.object(xprof_align, "write_bytes", local_only):
      for path in ("gs://", "gs:///", "gs:////", "gs:///x", "gs:///traces/run"):
        for check in (pathways.probe_trace_dir, pathways.check_trace_dir):
          with self.subTest(path=path, check=check.__name__):
            with self.assertRaises(ValueError) as cm:
              check(path)
            self.assertEqual(str(cm.exception), f"--profile {path}: no bucket name (gs://BUCKET/...)")
    self.assertEqual((written, os.listdir(d)), ([], []))
    with self.assertRaisesRegex(ValueError, r"^--json gs:///run\.json: no bucket name"):
      pathways.check_bucket("gs:///run.json", "--json")
    for path in ("gs://b", "gs://b/traces/run", "/tmp/x", ""):
      pathways.check_bucket(path)

  def test_storage_error_in_one_line(self):
    """A google.api_core error, whose str() is the response's whole JSON body, as its HTTP status and the service's
    message (storage_error), in the probe's error too; anything else as its type and text."""
    from google.api_core.exceptions import NotFound  # pylint: disable=import-outside-toplevel

    body = {"error": {"code": 404, "message": "The specified bucket does not exist.", "errors": [{"reason": "notFound"}]}}
    e = NotFound(
        f"404 POST https://storage.googleapis.com/upload/storage/v1/b/b/o?uploadType=multipart: {json.dumps(body)}",
        response=types.SimpleNamespace(json=lambda: body),
    )
    self.assertEqual(pathways.storage_error(e), "NotFound 404: The specified bucket does not exist.")
    self.assertEqual(pathways.storage_error(OSError(5, "I/O\nerror")), "OSError: [Errno 5] I/O error")

    def write(path, data):
      raise e

    with (
        mock.patch.object(xprof_align, "write_bytes", write),
        self.assertRaisesRegex(
            ValueError,
            r"^--profile gs://b/t: this client cannot write there \(NotFound 404: The specified bucket does not "
            r"exist\.\); a trace into it would hang when it stops",
        ),
    ):
      pathways.probe_trace_dir("gs://b/t")

  def test_unchecked_and_undeleted_warn(self):
    """Without google-cloud-storage nothing is checked, and a probe that cannot be deleted stays: warnings only."""

    def no_storage(path, data):
      raise ImportError("No module named 'google.cloud.storage'")

    with mock.patch.object(xprof_align, "write_bytes", no_storage):
      with testing.assert_warns_regex(self, RuntimeWarning, r"not checked that this client can write there"):
        pathways.probe_trace_dir("gs://b/t")
    d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    with mock.patch.object(xprof_align, "delete", lambda path: os.stat("/proc/x")):
      with testing.assert_warns_regex(self, RuntimeWarning, r"could not delete the write probe .*FileNotFoundError"):
        pathways.probe_trace_dir(d)
    self.assertEqual(len(os.listdir(d)), 1)


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class DescribeMode(unittest.TestCase):
  """describe: the mode as a run's provenance records it -- the client's runtime type, the server's build in one
  line, the image the launcher names (MPMD_PATHWAYS_IMAGE: the client cannot see it) -- of the client given, else of
  jax's devices' client (faked here)."""

  def test_describe(self):
    with env(MPMD_PATHWAYS_IMAGE=None):
      self.assertEqual(
          pathways.describe(Client()), {"backend": "proxy/pathways", "server": "Pathways cl/42", "image": None}
      )
      self.assertEqual(pathways.describe(object()), {"backend": "?", "server": "?", "image": None})
      with mock.patch.object(jax, "devices", lambda: [Dev(0, Client(platform_version="Pathways\n  cl/43 "))]):
        self.assertEqual(pathways.describe()["server"], "Pathways cl/43")
    for image, want in (("", None), ("20261124-jax_0.12.0.1", "20261124-jax_0.12.0.1")):
      with self.subTest(image=image), env(MPMD_PATHWAYS_IMAGE=image):
        self.assertEqual(pathways.describe(Client())["image"], want)


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class SplitTpuContract(unittest.TestCase):
  """tpu_split_tol, the split's TPU contract, and tpu7x_only, which keeps SplitBackwardOnTpu to TPU7x (MaxText's v6e-4
  runners hit the SparseCore unsort kernel's row-partition assert at its emb 1024).  No devices."""

  def test_tolerances(self):
    want = {
        ("dx", "default"): TPU_SPLIT_DEFAULT_TOL,
        ("['layers']['post_self_attention_layer_norm']['scale']", "default"): TPU_SPLIT_DEFAULT_TOL,
        ("dx", "no excess precision"): TPU_SPLIT_NEP_TOL,
        ("['layers']['moe']['wi_0']", "no excess precision"): TPU_SPLIT_NEP_TOL,
        ("['layers']['post_self_attention_layer_norm']['scale']", "no excess precision"): TPU_SPLIT_NORM_TOL,
        ("['layers']['self_attention']['q_norm']['scale']", "no excess precision"): TPU_SPLIT_NORM_TOL,
        ("sumsq", "no excess precision"): TPU_SPLIT_SUMSQ_TOL,
    }
    self.assertEqual({k: tpu_split_tol(*k) for k in want}, want)
    # what MaxText CI's tpu7x-8 runner gave with excess precision off, inside the bounds
    self.assertLessEqual(8.5e-4, tpu_split_tol("dx", "no excess precision"))
    self.assertLessEqual(7.3e-3, tpu_split_tol("['layers']['post_self_attention_layer_norm']['scale']", "nep"))

  def test_tpu7x_only(self):
    self.assertIsNone(tpu7x_only(["TPU7x"] * 8))
    for kinds in (["TPU v6 lite"] * 4, ["TPU v5"] * 4, ["TPU7x", "TPU v6 lite"]):
      with self.subTest(kinds=kinds):
        self.assertRegex(tpu7x_only(kinds), r"^measured on TPU7x only, not \[.*\]: on a v6e")
    devices = [types.SimpleNamespace(id=i, device_kind="TPU v6 lite") for i in range(4)]
    with (
        mock.patch.object(testing, "tpu_devices", lambda: devices),
        mock.patch.object(testing, "require_tpu", lambda *a, **k: None),
        self.assertRaisesRegex(unittest.SkipTest, r"^measured on TPU7x only, not \['TPU v6 lite'\]"),
    ):
      SplitBackwardOnTpu.setUpClass()


@pytest.mark.tpu_only
@pytest.mark.tpu7x_only
@pytest.mark.scheduled_only
class SplitBackwardOnTpu(unittest.TestCase):
  """ds_ep_test.SplitBackward's benchmark chunk (its test_megablox) on a TPU's own compiler -- one MoE layer on
  megablox and the ragged sort, tokamax splash, bf16, on one FSDP 2 x EP 2 stage of 4 devices -- at emb 1024 (MaxText's
  SparseCore unsort kernel, ragged_gather_reduce_v2, asserts num_row_partitions <= num_simd_lanes on TPU7x below that:
  32 > 16 at tiny()'s emb 256 and at 512), in this process (a TPU VM's client or Pathways'): its backward cut into I
  and W (ds_ep.ChunkPrograms.build_split) against bwd, bwda and the B part with rs_self by the TPU contract
  (ds_ep_test.check_split with `tpu_split_tol`: within TPU_SPLIT_DEFAULT_TOL under XLA's default options, within
  TPU_SPLIT_NEP_TOL with excess precision off, RMSNorm scales within TPU_SPLIT_NORM_TOL), and W the weight gradients'
  share of the flops.  The contract the zero-bubble schedules' TPU runs start from: CPU's bit equality says nothing of
  how a TPU's XLA fuses the halves.  scheduled_only, and on TPU7x only (tpu7x_only): measured on tpu7x-8s only."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    testing.require_tpu(len(testing.tpu_devices()) >= 4, "TPU devices, 4 or more")
    why = tpu7x_only(d.device_kind for d in testing.tpu_devices())
    if why:
      raise unittest.SkipTest(why)

  @staticmethod
  def config():
    """ds_ep_test.tiny()'s three layers on FSDP 2 x EP 2 at emb 1024, the width TPU7x's SparseCore unsort takes."""
    from tests.unit.mpmd_test import ds_ep_test  # pylint: disable=import-outside-toplevel

    scfg = ds_ep_test.tiny(layers=3, fsdp=2, ep=2)
    return dataclasses.replace(scfg, model=scfg.model.replace(emb_dim=1024))

  def test_megablox(self):
    from maxtext.experimental.mpmd.jax import ds_ep  # pylint: disable=import-outside-toplevel
    from tests.unit.mpmd_test import ds_ep_test  # pylint: disable=import-outside-toplevel

    ds_ep_test.check_split(self, self.config(), ds_ep.ChunkSpec(1, (1,), False, False, 0), tol=tpu_split_tol)

  def test_last_chunk(self):
    """The fused last chunk on the same kernels cut into AI and W (ds_ep.ChunkPrograms.build_split_last) against fb
    and fba (ds_ep_test.check_split_last) by the same contract: --zb-split-last's on a TPU's compiler."""
    from maxtext.experimental.mpmd.jax import ds_ep  # pylint: disable=import-outside-toplevel
    from tests.unit.mpmd_test import ds_ep_test  # pylint: disable=import-outside-toplevel

    ds_ep_test.check_split_last(self, self.config(), ds_ep.ChunkSpec(2, (2,), False, True, 0), tol=tpu_split_tol)


if __name__ == "__main__":
  unittest.main()
