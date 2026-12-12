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
import errno
import glob
import inspect
import io
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import jax
import numpy as np
import pytest

from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from tests.unit.mpmd_test import multihost_test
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
ZB_TPU_LOSS_RTOL = 2e-3
ZB_TPU_GNORM_RTOL = 2e-2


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


# MaxText's tests/conftest.py compiles a pytest session's programs on TPUs at XLA's lowest effort, jax_optimization_level
# O0 (`_tpu_test_compiler_defaults`, unless JAX_OPTIMIZATION_LEVEL is set); the pipeline compiles at XLA's default
# ('UNKNOWN').  Two programs of the same math that a TPU compiles bit for bit at the default effort need not be at O0:
# there XLA fuses them otherwise, and a bf16 reduction it tiles otherwise rounds otherwise, excess precision off or on.
def default_effort():
  """Does this process compile at XLA's default effort (jax_optimization_level 'UNKNOWN'), as the pipeline does -- not
  at the O0 that MaxText's tests/conftest.py sets for a pytest session on TPUs?"""
  return getattr(jax.config, "jax_optimization_level", "UNKNOWN") == "UNKNOWN"


def tie_outputs(p, j, opts):
  """Program j of pipeline p (an FSDP tie's, p.fsdp_ties, or its untied twin's) compiled with `opts` and run as
  ds_ep_test.program_outputs runs it, on random arguments of seed 7 -> [(path, host array, whether a hosted gather
  returns it)], in its outputs' order: its fused last chunk's part's -- dx, the gradients, the loss -- then one output
  a gather part (a tied program holds that part and gather parts only: ds_ep.compose)."""
  from tests.unit.mpmd_test import ds_ep_test  # pylint: disable=import-outside-toplevel

  op = p.ops()[j]
  av = p._desc_avals(op.c, op.desc)  # pylint: disable=protected-access
  f = p.progs[op.c].program(op.desc).lower(*av).compile(compiler_options=opts)
  out = f(*ds_ep_test._rand(av, 7))  # pylint: disable=protected-access
  first = len(out) - (len(op.desc) - 1)  # the gather parts' outputs, one each, after the fused last chunk's
  flat = jax.tree_util.tree_flatten_with_path(out)[0]
  return [(jax.tree_util.keystr(k), np.asarray(v), k[0].idx >= first) for k, v in flat]


def tie_differences(got, want, bitwise):
  """A tied program's outputs `got` against its untied twin's `want`, both compiled without excess precision
  (`tie_outputs`' lists) -> [(path, max |diff| over the output's max |value|, its bound)] for each output that differs,
  by the tie's TPU contract: with `bitwise` -- at XLA's default effort, `default_effort` -- every output bit for bit
  (bound 0); else a hosted gather's bit for bit (a gather is a copy whatever the effort) and every other output within
  the split's contract without excess precision (`tpu_split_tol`: an RMSNorm scale's TPU_SPLIT_NORM_TOL, any other's
  TPU_SPLIT_NEP_TOL), two programs of the same math that XLA:TPU fuses otherwise."""
  out = []
  for (path, a, gathered), (path_b, b, _) in zip(got, want, strict=True):
    if path != path_b:
      raise ValueError(f"output {path} against {path_b}")
    if np.array_equal(a, b):
      continue
    a, b = a.astype(np.float64), b.astype(np.float64)
    top = float(np.max(np.abs(b)))
    rel = float(np.max(np.abs(a - b))) / top if top else math.inf
    out.append((path, rel, 0.0 if bitwise or gathered else tpu_split_tol(path, "no excess precision")))
  return out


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


def assert_near_1f1b(t, got, ref, what, same_forward=True):
  """A zero-bubble run's warmup losses and gradient norms (dsp.main's record `got`) against 1F1B's (`ref`) on a TPU:
  every loss within ZB_TPU_LOSS_RTOL and every gradient norm within ZB_TPU_GNORM_RTOL of 1F1B's, relative, and with
  `same_forward` the first loss bit for bit -- the same forward programs on the same weights (not so where the last
  chunk splits: its loss comes from AI, cut from the fused program)."""
  if same_forward:
    t.assertEqual(got["warmup_losses"][0], ref["warmup_losses"][0], f"{what}: the first loss")
  for kind, rtol in (("losses", ZB_TPU_LOSS_RTOL), ("gnorms", ZB_TPU_GNORM_RTOL)):
    a, b = got[f"warmup_{kind}"], ref[f"warmup_{kind}"]
    rel = max(abs(x - y) / abs(y) for x, y in zip(a, b, strict=True))
    t.assertLessEqual(rel, rtol, f"{what}: {kind} {a} against 1F1B's {b}, {rel:.3g} apart")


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


@contextlib.contextmanager
def redirected(k, fd):
  """This process's file descriptor `k` (1 its stdout, 2 its stderr) a copy of `fd` for the block, as a shell's
  `> file` or `2> file` makes it."""
  sys.stdout.flush()
  sys.stderr.flush()
  saved = os.dup(k)
  os.dup2(fd, k)
  try:
    yield
  finally:
    os.dup2(saved, k)
    os.close(saved)


def slices_args(axes=None):
  """multihost_test's two-slice TINY pipeline (`_slices_args`) at `axes` ({'fsdp', 'ep'}; testing.stage_axes, the
  stages the devices there are hold, by default): --layout slices, two stages of fsdp x ep devices each, one a
  slice; MPMD_FAKE_SLICES=2 cuts the devices into the two slices."""
  a = axes or testing.stage_axes()
  return multihost_test.MultiHostTest._slices_args(a["fsdp"], a["ep"])  # pylint: disable=protected-access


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


class ServerFlags(unittest.TestCase):
  """The flags a Pathways run gives its servers: the launchers' LIBTPU_INIT_ARGS, each flag once, as one argument
  value xpk can split on ' '."""

  def test_the_launchers_flags(self):
    """A set's flags and the MPMD flag, in the launchers' order and byte for byte their LIBTPU_INIT_ARGS but its
    trailing space (ds_ep_aot_test.composed, which the Launchers tests hold to the scripts themselves)."""
    from tests.unit.mpmd_test import ds_ep_aot_test as aot  # pylint: disable=import-outside-toplevel

    for name in pathways.flag_sets():
      with self.subTest(name=name):
        self.assertEqual(pathways.read_flag_set(name), aot.flag_set(name))
        self.assertEqual(pathways.joined(pathways.server_flags(name)), aot.composed(aot.flag_set(name)).strip())
    flags = pathways.server_flags("tpu7x")
    self.assertEqual(flags, aot.TPU7X + [aot.MPMD])
    self.assertEqual(len(flags), 31)
    self.assertEqual(pathways.server_flags(None), list(pathways.MPMD_FLAGS))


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


class Devices(unittest.TestCase):
  """The HBM table against ds_ep_aot's topologies, and what ds_ep_pipeline and mem_probe make of a device that keeps
  no memory statistics."""

  def test_hbm_table(self):
    """v6e's and v5p's entries are ds_ep_aot's (DeviceMemory holds the rest of the table)."""
    from maxtext.experimental.mpmd.jax import ds_ep_aot  # pylint: disable=import-outside-toplevel

    self.assertEqual(pathways.hbm_bytes("TPU v6 lite"), ds_ep_aot.TOPOLOGIES["v6e-16"][4])  # a v6e-4's bytes_limit
    self.assertEqual(pathways.hbm_bytes("TPU v5"), ds_ep_aot.TOPOLOGIES["v5p-8"][4])

  def test_peak_hbm_and_mem_probe_through_the_proxy(self):
    """ds_ep_pipeline.peak_hbm leaves out the devices that cannot report (all of them through the proxy: {}), and
    main's line says so; mem_probe prices against the device kind's HBM there, or --hbm-gib's."""
    from maxtext.experimental.mpmd.jax import mem_probe  # pylint: disable=import-outside-toplevel

    class Proxied:
      id, device_kind = 16, "TPU7x"

      def memory_stats(self):
        raise RuntimeError("INVALID_ARGUMENT: MemoryStats is only supported for addressable PjRt devices.")

    class Reports:
      id, device_kind = 3, "TPU7x"

      def memory_stats(self):
        return {"peak_bytes_in_use": 3 * 2**30, "bytes_limit": 5 * 2**30}

    with mock.patch.object(jax, "local_devices", lambda: [Proxied(), Proxied()]):
      self.assertEqual(dsp.peak_hbm(), {})
    with mock.patch.object(jax, "local_devices", lambda: [Reports(), Proxied()]):
      self.assertEqual(dsp.peak_hbm(), {3: 3.0})
    self.assertEqual(dsp.peak_hbm_line({3: 3.0}), "(GiB per device) {3: 3.0}")
    self.assertRegex(dsp.peak_hbm_line({}), r"^not reported: .* \(through the IFRT proxy, Pathways\)")
    self.assertEqual(mem_probe.device_hbm([Reports()]), (5 * 2**30, "bytes_limit"))
    hbm, src = mem_probe.device_hbm([Proxied()])
    self.assertEqual(hbm, 101_724_450_816)
    self.assertIn("pathways.HBM_BYTES", src)
    self.assertEqual(mem_probe.device_hbm([Proxied()], 2.0), (2 * 2**30, "--hbm-gib"))
    Proxied.device_kind = "TPU v9"
    with self.assertRaisesRegex(SystemExit, "give --hbm-gib"):
      mem_probe.device_hbm([Proxied()])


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


class Trace(unittest.TestCase):
  """ds_ep_pipeline's multi-controller profile session, named as pathways.session_id names one."""

  def test_sessions_are_named_in_local_time(self):
    """ds_ep_pipeline's multi-controller --profile names its session as session_id does, in this host's local time
    as jax and pathwaysutils name theirs (shared_profile_session: process 0 names it after the origin it picks, and
    every process takes that name): find_xplane and XProf order a logdir's sessions by name, and one host's then sort
    in time order off UTC too.  (It was named in UTC: in Los Angeles a --distributed capture sorted after a
    one-process capture up to 8 h later.)  Los Angeles time for the test; the distributed client a stub."""
    from jax._src import distributed  # pylint: disable=import-outside-toplevel

    kv = {}
    client = types.SimpleNamespace(
        wait_at_barrier=lambda name, timeout_ms: None,
        key_value_set=kv.__setitem__,
        blocking_key_value_get=lambda key, timeout_ms: kv[key],
    )
    origin = 1795730400 * 10**9  # 2026-11-26 22:00:00 UTC
    saved = os.environ.get("TZ")
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    try:
      if time.localtime(0)[:6] == time.gmtime(0)[:6]:
        self.skipTest("no time zone database: TZ=America/Los_Angeles gives UTC")
      with (
          mock.patch.object(distributed.global_state, "client", client),
          mock.patch.object(dsp.time, "time_ns", lambda: origin + 10_000_000),
      ):
        for pid in (0, 1):  # process 0 names the session, process 1 takes its name
          with self.subTest(process=pid), mock.patch.object(jax, "process_index", return_value=pid):
            self.assertEqual(dsp.shared_profile_session(), ("2026_11_26_14_00_00", origin))
      self.assertEqual(pathways.session_id(origin / 1e9), "2026_11_26_14_00_00")
    finally:
      if saved is None:
        os.environ.pop("TZ", None)
      else:
        os.environ["TZ"] = saved
      time.tzset()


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


class Describe(unittest.TestCase):
  """The mode in ds_ep_pipeline's provenance line."""

  def test_describe_and_provenance_line(self):
    """Provenance under Pathways: the backend, the server's build in one line, the image if the launcher says it --
    and the client's libtpu flags marked as the plan's only."""
    with env(MPMD_PATHWAYS_IMAGE="20261124-jax_0.12.0.1"):
      pw = pathways.describe(Client())
    self.assertEqual(pw["image"], "20261124-jax_0.12.0.1")
    pv = {
        "maxtext": None,
        "mpmd": {"path": "/m", "sha": "abc", "branch": "b"},
        "versions": {"jax": "0.12.0.1"},
        "devices": "8 x TPU7x",
        "LIBTPU_INIT_ARGS": "--x=1",
    }
    self.assertTrue(dsp.provenance_line(pv).endswith("| 8 x TPU7x | LIBTPU_INIT_ARGS='--x=1'"))
    self.assertTrue(
        dsp.provenance_line(dict(pv, pathways=pw)).endswith(
            "| 8 x TPU7x | Pathways: proxy/pathways, server 'Pathways cl/42', image 20261124-jax_0.12.0.1 | client "
            "LIBTPU_INIT_ARGS='--x=1' (planning only)"
        )
    )


class MainUnderProxy(unittest.TestCase):
  """What main refuses or says before it builds anything, with and without Pathways (pathways.initialize stubbed:
  the real one would patch this process's profiler)."""

  def main(self, argv, proxy):
    with mock.patch.object(pathways, "initialize", lambda: proxy):
      return dsp.main(argv)

  def test_profile_goes_to_gs(self):
    with self.assertRaisesRegex(SystemExit, r"--profile /tmp/x: under Pathways a trace goes to a gs:// directory"):
      self.main(["--profile", "/tmp/x"], proxy=True)
    with env(MPMD_PROFILE_HOSTS="0"), self.assertRaisesRegex(SystemExit, r"MPMD_PROFILE_HOSTS='0': a number of hosts"):
      self.main(["--profile", "gs://b/x"], proxy=True)

  def test_profile_hosts_is_pathways_only(self):
    with self.assertRaisesRegex(SystemExit, r"--profile-hosts is Pathways' .* --profile-procs"):
      self.main(["--profile", "/tmp/x", "--profile-hosts", "2"], proxy=False)

  def test_no_distributed_under_proxy(self):
    with (
        env(JAX_PLATFORMS="proxy"),
        self.assertRaisesRegex(SystemExit, r"--distributed: JAX_PLATFORMS=proxy is Pathways"),
    ):
      dsp.init_distributed()

  def test_relay_and_xfer_refused_up_front(self):
    """The relay and xfer move arrays between processes, which a Pathways run has none of: refused before the
    backend starts, pointing to native and ppermute (Pipeline would say they need --distributed, refused too) -- with
    --distributed given as well, the transport's line first, and by mem_probe, which takes main's flags, in the same
    words (both ask pathways.check_transport, through multi_controller_only)."""
    from maxtext.experimental.mpmd.jax import mem_probe  # pylint: disable=import-outside-toplevel

    def probe(argv):
      with mock.patch.object(pathways, "initialize", lambda: True):
        return mem_probe.main(argv)

    for transport in ("relay", "xfer"):
      want = rf"^--transport {transport}: under Pathways .* native .* ppermute"
      for extra in ([], ["--distributed"]):
        with self.subTest(transport=transport, extra=extra), env(JAX_PLATFORMS="proxy"):
          said = set()
          for run in (lambda argv: self.main(argv, proxy=True), probe):
            with self.assertRaisesRegex(SystemExit, want) as cm:
              run(["--transport", transport, *extra])
            said.add(str(cm.exception))
          self.assertEqual(len(said), 1, said)

  def test_multi_controller_settings_refused_up_front(self):
    """Under Pathways what only multi-controller JAX takes is refused before the backend starts -- and before the
    write probe -- each saying what to use instead (the relay and xfer: test_relay_and_xfer_refused_up_front), several
    at once one a line, the transport's first (pathways.check_transport's message, before --distributed's, as main
    says it alone); off Pathways the helper names them (a one-host run takes them), the defaults none.
    --json-procs and --profile-procs keep their default, leaders, which changes nothing in one controller (given or
    not: the plan every process hashes and the run record name it as before); the multi-controller environment is not
    refused (it may be set cluster-wide; the import skips MPMD_CACHE_EVERY_PROCESS under the proxy)."""
    probed = []
    cases = (
        (["--distributed"], r"^--distributed: under Pathways .* one client process drives every device.*: run "),
        (["--json-procs", "all"], r"^--json-procs all: picks processes of a multi-controller run .*, --json$"),
        (["--profile-procs", "0"], r"^--profile-procs 0: .*: --profile-hosts N "),
        (["--norm-reduce", "allreduce"], r"^--norm-reduce allreduce: .* hops it to the others, a scalar copy each: "),
    )
    with mock.patch.object(pathways, "probe_trace_dir", probed.append):
      for argv, msg in cases:
        with self.subTest(argv=argv), self.assertRaisesRegex(SystemExit, msg):
          self.main(argv + ["--profile", "gs://b/x"], proxy=True)
      with self.assertRaises(SystemExit) as cm:
        self.main(["--distributed", "--transport", "relay", "--norm-reduce", "allreduce"], proxy=True)
    self.assertEqual(probed, [])
    said = [line.split(":")[0] for line in str(cm.exception).splitlines()]
    self.assertEqual(said, ["--transport relay", "--distributed", "--norm-reduce allreduce"])
    with self.assertRaises(ValueError) as transport:
      pathways.check_transport("relay")
    self.assertEqual(str(cm.exception).splitlines()[0], str(transport.exception))  # the message's one copy
    self.assertNotIn("Channel", str(cm.exception))  # under ppermute no hop is one: jax.device_put
    parse = dsp.make_parser().parse_args
    self.assertEqual((parse([]).json_procs, parse([]).profile_procs), ("leaders", "leaders"))
    self.assertEqual(dsp.multi_controller_only(parse([])), [])
    self.assertEqual(dsp.multi_controller_only(parse(["--json-procs", "leaders", "--profile-procs", "leaders"])), [])
    self.assertEqual(len(dsp.multi_controller_only(parse(["--json-procs", "1,2", "--profile-procs", "all"]))), 2)

  @testing.needs_devices(4)
  def test_multi_controller_environment_not_refused(self):
    """The multi-controller environment may be set cluster-wide: a Pathways dry run with it set goes on (the import
    skips MPMD_CACHE_EVERY_PROCESS under the proxy; the rest is read only under --distributed, the relay or xfer)."""
    keys = ("MPMD_CACHE_EVERY_PROCESS", "MPMD_COORD_PORT", "MPMD_RELAY_TIMEOUT", "MPMD_XFER_TRANSPORTS")
    with env(MPMD_FAKE_SLICES="2", **dict.fromkeys(keys, "1")):
      with mock.patch.object(pathways, "is_proxy_device", lambda d: True):
        rec = self.main(slices_args() + ["--dry-run", "--json-procs", "leaders"], proxy=True)
    self.assertIn("summary", rec)
    self.assertEqual((rec["config"]["json_procs"], rec["config"]["profile_procs"]), ("leaders", "leaders"))

  def test_mem_probe_refuses_them_too(self):
    """mem_probe (ds_ep_pipeline's flags) refuses the same under Pathways, before the backend starts, in main's words
    (both ask multi_controller_only)."""
    from maxtext.experimental.mpmd.jax import mem_probe  # pylint: disable=import-outside-toplevel

    for argv, msg in (
        (["--distributed"], r"^--distributed: under Pathways"),
        (["--transport", "xfer"], r"^--transport xfer: under Pathways .* native .* ppermute"),
        (["--distributed", "--norm-reduce", "allreduce"], r"^--distributed: .*\n--norm-reduce allreduce: "),
    ):
      with self.subTest(argv=argv):
        with mock.patch.object(pathways, "initialize", lambda: True), self.assertRaisesRegex(SystemExit, msg) as cm:
          mem_probe.main(argv)
        with self.assertRaises(SystemExit) as by_main:
          self.main(argv, proxy=True)
        self.assertEqual(str(cm.exception), str(by_main.exception))

  def test_profile_dir_probed_last(self):
    """The write probe runs after the checks that need no storage, and a directory it cannot write stops the run."""
    probed = []

    def probe(path):
      probed.append(path)
      raise ValueError(f"--profile {path}: this client cannot write there (NotFound: 404)")

    with mock.patch.object(pathways, "probe_trace_dir", probe):
      with env(MPMD_PROFILE_HOSTS="0"), self.assertRaisesRegex(SystemExit, "MPMD_PROFILE_HOSTS='0'"):
        self.main(["--profile", "gs://b/x"], proxy=True)
      self.assertEqual(probed, [])
      with self.assertRaisesRegex(SystemExit, r"^--profile gs://b/x: this client cannot write there \(NotFound"):
        self.main(["--profile", "gs://b/x"], proxy=True)
    self.assertEqual(probed, ["gs://b/x"])

  def test_profile_dir_probed_in_any_mode(self):
    """McJAX too: one process stops on a gs:// --profile this client cannot write (a trace written straight there
    hangs when it stops) -- under --distributed only once jax.distributed.initialize has run, since a process stopping
    before it would keep the others waiting, and only as the one process (a one-host slice).  Several processes go on
    with a warning: each traced one writes a local directory first, and an export error costs only the profile.  A
    local --profile is not probed.  init_distributed and build stubbed: the run ends where the pipeline would build."""
    probed, initialized = [], []

    def probe(path):
      probed.append(path)
      raise ValueError(f"--profile {path}: this client cannot write there (NotFound 404: no such bucket)")

    class Built(Exception):
      pass

    def build(a):
      raise Built

    stop = r"^--profile gs://b/x: this client cannot write there \(NotFound 404"
    out = io.StringIO()
    with (
        mock.patch.object(pathways, "probe_trace_dir", probe),
        mock.patch.object(dsp, "init_distributed", lambda: initialized.append(len(probed))),
        mock.patch.object(dsp, "build", build),
        contextlib.redirect_stdout(out),
    ):
      with self.assertRaisesRegex(SystemExit, stop):
        self.main(["--profile", "gs://b/x"], proxy=False)
      with self.assertRaisesRegex(SystemExit, stop):
        self.main(["--profile", "gs://b/x", "--distributed"], proxy=False)
      self.assertEqual(initialized, [2])  # probed first, stopped after
      self.assertEqual(out.getvalue(), "")
      with mock.patch.object(jax, "process_count", lambda: 2), self.assertRaises(Built):
        self.main(["--profile", "gs://b/x", "--distributed"], proxy=False)
      with self.assertRaises(Built):
        self.main(["--profile", "/tmp/x", "--distributed"], proxy=False)
    self.assertEqual(probed, ["gs://b/x"] * 3)
    self.assertRegex(
        out.getvalue(),
        r"^warning: --profile gs://b/x: this client cannot write there \(NotFound 404: no such bucket\) -- not across 2 "
        r"processes: a traced one writes its trace into a local directory first, and keeps it there when the export "
        r"fails\n$",
    )

  def test_a_url_without_bucket_stops_every_mode(self):
    """A gs:// --profile or --json that names no bucket (gs://, gs:///traces/run: `gs://$BUCKET/...` with BUCKET
    unset) stops the run before anything starts, with and without Pathways, a dry run too, and under --distributed
    before jax.distributed.initialize (every process parses the same flags): never the probe's warning across
    processes, after which each traced process exported its trace into a local directory gs:.  (The probe passed on
    gs://, and the trace went to the bucket 'plugins'.)  init_distributed and build stubbed: the run would end where
    the pipeline builds."""
    probed, initialized = [], []

    class Built(Exception):
      pass

    def build(a):
      raise Built

    with (
        mock.patch.object(pathways, "probe_trace_dir", probed.append),
        mock.patch.object(dsp, "init_distributed", lambda: initialized.append(True)),
        mock.patch.object(dsp, "build", build),
    ):
      for flag, path in (("--profile", "gs://"), ("--profile", "gs:///traces/run"), ("--json", "gs:///run.json")):
        for proxy, extra in ((False, []), (False, ["--distributed"]), (False, ["--dry-run"]), (True, [])):
          with self.subTest(flag=flag, path=path, proxy=proxy, extra=extra):
            with self.assertRaises(SystemExit) as cm:
              self.main([flag, path, *extra], proxy=proxy)
            self.assertEqual(str(cm.exception), f"{flag} {path}: no bucket name (gs://BUCKET/...)")
    self.assertEqual((probed, initialized), ([], []))

  def test_a_dry_run_probes_no_profile_dir(self):
    """A dry run traces nothing, so it probes no gs:// --profile, in any mode: it writes nothing into the bucket, and
    a client that cannot write there (a dev VM checking a job's command line, say) still gets the plan.
    init_distributed and build stubbed: the run ends where the pipeline would build."""
    probed = []

    def probe(path):
      probed.append(path)
      raise ValueError(f"--profile {path}: this client cannot write there (Forbidden 403: no access)")

    class Built(Exception):
      pass

    def build(a):
      raise Built

    with (
        mock.patch.object(pathways, "probe_trace_dir", probe),
        mock.patch.object(dsp, "init_distributed", lambda: None),
        mock.patch.object(dsp, "build", build),
    ):
      for proxy, extra in ((False, []), (False, ["--distributed"]), (True, [])):
        with self.subTest(proxy=proxy, extra=extra), self.assertRaises(Built):
          self.main(["--dry-run", "--profile", "gs://b/x", *extra], proxy=proxy)
    self.assertEqual(probed, [])

  @testing.needs_devices(4)
  def test_one_answer_after_the_build(self):
    """From the build on, main acts on the Pipeline's answer (its devices' client): JAX_PLATFORMS saying Pathways
    for devices that are not the proxy's -- or the other way round -- stops the run there."""
    args = slices_args() + ["--transport", "native", "--dry-run"]
    with env(MPMD_FAKE_SLICES="2"):
      with self.assertRaisesRegex(SystemExit, r"said Pathways, but the pipeline's devices are not the IFRT proxy's"):
        self.main(args, proxy=True)
      with mock.patch.object(pathways, "is_proxy_device", lambda d: True):
        with self.assertRaisesRegex(SystemExit, r"said not Pathways, but the pipeline's devices are the IFRT proxy's"):
          self.main(args, proxy=False)
      self.assertIn("summary", self.main(args, proxy=False))  # agreed: the dry run goes on

  @testing.needs_devices(4)
  def test_run_ahead_bounded_under_the_proxy(self):
    """Under Pathways --max-ahead defaults to PATHWAYS_MAX_AHEAD, 2 steps (nothing else bounds the client's run-ahead
    there: a local run queued ~90 steps, and a worker out of memory surfaced as a dropped connection); a value given
    stands; elsewhere no bound by default.  The record's config says what ran (dry runs: nothing compiled)."""
    args = slices_args() + ["--transport", "native", "--dry-run"]

    def ahead(extra, proxy):
      return self.main(args + extra, proxy=proxy)["config"]["max_ahead"]

    with env(MPMD_FAKE_SLICES="2"):
      with mock.patch.object(pathways, "is_proxy_device", lambda d: True):
        self.assertEqual((ahead([], True), ahead(["--max-ahead", "0"], True)), (dsp.PATHWAYS_MAX_AHEAD, 0))
      self.assertEqual((ahead([], False), ahead(["--max-ahead", "3"], False)), (None, 3))
    self.assertEqual(dsp.PATHWAYS_MAX_AHEAD, 2)

  @pytest.mark.scheduled_only
  @testing.needs_devices(4)
  def test_a_trace_that_fails_keeps_the_record(self):
    """A Pathways trace that does not start (or stop) loses the profile, not the run: main goes on, says so, and
    the --json record has profile_error and no profile_session.  CPU devices stand in for the proxy's
    (pathways.is_proxy_device patched), the trace and the write probe are stubs; TINY two-stage, one profiled step,
    in this process (tens of seconds)."""

    @contextlib.contextmanager
    def failing(target, popts, max_num_hosts=1):
      raise pathways.TraceError("the trace did not start (RuntimeError: no such bucket)")
      yield  # pylint: disable=unreachable

    d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    args = slices_args() + ["--transport", "native", "--warmup", "1"]
    args += ["--profile", "gs://b/x", "--profile-steps", "1", "--json", f"{d}/r.json"]
    out = io.StringIO()
    with (
        env(MPMD_FAKE_SLICES="2"),
        mock.patch.object(pathways, "is_proxy_device", lambda d: True),
        mock.patch.object(pathways, "probe_trace_dir", lambda path: None),
        mock.patch.object(pathways, "trace", failing),
        contextlib.redirect_stdout(out),
    ):
      rec = self.main(args, proxy=True)
    with open(f"{d}/r.json", encoding="utf-8") as f:
      written = json.load(f)
    for r in (rec, written):
      self.assertEqual(r["profile_error"], "the trace did not start (RuntimeError: no such bucket)")
      self.assertNotIn("profile_session", r)
      self.assertTrue(all(map(math.isfinite, r["warmup_losses"])))
    self.assertRegex(out.getvalue(), r"warning: no profile: --profile gs://b/x: the trace did not start")

  @pytest.mark.scheduled_only
  @testing.needs_devices(4)
  def test_the_record_is_written_before_the_profile(self):
    """--json writes the record before the profile as well as after it, so a run cut short while profiling keeps its
    warm-up and --bench numbers (a GKE job preempted during its profiled steps lost them all).  The trace stub reads
    the record as the profile starts and then stands in for the preemption: an exception main does not catch.  CPU
    devices stand in for the proxy's (pathways.is_proxy_device patched), the write probe is a stub; TINY two-stage, in
    this process (tens of seconds)."""

    class Preempted(BaseException):
      pass

    seen = []

    @contextlib.contextmanager
    def preempted(target, popts, max_num_hosts=1):
      with open(f"{d}/r.json", encoding="utf-8") as f:
        seen.append(json.load(f))
      raise Preempted
      yield  # pylint: disable=unreachable

    d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    args = slices_args() + ["--transport", "native", "--warmup", "2"]
    args += ["--bench", "--steps", "1", "--profile", "gs://b/x", "--json", f"{d}/r.json"]
    with (
        env(MPMD_FAKE_SLICES="2"),
        mock.patch.object(pathways, "is_proxy_device", lambda dev: True),
        mock.patch.object(pathways, "probe_trace_dir", lambda path: None),
        mock.patch.object(pathways, "trace", preempted),
        contextlib.redirect_stdout(io.StringIO()),
        self.assertRaises(Preempted),
    ):
      self.main(args, proxy=True)
    self.assertEqual(len(seen), 1)
    rec = seen[0]
    with open(f"{d}/r.json", encoding="utf-8") as f:
      self.assertEqual(json.load(f), rec)  # nothing written after the preemption
    self.assertEqual(rec["config"]["profile"], "gs://b/x")
    self.assertEqual(len(rec["warmup_losses"]), 2)
    self.assertTrue(all(map(math.isfinite, rec["warmup_losses"] + rec["warmup_gnorms"])))
    self.assertGreater(rec["step_ms"], 0)  # --bench's
    self.assertEqual(len(rec["blocked_steps_ms"]), 3)
    self.assertFalse({"profile_session", "profile_error"} & set(rec))
    self.assertEqual(os.listdir(d), ["r.json"])  # renamed over: no temporary file beside it

  @pytest.mark.scheduled_only
  @testing.needs_devices(4)
  def test_a_named_pipe_gets_the_record_once(self):
    """A --json named pipe whose reader reads to its end and goes (cat, jq, json.load) gets one record under
    --profile, the one after the profile (with what the profile reports: profile_session), and main finishes.  Written
    before the profile as well, the first close gave the reader its end, and the second open waited for another reader
    without end: here a late reader, a minute on, lets it go.  CPU devices stand in for the proxy's
    (pathways.is_proxy_device patched), the trace and the write probe are stubs; TINY two-stage, one profiled step, in
    this process (~10 s)."""

    @contextlib.contextmanager
    def traced(*args, **kwargs):  # pathways.trace's stand-in: a trace that starts and stops
      del args, kwargs
      yield

    d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    fifo = f"{d}/r.json"
    os.mkfifo(fifo)
    got, late, done = [], [], threading.Event()

    def read():  # one reader, to the pipe's end; a late one if main is still going a minute after it
      with open(fifo, encoding="utf-8") as f:
        got.append(f.read())
      if not done.wait(60):
        late.append(True)
        with open(fifo, encoding="utf-8") as f:
          f.read()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    args = slices_args() + ["--transport", "native", "--warmup", "1"]
    args += ["--profile", "gs://b/x", "--profile-steps", "1", "--json", fifo]
    rec = None
    try:
      with (
          env(MPMD_FAKE_SLICES="2"),
          mock.patch.object(pathways, "is_proxy_device", lambda dev: True),
          mock.patch.object(pathways, "probe_trace_dir", lambda path: None),
          mock.patch.object(pathways, "trace", traced),
          contextlib.redirect_stdout(io.StringIO()),
      ):
        rec = self.main(args, proxy=True)
    finally:
      done.set()
      if rec is None:  # main raised, maybe before writing: a writer that writes nothing lets the reader go now
        with contextlib.suppress(OSError):
          os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
      reader.join(30)
    self.assertEqual(late, [], "the record after the profile waited for a second reader of the named pipe")
    self.assertEqual([json.loads(g) for g in got], [json.loads(json.dumps(rec, default=str))])
    self.assertTrue(rec["profile_session"].startswith("gs://b/x/plugins/profile/"), rec["profile_session"])


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class JsonRecord(unittest.TestCase):
  """ds_ep_pipeline.write_json, --json's writer: a local record is replaced whole -- written beside it, then renamed
  over it -- so a write that fails or is cut short leaves the one written before as it was, a symlink keeps its link
  and a record its mode; one of this process's descriptors is written through, and a named pipe or a device in place
  (under --profile only the record after it); a gs:// one goes to xprof_align.write_bytes, whose errors it returns."""

  def setUp(self):
    super().setUp()
    self.d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    self.path = os.path.join(self.d, "r.json")

  def read(self):
    with open(self.path, encoding="utf-8") as f:
      return json.load(f)

  def test_replaced_whole_through_a_file_beside_it(self):
    renames = []
    replace = os.replace

    def rename(src, dst):
      renames.append((src, dst))
      replace(src, dst)

    with mock.patch.object(dsp.os, "replace", rename):
      self.assertIsNone(dsp.write_json(self.path, {"step_ms": 1.0}))
      self.assertIsNone(dsp.write_json(self.path, {"step_ms": 2.0, "devices": {0}}))
    self.assertEqual(self.read(), {"step_ms": 2.0, "devices": "{0}"})  # str() of what JSON has no type for
    self.assertEqual(len(renames), 2)
    for src, dst in renames:
      self.assertEqual((os.path.dirname(src), dst), (self.d, self.path))  # one directory: a rename, atomic
      self.assertNotEqual(src, dst)
    self.assertEqual(os.listdir(self.d), ["r.json"])

  def test_a_failed_write_leaves_the_record_before(self):
    """A write that fails halfway (a full disk: its OSError comes back) or is cut short (raised) leaves the record
    written before as it was -- open(path, "w") would have emptied it first -- and no temporary file beside it."""
    self.assertIsNone(dsp.write_json(self.path, {"step_ms": 1.0}))

    class Preempted(BaseException):
      pass

    def failing(exc):
      def opener(file, mode="r", **kwargs):
        # the builtin, as the caller asks (the patch is ds_ep_pipeline's name only): its caller closes it
        f = open(file, mode, **kwargs)  # pylint: disable=consider-using-with,unspecified-encoding
        if "w" in mode or "x" in mode:  # the record's temporary file is opened "x" (exclusive)
          write = f.write

          def half(s):
            write(s[: len(s) // 2])
            f.flush()
            raise exc

          f.write = half
        return f

      return opener

    full = OSError(errno.ENOSPC, "No space left on device")
    with mock.patch.object(dsp, "open", failing(full), create=True):
      self.assertIs(dsp.write_json(self.path, {"step_ms": 2.0}), full)
    with mock.patch.object(dsp, "open", failing(Preempted()), create=True), self.assertRaises(Preempted):
      dsp.write_json(self.path, {"step_ms": 3.0})
    self.assertEqual(self.read(), {"step_ms": 1.0})
    self.assertEqual(os.listdir(self.d), ["r.json"])

  def test_gs_through_write_bytes(self):
    """gs:// goes to xprof_align.write_bytes (a GCS object is replaced whole), the bytes a local file gets; its
    errors (google.api_core's are no OSError) come back."""
    seen = []
    with mock.patch.object(dsp.xprof_align, "write_bytes", lambda path, data: seen.append((path, data))):
      self.assertIsNone(dsp.write_json("gs://b/r.json", {"step_ms": 1.0}))
    self.assertIsNone(dsp.write_json(self.path, {"step_ms": 1.0}))
    with open(self.path, "rb") as f:
      self.assertEqual(seen, [("gs://b/r.json", f.read())])

    class NotFound(Exception):
      pass

    def missing(path, data):
      raise NotFound("404 The specified bucket does not exist.")

    with mock.patch.object(dsp.xprof_align, "write_bytes", missing):
      self.assertIsInstance(dsp.write_json("gs://b/r.json", {}), NotFound)

  def test_a_symlinked_record_keeps_its_link(self):
    """The file a symlink names is the record replaced, beside itself: the link stays (a temp file renamed onto the
    link itself replaced it with a file of its own, and the file it named kept the old record)."""
    self.assertIsNone(dsp.write_json(self.path, {"step_ms": 1.5}))
    os.symlink("r.json", f"{self.d}/latest.json")
    self.assertIsNone(dsp.write_json(f"{self.d}/latest.json", {"step_ms": 2.5}))
    self.assertTrue(os.path.islink(f"{self.d}/latest.json"))
    self.assertEqual(self.read(), {"step_ms": 2.5})
    self.assertEqual(sorted(os.listdir(self.d)), ["latest.json", "r.json"])

  def test_a_record_keeps_its_mode(self):
    """An existing record's permission bits stay (the temp file had the umask's)."""
    self.assertIsNone(dsp.write_json(self.path, {"step_ms": 1.5}))
    os.chmod(self.path, 0o604)  # a mode no usual umask gives a new file
    self.assertIsNone(dsp.write_json(self.path, {"step_ms": 2.5}))
    self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o604)

  def test_a_descriptor_is_written_through(self):
    """One of this process's descriptors is written through, after what was written there before, and never
    resolved: with stdout or stderr a log, `> run.log` or `>> run.log`, the log keeps its file and every line, each
    record in its place.  By its name -- /dev/stdout, /dev/stderr, /dev/fd/N, /proc/self/fd/N, /proc/thread-self/fd/N,
    /proc/<pid>/fd/N -- and, stdout and stderr, by another name of the log: a link to /dev/stdout, a directory link to
    /dev, the log's own path.  (Resolved, each named run.log, a regular file, and the temp file renamed onto it left
    the log only the record, the descriptor writing on into the unlinked file; the second record, under --profile,
    went to a new file, 'run.log (deleted)'.)  A pipe so named takes the records in turn."""
    first, second = {"step_ms": 1.5}, {"step_ms": 2.5, "profile_session": "s"}
    want = f"log 1\n{json.dumps(first, indent=1)}\nlog 2\n{json.dumps(second, indent=1)}\nlog 3\n"

    def run(name, fd):  # main's log lines, its record before the profile and its record after it
      os.write(fd, b"log 1\n")
      self.assertIsNone(dsp.write_json(name, first))
      os.write(fd, b"log 2\n")
      self.assertIsNone(dsp.write_json(name, second))
      os.write(fd, b"log 3\n")

    names = (  # the record's name, and the log's descriptor: stdout (1), stderr (2) or one of its own (None)
        ("/dev/stdout", 1),
        ("/dev/stderr", 2),
        ("/dev/fd/{fd}", None),
        ("/proc/self/fd/{fd}", None),
        ("/proc/thread-self/fd/{fd}", None),
        (f"/proc/{os.getpid()}/fd/{{fd}}", None),
        ("{d}/out.json", 1),  # out.json -> /dev/stdout
        ("{d}/dev/stderr", 2),  # dev -> /dev
        ("{d}/run.log", 1),  # --json run.log > run.log
    )
    for name, k in names:
      for append in (False, True):
        with self.subTest(name=name, append=append), tempfile.TemporaryDirectory() as d:
          os.symlink("/dev/stdout", f"{d}/out.json")
          os.symlink("/dev", f"{d}/dev")
          log = f"{d}/run.log"
          with open(log, "w", encoding="utf-8") as f:
            f.write("earlier\n")
          fd = os.open(log, os.O_WRONLY | (os.O_APPEND if append else os.O_TRUNC))  # a shell's >> or >
          inode = os.fstat(fd).st_ino
          try:
            with redirected(k, fd) if k else contextlib.nullcontext():
              run(name.format(d=d, fd=fd), k or fd)
          finally:
            os.close(fd)
          with open(log, encoding="utf-8") as f:
            self.assertEqual(f.read(), ("earlier\n" if append else "") + want)
          self.assertEqual(os.stat(log).st_ino, inode)
          self.assertEqual(sorted(os.listdir(d)), ["dev", "out.json", "run.log"])
          self.assertTrue(os.path.islink(f"{d}/out.json") and os.path.islink(f"{d}/dev"))
    r, w = os.pipe()
    with os.fdopen(r, encoding="utf-8") as f:
      try:
        run(f"/dev/fd/{w}", w)
      finally:
        os.close(w)
      self.assertEqual(f.read(), want)

  def test_a_descriptor_without_python_streams(self):
    """A process started with stdout and stderr closed (`>&- 2>&-`) has sys.stdout and sys.stderr None: a record
    through a descriptor of its own still goes out, with nothing to flush before it."""
    r, w = os.pipe()
    with (
        os.fdopen(r, encoding="utf-8") as f,
        mock.patch.object(sys, "stdout", None),
        mock.patch.object(sys, "stderr", None),
    ):
      try:
        self.assertIsNone(dsp.write_json(f"/dev/fd/{w}", {"step_ms": 1.5}))
      finally:
        os.close(w)
      self.assertEqual(json.loads(f.read()), {"step_ms": 1.5})

  def test_no_regular_file_is_written_in_place(self):
    """A target that is no regular file -- a named pipe, a device -- is written in place: there is nothing to replace
    (a temp file renamed onto a named pipe replaced it, and the pipe's reader never got the record; one beside
    /dev/null could not be made)."""
    fifo = self.path
    os.mkfifo(fifo)
    r = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)  # a reader there already: the write's open does not wait
    try:
      self.assertIsNone(dsp.write_json(fifo, {"step_ms": 1.5}))
      self.assertEqual(json.loads(os.read(r, 1 << 16)), {"step_ms": 1.5})
    finally:
      os.close(r)
    self.assertTrue(stat.S_ISFIFO(os.stat(fifo).st_mode))
    self.assertEqual(os.listdir(self.d), ["r.json"])
    self.assertIsNone(dsp.write_json(os.devnull, {"step_ms": 1.5}))

  def test_a_named_pipe_takes_the_record_after_the_profile(self):
    """main's two records under --profile into a named pipe whose reader reads to its end and goes (cat, jq,
    json.load): the one before the profile is provisional, which a target written in place (a named pipe, a device)
    does not get, so the reader gets the one after it and the writes finish.  (Written both times, the first close
    gave the reader its end, and the second open waited for another reader without end.)  A regular file and a
    descriptor -- a pipe's too, which takes the records in turn -- get the provisional record as well."""
    first, second = {"step_ms": 1.5}, {"step_ms": 2.5, "profile_session": "s"}
    fifo = self.path
    os.mkfifo(fifo)
    got, wrote = [], []

    def read():  # one reader, to the pipe's end
      with open(fifo, encoding="utf-8") as f:
        got.append(f.read())

    def write():  # main's record before the profile, then its record after it
      wrote.append(dsp.write_json(fifo, first, provisional=True))
      wrote.append(dsp.write_json(fifo, second))

    reader = threading.Thread(target=read, daemon=True)
    writer = threading.Thread(target=write, daemon=True)
    reader.start()
    writer.start()
    try:
      writer.join(30)
      if writer.is_alive():  # a late reader lets the waiting write go
        with open(fifo, encoding="utf-8") as f:
          f.read()
        self.fail("the record after the profile waited for a second reader of the named pipe")
    finally:
      if len(wrote) < 2:  # a write raised or hung, maybe before opening: a writer that writes nothing lets the reader go
        with contextlib.suppress(OSError):
          os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
      reader.join(30)
    self.assertEqual(wrote, [None, None])
    self.assertEqual([json.loads(g) for g in got], [second])
    self.assertTrue(stat.S_ISFIFO(os.stat(fifo).st_mode))
    path = f"{self.d}/run.json"
    self.assertIsNone(dsp.write_json(path, first, provisional=True))
    with open(path, encoding="utf-8") as f:
      self.assertEqual(json.load(f), first)
    r, w = os.pipe()
    with os.fdopen(r, encoding="utf-8") as f:
      try:
        self.assertIsNone(dsp.write_json(f"/dev/fd/{w}", first, provisional=True))
      finally:
        os.close(w)
      self.assertEqual(json.loads(f.read()), first)


@testing.needs_devices(4)
@pytest.mark.xdist_group(name="pathways_test.every_pr")
class PathwaysHopsOnCpu(unittest.TestCase):
  """Under Pathways the gradient norm's hops are prebuilt Channels over the native transport (cheaper through the
  proxy than a device_put); under ppermute, and elsewhere in one process, device_puts.  Each is one batched copy, the
  value bit for bit: CPU devices standing in for the proxy's (pathways.is_proxy_device patched)."""

  def build(self, proxy):
    args = slices_args() + ["--transport", "native"]
    with mock.patch.object(pathways, "is_proxy_device", lambda d: proxy), env(MPMD_FAKE_SLICES="2"):
      return dsp.build(dsp.make_parser().parse_args(args))

  def test_hops(self):
    import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
    from jax.sharding import NamedSharding, PartitionSpec as P  # pylint: disable=import-outside-toplevel
    from maxtext.experimental.mpmd.jax import transfer  # pylint: disable=import-outside-toplevel

    plain, pw = self.build(False), self.build(True)
    self.assertEqual(plain.sq_channels, {})
    self.assertEqual(sorted(pw.sq_channels), [(0, 1), (1, 0)])
    self.assertEqual({type(c) for c in pw.sq_channels.values()}, {transfer.Channel})  # a Channel, no subclass of it
    self.assertTrue(all(c.n_slow == 0 for c in pw.sq_channels.values()))
    self.assertEqual(sorted(pw.channels), sorted(plain.channels))
    x = jax.device_put(jnp.float32(1.25), NamedSharding(pw.meshes[0], P()))
    with transfer.no_host_bounce():
      a, b = plain._hop(0, 1, x), pw._hop(0, 1, x)  # pylint: disable=protected-access
    for y in (a, b):
      self.assertEqual(y.sharding, NamedSharding(pw.meshes[1], P()))
      self.assertEqual(float(y), 1.25)

  def test_ppermute_hops_are_device_puts(self):
    """Under ppermute no hop is a prebuilt channel, Pathways or not (only the boundary copies are PermuteChannels):
    each is a jax.device_put -- what --norm-reduce allreduce's refusal promises, a scalar copy a hop.  Ahead of time
    for one Pathways client (ds_ep_aot --pathways: build's proxy) no hop is a program to compile either; for
    multi-controller JAX (ds_ep_aot's default target) each is a PermuteChannel."""
    import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
    from jax.sharding import NamedSharding, PartitionSpec as P  # pylint: disable=import-outside-toplevel
    from maxtext.experimental.mpmd.jax import transfer  # pylint: disable=import-outside-toplevel

    args = slices_args() + ["--transport", "ppermute"]
    with mock.patch.object(pathways, "is_proxy_device", lambda d: True), env(MPMD_FAKE_SLICES="2"):
      p = dsp.build(dsp.make_parser().parse_args(args))
    self.assertEqual(p.sq_channels, {})
    with env(MPMD_FAKE_SLICES="2"):
      aot = {pw: dsp.build(dsp.make_parser().parse_args(args), aot=True, proxy=pw) for pw in (True, None)}
    self.assertEqual(aot[True].sq_channels, {})
    self.assertEqual(sorted(aot[None].sq_channels), [(0, 1), (1, 0)])
    self.assertTrue(all(isinstance(c, transfer.PermuteChannel) for c in aot[None].sq_channels.values()))
    x = jax.device_put(jnp.float32(1.25), NamedSharding(p.meshes[0], P()))
    with mock.patch.object(jax, "device_put", wraps=jax.device_put) as put:
      y = p._hop(0, 1, x)  # pylint: disable=protected-access
    put.assert_called_once()
    self.assertEqual((y.sharding, float(y)), (NamedSharding(p.meshes[1], P()), 1.25))


# Every function, method and class of the package that exists only for multi-controller JAX -- several processes,
# one per host (pathways.multi_controller) -- and jax's own entry points to it (jax.distributed's, this process's id):
# in one controller (a Pathways client, one host's process) none of them may run (`OneController`).  (owner,
# attribute): a property or class too.
MULTI_ONLY = (
    (dsp, "init_distributed"),
    (dsp, "plan_fingerprint"),
    (dsp, "host_barrier"),
    (dsp, "check_plan_agreement"),
    (dsp, "check_program_agreement"),
    (dsp, "_ranges"),
    (dsp, "missing_input_anywhere"),
    (dsp, "shared_profile_session"),
    (dsp, "proc_set"),
    (dsp, "shared_stage_hosts"),
    (dsp, "cross_slice_warning"),
    (dsp, "native_transport_aborts"),
    (dsp, "cache_every_process"),
    (dsp, "_RelayBox"),
    (dsp.Pipeline, "_do_remote"),
    (dsp.Pipeline, "_global_sumsq"),
    (dsp.Pipeline, "relay_ctx"),
    (dsp.transfer, "process_indices"),
    (dsp.transfer, "is_cross_process"),
    (dsp.transfer, "_global_index_values"),
    (dsp.transfer, "CrossProcessChannel"),
    (dsp.transfer, "_host_ip"),
    (dsp.transfer, "XferContext"),
    (dsp.transfer, "xfer_context"),
    (dsp.transfer, "_same_mesh_boundary"),
    (dsp.transfer, "_check_sources"),
    (dsp.transfer, "_host_routes"),
    (dsp.transfer, "xfer_peers"),
    (dsp.transfer, "XferChannel"),
    (dsp.transfer, "relay_routes"),
    (dsp.transfer, "host_net_settings"),
    (dsp.transfer, "RelayFuture"),
    (dsp.transfer, "resolve"),
    (dsp.transfer, "RelayContext"),
    (dsp.transfer, "relay_timing_line"),
    (dsp.transfer, "RelayChannel"),
    (dsp.xprof_align, "export_into_session"),
    (dsp.xprof_align, "local_trace_dir"),
    (dsp.profiling, "trace_label"),
    (jax.distributed, "initialize"),
    (jax, "process_index"),
)


def host_chunk_trees(p, seed=0, scale=0.02):
  """Weights for every chunk of the pipeline `p`, in chunk order, by p.init's rule -- norm scales one, biases zero,
  every other leaf ~N(0, scale^2), MTP's copy of the token embedding chunk 0's table -- but drawn on the host from
  numpy's generator: --init-from's files (dsp.write_chunk_files) without compiling init's programs."""
  rng = np.random.default_rng(seed)

  def leaf(path, a):
    name = getattr(path[-1], "key", None)
    if name == "scale":
      return np.ones(a.shape, a.dtype)
    if name == "bias":
      return np.zeros(a.shape, a.dtype)
    return (scale * rng.standard_normal(a.shape)).astype(a.dtype)

  def avals(ch):
    return p._avals(ch.stage, "storage", ch)  # pylint: disable=protected-access

  trees = [jax.tree_util.tree_map_with_path(leaf, avals(ch)) for ch in p.chunks]
  if p.mtp:
    trees[-1]["mtp"]["token_embedder"] = dict(trees[0]["token_embedder"])
  return trees


@testing.needs_devices(4)
class OneController(unittest.TestCase):
  """In one controller -- a Pathways client, one host's own process; here this CPU process -- none of the
  multi-controller logic runs, not even as a walk that finds nothing to do: each of MULTI_ONLY is patched to record a
  call (and raise), jax.distributed's key-value client to record any use, a device's process_index to record a read
  from the package's code (jax's own reads are not recorded, nor the one predicate's: pathways.multi_controller looks
  at a device set that is not the proxy's), and once dsp.build has made the pipeline any look at its `local`,
  `placed` or `stage_procs` is recorded too.  main (and mem_probe) then run TINY pipelines end to end in this process --
  precompiled, --json, --mem-report, --grad-digest, and --bench and a local --profile where a test does not leave them
  out -- and nothing may have been recorded.  None of that logic is in the layers' code (ds_ep's and the models'), and
  their programs are most of a run's compile time, so the every-PR tests take as few layers as each feature does:
  1F1B (two stages) and mem_probe with none, zbh2 with the last chunk split (two stages, a dense layer in it) and its
  AI's paced as on one host's own TPU client, 1F1B over ppermute with MTP (its MoE layer the one) from --init-from
  chunk files.  scheduled_only, on TINY's layers, one a chunk: breadth and interleaved (V=2), DualPipeV (V placement,
  F&B pairs), zbh1, zbh2, zbh2 split and paced at four stages, ppermute with MTP, and 1F1B with the proxy's devices
  standing in (pathways.is_proxy_device patched, the trace and the write probe stubs).  Stages of FSDP n/4 x EP 2 (two)
  or FSDP 1 x EP n/4 (four) on n devices, 4 or 8."""

  @contextlib.contextmanager
  def armed(self, ran, proxy=False):
    """MULTI_ONLY, the key-value client and the package's reads of a device's process_index recording into `ran`;
    dsp.build starting the watch on `local`, `placed` and `stage_procs` of the pipelines it makes; pathways.initialize
    saying `proxy`."""
    jax.devices()  # the backend up before the key-value client is patched (a backend starting would take it)
    from jax._src import distributed  # pylint: disable=import-outside-toplevel

    def raiser(what):
      def call(*args, **kwargs):
        ran.append(what)
        raise AssertionError(f"{what} ran in one controller")

      return call

    class Store:
      """jax.distributed's coordination client: any use recorded."""

      def __getattr__(self, name):
        ran.append(f"key-value store .{name}")
        raise AssertionError(f"the key-value store's {name} used in one controller")

    # jax reads a device's process_index everywhere (which devices are this process's); the package's code may not,
    # but in the predicate (and in a comprehension of it, a frame of its own before Python 3.12)
    device = type(jax.devices()[0])
    real_index = inspect.getattr_static(device, "process_index")
    pkg = os.path.dirname(dsp.__file__) + os.sep  # as the package's code objects name their files
    rule = pathways.multi_controller.__code__

    def process_index(d):
      code = inspect.currentframe().f_back.f_code
      if code.co_filename.startswith(pkg) and code is not rule and code not in rule.co_consts:
        ran.append(f"device.process_index read in {os.path.basename(code.co_filename)} {code.co_name}")
      return real_index.fget(d)

    watching = []

    def watched(name):
      def get(p):
        if watching:
          ran.append(f"Pipeline.{name} read after dsp.build")
        return p.__dict__[name]

      def put(p, v):
        p.__dict__[name] = v

      return property(get, put)

    real_build = dsp.build
    Watched = type("Watched", (dsp.Pipeline,), {name: watched(name) for name in ("local", "placed", "stage_procs")})

    def build(*args, **kwargs):
      p = real_build(*args, **kwargs)
      p.__class__ = Watched
      watching.append(True)  # what main and mem_probe do with it from here on
      return p

    with contextlib.ExitStack() as stack:
      for owner, name in MULTI_ONLY:
        stub = raiser(f"{getattr(owner, '__name__', owner).rsplit('.', 1)[-1]}.{name}")
        if isinstance(inspect.getattr_static(owner, name), property):
          stub = property(stub)
        stack.enter_context(mock.patch.object(owner, name, stub))
      stack.enter_context(mock.patch.object(device, "process_index", property(process_index)))
      stack.enter_context(mock.patch.object(distributed.global_state, "client", Store()))
      stack.enter_context(mock.patch.object(dsp, "build", build))
      stack.enter_context(mock.patch.object(pathways, "initialize", lambda: proxy))
      if proxy:
        stack.enter_context(mock.patch.object(pathways, "is_proxy_device", lambda dev: True))
        stack.enter_context(mock.patch.object(pathways, "probe_trace_dir", lambda path: None))
        stack.enter_context(mock.patch.object(pathways, "trace", lambda *a, **k: contextlib.nullcontext()))
      yield

  def shape(self, stages, vv, split=None, mb=4):
    """The shape flags of `stages` x `vv` chunks, one TINY layer each or `split`'s (--layer-split: the first and the
    last chunk may hold none), on stages of FSDP n/4 x EP 2 (two) or FSDP 1 x EP n/4 (four) on n devices, and `mb`
    microbatches of a row a device."""
    n = len(jax.devices())
    fsdp, ep = (n // 4, 2) if stages == 2 else (1, n // 4)
    per = fsdp * ep
    layers = (
        f"--layers {stages * vv}" if split is None else f"--layers {sum(split)} --layer-split {','.join(map(str, split))}"
    )
    return f"--stages {stages} --vv {vv} --fsdp {fsdp} --ep {ep} --gbs {mb * per} --mb {mb} {layers}".split()

  def tiny(self):
    """TINY, precompiled, two warm-up steps."""
    return [x for x in multihost_test.TINY if x not in ("--no-precompile", "--warmup", "3")] + ["--warmup", "2"]

  def check(self, extra, proxy=False, init_from=False, bench=True):
    """main on TINY + `extra`, armed, with --json, --mem-report and --grad-digest, and under `bench` --bench and a
    --profile too (local, or under `proxy` gs://); `init_from`: the weights from chunk files of that pipeline, drawn on
    the host (host_chunk_trees) and written first.  It runs to the end and nothing was recorded."""
    with tempfile.TemporaryDirectory() as d:
      args = self.tiny() + extra
      if init_from:  # unarmed: the files a run of another setup wrote
        dsp.write_chunk_files(f"{d}/chunks", host_chunk_trees(dsp.build(dsp.make_parser().parse_args(args))))
        args += ["--init-from", f"{d}/chunks"]
      args += ["--mem-report", "--grad-digest", "1", "--json", f"{d}/r.json"]
      if bench:
        args += ["--bench", "--steps", "2", "--profile", "gs://b/x" if proxy else f"{d}/prof", "--profile-steps", "1"]
      ran = []
      with self.armed(ran, proxy), contextlib.redirect_stdout(io.StringIO()):
        rec = dsp.main(args)
      self.assertEqual(ran, [])
      with open(f"{d}/r.json", encoding="utf-8") as f:
        self.assertEqual(json.load(f)["warmup_losses"], rec["warmup_losses"])
      if bench and not proxy:
        self.assertTrue(glob.glob(f"{d}/prof/plugins/profile/*/*.xplane.pb"), os.listdir(d))
    self.assertTrue(all(map(math.isfinite, rec["warmup_losses"] + rec["warmup_gnorms"])), rec)
    if bench:
      self.assertGreater(rec["step_ms"], 0)
    self.assertNotIn("processes", rec)  # no multi-controller record fields
    return rec

  def test_the_harness_records(self):
    """The harness itself: a registered function that runs is recorded, so are jax.process_index, a read of a
    device's process_index from the package's code (not from the predicate) and a look at `local` once dsp.build has
    made the pipeline."""
    ran = []
    with self.armed(ran):
      for call in (lambda: dsp.cross_slice_warning([], "native"), lambda: dsp.transfer.resolve(None), jax.process_index):
        with self.assertRaises(AssertionError):
          call()
      devs = jax.devices()[:2]
      self.assertFalse(pathways.multi_controller(devs))  # the predicate may look
      in_package = eval(compile("lambda d: d.process_index", dsp.__file__, "eval"))  # pylint: disable=eval-used
      self.assertEqual(in_package(devs[0]), 0)
      self.assertEqual(devs[1].process_index, 0)  # this test's own read: not the package's
      p = dsp.build(dsp.make_parser().parse_args(self.tiny() + self.shape(2, 1)))
      self.assertTrue(p.local)
    self.assertEqual(
        ran,
        [
            "ds_ep_pipeline.cross_slice_warning",
            "transfer.resolve",
            "jax.process_index",
            "device.process_index read in ds_ep_pipeline.py <lambda>",
            "Pipeline.local read after dsp.build",
        ],
    )

  def test_1f1b(self):
    """1F1B on two stages of no decoder layer -- the embedding's chunk, then the head's -- with all of check's flags:
    --bench and the profile too.  On TINY's layers: test_under_the_proxy, and at V=2 test_breadth_and_interleaved
    (scheduled_only)."""
    self.check(self.shape(2, 1, split=(0, 0)) + ["--schedule", "1f1b"])

  def paced_zbh2(self, extra, **kw):
    """zbh2 with the last chunk split (check of `extra`, `kw`), its I's and AI's paced as on one host's own TPU client
    (Pipeline.pace_i, forced: CPU devices allocate no output at issue): the waits look at the step's own W buffers
    alone, and some I or AI waits."""
    waits, pace = [], dsp.Pipeline._pace  # pylint: disable=protected-access

    def paced(p, st, op):
      waits.append(st.last_i.get(op.c) is not None)
      return pace(p, st, op)

    with mock.patch.object(dsp, "allocates_at_issue", return_value=True), mock.patch.object(dsp.Pipeline, "_pace", paced):
      rec = self.check(extra + ["--schedule", "zbh2", "--zb-split-last", "on"], **kw)
    self.assertTrue(rec["zb"]["paced"])
    self.assertTrue(any(waits), waits)

  def test_zbh2_split_last(self):
    """paced_zbh2 on the least a split last chunk takes: two stages -- the embedding's chunk, then one dense layer
    (--dense-layers) and the head, cut into AI and W -- and two microbatches, the second AI waiting on the first's W
    buffer; the weights from host-drawn --init-from files, one warm-up step, no --bench or profile.  At four stages of
    TINY's layers, the middle chunks' I's paced too, with --bench and the profile: test_zbh2_split_last_four_stages
    (scheduled_only)."""
    extra = ["--dense-layers", "1", "--warmup", "1"]
    self.paced_zbh2(self.shape(2, 1, split=(0, 1), mb=2) + extra, init_from=True, bench=False)

  def mtp_from_files(self, extra, **kw):
    """1F1B over collective-permute boundaries (PermuteChannel: both sides this process's), MTP's tied embedding over
    them, and the weights from --init-from chunk files: every stage's read, none skipped (check of `extra`, `kw`)."""
    rec = self.check(extra + ["--schedule", "1f1b", "--transport", "ppermute", "--mtp", "1"], init_from=True, **kw)
    self.assertEqual(rec["config"]["transport"], "ppermute")

  def test_ppermute_mtp_init_from(self):
    """mtp_from_files on two stages of no decoder layer -- MTP's MoE layer, on the head's chunk, is the one -- one
    microbatch and one warm-up step, no --bench or profile.  On TINY's layers, four microbatches and two steps, with
    them: test_ppermute_mtp_init_from_layers (scheduled_only)."""
    self.mtp_from_files(self.shape(2, 1, split=(0, 0), mb=1) + ["--warmup", "1"], bench=False)

  def test_mem_probe(self):
    """mem_probe prices every stage in one controller (ds_ep_aot.report over every stage, `local` not looked at),
    its lines untagged: two stages of no decoder layer."""
    from maxtext.experimental.mpmd.jax import mem_probe  # pylint: disable=import-outside-toplevel

    ran = []
    with self.armed(ran), contextlib.redirect_stdout(io.StringIO()) as out:
      rows = mem_probe.main(self.tiny() + self.shape(2, 1, split=(0, 0)) + ["--schedule", "1f1b"])
    self.assertEqual(ran, [])
    self.assertEqual([r["stage"] for r in rows], [0, 1])
    self.assertNotIn("[p", out.getvalue())

  @pytest.mark.scheduled_only
  def test_breadth_and_interleaved(self):
    for schedule in ("breadth", "interleaved"):
      with self.subTest(schedule=schedule):
        self.check(self.shape(2, 2) + ["--schedule", schedule])

  @pytest.mark.scheduled_only
  def test_dualpipev(self):
    """DualPipeV on V placement, an F&B pair program on every stage (stage 0's holding the fused last chunk's)."""
    rec = self.check(self.shape(2, 2) + ["--schedule", "dualpipev"])
    self.assertEqual(rec["config"]["placement"], "v")

  @pytest.mark.scheduled_only
  def test_zbh1_and_zbh2(self):
    """zbh1 with the last chunk split too (--zb-split-last on, unpaced; test_zbh2_split_last paces it) and zbh2 with
    it fused (the default)."""
    for schedule, extra in (("zbh1", ["--zb-split-last", "on"]), ("zbh2", [])):
      with self.subTest(schedule=schedule):
        self.check(self.shape(4, 1) + ["--schedule", schedule] + extra)

  # PR-time cover: test_zbh2_split_last
  @pytest.mark.scheduled_only
  def test_zbh2_split_last_four_stages(self):
    """paced_zbh2 at four stages of TINY's layers, one a chunk: the middle chunks' I's paced as well as the last
    chunk's AI's."""
    self.paced_zbh2(self.shape(4, 1))

  # PR-time cover: test_ppermute_mtp_init_from
  @pytest.mark.scheduled_only
  def test_ppermute_mtp_init_from_layers(self):
    """mtp_from_files on two stages of TINY's layers, one a chunk, and four microbatches, with --bench and the
    profile."""
    self.mtp_from_files(self.shape(2, 1))

  @pytest.mark.scheduled_only
  def test_under_the_proxy(self):
    """The proxy's devices standing in: Pathways' own lines run (the norm hops as prebuilt Channels, the per-stage
    collectives' log, one read of the warm-up's gradient norm and loss), none of the multi-controller ones."""
    with env(MPMD_FAKE_SLICES="2"):
      self.check(self.shape(2, 1) + ["--schedule", "1f1b", "--layout", "slices"], proxy=True)


# A child process's program: ds_ep_pipeline.main (its flags the program's) as a Pathways run takes it, on the CPU
# devices of the child's environment -- the mode's two answers, pathways.initialize's (the process's) and
# pathways.is_proxy_device's (its devices'), patched to say Pathways, so that main and the Pipeline take every branch
# they take only there.
AS_PATHWAYS = """\
import sys
from unittest import mock
from maxtext.experimental.mpmd.jax import ds_ep_pipeline, pathways
with mock.patch.object(pathways, "initialize", lambda: True):
  with mock.patch.object(pathways, "is_proxy_device", lambda d: True):
    ds_ep_pipeline.main(sys.argv[1:])
"""


def child_xla_flags(devs):
  """XLA_FLAGS for a child process of `devs` CPU devices: this process's own flags -- in a CPU test run
  tests/conftest.py's compile flags, which take about a third off a child's compile time -- less its device count and
  YNN setting, then multihost_test._env's (`devs` devices, XLA:CPU's YNN fusions off)."""
  drop = ("--xla_force_host_platform_device_count=", testing.YNN_FLAG + "=")
  own = [f for f in os.environ.get("XLA_FLAGS", "").split() if not f.startswith(drop)]
  return " ".join(own + [multihost_test._env(devs)["XLA_FLAGS"]])  # pylint: disable=protected-access


@testing.needs_devices(4)
class OneProcessSlices(unittest.TestCase):
  """The path a Pathways run takes, on CPU devices: ONE process, --layout slices over two fake slices
  (MPMD_FAKE_SLICES=2) of FSDP x EP stages (testing.stage_axes: 2 x 2 on 8 devices, 1 x 2 on 4), every boundary a
  strict transfer.Channel (--transport native) -- the single-process reference of multihost_test.py's two-slice runs
  (`_slices_args`) -- and main's and the Pipeline's Pathways-only branches taken (AS_PATHWAYS): the warm-up's one
  device_get of the gradient norm and the loss, the norm's hops through prebuilt Channels, the stages' collective
  lines -- against the same pipeline on the plain one-process path, run beside it: --layout physical, no fake slices,
  collective-permute boundaries (--transport ppermute), no Pathways branch.  Two runs, each precompiled in a child
  process of as many CPU devices as this one's stages take, both under child_xla_flags (XLA:CPU's YNN fusions off).
  The stages hold the same devices either way and a boundary copy or a hop moves bits, so every warmup loss and
  gradient norm is the reference's bit for bit.  Every PR on stages of no decoder layer, about 7 s on one CPU core;
  on the two-slice runs' own pipeline, TINY's layers, over a minute: scheduled_only."""

  def pipeline(self, args, devs, extra_env, as_pathways=False):
    """One run of ds_ep_pipeline (`args`, `extra_env` added to the environment) in a child process on `devs` CPU
    devices, under child_xla_flags -> (its record, output); `as_pathways`: AS_PATHWAYS runs it, in
    multihost_test.run_single's environment."""
    d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    args = args + ["--json", f"{d}/r.json"]
    extra_env = dict(extra_env, XLA_FLAGS=child_xla_flags(devs))
    if as_pathways:
      child_env = multihost_test._env(devs, **extra_env)  # pylint: disable=protected-access
      r = subprocess.run(
          [sys.executable, "-c", AS_PATHWAYS, *args],
          cwd=multihost_test.ROOT,
          env=child_env,
          capture_output=True,
          text=True,
          timeout=600,
          check=False,
      )
      rc, out = r.returncode, r.stdout + r.stderr
    else:
      rc, out = multihost_test.run_single(args, devs, env=extra_env)
    self.assertEqual(rc, 0, out[-4000:])
    with open(f"{d}/r.json", encoding="utf-8") as f:
      return json.load(f), out

  def check(self, extra=()):
    """The two runs of the two-slice pipeline (slices_args) with `extra`, its flags that override."""
    a = testing.stage_axes()
    args, devs, per = slices_args(a) + list(extra), 2 * a["fsdp"] * a["ep"], a["fsdp"] * a["ep"]
    r, out = self.pipeline(args + ["--transport", "native"], devs, {"MPMD_FAKE_SLICES": "2"}, as_pathways=True)
    self.assertIn("pathways", r["provenance"])  # the Pipeline's devices answered Pathways
    self.assertRegex(out, r"stage 1: EP collectives \S+, FSDP collectives \S+")  # main's Pathways-only lines
    self.assertNotIn("processes", r)  # one process: no multi-controller record fields
    for stage, ids in enumerate((range(per), range(per, devs))):  # stage s: slice s, its devices in id order
      held = "".join(rf"{i}@\S+ " for i in ids)
      self.assertRegex(r["summary"], rf"stage {stage}: \{{'fsdp': {a['fsdp']}, 'expert': {a['ep']}\}} {held}")
    self.assertRegex(out, r"precompiled \d+ programs")
    losses, gnorms = r["warmup_losses"], r["warmup_gnorms"]
    self.assertTrue(all(map(math.isfinite, losses + gnorms)), (losses, gnorms))
    self.assertLess(losses[-1], losses[0])
    plain = [x if x != "slices" else "physical" for x in args]
    self.assertIn("physical", plain)
    ref, _ = self.pipeline(plain + ["--transport", "ppermute"], devs, {})
    self.assertEqual((losses, gnorms), (ref["warmup_losses"], ref["warmup_gnorms"]))

  def test_one_process_two_fake_slices_native(self):
    """check on one chunk a stage of no decoder layer -- the embedding's on slice 0, the head's on slice 1 -- and one
    microbatch.  On the two-slice runs' pipeline itself: test_two_slice_runs_pipeline (scheduled_only)."""
    per = math.prod(testing.stage_axes().values())
    self.check(f"--vv 1 --layers 0 --layer-split 0,0 --mb 1 --gbs {per}".split())

  # PR-time cover: test_one_process_two_fake_slices_native
  @pytest.mark.scheduled_only
  def test_two_slice_runs_pipeline(self):
    """check on multihost_test's two-slice pipeline as it is: two chunks a stage of TINY's layers."""
    self.check()


def one_slice_problem(devs):
  """Why OnTpu cannot run on `devs`, a job's TPU devices -> a message, or None where they are one slice: its tests cut
  the devices into two fake slices (MPMD_FAKE_SLICES=2), which ds_ep_pipeline.slice_groups refuses on the devices of
  several slices ("these devices are on slices [0, 1] of their own; unset it") -- an error where the job, not the
  code, does not fit, as on a GKE job of two slices."""
  slices = sorted({k for k in map(dsp.slice_index, devs) if k is not None})
  if len(slices) > 1:
    return f"runs on one slice, cut into two (MPMD_FAKE_SLICES=2); these {len(devs)} devices are on slices {slices}"
  return None


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class OnTpuTopology(unittest.TestCase):
  """OnTpu cuts one slice into its two fake slices (MPMD_FAKE_SLICES=2), so on a job of several slices, which
  MPMD_FAKE_SLICES refuses, it skips, saying why (one_slice_problem); one slice of 4n devices, Pathways' or a TPU
  VM's, runs.  Devices faked: no backend, milliseconds."""

  @staticmethod
  def devices(n, slices=None):
    """`n` fake TPU devices of `slices` slices (None: devices without a slice_index, as CPU's are)."""
    return [types.SimpleNamespace(id=i, slice_index=None if slices is None else i * slices // n) for i in range(n)]

  def test_one_slice_runs(self):
    for n, slices in ((4, 1), (8, 1), (8, None), (16, 1), (128, 1)):
      with self.subTest(n=n, slices=slices):
        self.assertIsNone(one_slice_problem(self.devices(n, slices)))

  def test_several_slices_skip(self):
    for n in (8, 256):
      want = rf"^runs on one slice, cut into two \(MPMD_FAKE_SLICES=2\); these {n} devices are on slices \[0, 1\]$"
      with self.subTest(n=n):
        self.assertRegex(one_slice_problem(self.devices(n, 2)), want)
        with (
            mock.patch.object(testing, "tpu_devices", lambda n=n: self.devices(n, 2)),
            self.assertRaisesRegex(unittest.SkipTest, want),
        ):
          OnTpu.setUpClass()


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


@pytest.mark.xdist_group(name="pathways_test.every_pr")
class TieTpuContract(unittest.TestCase):
  """default_effort and tie_differences, FsdpFlagsOnTpu's unsplit tie against its untied twin on a TPU.  No devices."""

  def test_contract(self):
    """tie_differences, FsdpFlagsOnTpu's tie against its untied twin: at XLA's default effort every output bit for bit;
    at O0 (default_effort False) a hosted gather's bit for bit and every other output within tpu_split_tol's bound
    without excess precision -- an RMSNorm scale's TPU_SPLIT_NORM_TOL, any other's TPU_SPLIT_NEP_TOL."""
    prev = jax.config.jax_optimization_level
    self.addCleanup(jax.config.update, "jax_optimization_level", prev)
    for level, want in (("UNKNOWN", True), ("O0", False), ("O2", False)):
      jax.config.update("jax_optimization_level", level)
      self.assertEqual(default_effort(), want, level)
    names = ("[0]", "[1]['decoder_norm']['scale']", "[1]['logits_dense']['kernel']", "[3][0]")  # the last a gather's
    offs = (0.005, 0.03, 0.03, 1e-6)

    def outs(moved=False):  # each output's largest value 1 (element 0), element 3 moved by its offset
      rows = []
      for n, o in zip(names, offs):
        a = np.zeros(8, np.float32)
        a[0], a[3] = 1.0, (o if moved else 0.0)
        rows.append((n, a, n == names[-1]))
      return rows

    self.assertEqual(tie_differences(outs(), outs(), bitwise=True), [])
    for bitwise, bounds in ((True, [0.0] * 4), (False, [TPU_SPLIT_NEP_TOL, TPU_SPLIT_NORM_TOL, TPU_SPLIT_NEP_TOL, 0.0])):
      got = tie_differences(outs(moved=True), outs(), bitwise)
      self.assertEqual([(n, b) for n, _, b in got], list(zip(names, bounds)), bitwise)
      np.testing.assert_allclose([r for _, r, _ in got], offs, rtol=1e-6)
    # at O0 the two within their bounds pass, the kernel moved 3% (> TPU_SPLIT_NEP_TOL) and the gather's do not
    self.assertEqual([n for n, r, b in tie_differences(outs(moved=True), outs(), False) if not r <= b], list(names[2:]))


@pytest.mark.tpu_only
class OnTpu(unittest.TestCase):
  """The TINY two-stage pipeline in THIS process on TPUs with 4 devices or more -- Pathways' through the IFRT proxy
  (one client may hold a proxy: never a child) or a TPU VM's own (McJAX) -- on the path a Pathways run takes:
  --layout slices over two fake slices of the devices (MPMD_FAKE_SLICES=2: a TPU VM's devices are one slice, and
  Pathways' all report slice 0), the EP collectives pinned (Pathways' offload probe answers where McJAX's libtpu does
  not, which would change the plan).  N devices make two stages of FSDP N/4 x EP 2: 1 x 2 on MaxText CI's v6e-4, 2 x 2
  on a tpu7x-8.  On a job of several slices, which MPMD_FAKE_SLICES refuses, it skips, saying why
  (one_slice_problem, OnTpuTopology).

  - main end to end with --bench and --json: the run record written, the step timed, the losses finite and falling;
    under Pathways the mode in the record's provenance, and no peak HBM (the proxy keeps no memory statistics); with
    MAXTEXT_MPMD_PATHWAYS_TRACE_DIR=gs://... there, a profiled step whose session holds a worker's device planes.
  - The boundaries' device-to-device copies (--transport native; one IFRT CopyArrays each under Pathways) against
    collective-permute programs (--transport ppermute): the same programs on the stages, the same bits through either
    copy -- every loss and gradient norm bit for bit, on whatever compiler the backend runs (a Pathways server
    compiles with its image's XLA and libtpu, not the client's).
  - The zero-bubble schedules against 1F1B by the TPU contract (`assert_near_1f1b`), zbh2 against zbh1 bit for bit,
    on four stages (8 devices or more), the last chunk fused (the default) and split (--zb-split-last on); on two,
    where it is the one split (scheduled_only); at two stages without it, where nothing splits, bit for bit against
    1F1B.

  MaxText's CI runs its tpu_only tests both ways, on a v6e-4.  On Pathways one client may hold the proxy at a time:
  run this class in a pytest process of its own (no test here starts a child interpreter there),

      JAX_PLATFORMS=proxy JAX_BACKEND_TARGET=grpc://127.0.0.1:29000 MAXTEXT_MPMD_REQUIRE_TPU=1 \\
          python3 -m pytest -q tests/unit/mpmd_test/pathways_test.py -k OnTpu
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    devs = testing.tpu_devices()
    testing.require_tpu(len(devs) >= 4 and len(devs) % 4 == 0, "TPU devices, 4 or a multiple of 4")
    if (why := one_slice_problem(devs)) is not None:  # TPUs, but a job its fake slices do not fit
      raise unittest.SkipTest(why)
    cls.n, cls.on_pathways = len(devs), pathways.is_proxy_device(devs[0])

  def test_tiny_pipeline(self):
    d = self.enterContext(tempfile.TemporaryDirectory())  # pylint: disable=consider-using-with
    self.enterContext(env(MPMD_FAKE_SLICES="2"))
    # TINY, precompiled (Pathways' default: precompiled programs dispatch faster through the proxy)
    args = slices_args({"fsdp": self.n // 4, "ep": 2}) + ["--ep-collectives", "xla"]
    trace = os.environ.get("MAXTEXT_MPMD_PATHWAYS_TRACE_DIR") if self.on_pathways else None
    extra = ["--profile", f'{trace.rstrip("/")}/pathways_test', "--profile-steps", "1"] if trace else []
    native = dsp.main(args + ["--transport", "native", "--bench", "--steps", "2", "--json", f"{d}/r.json", *extra])
    with open(f"{d}/r.json", encoding="utf-8") as f:
      rec = json.load(f)
    self.assertEqual(rec["warmup_losses"], native["warmup_losses"])
    self.assertGreater(rec["step_ms"], 0)
    losses, gnorms = native["warmup_losses"], native["warmup_gnorms"]
    self.assertTrue(all(map(math.isfinite, losses + gnorms)), (losses, gnorms))
    self.assertLess(losses[-1], losses[0])
    if self.on_pathways:
      self.assertEqual(rec["provenance"]["pathways"]["backend"], "proxy/pathways")
      self.assertIsNone(rec["peak_hbm_gib"])
    else:
      self.assertNotIn("pathways", rec["provenance"])
    if trace:
      self.assertIn("profile_session", native, native.get("profile_error"))  # the trace's error, where it failed
      self.check_trace(native["profile_session"])
    permuted = dsp.main(args + ["--transport", "ppermute"])
    self.assertEqual((permuted["warmup_losses"], permuted["warmup_gnorms"]), (losses, gnorms))

  def test_zero_bubble(self):
    """zbh1 and zbh2 -- the two middle chunks' backwards split into I and W, as the command line runs them by
    default, and with the fused last chunk split into AI and W too (--zb-split-last on) -- against 1F1B on four stages
    of FSDP N/8 x EP 2, two a fake slice (--layout slices at two stages a slice, the GKE runs' layout; a chip a stage
    on a tpu7x-8), precompiled, on whatever compiler the backend runs: zbh1's warmup losses and gradient norms 1F1B's
    by the TPU contract (`assert_near_1f1b`: XLA:TPU fuses I and W unlike the backward they are cut from; the first
    loss bit for bit only where the last chunk keeps its fused program), zbh2's zbh1's bit for bit.  The split needs a
    middle chunk, three stages or more: it skips below 8 devices (MaxText CI's v6e-4)."""
    if self.n < 8:
      self.skipTest(f"needs 8 TPU devices or more (four stages of EP 2: a middle chunk to split), have {self.n}")
    self.enterContext(env(MPMD_FAKE_SLICES="2"))
    fsdp = self.n // 8
    args = [x for x in multihost_test.TINY if x != "--no-precompile"] + (
        f"--stages 4 --vv 1 --fsdp {fsdp} --ep 2 --gbs {8 * fsdp} --mb 4 --layers 4 --layout slices "
        "--transport native --ep-collectives xla"
    ).split()
    ref = dsp.main(args + ["--schedule", "1f1b"])
    self.assertTrue(all(map(math.isfinite, ref["warmup_losses"] + ref["warmup_gnorms"])), ref)
    for split_last, extra in ((False, []), (True, ["--zb-split-last", "on"])):
      with self.subTest(split_last=split_last):
        got = {name: dsp.main(args + ["--schedule", name, *extra]) for name in dsp.ZB_SCHEDULES}
        print(
            f"zero bubble on TPU (split last {split_last}): 1f1b {ref['warmup_losses']} {ref['warmup_gnorms']}; "
            + "; ".join(f"{n} {g['warmup_losses']} {g['warmup_gnorms']}" for n, g in got.items()),
            flush=True,
        )
        for name, g in got.items():
          self.assertEqual((g["zb"]["split_chunks"], g["zb"]["split_last"]), ([1, 2, 3][: 2 + split_last], split_last))
        assert_near_1f1b(self, got["zbh1"], ref, f"zbh1 (split last {split_last})", same_forward=not split_last)
        self.assertEqual(
            (got["zbh2"]["warmup_losses"], got["zbh2"]["warmup_gnorms"]),
            (got["zbh1"]["warmup_losses"], got["zbh1"]["warmup_gnorms"]),
        )

  def test_zero_bubble_two_stages(self):
    """At two stages of FSDP N/4 x EP 2, a fake slice each, nothing splits (chunk 0's backward stays whole, and the
    fused last chunk without --zb-split-last): zbh1 runs 1F1B's order, zbh2 one more warmup forward, the same programs
    and every chunk's gradients added in microbatch order -- every warmup loss and gradient norm 1F1B's bit for bit,
    on whatever compiler the backend runs.  Runs on 4 devices (MaxText CI's v6e-4)."""
    self.enterContext(env(MPMD_FAKE_SLICES="2"))
    fsdp = self.n // 4
    args = [x for x in multihost_test.TINY if x != "--no-precompile"] + (
        f"--stages 2 --vv 1 --fsdp {fsdp} --ep 2 --gbs {8 * fsdp} --mb 4 --layers 2 --layout slices "
        "--transport native --ep-collectives xla"
    ).split()
    ref = dsp.main(args + ["--schedule", "1f1b"])
    self.assertTrue(all(map(math.isfinite, ref["warmup_losses"] + ref["warmup_gnorms"])), ref)
    for name in dsp.ZB_SCHEDULES:
      with self.subTest(schedule=name):
        got = dsp.main(args + ["--schedule", name])
        self.assertNotIn("zb", got)  # no split chunk: no 'zb' block
        self.assertEqual((got["warmup_losses"], got["warmup_gnorms"]), (ref["warmup_losses"], ref["warmup_gnorms"]))

  @pytest.mark.scheduled_only
  def test_zero_bubble_split_last(self):
    """zbh1 and zbh2 with the last chunk split too (--zb-split-last on) against 1F1B on two stages of FSDP N/4 x EP
    2, a fake slice each, precompiled: the last chunk the one split (its F the forward, head, loss and input gradient,
    its W its layers' weight gradients), on whatever compiler the backend runs -- zbh1's warmup losses and gradient
    norms 1F1B's by the TPU contract (`assert_near_1f1b`), zbh2's zbh1's bit for bit.  scheduled_only:
    --zb-split-last is off by default, and the contract was measured on a tpu7x-8 only (this test runs on MaxText
    CI's v6e-4 too)."""
    self.enterContext(env(MPMD_FAKE_SLICES="2"))
    fsdp = self.n // 4
    args = [x for x in multihost_test.TINY if x != "--no-precompile"] + (
        f"--stages 2 --vv 1 --fsdp {fsdp} --ep 2 --gbs {8 * fsdp} --mb 4 --layers 2 --layout slices "
        "--transport native --ep-collectives xla"
    ).split()
    ref = dsp.main(args + ["--schedule", "1f1b"])
    self.assertTrue(all(map(math.isfinite, ref["warmup_losses"] + ref["warmup_gnorms"])), ref)
    got = {name: dsp.main(args + ["--schedule", name, "--zb-split-last", "on"]) for name in dsp.ZB_SCHEDULES}
    print(
        f"split last on TPU: 1f1b {ref['warmup_losses']} {ref['warmup_gnorms']}; "
        + "; ".join(f"{n} {g['warmup_losses']} {g['warmup_gnorms']}" for n, g in got.items()),
        flush=True,
    )
    for name, g in got.items():
      self.assertEqual((g["zb"]["split_chunks"], g["zb"]["split_last"]), ([1], True), name)
    assert_near_1f1b(self, got["zbh1"], ref, "zbh1 split last", same_forward=False)
    self.assertEqual(
        (got["zbh2"]["warmup_losses"], got["zbh2"]["warmup_gnorms"]),
        (got["zbh1"]["warmup_losses"], got["zbh1"]["warmup_gnorms"]),
    )

  def check_trace(self, session):
    """The session holds a Pathways worker's file (server-*.xplane.pb) with device planes."""
    from maxtext.experimental.mpmd.jax import xprof_utils as xprof  # pylint: disable=import-outside-toplevel

    files = xprof_align.find_xplanes(session)
    workers = [f for f in files if os.path.basename(f).startswith("server-")]
    self.assertTrue(workers, files)
    found = []
    for w in workers:
      with tempfile.NamedTemporaryFile(suffix=".xplane.pb") as f:
        f.write(xprof_align.read_bytes(w))
        f.flush()
        if xprof.has_device_planes(f.name):
          found.append(w)
    self.assertTrue(found, workers)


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


@pytest.mark.tpu_only
@pytest.mark.tpu7x_only
class FsdpSlicesOnTpu(unittest.TestCase):
  """--fsdp-pieces time's parts of slices on a TPU's own compiler and collectives, in this process (a TPU VM's client
  or Pathways'), 8 devices (a tpu7x-8):

  - ds_ep_test.check_parts: each tiny DeepSeek chunk cut by hand over three hosts, whose parts of slices -- run in host
    order, each staging buffer handed on -- assemble the whole leaves' gather and reduce-scatter, under XLA's
    collectives: on two stages of 4 devices (fsdp 2 x ep 2; under McJAX the stage holding chip (0,0,0) runs its
    collectives on the TensorCore, the other offloads them where libtpu does) bit for bit, and on one stage of 8
    (fsdp 2 x ep 4) the gathers bit for bit and each reduce-scatter's gradients within RS_ULPS ulps of a leaf's
    largest magnitude: there a slice's reduce-scatter sums in another order than the whole leaf's (on a tpu7x-8,
    2026-12-05, libtpu's default options and the repository's tpu7x flag set alike: fp32 gradients 1.21 ulps at
    most, the last bit; bf16 ones one ulp in a fifth of a leaf's elements).  In fp32 and in the TPU7x runs' bf16
    (weights, accumulators and reduce-scatters).
  - the tiny pipeline cut by the time-balanced plan (ds_ep_test.TINY_FSDP_COST) against the leaf plan with the same
    hosts (pf_split / rs_split M), at 4-device stages, in fp32 and bf16, one loop and two steps without the clip
    (grad_clip 0): every gradient bit for bit, so the losses and params, and the sumsqs and gradient norms to 1e-6
    (ds_ep_test.assert_same_run(regrouped, unclipped)) -- so measured on that tpu7x-8.  Only the 8-device stage's
    reduce-scatters round otherwise: what a cut plan changes in a step's numbers there, and only there, is that order.
    At 4 devices a stage's sumsq sums the hosts' partial sums, which the cut groups otherwise, so it may round
    otherwise, and with the clip on its scale then rounds otherwise too: under local Pathways (2026-12-07) stage 0's
    fp32 sumsq came out an ulp apart (stage 1's equal, every gradient bit for bit), the clip scale moved the fp32
    rounding of 10.6% of the params after step 0 by an ulp, and step 1's loss differed by 1.6e-6 and its gradient norm
    by 4.1e-5 relative; with the clip off both steps were bit for bit.  So the clip stays off here: the steps then show
    everything but the sumsq's grouping.  (Under McJAX the two groupings rounded alike for these values.)"""

  # how far an 8-device stage's slices of a reduce-scatter may sum otherwise than the whole leaf's (check_parts' rs_ulps)
  RS_ULPS = 4

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    devs = testing.tpu_devices()
    testing.require_tpu(len(devs) == 8, "8 TPU devices (a tpu7x-8)")

  @staticmethod
  def bf16(scfg):
    """scfg in the TPU7x runs' dtypes: bf16 weights and compute, accumulators and reduce-scatters."""
    import jax.numpy as jnp  # pylint: disable=import-outside-toplevel

    return dataclasses.replace(
        scfg,
        acc_dtype=jnp.bfloat16,
        rs_dtype=jnp.bfloat16,
        model=scfg.model.replace(dtype=jnp.bfloat16, weight_dtype=jnp.bfloat16),
    )

  def test_parts_assemble_the_whole_leaf(self):
    from tests.unit.mpmd_test import ds_ep_test  # pylint: disable=import-outside-toplevel

    four = ds_ep_test.tiny_xla(layers=4, fsdp_collectives="xla")
    eight = ds_ep_test.tiny_xla(layers=4, fsdp=2, ep=4, fsdp_collectives="xla")
    one = {"n_stages": 1, "chunks_per_stage": 2, "global_batch": 32}
    for what, scfg, kw in (
        ("4 devices, fp32", four, {}),
        ("4 devices, bf16", self.bf16(four), {}),
        ("8 devices, fp32", eight, {**one, "rs_ulps": self.RS_ULPS}),
        ("8 devices, bf16", self.bf16(eight), {**one, "rs_ulps": self.RS_ULPS}),
    ):
      with self.subTest(what):
        worst = ds_ep_test.check_parts(self, scfg, what, **kw)
        print(
            f"\n  parts of slices on TPU, {what}: gradients' worst difference {worst:.3g} ulps of a leaf's largest",
            flush=True,
        )

  def test_runs_as_the_leaf_plan(self):
    from tests.unit.mpmd_test import ds_ep_test  # pylint: disable=import-outside-toplevel

    # no clip: a regrouped sumsq reaches no update (the class's docstring)
    scfg = ds_ep_test.tiny_xla(layers=4, fsdp_collectives="xla", grad_clip=0.0)
    for dtype, s in (("float32", scfg), ("bfloat16", self.bf16(scfg))):
      with self.subTest(dtype):
        k = {"n_micro": 4, "global_batch": 16, "schedule": "breadth", "fsdp_scope": "repeat"}
        p = ds_ep_test.time_pipe(s, **k)
        q = ds_ep_test.pipe(s, **k, pf_split=p.pf_split, rs_split=p.rs_split)
        self.assertEqual((sorted(p.pf), sorted(p.rs_at)), (sorted(q.pf), sorted(q.rs_at)), "the same host ops")
        cut = sum(1 for op in p.ops() for kd in "GR" if p.piece_runs(op.j, kd))
        self.assertGreater(cut, 8)
        got, want = ds_ep_test.mode_run(p, 1, 2), ds_ep_test.mode_run(q, 1, 2)
        differ = [path for (path, a), (_, b) in zip(got["grads"], want["grads"], strict=True) if not np.array_equal(a, b)]
        print(
            f"\n  fsdp pieces on TPU, {dtype}: {cut} parts of slices; first loss {got['loss']!r} vs {want['loss']!r}; "
            f"{len(differ)} of {len(got['grads'])} gradient leaves differ {differ[:3]}; warm-up losses {got['losses']} "
            f"vs {want['losses']}, gnorms {got['gnorms']} vs {want['gnorms']}",
            flush=True,
        )
        ds_ep_test.assert_same_run(
            self, got, want, f"{dtype}: time vs leaf pieces on TPU", regrouped=True, unclipped=True
        )


@pytest.mark.tpu_only
@pytest.mark.tpu7x_only
class FsdpFlagsOnTpu(unittest.TestCase):
  """The FSDP flags on a TPU's own compiler and collectives, in this process (a TPU VM's client or Pathways'), on two
  stages of 4 devices of a tpu7x-8 (tiny DeepSeek at fsdp 2 x ep 2, XLA's collectives, V=2, M=4, breadth with weights
  per visit):

  - every program --fsdp-tie gap ties against its untied twin in bf16, both compiled without excess precision
    (testing.NO_EXCESS_PRECISION): bit for bit at these widths at XLA's default effort, as XLA:CPU holds them
    (ds_ep_test.FsdpTies); with excess precision on they part (the tie rounds y), which ds_ep_qwen_test.QwenFsdpTies
    bounds on CPU and the TPU7x runs read on TPU.  So under batch split too (tiny Qwen, two rows a device: the anchor
    is the halves split_layers returns, concatenated after it -- ds_ep "FSDP ties").  Not at every width: with a wider
    head the barrier moved a few elements of one output of some tied programs, unsplit and under batch split (ds_ep
    "FSDP ties").  Nor at every effort: at the O0 that MaxText's tests/conftest.py compiles a pytest session's TPU
    programs at (`default_effort`), XLA tiles the unsplit tied programs' head reductions otherwise and their bf16 sums
    round otherwise -- on that tpu7x-8 under McJAX (2026-12-12), under the repository's flag set the decoder norm
    scale's gradient in all four, by up to 0.89% of its largest value; under libtpu's defaults dx and every gradient
    of 3F0 (of 3F1-3F3 all but one), the norm scales' by up to 0.89%, the others' 0.36% -- while the loss and the
    hosted gathers' outputs stayed bit for bit, and under batch split every output.  So at O0 the unsplit tie is held
    by `tie_differences`: a hosted gather's output bit for bit, every other output by the split's contract without
    excess precision (`tpu_split_tol`), 2.8 times the largest seen and more.  At these widths an anchor on the halves'
    concatenation compiles bit for bit too: ds_ep_qwen_test.QwenFsdpTies' test_structure (check_tied), not this
    class, catches the anchor going back onto it;
  - --fsdp-pieces time, --fsdp-tie gap, --embed-bwd storage, --head-gather wait and --rs-end all at once against every
    flag off, one loop and two steps in fp32 without the clip (grad_clip 0): every gradient bit for bit, so the losses
    and params, and the sumsqs and gradient norms to 1e-6 (ds_ep_test.assert_same_run regrouped, unclipped) -- the
    parity ds_ep_qwen_test.QwenFsdpFlags holds on CPU -- with the pieces cut by ds_ep_test.TINY_FSDP_COST, and by
    TINY_FSDP_COST_RAW, whose tie window (as --fsdp-cost-model tpu7x-raw's, McJAX's alone) packs the tied programs'
    gathers otherwise under McJAX.  The clip stays off for FsdpSlicesOnTpu's reason: the stage that reduces at its end
    sums other partial sums into its sumsq (Pipeline's rs_end), which may round otherwise, and with the clip on its
    scale then rounds every update otherwise.  Under McJAX with the repository's flag set (2026-12-12) stage 1's
    sumsq came out an ulp apart at either effort, and at O0 the step-0 gradient norm too, above the clip: 10.6% of
    the params moved after step 0 and step 1's gradient norm by 3.3e-5 relative; with the clip off both steps were
    bit for bit."""

  KW = {"n_micro": 4, "global_batch": 16, "schedule": "breadth", "fsdp_scope": "repeat"}

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    devs = testing.tpu_devices()
    testing.require_tpu(len(devs) == 8, "8 TPU devices (a tpu7x-8)")

  def test_ties_without_excess_precision(self):
    from tests.unit.mpmd_test import ds_ep_test  # pylint: disable=import-outside-toplevel

    scfg = ds_ep_test.tiny(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", **ds_ep_test.XLA_KERNELS)
    if not ds_ep_test.HAVE_TOKAMAX:
      scfg = dataclasses.replace(scfg, model=scfg.model.replace(attention_kernel="reference"))
    p, q = ds_ep_test.pipe(scfg, fsdp_tie="gap", **self.KW), ds_ep_test.pipe(scfg, **self.KW)
    self.assertEqual(len(p.fsdp_ties), 4)
    bitwise = default_effort()  # at O0 by the split's contract (the class's docstring)
    for j in p.fsdp_ties:
      got, want = (tie_outputs(r, j, testing.NO_EXCESS_PRECISION) for r in (p, q))
      diffs = tie_differences(got, want, bitwise)
      print(
          f"\n  tie on TPU, bf16 without excess precision, effort {jax.config.jax_optimization_level}, "
          f"{p.op_name(j)}: {len(diffs)} of {len(got)} outputs differ, by up to "
          f"{max((r for _, r, _ in diffs), default=0.0):.3g} of an output's largest value {[d[0] for d in diffs][:3]}",
          flush=True,
      )
      self.assertEqual([d for d in diffs if not d[1] <= d[2]], [], p.op_name(j))

  def test_batch_split_ties_without_excess_precision(self):
    from tests.unit.mpmd_test import ds_ep_qwen_test, ds_ep_test  # pylint: disable=import-outside-toplevel

    scfg = ds_ep_qwen_test.qtiny(
        layers=4, fsdp=2, ep=2, fsdp_collectives="xla", batch_split=True, **ds_ep_test.XLA_KERNELS
    )
    if not ds_ep_test.HAVE_TOKAMAX:
      scfg = dataclasses.replace(scfg, model=scfg.model.replace(attention_kernel="reference"))
    kw = {**self.KW, "global_batch": 32}  # two rows a device: the batch split's halves
    p, q = ds_ep_test.pipe(scfg, fsdp_tie="gap", **kw), ds_ep_test.pipe(scfg, **kw)
    self.assertEqual((len(p.fsdp_ties), p.progs[p.C - 1].split), (4, True))
    for j in p.fsdp_ties:
      got, want = (ds_ep_test.program_outputs(r, r.ops()[j], 7, testing.NO_EXCESS_PRECISION) for r in (p, q))
      differ = [k for k, (a, b) in enumerate(zip(got, want, strict=True)) if not np.array_equal(a, b)]
      print(
          f"\n  tie under batch split on TPU, bf16 without excess precision, {p.op_name(j)}: {len(differ)} of "
          f"{len(got)} outputs differ {differ[:6]}",
          flush=True,
      )
      self.assertEqual(differ, [], p.op_name(j))

  def test_flags_run_as_the_default_plan(self):
    from tests.unit.mpmd_test import ds_ep_test  # pylint: disable=import-outside-toplevel

    # no clip: a regrouped sumsq reaches no update (the class's docstring)
    scfg = ds_ep_test.tiny_xla(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", iota_embed=False, grad_clip=0.0)
    fs = {"fsdp_tie": "gap", "embed_bwd": "storage", "head_gather": "wait", "rs_end": "all"}
    want = ds_ep_test.mode_run(ds_ep_test.pipe(scfg, **self.KW), 1, 2)
    pieces = {}
    for model in ("tiny", "tiny-raw"):
      with self.subTest(model=model):
        p = ds_ep_test.time_pipe(scfg, **fs, **self.KW, fsdp_cost_model=model)
        moved = sorted(s for s, r in p.rs_end_plan.items() if r.moved)
        self.assertEqual((len(p.fsdp_ties), len(p.table_reads), list(p.held), moved), (4, 4, [3], [1]))
        pieces[model] = p.pf_pieces
        got = ds_ep_test.mode_run(p, 1, 2)
        differ = [path for (path, a), (_, b) in zip(got["grads"], want["grads"], strict=True) if not np.array_equal(a, b)]
        print(
            f"\n  FSDP flags on TPU ({model}), fp32: first loss {got['loss']!r} vs {want['loss']!r}; {len(differ)} of "
            f"{len(got['grads'])} gradient leaves differ {differ[:3]}; warm-up losses {got['losses']} vs "
            f"{want['losses']}, gnorms {got['gnorms']} vs {want['gnorms']}",
            flush=True,
        )
        ds_ep_test.assert_same_run(
            self, got, want, f"{model}: the FSDP flags vs none on TPU", regrouped=True, unclipped=True
        )
    # the tie window packed the tied gathers otherwise -- under McJAX: as tpu7x-raw's, TINY_FSDP_COST_RAW's tie window
    # is McJAX's alone (none measured under Pathways), so one Pathways client cuts 'tiny-raw' as 'tiny'
    if p.proxy:
      self.assertEqual(pieces["tiny"], pieces["tiny-raw"])
    else:
      self.assertNotEqual(pieces["tiny"], pieces["tiny-raw"])


@pytest.mark.tpu_only
@pytest.mark.tpu7x_only
class CombineTiesOnTpu(unittest.TestCase):
  """--fsdp-combine-tie on a TPU's own compiler and collectives, in this process (a TPU VM's client or Pathways'), on two
  stages of 4 devices of a tpu7x-8 (tiny Qwen at fsdp 2 x ep 2, XLA's collectives, V=2, M=4, breadth with weights per
  visit):

  - every program --fsdp-combine-tie all ties -- a backward's hosted gathers and reduce-scatters, tied to its first
    MoE layer's sorted tokens' cotangent -- against its untied twin in bf16, both compiled without excess precision
    (testing.NO_EXCESS_PRECISION): bit for bit at these widths, as XLA:CPU holds them
    (ds_ep_qwen_test.QwenCombineTies.test_bf16_programs_bitwise_without_excess_precision).  Not at every width: at
    Qwen3.8's (two stages of fsdp 2 x ep 2, McJAX, 2026-12-07) one router kernel's gradient moved without excess
    precision (ds_ep "FSDP ties");
  - --fsdp-combine-tie all and --self-prefetch off over the other FSDP flags (--fsdp-pieces time, --fsdp-tie gap,
    --embed-bwd storage, --head-gather wait and --rs-end all, the pieces cut by ds_ep_test.TINY_FSDP_COST) against
    those five alone, one loop and two steps in fp32: bit for bit (ds_ep_test.assert_same_run), as XLA:CPU holds
    them (ds_ep_qwen_test.QwenCombineTies.test_runs_as_the_other_fsdp_flags_alone) -- in fp32 the tie is an identity,
    and a gather moved to another host a copy."""

  KW = {"n_micro": 4, "global_batch": 16, "schedule": "breadth", "fsdp_scope": "repeat"}

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    devs = testing.tpu_devices()
    testing.require_tpu(len(devs) == 8, "8 TPU devices (a tpu7x-8)")

  def test_ties_without_excess_precision(self):
    from tests.unit.mpmd_test import ds_ep_qwen_test, ds_ep_test  # pylint: disable=import-outside-toplevel

    scfg = ds_ep_qwen_test.qtiny(
        layers=4, fsdp=2, ep=2, fsdp_collectives="xla", gmm_impl="ragged_dot", use_ragged_sort=False
    )
    if not ds_ep_test.HAVE_TOKAMAX:
      scfg = dataclasses.replace(scfg, model=scfg.model.replace(attention_kernel="reference"))
    p, q = ds_ep_test.pipe(scfg, fsdp_combine_tie="all", **self.KW), ds_ep_test.pipe(scfg, **self.KW)
    self.assertTrue(p.combine_ties)
    for j in p.combine_ties:
      got, want = (ds_ep_test.program_outputs(r, r.ops()[j], 7, testing.NO_EXCESS_PRECISION) for r in (p, q))
      differ = [k for k, (a, b) in enumerate(zip(got, want, strict=True)) if not np.array_equal(a, b)]
      print(
          f"\n  combine tie on TPU, bf16 without excess precision, {p.op_name(j)}: {len(differ)} of {len(got)} "
          f"outputs differ {differ[:6]}",
          flush=True,
      )
      self.assertEqual(differ, [], p.op_name(j))

  def test_runs_as_the_other_fsdp_flags_alone(self):
    from tests.unit.mpmd_test import ds_ep_qwen_test, ds_ep_test  # pylint: disable=import-outside-toplevel

    scfg = ds_ep_qwen_test.qtiny_xla(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", iota_embed=False)
    fs = {"fsdp_tie": "gap", "embed_bwd": "storage", "head_gather": "wait", "rs_end": "all", **self.KW}
    want = ds_ep_test.mode_run(ds_ep_test.time_pipe(scfg, **fs), 1, 2)
    p = ds_ep_test.time_pipe(scfg, fsdp_combine_tie="all", self_prefetch=False, **fs)
    self.assertTrue(p.combine_ties)
    got = ds_ep_test.mode_run(p, 1, 2)
    differ = [path for (path, a), (_, b) in zip(got["grads"], want["grads"], strict=True) if not np.array_equal(a, b)]
    print(
        f"\n  combine tie and self-prefetch off over the other FSDP flags on TPU, fp32: first loss {got['loss']!r} vs "
        f"{want['loss']!r}; {len(differ)} of {len(got['grads'])} gradient leaves differ {differ[:3]}; warm-up losses "
        f"{got['losses']} vs {want['losses']}, gnorms {got['gnorms']} vs {want['gnorms']}",
        flush=True,
    )
    ds_ep_test.assert_same_run(self, got, want, "combine tie + self-prefetch off vs the other FSDP flags on TPU")


@pytest.mark.tpu_only
@pytest.mark.tpu7x_only
@pytest.mark.scheduled_only
class QwenBatchSplitAndCpOnTpu(unittest.TestCase):
  """Batch split and context parallelism at Qwen3.8's per-layer widths (--model qwen3.8-2.4t-a95b) on a TPU's own
  compiler and collectives, in this process (a TPU VM's client or Pathways'), on two stages of 4 devices of a tpu7x-8
  (two fake slices, --layout slices): bf16 weights, compute, accumulators and reduce-scatters, megablox with VMEM_FIT's
  tiles and the ragged sort, breadth with weights gathered per visit, --remat-last, gbs 32 x 4096, the defaults
  otherwise.  Dropless top-k routing (--routing topk --ragged-buffer-factor 0): every token reaches its experts
  however a microbatch is cut, so each pair runs the same model on the same tokens and weights, and the reference
  pipeline differs only in how it cuts the step.  Each run's three warm-up losses are held within 2e-3 and its
  gradient norms within 2e-2 of its reference's, relative: bf16 compute sums per microbatch, per row and per half in
  other orders, and top-k's discrete routing turns those last-bit differences into larger ones within a few steps,
  so no pair is bit for bit (ds_ep_qwen_test's CPU classes hold the same pipelines in fp32 against each other to 1e-5
  and 1e-4).

  - batch split against unsplit at cp 1: M 4 against M 8, four layers, V 2, on fsdp 1 x ep 4 with 64 experts (as
    the one-host batch-split runs of two-layer chunks took): with 128 the dropless batch split does not fit (mem_probe:
    87.9 GiB on stage 0, of 94.7 less 10% headroom; 74.3 with 64), and Qwen3.8's layers come in blocks of four;
  - context parallelism under batch split against the whole-sequence unsplit pipeline (cp 1, M 8): four layers, V 2
    (stage 1 holds a Gated DeltaNet chunk and the attention chunk), fsdp 1 x ep 4 with 128 experts: cp 4 under
    --cp-attn ulysses and kv_gather (M 16), cp 2 (M 8); and cp 2 on fsdp 2 x ep 2 with 64 experts and XLA's FSDP and
    EP collectives, against that mesh's own cp 1 run.

  Measured on a tpu7x-8, 2026-12-09, McJAX and local Pathways, and again at VMEM_FIT's blocks on 2026-12-12 (McJAX
  under libtpu's defaults and the repository's flag set, local Pathways).  scheduled_only: eight pipelines at
  Qwen3.8's widths compile in about an hour a client.  It skips off a tpu7x-8: the widths need TPU7x's HBM and its
  SparseCore unsort's lanes."""

  LOSS_RTOL, GNORM_RTOL = 2e-3, 2e-2
  # Kernel blocks that fit libtpu's default scoped VMEM, 32 MiB: MaxText CI runs these tests without the repository's
  # tpu7x flag set, whose --xla_tpu_scoped_vmem_limit_kib raises it to 64 MiB, and at Qwen3.8's widths the default
  # blocks need more -- megablox's clamped tiles take its emb 8192 whole as a K tile (gmm_wi's forward at (512, 8192,
  # 512) asks for 33 MiB), and at tokamax splash's 2048 blocks its forward with residuals asks for 35.7 MiB (head_dim
  # 256).  So every megablox tk of emb is cut in two (4096) and wi's dW tm is 256 (in-place dW's dW kernel holds the
  # accumulator's tile too; an explicit tiling replaces the tm 256 ds_ep.split_acc_wi_tiling takes there), and
  # splash's blocks are 1024.  A pair's two runs share them.
  VMEM_FIT = (
      "--wi-tiling 512 4096 512 512 2048 512 256 4096 512 --wo-tiling 512 2048 512 512 4096 512 512 2048 512 "
      "--sa-block 1024"
  )
  BASE = (
      "--model qwen3.8-2.4t-a95b --seq 4096 --embed gather --ragged-sort on --gmm-impl megablox "
      "--weight-dtype bfloat16 --acc-dtype bfloat16 --rs-dtype bfloat16 --remat-last --schedule breadth "
      "--fsdp-scope repeat --stages 2 --layout slices --routing topk --ragged-buffer-factor 0 --gbs 32 "
      f"--transport native --warmup 3 --steps 1 {VMEM_FIT}"
  ).split()
  EP4 = "--layers 4 --vv 2 --fsdp 1 --ep 4 --experts 128"
  FSDP2 = "--layers 4 --vv 2 --fsdp 2 --ep 2 --experts 64 --fsdp-collectives xla --ep-collectives xla"
  RUNS = {
      "unsplit, 64 experts": "--layers 4 --vv 2 --fsdp 1 --ep 4 --experts 64 --mb 8",
      "batch split, 64 experts": "--layers 4 --vv 2 --fsdp 1 --ep 4 --experts 64 --mb 4 --batch-split",
      "unsplit": f"{EP4} --mb 8",
      "cp 4, ulysses": f"{EP4} --mb 16 --cp 4 --batch-split --cp-attn ulysses",
      "cp 4, kv_gather": f"{EP4} --mb 16 --cp 4 --batch-split --cp-attn kv_gather",
      "cp 2": f"{EP4} --mb 8 --cp 2 --batch-split",
      "unsplit, fsdp 2 x ep 2": f"{FSDP2} --mb 8",
      "cp 2, fsdp 2 x ep 2": f"{FSDP2} --mb 8 --cp 2 --batch-split",
  }

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    devs = testing.tpu_devices()
    testing.require_tpu(len(devs) == 8, "8 TPU devices (a tpu7x-8)")
    if devs[0].device_kind != "TPU7x":
      raise unittest.SkipTest(f"a {devs[0].device_kind}: Qwen3.8's widths are measured on a tpu7x-8 only")
    cls.records = {}

  @classmethod
  def tearDownClass(cls):
    cls.records = {}
    super().tearDownClass()

  def record(self, name):
    """dsp.main's warm-up losses and gradient norms of run `name` (RUNS), and what it ran, once a class."""
    if name not in self.records:
      import gc  # pylint: disable=import-outside-toplevel

      with env(MPMD_FAKE_SLICES="2"):
        rec = dsp.main(self.BASE + self.RUNS[name].split())
      c = rec["config"]
      self.records[name] = {
          "losses": list(rec["warmup_losses"]),
          "gnorms": list(rec["warmup_gnorms"]),
          "ran": (c["cp"], c["batch_split"], c["mb"], c["layers"]),
          "inplace": bool(rec["provenance"].get("megablox_inplace_dw")),
      }
      print(f"\n  {name}: {self.records[name]}", flush=True)
      rec = None
      gc.collect()
      jax.clear_caches()  # each pipeline's executables hold device memory (GiBs of code a stage at these widths)
    return self.records[name]

  def check(self, name, ref):
    """Run `name`'s warm-up values against its cp 1 reference `ref`'s (RUNS), within LOSS_RTOL and GNORM_RTOL."""
    got, want = self.record(name), self.record(ref)
    cp, split, mb, layers = got["ran"]
    self.assertEqual((want["ran"][0], want["ran"][3]), (1, layers), f"{ref} is {name}'s cp 1 reference")
    self.assertTrue(split, name)
    worst = {}
    for kind in ("losses", "gnorms"):
      worst[kind] = max(abs(x - y) / abs(y) for x, y in zip(got[kind], want[kind], strict=True))
    print(
        f"\n  {name} against {ref} on TPU: warm-up losses {got['losses']} vs {want['losses']} ({worst['losses']:.3g} "
        f"apart at most), gradient norms {got['gnorms']} vs {want['gnorms']} ({worst['gnorms']:.3g}); cp {cp}, M {mb}, "
        f"in-place dW {got['inplace']}",
        flush=True,
    )
    self.assertLessEqual(worst["losses"], self.LOSS_RTOL, f"{name}: warm-up losses against {ref}'s")
    self.assertLessEqual(worst["gnorms"], self.GNORM_RTOL, f"{name}: gradient norms against {ref}'s")

  def test_batch_split_against_unsplit(self):
    self.check("batch split, 64 experts", "unsplit, 64 experts")

  def test_cp4_ulysses_against_whole_sequences(self):
    self.check("cp 4, ulysses", "unsplit")

  def test_cp4_kv_gather_against_whole_sequences(self):
    self.check("cp 4, kv_gather", "unsplit")

  def test_cp2_against_whole_sequences(self):
    self.check("cp 2", "unsplit")

  def test_cp2_on_fsdp2_ep2_against_whole_sequences(self):
    self.check("cp 2, fsdp 2 x ep 2", "unsplit, fsdp 2 x ep 2")


if __name__ == "__main__":
  unittest.main()
