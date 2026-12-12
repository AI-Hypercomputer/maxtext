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

"""ds_ep_aot without a TPU: the HBM report and fit verdict of an ahead-of-time
build over CPU devices (the TINY model), the multi-controller checks it runs
before compiling, and its topology table (and, where libtpu is installed, the
devices of 8 x tpu7x-4x4x4 as its compile-only topology gives them); and the
launchers (ds_ep_run.sh, ds_ep_aot.sh, ds_ep_multihost.sh, each run with a
stand-in for python3): their libtpu flag sets (libtpu_flags/) and the flag
they add, the module each runs, from the directory the package imports from
(found from the script's real place), and its environment, and
ds_ep_multihost.sh's GPU flags, host ids (from a stand-in metadata server
too), log and run records, and the directory of its own they live in until
they are copied.

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
        python3 -m pytest -q tests/unit/mpmd_test/ds_ep_aot_test.py

(4 devices, as MaxText's CPU CI has; with 8, Report and ReportOverlap run their stages at FSDP 2 x EP 2.)
"""

from __future__ import annotations

import collections
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.experimental.mpmd.jax import ds_ep
from maxtext.experimental.mpmd.jax import ds_ep_aot
from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from maxtext.experimental.mpmd.jax import mem_probe
from maxtext.experimental.mpmd.jax import pathways
from maxtext.experimental.mpmd.jax import schedule as sched
from tests.unit.mpmd_test import multihost_test
from maxtext.experimental.mpmd.jax import testing

ROOT = testing.import_root()
HAVE_LIBTPU = importlib.util.find_spec("libtpu") is not None
G = 2**30
MPMD = "--xla_max_concurrent_async_collective_permutes=64"  # added to any set; ds_ep_aot warns without it
# CI deals ungrouped tests to its xdist workers one at a time, and a worker that turns to another module's test
# first clears jax's caches and collects garbage (tests/conftest.py, about a second on CI's workers): the short tests
# here outside a class with a setUpClass paid that nearly one a test.  One worker takes the module's tests, one after
# another (xdist_group).
pytestmark = pytest.mark.xdist_group(name="ds_ep_aot_test")


def setUpModule():
  testing.require_cpu()


# PR-time cover: HbmWalkInputs.test_report_and_mem_probe (the report of a plan, its rows and verdicts) and
# ExitUnlessFits (the exit status)
@testing.needs_devices(4)
@pytest.mark.scheduled_only
class Report(unittest.TestCase):
  """TINY at PP=2 x testing.stage_axes() (FSDP 1 x EP 2 on CI's 4 devices,
  FSDP 2 x EP 2 on 8), V=2 -- stage 0 holds chunks 0 and 2, stage 1 chunk 1
  and the fused last -- in GPipe order (every forward of a stage before its
  backwards), compiled ahead of time with ppermute boundaries."""

  @classmethod
  def setUpClass(cls):
    ax = testing.stage_axes()
    a = dsp.make_parser().parse_args(
        [
            "--stages",
            "2",
            "--vv",
            "2",
            "--fsdp",
            str(ax["fsdp"]),
            "--ep",
            str(ax["ep"]),
            "--layers",
            "4",
            "--mb",
            "4",
            "--gbs",
            "16",
            "--schedule",
            "gpipe",
            "--no-overlap",
            "--transport",
            "ppermute",
            *[x for x in multihost_test.TINY if x != "--no-precompile"],
        ]
    )
    devices = jax.devices()[: a.stages * a.fsdp * a.ep]
    cls.p = dsp.build(a, meshes=dsp.stage_meshes(a.stages, a.fsdp, a.ep, devices=devices, layout=a.layout), aot=True)
    cls.p.precompile(threads=8)

  def test_rows(self):
    """One row per stage; the peak estimate is `hbm_walk`'s -- what the step
    holds when the stage's heaviest program runs, that program's
    temporaries and new outputs included -- plus the stage's generated
    code.  Without the fusion plan the loop gathers every chunk first, so
    the walk holds them all at its peak."""
    rows = ds_ep_aot.report(self.p, 16 * G)
    self.assertEqual([r["stage"] for r in rows], [0, 1])
    progs = ds_ep_aot.stage_programs(self.p)
    for r in rows:
      self.assertTrue(r["fits"])
      self.assertEqual(r["uncompiled"], [])  # the walk priced every program from its compile
      self.assertAlmostEqual(r["headroom_gib"], ds_ep_aot.HEADROOM * 16)
      self.assertGreater(r["max_temp_gib"], 0)
      self.assertIsNotNone(r["max_temp_program"])
      code = sum(m.generated_code_size_in_bytes for _, m in progs[r["stage"]] if m is not None)  # 0 on CPU
      self.assertAlmostEqual(r["code_gib"], code / G)
      live = (
          r["persistent_gib"]
          + r["live_weights_gib"]
          + r["live_gacc_gib"]
          + r["live_grads_gib"]
          + r["live_residuals_gib"]
          + r["live_stash_gib"]
          + r["live_temp_gib"]
      )
      self.assertAlmostEqual(r["est_peak_gib"], live + r["code_gib"])
      self.assertEqual(r["live_inputs_gib"], 0)  # the boundary inputs only when asked (mem_probe asks)
      self.assertAlmostEqual(r["persistent_gib"], r["storage_gib"] + r["adam_gib"])
      self.assertGreater(r["est_total_gib"], r["est_peak_gib"] - r["code_gib"])
      if r["peak_at"][0].isdigit():  # an op of the order ('0B1'), not the step's start, a reduce or the update
        self.assertAlmostEqual(r["live_weights_gib"], r["compute_gib"])

  def test_residual_bytes_by_chunk(self):
    """At one layer per chunk a set of chunk 0 is its tokens and layer 0's
    input, one of any other chunk its input activation: GPipe keeps all M
    sets of every chunk of the stage at once."""
    p = self.p
    n = p.scfg.fsdp * p.scfg.ep
    act = p.mbs * p.seq * p.scfg.model.emb_dim * jnp.dtype(p.scfg.model.dtype).itemsize // n
    tok = p.mbs * p.seq * 4 // n
    rows = ds_ep_aot.report(p, 16 * G)
    self.assertEqual([r["residual_sets"] for r in rows], [2 * p.M, p.M])
    self.assertEqual([round(r["residuals_gib"] * G) for r in rows], [p.M * (tok + act + act), p.M * act])

  def test_boundary_copies_count_on_both_stages(self):
    progs = ds_ep_aot.stage_programs(self.p)
    for name in ("xfer_s0_to_s1", "xfer_s1_to_s0"):
      for s in (0, 1):
        self.assertIn(name, [n for n, _ in progs[s]])

  def test_only_compiled_stages(self):
    """--stages-to-compile: no row for a stage whose programs were not compiled."""
    local = self.p.local
    try:
      self.p.local = frozenset({1})
      self.assertEqual([r["stage"] for r in ds_ep_aot.report(self.p, 16 * G)], [1])
    finally:
      self.p.local = local

  def test_exit_unless_fits(self):
    """A stage fits when its estimated peak leaves `headroom` of HBM free:
    a peak at 95% of HBM fits with none, not with the default 10%."""
    self.assertIsNone(ds_ep_aot.exit_unless_fits(ds_ep_aot.report(self.p, 16 * G), 16 * G))
    rows = ds_ep_aot.report(self.p, 2**20)
    self.assertEqual([r["fits"] for r in rows], [False, False])
    with self.assertRaises(SystemExit) as cm:
      ds_ep_aot.exit_unless_fits(rows, 2**20)
    self.assertIn("stages [0, 1] do not fit", str(cm.exception.code))  # a message: exit status 1
    hbm = int(max(r["est_peak_gib"] for r in ds_ep_aot.report(self.p, 16 * G)) * G / 0.95)
    self.assertEqual([r["fits"] for r in ds_ep_aot.report(self.p, hbm, headroom=0)], [True, True])
    tight = ds_ep_aot.report(self.p, hbm)
    self.assertFalse(all(r["fits"] for r in tight))
    with self.assertRaisesRegex(SystemExit, "GiB of headroom"):
      ds_ep_aot.exit_unless_fits(tight, hbm)
    with self.assertRaisesRegex(ValueError, "share of HBM"):
      ds_ep_aot.report(self.p, hbm, headroom=1)

  def test_one_process_owns_both_stages(self):
    self.assertEqual(ds_ep_aot.multihost_problems(self.p.meshes, "native"), ["stages 0 and 1 share processes [0]"])


class ExitUnlessFits(unittest.TestCase):
  """The exit status from the report's rows, and report's check of its headroom, with no pipeline: exit_unless_fits
  exits naming the stages that do not fit (`fits`, report's: the estimated peak leaves less than the headroom free),
  with the HBM and the largest headroom, and returns where every stage fits, or where there is none to say."""

  @staticmethod
  def row(stage, fits, headroom_gib=1.6):
    return dict(stage=stage, fits=fits, headroom_gib=headroom_gib)

  def test_fits(self):
    self.assertIsNone(ds_ep_aot.exit_unless_fits([self.row(0, True), self.row(1, True)], 16 * G))
    self.assertIsNone(ds_ep_aot.exit_unless_fits([], 16 * G))

  def test_does_not_fit(self):
    with self.assertRaises(SystemExit) as cm:
      ds_ep_aot.exit_unless_fits([self.row(0, True), self.row(2, False, 0.0), self.row(3, False)], 16 * G)
    self.assertEqual(
        cm.exception.code,
        "ds_ep_aot: stages [2, 3] do not fit: estimated peak over the 16.00 GiB of HBM per device less 1.60 GiB of "
        "headroom",
    )

  def test_report_refuses_a_headroom_outside_0_1(self):
    """report checks its headroom before it reads the pipeline (none here)."""
    for headroom in (1, 1.5, -0.1, float("nan")):
      with self.subTest(headroom=headroom), self.assertRaisesRegex(ValueError, r"^headroom is a share of HBM in"):
        ds_ep_aot.report(None, 16 * G, headroom)


class HbmWalk(unittest.TestCase):
  """`hbm_walk` from the plan alone -- nothing compiled, so no program
  temporaries -- on TINY at PP=2 x EP=2 with three chunks a stage in the
  breadth-first order (`--schedule breadth`)."""

  @classmethod
  def setUpClass(cls):
    if len(jax.devices()) < 4:
      raise unittest.SkipTest("needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    args = [x for x in multihost_test.TINY if x != "--no-precompile"] + (
        "--stages 2 --vv 3 --fsdp 1 --ep 2 --layers 6 --mb 4 --gbs 8 --schedule breadth"
    ).split()
    ap = dsp.make_parser()
    meshes = dsp.stage_meshes(2, 1, 2, devices=jax.devices()[:4])
    cls.p = {f: dsp.build(ap.parse_args(args + ["--fsdp-scope", f]), meshes=meshes, aot=True) for f in ("step", "repeat")}

  def test_repeat_holds_two_chunks(self):
    """Under 'repeat' a stage never holds more than two chunks' weights; under
    'step' it holds all three by its last forward, and its peak is higher
    by at least a chunk's weights."""
    for s in range(2):
      p, q = self.p["step"], self.p["repeat"]
      chunk = [ds_ep_aot._tree_bytes(q._avals(s, "compute", c)) for c in q.stage_chunks[s]]
      walk = {f: ds_ep_aot.hbm_walk(self.p[f], s, trace=True) for f in self.p}
      most = {f: max(parts["weights"] for _, parts in w["trace"]) for f, w in walk.items()}
      self.assertLessEqual(most["repeat"], sum(sorted(chunk)[-2:]), s)
      self.assertEqual(most["step"], sum(chunk), s)
      self.assertGreaterEqual(walk["step"]["peak"] - walk["repeat"]["peak"], min(chunk), s)
      # every program finds the weights of the chunk it runs (gathered in a forward, a backward or the fused
      # last chunk); the self-prefetching 0F0 brings its routed experts itself, as outputs
      for f in self.p:
        r = self.p[f]
        for at, parts in walk[f]["trace"]:
          if not at[0].isdigit():
            continue
          c = int(re.match(r"\d+", at).group())
          need = ds_ep_aot._tree_bytes(r._avals(s, "compute", r.chunks[c]))
          if r.self_pf_at is not None and at == r.op_name(r.self_pf_at):
            need -= sum(
                ds_ep_aot._shard_bytes(x)
                for i, x in enumerate(jax.tree.leaves(r._avals(s, "compute", r.chunks[c])))
                if i in r.routed_leaves
            )
          self.assertGreaterEqual(parts["weights"], need, (f, s, at))
      # by the loop's end 'repeat' has released every chunk (`release_at`), 'step' none; the loop drops them
      # then, so the update closes the step with no compute weights but the next step's gather (a temporary: 0)
      self.assertEqual((walk["repeat"]["loop_end_weights"], walk["step"]["loop_end_weights"]), (0, sum(chunk)), s)
      self.assertEqual(walk["repeat"]["trace"][-1][0], f"update_s{s}")
      self.assertEqual(walk["repeat"]["trace"][-1][1]["weights"], 0)
      # nothing compiled: every program priced without temporaries, and said so
      self.assertIn(f"update_s{s}", walk["repeat"]["uncompiled"])
      self.assertEqual(len(walk["repeat"]["uncompiled"]), sum(1 for at, _ in walk["repeat"]["trace"][1:]))

  def test_accumulators_come_and_go(self):
    """A chunk's accumulator is live from its first gradient write until its
    reduce-scatter takes it: none at the step's start, every chunk's
    reduced gradients at the update."""
    p = self.p["repeat"]
    for s in range(2):
      tr = ds_ep_aot.hbm_walk(p, s, trace=True)["trace"]
      self.assertEqual(tr[0][1]["gacc"], 0)
      self.assertEqual(tr[-1][1]["gacc"], 0)
      grads = sum(ds_ep_aot._tree_bytes(p._avals(s, "grads", c)) for c in p.stage_chunks[s])
      self.assertEqual(tr[-1][1]["grads"], grads)
      self.assertGreater(max(parts["gacc"] for _, parts in tr), 0)


class HbmWalkZeroBubble(unittest.TestCase):
  """`hbm_walk` under zbh1 -- four stages of one device, chunks 1 and 2's backwards split into I and W -- from the
  plan alone (nothing compiled): a split (chunk, microbatch)'s residual set lives from its forward to its I, its W
  buffer (Pipeline.wbuf_bytes: the crossing set and the arguments W reads) from its I to its W, and a W, the chunk's
  gradient writer, brings its accumulator.  And ahead of time the I and W programs compile as any other: the report
  prices each from its compile, and its W buffers (test_precompiled, scheduled_only).  With the last chunk split too
  (--zb-split-last on), its W buffer lives from its F (AI) to its W (test_split_last, scheduled_only)."""

  ARGS = [x for x in multihost_test.TINY if x != "--no-precompile"] + (
      "--stages 4 --vv 1 --fsdp 1 --ep 1 --layers 4 --mb 4 --gbs 8 --schedule zbh1"
  ).split()

  @classmethod
  def build(cls, extra=()):
    meshes = dsp.stage_meshes(4, 1, 1, devices=jax.devices()[:4])
    return dsp.build(dsp.make_parser().parse_args(cls.ARGS + list(extra)), meshes=meshes, aot=True)

  @classmethod
  def setUpClass(cls):
    if len(jax.devices()) < 4:
      raise unittest.SkipTest("needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    cls.p = cls.build()

  def test_wbufs_come_and_go(self):
    p = self.p
    self.assertEqual(p.split_chunks, [1, 2])
    peaks = sched.peak_wbufs(p.order, p.place)
    for s in range(p.S):
      c = p.stage_chunks[s][0].index
      tr = ds_ep_aot.hbm_walk(p, s, trace=True)["trace"]
      wb = {at: parts["wbuf"] for at, parts in tr}
      self.assertEqual(max(wb.values()), peaks[s] * p.wbuf_bytes.get(c, 0), s)
      self.assertEqual(p.peak_wbuf_gib()[s] * G, max(wb.values()), s)
      self.assertEqual(wb[f"update_s{s}"], 0, s)
      if c not in p.split_chunks:
        continue
      # a W runs with its own buffer live (and an I's comes out of it): the program names in order
      for m in range(p.M):
        self.assertGreaterEqual(wb[f"{c}W{m}"], p.wbuf_bytes[c], (s, m))
      res = {at: parts["residuals"] for at, parts in tr}
      self.assertEqual(res[f"{c}W{p.M - 1}"], 0, s)  # every set gone at its I, before the last W
      gacc = {at: parts["gacc"] for at, parts in tr}
      self.assertEqual((gacc[f"{c}I0"], gacc[f"{c}W0"]), (0, 0))  # the first W starts the accumulator
      self.assertGreater(gacc[f"{c}W1"], 0)
    self.assertEqual([r for r, _ in ds_ep_aot.live_residuals(p)], sched.peak_residuals(p.order, p.C)[:3] + [0])

  @pytest.mark.scheduled_only
  def test_precompiled(self):
    """Compiled ahead of time: the I and W programs (bwdi, bwdw, bwdwa, bwdwa_rsself) of both split chunks, priced
    by the report from their compiles, which keeps the W buffers apart (wbuf_gib, the peak; live_wbuf_gib at the
    stage's peak)."""
    p = self.build()
    p.precompile(threads=8)
    names = {n for n, _ in p.compiled}
    for c in (1, 2):
      self.assertLessEqual({f"bwdi_c{c}", f"bwdw_c{c}", f"bwdwa_c{c}", f"bwdwa_c{c}_rsself"}, names)
    rows = ds_ep_aot.report(p, 16 * G)
    for r in rows:
      self.assertEqual(r["uncompiled"], [])
      self.assertAlmostEqual(r["wbuf_gib"], p.peak_wbuf_gib()[r["stage"]])
      self.assertLessEqual(r["live_wbuf_gib"], r["wbuf_gib"])
    self.assertEqual([r["wbuf_gib"] > 0 for r in rows], [False, True, True, False])

  @pytest.mark.scheduled_only
  def test_split_last(self):
    """--zb-split-last on: the last chunk split too, its W buffer from each F (AI) to its W -- every stage but the
    first holds W buffers -- and its accumulator in its two parts, the leaves AI keeps from its first F and its
    layers' from its first W, which writes them (ds_ep.deferred_leaves); compiled ahead of time, the AI and the last
    W programs priced from their compiles."""
    p = self.build(["--zb-split-last", "on"])
    self.assertEqual((p.split_chunks, p.split_last), ([1, 2, 3], True))
    tr = ds_ep_aot.hbm_walk(p, 3, trace=True)["trace"]
    wb = {at: parts["wbuf"] for at, parts in tr}
    self.assertEqual(max(wb.values()), sched.peak_wbufs(p.order, p.place)[3] * p.wbuf_bytes[3])
    self.assertEqual(p.peak_wbuf_gib()[3] * G, max(wb.values()))
    for m in range(p.M):
      self.assertGreaterEqual(wb[f"3W{m}"], p.wbuf_bytes[3], m)  # a W runs with its own buffer live
    self.assertEqual(wb["update_s3"], 0)
    gacc = {at: parts["gacc"] for at, parts in tr}
    leaves = [ds_ep_aot._shard_bytes(x) for x in jax.tree.leaves(p._avals(3, "gacc", p.chunks[3]))]
    kept = sum(b for b, d in zip(leaves, ds_ep.deferred_leaves(p.chunks[3]), strict=True) if not d)
    self.assertLess(0, kept)
    self.assertLess(kept, sum(leaves))
    after_w0 = [at for at, _ in tr][[at for at, _ in tr].index("3W0") + 1]
    self.assertEqual((gacc["3F0"], gacc["3W0"], gacc[after_w0]), (0, kept, sum(leaves)))
    p.precompile(threads=8)
    self.assertLessEqual({"fbi_c3", "fbai_c3", "bwdw_c3", "bwdwa_c3"}, {n for n, _ in p.compiled})
    rows = ds_ep_aot.report(p, 16 * G)
    self.assertEqual([r["uncompiled"] for r in rows], [[]] * 4)
    self.assertEqual([r["wbuf_gib"] > 0 for r in rows], [False, True, True, True])


class HbmWalkOffload(unittest.TestCase):
  """`hbm_walk` under --offload-residuals on, from the plan alone (nothing compiled): a (chunk, microbatch)'s residual
  set lives in pinned host memory from its forward to its backward, and on the device only while that backward runs
  (Pipeline._restore brings it back for it) -- so the walk prices, at each program, the running backward's set and no
  other: at a backward, or an F&B pair (an F and another microbatch's B in one program), the B's set; at anything
  else none.  Everything else it prices is offload off's.  TINY at PP=2 x EP=2 in two orders: breadth-first over
  three chunks a stage, and interleaved 1F1B's, every stage's F&B pairs.  Pricing every residual at zero --
  the running backward's too -- would hide the set a backward reads exactly where a stage's peak tends to be."""

  ORDERS = {
      "breadth": "--stages 2 --vv 3 --fsdp 1 --ep 2 --layers 6 --mb 4 --gbs 8 --schedule breadth",
      "pairs": "--stages 2 --vv 2 --fsdp 1 --ep 2 --layers 4 --mb 4 --gbs 8 --schedule interleaved --pair-stages all",
  }

  @classmethod
  def setUpClass(cls):
    if len(jax.devices()) < 4:
      raise unittest.SkipTest("needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    base = [x for x in multihost_test.TINY if x != "--no-precompile"]
    ap = dsp.make_parser()
    meshes = dsp.stage_meshes(2, 1, 2, devices=jax.devices()[:4])
    cls.p = {
        (k, off): dsp.build(ap.parse_args(base + flags.split() + ["--offload-residuals", off]), meshes=meshes, aot=True)
        for k, flags in cls.ORDERS.items()
        for off in ("on", "off")
    }

  @staticmethod
  def programs(p, s):
    """Stage s's programs in order, as the step loop runs them: each its op, or an F&B pair's two (order[j] and
    order[j + 1] for j in p.fuse); the fused last chunk's no-op backward is none."""
    ops = p.ops()
    return [
        [op] + ([ops[op.j + 1]] if op.j in p.fuse else [])
        for op in ops
        if op.s == s and op.desc is not None and op.j - 1 not in p.fuse
    ]

  def test_only_the_running_backward(self):
    for k in self.ORDERS:
      on, off = self.p[(k, "on")], self.p[(k, "off")]
      self.assertEqual((on.offload_residuals, off.offload_residuals), (True, False))
      self.assertEqual(on.order, off.order)
      self.assertEqual(bool(on.fuse), k == "pairs", k)
      for s in range(2):
        size = ds_ep_aot.residual_set_bytes(on, s)
        walk = {q: ds_ep_aot.hbm_walk(self.p[(k, q)], s, trace=True) for q in ("on", "off")}
        tr = {q: [(at, parts) for at, parts in w["trace"] if at[0].isdigit()] for q, w in walk.items()}
        progs = self.programs(on, s)
        self.assertEqual([at for at, _ in tr["on"]], [on.op_name(pr[0].j) for pr in progs], (k, s))
        self.assertEqual([at for at, _ in tr["off"]], [at for at, _ in tr["on"]], (k, s))
        backwards = 0
        for (at, parts), (_, parts_off), pr in zip(tr["on"], tr["off"], progs):
          running = sum(size[o.c] for o in pr if o.kind == "B")
          self.assertEqual(parts["residuals"], running, (k, s, at))
          self.assertLessEqual(running, parts_off["residuals"], (k, s, at))  # off holds that set too, and more
          self.assertEqual(
              {x: v for x, v in parts.items() if x != "residuals"},
              {x: v for x, v in parts_off.items() if x != "residuals"},
              (k, s, at),
          )
          backwards += running > 0
        self.assertEqual(backwards, sum(1 for pr in progs if any(o.kind == "B" for o in pr)), (k, s))
        self.assertGreater(backwards, 0, (k, s))
        if k == "pairs":
          self.assertTrue(any(len(pr) == 2 and pr[1].kind == "B" for pr in progs), s)
        for at, parts in walk["on"]["trace"]:  # the step's start, its gather, the reduces, the update
          if not at[0].isdigit():
            self.assertEqual(parts["residuals"], 0, (k, s, at))
        # without offload the order keeps several sets live at once (all M of a chunk, breadth-first), which
        # offload prices at most the one a backward runs on
        most_off = max(parts["residuals"] for _, parts in walk["off"]["trace"])
        self.assertGreater(most_off, max(size.values()), (k, s))
        self.assertLessEqual(max(parts["residuals"] for _, parts in walk["on"]["trace"]), max(size.values()))
        self.assertLessEqual(walk["on"]["peak"], walk["off"]["peak"], (k, s))


class HbmWalkInputs(unittest.TestCase):
  """`hbm_walk(inputs=True)`: the boundary inputs waiting on a stage as the step loop files and takes them -- an
  activation from the forward that sends it until the forward that takes it, a cotangent from the backward (or fused
  last chunk) that sends it until the backward that takes it -- from the plan alone (nothing compiled).  TINY at PP=4
  of one device each, V=2, M=16 in Megatron's interleaved order with --offload-residuals on, in groups of S = 4 (the
  default) and of 16: in groups of G > S stage 0 collects about G - S more activations for its second chunk while it
  finishes its group of chunk 0, and stage 3 about G - S more cotangents for chunk 3 while it finishes its group of
  the last chunk.  The residuals' offload moves none of them, and the walk without `inputs` prices them at nothing."""

  ARGS = "--stages 4 --vv 2 --fsdp 1 --ep 1 --layers 8 --mb 16 --gbs 32 --schedule interleaved --offload-residuals on"
  # {group: the most inputs each stage holds at once, in activations}: what one step of the pipeline held in the step
  # loop on CPU, Pipeline._file and _Box.pop counted (HbmWalkInputsDriver checks the walk against the loop itself)
  HELD = {4: [4, 3, 4, 3], 16: [14, 3, 4, 13]}
  # Interleaved 1F1B's F&B pairs at PP=2 x EP=2, and V placement's turn (chunks 1 and 2 on stage 1) under search,
  # and the most each stage held in its step loop, counted alike
  PAIRS = (
      "--stages 2 --vv 2 --fsdp 1 --ep 2 --layers 4 --mb 8 --gbs 16 --schedule interleaved --pair-stages all "
      "--offload-residuals on"
  )
  PAIRS_HELD = [2, 4]
  TURN = (
      "--stages 2 --vv 2 --fsdp 1 --ep 2 --layers 4 --mb 8 --gbs 16 --placement v --schedule search "
      "--offload-residuals on"
  )
  TURN_HELD = [1, 4]

  @classmethod
  def setUpClass(cls):
    if len(jax.devices()) < 4:
      raise unittest.SkipTest("needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    tiny = [x for x in multihost_test.TINY if x != "--no-precompile"]
    ap = dsp.make_parser()
    meshes = dsp.stage_meshes(4, 1, 1, devices=jax.devices()[:4])
    cls.p = {
        g: dsp.build(ap.parse_args(tiny + cls.ARGS.split() + ["--interleave-group", str(g)]), meshes=meshes, aot=True)
        for g in cls.HELD
    }
    cls.pairs, cls.turn = (
        dsp.build(
            ap.parse_args(tiny + flags.split()), meshes=dsp.stage_meshes(2, 1, 2, devices=jax.devices()[:4]), aot=True
        )
        for flags in (cls.PAIRS, cls.TURN)
    )
    cls.act = ds_ep_aot._shard_bytes(cls.p[4]._avals(0, "act"))
    cls.walk = {
        (g, q): [ds_ep_aot.hbm_walk(p, s, trace=True, inputs=q) for s in range(4)]
        for g, p in cls.p.items()
        for q in (True, False)
    }

  def test_inputs_held(self):
    """The most each stage holds at once is the step loop's (HELD); every input is taken by the loop's end; without
    `inputs` the walk prices none, and everything else as with them."""
    for g, p in self.p.items():
      self.assertTrue(p.offload_residuals)
      self.assertEqual(
          [max(parts["inputs"] for _, parts in w["trace"]) for w in self.walk[g, True]],
          [n * self.act for n in self.HELD[g]],
          g,
      )
      for s in range(4):
        on, off = self.walk[g, True][s]["trace"], self.walk[g, False][s]["trace"]
        self.assertEqual([at for at, _ in on], [at for at, _ in off], (g, s))
        for (at, parts), (_, parts_off) in zip(on, off):
          self.assertEqual(parts_off["inputs"], 0, (g, s, at))
          self.assertEqual(
              {k: v for k, v in parts.items() if k != "inputs"},
              {k: v for k, v in parts_off.items() if k != "inputs"},
              (g, s, at),
          )
          if not at[0].isdigit():  # the step's start, the reduce, the update
            self.assertEqual(parts["inputs"], 0, (g, s, at))

  def test_pairs_and_the_turn(self):
    """An F&B pair takes both its inputs before it runs and files both its outputs after; at the V's turn stage 1
    files chunk 2's input for itself (no copy: the same buffer waits).  The most each stage holds at once is again
    the step loop's, and none is left at the step's end."""
    self.assertTrue(self.pairs.fuse)
    self.assertEqual(self.turn.place[1], self.turn.place[2])
    for p, held in ((self.pairs, self.PAIRS_HELD), (self.turn, self.TURN_HELD)):
      act = ds_ep_aot._shard_bytes(p._avals(0, "act"))
      for s in range(2):
        tr = ds_ep_aot.hbm_walk(p, s, trace=True, inputs=True)["trace"]
        self.assertEqual(max(parts["inputs"] for _, parts in tr), held[s] * act, (p.schedule_name, s))
        self.assertEqual({parts["inputs"] for at, parts in tr if not at[0].isdigit()}, {0}, (p.schedule_name, s))

  def test_groups_raise_the_last_stage_peak(self):
    """The last stage's cotangents wait through its backward phase, where its peak is: 13 activations of them at it
    in groups of 16, 3 in groups of 4.  So its estimated peak goes up with the group, where the walk without
    `inputs` has it no higher."""
    at_peak = {g: self.walk[g, True][3]["parts"]["inputs"] for g in self.p}
    self.assertEqual(at_peak, {4: 3 * self.act, 16: 13 * self.act})
    on = {g: self.walk[g, True][3]["peak"] for g in self.p}
    off = {g: self.walk[g, False][3]["peak"] for g in self.p}
    self.assertGreater(on[16], on[4])
    self.assertLessEqual(off[16], off[4])

  def test_report_and_mem_probe(self):
    """report(inputs=True) prices the inputs at the peak (`live_inputs_gib`; 0 without) into the estimate.  A device
    with room for the last stage's estimate without them but not with them fits by the one and not the other, and
    mem_probe's line says by how much."""
    p = self.p[16]
    off, on = ds_ep_aot.report(p, 16 * G, 0), ds_ep_aot.report(p, 16 * G, 0, inputs=True)
    self.assertEqual([r["live_inputs_gib"] for r in off], [0] * 4)
    for r, w in zip(on, self.walk[16, True]):
      self.assertAlmostEqual(r["live_inputs_gib"], w["parts"]["inputs"] / G)
      live = (
          r["persistent_gib"]
          + r["live_weights_gib"]
          + r["live_gacc_gib"]
          + r["live_grads_gib"]
          + r["live_residuals_gib"]
          + r["live_stash_gib"]
          + r["live_inputs_gib"]
          + r["live_temp_gib"]
      )
      self.assertAlmostEqual(r["est_peak_gib"], live + r["code_gib"])
    self.assertGreaterEqual((on[3]["est_peak_gib"] - off[3]["est_peak_gib"]) * G, 10 * self.act)
    hbm = int((off[3]["est_peak_gib"] + on[3]["est_peak_gib"]) / 2 * G)
    self.assertTrue(ds_ep_aot.report(p, hbm, 0)[3]["fits"])
    r = ds_ep_aot.report(p, hbm, 0, inputs=True)[3]
    self.assertFalse(r["fits"])
    self.assertRegex(mem_probe.stage_line(r), r"^stage 3: est\. peak .* \(DOES NOT FIT, [\d.]+ GiB over\) at 3")


# PR-time cover: HbmWalkInputs.test_inputs_held (the walk's most, against the counts this loop gave)
@pytest.mark.scheduled_only
class HbmWalkInputsDriver(unittest.TestCase):
  """The walk's inputs against the step loop's own: one step of HbmWalkInputs' pipeline in groups of 16, run on CPU
  with Pipeline._file and _Box.pop counted -- the most each stage held at once is the walk's most (HELD)."""

  def test_step_loop_holds_what_the_walk_prices(self):
    if len(jax.devices()) < 4:
      self.skipTest("needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    a = dsp.make_parser().parse_args([*multihost_test.TINY, *HbmWalkInputs.ARGS.split(), "--interleave-group", "16"])
    p = dsp.build(a, meshes=dsp.stage_meshes(4, 1, 1, devices=jax.devices()[:4]))
    held, most = [0] * p.S, [0] * p.S
    real_file, real_pop = dsp.Pipeline._file, dsp._Box.pop

    def file(pipe, box, key, src, dst, x):
      real_file(pipe, box, key, src, dst, x)
      held[dst] += 1
      most[dst] = max(most[dst], held[dst])

    def pop(box, key):  # (chunk, microbatch): taken by an op of the chunk, on its stage
      held[p.place[key[0]]] -= 1
      return real_pop(box, key)

    params, opts, wc0 = p.init(jax.random.key(0))
    batch, lrs = p.synthetic_batch(), p.lr_arrays(a.lr)
    dsp.Pipeline._file, dsp._Box.pop = file, pop
    try:
      jax.block_until_ready(p.step(params, opts, wc0, batch, lrs))
    finally:
      dsp.Pipeline._file, dsp._Box.pop = real_file, real_pop
    self.assertEqual(held, [0] * p.S)
    act = ds_ep_aot._shard_bytes(p._avals(0, "act"))
    walk = [
        max(parts["inputs"] for _, parts in ds_ep_aot.hbm_walk(p, s, trace=True, inputs=True)["trace"])
        for s in range(p.S)
    ]
    self.assertEqual([n * act for n in most], walk)
    self.assertEqual(most, HbmWalkInputs.HELD[16])


class HbmWalkSaved(unittest.TestCase):
  """`hbm_walk` under --save-residuals on, from the plan alone (nothing compiled): a chunk's forward returns its layers'
  VJP residuals, which the step loop holds with the forward's input until the backward, in place of the recompute
  programs' layer inputs.  The walk prices a set at what the forward program returns (`residual_set_bytes`), so the
  residuals it holds come out larger than recompute's, and the boundary inputs as with recompute.  TINY at PP=4 of
  one device each with per-layer trees (the saved path reads no stacked experts), in HbmWalkInputs' interleaved order
  in groups of 16, the residuals on the device."""

  ARGS = (
      "--stages 4 --vv 2 --fsdp 1 --ep 1 --layers 8 --mb 16 --gbs 32 --schedule interleaved --interleave-group 16 "
      "--layer-tree per_layer"
  )

  @classmethod
  def setUpClass(cls):
    if len(jax.devices()) < 4:
      raise unittest.SkipTest("needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    tiny = [x for x in multihost_test.TINY if x != "--no-precompile"]
    ap = dsp.make_parser()
    meshes = dsp.stage_meshes(4, 1, 1, devices=jax.devices()[:4])
    cls.p = {
        q: dsp.build(ap.parse_args(tiny + cls.ARGS.split() + ["--save-residuals", q]), meshes=meshes, aot=True)
        for q in ("on", "off")
    }

  def test_sets_priced_as_the_forward_returns_them(self):
    """A saved set is the forward's input and the residuals its program returns past its output activation (abstract
    evaluation of the program the step loop calls), more than recompute's input and n_res layer inputs."""
    on, off = self.p["on"], self.p["off"]
    self.assertEqual((on.scfg.save_residuals, off.scfg.save_residuals), (True, False))
    A = on._avals
    act, tok = ds_ep_aot._shard_bytes(A(0, "act")), ds_ep_aot._shard_bytes(A(0, "tok"))
    for s in range(4):
      size, size_off = ds_ep_aot.residual_set_bytes(on, s), ds_ep_aot.residual_set_bytes(off, s)
      for ch in on.stage_chunks[s]:
        if ch.last:
          continue
        x = tok if ch.first else act
        _, res = jax.eval_shape(
            on.progs[ch.index].fwd, A(s, "compute", ch), A(s, "tok" if ch.first else "act"), A(s, "scalar_i")
        )
        self.assertEqual(size[ch.index], x + ds_ep_aot._tree_bytes(res), (s, ch.index))
        self.assertEqual(size_off[ch.index], x + off.progs[ch.index].n_res * act, (s, ch.index))
        self.assertGreater(size[ch.index], size_off[ch.index], (s, ch.index))

  def test_walk_holds_them(self):
    """The most the walk holds at once is `live_residuals`' peak of those sets, higher saved than recomputed, and so is
    the stage's peak; the boundary inputs are priced program by program as with recompute (the same order)."""
    on, off = self.p["on"], self.p["off"]
    self.assertEqual(on.order, off.order)
    for s in range(4):
      walk = {q: ds_ep_aot.hbm_walk(p, s, trace=True, inputs=True) for q, p in self.p.items()}
      most = {q: max(parts["residuals"] for _, parts in w["trace"]) for q, w in walk.items()}
      self.assertEqual(most, {q: ds_ep_aot.live_residuals(p)[s][1] for q, p in self.p.items()}, s)
      self.assertGreater(most["on"], most["off"], s)
      self.assertGreater(walk["on"]["peak"], walk["off"]["peak"], s)
      self.assertEqual(
          [(at, parts["inputs"]) for at, parts in walk["on"]["trace"]],
          [(at, parts["inputs"]) for at, parts in walk["off"]["trace"]],
          s,
      )


@pytest.mark.scheduled_only
class HbmWalkSavedDriver(unittest.TestCase):
  """The walk's saved residual sets against the step loop's: one step at PP=2 x EP=2 under --save-residuals on, run
  on CPU with the sets the loop files (Pipeline._put_F) and takes (_take_B) weighed -- a set's bytes on a device are
  its `residual_set_bytes`, the most a stage holds at once is the walk's most, and none is left at the step's end."""

  def test_step_loop_holds_what_the_walk_prices(self):
    if len(jax.devices()) < 4:
      self.skipTest("needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    a = dsp.make_parser().parse_args(
        [
            *multihost_test.TINY,
            *(
                "--stages 2 --vv 2 --fsdp 1 --ep 2 --layers 4 --mb 4 --gbs 8 --schedule interleaved "
                "--layer-tree per_layer --save-residuals on"
            ).split(),
        ]
    )
    p = dsp.build(a, meshes=dsp.stage_meshes(2, 1, 2, devices=jax.devices()[:4]))
    self.assertTrue(p.scfg.save_residuals)
    size = {c: ds_ep_aot.residual_set_bytes(p, p.place[c])[c] for c in range(p.C - 1)}
    held, most, sets = [0] * p.S, [0] * p.S, collections.defaultdict(set)
    real_put, real_take = dsp.Pipeline._put_F, dsp.Pipeline._take_B

    def weigh(x_r):  # a device's bytes of a held (input, residuals) set
      return sum(v.addressable_shards[0].data.nbytes for v in jax.tree.leaves(x_r))

    def put(pipe, st, op, args, out):
      real_put(pipe, st, op, args, out)
      n = weigh(st.res[(op.c, op.m)])
      sets[op.c].add(n)
      held[op.s] += n
      most[op.s] = max(most[op.s], held[op.s])

    def take(pipe, st, op):
      held[op.s] -= weigh(st.res[(op.c, op.m)])
      return real_take(pipe, st, op)

    params, opts, wc0 = p.init(jax.random.key(0))
    batch, lrs = p.synthetic_batch(), p.lr_arrays(a.lr)
    dsp.Pipeline._put_F, dsp.Pipeline._take_B = put, take
    try:
      jax.block_until_ready(p.step(params, opts, wc0, batch, lrs))
    finally:
      dsp.Pipeline._put_F, dsp.Pipeline._take_B = real_put, real_take
    self.assertEqual(held, [0] * p.S)
    self.assertEqual(dict(sets), {c: {n} for c, n in size.items()})
    walk = [max(parts["residuals"] for _, parts in ds_ep_aot.hbm_walk(p, s, trace=True)["trace"]) for s in range(p.S)]
    self.assertEqual(most, walk)
    self.assertGreater(min(walk), max(size.values()))  # sets of several microbatches at once on every stage


class MemProbeLine(unittest.TestCase):
  """mem_probe's verdict on a stage: the estimated peak against the device's memory (less any --headroom asked for),
  fits or not, and the margin -- what the peak leaves free, or how far over it is; and what its main asks of the
  report: the boundary inputs priced, at the --headroom given (none by default: ds_ep_aot's 10% is TPU-calibrated)."""

  ROW = dict(
      stage=3,
      est_peak_gib=162.7,
      hbm_gib=174.1,
      headroom_gib=0.0,
      fits=True,
      peak_at="3B12",
      persistent_gib=40.0,
      live_weights_gib=20.0,
      live_gacc_gib=30.0,
      live_grads_gib=10.0,
      live_residuals_gib=2.4,
      live_stash_gib=0.0,
      live_wbuf_gib=0.0,
      live_inputs_gib=1.5,
      live_temp_gib=58.8,
      code_gib=0.0,
  )

  def test_line(self):
    line = mem_probe.stage_line(self.ROW)
    self.assertEqual(
        line,
        "stage 3: est. peak 162.7 of 174.1 GiB (fits, 11.4 GiB free) at 3B12: persistent 40.0, "
        "weights 20.0, gacc 30.0, grads 10.0, residuals 2.4, inputs 1.5, temp 58.8, code 0.0",
    )
    # a stash policy's stash and a split backward's W buffers, where they hold any, in est_peak_gib's order
    self.assertIn(
        "residuals 2.4, stash 6.0, wbuf 1.2, inputs 1.5,",
        mem_probe.stage_line(dict(self.ROW, live_stash_gib=6.0, live_wbuf_gib=1.2)),
    )
    self.assertIn("(DOES NOT FIT, 3.2 GiB over)", mem_probe.stage_line(dict(self.ROW, est_peak_gib=177.3, fits=False)))
    self.assertIn(
        "of 174.1 GiB less 17.4 headroom (DOES NOT FIT, 11.4 GiB free)",
        mem_probe.stage_line(dict(self.ROW, headroom_gib=17.4, fits=False)),
    )

  def test_headroom_flag(self):
    with self.assertRaisesRegex(SystemExit, "share of the device memory"):
      mem_probe.main(["--headroom", "1"])

  def test_hbm_gib_flag(self):
    """--hbm-gib is refused before anything builds unless it is a finite number of GiB above 0."""
    with mock.patch.object(dsp, "build", side_effect=AssertionError("built")):
      for given, said in (("0", "0.0"), ("-1", "-1.0"), ("nan", "nan"), ("inf", "inf")):
        with self.subTest(hbm_gib=given), self.assertRaisesRegex(SystemExit, rf"^--hbm-gib is .* not {said}$"):
          mem_probe.main(["--hbm-gib", given])

  def test_main_closes_the_pipeline(self):
    """main closes the pipeline (Pipeline.close: the relay's sockets and threads, under --distributed) when it is done,
    once every process is (a barrier, multi-controller only: process 0 leaving first would take the coordination
    service with it), and when it fails, with no barrier.  A stand-in pipeline, its report the row above."""
    calls = []

    class Probed:
      """What main reads of a Pipeline."""

      def __init__(self, multi, fails=False):
        self.multi, self.fails, self.compiled = multi, fails, []

      def precompile(self):
        if self.fails:
          raise RuntimeError("a compile failed")
        return 0, 0.0

      def close(self):
        calls.append("close")

    def probe(p):
      calls.clear()
      with (
          mock.patch.object(dsp, "build", lambda a: p),
          mock.patch.object(dsp, "host_barrier", calls.append),
          mock.patch.object(ds_ep_aot, "report", lambda *args, **kwargs: [dict(self.ROW)]),
          contextlib.redirect_stdout(io.StringIO()) as out,
      ):
        return mem_probe.main(["--hbm-gib", "174.1"]), out.getvalue().splitlines()

    rows, lines = probe(Probed(multi=True))
    self.assertEqual(calls, ["mpmd_mem_probe_done", "close"])
    self.assertEqual(rows, [self.ROW])
    self.assertIn(f"[p0] {mem_probe.stage_line(self.ROW)}", lines)  # tagged with its process
    probe(Probed(multi=False))
    self.assertEqual(calls, ["close"])
    with self.assertRaisesRegex(RuntimeError, "a compile failed"):
      probe(Probed(multi=True, fails=True))
    self.assertEqual(calls, ["close"])

  def test_main_prices_the_inputs(self):
    """main compiles the programs, then asks report for every stage's estimate with the boundary inputs, at the
    --headroom given (0 without the flag), and prints each stage's line -- on HbmWalkInputs' pipeline in groups of
    16, with report watched and nothing compiled (the walk prices the plan alone: no temporaries)."""
    if len(jax.devices()) < 4:
      self.skipTest("needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    calls, real = [], ds_ep_aot.report

    def report(p, hbm, headroom=ds_ep_aot.HEADROOM, inputs=False):
      calls.append(("report", headroom, inputs))
      return real(p, hbm, headroom, inputs=inputs)

    def precompile(p, *args, **kwargs):
      calls.append("precompile")
      p.compiled, p.compiled_stage = [], []
      return 0, 0.0

    argv = (
        [x for x in multihost_test.TINY if x != "--no-precompile"]
        + HbmWalkInputs.ARGS.split()
        + ["--interleave-group", "16"]
    )
    for flags, headroom in (([], 0.0), (["--headroom", "0.05"], 0.05)):
      with self.subTest(flags=flags):
        calls.clear()
        with (
            mock.patch.object(ds_ep_aot, "report", report),
            mock.patch.object(dsp.Pipeline, "precompile", precompile),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
          rows = mem_probe.main(argv + flags)
        self.assertEqual(calls, ["precompile", ("report", headroom, True)])
        self.assertEqual([r["stage"] for r in rows], [0, 1, 2, 3])
        self.assertGreater(rows[3]["live_inputs_gib"], 0)
        lines = out.getvalue().splitlines()
        for r in rows:
          self.assertIn(mem_probe.stage_line(r), lines)  # untagged: one controller (multi-controller: [p<process>])


class DeviceHbm(unittest.TestCase):
  """mem_probe.device_hbm on stand-in devices: --hbm-gib's, asking no device; else the least bytes_limit (0 where a
  device keeps no statistics: CPU's memory_stats() returns None); where one cannot report (through the IFRT proxy
  memory_stats raises) the device kind's HBM (pathways.HBM_BYTES), no device asked after it -- under Pathways
  jax.local_devices() is every device of the job, and each ask a proxy RPC that fails alike -- and for a kind the
  table lacks a SystemExit asking for --hbm-gib."""

  class Device:
    """A device as device_hbm reads one: memory_stats() returns `stats`, or raises as through the IFRT proxy; each
    call goes to `asked`."""

    def __init__(self, asked, stats=None, raises=False, kind="TPU7x"):
      self.asked, self.stats, self.raises, self.device_kind = asked, stats, raises, kind

    def memory_stats(self):
      self.asked.append(self)
      if self.raises:
        raise RuntimeError("INVALID_ARGUMENT: MemoryStats is only supported for addressable PjRt devices.")
      return self.stats

  def test_given(self):
    asked = []
    self.assertEqual(mem_probe.device_hbm([self.Device(asked, raises=True)], 2.5), (int(2.5 * G), "--hbm-gib"))
    self.assertEqual(asked, [])

  def test_bytes_limit(self):
    asked = []
    devs = [self.Device(asked, {"bytes_limit": 5 * G}), self.Device(asked, {"bytes_limit": 3 * G, "bytes_in_use": 1})]
    self.assertEqual(mem_probe.device_hbm(devs), (3 * G, "bytes_limit"))
    self.assertEqual(asked, devs)
    self.assertEqual(mem_probe.device_hbm([self.Device(asked)]), (0, "bytes_limit"))  # no statistics (CPU)

  def test_the_kinds_where_a_device_cannot_report(self):
    asked = []
    proxied = [self.Device(asked, raises=True) for _ in range(4)]
    hbm, src = mem_probe.device_hbm(proxied)
    self.assertEqual((hbm, asked), (pathways.HBM_BYTES["TPU7x"], proxied[:1]))
    self.assertIn("pathways.HBM_BYTES", src)
    asked.clear()
    mixed = [self.Device(asked, {"bytes_limit": 5 * G}), self.Device(asked, raises=True), self.Device(asked, {})]
    self.assertEqual(mem_probe.device_hbm(mixed)[0], pathways.HBM_BYTES["TPU7x"])
    self.assertEqual(asked, mixed[:2])
    with self.assertRaisesRegex(SystemExit, r"\(TPU v9\) report no bytes_limit .*: give --hbm-gib$"):
      mem_probe.device_hbm([self.Device([], raises=True, kind="TPU v9")])


# PR-time cover: HbmWalk (the fusion plan's walk, from the plan) and HbmWalkInputs.test_report_and_mem_probe (the
# report)
@testing.needs_devices(4)
@pytest.mark.scheduled_only
class ReportOverlap(unittest.TestCase):
  """The report on the fusion plan's programs: TINY at PP=2 x
  testing.stage_axes() (FSDP 1 x EP 2 on CI's 4 devices, FSDP 2 x EP 2 on 8),
  V=2, in the default order and scope (breadth, weights per visit), every
  program compiled ahead of time."""

  @classmethod
  def setUpClass(cls):
    ax = testing.stage_axes()
    a = dsp.make_parser().parse_args(
        [
            "--stages",
            "2",
            "--vv",
            "2",
            "--fsdp",
            str(ax["fsdp"]),
            "--ep",
            str(ax["ep"]),
            "--layers",
            "4",
            "--mb",
            "4",
            "--gbs",
            "16",
            *[x for x in multihost_test.TINY if x != "--no-precompile"],
        ]
    )
    devices = jax.devices()[: a.stages * a.fsdp * a.ep]
    cls.p = dsp.build(a, meshes=dsp.stage_meshes(a.stages, a.fsdp, a.ep, devices=devices, layout=a.layout), aot=True)
    cls.p.precompile(threads=8)

  def test_walk_prices_the_compiled_programs(self):
    """Every program the walk prices -- the ops' host variants (F + G, B + G,
    the fused last chunk + G, B + R), the final reduces, the update -- is
    one `precompile` compiled, and their temporaries are in the peak: priced
    at nothing, as a program missing from the compiled set would be, the
    estimate drops."""
    p = self.p
    self.assertEqual((p.schedule, p.fsdp_scope), ("breadth", "repeat"))
    self.assertEqual({"A" if p.order[j][0] == p.C - 1 else p.order[j][1] for j in p.pf}, {"F", "B", "A"})
    rows = ds_ep_aot.report(p, 16 * G)
    self.assertEqual([r["uncompiled"] for r in rows], [[], []])
    walks = [ds_ep_aot.hbm_walk(p, s, trace=True) for s in range(p.S)]
    self.assertTrue(all(any(parts["temp"] for _, parts in w["trace"]) for w in walks))
    real = ds_ep_aot._program_memory
    try:
      ds_ep_aot._program_memory = lambda exe: (0, 0)
      blind = ds_ep_aot.report(p, 16 * G)
    finally:
      ds_ep_aot._program_memory = real
    for r, b in zip(rows, blind):
      self.assertLess(b["est_peak_gib"], r["est_peak_gib"], r["stage"])


class MainChecksFirst(unittest.TestCase):
  """What ds_ep_aot.main refuses from its flags alone, before it asks for a TPU backend, the topology or a pipeline:
  a --stages-to-compile other than 'all' or a comma list of the stages, and a gs:// --json naming no bucket
  (pathways.check_bucket; one naming a bucket is written there: MainOnCpu)."""

  def test_refused_before_anything_builds(self):
    self.addCleanup(jax.config.update, "jax_enable_compilation_cache", jax.config.jax_enable_compilation_cache)
    stages = r"'all' or a comma list of the stages 0\.\.3$"
    with (
        mock.patch.object(ds_ep_aot, "topology_devices", side_effect=AssertionError("asked for the topology")),
        mock.patch.object(dsp, "build", side_effect=AssertionError("built")),
    ):
      for argv, msg in (
          (["--stages-to-compile", "x"], rf"^--stages-to-compile x: {stages}"),
          (["--stages-to-compile", "1,,2"], rf"^--stages-to-compile 1,,2: {stages}"),
          (["--stages-to-compile", "4"], rf"^--stages-to-compile 4: {stages}"),
          (["--stages-to-compile", "0,-1"], rf"^--stages-to-compile 0,-1: {stages}"),
          (["--json", "gs:///runs/aot.json"], r"^--json gs:///runs/aot\.json: no bucket name"),
      ):
        with self.subTest(argv=argv), self.assertRaisesRegex(SystemExit, msg):
          ds_ep_aot.main(["--stages", "4", *argv])


@testing.needs_devices(4)
class MainOnCpu(unittest.TestCase):
  """ds_ep_aot.main on four CPU devices standing in for a one-slice topology: TINY at PP=2 x FSDP 1 x EP 2, built as
  for the slice (`aot`).  TINY runs no Pallas kernel, so the TPU backend main asks for is only claimed; the one process
  holding both stages, which multi-controller JAX refuses (multihost_problems), and the extent of a stage, from chip
  coordinates CPU devices lack, are stubbed too."""

  ARGS = [x for x in multihost_test.TINY if x != "--no-precompile"] + (
      "--topology v6e-16 --stages 2 --vv 1 --fsdp 1 --ep 2 --layers 2 --mb 2 --gbs 4"
  ).split()

  def setUp(self):
    self.addCleanup(jax.config.update, "jax_enable_compilation_cache", jax.config.jax_enable_compilation_cache)
    devs = jax.devices()[:4]
    for owner, name, stub in (
        (jax, "default_backend", lambda: "tpu"),
        (ds_ep_aot, "topology_devices", lambda name, num_slices=1: devs),
        (ds_ep_aot, "multihost_problems", lambda meshes, transport: []),
        (ds_ep_aot, "stage_extent", lambda m, devices: "CPU devices"),
    ):
      self.enterContext(mock.patch.object(owner, name, stub))
    self.enterContext(mock.patch.dict(os.environ, {"LIBTPU_INIT_ARGS": MPMD}))  # the run's flag: no warning
    self.tmp = self.enterContext(tempfile.TemporaryDirectory())

  def main(self, *extra):
    """main's rows and what it printed."""
    with contextlib.redirect_stdout(io.StringIO()) as out:
      rows = ds_ep_aot.main(self.ARGS + list(extra))
    return rows, out.getvalue()

  def test_transfers_only_compiles_the_tied_embedding(self):
    """--transfers-only compiles every boundary-copy program, MTP's tied embedding's (--mtp 1: chunk 0's table and the
    last chunk's copy, summed each step) with the activations' and the gradient norm's, and dumps each; under
    --transport native ahead of time there is no copy program, so nothing to compile."""
    hlo = os.path.join(self.tmp, "hlo")
    rows, out = self.main("--transport", "ppermute", "--mtp", "1", "--transfers-only", "--hlo-dir", hlo)
    self.assertEqual(rows, [])
    self.assertIn("compiled 6 boundary-copy programs", out)
    self.assertIn("  tied embedding s0->s1: compiled over {'_xfer': 2, 'fsdp': 1, 'expert': 2}", out)
    self.assertIn("  tied embedding s1->s0: compiled over", out)
    names = ("s{}_to_s{}", "sumsq_s{}_to_s{}", "tied_embedding_s{}_to_s{}")
    want = [f"s{a}-{b}_xfer_{n.format(a, b)}.hlo.txt" for a, b in ((0, 1), (1, 0)) for n in names]
    self.assertEqual(sorted(os.listdir(hlo)), sorted(want))
    with self.assertRaisesRegex(SystemExit, r"^--transfers-only: no boundary-copy programs on stages \[0, 1\]"):
      self.main("--transport", "native", "--transfers-only")

  def test_run_record(self):
    """--json's record goes through dsp.write_json: to a local file, and to gs:// (the bucket a stand-in), the
    report's rows of the stages compiled (--stages-to-compile 1: stage 1's alone); a record main cannot write stops it
    with the error, after the report.  Nothing compiles (precompile stubbed: every program priced from the plan)."""

    def precompile(p, threads=None):
      del threads
      p.compiled, p.compiled_stage, p.compile_times = [], [], []
      return 0, 0.0

    self.enterContext(mock.patch.object(dsp.Pipeline, "precompile", precompile))
    path = os.path.join(self.tmp, "aot.json")
    rows, _ = self.main("--stages-to-compile", "1", "--json", path)
    self.assertEqual([r["stage"] for r in rows], [1])
    with open(path, encoding="utf-8") as f:
      rec = json.load(f)
    self.assertEqual(([r["stage"] for r in rec["stages"]], rec["config"]["stages_to_compile"]), ([1], "1"))
    written = {}
    with mock.patch.object(dsp.xprof_align, "write_bytes", lambda where, data: written.update({where: data})):
      self.main("--json", "gs://bucket/runs/aot.json")
    self.assertEqual([r["stage"] for r in json.loads(written["gs://bucket/runs/aot.json"])["stages"]], [0, 1])
    blocked = os.path.join(self.tmp, "a-file")
    open(blocked, "w", encoding="utf-8").close()
    with self.assertRaisesRegex(SystemExit, rf"^ds_ep_aot: --json {re.escape(blocked)}/aot\.json: not written \("):
      self.main("--json", os.path.join(blocked, "aot.json"))


# libtpu's compile-only 8 x tpu7x-4x4x4 topology and one slice of it -> a JSON line: per slice its devices' ids,
# processes and (chip, core) places; the device kinds, devices a process, and the one slice's devices.
_TPU7X_4X4X4_DEVICES = r"""if True:
    import collections, json
    from maxtext.experimental.mpmd.jax import ds_ep_aot, ds_ep_pipeline as dsp
    devs = ds_ep_aot.topology_devices('tpu7x-4x4x4', 8)
    one = ds_ep_aot.topology_devices('tpu7x-4x4x4')
    by = collections.defaultdict(list)
    for d in devs:
        by[dsp.slice_index(d)].append(d)
    out = {'n': len(devs), 'kinds': sorted({d.device_kind for d in devs}), 'slices': sorted(by),
           'ids': [sorted(d.id for d in by[k]) for k in sorted(by)],
           'procs': [sorted({d.process_index for d in by[k]}) for k in sorted(by)],
           'places': [sorted({(*d.coords, d.core_on_chip) for d in by[k]}) for k in sorted(by)],
           'per_process': sorted(set(collections.Counter(d.process_index for d in devs).values())),
           'one': [len(one), len({d.process_index for d in one}), sorted({str(dsp.slice_index(d)) for d in one})]}
    print('RESULT ' + json.dumps(out))
"""


def _compile_only(t, code, timeout=300):
  """`python -c code` on the CPU backend, as slices_layout_test._run runs
  it: libtpu loads for a compile-only topology, which opens no TPU, so next
  to whatever holds this VM's (ALLOW_MULTIPLE_LIBTPU_LOAD) -> the JSON of
  its RESULT line, failing TestCase `t` with its output where it exited
  non-zero or printed none."""
  env = dict(
      os.environ, JAX_PLATFORMS="cpu", ALLOW_MULTIPLE_LIBTPU_LOAD="1", PYTHONPATH=testing.child_pythonpath(__name__)
  )
  env.pop("MPMD_FAKE_SLICES", None)
  r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
  t.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
  line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")), None)
  t.assertIsNotNone(line, r.stdout[-3000:] + r.stderr[-3000:])
  return json.loads(line[len("RESULT ") :])


class Topologies(unittest.TestCase):

  def test_tpu7x(self):
    """The TPU7x slice the DeepSeek-V3 study targets: 8x8x8 chips of two
    TensorCores, 94.74 GiB a device as the compile-only topology compiles."""
    topo, chip, hosts, wrap, hbm = ds_ep_aot.TOPOLOGIES["tpu7x-8x8x8"]
    self.assertEqual((topo, chip, hosts, wrap), ("tpu7x:8x8x8", "default", (2, 2, 1), (True, True, True)))
    self.assertAlmostEqual(hbm / G, 94.74, places=2)

  def test_tpu7x_4x4x4(self):
    """The slice the Qwen3.8 study targets, eight of them a stage each
    (MaxText's tpu7x-128): 4x4x4 chips of two TensorCores, 2x2x1 chips a
    host, wrapped, 94.74 GiB a device as the compile-only topology compiles."""
    topo, chip, hosts, wrap, hbm = ds_ep_aot.TOPOLOGIES["tpu7x-4x4x4"]
    self.assertEqual((topo, chip, hosts, wrap), ("tpu7x:4x4x4", "default", (2, 2, 1), (True, True, True)))
    self.assertAlmostEqual(hbm / G, 94.74, places=2)

  @unittest.skipUnless(HAVE_LIBTPU, "needs libtpu (compile-only TPU topologies)")
  def test_tpu7x_4x4x4_devices(self):
    """What the 8-slice AOT compiles for (`topology_devices`, in a
    subprocess on the CPU backend: no TPU is used): 1024 TPU7x devices, slice
    k's 128 on processes 16k..16k+15 (8 devices a host), with ids (k + 1) *
    100000 + i, i < 128, each a core of the 64 chips of a 4x4x4 box -- every
    slice the same chip coordinates.  One slice: 128 devices on 16 processes,
    with no slice index."""
    got = _compile_only(self, _TPU7X_4X4X4_DEVICES)
    self.assertEqual((got["n"], got["kinds"], got["slices"]), (1024, ["TPU7x"], list(range(8))))
    places = [[x, y, z, core] for x, y, z in sorted(np.ndindex(4, 4, 4)) for core in (0, 1)]
    for k in range(8):
      self.assertEqual(got["ids"][k], [(k + 1) * 100000 + i for i in range(128)], k)
      self.assertEqual(got["procs"][k], list(range(16 * k, 16 * k + 16)), k)
      self.assertEqual(got["places"][k], places, k)
    self.assertEqual(got["per_process"], [8])
    self.assertEqual(got["one"], [128, 16, ["None"]])


class _Dev:
  """A device as the multi-controller checks see one: its process."""

  def __init__(self, process_index):
    self.process_index = process_index


def _meshes(*stages):
  """Stand-ins for stage meshes (the checks read `.devices` only): each stage
  a list of its devices' processes, in mesh order."""
  return [
      types.SimpleNamespace(devices=np.array([_Dev(q) for q in procs], dtype=object).reshape(-1, 1)) for procs in stages
  ]


class MultihostProblems(unittest.TestCase):

  def test_hosts_of_their_own(self):
    meshes = _meshes([0, 0, 1, 1], [2, 2, 3, 3])
    self.assertEqual(ds_ep_aot.multihost_problems(meshes, "native"), [])
    self.assertEqual(ds_ep_aot.multihost_problems(meshes, "xfer"), [])

  def test_shared_processes(self):
    meshes = _meshes([0, 0, 1, 1], [1, 1, 2, 2], [3, 3, 4, 4])
    for transport in ("native", "ppermute", "xfer"):
      self.assertEqual(ds_ep_aot.multihost_problems(meshes, transport), ["stages 0 and 1 share processes [1]"])

  def test_xfer_one_peer_host(self):
    """Shard k of a stage goes to device k of the next: here host 0's two
    shards would go to hosts 2 and 3, which XferChannel cannot pair."""
    meshes = _meshes([0, 0, 1, 1], [2, 3, 2, 3])
    self.assertEqual(ds_ep_aot.multihost_problems(meshes, "native"), [])
    bad = ds_ep_aot.multihost_problems(meshes, "xfer")
    self.assertEqual(len(bad), 8)  # every process, both ways
    self.assertIn("s0->s1: process 0 would send to processes [2, 3]", bad[0])
    self.assertTrue(any(b.startswith("s1->s0: process 0 would receive from processes [2, 3]") for b in bad))


class StageExtent(unittest.TestCase):

  def test_z_range_on_deep_slices_only(self):
    """v5p-16 (2x2x2 chips, a host per z plane) as two stages, each its own plane; a slice one chip deep (z always 0,
    as on v6e) has no z."""
    dev = lambda p, x, y, z: types.SimpleNamespace(process_index=p, coords=(x, y, z))
    mesh = lambda ds: types.SimpleNamespace(devices=np.array(ds, dtype=object))
    v5p = [dev(z, x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    self.assertEqual(
        [ds_ep_aot.stage_extent(mesh(v5p[4 * s : 4 * s + 4]), v5p) for s in (0, 1)],
        ["hosts 0..0 (1), chips x 0..1 y 0..1 z 0..0", "hosts 1..1 (1), chips x 0..1 y 0..1 z 1..1"],
    )
    v6e = [dev(y // 2 * 2 + x // 2, x, y, 0) for y in range(4) for x in range(4)]
    self.assertEqual(ds_ep_aot.stage_extent(mesh(v6e[:8]), v6e), "hosts 0..1 (2), chips x 0..3 y 0..1")


if __name__ == "__main__":
  unittest.main()
