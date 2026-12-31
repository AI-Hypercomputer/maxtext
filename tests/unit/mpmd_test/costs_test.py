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

"""The measured program-cost tables in costs/: what `python3 -m maxtext.experimental.mpmd.jax.xprof_utils costs` printed
from a run's capture, with notes under keys starting with '_' (which `--costs` leaves out).  Each loads as
`--costs @path`, says how it was measured (_source), from which trace (_capture) and on which plan (_plan:
ds_ep_pipeline's flags), and prices every program of that plan from a key of its own -- every chunk's forward and
backward, F{c} / B{c}, and the fused last chunk's A -- so a schedule priced by it takes nothing from default_costs; so
does its multi-controller twin's table (_mcjax).

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 \
        python3 -m pytest -q tests/unit/mpmd_test/costs_test.py
"""

from __future__ import annotations

import glob
import json
import os
import shlex
import unittest
from unittest import mock

from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from maxtext.experimental.mpmd.jax import schedule as sched
from maxtext.experimental.mpmd.jax import testing

COSTS = os.path.join(testing.package_dir(), "costs")


@testing.needs_devices(8, "the tables' plans: two fake slices of fsdp 1 x ep 4")
class MeasuredCostTables(unittest.TestCase):
  """The tables of costs/ against the plans they were measured on."""

  def test_tables_price_their_plans(self):
    """Qwen3.8 under --batch-split with --cp 4 and with --cp 2, on TPU7x (the tables' names say which): each table's
    plan builds here (its flags parse at this revision; 8 CPU devices as its two fake slices of fsdp 1 x ep 4), and
    is the plan the notes describe -- four 1-layer chunks on two stages, Gated DeltaNet chunks 0-2 and the attention
    chunk 3 last, rows of seq / cp tokens, R = 2 a device, megablox's dW in place in every program; each table, and
    its _mcjax twin, holds a positive cost for every chunk's F and B but the fused last chunk's, and its A;
    `--costs @path` reads the table without the notes; and the breadth order's simulation runs on it."""
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(COSTS, "*.json")))
    self.assertEqual(names, ["qwen38_tpu7x_cp2_batch_split.json", "qwen38_tpu7x_cp4_batch_split.json"])
    for name in names:
      with self.subTest(name):
        path = os.path.join(COSTS, name)
        with open(path, encoding="utf-8") as f:
          raw = json.load(f)
        self.assertLessEqual({"_source", "_plan", "_capture", "_mcjax"}, set(raw))
        table = dsp.load_costs("@" + path)
        self.assertEqual(table, {k: v for k, v in raw.items() if not k.startswith("_")})
        a = dsp.make_parser().parse_args(shlex.split(raw["_plan"]))
        self.assertEqual(
            (a.model, a.batch_split, f"qwen38_tpu7x_cp{a.cp}_batch_split.json"), ("qwen3.8-2.4t-a95b", True, name)
        )
        with mock.patch.dict(os.environ, {"MPMD_FAKE_SLICES": "2"}):
          p = dsp.build(a)
        C = p.C
        self.assertEqual([list(ch.kinds) for ch in p.chunks], [["gdn"], ["gdn"], ["gdn"], ["attn"]])
        self.assertEqual(
            (p.S, list(p.place), p.cp, p.row_len, p.rows // (a.fsdp * a.ep)), (2, [0, 1, 0, 1], a.cp, 4096 // a.cp, 2)
        )
        self.assertEqual([pr.inplace_dw for pr in p.progs], [True] * C)
        mcjax = {k: v for k, v in raw["_mcjax"].items() if not k.startswith("_")}
        for which, t in (("table", table), ("_mcjax", mcjax)):
          keys = [f"{kind}{c}" for c in range(C - 1) for kind in "FB"] + ["A"]
          self.assertEqual([k for k in keys if not t.get(k, 0) > 0], [], which)
          cost = sched.cost_table(t, C)
          self.assertEqual([cost(c, kind) for c in range(C - 1) for kind in "FB"], [t[k] for k in keys[:-1]], which)
          self.assertEqual(cost(C - 1, "F"), t["A"], which)
          mk, busy = sched.timed_simulate(p.order, p.place, t, xfer=0.0, fuse_last=True)
          self.assertGreater(mk, max(busy), which)


if __name__ == "__main__":
  unittest.main()
