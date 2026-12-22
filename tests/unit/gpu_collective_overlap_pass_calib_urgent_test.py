# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for gpu_collective_overlap_pass's collective latency calibration
(COLLECTIVE_OVERLAP_{RS,AG,AR,EP}_LATENCY_SCALE, _STREAM_LAT_SOURCE,
_LATENCY_TSV, _LATENCY_SCALE_STATIC) and the AG/EP-first stream placement
(COLLECTIVE_OVERLAP_URGENT_FIRST).

Uses small fake HLO objects; the stream model only needs instruction identity,
users() and the cost/latency dicts."""

# pylint: disable=protected-access

import os
import tempfile
import unittest
from unittest import mock

import pytest

from maxtext.utils import gpu_collective_overlap_pass as pass_lib

# Pure-Python HLO rewriting; needs no accelerator.
pytestmark = pytest.mark.cpu_only


class FakeInst:
  """Just enough of an HloInstruction for the stream model."""

  def __init__(self, name, operands=()):
    self.name = name
    self._operands = list(operands)
    self._users: list = []
    for op in self._operands:
      op._users.append(self)

  def operands(self):
    return list(self._operands)

  def users(self):
    return list(self._users)

  def __repr__(self):
    return self.name


_DEFAULT_SCALES = {"rs": 1.0, "ag": 1.0, "ar": 1.0, "ep": 1.0}


class _CalibTestCase(unittest.TestCase):
  """Isolates the module-level cost state and knobs per test."""

  def setUp(self):
    super().setUp()
    self.enterContext(mock.patch.object(pass_lib, "_profile_costs", {}))
    self.enterContext(mock.patch.object(pass_lib, "_collective_overrides", {}))
    self.enterContext(mock.patch.object(pass_lib, "_latency_file_overrides", {}))
    self.enterContext(mock.patch.object(pass_lib, "_latency_file_loaded", False))
    self.enterContext(mock.patch.object(pass_lib, "_LATENCY_SCALES", dict(_DEFAULT_SCALES)))
    self.enterContext(mock.patch.object(pass_lib, "_LATENCY_TSV", ""))
    self.enterContext(mock.patch.object(pass_lib, "_STREAM_LAT_SOURCE", "live"))
    self.enterContext(mock.patch.object(pass_lib, "_LATENCY_SCALE_STATIC", False))
    self.enterContext(mock.patch.object(pass_lib, "_urgent_stats", {"decisions": 0, "differs": 0}))


class LatencyCalibrationTest(_CalibTestCase):
  """Fix 2: per-class latency scale, source choice and measured-latency file."""

  def setUp(self):
    super().setUp()
    pass_lib._profile_costs.update(
        {
            "reduce-scatter.12.1": 3606.0,
            "all-gather.847.1": 2675.0,
            "all-reduce.402": 109.0,
            "te_ep_prepare_ffi.66": 302.0,
            "fusion.1": 40.0,
        }
    )
    pass_lib._collective_overrides.update({"reduce-scatter.12.1": 3600.0, "all-gather.847.1": 1045.0})

  def test_defaults_are_identity(self):
    # Exactly the expression the stream model used before the change.
    for key in ("reduce-scatter.12.1", "all-gather.847.1", "all-reduce.402", "te_ep_prepare_ffi.66", "unknown.1"):
      old = pass_lib._collective_overrides.get(key) or pass_lib._profile_costs.get(key, 0.0) or 0.0
      self.assertEqual(pass_lib._stream_latency(key), old)
      self.assertEqual(pass_lib._static_latency(key), pass_lib._profile_costs.get(key))

  def test_class_of_key(self):
    self.assertEqual(pass_lib._latency_class("reduce-scatter.13.0.double_buffer_clone"), "rs")
    self.assertEqual(pass_lib._latency_class("all-gather.847.1"), "ag")
    self.assertEqual(pass_lib._latency_class("all-reduce.402"), "ar")
    self.assertEqual(pass_lib._latency_class("te_ep_dispatch_bwd_ffi.32"), "ep")
    self.assertIsNone(pass_lib._latency_class("fusion.1"))

  def test_per_class_scale_in_stream_model_only(self):
    pass_lib._LATENCY_SCALES.update({"rs": 2.0, "ag": 1.5, "ar": 3.0, "ep": 0.5})
    self.assertAlmostEqual(pass_lib._stream_latency("reduce-scatter.12.1"), 7200.0)
    self.assertAlmostEqual(pass_lib._stream_latency("all-gather.847.1"), 1567.5)
    self.assertAlmostEqual(pass_lib._stream_latency("all-reduce.402"), 327.0)
    self.assertAlmostEqual(pass_lib._stream_latency("te_ep_prepare_ffi.66"), 151.0)
    self.assertEqual(pass_lib._stream_latency("unknown.1"), 0.0)
    # The static model keeps PGLE's numbers unless _LATENCY_SCALE_STATIC.
    self.assertEqual(pass_lib._static_latency("reduce-scatter.12.1"), 3606.0)
    with mock.patch.object(pass_lib, "_LATENCY_SCALE_STATIC", True):
      self.assertAlmostEqual(pass_lib._static_latency("reduce-scatter.12.1"), 7212.0)
      self.assertEqual(pass_lib._static_latency("fusion.1"), 40.0)
      self.assertIsNone(pass_lib._static_latency("unknown.1"))

  def test_stream_latency_source(self):
    with mock.patch.object(pass_lib, "_STREAM_LAT_SOURCE", "pgle"):
      self.assertEqual(pass_lib._stream_latency("all-gather.847.1"), 2675.0)
    with mock.patch.object(pass_lib, "_STREAM_LAT_SOURCE", "max"):
      self.assertEqual(pass_lib._stream_latency("all-gather.847.1"), 2675.0)
      self.assertEqual(pass_lib._stream_latency("reduce-scatter.12.1"), 3606.0)
      self.assertEqual(pass_lib._stream_latency("all-reduce.402"), 109.0)

  def test_latency_file_replaces_source_then_scales(self):
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, "meas.tsv")
      with open(path, "w", encoding="utf-8") as f:
        f.write("reduce-scatter.12.1\t7895.0\nall-gather.not_in_module.1\t10.0\n# comment\n")
      with mock.patch.object(pass_lib, "_LATENCY_TSV", path):
        self.assertEqual(pass_lib._stream_latency("reduce-scatter.12.1"), 7895.0)
        self.assertEqual(pass_lib._stream_latency("all-gather.847.1"), 1045.0)
        # A file entry never invents a latency for an op the profile does not know.
        self.assertEqual(pass_lib._stream_latency("all-gather.not_in_module.1"), 0.0)
        pass_lib._LATENCY_SCALES["rs"] = 2.0
        self.assertEqual(pass_lib._stream_latency("reduce-scatter.12.1"), 15790.0)

  def test_static_exposure_uses_scaled_latency(self):
    start, done = FakeInst("reduce-scatter-start.1"), None
    done = FakeInst("reduce-scatter-done.1", [start])
    work = FakeInst("fusion.1")
    seq = [start, work, done]
    positions = {inst: i for i, inst in enumerate(seq)}
    with (
        mock.patch.object(
            pass_lib, "_resolve_profile_key", lambda s, _c: "reduce-scatter.12.1" if s is start else s.name
        ),
        mock.patch.object(pass_lib, "_resolve_inst_cost", lambda i, _c: pass_lib._profile_costs.get(i.name, 0.0)),
    ):
      self.assertAlmostEqual(pass_lib._total_exposed_us({done: start}, positions, seq, {}), 3606.0 - 40.0)
      pass_lib._LATENCY_SCALES["rs"] = 2.0
      self.assertAlmostEqual(pass_lib._total_exposed_us({done: start}, positions, seq, {}), 3606.0 - 40.0)
      with mock.patch.object(pass_lib, "_LATENCY_SCALE_STATIC", True):
        self.assertAlmostEqual(pass_lib._total_exposed_us({done: start}, positions, seq, {}), 7212.0 - 40.0)


class _StreamScenario:
  """Twelve 1000 us compute ops c0..c11 and three async ops:

  E  (te_ep prepare, 50 us) issued after c0 (t=1000), done needed after c3 (t=4000);
  R  (reduce-scatter, 3000 us, floor 0) currently issued after c4, done before the
     consumer after c11;
  the RS done's consumer `use` is last.
  """

  def __init__(self, rs_latency=3000.0):
    self.c = [FakeInst(f"c{i}") for i in range(12)]
    self.e = FakeInst("call-start.92")
    self.ed = FakeInst("call-done.92", [self.e])
    self.r = FakeInst("reduce-scatter-start.53")
    self.rd = FakeInst("reduce-scatter-done.53", [self.r])
    self.use = FakeInst("use", [self.rd])
    c = self.c
    self.seq = [c[0], self.e, c[1], c[2], c[3], self.ed, c[4], self.r] + c[5:] + [self.rd, self.use]
    self.cost = {x: 1000.0 for x in c}
    self.lat = {self.e: 50.0, self.r: rs_latency}
    self.done_start = {self.ed: self.e, self.rd: self.r}
    self.urgent = {self.ed: self.e}

  def place(self, urgent=True):
    positions = {inst: i for i, inst in enumerate(self.seq)}
    return pass_lib._best_async_placement(
        self.r,
        self.rd,
        0,
        [],
        self.seq,
        positions,
        self.cost,
        self.lat,
        self.done_start,
        {},
        protect={self.rd},
        urgent=self.urgent if urgent else None,
        module_name="test",
        move_key="reduce-scatter.12.0.double_buffer_clone",
    )

  def order(self, best):
    _, moved, pb, q, base = best
    return base[:pb] + list(moved) + [self.r] + base[pb:q] + [self.rd] + base[q:]


class StreamTraceTest(_CalibTestCase):

  def test_trace_does_not_change_the_result_and_records_waits(self):
    s = _StreamScenario()
    order = [s.r] + [x for x in s.seq if x is not s.r]  # RS issued first, at t=0
    plain = pass_lib._simulate_comm_stream(order, s.cost, s.lat, s.done_start)
    trace: dict = {}
    traced = pass_lib._simulate_comm_stream(order, s.cost, s.lat, s.done_start, None, trace)
    self.assertEqual(plain, traced)
    self.assertEqual(plain[0], 0.0)
    issue, wait, end = trace[s.e]
    self.assertEqual((issue, wait, end), (1000.0, 2000.0, 3050.0))  # queued behind the RS
    self.assertEqual(trace[s.ed], 4000.0)
    self.assertEqual(trace[s.r], (0.0, 0.0, 3000.0))

  def test_urgent_wait_penalty(self):
    s = _StreamScenario()
    trace: dict = {}
    order = [s.r] + [x for x in s.seq if x is not s.r]
    pass_lib._simulate_comm_stream(order, s.cost, s.lat, s.done_start, None, trace)
    with mock.patch.object(pass_lib, "_URGENT_MARGIN_US", 2000.0):
      # slack 4000-3050=950 < margin 2000; without the 2000 us wait it would be 2950.
      self.assertAlmostEqual(pass_lib._urgent_wait_penalty(trace, s.lat, s.urgent), 1050.0)
    with mock.patch.object(pass_lib, "_URGENT_MARGIN_US", 500.0):
      self.assertEqual(pass_lib._urgent_wait_penalty(trace, s.lat, s.urgent), 0.0)
    pass_lib._simulate_comm_stream(s.seq, s.cost, s.lat, s.done_start, None, trace)  # RS after E: no wait
    self.assertEqual(pass_lib._urgent_wait_penalty(trace, s.lat, s.urgent), 0.0)


class UrgentFirstPlacementTest(_CalibTestCase):
  """Fix 3: a long RS is not issued directly ahead of a soon-needed EP call."""

  def test_default_rule_hoists_rs_ahead_of_ep(self):
    s = _StreamScenario()
    best = s.place(urgent=False)
    self.assertEqual(len(best[0]), 4)  # unchanged return shape
    order = s.order(best)
    self.assertLess(order.index(s.r), order.index(s.e))  # earliest start wins the tie
    self.assertEqual(best[0][0], 0.0)

  def test_urgent_first_puts_rs_behind_the_ep_call(self):
    s = _StreamScenario()
    with mock.patch.object(pass_lib, "_URGENT_MARGIN_US", 2000.0):
      best = s.place(urgent=True)
    key = best[0]
    order = s.order(best)
    self.assertGreater(order.index(s.r), order.index(s.e))
    # ... but no later than needed: right behind it (least_wait = earliest zero-penalty slot).
    self.assertEqual(order.index(s.r), order.index(s.e) + 1)
    self.assertEqual(key[0], 0.0)
    self.assertEqual(key[4], 0.0)  # chosen score: no stall, no penalty
    self.assertEqual(key[5], 0.0)  # the current placement (RS after c4) is also fine: score 0
    self.assertEqual(pass_lib._urgent_stats, {"decisions": 1, "differs": 1})

  def test_latest_slot_mode(self):
    s = _StreamScenario()
    with mock.patch.object(pass_lib, "_URGENT_RS_SLOT", "latest"):
      best = s.place(urgent=True)
    order = s.order(best)
    # Latest start whose simulated stall stays within tolerance: RS (3000 us) must end by t=12000.
    t_issue = sum(s.cost.get(x, 0.0) for x in order[: order.index(s.r)])
    self.assertLessEqual(t_issue + 3000.0, 12000.0 + pass_lib._ASYNC_STREAM_TOL_US)
    self.assertGreaterEqual(t_issue, 8000.0)

  def test_short_rs_keeps_earliest_start(self):
    s = _StreamScenario(rs_latency=500.0)
    with mock.patch.object(pass_lib, "_URGENT_LONG_US", 1000.0):
      best = s.place(urgent=True)
    order = s.order(best)
    self.assertEqual(order.index(s.r), 0)  # 500 us RS ends before E is issued: no penalty, earliest slot

  def test_calibrated_latency_changes_the_choice(self):
    # At 1x the 1200 us RS started at t=0 delays E by 200 us only (slack 2750 us > margin) ...
    s = _StreamScenario(rs_latency=1200.0)
    with mock.patch.object(pass_lib, "_URGENT_LONG_US", 500.0):
      order = s.order(s.place(urgent=True))
      self.assertEqual(order.index(s.r), 0)
      # ... with a 2.2x RS scale it would block E: placed behind it.
      s.lat[s.r] = 1200.0 * 2.2
      order = s.order(s.place(urgent=True))
      self.assertGreater(order.index(s.r), order.index(s.e))


if __name__ == "__main__":
  unittest.main()
