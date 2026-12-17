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

"""Unit tests for eager, lazy, and manifest weight conversion (`maxtext.weights.convert`)."""

from __future__ import annotations

import unittest

import jax
import numpy as np

from maxtext.weights import convert as w_convert
from maxtext.weights import plan as w_plan
from maxtext.weights.layout import Layout, LayoutRule, LeafSpec, Names, ScanInfo
from maxtext.weights.rules import Concat, Synthesize, Transpose, WeightConverter, WeightRenaming


class _RecordingLazySink:
  """Minimal `LazySink` recording thunks without invoking them during `convert_lazy()`."""

  def __init__(self, *, fail_on: str | None = None) -> None:
    self.open_calls = 0
    self.abort_calls = 0
    self.fail_on = fail_on
    self.thunks: dict[str, tuple[w_convert.Thunk, LeafSpec]] = {}

  def open(self, plan: w_plan.Plan) -> None:
    del plan
    self.open_calls += 1
    if self.fail_on == "open":
      raise RuntimeError("boom open")

  def write_lazy(self, group: w_plan.PlanGroup, thunks) -> None:
    del group
    if self.fail_on == "write":
      raise RuntimeError("boom write")
    self.thunks.update(thunks)

  def close(self):
    if self.fail_on == "close":
      raise RuntimeError("boom close")
    return self.thunks

  def abort(self) -> None:
    self.abort_calls += 1


class _FailingEagerSink(w_convert.DictSink):
  """Eager `Sink` injecting failures on `open`, `write`, or `close` to test `abort()`."""

  def __init__(self, fail_on: str) -> None:
    super().__init__()
    self.fail_on = fail_on
    self.open_calls = 0
    self.abort_calls = 0

  def open(self, plan: w_plan.Plan) -> None:
    self.open_calls += 1
    super().open(plan)
    if self.fail_on == "open":
      raise RuntimeError("open failed")

  def write(self, group: w_plan.PlanGroup, tensors) -> None:
    if self.fail_on == "write":
      raise RuntimeError("write failed")
    super().write(group, tensors)

  def close(self):
    if self.fail_on == "close":
      raise RuntimeError("close failed")
    return super().close()

  def abort(self) -> None:
    self.abort_calls += 1
    super().abort()


class HostAndLazyConvertTest(unittest.TestCase):
  """Tests Slice 4: protocols, DictSink, host unscanned/scanned loops, convert_lazy, upfront guards."""

  def test_unscanned_dict_sink_copy_isolation_synthesize_ties_and_convert_time(self):
    w = np.arange(12, dtype=np.float32).reshape(3, 4)
    src_map = w_convert.source_from_tree({"base": {"params": {"w": w}}})
    src = Layout(names=Names.MAXTEXT, leaves={"params-w": LeafSpec((3, 4), np.dtype(np.float32))})
    dst = Layout(names=Names.HF, tied_keys=(("hf.w", "hf.w_tied"),))
    rules = [
        WeightRenaming("params-w", "hf.w"),
        Synthesize(Names.HF, "hf.c", (2,), np.dtype(np.float32), 7.0),
    ]
    plan = w_plan.build_plan(rules, src, dst)

    sink_copy = w_convert.DictSink(copy=True)
    out_copy = w_convert.convert(plan, src_map, sink_copy)
    self.assertEqual(len(out_copy), 3)
    self.assertGreaterEqual(sink_copy.convert_s, 0.0)
    np.testing.assert_array_equal(out_copy["hf.w"], w)
    np.testing.assert_array_equal(out_copy["hf.w_tied"], w)
    np.testing.assert_array_equal(out_copy["hf.c"], np.array([7.0, 7.0], dtype=np.float32))
    # Mutating source must NOT affect DictSink(copy=True) outputs.
    w[0, 0] = -999.0
    self.assertEqual(out_copy["hf.w"][0, 0], 0.0)

    sink_nocopy = w_convert.DictSink(copy=False)
    out_nocopy = w_convert.convert(plan, src_map, sink_nocopy)
    self.assertIs(out_nocopy["hf.w"], w)

  def test_dst_dtype_policy_tail_casts_run_for_in_place_and_split_rules(self):
    a = np.arange(24, dtype=np.float32).reshape(4, 6)
    f16 = np.dtype(np.float16)
    src = Layout(names=Names.MAXTEXT, leaves={"mt.w": LeafSpec((4, 6), np.dtype(np.float32))})
    fam = [WeightRenaming("mt.w", "hf.w")]
    inplace_dst = Layout(
        names=Names.HF,
        rules=(LayoutRule(("hf.w",), ("hf.w",), ({"transpose": {"axes": [1, 0]}},)),),
        dtype_policy=lambda _s, _d, _dt: f16,
    )
    out = w_convert.convert(w_plan.build_plan(fam, src, inplace_dst), {"mt.w": a}, w_convert.DictSink())
    self.assertEqual(out["hf.w"].dtype, f16)
    np.testing.assert_array_equal(out["hf.w"], a.T.astype(f16))

    split_dst = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(("hf.w",), ("__tmp__:a", "__tmp__:b"), ({"split": {"axis": 0, "sizes": [2, 2]}},)),
            LayoutRule(("__tmp__:a",), ("out.a",), ()),
            LayoutRule(("__tmp__:b",), ("out.b",), ({"transpose": {"axes": [1, 0]}},)),
        ),
        dtype_policy=lambda _s, dk, _dt: f16 if dk == ("out.a",) else None,
    )
    out = w_convert.convert(w_plan.build_plan(fam, src, split_dst), {"mt.w": a}, w_convert.DictSink())
    self.assertEqual((out["out.a"].dtype, out["out.b"].dtype), (f16, np.dtype(np.float32)))
    np.testing.assert_array_equal(out["out.a"], a[:2].astype(f16))
    np.testing.assert_array_equal(out["out.b"], a[2:].T)

  def test_scanned_source_host_1d_and_2d_local_layers(self):
    scan = ScanInfo(num_layers=8, cycle=4, scan_axis=1)
    local_arr = np.arange(4 * 2 * 3 * 5, dtype=np.float32).reshape(4, 2, 3, 5)
    global_arr = np.arange(4 * 2 * 5, dtype=np.float32).reshape(4, 2, 5)
    src_dict = {
        "params-decoder-layers-local_layers-w": local_arr,
        "params-decoder-layers-global_layer-w": global_arr,
    }
    leaves = {k: LeafSpec(v.shape, v.dtype) for k, v in src_dict.items()}
    rules = [WeightConverter(f"params-decoder-layers_{i}-w", f"hf.l{i}.w", [Transpose((1, 0))]) for i in range(8)]
    plan = w_plan.build_plan(
        rules, Layout(names=Names.MAXTEXT, leaves=leaves, rules=scan.layout_rules(leaves)), Layout(names=Names.HF)
    )
    out = w_convert.convert(plan, src_dict, w_convert.DictSink())
    self.assertEqual(len(out), 8)
    # Layer 0/1/4 come from local_layers (slot 0 blk 0, slot 1 blk 0, slot 0 blk 1); layer 3 from global.
    np.testing.assert_array_equal(out["hf.l0.w"], local_arr[:, 0, 0, :].T)
    np.testing.assert_array_equal(out["hf.l1.w"], local_arr[:, 0, 1, :].T)
    np.testing.assert_array_equal(out["hf.l4.w"], local_arr[:, 1, 0, :].T)
    np.testing.assert_array_equal(out["hf.l3.w"], global_arr[:, 0, :].T)

  def test_multi_output_scanned_target_host_eager_and_lazy_reread_per_target(self):
    raw = {f"hf.l{i}.gate_up": np.arange(i * 100, i * 100 + 24, dtype=np.float32).reshape(6, 4) for i in range(2)}
    read_counts = {k: 0 for k in raw}

    def counting_source(key: str) -> np.ndarray:
      read_counts[key] += 1
      return raw[key]

    src = Layout(names=Names.HF, leaves={k: LeafSpec(v.shape, v.dtype) for k, v in raw.items()})
    dst = Layout(
        names=Names.MAXTEXT,
        rules=(
            LayoutRule(("mt.l0.wi_0", "mt.l1.wi_0"), ("mt.scanned.wi_0",), ({"stack": {"axis": 1}},)),
            LayoutRule(("mt.l0.wi_1", "mt.l1.wi_1"), ("mt.scanned.wi_1",), ({"stack": {"axis": 1}},)),
        ),
    )
    rules = [
        WeightConverter((f"mt.l{i}.wi_0", f"mt.l{i}.wi_1"), f"hf.l{i}.gate_up", [Concat(0, (3, 3))]) for i in range(2)
    ]
    plan = w_plan.build_plan(rules, src, dst)

    eager = w_convert.convert(plan, raw, w_convert.DictSink())
    self.assertEqual(eager["mt.scanned.wi_0"].shape, (3, 2, 4))
    np.testing.assert_array_equal(eager["mt.scanned.wi_0"][:, 1, :], raw["hf.l1.gate_up"][:3])
    np.testing.assert_array_equal(eager["mt.scanned.wi_1"][:, 0, :], raw["hf.l0.gate_up"][3:])

    # convert_lazy must read 0 tensors before thunks execute, then re-read per target.
    lazy_sink = _RecordingLazySink()
    thunks = w_convert.convert_lazy(plan, counting_source, lazy_sink)
    self.assertEqual(read_counts, {"hf.l0.gate_up": 0, "hf.l1.gate_up": 0})
    wi0 = thunks["mt.scanned.wi_0"][0]()
    self.assertEqual(read_counts, {"hf.l0.gate_up": 1, "hf.l1.gate_up": 1})
    np.testing.assert_array_equal(wi0, eager["mt.scanned.wi_0"])
    wi1 = thunks["mt.scanned.wi_1"][0]()
    self.assertEqual(read_counts, {"hf.l0.gate_up": 2, "hf.l1.gate_up": 2})
    np.testing.assert_array_equal(wi1, eager["mt.scanned.wi_1"])

  def test_upfront_guards_fire_before_sink_open_and_abort_on_errors(self):
    sh = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    arr = np.ones((2, 4), dtype=np.float32)
    simple_plan = w_plan.build_plan(
        [WeightRenaming("mt.w", "hf.w")],
        Layout(names=Names.MAXTEXT, leaves={"mt.w": LeafSpec((2, 4), arr.dtype)}),
        Layout(names=Names.HF),
    )
    sharded_dst_plan = w_plan.build_plan(
        [WeightRenaming("mt.w", "hf.w")],
        Layout(names=Names.MAXTEXT, leaves={"mt.w": LeafSpec((2, 4), arr.dtype)}),
        Layout(names=Names.HF, leaves={"hf.w": LeafSpec((2, 4), arr.dtype, sharding=sh)}),
    )
    vmap_scan = ScanInfo(num_layers=2, cycle=1, scan_axis=0)
    vmap_leaves = {"params-decoder-layers-w": LeafSpec((2, 4), arr.dtype, sharding=sh)}
    vmap_plan = w_plan.build_plan(
        [WeightRenaming(f"params-decoder-layers_{i}-w", f"hf.l{i}.w") for i in range(2)],
        Layout(names=Names.MAXTEXT, leaves=vmap_leaves, rules=vmap_scan.layout_rules(vmap_leaves)),
        Layout(names=Names.HF),
    )

    lazy_sink = _RecordingLazySink()
    with self.assertRaises(TypeError):
      w_convert.convert(simple_plan, {"mt.w": arr}, lazy_sink)  # type: ignore[arg-type]
    self.assertEqual(lazy_sink.open_calls, 0)

    eager_sink = _FailingEagerSink("none")
    with self.assertRaises(TypeError):
      w_convert.convert_lazy(simple_plan, {"mt.w": arr}, eager_sink)  # type: ignore[arg-type]
    self.assertEqual(eager_sink.open_calls, 0)

    with self.assertRaises(ValueError):
      w_convert.convert(sharded_dst_plan, {"mt.w": arr}, eager_sink)
    self.assertEqual(eager_sink.open_calls, 0)

    with self.assertRaises(ValueError):
      w_convert.convert_lazy(vmap_plan, {"params-decoder-layers-w": arr}, lazy_sink)
    self.assertEqual(lazy_sink.open_calls, 0)

    with self.assertRaises(ValueError):
      w_convert.convert_lazy(sharded_dst_plan, {"mt.w": arr}, lazy_sink)
    self.assertEqual(lazy_sink.open_calls, 0)

    for stage in ("open", "write", "close"):
      s = _FailingEagerSink(stage)
      with self.assertRaises(RuntimeError):
        w_convert.convert(simple_plan, {"mt.w": arr}, s)
      self.assertEqual(s.abort_calls, 1)


if __name__ == "__main__":
  unittest.main()
