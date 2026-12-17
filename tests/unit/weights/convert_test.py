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

"""Unit tests for eager host weight conversion (`maxtext.weights.convert`)."""

from __future__ import annotations

import unittest
import weakref

import jax
import numpy as np

from maxtext.weights import convert as w_convert
from maxtext.weights import plan as w_plan
from maxtext.weights.layout import Layout, LayoutRule, LeafSpec, Names, ScanInfo
from maxtext.weights.rules import Concat, Synthesize, Tie, Transpose, WeightConverter, WeightRenaming


class _TrackableArray(np.ndarray):
  """`np.ndarray` subclass supporting weak references to observe cache eviction."""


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
  """Eager `Sink` injecting failures on `open`, `write`, `close`, or `abort`."""

  def __init__(self, fail_on: str, *, fail_abort: bool = False) -> None:
    super().__init__()
    self.fail_on = fail_on
    self.fail_abort = fail_abort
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
    if self.fail_abort:
      raise RuntimeError("abort failed")


class HostConvertTest(unittest.TestCase):
  """Tests protocols, DictSink, host unscanned/scanned loops, caching, and upfront guards."""

  def test_unscanned_dict_sink_copy_isolation_synthesize_ties_and_convert_time(self):
    w = np.arange(12, dtype=np.float32).reshape(3, 4)
    src_map = w_convert.source_from_tree({"base": {"params": {"w": w}}})
    src = Layout(names=Names.MAXTEXT, leaves={"params-w": LeafSpec((3, 4), np.dtype(np.float32))})
    dst = Layout(names=Names.HF, tied_keys=(("hf.w", "hf.w_tied"), ("hf.c", "hf.c_tied")))
    rules = [
        WeightRenaming("params-w", "hf.w"),
        Synthesize(Names.HF, "hf.c", (2,), np.dtype(np.float32), 7.0),
    ]
    plan = w_plan.build_plan(rules, src, dst)

    sink_copy = w_convert.DictSink(copy=True)
    out_copy = w_convert.convert(plan, src_map, sink_copy)
    self.assertEqual(len(out_copy), 4)
    self.assertGreaterEqual(sink_copy.convert_s, 0.0)
    np.testing.assert_array_equal(out_copy["hf.w"], w)
    np.testing.assert_array_equal(out_copy["hf.w_tied"], w)
    np.testing.assert_array_equal(out_copy["hf.c"], np.array([7.0, 7.0], dtype=np.float32))
    np.testing.assert_array_equal(out_copy["hf.c_tied"], out_copy["hf.c"])
    # Mutating source must NOT affect DictSink(copy=True) outputs.
    w[0, 0] = -999.0
    self.assertEqual(out_copy["hf.w"][0, 0], 0.0)

    sink_nocopy = w_convert.DictSink(copy=False)
    out_nocopy = w_convert.convert(plan, src_map, sink_nocopy)
    self.assertIs(out_nocopy["hf.w"], w)
    self.assertIs(out_nocopy["hf.c_tied"], out_nocopy["hf.c"])

    # Lazy thunks of unscanned, synthesized, and tied targets match the eager outputs.
    thunks = w_convert.convert_lazy(plan, src_map, _RecordingLazySink())
    self.assertEqual(thunks.keys(), out_nocopy.keys())
    for key, (thunk, spec) in thunks.items():
      val = thunk()
      np.testing.assert_array_equal(val, out_nocopy[key])
      self.assertEqual((val.shape, val.dtype), (spec.shape, spec.dtype))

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

    chunked = w_plan.build_plan(
        rules,
        Layout(names=Names.MAXTEXT, leaves=leaves, rules=scan.layout_rules(leaves)),
        Layout(names=Names.HF),
        layers_per_chunk=2,
    )
    out_chunked = w_convert.convert(chunked, src_dict, w_convert.DictSink())
    self.assertEqual(out_chunked.keys(), out.keys())
    for k, expected in out.items():
      np.testing.assert_array_equal(out_chunked[k], expected)

    # Negative 2-axis unstack axes (`(-3, -2)` on 4D -> original axes 1 and 2).
    neg_src = Layout(
        names=Names.MAXTEXT,
        leaves={"mt.2d": LeafSpec((4, 2, 3, 5), np.dtype(np.float32))},
        rules=(
            LayoutRule(("mt.s0_b0", "mt.s0_b1", "mt.s0_b2"), ("__tmp__:s0",), ({"stack": {"axis": -2}},)),
            LayoutRule(("mt.s1_b0", "mt.s1_b1", "mt.s1_b2"), ("__tmp__:s1",), ({"stack": {"axis": -2}},)),
            LayoutRule(("__tmp__:s0", "__tmp__:s1"), ("mt.2d",), ({"stack": {"axis": -3}},)),
        ),
    )
    neg_rules = [WeightRenaming(f"mt.s{s}_b{b}", f"hf.s{s}_b{b}") for s in range(2) for b in range(3)]
    neg_plan = w_plan.build_plan(neg_rules, neg_src, Layout(names=Names.HF))
    neg_out = w_convert.convert(neg_plan, {"mt.2d": local_arr}, w_convert.DictSink())
    for s in range(2):
      for b in range(3):
        np.testing.assert_array_equal(neg_out[f"hf.s{s}_b{b}"], local_arr[:, s, b, :])

  def test_callable_source_caches_across_groups_and_evicts_at_last_reader(self):
    leaves = {
        "mt.scanned": LeafSpec((2, 3), np.dtype(np.float32)),
        "mt.b": LeafSpec((3,), np.dtype(np.float32)),
    }
    src = Layout(
        names=Names.MAXTEXT,
        leaves=leaves,
        rules=(LayoutRule(("mt.l0", "mt.l1"), ("mt.scanned",), ({"stack": {"axis": 0}},)),),
    )
    rules = [
        WeightRenaming("mt.l0", "hf.l0"),
        WeightRenaming("mt.l1", "hf.l1"),
        WeightRenaming("mt.b", "hf.b"),
    ]
    plan = w_plan.build_plan(rules, src, Layout(names=Names.HF), layers_per_chunk=1)
    # Chunked scanned source occupies groups 0 and 1 (last_reader == 1), followed by `mt.b` at group 2.
    self.assertEqual(len(plan.groups), 3)
    self.assertEqual(plan.last_reader["mt.scanned"], 1)
    self.assertEqual(plan.last_reader["mt.b"], 2)

    fetches: list[str] = []
    scanned_ref: list[weakref.ref[np.ndarray]] = []

    def source_fn(key: str) -> np.ndarray:
      fetches.append(key)
      if key == "mt.scanned":
        arr = np.arange(6, dtype=np.float32).reshape(2, 3).view(_TrackableArray)
        scanned_ref.append(weakref.ref(arr))
        return arr
      return np.array([10.0, 20.0, 30.0], dtype=np.float32)

    alive_during_write: list[bool] = []

    class _ObservingSink(w_convert.DictSink):

      def write(self, group: w_plan.PlanGroup, tensors) -> None:
        alive_during_write.append(bool(scanned_ref) and scanned_ref[0]() is not None)
        super().write(group, tensors)

    out = w_convert.convert(plan, source_fn, _ObservingSink())
    self.assertEqual(fetches, ["mt.scanned", "mt.b"])
    self.assertEqual(alive_during_write, [True, True, False])
    np.testing.assert_array_equal(out["hf.l0"], np.array([0.0, 1.0, 2.0], dtype=np.float32))
    np.testing.assert_array_equal(out["hf.l1"], np.array([3.0, 4.0, 5.0], dtype=np.float32))
    np.testing.assert_array_equal(out["hf.b"], np.array([10.0, 20.0, 30.0], dtype=np.float32))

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
        tied_keys=(("mt.scanned.wi_0", "mt.tie_a"), ("mt.tie_a", "mt.tie_b")),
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
    # Chained ties resolve through every hop to the produced target.
    for tied in ("mt.tie_a", "mt.tie_b"):
      np.testing.assert_array_equal(thunks[tied][0](), eager["mt.scanned.wi_0"])

  def test_scanned_target_host_shares_cache_and_streams_single_use_slices(self):
    src = Layout(
        names=Names.HF,
        leaves={f"hf.l{i}.w": LeafSpec((2, 3), np.dtype(np.float32)) for i in range(2)},
    )
    dst = Layout(
        names=Names.MAXTEXT,
        rules=(
            LayoutRule(("mt.l0.w", "mt.l1.w"), ("mt.scanned.w",), ({"stack": {"axis": 0}},)),
            LayoutRule(("mt.l0_tie.w",), ("mt.l0_tie.w",), ({"transpose": {"axes": [1, 0]}},)),
        ),
    )
    rules = [
        WeightRenaming("mt.l0.w", "hf.l0.w"),
        WeightRenaming("mt.l1.w", "hf.l1.w"),
        Tie(Names.MAXTEXT, "mt.l0_tie.w", "mt.l0.w"),
    ]
    plan = w_plan.build_plan(rules, src, dst)
    self.assertEqual([g.mode for g in plan.groups], ["scanned_target_host", "unscanned"])
    self.assertEqual(plan.last_reader["hf.l0.w"], 1)
    self.assertEqual(plan.last_reader["hf.l1.w"], 0)

    fetches: list[str] = []
    l1_ref: list[weakref.ref[np.ndarray]] = []
    l1_alive_after_write: list[bool] = []

    def source_fn(key: str) -> np.ndarray:
      fetches.append(key)
      base = np.arange(6, dtype=np.float32).reshape(2, 3)
      if key == "hf.l1.w":
        arr = (base + 10.0).view(_TrackableArray)
        l1_ref.append(weakref.ref(arr))
        return arr
      return base

    class _CheckingSink(w_convert.DictSink):

      def write(self, group: w_plan.PlanGroup, tensors) -> None:
        if group.mode == "scanned_target_host":
          l1_alive_after_write.append(bool(l1_ref) and l1_ref[0]() is not None)
        super().write(group, tensors)

    out = w_convert.convert(plan, source_fn, _CheckingSink())
    self.assertEqual(fetches, ["hf.l0.w", "hf.l1.w"])
    self.assertEqual(l1_alive_after_write, [False])
    base = np.arange(6, dtype=np.float32).reshape(2, 3)
    np.testing.assert_array_equal(out["mt.scanned.w"][0], base)
    np.testing.assert_array_equal(out["mt.scanned.w"][1], base + 10.0)
    np.testing.assert_array_equal(out["mt.l0_tie.w"], base.T)

  def test_upfront_guards_fire_before_sink_open_and_abort_on_errors(self):
    sh = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",))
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
    sharded_synth_plan = w_plan.build_plan(
        [Synthesize(Names.HF, "hf.c", (2,), arr.dtype, 1.0)],
        Layout(names=Names.MAXTEXT),
        Layout(names=Names.HF, leaves={"hf.c": LeafSpec((2,), arr.dtype, sharding=sh)}),
    )
    vmap_plan = w_plan.build_plan(
        [WeightRenaming(f"mt.l{i}.w", f"hf.l{i}.w") for i in range(2)],
        Layout(
            names=Names.MAXTEXT,
            leaves={"mt.scanned.w": LeafSpec((2, 4), arr.dtype, sharding=sh)},
            rules=(LayoutRule(("mt.l0.w", "mt.l1.w"), ("mt.scanned.w",), ({"stack": {"axis": 0}},)),),
        ),
        Layout(names=Names.HF),
    )

    with self.assertRaisesRegex(TypeError, "write"):
      w_convert.convert(simple_plan, {"mt.w": arr}, object())  # type: ignore[arg-type]

    for kwargs, pattern in (({"mesh": mesh}, "mesh"), ({"release_source_buffers": True}, "release_source_buffers")):
      sink = _FailingEagerSink("none")
      with self.assertRaisesRegex(NotImplementedError, pattern):
        w_convert.convert(simple_plan, {"mt.w": arr}, sink, **kwargs)
      self.assertEqual((sink.open_calls, sink.abort_calls), (0, 0))

    vmap_sink = _FailingEagerSink("none")
    with self.assertRaisesRegex(NotImplementedError, "scanned_source_vmap"):
      w_convert.convert(vmap_plan, {"mt.scanned.w": arr}, vmap_sink)
    self.assertEqual((vmap_sink.open_calls, vmap_sink.abort_calls), (0, 0))

    for plan, src in (
        (sharded_dst_plan, {"mt.w": arr}),
        (sharded_dst_plan, {"mt.w": jax.numpy.asarray(arr)}),
        (sharded_dst_plan, lambda _k: arr),
        (sharded_synth_plan, {}),
    ):
      eager_sink = _FailingEagerSink("none")
      with self.assertRaisesRegex(ValueError, "LeafSpec.sharding"):
        w_convert.convert(plan, src, eager_sink)
      self.assertEqual((eager_sink.open_calls, eager_sink.abort_calls), (0, 0))

    lazy_sink = _RecordingLazySink()
    with self.assertRaisesRegex(TypeError, "write"):
      w_convert.convert(simple_plan, {"mt.w": arr}, lazy_sink)  # type: ignore[arg-type]
    eager_sink = _FailingEagerSink("none")
    with self.assertRaisesRegex(TypeError, "write_lazy"):
      w_convert.convert_lazy(simple_plan, {"mt.w": arr}, eager_sink)  # type: ignore[arg-type]
    self.assertEqual((eager_sink.open_calls, eager_sink.abort_calls), (0, 0))
    with self.assertRaisesRegex(ValueError, "scanned_source_vmap"):
      w_convert.convert_lazy(vmap_plan, {"mt.scanned.w": arr}, lazy_sink)
    with self.assertRaisesRegex(ValueError, "LeafSpec.sharding"):
      w_convert.convert_lazy(sharded_dst_plan, {"mt.w": arr}, lazy_sink)
    self.assertEqual((lazy_sink.open_calls, lazy_sink.abort_calls), (0, 0))

    for stage in ("open", "write", "close"):
      failing_lazy = _RecordingLazySink(fail_on=stage)
      with self.assertRaisesRegex(RuntimeError, f"boom {stage}"):
        w_convert.convert_lazy(simple_plan, {"mt.w": arr}, failing_lazy)
      self.assertEqual(failing_lazy.abort_calls, 1)

    for stage in ("open", "write", "close"):
      s = _FailingEagerSink(stage)
      with self.assertRaisesRegex(RuntimeError, f"{stage} failed"):
        w_convert.convert(simple_plan, {"mt.w": arr}, s)
      self.assertEqual(s.abort_calls, 1)

    s_abort_fail = _FailingEagerSink("write", fail_abort=True)
    with self.assertRaisesRegex(RuntimeError, "write failed"):
      w_convert.convert(simple_plan, {"mt.w": arr}, s_abort_fail)
    self.assertEqual(s_abort_fail.abort_calls, 1)


if __name__ == "__main__":
  unittest.main()
