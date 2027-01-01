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

"""Unit tests for eager, lazy, and manifest weight conversion (`maxtext.weights.convert`)."""

from __future__ import annotations

import importlib
import json
import types
import unittest
from unittest import mock
import weakref

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from maxtext import weights
from maxtext.weights import ops
from maxtext.weights import plan as w_plan
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import Layout, LayoutRule, LeafSpec, Names, ScanInfo
from maxtext.weights.rules import Concat, ModelSpec, Split, Synthesize, Tie, Transpose, WeightConverter, WeightRenaming

# `maxtext.weights` re-exports the `convert` function, shadowing the `convert` submodule attribute.
w_convert = importlib.import_module(".convert", weights.__name__)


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

  def test_src_dtype_policy_precast_feeds_two_readers_of_one_source(self):
    w = np.arange(12, dtype=np.float32).reshape(4, 3)
    f16 = np.dtype(np.float16)
    tmp = "__tmp__:doubled"
    src = Layout(names=Names.MAXTEXT, leaves={"w": LeafSpec((4, 3), w.dtype)}, dtype_policy=lambda _s, _d, _c: f16)
    dst = Layout(
        names=Names.MAXTEXT,
        rules=(
            LayoutRule(("w",), (tmp,), ({"scale": {"factor": 2.0}},)),
            LayoutRule(("w", tmp), ("y",), ({"concat": {"axis": 0, "sizes": [4, 4]}},)),
        ),
    )
    out = w_convert.convert(w_plan.build_plan([], src, dst), {"w": w}, w_convert.DictSink())
    self.assertEqual(out["y"].dtype, f16)
    np.testing.assert_array_equal(out["y"], np.concatenate([w, 2 * w], axis=0).astype(f16))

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

    # mesh and release_source_buffers are accepted on host plans, where they have nothing to act on.
    for kwargs in ({"mesh": mesh}, {"release_source_buffers": True}):
      out = w_convert.convert(simple_plan, {"mt.w": arr}, w_convert.DictSink(), **kwargs)
      np.testing.assert_array_equal(out["hf.w"], arr)

    # A sharded target needs a device source: mapping and Synthesize cases fail before open().
    for plan, src in ((sharded_dst_plan, {"mt.w": arr}), (sharded_synth_plan, {})):
      eager_sink = _FailingEagerSink("none")
      with self.assertRaisesRegex(ValueError, "LeafSpec.sharding"):
        w_convert.convert(plan, src, eager_sink)
      self.assertEqual((eager_sink.open_calls, eager_sink.abort_calls), (0, 0))
    # A callable source is only known to be host NumPy once read, so it fails after open() and aborts.
    callable_sink = _FailingEagerSink("none")
    with self.assertRaisesRegex(ValueError, "LeafSpec.sharding"):
      w_convert.convert(sharded_dst_plan, lambda _k: arr, callable_sink)
    self.assertEqual((callable_sink.open_calls, callable_sink.abort_calls), (1, 1))
    dev = jax.numpy.asarray(arr)
    np.testing.assert_array_equal(
        np.asarray(w_convert.convert(sharded_dst_plan, {"mt.w": dev}, w_convert.DictSink())["hf.w"]), arr
    )

    # A rule sharding only binds under mesh: the plan converts on host without mesh and needs a device source with it.
    rule_plan = w_plan.build_plan(
        [WeightRenaming("mt.w", "hf.w")],
        Layout(names=Names.MAXTEXT, leaves={"mt.w": LeafSpec((2, 4), arr.dtype)}),
        Layout(names=Names.HF, rules=(LayoutRule(("hf.w",), ("v.w",), (), sharding=("x", None)),)),
    )
    np.testing.assert_array_equal(w_convert.convert(rule_plan, {"mt.w": arr}, w_convert.DictSink())["v.w"], arr)
    for src, open_abort_calls in (({"mt.w": arr}, (0, 0)), (lambda _k: arr, (1, 1))):
      rule_sink = _FailingEagerSink("none")
      with self.assertRaisesRegex(ValueError, "rule sharding"):
        w_convert.convert(rule_plan, src, rule_sink, mesh=mesh)
      self.assertEqual((rule_sink.open_calls, rule_sink.abort_calls), open_abort_calls)

    # A scanned_source_vmap group only runs on device, so a NumPy source is rejected the same two ways.
    for src, open_abort_calls in (({"mt.scanned.w": arr}, (0, 0)), (lambda _k: arr, (1, 1))):
      vmap_sink = _FailingEagerSink("none")
      with self.assertRaisesRegex(ValueError, "needs jax.Array sources"):
        w_convert.convert(vmap_plan, src, vmap_sink)
      self.assertEqual((vmap_sink.open_calls, vmap_sink.abort_calls), open_abort_calls)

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


class DeviceJaxShardingAndReleaseTest(unittest.TestCase):
  """Tests Slice 5: identity bypass, 1D/2D vmap, Auto/Explicit bulk align, process_allgather, buffer release."""

  def _mesh(self, axis_type: jax.sharding.AxisType) -> jax.sharding.Mesh:
    devs = jax.devices()
    n = len(devs)
    shape = (2, n // 2) if n >= 2 else (1, 1)
    return jax.sharding.Mesh(
        np.array(devs[: shape[0] * shape[1]]).reshape(shape), ("fsdp", "tp"), axis_types=(axis_type, axis_type)
    )

  def test_zero_op_identity_bypass_and_zero_recompilation_on_repeat(self):
    mesh = self._mesh(jax.sharding.AxisType.Auto)
    sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "tp"))
    x = jax.device_put(jnp.arange(16, dtype=jnp.float32).reshape(4, 4), sh)
    y = jax.device_put(jnp.arange(16, dtype=jnp.float32).reshape(4, 4), sh)
    leaves = {"mt.id": LeafSpec(x.shape, np.dtype(x.dtype), sh), "mt.tr": LeafSpec(y.shape, np.dtype(y.dtype), sh)}
    plan = w_plan.build_plan(
        [WeightRenaming("mt.id", "hf.id"), WeightConverter("mt.tr", "hf.tr", [Transpose((1, 0))])],
        Layout(names=Names.MAXTEXT, leaves=leaves),
        Layout(names=Names.HF),
    )

    w_convert._JIT_CACHE.clear()  # pylint: disable=protected-access
    orig_jit = jax.jit
    trace_count = 0

    def counting_jit(fn, **kw):
      nonlocal trace_count
      trace_count += 1
      return orig_jit(fn, **kw)

    with mock.patch.object(jax, "jit", side_effect=counting_jit):
      out1 = w_convert.convert(plan, {"mt.id": x, "mt.tr": y}, w_convert.DictSink())
      out2 = w_convert.convert(plan, {"mt.id": x, "mt.tr": y}, w_convert.DictSink())
    # Hard D14 invariant: identity group skips jax.jit and preserves exact object identity.
    self.assertIs(out1["hf.id"], x)
    self.assertIs(out2["hf.id"], x)
    self.assertEqual(trace_count, 1)
    np.testing.assert_array_equal(np.asarray(out1["hf.tr"]), np.asarray(y).T)

  def test_scanned_vmap_and_bulk_pre_unstack_on_auto_and_explicit_meshes(self):
    for axis_type in (jax.sharding.AxisType.Auto, jax.sharding.AxisType.Explicit):
      mesh = self._mesh(axis_type)
      src_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, None, "tp"))
      aligned_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("tp", "fsdp"))
      scan = ScanInfo(num_layers=8, cycle=4, scan_axis=1)
      raw_local = np.arange(8 * 2 * 3 * 8, dtype=np.float32).reshape(8, 2, 3, 8)
      local_dev = jax.device_put(jnp.asarray(raw_local), src_sh)
      leaves = {"params-decoder-layers-local_layers-w": LeafSpec(local_dev.shape, np.dtype(local_dev.dtype), src_sh)}
      dst_leaves = {
          f"hf.l{i}.w": LeafSpec((8, 8), np.dtype(np.float32), aligned_sh) for i in range(8) if (i + 1) % 4 != 0
      }
      rules = [WeightRenaming(f"params-decoder-layers_{i}-w", f"hf.l{i}.w") for i in range(8) if (i + 1) % 4 != 0]
      plan = w_plan.build_plan(
          rules,
          Layout(names=Names.MAXTEXT, leaves=leaves, rules=scan.layout_rules(leaves)),
          Layout(names=Names.HF, leaves=dst_leaves),
      )
      out = w_convert.convert(plan, {"params-decoder-layers-local_layers-w": local_dev}, w_convert.DictSink())
      self.assertEqual(len(out), 6)
      np.testing.assert_array_equal(np.asarray(out["hf.l0.w"]), raw_local[:, 0, 0, :])
      np.testing.assert_array_equal(np.asarray(out["hf.l4.w"]), raw_local[:, 1, 0, :])
      np.testing.assert_array_equal(np.asarray(out["hf.l5.w"]), raw_local[:, 1, 1, :])
      self.assertEqual(out["hf.l0.w"].sharding, aligned_sh)

  def test_mesh_per_target_sharding_indivisible_guard_and_uc2_process_allgather(self):
    mesh = self._mesh(jax.sharding.AxisType.Auto)
    tp_sz = mesh.shape["tp"]
    sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "tp"))
    x = jax.device_put(jnp.arange(4 * 8, dtype=jnp.float32).reshape(4, 8), sh)
    plan_ok = w_plan.build_plan(
        [WeightRenaming("mt.w", "hf.w")],
        Layout(names=Names.MAXTEXT, leaves={"mt.w": LeafSpec(x.shape, np.dtype(x.dtype), sh)}),
        Layout(
            names=Names.HF,
            rules=(LayoutRule(("hf.w",), ("vllm.w",), ({"transpose": {"axes": [1, 0]}},), sharding=("tp", "fsdp")),),
        ),
    )
    out = w_convert.convert(plan_ok, {"mt.w": x}, w_convert.DictSink(), mesh=mesh)
    self.assertEqual(out["vllm.w"].sharding, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("tp", "fsdp")))

    if tp_sz > 1:
      bad_x = jax.device_put(
          jnp.ones((3, 4), dtype=jnp.float32), jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None))
      )
      plan_bad = w_plan.build_plan(
          [WeightRenaming("mt.w", "hf.w")],
          Layout(names=Names.MAXTEXT, leaves={"mt.w": LeafSpec(bad_x.shape, np.dtype(bad_x.dtype), bad_x.sharding)}),
          Layout(names=Names.HF, rules=(LayoutRule(("hf.w",), ("vllm.w",), (), sharding=("tp", None)),)),
      )
      sink = _FailingEagerSink("none")
      with self.assertRaises(PlanError) as ctx:
        w_convert.convert(plan_bad, {"mt.w": bad_x}, sink, mesh=mesh)
      self.assertEqual(ctx.exception.kind, "sharding_indivisible")
      self.assertEqual(sink.open_calls, 0)

    # Sharded UC 2 2D-expert export runs via scanned_source_host + process_allgather -> host np.ndarray.
    scan = ScanInfo(num_layers=2, cycle=1, scan_axis=1)
    raw_e = np.arange(3 * 2 * 4 * 8, dtype=np.float32).reshape(3, 2, 4, 8)
    e_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, "fsdp", "tp"))
    e_dev = jax.device_put(jnp.asarray(raw_e), e_sh)
    e_leaves = {"params-decoder-layers-mlp-wi": LeafSpec(e_dev.shape, np.dtype(e_dev.dtype), e_sh)}
    e_fam = [
        WeightRenaming(f"params-decoder-layers_{i}-mlp-wi", f"model.layers.{i}.mlp.experts.gate_proj.weight")
        for i in range(2)
    ]
    e_src = Layout(names=Names.MAXTEXT, leaves=e_leaves, rules=scan.layout_rules(e_leaves), expert_axis_grouped=True)
    e_plan = w_plan.build_plan(e_fam, e_src, Layout(names=Names.HF, leaves=None, expert_axis_grouped=False))
    e_out = w_convert.convert(e_plan, {"params-decoder-layers-mlp-wi": e_dev}, w_convert.DictSink())
    self.assertEqual(len(e_out), 6)
    self.assertIsInstance(e_out["model.layers.1.mlp.experts.2.gate_proj.weight"], np.ndarray)
    np.testing.assert_array_equal(e_out["model.layers.1.mlp.experts.2.gate_proj.weight"], raw_e[2, 1])

    # A dst_rule sharding entry keeps 2D-expert targets on device with the requested per-target sharding.
    dev_dst = Layout(
        names=Names.HF,
        expert_axis_grouped=False,
        rules=tuple(
            LayoutRule((f"model.layers.{i}.mlp.experts.{e}.gate_proj.weight",), (f"v.l{i}.e{e}",), (), ("fsdp", "tp"))
            for i in range(2)
            for e in range(3)
        ),
    )
    d_plan = w_plan.build_plan(e_fam, e_src, dev_dst)
    d_out = w_convert.convert(d_plan, {"params-decoder-layers-mlp-wi": e_dev}, w_convert.DictSink(), mesh=mesh)
    self.assertEqual(len(d_out), 6)
    self.assertEqual(
        d_out["v.l1.e2"].sharding, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "tp"))
    )
    np.testing.assert_array_equal(np.asarray(d_out["v.l1.e2"]), raw_e[2, 1])
    np.testing.assert_array_equal(np.asarray(d_out["v.l0.e1"]), raw_e[1, 0])

  def test_mixed_and_explicit_meshes_reshard_targets_concat_inputs_and_sharded_scan_axes(self):
    if len(jax.devices()) < 4:
      self.skipTest("needs 4 devices")
    grid = np.array(jax.devices()[:4]).reshape(2, 2)
    explicit, auto = jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto
    pspec, named = jax.sharding.PartitionSpec, jax.sharding.NamedSharding

    # Mixed mesh: the target spec names one Explicit axis (fsdp) and one Auto axis (tp).
    mixed = jax.sharding.Mesh(grid, ("fsdp", "tp"), axis_types=(explicit, auto))
    x = jax.device_put(jnp.arange(32, dtype=jnp.float32).reshape(4, 8), named(mixed, pspec("fsdp", "tp")))
    rule = LayoutRule(("hf.w",), ("vllm.w",), ({"transpose": {"axes": [1, 0]}},), sharding=("tp", "fsdp"))
    plan = w_plan.build_plan(
        [WeightRenaming("mt.w", "hf.w")],
        Layout(names=Names.MAXTEXT, leaves={"mt.w": LeafSpec(x.shape, np.dtype(x.dtype), x.sharding)}),
        Layout(names=Names.HF, rules=(rule,)),
    )
    out = w_convert.convert(plan, {"mt.w": x}, w_convert.DictSink(), mesh=mixed)
    self.assertEqual(out["vllm.w"].sharding.spec, pspec("tp", "fsdp"))
    np.testing.assert_array_equal(np.asarray(out["vllm.w"]), np.arange(32, dtype=np.float32).reshape(4, 8).T)

    # All-Explicit mesh: concat inputs that arrive with different shardings.
    full = jax.sharding.Mesh(grid, ("fsdp", "tp"), axis_types=(explicit, explicit))
    raw_a, raw_b = np.arange(32, dtype=np.float32).reshape(4, 8), -np.arange(32, dtype=np.float32).reshape(4, 8)
    a = jax.device_put(jnp.asarray(raw_a), named(full, pspec(None, "tp")))
    b = jax.device_put(jnp.asarray(raw_b), named(full, pspec(None, None)))
    plan = w_plan.build_plan(
        [WeightConverter(("mt.a", "mt.b"), "hf.ab", [Concat(0, (4, 4))])],
        Layout(
            names=Names.MAXTEXT,
            leaves={k: LeafSpec(v.shape, np.dtype(v.dtype), v.sharding) for k, v in (("mt.a", a), ("mt.b", b))},
        ),
        Layout(names=Names.HF),
    )
    out = w_convert.convert(plan, {"mt.a": a, "mt.b": b}, w_convert.DictSink())
    np.testing.assert_array_equal(np.asarray(out["hf.ab"]), np.concatenate([raw_a, raw_b], axis=0))

    # All-Explicit mesh: the scan axis itself is sharded, with and without a per-layer op.
    raw = np.arange(4 * 4 * 8, dtype=np.float32).reshape(4, 4, 8)
    stacked = jax.device_put(jnp.asarray(raw), named(full, pspec("fsdp", None, "tp")))
    leaves = {"params-decoder-layers-w": LeafSpec(stacked.shape, np.dtype(stacked.dtype), stacked.sharding)}
    src = Layout(
        names=Names.MAXTEXT, leaves=leaves, rules=ScanInfo(num_layers=4, cycle=1, scan_axis=0).layout_rules(leaves)
    )
    cases = (
        ([WeightRenaming(f"params-decoder-layers_{i}-w", f"hf.l{i}.w") for i in range(4)], raw),
        (
            [WeightConverter(f"params-decoder-layers_{i}-w", f"hf.l{i}.w", [Transpose((1, 0))]) for i in range(4)],
            raw.transpose(0, 2, 1),
        ),
    )
    for fam, expected in cases:
      plan = w_plan.build_plan(fam, src, Layout(names=Names.HF))
      self.assertEqual([g.mode for g in plan.groups], ["scanned_source_vmap"])
      out = w_convert.convert(plan, {"params-decoder-layers-w": stacked}, w_convert.DictSink())
      for i in range(4):
        np.testing.assert_array_equal(np.asarray(out[f"hf.l{i}.w"]), expected[i])

    # All-Explicit mesh: a uniform rule sharding bound by mesh moves in one collective, not one per layer.
    dst = Layout(
        names=Names.HF,
        rules=tuple(LayoutRule((f"hf.l{i}.w",), (f"v.l{i}.w",), (), sharding=("tp", "fsdp")) for i in range(4)),
    )
    plan = w_plan.build_plan(cases[0][0], src, dst)
    w_convert._JIT_CACHE.clear()  # pylint: disable=protected-access
    out = w_convert.convert(plan, {"params-decoder-layers-w": stacked}, w_convert.DictSink(), mesh=full)
    self.assertEqual(len(w_convert._JIT_CACHE), 1)  # pylint: disable=protected-access
    compiled = next(iter(w_convert._JIT_CACHE.values()))  # pylint: disable=protected-access
    self.assertEqual(compiled.lower(stacked).compile().as_text().count("collective-permute("), 1)
    self.assertEqual(out["v.l3.w"].sharding.spec, pspec("tp", "fsdp"))
    np.testing.assert_array_equal(np.asarray(out["v.l3.w"]), raw[3])

    # All-Explicit mesh: the 2D-expert host export slices a source whose expert and scan axes are both sharded.
    raw_e = np.arange(4 * 2 * 4 * 8, dtype=np.float32).reshape(4, 2, 4, 8)
    e_dev = jax.device_put(jnp.asarray(raw_e), named(full, pspec("fsdp", "tp", None, None)))
    e_leaves = {"params-decoder-layers-mlp-wi": LeafSpec(e_dev.shape, np.dtype(e_dev.dtype), e_dev.sharding)}
    e_rules = ScanInfo(num_layers=2, cycle=1, scan_axis=1).layout_rules(e_leaves)
    e_fam = [
        WeightRenaming(f"params-decoder-layers_{i}-mlp-wi", f"model.layers.{i}.mlp.experts.gate_proj.weight")
        for i in range(2)
    ]
    e_src = Layout(names=Names.MAXTEXT, leaves=e_leaves, rules=e_rules, expert_axis_grouped=True)
    plan = w_plan.build_plan(e_fam, e_src, Layout(names=Names.HF, expert_axis_grouped=False))
    self.assertEqual([g.mode for g in plan.groups], ["scanned_source_host"])
    out = w_convert.convert(plan, {"params-decoder-layers-mlp-wi": e_dev}, w_convert.DictSink())
    self.assertEqual(len(out), 8)
    for layer, expert in ((0, 0), (0, 3), (1, 2)):
      np.testing.assert_array_equal(
          out[f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"], raw_e[expert, layer]
      )

    # All-Explicit mesh: the device path splits the same sharded expert axis into per-expert targets.
    e_dst = Layout(
        names=Names.HF,
        expert_axis_grouped=False,
        rules=tuple(
            LayoutRule((f"model.layers.{i}.mlp.experts.{e}.gate_proj.weight",), (f"v.l{i}.e{e}",), (), ("fsdp", "tp"))
            for i in range(2)
            for e in range(4)
        ),
    )
    plan = w_plan.build_plan(e_fam, e_src, e_dst)
    self.assertEqual([g.mode for g in plan.groups], ["scanned_source_vmap"])
    out = w_convert.convert(plan, {"params-decoder-layers-mlp-wi": e_dev}, w_convert.DictSink(), mesh=full)
    self.assertEqual(len(out), 8)
    self.assertEqual(out["v.l1.e2"].sharding.spec, pspec("fsdp", "tp"))
    for layer, expert in ((0, 0), (0, 3), (1, 2)):
      np.testing.assert_array_equal(np.asarray(out[f"v.l{layer}.e{expert}"]), raw_e[expert, layer])

  def test_release_source_buffers_physical_and_pathways_alias_protection(self):
    mesh = self._mesh(jax.sharding.AxisType.Auto)
    sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "tp"))
    src_id = jax.device_put(jnp.ones((4, 4), dtype=jnp.float32), sh)
    src_tr = jax.device_put(jnp.arange(16, dtype=jnp.float32).reshape(4, 4), sh)
    leaves = {"mt.id": LeafSpec((4, 4), np.dtype(np.float32), sh), "mt.tr": LeafSpec((4, 4), np.dtype(np.float32), sh)}
    plan = w_plan.build_plan(
        [WeightRenaming("mt.id", "hf.id"), WeightConverter("mt.tr", "hf.tr", [Transpose((1, 0))])],
        Layout(names=Names.MAXTEXT, leaves=leaves),
        Layout(names=Names.HF),
    )
    out = w_convert.convert(plan, {"mt.id": src_id, "mt.tr": src_tr}, w_convert.DictSink(), release_source_buffers=True)
    # Aliased identity source must survive; non-aliased transposed source must be deleted.
    self.assertFalse(src_id.is_deleted())
    self.assertTrue(src_tr.is_deleted())
    np.testing.assert_array_equal(np.asarray(out["hf.id"]), np.ones((4, 4), dtype=np.float32))

    # Pathways fallback (unsafe_buffer_pointer unavailable): sharding-equivalent output protects source.
    src_pw = jax.device_put(jnp.ones((4, 4), dtype=jnp.float32), sh)
    plan_pw = w_plan.build_plan(
        [WeightConverter("mt.w", "hf.w", [Transpose((1, 0))])],
        Layout(names=Names.MAXTEXT, leaves={"mt.w": LeafSpec((4, 4), np.dtype(np.float32), sh)}),
        Layout(names=Names.HF, leaves={"hf.w": LeafSpec((4, 4), np.dtype(np.float32), sh)}),
    )
    with mock.patch.object(w_convert, "_buffer_ptrs", return_value=None):
      w_convert.convert(plan_pw, {"mt.w": src_pw}, w_convert.DictSink(), release_source_buffers=True)
    self.assertFalse(src_pw.is_deleted())

    # Pathways fallback: an identity output protects its own source, not other sources of the same shape.
    names = ("mt.id", "mt.a", "mt.b")
    srcs = {k: jax.device_put(jnp.ones((4, 8), dtype=jnp.float32), sh) for k in names}
    plan_rep = w_plan.build_plan(
        [WeightRenaming("mt.id", "hf.id")]
        + [WeightConverter(f"mt.{k}", f"hf.{k}", [Transpose((1, 0))]) for k in ("a", "b")],
        Layout(names=Names.MAXTEXT, leaves={k: LeafSpec((4, 8), np.dtype(np.float32), sh) for k in names}),
        Layout(names=Names.HF),
    )
    with mock.patch.object(w_convert, "_buffer_ptrs", return_value=None):
      w_convert.convert(plan_rep, dict(srcs), w_convert.DictSink(), release_source_buffers=True)
    self.assertEqual([srcs[k].is_deleted() for k in names], [False, True, True])

    # One array under two source keys is released only after the second key has been converted.
    shared = jax.device_put(jnp.arange(32, dtype=jnp.float32).reshape(4, 8), sh)
    plan_shared = w_plan.build_plan(
        [WeightConverter(f"mt.{k}", f"hf.{k}", [Transpose((1, 0))]) for k in ("a", "b")],
        Layout(names=Names.MAXTEXT, leaves={f"mt.{k}": LeafSpec((4, 8), np.dtype(np.float32), sh) for k in ("a", "b")}),
        Layout(names=Names.HF),
    )
    out = w_convert.convert(
        plan_shared, {"mt.a": shared, "mt.b": shared}, w_convert.DictSink(), release_source_buffers=True
    )
    for k in ("a", "b"):
      np.testing.assert_array_equal(np.asarray(out[f"hf.{k}"]), np.arange(32, dtype=np.float32).reshape(4, 8).T)
    self.assertTrue(shared.is_deleted())


class ManifestExecutorsAndExportsTest(unittest.TestCase):
  """Tests execute_manifest, to_hf[_impl], from_hf[_impl], Qwen3.5 round-trips, and Agreement."""

  def test_strict_str_wrappers_outer_jit_default_float_dtype_and_tmp_rejection(self):
    manifest = {
        "schema_version": ops.SCHEMA_VERSION,
        "default_float_dtype": "bf16",
        "tied_keys": [["hf.a", "hf.a_tied"]],
        "dropped_keys": ["mt.drop"],
        "rules": [
            {"source_keys": ["mt.a"], "target_keys": ["hf.a"], "ops": [{"transpose": {"axes": [1, 0]}}]},
            {
                "source_keys": ["mt.b"],
                "target_keys": ["hf.b"],
                "ops": [{"cast": {"src_dtype": "fp32", "dst_dtype": "fp16"}}],
            },
        ],
    }
    w = {
        "mt.a": jnp.arange(6, dtype=jnp.float32).reshape(2, 3),
        "mt.b": jnp.ones((2,), dtype=jnp.float32),
        "mt.pass_f": jnp.ones((2,), dtype=jnp.float32),
        "mt.pass_i": jnp.array([1, 2], dtype=jnp.int32),
        "mt.pass_bool": jnp.array([True, False], dtype=jnp.bool_),
        "mt.drop": jnp.zeros((2,), dtype=jnp.float32),
        "hf.a_tied": jnp.zeros((3, 2), dtype=jnp.float32),
    }
    with self.assertRaises(TypeError):
      weights.to_hf(manifest, w)  # type: ignore[arg-type]
    with self.assertRaises(TypeError):
      weights.from_hf(manifest, w)  # type: ignore[arg-type]

    # Reject __tmp__:* keys in src_weights.
    with self.assertRaises(PlanError) as ctx:
      weights.execute_manifest(manifest, {**w, f"{ops.TMP_KEY_PREFIX}bad": jnp.ones((1,))})
    self.assertEqual(ctx.exception.kind, "invalid_rule")

    # Outer-jitted from_hf_impl & to_hf_impl + strict-str wrappers.
    out_from = jax.jit(lambda x: weights.from_hf_impl(manifest, x))(w)
    self.assertEqual(set(out_from), {"hf.a", "hf.a_tied", "hf.b", "mt.pass_f", "mt.pass_i", "mt.pass_bool"})
    self.assertEqual(out_from["hf.a"].dtype, jnp.bfloat16)
    self.assertEqual(out_from["hf.b"].dtype, jnp.float16)
    self.assertEqual(out_from["mt.pass_f"].dtype, jnp.bfloat16)
    self.assertEqual(out_from["mt.pass_i"].dtype, jnp.int32)
    self.assertEqual(out_from["mt.pass_bool"].dtype, jnp.bool_)
    np.testing.assert_array_equal(np.asarray(out_from["hf.a_tied"]), np.asarray(out_from["hf.a"]))

    out_to = jax.jit(lambda x: weights.to_hf_impl(manifest, x))(w)
    self.assertNotIn("hf.a_tied", out_to)
    out_str = weights.to_hf(json.dumps(manifest), w)
    self.assertEqual(set(out_str), set(out_to))
    out_from_str = weights.from_hf(json.dumps(manifest), w)
    self.assertEqual(set(out_from_str), set(out_from))

    # Host NumPy path supports int64/float64 natively.
    np_out = weights.execute_manifest(
        {"schema_version": ops.SCHEMA_VERSION, "rules": []},
        {"i64": np.array([1], dtype=np.int64), "f64": np.array([1.5], dtype=np.float64)},
    )
    self.assertEqual(np_out["i64"].dtype, np.int64)
    self.assertEqual(np_out["f64"].dtype, np.float64)

  def test_manifest_mesh_sharding_on_auto_and_explicit_meshes(self):
    if len(jax.devices()) < 4:
      self.skipTest("needs 4 devices")
    grid = np.array(jax.devices()[:4]).reshape(2, 2)
    pspec, named = jax.sharding.PartitionSpec, jax.sharding.NamedSharding
    raw_a = np.arange(32, dtype=np.float32).reshape(4, 8)
    raw_b = -np.arange(32, dtype=np.float32).reshape(4, 8)
    manifest = {
        "schema_version": ops.SCHEMA_VERSION,
        "rules": [
            {
                "source_keys": ["hf.a", "hf.b"],
                "target_keys": ["v.ab"],
                "ops": [{"concat": {"axis": 0, "sizes": [4, 4]}}, {"transpose": {"axes": [1, 0]}}],
                "sharding": ["tp", "fsdp"],
            }
        ],
    }
    for axis_types in (
        (jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
        (jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
        (jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto),
    ):
      with self.subTest(axis_types=axis_types):
        mesh = jax.sharding.Mesh(grid, ("fsdp", "tp"), axis_types=axis_types)
        a = jax.device_put(jnp.asarray(raw_a), named(mesh, pspec(None, "tp")))
        b = jax.device_put(jnp.asarray(raw_b), named(mesh, pspec(None, None)))
        out = jax.jit(lambda x, m=mesh: weights.from_hf_impl(manifest, x, mesh=m))({"hf.a": a, "hf.b": b})
        self.assertEqual(out["v.ab"].sharding.spec, pspec("tp", "fsdp"))
        np.testing.assert_array_equal(np.asarray(out["v.ab"]), np.concatenate([raw_a, raw_b], axis=0).T)
        # Eager execution (outside jit) must also preserve Explicit and Auto axes on mixed meshes.
        eager_out = weights.from_hf(json.dumps(manifest), {"hf.a": a, "hf.b": b}, mesh=mesh)
        self.assertEqual(eager_out["v.ab"].sharding.spec, pspec("tp", "fsdp"))
        np.testing.assert_array_equal(np.asarray(eager_out["v.ab"]), np.concatenate([raw_a, raw_b], axis=0).T)

    # Multi-input rule mixing an Explicit-mesh jax.Array with a host NumPy array must not crash in alignment.
    exp_mesh = jax.sharding.Mesh(
        grid, ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit)
    )
    a_exp = jax.device_put(jnp.asarray(raw_a), named(exp_mesh, pspec(None, "tp")))
    mixed_out = weights.execute_manifest(manifest, {"hf.a": a_exp, "hf.b": raw_b}, mesh=exp_mesh)
    self.assertEqual(mixed_out["v.ab"].sharding.spec, pspec("tp", "fsdp"))
    np.testing.assert_array_equal(np.asarray(mixed_out["v.ab"]), np.concatenate([raw_a, raw_b], axis=0).T)

    # Enforce byte and rule-count bounds matching Layout.from_rule.
    with mock.patch.object(w_convert, "_MAX_MANIFEST_BYTES", 16):
      with self.assertRaises(PlanError) as ctx:
        weights.from_hf(json.dumps(manifest), {"hf.a": raw_a, "hf.b": raw_b})
      self.assertEqual(ctx.exception.kind, "invalid_rule")
    with mock.patch.object(w_convert, "_MAX_MANIFEST_RULES", 0):
      with self.assertRaises(PlanError) as ctx:
        weights.to_hf_impl(manifest, {"hf.a": raw_a, "hf.b": raw_b})
      self.assertEqual(ctx.exception.kind, "invalid_rule")

  def test_default_float_dtype_guard_and_tied_source_must_be_produced(self):
    base = {"schema_version": ops.SCHEMA_VERSION, "default_float_dtype": "bfloat16"}
    fp8 = np.ones((2, 2), dtype=ml_dtypes.float8_e4m3fn)
    transpose = {"source_keys": ["w"], "target_keys": ["v"], "ops": [{"transpose": {"axes": [1, 0]}}]}
    cases = (
        ("fp8_pass_through", [], fp8),
        ("fp8_rule_output", [transpose], fp8),
        ("f64_pass_through", [], np.ones((2,), dtype=np.float64)),
    )
    for name, rules, arr in cases:
      with self.subTest(case=name):
        with self.assertRaises(PlanError) as ctx:
          weights.execute_manifest({**base, "rules": rules}, {"w": arr})
        self.assertEqual(ctx.exception.kind, "dtype_mismatch")
    ok = weights.execute_manifest(
        {**base, "rules": []}, {"i": np.array([1], dtype=np.int8), "f": np.ones((2,), dtype=np.float32)}
    )
    self.assertEqual((ok["i"].dtype, ok["f"].dtype), (np.dtype(np.int8), np.dtype(ml_dtypes.bfloat16)))

    # A tied target whose source is dropped is an error unless the target is dropped too.
    tied = {"schema_version": ops.SCHEMA_VERSION, "tied_keys": [["hf.a", "v.t"]], "rules": []}
    w = {"hf.a": np.ones((2,), dtype=np.float32), "keep": np.zeros((2,), dtype=np.float32)}
    with self.assertRaises(PlanError) as ctx:
      weights.execute_manifest({**tied, "dropped_keys": ["hf.a"]}, w)
    self.assertEqual(ctx.exception.kind, "unfired_rule")
    self.assertEqual(set(weights.execute_manifest({**tied, "dropped_keys": ["hf.a", "v.t"]}, w)), {"keep"})
    self.assertEqual(set(weights.execute_manifest(tied, w)), {"hf.a", "v.t", "keep"})

  def test_transitive_and_partial_rule_dropped_keys_agreement_with_convert(self):
    # Transitive drop across __tmp__:* chain + partial-rule drop agreement with build_plan/convert.
    manifest = {
        "schema_version": ops.SCHEMA_VERSION,
        "dropped_keys": ["hf.drop_all", "hf.s1"],
        "rules": [
            {"source_keys": ["mt.dead"], "target_keys": [f"{ops.TMP_KEY_PREFIX}d"], "ops": []},
            {"source_keys": [f"{ops.TMP_KEY_PREFIX}d"], "target_keys": ["hf.drop_all"], "ops": []},
            {
                "source_keys": ["mt.split"],
                "target_keys": ["hf.s0", "hf.s1"],
                "ops": [{"split": {"axis": 0, "sizes": [2, 2]}}],
            },
        ],
    }
    raw = {"mt.dead": np.ones((2,), dtype=np.float32), "mt.split": np.arange(8, dtype=np.float32).reshape(4, 2)}
    exec_out = weights.execute_manifest(manifest, raw)
    self.assertEqual(set(exec_out), {"hf.s0"})

    src = Layout(names=Names.MAXTEXT, leaves={k: LeafSpec(v.shape, v.dtype) for k, v in raw.items()})
    dst = Layout(names=Names.HF, dropped_keys=("hf.drop_all", "hf.s1"))
    fam_rules = [
        WeightRenaming("mt.dead", "hf.drop_all"),
        WeightConverter("mt.split", ("hf.s0", "hf.s1"), [Split(0, (2, 2))]),
    ]
    plan = w_plan.build_plan(fam_rules, src, dst)
    conv_out = weights.convert(plan, raw, weights.DictSink())
    self.assertEqual(set(conv_out), set(exec_out))
    np.testing.assert_array_equal(conv_out["hf.s0"], exec_out["hf.s0"])

  def test_qwen35_9b_and_35b_src_rule_invert_manifest_roundtrip_and_agreement(self):
    rng = np.random.default_rng(7)
    for model_name, num_experts in (("qwen3.5-9b", 1), ("qwen3.5-35b-a3b", 4)):
      cfg = types.SimpleNamespace(
          model_name=model_name,
          decoder_block="qwen3_5",
          num_decoder_layers=4,
          emb_dim=32,
          num_query_heads=2,
          num_kv_heads=2,
          head_dim=256,
          mlp_dim=64,
          moe_mlp_dim=32,
          vocab_size=64,
          num_experts=num_experts,
          shared_experts=1 if num_experts > 1 else 0,
          logits_via_embedding=False,
          inhomogeneous_layer_cycle_interval=4,
          param_scan_axis=1,
          scan_layers=False,
          weight_dtype="bfloat16",
          weight_block_size=None,
          gdn_num_key_heads=2,
          gdn_num_value_heads=4,
          gdn_key_head_dim=8,
          gdn_value_head_dim=8,
          gdn_conv_kernel_dim=4,
          use_multimodal=False,
      )
      spec = ModelSpec.from_configs(cfg, {"vocab_size": 64})
      fam_rules = weights.rules_for(model_name, spec)
      bf16 = np.dtype(ml_dtypes.bfloat16)
      # Build minimal unscanned weights matching Qwen3.5 family rules.
      src_w: dict[str, np.ndarray] = {
          "params-token_embedder-embedding": rng.normal(size=(64, 32)).astype(bf16),
          "params-decoder-decoder_norm-scale": rng.normal(size=(32,)).astype(bf16),
          "params-decoder-logits_dense-kernel": rng.normal(size=(32, 64)).astype(bf16),
      }
      for i in range(4):
        p = f"params-decoder-layers_{i}"
        src_w[f"{p}-input_layernorm-scale"] = rng.normal(size=(32,)).astype(bf16)
        src_w[f"{p}-post_attention_layernorm-scale"] = rng.normal(size=(32,)).astype(bf16)
        if i == 3:
          src_w[f"{p}-attention-attention-query-kernel"] = rng.normal(size=(32, 2, 512)).astype(bf16)
          src_w[f"{p}-attention-attention-key-kernel"] = rng.normal(size=(32, 2, 256)).astype(bf16)
          src_w[f"{p}-attention-attention-value-kernel"] = rng.normal(size=(32, 2, 256)).astype(bf16)
          src_w[f"{p}-attention-attention-out-kernel"] = rng.normal(size=(512, 32)).astype(bf16)
          src_w[f"{p}-attention-attention-query_norm-scale"] = rng.normal(size=(256,)).astype(bf16)
          src_w[f"{p}-attention-attention-key_norm-scale"] = rng.normal(size=(256,)).astype(bf16)
        else:
          src_w[f"{p}-attention-in_proj_qkvz-kernel"] = rng.normal(size=(32, 96)).astype(bf16)
          src_w[f"{p}-attention-in_proj_ba-kernel"] = rng.normal(size=(32, 8)).astype(bf16)
          src_w[f"{p}-attention-conv1d-kernel"] = rng.normal(size=(4, 1, 64)).astype(bf16)
          src_w[f"{p}-attention-A_log"] = rng.normal(size=(4,)).astype(np.float32)
          src_w[f"{p}-attention-dt_bias"] = rng.normal(size=(4,)).astype(bf16)
          src_w[f"{p}-attention-norm-rms_norm-scale"] = rng.normal(size=(8,)).astype(bf16)
          src_w[f"{p}-attention-out_proj-kernel"] = rng.normal(size=(32, 32)).astype(bf16)
        if num_experts > 1:
          src_w[f"{p}-mlp-routed_experts-gate-kernel"] = rng.normal(size=(32, 4)).astype(bf16)
          src_w[f"{p}-mlp-shared_expert-wi_0-kernel"] = rng.normal(size=(32, 32)).astype(bf16)
          src_w[f"{p}-mlp-shared_expert-wi_1-kernel"] = rng.normal(size=(32, 32)).astype(bf16)
          src_w[f"{p}-mlp-shared_expert-wo-kernel"] = rng.normal(size=(32, 32)).astype(bf16)
          src_w[f"{p}-mlp-shared_expert_gate-kernel"] = rng.normal(size=(32, 1)).astype(bf16)
          src_w[f"{p}-mlp-routed_experts-wi_0"] = rng.normal(size=(4, 32, 32)).astype(bf16)
          src_w[f"{p}-mlp-routed_experts-wi_1"] = rng.normal(size=(4, 32, 32)).astype(bf16)
          src_w[f"{p}-mlp-routed_experts-wo"] = rng.normal(size=(4, 32, 32)).astype(bf16)
        else:
          src_w[f"{p}-mlp-wi_0-kernel"] = rng.normal(size=(32, 64)).astype(bf16)
          src_w[f"{p}-mlp-wi_1-kernel"] = rng.normal(size=(32, 64)).astype(bf16)
          src_w[f"{p}-mlp-wo-kernel"] = rng.normal(size=(64, 32)).astype(bf16)

      src_layout = Layout(
          names=Names.MAXTEXT,
          leaves={k: LeafSpec(v.shape, v.dtype) for k, v in src_w.items()},
          expert_axis_grouped=True if num_experts > 1 else None,
      )
      manifest = weights.src_rule(fam_rules, src_layout, allow_extensions=False)
      hf_exec = weights.to_hf_impl(manifest, src_w)
      hf_conv = weights.convert(
          weights.build_plan(fam_rules, src_layout, Layout(names=Names.HF)), src_w, weights.DictSink()
      )
      self.assertEqual(set(hf_exec), set(hf_conv))
      for k, v in hf_exec.items():
        np.testing.assert_array_equal(v, hf_conv[k])
      roundtrip = weights.from_hf_impl(ops.invert_manifest(manifest), hf_exec)
      self.assertEqual(set(roundtrip), set(src_w))
      for k, v in src_w.items():
        np.testing.assert_array_equal(roundtrip[k], v)


if __name__ == "__main__":
  unittest.main()
