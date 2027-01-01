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

"""Unit tests for queue-cap conflict resolution in fsdp_prefetch_overlap_transform."""

import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.layers import fsdp_prefetch_overlap_transform


def _assert_queue_fifo(
    testcase: absltest.TestCase,
    graph: fsdp_prefetch_overlap_transform.ScheduleGraph,
    order: tuple[str, ...],
) -> None:
  """Verifies topological validity and per-core FIFO consistency of `order`."""
  fsdp_prefetch_overlap_transform.validate_order(graph, order)
  pos = {name: i for i, name in enumerate(order)}
  pairs = fsdp_prefetch_overlap_transform.find_async_pairs(graph)
  all_resources = sorted({r for q in graph.queues.values() for r in fsdp_prefetch_overlap_transform.queue_resources(q)})
  for resource in all_resources:
    queue_pairs = [
        p for p in pairs if resource in fsdp_prefetch_overlap_transform.queue_resources(graph.queues.get(p.start))
    ]
    by_start = [p.start for p in sorted(queue_pairs, key=lambda p: pos[p.start])]
    by_done = [p.start for p in sorted(queue_pairs, key=lambda p: pos[p.done])]
    testcase.assertEqual(by_start, by_done, f"Resource {resource} violated FIFO: start={by_start}, done={by_done}")


class FsdpPrefetchOverlapTransformQueueTest(parameterized.TestCase):
  """Tests queue-cap conflict handling in `fsdp_prefetch_overlap_transform.reschedule`."""

  def test_repaired_when_hoisted_consumer_pins_done_before_queue_mate(self):
    use_compute_epochs = True
    # `d1` reaches `cs` through a data-formatting chain (initially giving `d1` a late `done_slot`),
    # so `completion_order` puts `d2` ahead of `d1` and delays `s1` to `s2`'s slot. Once `cs` hoists
    # earlier, `d1` must finish before `cs` and `s1` cannot be delayed past `d1`'s deadline.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "s1", "d1", "df1", "comp", "s2", "d2", "u2", "df2", "cs", "cd", "root"),
        opcodes={
            "p": "kParameter",
            "s1": "kAsyncStart",
            "d1": "kAsyncDone",
            "df1": "kCopy",
            "comp": "kDot",
            "s2": "kAsyncStart",
            "d2": "kAsyncDone",
            "u2": "kDot",
            "df2": "kBitcast",
            "cs": "kAsyncStart",
            "cd": "kAsyncDone",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "s1": ("p",),
            "d1": ("s1",),
            "df1": ("d1",),
            "comp": ("p",),
            "s2": ("comp",),
            "d2": ("s2",),
            "u2": ("d2",),
            "df2": ("df1",),
            "cs": ("df2",),
            "cd": ("cs",),
            "root": ("u2", "cd"),
        },
        data_formatting=("df1", "df2"),
        queues={"s1": "sparsecore:0,1", "s2": "sparsecore:0,1", "cs": "sparsecore:2"},
    )
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=use_compute_epochs)
    _assert_queue_fifo(self, graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}
    self.assertLess(pos["s1"], pos["s2"])
    self.assertLess(pos["d1"], pos["d2"])
    # `cs` still overlaps `comp` / `s2` / `u2` rather than falling back to the unhoisted schedule.
    self.assertLess(pos["cs"], pos["u2"])
    self.assertGreater(pos["cd"], pos["u2"])

  def test_repaired_when_ancestor_queue_push_breaks_child_done(self):
    # `s_anc` is delayed on queue `sparsecore:0,1` after `s_other`, dragging unqueued `s_child` past
    # `d_child`'s deadline (pinned by hoisted `cs`). Repair walks back to `d_anc` and moves it early.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=(
            "p",
            "s_anc",
            "d_anc",
            "s_child",
            "d_child",
            "df1",
            "comp",
            "s_other",
            "d_other",
            "u_other",
            "df2",
            "cs",
            "cd",
            "root",
        ),
        opcodes={
            "p": "kParameter",
            "s_anc": "kAsyncStart",
            "d_anc": "kAsyncDone",
            "s_child": "kAsyncStart",
            "d_child": "kAsyncDone",
            "df1": "kCopy",
            "comp": "kDot",
            "s_other": "kAsyncStart",
            "d_other": "kAsyncDone",
            "u_other": "kDot",
            "df2": "kBitcast",
            "cs": "kAsyncStart",
            "cd": "kAsyncDone",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "s_anc": ("p",),
            "d_anc": ("s_anc",),
            "s_child": ("d_anc",),
            "d_child": ("s_child",),
            "df1": ("d_child",),
            "comp": ("p",),
            "s_other": ("comp",),
            "d_other": ("s_other",),
            "u_other": ("d_other",),
            "df2": ("df1",),
            "cs": ("df2",),
            "cd": ("cs",),
            "root": ("u_other", "cd"),
        },
        data_formatting=("df1", "df2"),
        queues={"s_anc": "sparsecore:0,1", "s_other": "sparsecore:0,1", "cs": "sparsecore:0"},
    )
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    _assert_queue_fifo(self, graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}
    self.assertLess(pos["s_anc"], pos["s_other"])
    self.assertLess(pos["d_anc"], pos["d_other"])

  def test_repaired_when_done_control_pred_conflicts_with_compute_epoch_queue_cap(self):
    # `sA` issues in an earlier compute epoch than `sB` (separated by `cc`), yet `dA` has a control
    # predecessor `uB` after `dB`. Reordering `dB` ahead of `dA` makes both start and done FIFO-consistent.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "sA", "cc", "sB", "dB", "uB", "dA", "root"),
        opcodes={
            "p": "kParameter",
            "sA": "kAsyncStart",
            "cc": "kCustomCall",
            "sB": "kAsyncStart",
            "dB": "kAsyncDone",
            "uB": "kDot",
            "dA": "kAsyncDone",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "sA": ("p",),
            "cc": ("p",),
            "sB": ("cc",),
            "dB": ("sB",),
            "uB": ("dB",),
            "dA": ("sA",),
            "root": ("uB", "dA"),
        },
        control_preds={"dA": ("uB",)},
        queues={"sA": "sparsecore:0,1", "sB": "sparsecore:0,1"},
    )
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    _assert_queue_fifo(self, graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}
    self.assertLess(pos["sB"], pos["sA"])
    self.assertLess(pos["dB"], pos["dA"])

  def test_multicore_queue_enforces_fifo_with_single_core_ops(self):
    # `s_sc1` (`sparsecore:1`) is ready at the top and consumed late (after `s_both` on `sparsecore:0,1`).
    # Because `sparsecore:0,1` shares core 1 with `sparsecore:1`, rescheduling must keep per-core FIFO on
    # core 1 instead of emitting `s_sc1 < s_both < d_both < d_sc1` (which a downstream per-core legalizer
    # would tear apart by delaying `s_sc1` behind `s_both`).
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "s_sc1", "c1", "s_both", "d_both", "u_both", "c2", "d_sc1", "u_sc1", "root"),
        opcodes={
            "p": "kParameter",
            "s_sc1": "kAsyncStart",
            "c1": "kCustomCall",
            "s_both": "kAsyncStart",
            "d_both": "kAsyncDone",
            "u_both": "kDot",
            "c2": "kCustomCall",
            "d_sc1": "kAsyncDone",
            "u_sc1": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "s_sc1": ("p",),
            "c1": ("p",),
            "s_both": ("c1",),
            "d_both": ("s_both",),
            "u_both": ("d_both",),
            "c2": ("u_both",),
            "d_sc1": ("s_sc1",),
            "u_sc1": ("d_sc1", "c2"),
            "root": ("u_sc1",),
        },
        queues={"s_sc1": "sparsecore:1", "s_both": "sparsecore:0,1"},
    )
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    _assert_queue_fifo(self, graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}
    # `s_sc1` still starts early before `c1` and finishes before `d_both` so core-1 FIFO holds.
    self.assertLess(pos["s_sc1"], pos["s_both"])
    self.assertLess(pos["d_sc1"], pos["d_both"])

  def test_multicore_done_cap_propagates_transitively_across_shared_cores(self):
    # Issue order: `s_sc1` (core 1) < `s_both` (cores 0,1) < `s_sc0` (core 0), with consumer slots
    # `d_sc0 < d_sc1 < d_both`. Capping `d_both` directly against `d_sc0` without transitively
    # capping `d_sc1` would move `d_both` ahead of `d_sc1` and break FIFO on `sparsecore:1`.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=(
            "p",
            "s_sc1",
            "c1",
            "s_both",
            "c2",
            "s_sc0",
            "d_sc0",
            "u_sc0",
            "c3",
            "d_sc1",
            "u_sc1",
            "c4",
            "d_both",
            "u_both",
            "root",
        ),
        opcodes={
            "p": "kParameter",
            "s_sc1": "kAsyncStart",
            "c1": "kCustomCall",
            "s_both": "kAsyncStart",
            "c2": "kCustomCall",
            "s_sc0": "kAsyncStart",
            "d_sc0": "kAsyncDone",
            "u_sc0": "kDot",
            "c3": "kCustomCall",
            "d_sc1": "kAsyncDone",
            "u_sc1": "kDot",
            "c4": "kCustomCall",
            "d_both": "kAsyncDone",
            "u_both": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "s_sc1": ("p",),
            "c1": ("p",),
            "s_both": ("c1",),
            "c2": ("c1",),
            "s_sc0": ("c2",),
            "d_sc0": ("s_sc0",),
            "u_sc0": ("d_sc0",),
            "c3": ("u_sc0",),
            "d_sc1": ("s_sc1",),
            "u_sc1": ("d_sc1", "c3"),
            "c4": ("u_sc1",),
            "d_both": ("s_both",),
            "u_both": ("d_both", "c4"),
            "root": ("u_both",),
        },
        queues={"s_sc1": "sparsecore:1", "s_both": "sparsecore:0,1", "s_sc0": "sparsecore:0"},
    )
    for use_compute_epochs in (False, True):
      with self.subTest(use_compute_epochs=use_compute_epochs):
        rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=use_compute_epochs)
        fsdp_prefetch_overlap_transform.validate_order(graph, rescheduled)
        _assert_queue_fifo(self, graph, rescheduled)
        pos = {name: i for i, name in enumerate(rescheduled)}
        self.assertLess(pos["s_sc1"], pos["s_both"])
        self.assertLess(pos["d_sc1"], pos["d_both"])

  def test_multicore_done_cap_propagates_across_three_core_chain(self):
    # Multi-hop overlap chain: `s_c2` (core 2) < `s_12` (1,2) < `s_01` (0,1) < `s_c0` (core 0),
    # with `d_c0` pinned earliest so the cap must propagate transitively all the way to `d_c2`.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=(
            "p",
            "s_c2",
            "k1",
            "s_12",
            "k2",
            "s_01",
            "k3",
            "s_c0",
            "d_c0",
            "u_c0",
            "k4",
            "d_c2",
            "u_c2",
            "k5",
            "d_12",
            "u_12",
            "k6",
            "d_01",
            "u_01",
            "root",
        ),
        opcodes={
            "p": "kParameter",
            "s_c2": "kAsyncStart",
            "k1": "kCustomCall",
            "s_12": "kAsyncStart",
            "k2": "kCustomCall",
            "s_01": "kAsyncStart",
            "k3": "kCustomCall",
            "s_c0": "kAsyncStart",
            "d_c0": "kAsyncDone",
            "u_c0": "kDot",
            "k4": "kCustomCall",
            "d_c2": "kAsyncDone",
            "u_c2": "kDot",
            "k5": "kCustomCall",
            "d_12": "kAsyncDone",
            "u_12": "kDot",
            "k6": "kCustomCall",
            "d_01": "kAsyncDone",
            "u_01": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "s_c2": ("p",),
            "k1": ("p",),
            "s_12": ("k1",),
            "k2": ("k1",),
            "s_01": ("k2",),
            "k3": ("k2",),
            "s_c0": ("k3",),
            "d_c0": ("s_c0",),
            "u_c0": ("d_c0",),
            "k4": ("u_c0",),
            "d_c2": ("s_c2",),
            "u_c2": ("d_c2", "k4"),
            "k5": ("u_c2",),
            "d_12": ("s_12",),
            "u_12": ("d_12", "k5"),
            "k6": ("u_12",),
            "d_01": ("s_01",),
            "u_01": ("d_01", "k6"),
            "root": ("u_01",),
        },
        queues={
            "s_c2": "sparsecore:2",
            "s_12": "sparsecore:1,2",
            "s_01": "sparsecore:0,1",
            "s_c0": "sparsecore:0",
        },
    )
    for use_compute_epochs in (False, True):
      with self.subTest(use_compute_epochs=use_compute_epochs):
        rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=use_compute_epochs)
        fsdp_prefetch_overlap_transform.validate_order(graph, rescheduled)
        _assert_queue_fifo(self, graph, rescheduled)

  def test_validate_queue_fifo_rejects_multicore_single_core_inversion(self):
    opcodes = {
        "p": "kParameter",
        "s_sc1": "kAsyncStart",
        "s_both": "kAsyncStart",
        "d_both": "kAsyncDone",
        "d_sc1": "kAsyncDone",
        "root": "kTuple",
    }
    operands = {
        "p": (),
        "s_sc1": ("p",),
        "s_both": ("p",),
        "d_both": ("s_both",),
        "d_sc1": ("s_sc1",),
        "root": ("d_both", "d_sc1"),
    }
    queues = {"s_sc1": "sparsecore:1", "s_both": "sparsecore:0,1"}
    bad_order = ("p", "s_sc1", "s_both", "d_both", "d_sc1", "root")
    with self.assertRaisesRegex(
        fsdp_prefetch_overlap_transform.ScheduleTransformError,
        r"sparsecore:1.*FIFO",
    ):
      fsdp_prefetch_overlap_transform._validate_queue_fifo(  # pylint: disable=protected-access
          opcodes, operands, queues, bad_order
      )

  def test_while_carry_repair_caps_multicore_and_single_core_fifo(self):
    # Repairing an async carry writer on `sparsecore:1` that starts before a read of its carry slot
    # must respect FIFO with a later `sparsecore:0,1` async op on core 1.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "g0", "s_w", "u0", "s_both", "d_both", "u_both", "d_w", "root"),
        opcodes={
            "p": "kParameter",
            "g0": "kGetTupleElement",
            "s_w": "kAsyncStart",
            "u0": "kDot",
            "s_both": "kAsyncStart",
            "d_both": "kAsyncDone",
            "u_both": "kDot",
            "d_w": "kAsyncDone",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "g0": ("p",),
            "s_w": ("p",),
            "u0": ("g0",),
            "s_both": ("u0",),
            "d_both": ("s_both",),
            "u_both": ("d_both",),
            "d_w": ("s_w",),
            "root": ("d_w", "u_both"),
        },
        queues={"s_w": "sparsecore:1", "s_both": "sparsecore:0,1"},
        gte_param_indices={"g0": 0},
    )
    _assert_queue_fifo(self, graph, graph.order)
    pos = {name: i for i, name in enumerate(graph.order)}
    self.assertGreater(pos["s_w"], pos["u0"])
    self.assertLess(pos["s_w"], pos["s_both"])
    self.assertLess(pos["d_w"], pos["d_both"])

  def test_unschedulable_fifo_cycle_raises_with_async_and_queue_in_warning(self):
    # Dependency chain `sA -> x -> sB -> dB -> dA` forces `sA < sB` and `dB < dA`, which cannot
    # satisfy FIFO on a shared queue.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "sA", "x", "sB", "dB", "dA", "root"),
        opcodes={
            "p": "kParameter",
            "sA": "kAsyncStart",
            "x": "kDot",
            "sB": "kAsyncStart",
            "dB": "kAsyncDone",
            "dA": "kAsyncDone",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "sA": ("p",),
            "x": ("sA",),
            "sB": ("x",),
            "dB": ("sB",),
            "dA": ("sA",),
            "root": ("dB", "dA"),
        },
        control_preds={"dA": ("dB",)},
        queues={"sA": "sparsecore:0,1", "sB": "sparsecore:0,1"},
    )
    with self.assertRaisesRegex(
        fsdp_prefetch_overlap_transform.ScheduleTransformError,
        r"dA.*sparsecore:0,1",
    ):
      fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)

    # Also verify `transform_module(..., skip_unschedulable=True)` keeps XLA's schedule and logs
    # the async name and queue in its warning.
    def fake_inst(name, opcode_name, operand_list, text):
      return types.SimpleNamespace(
          name=name,
          opcode=types.SimpleNamespace(name=opcode_name),
          operands=lambda operand_list=operand_list: operand_list,
          to_string=lambda text=text: text,
      )

    p = fake_inst("p", "kParameter", [], "%p = bf16[4]{0} parameter(0)")
    sc_cfg = 'async_execution_thread="sparsecore", backend_config={"sparse_core_config":{"core_ids":["0","1"]}}'
    sa = fake_inst("sA", "kAsyncStart", [p], f"%sA = ((bf16[4]{{0}}), bf16[4]{{0}}) call-start(%p), {sc_cfg}")
    x = fake_inst("x", "kDot", [sa], "%x = bf16[4]{0} dot(%sA)")
    sb = fake_inst("sB", "kAsyncStart", [x], f"%sB = ((bf16[4]{{0}}), bf16[4]{{0}}) call-start(%x), {sc_cfg}")
    db = fake_inst("dB", "kAsyncDone", [sb], "%dB = bf16[4]{0} call-done(%sB)")
    da = fake_inst("dA", "kAsyncDone", [sa], "%dA = bf16[4]{0} call-done(%sA), control-predecessors={%dB}")
    root = fake_inst("root", "kTuple", [db, da], "%root = tuple(%dB, %dA)")
    seq = [p, sa, x, sb, db, da, root]
    comp = types.SimpleNamespace(name="main", instructions=lambda: seq)
    sched = types.SimpleNamespace(sequence=lambda c: seq, set_sequence=mock.MagicMock(), verify=lambda: None)
    mod = types.SimpleNamespace(
        name="m",
        schedule=lambda: sched,
        set_schedule=lambda _: None,
        to_string=lambda *_: "HloModule m\nENTRY %main () -> () {\n}\n",
        computations=lambda: [comp],
        make_nonfusion_computations=lambda: [comp],
    )
    with mock.patch.object(fsdp_prefetch_overlap_transform.max_logging, "warning") as log_warn:
      rewritten = fsdp_prefetch_overlap_transform.transform_module(mod, use_compute_epochs=True, skip_unschedulable=True)
    self.assertEqual(rewritten, [])
    sched.set_sequence.assert_not_called()
    warn_msg = str(log_warn.call_args[0][0])
    self.assertIn("dA", warn_msg)
    self.assertIn("sparsecore:0,1", warn_msg)


class WhileCarryAntiDepTest(absltest.TestCase):
  """Tests for while-loop carry buffer write-after-read repair and anti-dependency enforcement."""

  @staticmethod
  def _fake_inst(name, opcode_name, operand_list, text):
    return types.SimpleNamespace(
        name=name,
        opcode=types.SimpleNamespace(name=opcode_name),
        operands=lambda operand_list=operand_list: operand_list,
        to_string=lambda text=text: text,
    )

  def test_preexisting_copy_before_direct_reader_is_sunk_before_root(self):
    # Pre-existing violation: ROOT#0 kCopy (`cp0`) runs before direct consumer `use0` of `gte0`.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "gte0", "src", "cp0", "use0", "root"),
        opcodes={
            "p": "kParameter",
            "gte0": "kGetTupleElement",
            "src": "kDynamicSlice",
            "cp0": "kCopy",
            "use0": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "gte0": ("p",),
            "src": ("p",),
            "cp0": ("src",),
            "use0": ("gte0",),
            "root": ("cp0", "use0"),
        },
        data_formatting=("gte0", "src", "cp0"),
        gte_param_indices={"gte0": 0},
    )
    fsdp_prefetch_overlap_transform.validate_order(graph, graph.order)
    pos = graph.positions()
    self.assertLess(pos["use0"], pos["cp0"])
    self.assertLess(pos["cp0"], pos["root"])
    self.assertNotIn("cp0", graph.data_formatting)

  def test_preexisting_copy_between_async_start_and_done_is_sunk_and_protected(self):
    # `gte0` feeds an async all-gather (`ag_s -> ag_d`) and `cp0` sits between start and done.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "gte0", "src", "ag_s", "cp0", "compute", "ag_d", "use", "root"),
        opcodes={
            "p": "kParameter",
            "gte0": "kGetTupleElement",
            "src": "kDynamicSlice",
            "ag_s": "kAllGatherStart",
            "cp0": "kCopy",
            "compute": "kDot",
            "ag_d": "kAllGatherDone",
            "use": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "gte0": ("p",),
            "src": ("p",),
            "ag_s": ("gte0",),
            "cp0": ("src",),
            "compute": ("p",),
            "ag_d": ("ag_s",),
            "use": ("ag_d", "compute"),
            "root": ("cp0", "use"),
        },
        data_formatting=("gte0", "src", "cp0"),
        queues={"ag_s": "sparsecore:1"},
        gte_param_indices={"gte0": 0},
    )
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    fsdp_prefetch_overlap_transform.validate_order(graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}
    self.assertLess(pos["ag_s"], pos["ag_d"])
    self.assertLess(pos["ag_d"], pos["cp0"])
    self.assertLess(pos["cp0"], pos["root"])

  def test_reschedule_does_not_sink_async_done_past_carry_copy(self):
    # `cp0` starts after `ag_d`; sinking `ag_d` toward `root` must stop strictly before `cp0`.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "gte0", "src", "ag_s", "ag_d", "work1", "cp0", "work2", "root"),
        opcodes={
            "p": "kParameter",
            "gte0": "kGetTupleElement",
            "src": "kDynamicSlice",
            "ag_s": "kAllGatherStart",
            "ag_d": "kAllGatherDone",
            "work1": "kDot",
            "cp0": "kCopy",
            "work2": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "gte0": ("p",),
            "src": ("p",),
            "ag_s": ("gte0",),
            "ag_d": ("ag_s",),
            "work1": ("p",),
            "cp0": ("src",),
            "work2": ("work1",),
            "root": ("cp0", "ag_d", "work2"),
        },
        data_formatting=("gte0", "src", "cp0"),
        queues={"ag_s": "sparsecore:0"},
        gte_param_indices={"gte0": 0},
    )
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    fsdp_prefetch_overlap_transform.validate_order(graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}
    self.assertLess(pos["ag_d"], pos["cp0"])

  def test_non_async_while_body_and_skip_unschedulable_fallback_still_repair_carry_copy(self):
    # Case A: non-async while body with a pre-existing carry copy violation is repaired.
    p = self._fake_inst("p", "kParameter", [], "%p = (bf16[4]{0}, bf16[4]{0}) parameter(0)")
    gte0 = self._fake_inst("gte0", "kGetTupleElement", [p], "%gte0 = bf16[4]{0} get-tuple-element(%p), index=0")
    src = self._fake_inst("src", "kDynamicSlice", [p], "%src = bf16[4]{0} dynamic-slice(%p)")
    cp0 = self._fake_inst("cp0", "kCopy", [src], "%cp0 = bf16[4]{0} copy(%src)")
    use0 = self._fake_inst("use0", "kDot", [gte0], "%use0 = bf16[4]{0} dot(%gte0)")
    root = self._fake_inst("root", "kTuple", [cp0, use0], "%root = tuple(%cp0, %use0)")
    body_seq = [p, gte0, src, cp0, use0, root]
    body_comp = types.SimpleNamespace(name="while_body", instructions=lambda: body_seq)

    ep = self._fake_inst("ep", "kParameter", [], "%ep = (bf16[4]{0}, bf16[4]{0}) parameter(0)")
    wh = self._fake_inst("wh", "kWhile", [ep], "%wh = while(%ep), body=%while_body")
    entry_seq = [ep, wh]
    entry_comp = types.SimpleNamespace(name="main", instructions=lambda: entry_seq)

    seqs = {"main": entry_seq, "while_body": body_seq}
    written = {}
    sched = types.SimpleNamespace(
        sequence=lambda c: seqs[c.name],
        set_sequence=lambda c, s: written.__setitem__(c.name, [i.name for i in s]),
        verify=lambda: None,
    )
    mod = types.SimpleNamespace(
        name="m",
        schedule=lambda: sched,
        set_schedule=lambda _: None,
        to_string=lambda *_: "HloModule m\nENTRY %main () -> () {\n}\n",
        computations=lambda: [entry_comp, body_comp],
        make_nonfusion_computations=lambda: [entry_comp, body_comp],
    )
    rewritten = fsdp_prefetch_overlap_transform.transform_module(mod, use_compute_epochs=True, skip_unschedulable=True)
    self.assertIn("while_body", rewritten)
    self.assertLess(written["while_body"].index("use0"), written["while_body"].index("cp0"))

    # Case B: async while body that hits skip_unschedulable fallback still writes repaired order.
    sc_cfg = 'async_execution_thread="sparsecore", backend_config={"sparse_core_config":{"core_ids":["0","1"]}}'
    p2 = self._fake_inst("p2", "kParameter", [], "%p2 = (bf16[4]{0}, bf16[4]{0}) parameter(0)")
    g0 = self._fake_inst("g0", "kGetTupleElement", [p2], "%g0 = bf16[4]{0} get-tuple-element(%p2), index=0")
    src2 = self._fake_inst("src2", "kDynamicSlice", [p2], "%src2 = bf16[4]{0} dynamic-slice(%p2)")
    cp = self._fake_inst("cp", "kCopy", [src2], "%cp = bf16[4]{0} copy(%src2)")
    sa = self._fake_inst("sA", "kAsyncStart", [g0], f"%sA = ((bf16[4]{{0}}), bf16[4]{{0}}) call-start(%g0), {sc_cfg}")
    x = self._fake_inst("x", "kDot", [sa], "%x = bf16[4]{0} dot(%sA)")
    sb = self._fake_inst("sB", "kAsyncStart", [x], f"%sB = ((bf16[4]{{0}}), bf16[4]{{0}}) call-start(%x), {sc_cfg}")
    db = self._fake_inst("dB", "kAsyncDone", [sb], "%dB = bf16[4]{0} call-done(%sB)")
    da = self._fake_inst("dA", "kAsyncDone", [sa], "%dA = bf16[4]{0} call-done(%sA), control-predecessors={%dB}")
    r2 = self._fake_inst("r2", "kTuple", [cp, da], "%r2 = tuple(%cp, %dA)")
    b2_seq = [p2, g0, src2, cp, sa, x, sb, db, da, r2]
    b2_comp = types.SimpleNamespace(name="while_body2", instructions=lambda: b2_seq)
    wh2 = self._fake_inst("wh2", "kWhile", [ep], "%wh2 = while(%ep), body=%while_body2")
    e2_comp = types.SimpleNamespace(name="main", instructions=lambda: [ep, wh2])
    seqs2 = {"main": [ep, wh2], "while_body2": b2_seq}
    written2 = {}
    sched2 = types.SimpleNamespace(
        sequence=lambda c: seqs2[c.name],
        set_sequence=lambda c, s: written2.__setitem__(c.name, [i.name for i in s]),
        verify=lambda: None,
    )
    mod2 = types.SimpleNamespace(
        name="m2",
        schedule=lambda: sched2,
        set_schedule=lambda _: None,
        to_string=lambda *_: "HloModule m2\nENTRY %main () -> () {\n}\n",
        computations=lambda: [e2_comp, b2_comp],
        make_nonfusion_computations=lambda: [e2_comp, b2_comp],
    )
    with mock.patch.object(fsdp_prefetch_overlap_transform.max_logging, "warning"):
      rewritten2 = fsdp_prefetch_overlap_transform.transform_module(
          mod2, use_compute_epochs=True, skip_unschedulable=True
      )
    self.assertIn("while_body2", rewritten2)
    self.assertLess(written2["while_body2"].index("dA"), written2["while_body2"].index("cp"))

  def test_passthrough_slot_and_self_updating_accumulator_do_not_create_cycles(self):
    # Slot 0 is passthrough (`root#0 == gte0`), slot 1 is a self-updating accumulator (`acc1 = add(gte1, delta)`
    # that is also read by `use_acc1`), and slot 2 is a normal copy writer.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "gte0", "gte1", "gte2", "delta", "acc1", "use_acc1", "use0", "use2", "cp2", "root"),
        opcodes={
            "p": "kParameter",
            "gte0": "kGetTupleElement",
            "gte1": "kGetTupleElement",
            "gte2": "kGetTupleElement",
            "delta": "kConstant",
            "acc1": "kAdd",
            "use_acc1": "kDot",
            "use0": "kDot",
            "use2": "kDot",
            "cp2": "kCopy",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "gte0": ("p",),
            "gte1": ("p",),
            "gte2": ("p",),
            "delta": (),
            "acc1": ("gte1", "delta"),
            "use_acc1": ("acc1",),
            "use0": ("gte0",),
            "use2": ("gte2",),
            "cp2": ("use_acc1",),
            "root": ("gte0", "acc1", "cp2"),
        },
        data_formatting=("gte0", "gte1", "gte2", "delta", "acc1", "cp2"),
        gte_param_indices={"gte0": 0, "gte1": 1, "gte2": 2},
    )
    fsdp_prefetch_overlap_transform.validate_order(graph, graph.order)
    self.assertEqual(graph.control_preds["gte0"], ())
    self.assertEqual(graph.control_preds["acc1"], ())
    self.assertIn("use2", graph.control_preds["cp2"])

  def test_async_done_carry_writer_protects_async_start_and_preserves_queue_fifo(self):
    # `root#0` is `bc(d_next)` where `d_next = kAsyncDone(s_next)` writes the aliased carry buffer
    # starting at `s_next`. Incoming schedule has `s_next` violating `use0` (which reads `gte0`),
    # plus a non-violating queued pair `(s_other, d_other)` on the same queue `sparsecore:1`.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "gte0", "src", "s_next", "s_other", "use0", "d_next", "bc", "d_other", "use_other", "root"),
        opcodes={
            "p": "kParameter",
            "gte0": "kGetTupleElement",
            "src": "kDynamicSlice",
            "s_next": "kAsyncStart",
            "s_other": "kAsyncStart",
            "use0": "kDot",
            "d_next": "kAsyncDone",
            "bc": "kBitcast",
            "d_other": "kAsyncDone",
            "use_other": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "gte0": ("p",),
            "src": ("p",),
            "s_next": ("src",),
            "s_other": ("src",),
            "use0": ("gte0",),
            "d_next": ("s_next",),
            "bc": ("d_next",),
            "d_other": ("s_other",),
            "use_other": ("d_other", "use0"),
            "root": ("bc", "use_other"),
        },
        data_formatting=("gte0", "src", "bc"),
        queues={"s_next": "sparsecore:1", "s_other": "sparsecore:1"},
        gte_param_indices={"gte0": 0},
    )
    # Pre-repair must move `s_next` strictly after `use0` and keep FIFO on `sparsecore:1`.
    fsdp_prefetch_overlap_transform.validate_order(graph, graph.order)
    _assert_queue_fifo(self, graph, graph.order)
    pos_pre = graph.positions()
    self.assertLess(pos_pre["use0"], pos_pre["s_next"])
    self.assertLess(pos_pre["s_next"], pos_pre["d_next"])

    # Full reschedule must never hoist `s_next` back before `use0` and must preserve FIFO.
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    fsdp_prefetch_overlap_transform.validate_order(graph, rescheduled)
    _assert_queue_fifo(self, graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}
    self.assertLess(pos["use0"], pos["s_next"])
    self.assertLess(pos["s_next"], pos["d_next"])

  def test_feasibility_uses_done_data_formatting_bundle(self):
    # `d1`'s bitcast user `b1` sits before FIFO-raised `s1`, but `{d1, b1}` sinks together past `x4`.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "s1", "d1", "b1", "comp", "s2", "d2", "u2", "x1", "x2", "x3", "x4", "u1", "root"),
        opcodes={
            "p": "kParameter",
            "s1": "kAsyncStart",
            "d1": "kAsyncDone",
            "b1": "kBitcast",
            "comp": "kDot",
            "s2": "kAsyncStart",
            "d2": "kAsyncDone",
            "u2": "kDot",
            "x1": "kDot",
            "x2": "kDot",
            "x3": "kDot",
            "x4": "kDot",
            "u1": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "s1": ("p",),
            "d1": ("s1",),
            "b1": ("d1",),
            "comp": ("p",),
            "s2": ("comp",),
            "d2": ("s2",),
            "u2": ("d2",),
            "x1": ("u2",),
            "x2": ("x1",),
            "x3": ("x2",),
            "x4": ("x3",),
            "u1": ("b1", "x4"),
            "root": ("u1",),
        },
        data_formatting=("b1",),
        queues={"s1": "sparsecore:0", "s2": "sparsecore:0"},
    )
    for use_compute_epochs in (False, True):
      rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=use_compute_epochs)
      _assert_queue_fifo(self, graph, rescheduled)
      pos = {name: i for i, name in enumerate(rescheduled)}
      self.assertLess(pos["s2"], pos["s1"])
      self.assertLess(pos["x4"], pos["d1"])
      self.assertLess(pos["d1"], pos["b1"])

  def test_unviolated_carry_writer_stays_data_formatting(self):
    # `cp` is already scheduled after `dot1(gte0)`, so it stays in `data_formatting` and sinks with `ag_d`.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "gte0", "ag_s", "dot1", "ag_d", "cp", "dot2", "dot3", "root"),
        opcodes={
            "p": "kParameter",
            "gte0": "kGetTupleElement",
            "ag_s": "kAsyncStart",
            "dot1": "kDot",
            "ag_d": "kAsyncDone",
            "cp": "kCopy",
            "dot2": "kDot",
            "dot3": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "gte0": ("p",),
            "ag_s": ("p",),
            "dot1": ("gte0",),
            "ag_d": ("ag_s",),
            "cp": ("ag_d",),
            "dot2": ("dot1",),
            "dot3": ("dot2",),
            "root": ("cp", "dot3"),
        },
        data_formatting=("gte0", "cp"),
        queues={"ag_s": "sparsecore:0"},
        gte_param_indices={"gte0": 0},
    )
    self.assertIn("cp", graph.data_formatting)
    self.assertIn("dot1", graph.control_preds["cp"])
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    _assert_queue_fifo(self, graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}
    self.assertLess(pos["dot3"], pos["ag_d"])
    self.assertLess(pos["ag_d"], pos["cp"])

  def test_carry_copy_repair_honors_cross_slot_war_order(self):
    # WAR edges are `c1 -> c0` and `u1 -> c1`; sinking `c1` must also sink `c0` after `c1`.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "g0", "g1", "x", "c1", "u1", "c0", "root"),
        opcodes={
            "p": "kParameter",
            "g0": "kGetTupleElement",
            "g1": "kGetTupleElement",
            "x": "kDot",
            "c1": "kCopy",
            "u1": "kDot",
            "c0": "kCopy",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "g0": ("p",),
            "g1": ("p",),
            "x": ("p",),
            "c1": ("g0",),
            "u1": ("g1",),
            "c0": ("x",),
            "root": ("c0", "c1", "u1"),
        },
        data_formatting=("g0", "g1", "c0", "c1"),
        gte_param_indices={"g0": 0, "g1": 1},
    )
    fsdp_prefetch_overlap_transform.validate_order(graph, graph.order)
    pos = graph.positions()
    self.assertLess(pos["u1"], pos["c1"])
    self.assertLess(pos["c1"], pos["c0"])

  def test_async_carry_repair_does_not_cross_nested_while_fence(self):
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "gA", "sA", "uA", "dA", "F", "x", "root"),
        opcodes={
            "p": "kParameter",
            "gA": "kGetTupleElement",
            "sA": "kAsyncStart",
            "uA": "kDot",
            "dA": "kAsyncDone",
            "F": "kWhile",
            "x": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "gA": ("p",),
            "sA": ("p",),
            "uA": ("gA",),
            "dA": ("sA",),
            "F": ("uA",),
            "x": ("F",),
            "root": ("dA", "x"),
        },
        data_formatting=("gA",),
        queues={"sA": "sparsecore:0"},
        fences=("F",),
        gte_param_indices={"gA": 0},
    )
    fsdp_prefetch_overlap_transform.validate_order(graph, graph.order)
    self.assertIn("dA", graph.control_preds["F"])
    pos = graph.positions()
    self.assertLess(pos["uA"], pos["sA"])
    self.assertLess(pos["sA"], pos["dA"])
    self.assertLess(pos["dA"], pos["F"])

  def test_async_carry_repair_tracks_async_update_chains_for_fifo(self):
    # Repaired `s_next` lands after `use0` and still before `s_other` (which completes via `u_other` -> `d_other`),
    # so the reverse FIFO cap must resolve `s_other -> d_other` through `kAsyncUpdate` and keep `d_next < d_other`.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "g0", "s_next", "use0", "s_other", "u_other", "d_next", "d_other", "use_other", "root"),
        opcodes={
            "p": "kParameter",
            "g0": "kGetTupleElement",
            "s_next": "kAsyncStart",
            "s_other": "kAsyncStart",
            "u_other": "kAsyncUpdate",
            "use0": "kDot",
            "d_next": "kAsyncDone",
            "d_other": "kAsyncDone",
            "use_other": "kDot",
            "root": "kTuple",
        },
        operands={
            "p": (),
            "g0": ("p",),
            "s_next": ("p",),
            "s_other": ("p",),
            "u_other": ("s_other",),
            "use0": ("g0",),
            "d_next": ("s_next",),
            "d_other": ("u_other",),
            "use_other": ("d_other", "use0"),
            "root": ("d_next", "use_other"),
        },
        data_formatting=("g0",),
        queues={"s_next": "sparsecore:1", "s_other": "sparsecore:1"},
        gte_param_indices={"g0": 0},
    )
    fsdp_prefetch_overlap_transform.validate_order(graph, graph.order)
    pos = graph.positions()
    self.assertLess(pos["use0"], pos["s_next"])
    self.assertLess(pos["s_next"], pos["s_other"])
    self.assertLess(pos["d_next"], pos["d_other"])

  def test_skip_unschedulable_keeps_original_order_when_repaired_order_invalid(self):
    p = self._fake_inst("p", "kParameter", [], "%p = (bf16[4]{0},) parameter(0)")
    a = self._fake_inst("a", "kDot", [p], "%a = bf16[4]{0} dot(%p)")
    b = self._fake_inst("b", "kDot", [a], "%b = bf16[4]{0} dot(%a)")
    root = self._fake_inst("root", "kTuple", [b], "%root = (bf16[4]{0},) tuple(%b)")
    orig = [p, a, b, root]
    bad_graph = fsdp_prefetch_overlap_transform.ScheduleGraph(
        order=("p", "b", "a", "root"),
        opcodes={"p": "kParameter", "a": "kDot", "b": "kDot", "root": "kTuple"},
        operands={"p": (), "a": ("p",), "b": ("a",), "root": ("b",)},
        users={"p": ("a",), "a": ("b",), "b": ("root",), "root": ()},
        control_preds={"p": (), "a": (), "b": (), "root": ()},
        control_succs={"p": (), "a": (), "b": (), "root": ()},
        data_formatting=frozenset(),
        pinned=frozenset({"p", "root"}),
        param_prefix_len=1,
        root="root",
        queues={},
    )
    body = types.SimpleNamespace(name="body", instructions=lambda: orig)
    entry = types.SimpleNamespace(
        name="entry",
        instructions=lambda: [self._fake_inst("w", "kWhile", [], "%w = () while(), body=%body")],
    )
    set_calls = []
    sched = types.SimpleNamespace(
        sequence=lambda c: orig if c.name == "body" else [],
        set_sequence=lambda c, seq: set_calls.append((c.name, [i.name for i in seq])),
        verify=lambda: None,
    )
    mod = types.SimpleNamespace(
        name="m",
        to_string=lambda *_: "ENTRY %entry () -> ()",
        schedule=lambda: sched,
        set_schedule=lambda _: None,
        computations=lambda: [entry, body],
        make_nonfusion_computations=lambda: [entry, body],
    )
    with mock.patch.object(fsdp_prefetch_overlap_transform, "_build_graph", return_value=bad_graph):
      rewritten = fsdp_prefetch_overlap_transform.transform_module(mod, use_compute_epochs=True, skip_unschedulable=True)
    self.assertEqual(rewritten, [])
    self.assertEqual(set_calls, [])

  def test_prefetch_only_skips_non_async_while_bodies(self):
    p = self._fake_inst("p", "kParameter", [], "%p = (bf16[4]{0},) parameter(0)")
    g0 = self._fake_inst("g0", "kGetTupleElement", [p], "%g0 = bf16[4]{0} get-tuple-element(%p), index=0")
    x = self._fake_inst("x", "kDot", [p], "%x = bf16[4]{0} dot(%p)")
    c0 = self._fake_inst("c0", "kCopy", [x], "%c0 = bf16[4]{0} copy(%x)")
    u0 = self._fake_inst("u0", "kDot", [g0], "%u0 = bf16[4]{0} dot(%g0)")
    root = self._fake_inst("root", "kTuple", [c0, u0], "%root = (bf16[4]{0}, bf16[4]{0}) tuple(%c0, %u0)")
    orig = [p, g0, x, c0, u0, root]
    body = types.SimpleNamespace(name="body", instructions=lambda: orig)
    entry = types.SimpleNamespace(
        name="entry",
        instructions=lambda: [self._fake_inst("w", "kWhile", [], "%w = () while(), body=%body")],
    )
    set_calls = []
    sched = types.SimpleNamespace(
        sequence=lambda c: orig if c.name == "body" else [],
        set_sequence=lambda c, seq: set_calls.append((c.name, [i.name for i in seq])),
        verify=lambda: None,
    )
    mod = types.SimpleNamespace(
        name="m",
        to_string=lambda *_: "ENTRY %entry () -> ()",
        schedule=lambda: sched,
        set_schedule=lambda _: None,
        computations=lambda: [entry, body],
        make_nonfusion_computations=lambda: [entry, body],
    )
    rewritten = fsdp_prefetch_overlap_transform.transform_module(mod, use_compute_epochs=False)
    self.assertEqual(rewritten, [])
    self.assertEqual(set_calls, [])

  def test_carry_reader_traces_through_tuple_and_opt_barrier_with_index_matching(self):
    """Carry readers must be traced through tuple -> opt-barrier -> gte without bleeding across slots."""
    opcodes = {
        "p": "kParameter",
        "g0": "kGetTupleElement",
        "g1": "kGetTupleElement",
        "tup": "kTuple",
        "bar": "kOptimizationBarrier",
        "b0": "kGetTupleElement",
        "b1": "kGetTupleElement",
        "x": "kDot",
        "c0": "kCopy",
        "u0": "kDot",
        "u1": "kDot",
        "root": "kTuple",
    }
    operands = {
        "p": (),
        "g0": ("p",),
        "g1": ("p",),
        "tup": ("g0", "g1"),
        "bar": ("tup",),
        "b0": ("bar",),
        "b1": ("bar",),
        "x": ("p",),
        "c0": ("x",),
        "u0": ("b0",),
        "u1": ("b1",),
        "root": ("c0", "u1"),
    }
    order = ("p", "g0", "g1", "tup", "bar", "b0", "b1", "x", "c0", "u0", "u1", "root")
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        gte_param_indices={"g0": 0, "g1": 1},
        gte_indices={"g0": 0, "g1": 1, "b0": 0, "b1": 1},
    )
    self.assertIn("u0", graph.control_preds["c0"])
    self.assertNotIn("u1", graph.control_preds["c0"])
    self.assertGreater(graph.order.index("c0"), graph.order.index("u0"))
    fsdp_prefetch_overlap_transform.validate_order(graph, graph.order)

  def test_unrepaired_carry_writer_filters_violated_war_preds(self):
    """Skipped queued copy writers must not inject unsatisfied WAR edges into control_preds."""
    opcodes = {
        "p": "kParameter",
        "g0": "kGetTupleElement",
        "x": "kDot",
        "c0": "kCopy",
        "u0": "kDot",
        "root": "kTuple",
    }
    operands = {
        "p": (),
        "g0": ("p",),
        "x": ("p",),
        "c0": ("x",),
        "u0": ("g0",),
        "root": ("c0", "u0"),
    }
    # Mark c0 in queues so _sink_violating_copies skips it; make_schedule_graph must stay valid.
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=("p", "g0", "x", "c0", "u0", "root"),
        opcodes=opcodes,
        operands=operands,
        queues={"c0": "sparsecore:0"},
        gte_param_indices={"g0": 0},
    )
    self.assertNotIn("u0", graph.control_preds["c0"])
    fsdp_prefetch_overlap_transform.validate_order(graph, graph.order)
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    fsdp_prefetch_overlap_transform.validate_order(graph, rescheduled)


if __name__ == "__main__":
  absltest.main()
