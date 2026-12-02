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
  """Verifies topological validity and per-queue FIFO consistency of `order`."""
  fsdp_prefetch_overlap_transform.validate_order(graph, order)
  pos = {name: i for i, name in enumerate(order)}
  pairs = fsdp_prefetch_overlap_transform.find_async_pairs(graph)
  for queue_name in sorted(set(graph.queues.values())):
    queue_pairs = [p for p in pairs if graph.queues.get(p.start) == queue_name]
    by_start = [p.start for p in sorted(queue_pairs, key=lambda p: pos[p.start])]
    by_done = [p.start for p in sorted(queue_pairs, key=lambda p: pos[p.done])]
    testcase.assertEqual(by_start, by_done, f"Queue {queue_name} violated FIFO: start={by_start}, done={by_done}")


class FsdpPrefetchOverlapTransformQueueTest(parameterized.TestCase):
  """Tests queue-cap conflict handling in `fsdp_prefetch_overlap_transform.reschedule`."""

  @parameterized.parameters(False, True)
  def test_repaired_when_hoisted_consumer_pins_done_before_queue_mate(self, use_compute_epochs: bool):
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
        queues={"s1": "sparsecore:0,1", "s2": "sparsecore:0,1", "cs": "sparsecore:0"},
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


if __name__ == "__main__":
  absltest.main()
