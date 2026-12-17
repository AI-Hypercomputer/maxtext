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

"""Unit tests for metadata-only weight conversion planning (`maxtext.weights.plan`)."""

from __future__ import annotations

import unittest

import numpy as np

from maxtext.weights import ops
from maxtext.weights import plan as w_plan
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import Layout, LayoutRule, LeafSpec, Names
from maxtext.weights.rules import Drop, Synthesize, Tie, Transpose, WeightConverter, WeightRenaming


def _leaf(shape: tuple[int, ...], dtype: np.dtype = np.dtype(np.float32)) -> LeafSpec:
  return LeafSpec(shape=shape, dtype=dtype)


class BuildPlanCompositionTest(unittest.TestCase):
  """Tests core plan composition: direction, tmp-chain validation, coverage, drops, and guards."""

  def test_direction_and_reverse_tmp_chain_order(self):
    src = Layout(names=Names.HF, leaves={"hf_a": _leaf((4, 6))})
    dst = Layout(names=Names.MAXTEXT)
    rules = [
        WeightConverter("mt_a", "__tmp__:mid", [Transpose((1, 0))]),
        WeightConverter("__tmp__:mid", "hf_a", [Transpose((1, 0))]),
    ]
    plan = w_plan.build_plan(rules, src, dst)
    self.assertEqual(len(plan.groups), 1)
    self.assertEqual(set(plan.targets), {"mt_a"})
    self.assertEqual(plan.last_reader, {"hf_a": 0})
    # Reversed chain must consume hf_a -> __tmp__:fam:mid -> mt_a in produce-before-consume order.
    self.assertEqual(plan.groups[0].stages[0].source_keys, ("hf_a",))
    self.assertEqual(plan.groups[0].stages[-1].target_keys, ("mt_a",))
    for mapping in (plan.targets, plan.last_reader, plan.groups[0].targets, plan.groups[0].target_shardings):
      with self.assertRaises(TypeError):
        mapping["x"] = _leaf((1,))  # type: ignore[index]

  def test_input_and_unsupported_feature_guards(self):
    src = Layout(names=Names.MAXTEXT, leaves={"params-a": _leaf((2,))})
    dst = Layout(names=Names.HF)
    one = [WeightRenaming("params-a", "hf.a")]
    bad_calls = [
        ([], Layout(names=Names.HF, leaves={}), dst, {}),
        ([WeightRenaming("mt", "hf")], Layout(names=Names.MAXTEXT, leaves=None), dst, {}),
        (one, src, dst, {"layers_per_chunk": 2.5}),
        (one, src, dst, {"layers_per_chunk": True}),
        (one, src, dst, {"max_output_bytes_multiplier": float("nan")}),
        (one, src, dst, {"max_output_bytes_multiplier": float("inf")}),
        (one, src, dst, {"max_output_bytes_multiplier": 0.0}),
        (one, src, dst, {"allow_unused_source": "params-a"}),
        (one, Layout(names=Names.MAXTEXT, leaves=src.leaves, tied_keys=(("params-a", "params-b"),)), dst, {}),
        (one, Layout(names=Names.MAXTEXT, leaves=src.leaves, expert_axis_grouped=False), dst, {}),
        (
            one,
            Layout(
                names=Names.MAXTEXT,
                leaves={"params-s1": _leaf((2,)), "params-s2": _leaf((2,))},
                rules=(
                    LayoutRule(("params-a",), ("params-s1",), ()),
                    LayoutRule(("params-a",), ("params-s2",), ()),
                ),
            ),
            dst,
            {},
        ),
    ]
    for rules, s, d, kw in bad_calls:
      with self.assertRaises(PlanError) as ctx:
        w_plan.build_plan(rules, s, d, **kw)
      self.assertEqual(ctx.exception.kind, "invalid_rule")

    for rules, d in (
        ([*one, Tie(Names.HF, "hf.b", "hf.a")], dst),
        ([*one, Synthesize(Names.HF, "hf.s", (2,), "float32", 0.0)], dst),
        (one, Layout(names=Names.HF, tied_keys=(("hf.a", "hf.b"),))),
        (one, Layout(names=Names.HF, expert_axis_grouped=False)),
    ):
      with self.assertRaises(NotImplementedError):
        w_plan.build_plan(rules, src, d)

  def test_same_namespace_ignores_cross_rules_and_passes_through_unconsumed(self):
    src = Layout(names=Names.MAXTEXT, leaves={"params-a": _leaf((2, 3)), "params-b": _leaf((4,))})
    dst = Layout(
        names=Names.MAXTEXT,
        rules=(LayoutRule(("params-a",), ("params-a_out",), ({"transpose": {"axes": [1, 0]}},)),),
    )
    rules = [WeightRenaming("params-unused", "hf.unused")]
    plan = w_plan.build_plan(rules, src, dst)
    self.assertEqual(len(plan.groups), 2)
    self.assertEqual(set(plan.targets), {"params-a_out", "params-b"})
    self.assertEqual(plan.last_reader, {"params-a": 0, "params-b": 1})

    bad_dst = Layout(names=Names.MAXTEXT, rules=(LayoutRule(("params-missing",), ("params-x",), ()),))
    with self.assertRaises(PlanError) as ctx:
      w_plan.build_plan([], src, bad_dst)
    self.assertEqual(ctx.exception.kind, "unfired_rule")

    colliding_dst = Layout(names=Names.MAXTEXT, rules=(LayoutRule(("params-a",), ("params-b",), ()),))
    with self.assertRaises(PlanError) as dup_ctx:
      w_plan.build_plan([], src, colliding_dst)
    self.assertEqual(dup_ctx.exception.kind, "invalid_rule")

  def test_same_name_source_and_target_keeps_source(self):
    inplace_src = Layout(names=Names.MAXTEXT, leaves={"params-a": _leaf((2, 3))})
    inplace_dst = Layout(
        names=Names.MAXTEXT,
        rules=(LayoutRule(("params-a",), ("params-a",), ({"transpose": {"axes": [1, 0]}},)),),
    )
    inplace_plan = w_plan.build_plan([], inplace_src, inplace_dst)
    self.assertEqual(inplace_plan.groups[0].sources, ("params-a",))
    self.assertEqual(set(inplace_plan.targets), {"params-a"})
    self.assertEqual(inplace_plan.last_reader, {"params-a": 0})

    stack_rule = (LayoutRule(("params-l0", "params-l1"), ("params-layers",), ({"stack": {"axis": 0}},)),)
    scan_src = Layout(names=Names.MAXTEXT, leaves={"params-layers": _leaf((2, 4))}, rules=stack_rule)
    scan_plan = w_plan.build_plan([], scan_src, Layout(names=Names.MAXTEXT, rules=stack_rule))
    self.assertEqual(scan_plan.groups[0].sources, ("params-layers",))
    self.assertEqual(set(scan_plan.targets), {"params-layers"})
    self.assertEqual(scan_plan.last_reader, {"params-layers": 0})

  def test_directional_drop_and_dst_dropped_pruning(self):
    src = Layout(
        names=Names.MAXTEXT,
        leaves={
            "params-emb": _leaf((8, 4)),
            "params-drop_me": _leaf((2,)),
            "params-vision": _leaf((4, 4)),
            "params-shared": _leaf((2, 4)),
            "params-unused": _leaf((1,)),
        },
        rules=(LayoutRule(("params-s0", "params-s1"), ("params-shared",), ({"stack": {"axis": 0}},)),),
    )
    dst = Layout(
        names=Names.HF,
        dropped_keys=("model.visual.w", "model.s1"),
    )
    rules = [
        WeightRenaming("params-emb", "model.embed.weight"),
        WeightRenaming("params-vision", "model.visual.w", tower="vision"),
        WeightRenaming("params-s0", "model.s0"),
        WeightRenaming("params-s1", "model.s1"),
        Drop(Names.MAXTEXT, "params-drop_me", "intentional"),
        Drop(Names.MAXTEXT, "params-opt_absent", "optional absent", optional=True),
        Drop(Names.HF, "hf.ignored_on_mt_src", "other side"),
    ]
    plan = w_plan.build_plan(rules, src, dst, allow_unused_source=("params-unused",))
    self.assertEqual(set(plan.targets), {"model.embed.weight", "model.s0"})
    # Exclusively-dropped vision source must be pruned and never appear in any group.
    all_sources = {s for g in plan.groups for s in g.sources}
    self.assertEqual(all_sources, {"params-emb", "params-shared"})

  def test_tmp_hop_src_drop_and_allow_unused_source(self):
    src = Layout(
        names=Names.MAXTEXT,
        leaves={"params-emb": _leaf((4,)), "params-stored": _leaf((1, 2, 4))},
        rules=(
            LayoutRule(("params-l0", "params-l1"), (f"{ops.TMP_KEY_PREFIX}s0",), ({"stack": {"axis": 0}},)),
            LayoutRule((f"{ops.TMP_KEY_PREFIX}s0",), ("params-stored",), ({"stack": {"axis": 0}},)),
        ),
    )
    base = [WeightRenaming("params-emb", "model.embed.weight")]
    for rules, kw in (
        ([*base, Drop(Names.MAXTEXT, "params-stored", "drop 2-stage")], {}),
        (base, {"allow_unused_source": ("params-stored",)}),
    ):
      plan = w_plan.build_plan(rules, src, Layout(names=Names.HF), **kw)
      self.assertEqual(set(plan.targets), {"model.embed.weight"})
      self.assertEqual({s for g in plan.groups for s in g.sources}, {"params-emb"})

    with self.assertRaises(PlanError) as ctx:
      w_plan.build_plan(base, src, Layout(names=Names.HF), allow_unused_source=("params-typo",))
    self.assertEqual(ctx.exception.kind, "unfired_rule")

  def test_coverage_optional_and_tmp_chain_errors(self):
    src = Layout(names=Names.MAXTEXT, leaves={"params-a": _leaf((2,)), "params-extra": _leaf((2,))})
    with self.assertRaises(PlanError) as ctx:
      w_plan.build_plan([WeightRenaming("params-a", "hf.a")], src, Layout(names=Names.HF))
    self.assertEqual(ctx.exception.kind, "unmapped_source")

    for rules, bad_src in (
        ([WeightRenaming("params-a", "hf.a"), Drop(Names.MAXTEXT, "params-missing", "missing")], src),
        ([WeightRenaming("params-a", "hf.a"), WeightRenaming("params-missing", "hf.m")], src),
        (
            [WeightRenaming("params-a", "hf.a")],
            Layout(
                names=Names.MAXTEXT,
                leaves={"params-a": _leaf((2,))},
                rules=(LayoutRule(("params-x",), ("params-absent_leaf",), ()),),
            ),
        ),
    ):
      with self.assertRaises(PlanError) as err:
        w_plan.build_plan(rules, bad_src, Layout(names=Names.HF))
      self.assertEqual(err.exception.kind, "unfired_rule")

    with self.assertRaises(NotImplementedError):
      w_plan.build_plan([WeightRenaming("params-a", "hf.a", optional=True)], src, Layout(names=Names.HF))

    # Temporary-key chaining violations: dangling __tmp__:, fan-out, mixed targets, sharding on tmp.
    bad_dsts = [
        Layout(names=Names.HF, rules=(LayoutRule(("hf.a",), (f"{ops.TMP_KEY_PREFIX}d",), ()),)),
        Layout(names=Names.HF, rules=(LayoutRule(("hf.a",), (f"{ops.TMP_KEY_PREFIX}m", "real"), ()),)),
        Layout(
            names=Names.HF,
            rules=(
                LayoutRule(("hf.a",), (f"{ops.TMP_KEY_PREFIX}s",), (), sharding=("tp",)),
                LayoutRule((f"{ops.TMP_KEY_PREFIX}s",), ("out",), ()),
            ),
        ),
        Layout(
            names=Names.HF,
            rules=(
                LayoutRule(("hf.a",), (f"{ops.TMP_KEY_PREFIX}f",), ()),
                LayoutRule((f"{ops.TMP_KEY_PREFIX}f",), ("o1",), ()),
                LayoutRule((f"{ops.TMP_KEY_PREFIX}f",), ("o2",), ()),
            ),
        ),
    ]
    src1 = Layout(names=Names.MAXTEXT, leaves={"params-a": _leaf((2,))})
    for bad_dst in bad_dsts:
      with self.assertRaises(PlanError) as err:
        w_plan.build_plan([WeightRenaming("params-a", "hf.a")], src1, bad_dst)
      self.assertEqual(err.exception.kind, "invalid_rule")


if __name__ == "__main__":
  unittest.main()
