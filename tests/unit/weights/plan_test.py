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
from maxtext.weights.rules import Drop, Transpose, WeightConverter, WeightRenaming


def _leaf(shape: tuple[int, ...], dtype: np.dtype = np.dtype(np.float32)) -> LeafSpec:
  return LeafSpec(shape=shape, dtype=dtype)


class BuildPlanCompositionTest(unittest.TestCase):
  """Tests Steps 1-3: direction, Showcase 3 validation, coverage, Drop/Tie/Synthesize, 2D bridge."""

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

  def test_hf_to_hf_and_missing_src_leaves_rejected(self):
    with self.assertRaises(PlanError) as ctx:
      w_plan.build_plan([], Layout(names=Names.HF, leaves={}), Layout(names=Names.HF))
    self.assertEqual(ctx.exception.kind, "invalid_rule")

    with self.assertRaises(PlanError) as ctx2:
      w_plan.build_plan([WeightRenaming("mt", "hf")], Layout(names=Names.MAXTEXT, leaves=None), Layout(names=Names.HF))
    self.assertEqual(ctx2.exception.kind, "invalid_rule")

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

  def test_coverage_optional_and_showcase3_errors(self):
    src = Layout(names=Names.MAXTEXT, leaves={"params-a": _leaf((2,)), "params-extra": _leaf((2,))})
    with self.assertRaises(PlanError) as ctx:
      w_plan.build_plan([WeightRenaming("params-a", "hf.a")], src, Layout(names=Names.HF))
    self.assertEqual(ctx.exception.kind, "unmapped_source")

    with self.assertRaises(NotImplementedError):
      w_plan.build_plan([WeightRenaming("params-a", "hf.a", optional=True)], src, Layout(names=Names.HF))

    # Showcase 3 violations: dangling __tmp__:, fan-out, mixed targets, sharding on tmp.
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
