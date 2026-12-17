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
  """Tests core plan composition: direction, tmp-chain validation, coverage, drops, ties, synthesize, 2D bridge."""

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
        ([], src, Layout(names=Names.MAXTEXT, expert_axis_grouped=False), {}),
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

  def test_directional_drop_tie_synthesize_and_dst_dropped_pruning(self):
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
        tied_keys=(("model.embed.weight", "lm_head.weight"),),
    )
    rules = [
        WeightRenaming("params-emb", "model.embed.weight"),
        WeightRenaming("params-vision", "model.visual.w", tower="vision"),
        WeightRenaming("params-s0", "model.s0"),
        WeightRenaming("params-s1", "model.s1"),
        Drop(Names.MAXTEXT, "params-drop_me", "intentional"),
        Drop(Names.MAXTEXT, "params-opt_absent", "optional absent", optional=True),
        Drop(Names.HF, "hf.ignored_on_mt_src", "other side"),
        Synthesize(Names.HF, "model.const", (2,), np.dtype(np.float32), 1.0),
    ]
    plan = w_plan.build_plan(rules, src, dst, allow_unused_source=("params-unused",))
    self.assertEqual(set(plan.targets), {"model.embed.weight", "lm_head.weight", "model.s0", "model.const"})
    # Exclusively-dropped vision source must be pruned and never appear in any group.
    all_sources = {s for g in plan.groups for s in g.sources}
    self.assertEqual(all_sources, {"params-emb", "params-shared"})
    emb_grp = next(g for g in plan.groups if "model.embed.weight" in g.targets)
    self.assertEqual(emb_grp.tie_aliases, (("model.embed.weight", "lm_head.weight"),))
    synth_grp = next(g for g in plan.groups if "model.const" in g.targets)
    self.assertEqual(synth_grp.sources, ())
    self.assertEqual(synth_grp.synthesize_fill, 1.0)

  def test_family_tie_diverging_dst_rules_emits_second_read_and_updates_last_reader(self):
    src = Layout(names=Names.MAXTEXT, leaves={"params-emb": _leaf((8, 4))})
    dst = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(("model.embed.weight",), ("vllm.embed",), ()),
            LayoutRule(("lm_head.weight",), ("vllm.lm_head",), ({"transpose": {"axes": [1, 0]}},)),
        ),
    )
    rules = [
        WeightRenaming("params-emb", "model.embed.weight"),
        Tie(Names.HF, "lm_head.weight", "model.embed.weight"),
    ]
    plan = w_plan.build_plan(rules, src, dst)
    self.assertEqual(len(plan.groups), 2)
    self.assertEqual(set(plan.targets), {"vllm.embed", "vllm.lm_head"})
    self.assertEqual(plan.last_reader["params-emb"], 1)

  def test_second_read_tie_sharing_a_dst_rule_with_another_key_is_rejected(self):
    src = Layout(names=Names.MAXTEXT, leaves={"params-emb": _leaf((8, 4)), "params-other": _leaf((2, 4))})
    concat = ({"concat": {"axis": 0, "sizes": [8, 2]}},)
    dst = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(("model.embed.weight",), ("vllm.embed",), ()),
            LayoutRule(("lm_head.weight", "model.other"), ("vllm.lm_head",), concat),
        ),
    )
    rules = [
        WeightRenaming("params-emb", "model.embed.weight"),
        WeightRenaming("params-other", "model.other"),
        Tie(Names.HF, "lm_head.weight", "model.embed.weight"),
    ]
    with self.assertRaises(PlanError) as ctx:
      w_plan.build_plan(rules, src, dst)
    self.assertEqual(ctx.exception.kind, "invalid_rule")

  def test_second_read_tie_with_dropped_or_in_place_dst_rule(self):
    src = Layout(names=Names.MAXTEXT, leaves={"params-emb": _leaf((8, 4))})
    rules = [WeightRenaming("params-emb", "model.embed.weight"), Tie(Names.HF, "lm_head.weight", "model.embed.weight")]
    transpose = ({"transpose": {"axes": [1, 0]}},)
    # Dropping the tie chain's only output must emit no second-read group, not resurrect `lm_head.weight`.
    dropped_dst = Layout(
        names=Names.HF,
        dropped_keys=("vllm.lm_head",),
        rules=(
            LayoutRule(("model.embed.weight",), ("vllm.embed",), ()),
            LayoutRule(("lm_head.weight",), ("vllm.lm_head",), transpose),
        ),
    )
    plan = w_plan.build_plan(rules, src, dropped_dst)
    self.assertEqual(set(plan.targets), {"vllm.embed"})
    self.assertEqual(len(plan.groups), 1)

    in_place_dst = Layout(names=Names.HF, rules=(LayoutRule(("lm_head.weight",), ("lm_head.weight",), transpose),))
    plan = w_plan.build_plan(rules, src, in_place_dst)
    self.assertEqual(set(plan.targets), {"model.embed.weight", "lm_head.weight"})
    self.assertEqual(plan.groups[1].stages[-1], w_plan.PlanStage(("lm_head.weight",), ("lm_head.weight",), transpose))

  def test_chained_tied_keys_alias_through_earlier_ties(self):
    src = Layout(names=Names.MAXTEXT, leaves={"params-emb": _leaf((8, 4))})
    chained = Layout(names=Names.HF, tied_keys=(("hf.a", "hf.b"), ("hf.b", "hf.c")))
    plan = w_plan.build_plan([WeightRenaming("params-emb", "hf.a")], src, chained)
    self.assertEqual(set(plan.targets), {"hf.a", "hf.b", "hf.c"})
    self.assertEqual(plan.groups[0].tie_aliases, (("hf.a", "hf.b"), ("hf.b", "hf.c")))

    rules = [WeightRenaming("params-emb", "model.embed.weight"), Tie(Names.HF, "lm_head.weight", "model.embed.weight")]
    plan = w_plan.build_plan(rules, src, Layout(names=Names.HF, tied_keys=(("lm_head.weight", "extra.head"),)))
    self.assertEqual(set(plan.targets), {"model.embed.weight", "lm_head.weight", "extra.head"})
    self.assertEqual(
        plan.groups[0].tie_aliases, (("model.embed.weight", "lm_head.weight"), ("lm_head.weight", "extra.head"))
    )

  def test_second_read_tie_through_tmp_hop_is_kept(self):
    dst = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(("model.embed.weight",), ("vllm.embed",), ()),
            LayoutRule(("lm_head.weight",), (f"{ops.TMP_KEY_PREFIX}t",), ({"transpose": {"axes": [1, 0]}},)),
            LayoutRule((f"{ops.TMP_KEY_PREFIX}t",), ("vllm.lm_head",), ()),
        ),
    )
    rules = [WeightRenaming("params-emb", "model.embed.weight"), Tie(Names.HF, "lm_head.weight", "model.embed.weight")]
    plan = w_plan.build_plan(rules, Layout(names=Names.MAXTEXT, leaves={"params-emb": _leaf((8, 4))}), dst)
    self.assertEqual(set(plan.targets), {"vllm.embed", "vllm.lm_head"})
    self.assertEqual(len(plan.groups), 2)

  def test_family_tie_aliases_every_output_of_matching_multi_output_rules(self):
    split = ({"split": {"axis": 0, "sizes": [6, 2]}},)
    dst = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(("model.embed.weight",), ("v.e0", "v.e1"), split),
            LayoutRule(("lm_head.weight",), ("v.l0", "v.l1"), split),
        ),
    )
    rules = [WeightRenaming("params-emb", "model.embed.weight"), Tie(Names.HF, "lm_head.weight", "model.embed.weight")]
    plan = w_plan.build_plan(rules, Layout(names=Names.MAXTEXT, leaves={"params-emb": _leaf((8, 4))}), dst)
    self.assertEqual(set(plan.targets), {"v.e0", "v.e1", "v.l0", "v.l1"})
    self.assertEqual(len(plan.groups), 1)
    self.assertEqual(plan.groups[0].tie_aliases, (("v.e0", "v.l0"), ("v.e1", "v.l1")))

  def test_expert_axis_grouped_false_synthesizes_2d_bridge(self):
    src = Layout(
        names=Names.MAXTEXT,
        leaves={"params-layers_0-experts-wi_0": _leaf((3, 4, 6))},
        expert_axis_grouped=True,
    )
    dst = Layout(names=Names.HF, expert_axis_grouped=False)
    rules = [WeightRenaming("params-layers_0-experts-wi_0", "model.layers.0.mlp.experts.gate_proj.weight")]
    plan = w_plan.build_plan(rules, src, dst)
    expected = {f"model.layers.0.mlp.experts.{e}.gate_proj.weight" for e in range(3)}
    self.assertEqual(set(plan.targets), expected)
    self.assertEqual(plan.groups[0].stages[-1].ops, ({"unstack": {"axis": 0}},))

  def test_2d_bridge_expert_count_follows_src_rule_ops(self):
    hf_key = "model.layers.0.mlp.experts.gate_proj.weight"
    rules = [WeightRenaming("params-l0-experts-w", hf_key)]
    dst = Layout(names=Names.HF, expert_axis_grouped=False)
    # Canonical (E=3, 4) is stored transposed as (4, 3): the bridge must emit 3 experts, not 4.
    transposed = Layout(
        names=Names.MAXTEXT,
        leaves={"params-stored": _leaf((4, 3))},
        rules=(LayoutRule(("params-l0-experts-w",), ("params-stored",), ({"transpose": {"axes": [1, 0]}},)),),
        expert_axis_grouped=True,
    )
    plan = w_plan.build_plan(rules, transposed, dst)
    self.assertEqual(set(plan.targets), {f"model.layers.0.mlp.experts.{e}.gate_proj.weight" for e in range(3)})

    # A stored (5, 4) leaf split into (3, 4) + (2, 4) has no propagated expert dim, so planning fails.
    concat = ({"concat": {"axis": 0, "sizes": [3, 2]}},)
    split_src = Layout(
        names=Names.MAXTEXT,
        leaves={"params-stored": _leaf((5, 4))},
        rules=(LayoutRule(("params-l0-experts-w", "params-l1-experts-w"), ("params-stored",), concat),),
        expert_axis_grouped=True,
    )
    split_rules = [*rules, WeightRenaming("params-l1-experts-w", hf_key.replace("layers.0", "layers.1"))]
    with self.assertRaises(PlanError) as ctx:
      w_plan.build_plan(split_rules, split_src, dst)
    self.assertEqual(ctx.exception.kind, "invalid_rule")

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
