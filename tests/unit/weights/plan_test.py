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
from unittest import mock

import jax
import ml_dtypes
import numpy as np

from maxtext.weights import ops
from maxtext.weights import plan as w_plan
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import Layout, LayoutRule, LeafSpec, Names, ScanInfo
from maxtext.weights.rules import Add, Concat, Drop, Reshape, Synthesize, Tie, Transpose, WeightConverter, WeightRenaming


def _leaf(shape: tuple[int, ...], dtype: np.dtype = np.dtype(np.float32), sharding=None) -> LeafSpec:
  return LeafSpec(shape=shape, dtype=dtype, sharding=sharding)


def _sharding() -> jax.sharding.SingleDeviceSharding:
  return jax.sharding.SingleDeviceSharding(jax.devices()[0])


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


class BuildPlanCoalescingTest(unittest.TestCase):
  """Tests Step 4: `__tmp__:*` fusion, per-target shardings, scan coalescing, chunking, simplify."""

  def test_tmp_fusion_and_quantize_fp8_per_target_shardings(self):
    src = Layout(names=Names.MAXTEXT, leaves={"params-w": _leaf((4, 8))})
    dst = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(
                ("hf.w",),
                (f"{ops.TMP_KEY_PREFIX}qw", f"{ops.TMP_KEY_PREFIX}qs"),
                ({"quantize_fp8": {"channel_axis": 0, "fp8_dtype": "float8_e4m3fn"}},),
            ),
            LayoutRule((f"{ops.TMP_KEY_PREFIX}qw",), ("vllm.w",), (), sharding=("exp", "tp")),
            LayoutRule((f"{ops.TMP_KEY_PREFIX}qs",), ("vllm.w_scale",), (), sharding=("exp", None)),
        ),
    )
    plan = w_plan.build_plan([WeightRenaming("params-w", "hf.w")], src, dst)
    self.assertEqual(len(plan.groups), 1)
    grp = plan.groups[0]
    self.assertEqual(grp.target_shardings, {"vllm.w": ("exp", "tp"), "vllm.w_scale": ("exp", None)})
    self.assertFalse(grp.rank_preserving)

  def test_scanned_source_vmap_1d_and_2d_local_layers_and_chunking(self):
    scan = ScanInfo(num_layers=8, cycle=4, scan_axis=1)
    sh = _sharding()
    leaves = {
        "params-decoder-layers-local_layers-norm-scale": _leaf((6, 2, 3), sharding=sh),
        "params-decoder-layers-global_layer-norm-scale": _leaf((6, 2), sharding=sh),
    }
    src = Layout(names=Names.MAXTEXT, leaves=leaves, rules=scan.layout_rules(leaves))
    rules = [WeightRenaming(f"params-decoder-layers_{i}-norm-scale", f"model.layers.{i}.norm.weight") for i in range(8)]
    plan = w_plan.build_plan(rules, src, Layout(names=Names.HF))
    # 3 cycle_slot groups for local_layers + 1 group for global_layer.
    self.assertEqual(len(plan.groups), 4)
    local_grps = [g for g in plan.groups if g.cycle_slot is not None]
    self.assertEqual([g.cycle_slot for g in local_grps], [0, 1, 2])
    self.assertTrue(all(g.mode == "scanned_source_vmap" and g.rank_preserving for g in plan.groups))
    self.assertEqual(
        list(local_grps[0].target_order.values())[0],
        ("model.layers.0.norm.weight", "model.layers.4.norm.weight"),
    )
    self.assertEqual(
        list(local_grps[1].target_order.values())[0],
        ("model.layers.1.norm.weight", "model.layers.5.norm.weight"),
    )

    chunked = w_plan.build_plan(rules, src, Layout(names=Names.HF), layers_per_chunk=1)
    self.assertEqual(len(chunked.groups), 8)
    self.assertEqual([g.layer_slice for g in chunked.groups[:2]], [(0, 1), (1, 2)])

  def test_scanned_source_host_unsharded_and_sharded_uc2_2d_experts(self):
    scan = ScanInfo(num_layers=2, cycle=1, scan_axis=1)
    host_leaves = {"params-decoder-layers-w": _leaf((4, 2))}
    host_plan = w_plan.build_plan(
        [WeightRenaming(f"params-decoder-layers_{i}-w", f"hf.layers.{i}.w") for i in range(2)],
        Layout(names=Names.MAXTEXT, leaves=host_leaves, rules=scan.layout_rules(host_leaves)),
        Layout(names=Names.HF),
    )
    self.assertEqual(len(host_plan.groups), 1)
    self.assertEqual(host_plan.groups[0].mode, "scanned_source_host")

    # Sharded 2D-expert export with no target sharding entry (UC 2) selects scanned_source_host.
    sh_leaves = {"params-decoder-layers-mlp-wi": _leaf((3, 2, 4, 6), sharding=_sharding())}
    fam = [
        WeightRenaming(f"params-decoder-layers_{i}-mlp-wi", f"model.layers.{i}.mlp.experts.gate_proj.weight")
        for i in range(2)
    ]
    sh_src = Layout(names=Names.MAXTEXT, leaves=sh_leaves, rules=scan.layout_rules(sh_leaves), expert_axis_grouped=True)
    sh_plan = w_plan.build_plan(fam, sh_src, Layout(names=Names.HF, leaves=None, expert_axis_grouped=False))
    self.assertEqual(len(sh_plan.groups), 1)
    self.assertEqual(sh_plan.groups[0].mode, "scanned_source_host")
    self.assertEqual(len(sh_plan.targets), 6)

    # A dst_rule sharding entry on a 2D-expert target keeps the group on device, bounded per jit.
    dev_dst = Layout(
        names=Names.HF,
        expert_axis_grouped=False,
        rules=tuple(
            LayoutRule((f"model.layers.{i}.mlp.experts.{e}.gate_proj.weight",), (f"v.l{i}.e{e}",), (), ("fsdp", "tp"))
            for i in range(2)
            for e in range(3)
        ),
    )
    dev_plan = w_plan.build_plan(fam, sh_src, dev_dst)
    self.assertEqual([g.mode for g in dev_plan.groups], ["scanned_source_vmap"])
    self.assertEqual(dev_plan.groups[0].target_shardings["v.l1.e2"], ("fsdp", "tp"))
    with mock.patch.object(w_plan, "_MAX_DEVICE_2D_EXPERT_OUTPUTS", 5):
      with self.assertRaises(PlanError) as ctx:
        w_plan.build_plan(fam, sh_src, dev_dst)
      self.assertEqual(ctx.exception.kind, "output_size_exceeded")
      chunked = w_plan.build_plan(fam, sh_src, dev_dst, layers_per_chunk=1)
    self.assertEqual([len(g.targets) for g in chunked.groups], [3, 3])

  def test_multi_output_scanned_target_host_and_non_uniform_fallback(self):
    src = Layout(names=Names.HF, leaves={f"hf.l{i}.gate_up": _leaf((8, 4)) for i in range(2)})
    dst = Layout(
        names=Names.MAXTEXT,
        rules=(
            LayoutRule(("mt.l0.wi_0", "mt.l1.wi_0"), ("mt.scanned.wi_0",), ({"stack": {"axis": 1}},)),
            LayoutRule(("mt.l0.wi_1", "mt.l1.wi_1"), ("mt.scanned.wi_1",), ({"stack": {"axis": 1}},)),
        ),
    )
    rules = [
        WeightConverter((f"mt.l{i}.wi_0", f"mt.l{i}.wi_1"), f"hf.l{i}.gate_up", [Concat(0, (4, 4))]) for i in range(2)
    ]
    plan = w_plan.build_plan(rules, src, dst)
    self.assertEqual(len(plan.groups), 1)
    grp = plan.groups[0]
    self.assertEqual(grp.mode, "scanned_target_host")
    self.assertEqual(grp.source_slices, (("hf.l0.gate_up",), ("hf.l1.gate_up",)))
    self.assertEqual(grp.target_write_axes, {"mt.scanned.wi_0": (1,), "mt.scanned.wi_1": (1,)})
    self.assertEqual(grp.target_write_indices["mt.scanned.wi_0"], ((0,), (1,)))
    self.assertEqual(set(grp.target_slice_key), {"mt.scanned.wi_0", "mt.scanned.wi_1"})

    # Single-layer drop breaks uniformity across slices -> falls back to unscanned.
    scan = ScanInfo(num_layers=2, cycle=1, scan_axis=0)
    s_leaves = {"params-decoder-layers-w": _leaf((2, 4), sharding=_sharding())}
    non_uni = w_plan.build_plan(
        [WeightRenaming(f"params-decoder-layers_{i}-w", f"hf.l{i}.w") for i in range(2)],
        Layout(names=Names.MAXTEXT, leaves=s_leaves, rules=scan.layout_rules(s_leaves)),
        Layout(names=Names.HF, dropped_keys=("hf.l1.w",)),
    )
    self.assertEqual(len(non_uni.groups), 1)
    self.assertEqual(non_uni.groups[0].mode, "unscanned")
    self.assertEqual(set(non_uni.targets), {"hf.l0.w"})

  def test_scanned_to_scanned_and_inverse_add_cancellation(self):
    scan = ScanInfo(num_layers=8, cycle=4, scan_axis=1)
    leaves = {"params-decoder-layers-local_layers-norm": _leaf((6, 2, 3), sharding=_sharding())}
    rules_2d = scan.layout_rules(leaves)
    plan = w_plan.build_plan(
        [],
        Layout(names=Names.MAXTEXT, leaves=leaves, rules=rules_2d),
        Layout(names=Names.MAXTEXT, rules=rules_2d),
    )
    self.assertEqual(len(plan.groups), 1)
    self.assertEqual(plan.groups[0].mode, "unscanned")
    self.assertEqual(plan.groups[0].stages[0].ops, ())
    self.assertTrue(plan.groups[0].rank_preserving)

    # Inverse Add(-1.0) + add(+1.0) and inverse transpose cancel via ops.simplify.
    src_add = Layout(names=Names.MAXTEXT, leaves={"params-n": _leaf((4, 6))})
    dst_add = Layout(
        names=Names.HF,
        rules=(LayoutRule(("hf.n",), ("vllm.n",), ({"transpose": {"axes": [1, 0]}}, {"add": {"value": 1.0}})),),
    )
    add_plan = w_plan.build_plan(
        [WeightConverter("params-n", "hf.n", [Add(-1.0), Transpose((1, 0))])],
        src_add,
        dst_add,
    )
    self.assertEqual(len(add_plan.groups), 1)
    self.assertEqual(add_plan.groups[0].stages[0].ops, ())
    self.assertTrue(add_plan.groups[0].rank_preserving)

    # Same-namespace scanned in-place dst.rules (e.g. wo -> (wo, wo_scale) quantize_fp8) stay coalesced.
    scan_q = ScanInfo(num_layers=2, cycle=1, scan_axis=0)
    q_leaves = {"params-decoder-layers-wo": _leaf((2, 4, 8), sharding=_sharding())}
    dst_q = Layout(
        names=Names.MAXTEXT,
        rules=tuple(
            LayoutRule(
                (f"params-decoder-layers_{i}-wo",),
                (f"params-decoder-layers_{i}-wo", f"params-decoder-layers_{i}-wo_scale"),
                ({"quantize_fp8": {"channel_axis": -1, "fp8_dtype": "float8_e4m3fn"}},),
            )
            for i in range(2)
        ),
    )
    q_plan = w_plan.build_plan(
        [], Layout(names=Names.MAXTEXT, leaves=q_leaves, rules=scan_q.layout_rules(q_leaves)), dst_q
    )
    self.assertEqual(len(q_plan.groups), 1)
    self.assertEqual(q_plan.groups[0].mode, "scanned_source_vmap")
    self.assertEqual(
        set(q_plan.targets),
        {
            "params-decoder-layers_0-wo",
            "params-decoder-layers_0-wo_scale",
            "params-decoder-layers_1-wo",
            "params-decoder-layers_1-wo_scale",
        },
    )


class BuildPlanTracingAndGuardsTest(unittest.TestCase):
  """Tests Steps 5a, 5b, and 6: casts, representative eval_shape, byte/group limits, dst.leaves."""

  def test_pre_post_casts_fp8_upcast_explicit_precedence_and_m_to_1_heterogeneous(self):
    bf16, f16, f32, fp8 = (
        np.dtype(ml_dtypes.bfloat16),
        np.dtype(np.float16),
        np.dtype(np.float32),
        np.dtype(ml_dtypes.float8_e4m3fn),
    )
    # 1. fp8_source_upcast advances running dtype to f32 before src.dtype_policy casts to bf16.
    seen: list[np.dtype] = []

    def src_pol(_sk, _dk, dt):
      seen.append(dt)
      return bf16

    p_up = w_plan.build_plan(
        [WeightRenaming("mt.w", "hf.w")],
        Layout(names=Names.MAXTEXT, leaves={"mt.w": _leaf((4, 4), fp8)}, fp8_source_upcast=True, dtype_policy=src_pol),
        Layout(names=Names.HF),
    )
    self.assertEqual(seen, [f32])
    self.assertEqual(p_up.targets["hf.w"].dtype, bf16)

    # 2. M->1 heterogeneous src dtypes get single-source __tmp__: pre-casts before concat.
    p_m1 = w_plan.build_plan(
        [WeightConverter(("mt.a", "mt.b"), "hf.ab", [Concat(0, (2, 2))])],
        Layout(
            names=Names.MAXTEXT,
            leaves={"mt.a": _leaf((2, 4), f16), "mt.b": _leaf((2, 4), bf16)},
            dtype_policy=lambda _s, _d, _dt: f32,
        ),
        Layout(names=Names.HF),
    )
    self.assertEqual(p_m1.targets["hf.ab"], LeafSpec((4, 4), f32))
    self.assertEqual(len(p_m1.groups[0].stages), 3)

    # 3. Explicit dst cast (incl. short alias bf16 across __tmp__: ancestor) & quantize_fp8 win over dst.dtype_policy.
    dst_rule = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(("hf.a",), (f"{ops.TMP_KEY_PREFIX}c",), ({"cast": {"src_dtype": "fp32", "dst_dtype": "bf16"}},)),
            LayoutRule((f"{ops.TMP_KEY_PREFIX}c",), ("vllm.a",), ()),
            LayoutRule(
                ("hf.b",),
                ("vllm.bq", "vllm.bs"),
                ({"quantize_fp8": {"channel_axis": 0, "fp8_dtype": "float8_e4m3fn"}},),
            ),
            LayoutRule(("hf.c",), ("vllm.c0", "vllm.c1"), ({"split": {"axis": 0, "sizes": [2, 2]}},)),
        ),
        dtype_policy=lambda _s, dk, _dt: f16 if dk == ("vllm.c0",) else f32,
    )
    p_dst = w_plan.build_plan(
        [WeightRenaming("mt.a", "hf.a"), WeightRenaming("mt.b", "hf.b"), WeightRenaming("mt.c", "hf.c")],
        Layout(
            names=Names.MAXTEXT,
            leaves={"mt.a": _leaf((4, 4), bf16), "mt.b": _leaf((4, 4), f32), "mt.c": _leaf((4, 4), bf16)},
        ),
        dst_rule,
    )
    self.assertEqual(p_dst.targets["vllm.a"].dtype, bf16)
    self.assertEqual(p_dst.targets["vllm.bq"].dtype, fp8)
    self.assertEqual(p_dst.targets["vllm.bs"].dtype, f32)
    self.assertEqual(p_dst.targets["vllm.c0"].dtype, f16)
    self.assertEqual(p_dst.targets["vllm.c1"].dtype, f32)

  def test_dtype_boundary_guards_and_identity_fp8_cast_elision(self):
    fp8, f32, i32, f64, b_dt = (
        np.dtype(ml_dtypes.float8_e4m3fn),
        np.dtype(np.float32),
        np.dtype(np.int32),
        np.dtype(np.float64),
        np.dtype(np.bool_),
    )
    # Identity FP8 cast is allowed and elided.
    p_id = w_plan.build_plan(
        [WeightRenaming("mt.w", "hf.w")],
        Layout(names=Names.MAXTEXT, leaves={"mt.w": _leaf((4, 4), fp8)}),
        Layout(
            names=Names.HF,
            rules=(
                LayoutRule(
                    ("hf.w",), ("vllm.w",), ({"cast": {"src_dtype": "float8_e4m3fn", "dst_dtype": "float8_e4m3fn"}},)
                ),
            ),
        ),
    )
    self.assertEqual(p_id.targets["vllm.w"].dtype, fp8)
    self.assertEqual(p_id.groups[0].stages[0].ops, ())

    # Disallowed crossings: FP8->f32 without fp8_source_upcast, f32->FP8, int/bool/f64->f32, FP8->quantize_fp8.
    bad_cases = [
        (fp8, f32, ()),
        (f32, fp8, ()),
        (i32, f32, ()),
        (b_dt, f32, ()),
        (f64, f32, ()),
        (fp8, None, ({"quantize_fp8": {"channel_axis": 0, "fp8_dtype": "float8_e4m3fn"}},)),
    ]
    for src_dt, dst_dt, extra_ops in bad_cases:
      dst_layout = Layout(
          names=Names.HF,
          rules=(LayoutRule(("hf.w",), ("vllm.w", "vllm.s"), extra_ops),) if extra_ops else (),
          dtype_policy=(lambda _s, _d, _c, t=dst_dt: t) if dst_dt is not None else None,
      )
      with self.assertRaises(PlanError) as ctx:
        w_plan.build_plan(
            [WeightRenaming("mt.w", "hf.w")],
            Layout(names=Names.MAXTEXT, leaves={"mt.w": _leaf((4, 4), src_dt)}),
            dst_layout,
        )
      self.assertEqual(ctx.exception.kind, "dtype_mismatch")

  def test_dst_tail_casts_only_last_writer_and_stay_in_stage_order(self):
    f32, f16, bf16 = np.dtype(np.float32), np.dtype(np.float16), np.dtype(ml_dtypes.bfloat16)
    src = Layout(names=Names.MAXTEXT, leaves={"mt.w": _leaf((4, 6))})
    fam = [WeightRenaming("mt.w", "hf.w")]

    # In-place hf.w -> hf.w after the family rule: only the last writer is cast.
    inplace_dst = Layout(
        names=Names.HF,
        rules=(LayoutRule(("hf.w",), ("hf.w",), ({"transpose": {"axes": [1, 0]}},)),),
        dtype_policy=lambda _s, _d, _dt: bf16,
    )
    inplace = w_plan.build_plan(fam, src, inplace_dst)
    casts = [sum("cast" in op for op in st.ops) for st in inplace.groups[0].stages]
    self.assertEqual((sum(casts), casts[-1]), (1, 1))
    self.assertEqual((inplace.targets["hf.w"].shape, inplace.targets["hf.w"].dtype), ((6, 4), bf16))

    # One split branch needs a tail cast while its sibling feeds a later stage: stages stay in dependency order.
    split_dst = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(("hf.w",), ("__tmp__:a", "__tmp__:b"), ({"split": {"axis": 0, "sizes": [2, 2]}},)),
            LayoutRule(("__tmp__:a",), ("out.a",), ()),
            LayoutRule(("__tmp__:b",), ("out.b",), ({"transpose": {"axes": [1, 0]}},)),
        ),
        dtype_policy=lambda _s, dk, _dt: f16 if dk == ("out.a",) else None,
    )
    split = w_plan.build_plan(fam, src, split_dst)
    grp = split.groups[0]
    available = set(grp.sources)
    for st in grp.stages:
      self.assertLessEqual(set(st.source_keys), available)
      available |= set(st.target_keys)
    self.assertEqual((split.targets["out.a"].shape, split.targets["out.a"].dtype), ((2, 6), f16))
    self.assertEqual((split.targets["out.b"].shape, split.targets["out.b"].dtype), ((6, 2), f32))

  def test_shape_mismatch_byte_guard_group_ceiling_and_dst_leaves_checks(self):
    # Wire-op shape failure wraps as shape_mismatch even when dst.leaves is None.
    with self.assertRaises(PlanError) as ctx:
      w_plan.build_plan(
          [WeightConverter("mt.w", "hf.w", [Reshape((8, 8), (64,))])],
          Layout(names=Names.MAXTEXT, leaves={"mt.w": _leaf((4, 4))}),
          Layout(names=Names.HF),
      )
    self.assertEqual(ctx.exception.kind, "shape_mismatch")

    # Peak intermediate bytes trigger output_size_exceeded even when final output is small.
    dst_big_mid = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(("hf.w",), (f"{ops.TMP_KEY_PREFIX}big",), ({"repeat": {"axis": 0, "times": 10}},)),
            LayoutRule((f"{ops.TMP_KEY_PREFIX}big",), ("vllm.w",), ({"unrepeat": {"axis": 0, "times": 10}},)),
        ),
    )
    with self.assertRaises(PlanError) as ctx2:
      w_plan.build_plan(
          [WeightRenaming("mt.w", "hf.w")],
          Layout(names=Names.MAXTEXT, leaves={"mt.w": _leaf((4, 4))}),
          dst_big_mid,
          max_output_bytes_multiplier=6.0,
      )
    self.assertEqual(ctx2.exception.kind, "output_size_exceeded")

    # Non-uniform traced-group ceiling raises invalid_rule.
    with mock.patch.object(w_plan, "_MAX_NON_UNIFORM_TRACED_GROUPS", 1):
      with self.assertRaises(PlanError) as ctx3:
        w_plan.build_plan(
            [WeightRenaming("mt.a", "hf.a"), WeightRenaming("mt.b", "hf.b")],
            Layout(names=Names.MAXTEXT, leaves={"mt.a": _leaf((2,)), "mt.b": _leaf((2,))}),
            Layout(names=Names.HF),
        )
      self.assertEqual(ctx3.exception.kind, "invalid_rule")

    # Step 6 dst.leaves checks: unmapped_target, shape_mismatch, dtype_mismatch, sharding_indivisible.
    src1 = Layout(names=Names.MAXTEXT, leaves={"mt.w": _leaf((3, 4))})
    with self.assertRaises(PlanError) as e_cov:
      w_plan.build_plan(
          [WeightRenaming("mt.w", "hf.w")],
          src1,
          Layout(names=Names.HF, leaves={"hf.w": _leaf((3, 4)), "hf.extra": _leaf((2,))}),
      )
    self.assertEqual(e_cov.exception.kind, "unmapped_target")

    with self.assertRaises(PlanError) as e_sh:
      w_plan.build_plan([WeightRenaming("mt.w", "hf.w")], src1, Layout(names=Names.HF, leaves={"hf.w": _leaf((4, 3))}))
    self.assertEqual(e_sh.exception.kind, "shape_mismatch")

    with self.assertRaises(PlanError) as e_dt:
      w_plan.build_plan(
          [WeightRenaming("mt.w", "hf.w")],
          src1,
          Layout(names=Names.HF, leaves={"hf.w": _leaf((3, 4), np.dtype(np.float16))}),
      )
    self.assertEqual(e_dt.exception.kind, "dtype_mismatch")

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape(1), ("tp",))
    # Force an indivisible 2-way axis on a 1-device mock mesh by mocking mesh.shape.
    fake_mesh = mock.MagicMock()
    fake_mesh.shape = {"tp": 2}
    bad_ns = mock.MagicMock(spec=jax.sharding.NamedSharding)
    bad_ns.mesh = fake_mesh
    bad_ns.spec = jax.sharding.PartitionSpec("tp", None)
    with self.assertRaises(PlanError) as e_div:
      w_plan.build_plan(
          [WeightRenaming("mt.w", "hf.w")],
          src1,
          Layout(names=Names.HF, leaves={"hf.w": _leaf((3, 4), sharding=bad_ns)}),
      )
    self.assertEqual(e_div.exception.kind, "sharding_indivisible")

    # Sanity check real NamedSharding passes and propagates onto Plan.targets.
    ok_ns = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("tp", None))
    p_ok = w_plan.build_plan(
        [WeightRenaming("mt.w", "hf.w")],
        src1,
        Layout(names=Names.HF, leaves={"hf.w": _leaf((3, 4), sharding=ok_ns)}),
    )
    self.assertEqual(p_ok.targets["hf.w"].sharding, ok_ns)


class BuildPlanAgreementFixesTest(unittest.TestCase):
  """Regression tests for agreement with `execute_manifest` and for full-width dtype tracing."""

  def test_drop_and_allow_unused_reach_two_axis_local_layers(self):
    scan = ScanInfo(num_layers=8, cycle=4, scan_axis=1)
    local, glob = "params-decoder-layers-local_layers-w", "params-decoder-layers-global_layer-w"
    leaves = {local: _leaf((4, 2, 3, 5)), glob: _leaf((4, 2, 5))}
    src = Layout(names=Names.MAXTEXT, leaves=leaves, rules=scan.layout_rules(leaves))
    fam = [WeightRenaming(f"params-decoder-layers_{i}-w", f"hf.l{i}.w") for i in (3, 7)]
    plans = (
        w_plan.build_plan(fam, src, Layout(names=Names.HF), allow_unused_source=(local,)),
        w_plan.build_plan([*fam, Drop(Names.MAXTEXT, local, "unused")], src, Layout(names=Names.HF)),
    )
    for plan in plans:
      self.assertEqual(set(plan.targets), {"hf.l3.w", "hf.l7.w"})
      self.assertEqual({s for g in plan.groups for s in g.sources}, {glob})

  def test_dst_rules_follow_manifest_semantics_for_dropped_keys_and_rewrites(self):
    src = Layout(names=Names.MAXTEXT, leaves={"mt.a": _leaf((2, 2)), "mt.b": _leaf((2, 2))})
    fam = [WeightRenaming("mt.a", "hf.a"), WeightRenaming("mt.b", "hf.b")]
    renames = (LayoutRule(("hf.a",), ("v.a",), ()), LayoutRule(("hf.b",), ("v.b",), ()))
    # A rule is skipped when dropped_keys names its source, and a dropped rule target is not emitted.
    for dropped in ("hf.b", "v.b"):
      plan = w_plan.build_plan(fam, src, Layout(names=Names.HF, dropped_keys=(dropped,), rules=renames))
      self.assertEqual(set(plan.targets), {"v.a"}, dropped)
    # A skipped multi-source rule still consumes its other source, so nothing passes through.
    concat = (LayoutRule(("hf.a", "hf.b"), ("v.ab",), ({"concat": {"axis": 0, "sizes": [2, 2]}},)),)
    self.assertEqual(
        w_plan.build_plan(fam, src, Layout(names=Names.HF, dropped_keys=("hf.b",), rules=concat)).targets, {}
    )

    scale = LayoutRule(("hf.a",), ("hf.a",), ({"scale": {"factor": 2.0}},))
    read = LayoutRule(("hf.a",), ("v.y",), ())
    with self.assertRaises(PlanError) as ctx:
      w_plan.build_plan(fam, src, Layout(names=Names.HF, rules=(scale, read)))
    self.assertEqual(ctx.exception.kind, "invalid_rule")
    ok = w_plan.build_plan(fam, src, Layout(names=Names.HF, rules=(read, scale)))
    self.assertEqual(set(ok.targets), {"hf.a", "v.y", "hf.b"})

  def test_src_precast_feeds_every_reader_of_a_source(self):
    f32 = np.dtype(np.float32)
    src = Layout(
        names=Names.MAXTEXT,
        leaves={"w": _leaf((4, 3), np.dtype(ml_dtypes.bfloat16))},
        dtype_policy=lambda _s, _d, _c: f32,
    )
    tmp = f"{ops.TMP_KEY_PREFIX}doubled"
    dst = Layout(
        names=Names.MAXTEXT,
        rules=(
            LayoutRule(("w",), (tmp,), ({"scale": {"factor": 2.0}},)),
            LayoutRule(("w", tmp), ("y",), ({"concat": {"axis": 0, "sizes": [4, 4]}},)),
        ),
    )
    plan = w_plan.build_plan([], src, dst)
    self.assertEqual(len(plan.groups), 1)
    # Replay stage order the way convert() does: a __tmp__ key can be read once, a real key any number of times.
    available = set(plan.groups[0].sources)
    for st in plan.groups[0].stages:
      self.assertLessEqual(set(st.source_keys), available)
      available -= {k for k in st.source_keys if k.startswith(ops.TMP_KEY_PREFIX)}
      available |= set(st.target_keys)
    self.assertEqual((plan.targets["y"].shape, plan.targets["y"].dtype), ((8, 3), f32))

  def test_int64_and_float64_leaves_trace_at_full_width(self):
    for dtype in (np.dtype(np.float64), np.dtype(np.int64)):
      plan = w_plan.build_plan(
          [WeightConverter("mt.a", "hf.a", [Transpose((1, 0))])],
          Layout(names=Names.MAXTEXT, leaves={"mt.a": _leaf((4, 3), dtype)}),
          Layout(names=Names.HF),
      )
      self.assertEqual((plan.targets["hf.a"].shape, plan.targets["hf.a"].dtype), ((3, 4), dtype))

  def test_explicit_cast_in_diverging_tie_branch_wins_over_dtype_policy(self):
    f16, bf16 = np.dtype(np.float16), np.dtype(ml_dtypes.bfloat16)
    dst = Layout(
        names=Names.HF,
        rules=(
            LayoutRule(("model.embed.weight",), ("vllm.embed",), ()),
            LayoutRule(
                ("lm_head.weight",), ("vllm.lm_head",), ({"cast": {"src_dtype": "float32", "dst_dtype": "float16"}},)
            ),
        ),
        dtype_policy=lambda _s, _d, _c: bf16,
    )
    rules = [WeightRenaming("params-emb", "model.embed.weight"), Tie(Names.HF, "lm_head.weight", "model.embed.weight")]
    plan = w_plan.build_plan(rules, Layout(names=Names.MAXTEXT, leaves={"params-emb": _leaf((8, 4))}), dst)
    self.assertEqual((plan.targets["vllm.embed"].dtype, plan.targets["vllm.lm_head"].dtype), (bf16, f16))


if __name__ == "__main__":
  unittest.main()
