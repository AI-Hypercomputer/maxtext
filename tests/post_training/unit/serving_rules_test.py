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

"""Tests for Topology, rl_dtype_policy, and rollout_layout (maxtext and vllm_torchax)."""

import json
import types
import unittest

from absl.testing import absltest
import jax.numpy as jnp
import numpy as np

from maxtext.integration.vllm import convert_utils
from maxtext.integration.vllm import serving_rules
from maxtext.weights import errors
from maxtext.weights import layout
from maxtext.weights import ops
from maxtext.weights import rules


def _make_cfg(**overrides):
  """Returns a scaled-down Qwen3.5 MoE rollout config namespace with `overrides` applied."""
  defaults = dict(  # pylint: disable=use-dict-literal
      model_name="qwen3.5-35b-a3b",
      decoder_block="qwen3_5",
      num_decoder_layers=4,
      emb_dim=64,
      num_query_heads=4,
      num_kv_heads=2,
      head_dim=16,
      mlp_dim=64,
      moe_mlp_dim=64,
      vocab_size=128,
      num_experts=4,
      shared_experts=1,
      logits_via_embedding=False,
      inhomogeneous_layer_cycle_interval=4,
      dtype="bfloat16",
      weight_dtype="bfloat16",
      rollout_weight_dtype="",
      rollout_backend="maxtext",
      rollout_tensor_parallelism=2,
      kv_tp_size=1,
      moe_mlp_tp_size=1,
      prefuse_moe_weights=True,
      rollout_prefuse_moe_weights=None,
      padded_base_moe_mlp_dim=None,
      fp8_moe=False,
      rollout_fp8_moe=False,
      weight_block_size=None,
      unquantized_modules=(),
      vllm_additional_config=None,
      enable_dp_attention=False,
      enable_expert_parallel=False,
      gdn_num_key_heads=2,
      gdn_num_value_heads=4,
      gdn_key_head_dim=16,
      gdn_value_head_dim=16,
      gdn_conv_kernel_dim=4,
  )
  defaults.update(overrides)
  return types.SimpleNamespace(**defaults)


def _run_layout_rules(layout_rules, state):
  env: dict[str, ops.Array] = dict(state)
  for r in layout_rules:
    outs = ops.execute(r.ops, np, tuple(env[k] for k in r.source_keys))
    for k, v in zip(r.target_keys, outs, strict=True):
      env[k] = v
  return {k: v for k, v in env.items() if not k.startswith(ops.TMP_KEY_PREFIX)}


def _interleave_rows(parts, shards):
  """Per-shard row interleave `[p0[s] | p1[s] | ...]` over `shards`, returned in `(in, out)` kernel layout."""
  chunks = [np.split(p, shards, axis=0) for p in parts]
  return np.concatenate([c[s] for s in range(shards) for c in chunks], axis=0).T


class TopologyAndHelpersTest(unittest.TestCase):

  def test_parse_bool_and_normalize_target_dtype(self):
    self.assertTrue(serving_rules.parse_bool(True))
    self.assertFalse(serving_rules.parse_bool(False))
    self.assertTrue(serving_rules.parse_bool("yes"))
    self.assertFalse(serving_rules.parse_bool("0"))
    with self.assertRaises(ValueError):
      serving_rules.parse_bool("maybe")

    self.assertIsNone(serving_rules.normalize_target_dtype(None))
    self.assertIsNone(serving_rules.normalize_target_dtype(""))
    self.assertIsNone(serving_rules.normalize_target_dtype("auto"))
    self.assertEqual(serving_rules.normalize_target_dtype("torch.bfloat16"), jnp.bfloat16)

    # Mock torch dtype object without importing torch.
    mock_torch_cls = type("dtype", (), {"__module__": "torch", "__str__": lambda self: "torch.bfloat16"})
    self.assertEqual(serving_rules.normalize_target_dtype(mock_torch_cls()), jnp.bfloat16)

  def test_topology_from_config_precedence_dcp_raiden_and_additional_config(self):
    # Raiden default-TP: kv_tp_size=1, moe_mlp_tp_size=1 -> kv_tp=1, moe_tp=tp.
    cfg = _make_cfg(rollout_tensor_parallelism=4, kv_tp_size=1, moe_mlp_tp_size=1, padded_base_moe_mlp_dim=128)
    topo = serving_rules.Topology.from_config(cfg)
    self.assertEqual((topo.tp, topo.kv_tp, topo.moe_tp), (4, 1, 4))
    self.assertEqual(topo.padded_base_moe_mlp_dim, 128)

    # DCP Raiden: kv_tp_size=4, moe_mlp_tp_size=1 -> kv_tp=4, moe_tp=1.
    cfg_dcp = _make_cfg(rollout_tensor_parallelism=4, kv_tp_size=4, moe_mlp_tp_size=1)
    topo_dcp = serving_rules.Topology.from_config(cfg_dcp)
    self.assertEqual((topo_dcp.kv_tp, topo_dcp.moe_tp), (4, 1))

    # Explicit sharding_hints={"padded_base_moe_mlp_dim": None} suppresses non-None trainer config.
    hints = {
        "tensor_parallel_size": 8,
        "kv_tp_size": 4,
        "moe_mlp_tp_size": 2,
        "padded_base_moe_mlp_dim": None,
        "fp8_moe": "true",
        "prefuse_moe": "false",
        "target_dtype": "float32",
        "enable_dp_attention": True,
        "attn_dp_size": 2,
        "enable_expert_parallel": True,
    }
    topo_h = serving_rules.Topology.from_config(cfg, sharding_hints=hints)
    self.assertEqual((topo_h.tp, topo_h.kv_tp, topo_h.moe_tp), (8, 4, 2))
    self.assertIsNone(topo_h.padded_base_moe_mlp_dim)
    self.assertTrue(topo_h.fp8_moe)
    self.assertFalse(topo_h.prefuse_moe)
    self.assertEqual(topo_h.target_dtype, jnp.float32)
    self.assertTrue(topo_h.vllm_enable_dp_attention)
    self.assertEqual(topo_h.vllm_attn_dp, 2)
    self.assertTrue(topo_h.vllm_use_ep)

    # vllm_additional_config JSON string & Python repr + config.enable_dp_attention on Raiden.
    add_blob = {"sharding": {"sharding_strategy": {"tensor_parallelism": 4, "expert_parallelism": 2, "attn_dp_size": 2}}}
    for raw_blob in (json.dumps(add_blob), repr(add_blob)):
      cfg_add = _make_cfg(
          rollout_tensor_parallelism=1,
          vllm_additional_config=raw_blob,
          enable_dp_attention=True,
          weight_dtype="float32",
          rollout_weight_dtype="float32",
      )
      topo_vx = serving_rules.Topology.from_config(cfg_add, backend="vllm_torchax")
      self.assertEqual(topo_vx.tp, 4)
      self.assertTrue(topo_vx.vllm_use_ep)
      self.assertTrue(topo_vx.vllm_enable_dp_attention)
      self.assertEqual(topo_vx.vllm_attn_dp, 2)
      # backend="vllm_torchax" defaults target_dtype to bfloat16 ignoring float32 pyconfig.
      self.assertEqual(topo_vx.target_dtype, jnp.bfloat16)

    # backend=None resolves config.rollout_backend, so vllm_torchax and vllm_torch keep the bfloat16 default.
    for backend_name in ("vllm_torchax", "vllm_torch"):
      cfg_hf = _make_cfg(rollout_backend=backend_name, weight_dtype="float32", rollout_weight_dtype="float32")
      self.assertEqual(serving_rules.Topology.from_config(cfg_hf).target_dtype, jnp.bfloat16)
      self.assertEqual(serving_rules.Topology.from_config(cfg_hf, backend="maxtext").target_dtype, jnp.float32)
      self.assertEqual(
          serving_rules.Topology.from_config(cfg_hf, sharding_hints={"target_dtype": "float16"}).target_dtype,
          jnp.float16,
      )

  def test_rl_dtype_policy_preserves_non_floating_full_precision_and_a_log(self):
    cfg = _make_cfg(weight_dtype="bfloat16", rollout_weight_dtype="bfloat16")
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    topo = serving_rules.Topology.from_config(cfg)
    pol_mt = serving_rules.rl_dtype_policy(cfg, spec, topo, backend="maxtext")
    self.assertIsNone(pol_mt(("params-x",), ("params-x",), np.dtype(np.int32)))
    self.assertEqual(
        pol_mt(("Tid2EidVar-decoder-t",), ("Tid2EidVar-decoder-t",), np.dtype(np.float32)), np.dtype(np.float32)
    )
    self.assertEqual(
        pol_mt(("MoEBiasVar-decoder-b",), ("MoEBiasVar-decoder-b",), np.dtype(np.float32)), np.dtype(np.float32)
    )
    self.assertEqual(
        pol_mt(
            ("params-decoder-layers_0-attention-A_log",),
            ("params-decoder-layers_0-attention-A_log",),
            np.dtype(jnp.bfloat16),
        ),
        np.dtype(jnp.bfloat16),
    )

    pol_vx = serving_rules.rl_dtype_policy(cfg, spec, topo, backend="vllm_torchax")
    self.assertEqual(
        pol_vx(("params-a",), ("vllm_model.language_model.model.layers.0.linear_attn.A_log",), np.dtype(jnp.bfloat16)),
        np.dtype(np.float32),
    )

    # vllm_torch defaults A_log -> fp32 and honors explicit rollout_item_sizes overrides.
    pol_vt = serving_rules.rl_dtype_policy(cfg, spec, topo, backend="vllm_torch")
    self.assertEqual(
        pol_vt(("params-a",), ("model.layers.0.linear_attn.A_log",), np.dtype(jnp.bfloat16)),
        np.dtype(np.float32),
    )
    topo_fp16 = serving_rules.Topology.from_config(cfg, backend="vllm_torch", target_dtype="float16")
    pol_sizes = serving_rules.rl_dtype_policy(
        cfg,
        spec,
        topo_fp16,
        backend="vllm_torch",
        rollout_item_sizes={"model.layers.0.mlp.gate.weight": 4, "model.layers.0.linear_attn.A_log": 2},
    )
    self.assertEqual(
        pol_sizes(("params-g",), ("model.layers.0.mlp.gate.weight",), np.dtype(jnp.bfloat16)),
        np.dtype(np.float32),
    )
    self.assertEqual(
        pol_sizes(("params-a",), ("model.layers.0.linear_attn.A_log",), np.dtype(np.float32)),
        np.dtype(np.float16),
    )
    self.assertIsNone(pol_sizes(("params-g",), ("model.layers.0.mlp.gate.weight",), np.dtype(np.int32)))
    # A key absent from rollout_item_sizes falls back to the default rules.
    self.assertEqual(pol_sizes(("params-n",), ("model.norm.weight",), np.dtype(jnp.bfloat16)), np.dtype(np.float16))
    e_score_key = "vllm_model.language_model.model.layers.0.mlp.gate.e_score_correction_bias"
    self.assertEqual(pol_vx(("params-b",), (e_score_key,), np.dtype(jnp.bfloat16)), np.dtype(np.float32))

  def test_overrides_beat_hints_item_size_canonical_keys_and_b3_passthrough(self):
    cfg = _make_cfg(padded_base_moe_mlp_dim=128)
    hints = {"tensor_parallel_size": 8, "fp8_moe": "true", "padded_base_moe_mlp_dim": 256}
    overrides = {"tp": 2, "fp8_moe": False, "padded_base_moe_mlp_dim": None}
    topo = serving_rules.Topology.from_config(cfg, sharding_hints=hints, **overrides)
    self.assertEqual(topo.tp, 2)
    self.assertFalse(topo.fp8_moe)
    self.assertIsNone(topo.padded_base_moe_mlp_dim)
    # A sharding_hints key name is not an override name, so it must not be dropped silently.
    with self.assertRaisesRegex(TypeError, "tensor_parallel_size"):
      serving_rules.Topology.from_config(cfg, tensor_parallel_size=8)

    # Raiden metadata keys drop wrapper roots and unfold indices; an exact key still wins.
    bf16 = np.dtype(jnp.bfloat16)
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    topo_vt = serving_rules.Topology.from_config(cfg, backend="vllm_torch")
    sizes = {"layers.0.mlp.gate.weight": 4, "model.norm.weight": 2, "norm.weight": 4, "fp8.weight": 1, "fp64.weight": 8}
    pol = serving_rules.rl_dtype_policy(cfg, spec, topo_vt, backend="vllm_torch", rollout_item_sizes=sizes)
    self.assertEqual(pol(("params-g",), ("model.layers.0.mlp.gate.weight",), bf16), np.dtype(np.float32))
    self.assertEqual(pol(("params-g",), ("base.layers_0.mlp.gate.weight.value",), bf16), np.dtype(np.float32))
    self.assertEqual(pol(("params-n",), ("model.norm.weight",), np.dtype(np.float32)), bf16)
    self.assertEqual(pol(("params-q",), ("fp8.weight",), bf16), np.dtype("float8_e4m3fn"))
    with self.assertRaisesRegex(ValueError, "item size 8"):
      pol(("params-d",), ("fp64.weight",), bf16)

    # B3: an FP8 trainer syncing to an FP8 sampler keeps every leaf's dtype unless fp8_moe re-quantizes.
    cfg_fp8 = _make_cfg(weight_dtype="float8_e4m3fn", weight_block_size=16)
    spec_fp8 = rules.ModelSpec.from_maxtext_config(cfg_fp8)
    for fp8_moe, expected in ((False, None), (True, np.dtype("float8_e4m3fn"))):
      topo_fp8 = serving_rules.Topology.from_config(cfg_fp8, fp8_moe=fp8_moe)
      pol_b3 = serving_rules.rl_dtype_policy(cfg_fp8, spec_fp8, topo_fp8)
      self.assertEqual(pol_b3(("params-x",), ("params-x",), bf16), expected)


class MaxtextRolloutLayoutTest(unittest.TestCase):

  def _synthetic_moe_src(self, *, num_experts=4, emb=64, moe=64, nkv=2, hd=16, is_fp8=False, b=128):
    """Returns a source Layout with one layer of non-Qwen-named KV and routed-expert leaves."""

    def sdim(d):
      return d if d < b else d // b

    dt = ops.np_dtype("float8_e4m3fn") if is_fp8 else np.dtype(jnp.bfloat16)
    leaves = {
        "params-decoder-layers_0-attn-key-kernel": layout.LeafSpec((emb, nkv, hd), dt),
        "params-decoder-layers_0-attn-value-kernel": layout.LeafSpec((emb, nkv, hd), dt),
        "params-decoder-layers_0-custom_moe-wi_0": layout.LeafSpec((num_experts, emb, moe), dt),
        "params-decoder-layers_0-custom_moe-wi_1": layout.LeafSpec((num_experts, emb, moe), dt),
        "params-decoder-layers_0-custom_moe-wo": layout.LeafSpec((num_experts, moe, emb), dt),
    }
    if is_fp8:
      f32 = np.dtype(np.float32)
      leaves["params-decoder-layers_0-attn-key-kernel_scale"] = layout.LeafSpec((sdim(emb), sdim(nkv), sdim(hd)), f32)
      leaves["params-decoder-layers_0-attn-value-kernel_scale"] = layout.LeafSpec((sdim(emb), sdim(nkv), sdim(hd)), f32)
      leaves["params-decoder-layers_0-custom_moe-wi_0_scale"] = layout.LeafSpec((num_experts, sdim(emb), sdim(moe)), f32)
      leaves["params-decoder-layers_0-custom_moe-wi_1_scale"] = layout.LeafSpec((num_experts, sdim(emb), sdim(moe)), f32)
      leaves["params-decoder-layers_0-custom_moe-wo_scale"] = layout.LeafSpec((num_experts, sdim(moe), sdim(emb)), f32)
    return layout.Layout(names=layout.Names.MAXTEXT, leaves=leaves, expert_axis_grouped=True)

  def test_family_agnostic_derivation_per_shard_vs_concat_and_fp8_moe_split(self):
    # Synthetic non-Qwen decoder_block derives identical rule shapes structurally from src.
    cfg = _make_cfg(decoder_block="default", moe_mlp_dim=64, padded_base_moe_mlp_dim=128)
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    src = self._synthetic_moe_src()

    topo_interleave = serving_rules.Topology.from_config(
        cfg, sharding_hints={"tensor_parallel_size": 2, "kv_tp_size": 4, "moe_mlp_tp_size": 2}
    )
    dst_i = serving_rules.rollout_layout(cfg, spec, topo_interleave, backend="maxtext", src=src)
    self.assertEqual(dst_i.names, layout.Names.MAXTEXT)
    self.assertTrue(dst_i.expert_axis_grouped)

    # A vision-tower key/value kernel whose head count equals num_kv_heads is not KV-replicated.
    assert src.leaves is not None
    vision_key = "params-vision_encoder-Qwen3_5MoeVisionEncoder_0-blocks_0-attn-attn-key-kernel"
    src_mm = layout.Layout(
        names=layout.Names.MAXTEXT,
        leaves={**src.leaves, vision_key: layout.LeafSpec((32, 2, 8), np.dtype(jnp.bfloat16))},
        expert_axis_grouped=True,
    )
    dst_mm = serving_rules.rollout_layout(cfg, spec, topo_interleave, backend="maxtext", src=src_mm)
    self.assertEqual(dst_mm.rules, dst_i.rules)
    self.assertEqual(sum(any("repeat" in op for op in r.ops) for r in dst_i.rules), 2)

    # Execute wi_0/wi_1 -> wi under PER_SHARD_INTERLEAVE and verify per-shard padding vs global CONCAT.
    rng = np.random.default_rng(13)
    w0 = rng.standard_normal((4, 64, 64)).astype(np.float32)
    w1 = rng.standard_normal((4, 64, 64)).astype(np.float32)
    wo = rng.standard_normal((4, 64, 64)).astype(np.float32)
    k = rng.standard_normal((64, 2, 16)).astype(np.float32)
    v = rng.standard_normal((64, 2, 16)).astype(np.float32)
    state = {
        "params-decoder-layers_0-attn-key-kernel": k,
        "params-decoder-layers_0-attn-value-kernel": v,
        "params-decoder-layers_0-custom_moe-wi_0": w0,
        "params-decoder-layers_0-custom_moe-wi_1": w1,
        "params-decoder-layers_0-custom_moe-wo": wo,
    }
    out_i = _run_layout_rules(dst_i.rules, state)
    self.assertEqual(out_i["params-decoder-layers_0-attn-key-kernel"].shape, (64, 4, 16))
    wi_got = out_i["params-decoder-layers_0-custom_moe-wi"]
    interleave = convert_utils._interleave_moe_weights  # pylint: disable=protected-access
    wi_ref = interleave(w0, w1, (4, 64, 256), n_shards=2, axis=2)
    np.testing.assert_array_equal(wi_got, np.asarray(wi_ref))
    # Shard 0 has non-zero at [0:32], zeros at [32:64]; shard 1 gate starts at 128.
    np.testing.assert_array_equal(wi_got[:, :, 32:64], 0.0)
    np.testing.assert_array_equal(wi_got[:, :, 128:160], w0[:, :, 32:64])

    # CONCAT mode pads globally on tail.
    topo_concat = serving_rules.Topology.from_config(cfg, moe_fused_layout=convert_utils.MoEFusedLayout.CONCAT, moe_tp=2)
    dst_c = serving_rules.rollout_layout(cfg, spec, topo_concat, backend="maxtext", src=src)
    out_c = _run_layout_rules(dst_c.rules, state)
    np.testing.assert_array_equal(out_c["params-decoder-layers_0-custom_moe-wi"][:, :, :64], w0)
    np.testing.assert_array_equal(out_c["params-decoder-layers_0-custom_moe-wi"][:, :, 64:128], 0.0)
    np.testing.assert_array_equal(out_c["params-decoder-layers_0-custom_moe-wi"][:, :, 128:192], w1)

    # fp8_moe emits quantize_fp8 into all-"__tmp__:" intermediates followed by 1-output LayoutRules.
    topo_fp8 = serving_rules.Topology.from_config(cfg, fp8_moe=True, moe_tp=2)
    dst_fp8 = serving_rules.rollout_layout(cfg, spec, topo_fp8, backend="maxtext", src=src)
    q_rules = [r for r in dst_fp8.rules if any("quantize_fp8" in op for op in r.ops)]
    self.assertEqual(len(q_rules), 2)
    for qr in q_rules:
      self.assertIsNone(qr.sharding)
      self.assertTrue(all(t.startswith(ops.TMP_KEY_PREFIX) for t in qr.target_keys))

    # Missing src raises invalid_rule; dense without KV replication returns empty rules without src.
    with self.assertRaises(errors.PlanError) as ctx:
      serving_rules.rollout_layout(cfg, spec, topo_interleave, backend="maxtext", src=None)
    self.assertEqual(ctx.exception.kind, "invalid_rule")
    # A misspelled moe_fused_layout is rejected instead of falling through to the interleave ops.
    topo_typo = serving_rules.Topology.from_config(cfg, moe_fused_layout="Concat", moe_tp=2)
    with self.assertRaises(errors.PlanError) as ctx:
      serving_rules.rollout_layout(cfg, spec, topo_typo, backend="maxtext", src=src)
    self.assertEqual(ctx.exception.kind, "invalid_rule")
    cfg_dense = _make_cfg(decoder_block="llama2", num_experts=1)
    dst_dense = serving_rules.rollout_layout(
        cfg_dense,
        rules.ModelSpec.from_maxtext_config(cfg_dense),
        serving_rules.Topology.from_config(cfg_dense, kv_tp=1),
        backend="maxtext",
        src=None,
    )
    self.assertEqual(dst_dense.rules, ())

  def test_b3_blockwise_fp8_scales_and_error_guards(self):
    cfg = _make_cfg(
        weight_dtype="float8_e4m3fn",
        weight_block_size=128,
        emb_dim=256,
        mlp_dim=256,
        moe_mlp_dim=256,
        head_dim=256,
        gdn_key_head_dim=128,
        gdn_value_head_dim=128,
        padded_base_moe_mlp_dim=512,
    )
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    src = self._synthetic_moe_src(emb=256, moe=256, hd=256, is_fp8=True, b=128)
    topo = serving_rules.Topology.from_config(cfg, kv_tp=4, moe_tp=2, target_dtype="float8_e4m3fn", prefuse_moe=True)
    dst = serving_rules.rollout_layout(cfg, spec, topo, backend="maxtext", src=src)
    assert dst.dtype_policy is not None
    # B3 pass-through preserves native dtypes for all leaves (returns None).
    self.assertIsNone(dst.dtype_policy(("params-x",), ("params-x",), np.dtype(jnp.bfloat16)))
    target_names = {t for r in dst.rules for t in r.target_keys}
    self.assertIn("params-decoder-layers_0-attn-key-kernel_scale", target_names)
    self.assertIn("params-decoder-layers_0-custom_moe-wi_scale", target_names)
    self.assertIn("params-decoder-layers_0-custom_moe-wo_scale", target_names)

    # unquantized_modules=("routed_experts",) omits MoE *_scale rules.
    cfg_unq = _make_cfg(**{**cfg.__dict__, "unquantized_modules": ("routed_experts",)})
    dst_unq = serving_rules.rollout_layout(cfg_unq, spec, topo, backend="maxtext", src=src)
    unq_targets = {t for r in dst_unq.rules for t in r.target_keys}
    self.assertNotIn("params-decoder-layers_0-custom_moe-wi_scale", unq_targets)

    # weight_block_size=None rejected with invalid_rule.
    cfg_noblock = _make_cfg(**{**cfg.__dict__, "weight_block_size": None})
    with self.assertRaises(errors.PlanError) as ctx:
      serving_rules.rollout_layout(
          cfg_noblock, rules.ModelSpec.from_maxtext_config(cfg_noblock), topo, backend="maxtext", src=src
      )
    self.assertEqual(ctx.exception.kind, "invalid_rule")

    # A mixed FP8 trainer -> fp8_moe sampler is not B3 pass-through: no native scale rules, unique targets.
    topo_mixed = serving_rules.Topology.from_config(cfg, kv_tp=4, moe_tp=2, fp8_moe=True, prefuse_moe=True)
    dst_mixed = serving_rules.rollout_layout(cfg, spec, topo_mixed, backend="maxtext", src=src)
    mixed_targets = [t for r in dst_mixed.rules for t in r.target_keys]
    self.assertEqual(len(mixed_targets), len(set(mixed_targets)))
    self.assertEqual(mixed_targets.count("params-decoder-layers_0-custom_moe-wi_scale"), 1)
    self.assertNotIn("params-decoder-layers_0-attn-key-kernel_scale", mixed_targets)
    # The blockwise-only rejection applies to B3 pass-through only; a bfloat16 target is left to build_plan.
    topo_bf16 = serving_rules.Topology.from_config(cfg_noblock, kv_tp=4, moe_tp=2, target_dtype="bfloat16")
    dst_bf16 = serving_rules.rollout_layout(
        cfg_noblock, rules.ModelSpec.from_maxtext_config(cfg_noblock), topo_bf16, backend="maxtext", src=src
    )
    self.assertFalse(any(t.endswith("_scale") for r in dst_bf16.rules for t in r.target_keys))

    # moe_mlp_dim=64 < b=128 <= 2*padded_dim=128 crosses unblocked->blocked threshold -> quant_block_indivisible.
    cfg_cross = _make_cfg(**{**cfg.__dict__, "moe_mlp_dim": 64, "padded_base_moe_mlp_dim": 64})
    with self.assertRaises(errors.PlanError) as ctx:
      serving_rules.rollout_layout(
          cfg_cross,
          rules.ModelSpec.from_maxtext_config(cfg_cross),
          serving_rules.Topology.from_config(cfg_cross, moe_tp=1, prefuse_moe=True),
          backend="maxtext",
          src=src,
      )
    self.assertEqual(ctx.exception.kind, "quant_block_indivisible")

    # Per-shard chunk indivisible by block_size (256 // 4 = 64 % 128 != 0) -> quant_block_indivisible.
    with self.assertRaises(errors.PlanError) as ctx:
      serving_rules.rollout_layout(
          cfg, spec, serving_rules.Topology.from_config(cfg, moe_tp=4), backend="maxtext", src=src
      )
    self.assertEqual(ctx.exception.kind, "quant_block_indivisible")

    # kv_tp indivisible by num_kv_heads -> sharding_indivisible.
    with self.assertRaises(errors.PlanError) as ctx:
      serving_rules.rollout_layout(
          cfg, spec, serving_rules.Topology.from_config(cfg, kv_tp=3, moe_tp=2), backend="maxtext", src=src
      )
    self.assertEqual(ctx.exception.kind, "sharding_indivisible")


class VllmTorchaxRolloutLayoutTest(unittest.TestCase):

  def test_qwen35_moe_torchax_rules_execution_and_error_guards(self):
    cfg = _make_cfg(
        num_decoder_layers=4,
        emb_dim=48,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=16,
        moe_mlp_dim=64,
        num_experts=4,
        shared_experts=1,
        gdn_num_key_heads=4,
        gdn_num_value_heads=8,
        gdn_key_head_dim=16,
        gdn_value_head_dim=16,
        rollout_tensor_parallelism=4,
    )
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    topo = serving_rules.Topology.from_config(cfg, backend="vllm_torchax", tp=4, vllm_attn_dp=1)
    dst = serving_rules.rollout_layout(cfg, spec, topo, backend="vllm_torchax")
    self.assertEqual(dst.names, layout.Names.HF)
    self.assertTrue(dst.expert_axis_grouped)

    # Validate rules form a valid Showcase 3 manifest.
    manifest = {
        "schema_version": ops.SCHEMA_VERSION,
        "rules": [
            {"source_keys": list(r.source_keys), "target_keys": list(r.target_keys), "ops": list(r.ops)}
            for r in dst.rules
        ],
        "tied_keys": [list(p) for p in dst.tied_keys],
        "dropped_keys": list(dst.dropped_keys),
    }
    ops.validate_manifest(manifest)

    # Execute on asymmetric HF weights (emb=48 differs from every out dim) and compare values per shard.
    rng = np.random.default_rng(29)
    emb, shards = 48, 4
    hf_p, vx_p = "model.language_model", "vllm_model.language_model.model"

    def arr(*shape):
      return rng.standard_normal(shape).astype(np.float32)

    hf_w = {
        f"{hf_p}.embed_tokens.weight": arr(128, emb),
        f"{hf_p}.norm.weight": arr(emb),
        "lm_head.weight": arr(128, emb),
    }
    for i in range(4):
      p = f"{hf_p}.layers.{i}"
      hf_w[f"{p}.input_layernorm.weight"] = arr(emb)
      hf_w[f"{p}.post_attention_layernorm.weight"] = arr(emb)
      if i == 3:
        hf_w[f"{p}.self_attn.q_proj.weight"] = arr(128, emb)
        hf_w[f"{p}.self_attn.k_proj.weight"] = arr(32, emb)
        hf_w[f"{p}.self_attn.v_proj.weight"] = arr(32, emb)
        hf_w[f"{p}.self_attn.o_proj.weight"] = arr(emb, 64)
        hf_w[f"{p}.self_attn.q_norm.weight"] = arr(16)
        hf_w[f"{p}.self_attn.k_norm.weight"] = arr(16)
      else:
        hf_w[f"{p}.linear_attn.in_proj_qkv.weight"] = arr(256, emb)
        hf_w[f"{p}.linear_attn.in_proj_z.weight"] = arr(128, emb)
        hf_w[f"{p}.linear_attn.in_proj_b.weight"] = arr(8, emb)
        hf_w[f"{p}.linear_attn.in_proj_a.weight"] = arr(8, emb)
        hf_w[f"{p}.linear_attn.out_proj.weight"] = arr(emb, 128)
        hf_w[f"{p}.linear_attn.conv1d.weight"] = arr(256, 1, 4)
        hf_w[f"{p}.linear_attn.A_log"] = arr(8)
        hf_w[f"{p}.linear_attn.dt_bias"] = arr(8)
        hf_w[f"{p}.linear_attn.norm.weight"] = arr(16)
      hf_w[f"{p}.mlp.gate.weight"] = arr(4, emb)
      hf_w[f"{p}.mlp.experts.gate_proj.weight"] = arr(4, 64, emb)
      hf_w[f"{p}.mlp.experts.up_proj.weight"] = arr(4, 64, emb)
      hf_w[f"{p}.mlp.experts.down_proj.weight"] = arr(4, emb, 64)
      hf_w[f"{p}.mlp.shared_expert.gate_proj.weight"] = arr(64, emb)
      hf_w[f"{p}.mlp.shared_expert.up_proj.weight"] = arr(64, emb)
      hf_w[f"{p}.mlp.shared_expert.down_proj.weight"] = arr(emb, 64)
      hf_w[f"{p}.mlp.shared_expert_gate.weight"] = arr(1, emb)

    vx_out = _run_layout_rules(dst.rules, hf_w)

    # Full attention: KV heads repeat consecutively 2 -> 4 (one per shard), then per-shard [q | k | v].
    l3, v3 = f"{hf_p}.layers.3", f"{vx_p}.layers.3"
    k_rep, v_rep = (
        np.repeat(hf_w[f"{l3}.self_attn.{name}_proj.weight"].reshape(2, 16, emb), 2, axis=0).reshape(64, emb)
        for name in ("k", "v")
    )
    np.testing.assert_array_equal(
        vx_out[f"{v3}.self_attn.qkv_proj.weight"],
        _interleave_rows([hf_w[f"{l3}.self_attn.q_proj.weight"], k_rep, v_rep], shards),
    )
    np.testing.assert_array_equal(vx_out[f"{v3}.self_attn.o_proj.weight"], hf_w[f"{l3}.self_attn.o_proj.weight"].T)

    # GDN: in_proj_qkv splits into [q=64, k=64, v=128] rows, then per-shard [q | k | v | z] and [b | a].
    l0, v0 = f"{hf_p}.layers.0", f"{vx_p}.layers.0"
    gdn_qkv = hf_w[f"{l0}.linear_attn.in_proj_qkv.weight"]
    gdn_q, gdn_k, gdn_v = gdn_qkv[:64], gdn_qkv[64:128], gdn_qkv[128:]
    np.testing.assert_array_equal(
        vx_out[f"{v0}.linear_attn.in_proj_qkvz.weight"],
        _interleave_rows([gdn_q, gdn_k, gdn_v, hf_w[f"{l0}.linear_attn.in_proj_z.weight"]], shards),
    )
    np.testing.assert_array_equal(
        vx_out[f"{v0}.linear_attn.in_proj_ba.weight"],
        _interleave_rows(
            [hf_w[f"{l0}.linear_attn.in_proj_b.weight"], hf_w[f"{l0}.linear_attn.in_proj_a.weight"]], shards
        ),
    )
    np.testing.assert_array_equal(
        vx_out[f"{v0}.linear_attn.out_proj.weight"], hf_w[f"{l0}.linear_attn.out_proj.weight"].T
    )

    # Routed w13: each of 4 TP shards holds [gate chunk | up chunk], every 16-wide chunk zero-padded to 128 lanes.
    gate = hf_w[f"{l0}.mlp.experts.gate_proj.weight"].transpose(0, 2, 1)
    up = hf_w[f"{l0}.mlp.experts.up_proj.weight"].transpose(0, 2, 1)
    w13_ref = np.zeros((4, emb, 1024), dtype=np.float32)
    for s in range(shards):
      w13_ref[:, :, 256 * s : 256 * s + 16] = gate[:, :, 16 * s : 16 * (s + 1)]
      w13_ref[:, :, 256 * s + 128 : 256 * s + 144] = up[:, :, 16 * s : 16 * (s + 1)]
    np.testing.assert_array_equal(vx_out[f"{v0}.mlp.experts.routed_experts.w13_weight"], w13_ref)
    np.testing.assert_array_equal(
        vx_out[f"{v0}.mlp.experts.routed_experts.w2_weight"],
        hf_w[f"{l0}.mlp.experts.down_proj.weight"].transpose(0, 2, 1),
    )
    np.testing.assert_array_equal(
        vx_out[f"{v0}.mlp.shared_expert.gate_up_proj.weight"],
        _interleave_rows(
            [hf_w[f"{l0}.mlp.shared_expert.gate_proj.weight"], hf_w[f"{l0}.mlp.shared_expert.up_proj.weight"]], shards
        ),
    )
    np.testing.assert_array_equal(
        vx_out[f"{v0}.mlp.shared_expert.down_proj.weight"], hf_w[f"{l0}.mlp.shared_expert.down_proj.weight"].T
    )

    # Untransposed weights stay exact.
    for name in (
        "linear_attn.conv1d.weight",
        "linear_attn.A_log",
        "linear_attn.dt_bias",
        "mlp.gate.weight",
        "mlp.shared_expert_gate.weight",
    ):
      np.testing.assert_array_equal(vx_out[f"{v0}.{name}"], hf_w[f"{l0}.{name}"])
    np.testing.assert_array_equal(vx_out[f"{vx_p}.embed_tokens.weight"], hf_w[f"{hf_p}.embed_tokens.weight"])
    np.testing.assert_array_equal(vx_out["vllm_model.language_model.lm_head.weight"], hf_w["lm_head.weight"])

    # Tied embeddings emit tied_keys pair instead of lm_head rule.
    cfg_tied = _make_cfg(**{**cfg.__dict__, "logits_via_embedding": True})
    dst_tied = serving_rules.rollout_layout(
        cfg_tied, rules.ModelSpec.from_maxtext_config(cfg_tied), topo, backend="vllm_torchax"
    )
    self.assertEqual(
        dst_tied.tied_keys,
        (("vllm_model.language_model.model.embed_tokens.weight", "vllm_model.language_model.lm_head.weight"),),
    )

    # Error rejections: B3 FP8 -> dtype_mismatch; fp8_moe / dense / dp_attn without attn_dp -> invalid_rule.
    cfg_fp8 = _make_cfg(
        weight_dtype="float8_e4m3fn",
        weight_block_size=128,
        emb_dim=256,
        mlp_dim=256,
        moe_mlp_dim=256,
        head_dim=256,
        gdn_key_head_dim=128,
        gdn_value_head_dim=128,
    )
    with self.assertRaises(errors.PlanError) as ctx:
      serving_rules.rollout_layout(cfg_fp8, rules.ModelSpec.from_maxtext_config(cfg_fp8), topo, backend="vllm_torchax")
    self.assertEqual(ctx.exception.kind, "dtype_mismatch")

    for bad_cfg, bad_topo in (
        (cfg, serving_rules.Topology.from_config(cfg, backend="vllm_torchax", fp8_moe=True)),
        (_make_cfg(num_experts=1), topo),
        (_make_cfg(decoder_block="llama2"), topo),
        (
            cfg,
            serving_rules.Topology.from_config(
                cfg, backend="vllm_torchax", vllm_enable_dp_attention=True, vllm_attn_dp=None
            ),
        ),
    ):
      with self.assertRaises(errors.PlanError) as ctx:
        serving_rules.rollout_layout(
            bad_cfg, rules.ModelSpec.from_maxtext_config(bad_cfg), bad_topo, backend="vllm_torchax"
        )
      self.assertEqual(ctx.exception.kind, "invalid_rule")

    # vllm_torch requires dst_rule RPC and is never served by serving_rules.rollout_layout.
    with self.assertRaises(errors.PlanError) as ctx:
      serving_rules.rollout_layout(cfg, spec, topo, backend="vllm_torch")
    self.assertEqual(ctx.exception.kind, "invalid_rule")


if __name__ == "__main__":
  absltest.main()
