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

"""Tests for Qwen3.5 family rules, static registry, legacy parity, and golden src_rule JSONs."""

import dataclasses
import json
import os
import re
import types
import unittest

from absl.testing import absltest
import numpy as np

from maxtext import weights
from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.weights import errors
from maxtext.weights import layout
from maxtext.weights import models
from maxtext.weights import ops
from maxtext.weights import rules
from maxtext.weights.models import qwen3_5


def _scaled_qwen35_cfg(
    model_name: str,
    *,
    num_experts: int = 1,
    weight_dtype: str = "bfloat16",
    weight_block_size: int | None = None,
    use_multimodal: bool = False,
    scan_layers: bool = False,
    num_decoder_layers: int = 4,
):
  """Returns a scaled-down Qwen3.5 config namespace; FP8 variants use block-aligned dims."""
  is_fp8 = weight_dtype == "float8_e4m3fn"
  return types.SimpleNamespace(
      model_name=model_name,
      decoder_block="qwen3_5",
      num_decoder_layers=num_decoder_layers,
      emb_dim=256 if is_fp8 else 64,
      num_query_heads=4,
      num_kv_heads=2,
      head_dim=256,
      mlp_dim=256 if is_fp8 else 128,
      moe_mlp_dim=256 if is_fp8 else 64,
      vocab_size=256,
      num_experts=num_experts,
      shared_experts=1 if num_experts > 1 else 0,
      logits_via_embedding=False,
      inhomogeneous_layer_cycle_interval=4,
      param_scan_axis=1,
      scan_layers=scan_layers,
      weight_dtype=weight_dtype,
      weight_block_size=weight_block_size,
      gdn_num_key_heads=2,
      gdn_num_value_heads=4,
      gdn_key_head_dim=128 if is_fp8 else 16,
      gdn_value_head_dim=128 if is_fp8 else 16,
      gdn_conv_kernel_dim=4,
      use_multimodal=use_multimodal,
      num_hidden_layers_for_vit=2 if use_multimodal else 0,
      hidden_size_for_vit=32,
      intermediate_size_for_vit=64,
      num_attention_heads_for_vit=4,
      out_hidden_size_for_vit=256 if is_fp8 else 64,
      spatial_merge_size_for_vit=2,
      patch_size_for_vit=4,
      temporal_patch_size_for_vit=2,
      num_channels_for_vit=3,
  )


def _hf_cfg_dict(cfg):
  """Returns the minimal HF config dict that the legacy param_mapping hooks read."""
  d = {
      "text_config": {
          "hidden_size": cfg.emb_dim,
          "num_hidden_layers": cfg.num_decoder_layers,
          "num_experts": cfg.num_experts,
          "linear_num_key_heads": cfg.gdn_num_key_heads,
          "linear_num_value_heads": cfg.gdn_num_value_heads,
          "linear_key_head_dim": cfg.gdn_key_head_dim,
          "linear_value_head_dim": cfg.gdn_value_head_dim,
      },
      "quantization_config": {"weight_block_size": cfg.weight_block_size or 128},
  }
  if cfg.use_multimodal:
    d["vision_config"] = {"depth": cfg.num_hidden_layers_for_vit, "hidden_size": cfg.hidden_size_for_vit}
  return d


def _run_manifest(manifest, state):
  """Executes manifest rules on `state` with NumPy and returns the non-temporary outputs."""
  tmp: dict[str, ops.Array] = {}
  out: dict[str, ops.Array] = {}
  for r in manifest["rules"]:
    inputs = tuple(tmp.pop(k) if k.startswith(ops.TMP_KEY_PREFIX) else state[k] for k in r["source_keys"])
    outs = ops.execute(r["ops"], np, inputs)
    for k, v in zip(r["target_keys"], outs, strict=True):
      if k.startswith(ops.TMP_KEY_PREFIX):
        tmp[k] = v
      else:
        out[k] = v
  assert not tmp, f"Dangling tmp keys: {tmp.keys()}"
  return out


def _scan_stack(layers):
  """Stacks per-layer arrays as nnx_scan does: stack on axis 0, then move it to param_scan_axis=1 if rank allows."""
  stacked = np.stack(layers, axis=0)
  return np.moveaxis(stacked, 0, 1) if stacked.ndim > 1 else stacked


def _nest(flat):
  """Rebuilds the nested parameter tree from `-`-delimited flat MaxText keys."""
  tree: dict = {}
  for key, value in flat.items():
    *parents, leaf = key.split("-")
    node = tree
    for part in parents:
      node = node.setdefault(part, {})
    node[leaf] = value
  return tree


def _make_unscanned_mt_weights(cfg, rng):
  """Returns random per-layer (unscanned) MaxText weights for every key the Qwen3.5 rules map."""
  emb, nq, nkv, hd = cfg.emb_dim, cfg.num_query_heads, cfg.num_kv_heads, cfg.head_dim
  hk, hv, dk, dv = cfg.gdn_num_key_heads, cfg.gdn_num_value_heads, cfg.gdn_key_head_dim, cfg.gdn_value_head_dim
  qkvz_out = 2 * hk * dk + 2 * hv * dv
  conv_c = 2 * hk * dk + hv * dv
  is_fp8 = cfg.weight_dtype == "float8_e4m3fn"
  b = cfg.weight_block_size or 128

  def sdim(d):
    return d if d < b else d // b

  def arr(*shape):
    return rng.standard_normal(shape).astype(np.float32)

  w = {
      "params-token_embedder-embedding": arr(cfg.vocab_size, emb),
      "params-decoder-decoder_norm-scale": arr(emb),
      "params-decoder-logits_dense-kernel": arr(emb, cfg.vocab_size),
  }
  for i in range(cfg.num_decoder_layers):
    p = f"params-decoder-layers_{i}"
    w[f"{p}-input_layernorm-scale"] = arr(emb)
    w[f"{p}-post_attention_layernorm-scale"] = arr(emb)
    if (i + 1) % cfg.inhomogeneous_layer_cycle_interval == 0:
      w[f"{p}-attention-attention-query-kernel"] = arr(emb, nq, 2 * hd)
      w[f"{p}-attention-attention-key-kernel"] = arr(emb, nkv, hd)
      w[f"{p}-attention-attention-value-kernel"] = arr(emb, nkv, hd)
      w[f"{p}-attention-attention-out-kernel"] = arr(nq * hd, emb)
      w[f"{p}-attention-attention-query_norm-scale"] = arr(hd)
      w[f"{p}-attention-attention-key_norm-scale"] = arr(hd)
      if is_fp8:
        w[f"{p}-attention-attention-query-kernel_scale"] = arr(sdim(emb), sdim(nq), sdim(2 * hd))
        w[f"{p}-attention-attention-key-kernel_scale"] = arr(sdim(emb), sdim(nkv), sdim(hd))
        w[f"{p}-attention-attention-value-kernel_scale"] = arr(sdim(emb), sdim(nkv), sdim(hd))
        w[f"{p}-attention-attention-out-kernel_scale"] = arr(sdim(nq * hd), sdim(emb))
    else:
      w[f"{p}-attention-in_proj_qkvz-kernel"] = arr(emb, qkvz_out)
      w[f"{p}-attention-in_proj_ba-kernel"] = arr(emb, 2 * hv)
      w[f"{p}-attention-conv1d-kernel"] = arr(cfg.gdn_conv_kernel_dim, 1, conv_c)
      w[f"{p}-attention-A_log"] = arr(hv)
      w[f"{p}-attention-dt_bias"] = arr(hv)
      w[f"{p}-attention-norm-rms_norm-scale"] = arr(dv)
      w[f"{p}-attention-out_proj-kernel"] = arr(hv * dv, emb)
      if is_fp8:
        w[f"{p}-attention-in_proj_qkvz-kernel_scale"] = arr(sdim(emb), qkvz_out // b)
        w[f"{p}-attention-out_proj-kernel_scale"] = arr(sdim(hv * dv), sdim(emb))

    if cfg.num_experts > 1:
      e, moe = cfg.num_experts, cfg.moe_mlp_dim
      w[f"{p}-mlp-routed_experts-gate-kernel"] = arr(emb, e)
      w[f"{p}-mlp-shared_expert-wi_0-kernel"] = arr(emb, moe)
      w[f"{p}-mlp-shared_expert-wi_1-kernel"] = arr(emb, moe)
      w[f"{p}-mlp-shared_expert-wo-kernel"] = arr(moe, emb)
      w[f"{p}-mlp-shared_expert_gate-kernel"] = arr(emb, 1)
      w[f"{p}-mlp-routed_experts-wi_0"] = arr(e, emb, moe)
      w[f"{p}-mlp-routed_experts-wi_1"] = arr(e, emb, moe)
      w[f"{p}-mlp-routed_experts-wo"] = arr(e, moe, emb)
      if is_fp8:
        w[f"{p}-mlp-shared_expert-wi_0-kernel_scale"] = arr(sdim(emb), sdim(moe))
        w[f"{p}-mlp-shared_expert-wi_1-kernel_scale"] = arr(sdim(emb), sdim(moe))
        w[f"{p}-mlp-shared_expert-wo-kernel_scale"] = arr(sdim(moe), sdim(emb))
        w[f"{p}-mlp-routed_experts-wi_0_scale"] = arr(e, sdim(emb), sdim(moe))
        w[f"{p}-mlp-routed_experts-wi_1_scale"] = arr(e, sdim(emb), sdim(moe))
        w[f"{p}-mlp-routed_experts-wo_scale"] = arr(e, sdim(moe), sdim(emb))
    else:
      w[f"{p}-mlp-wi_0-kernel"] = arr(emb, cfg.mlp_dim)
      w[f"{p}-mlp-wi_1-kernel"] = arr(emb, cfg.mlp_dim)
      w[f"{p}-mlp-wo-kernel"] = arr(cfg.mlp_dim, emb)

  if cfg.use_multimodal:
    v_enc = "params-vision_encoder-Qwen3_5MoeVisionEncoder_0"
    v_proj = "params-vision_encoder-Qwen3_5MoeVisionProjector_0"
    v_hs, v_heads, v_inter = cfg.hidden_size_for_vit, cfg.num_attention_heads_for_vit, cfg.intermediate_size_for_vit
    v_hd = v_hs // v_heads
    w[f"{v_enc}-patch_embed-proj-kernel"] = arr(
        cfg.temporal_patch_size_for_vit, cfg.patch_size_for_vit, cfg.patch_size_for_vit, cfg.num_channels_for_vit, v_hs
    )
    w[f"{v_enc}-patch_embed-proj-bias"] = arr(v_hs)
    w[f"{v_enc}-pos_embed_interpolate-pos_embed"] = arr(16, v_hs)
    for j in range(cfg.num_hidden_layers_for_vit):
      b_p = f"{v_enc}-blocks_{j}"
      w[f"{b_p}-ln1-scale"] = arr(v_hs)
      w[f"{b_p}-ln1-bias"] = arr(v_hs)
      w[f"{b_p}-ln2-scale"] = arr(v_hs)
      w[f"{b_p}-ln2-bias"] = arr(v_hs)
      for proj in ("query", "key", "value"):
        w[f"{b_p}-attn-attn-{proj}-kernel"] = arr(v_hs, v_heads, v_hd)
        w[f"{b_p}-attn-attn-{proj}-bias"] = arr(v_heads, v_hd)
      w[f"{b_p}-attn-attn-out-kernel"] = arr(v_heads, v_hd, v_hs)
      w[f"{b_p}-attn-attn-out-bias"] = arr(v_hs)
      w[f"{b_p}-mlp-kernel"] = arr(v_hs, v_inter)
      w[f"{b_p}-mlp-bias"] = arr(v_inter)
      w[f"{b_p}-mlp_out-kernel"] = arr(v_inter, v_hs)
      w[f"{b_p}-mlp_out-bias"] = arr(v_hs)
    merge_in = v_hs * (cfg.spatial_merge_size_for_vit**2)
    w[f"{v_proj}-merger-ln_q-scale"] = arr(v_hs)
    w[f"{v_proj}-merger-ln_q-bias"] = arr(v_hs)
    w[f"{v_proj}-merger-mlp_0-kernel"] = arr(merge_in, merge_in)
    w[f"{v_proj}-merger-mlp_0-bias"] = arr(merge_in)
    w[f"{v_proj}-merger-mlp_2-kernel"] = arr(merge_in, cfg.out_hidden_size_for_vit)
    w[f"{v_proj}-merger-mlp_2-bias"] = arr(cfg.out_hidden_size_for_vit)
  return w


class Qwen35RegistryAndParityTest(unittest.TestCase):

  def test_static_registry_and_alias_test_configs(self):
    expected_models = (
        "qwen3.5-9b",
        "qwen3.5-35b-a3b",
        "qwen3.5-35b-a3b-fp8",
        "qwen3.5-35b-fp8",
        "qwen3.5-397b-a17b",
        "qwen3.5-397b-a17b-fp8",
    )
    for name in expected_models:
      self.assertTrue(weights.has_rules(name), name)
    self.assertFalse(weights.has_rules("unknown-model"))
    self.assertNotIn("qwen3.5-35b-fp8", qwen3_5.QWEN3_5_MOE_FAMILY.test_configs)
    with self.assertRaisesRegex(KeyError, "qwen3.5-9b"):
      weights.rules_for("unknown-model", rules.ModelSpec.from_maxtext_config(_scaled_qwen35_cfg("qwen3.5-9b")))
    # Per-tensor FP8 (no weight_block_size) has no blockwise scale layout and is rejected up front.
    per_tensor_fp8 = rules.ModelSpec.from_maxtext_config(
        _scaled_qwen35_cfg("qwen3.5-35b-a3b-fp8", num_experts=4, weight_dtype="float8_e4m3fn")
    )
    with self.assertRaises(errors.PlanError) as ctx:
      weights.rules_for("qwen3.5-35b-a3b-fp8", per_tensor_fp8)
    self.assertEqual(ctx.exception.kind, "invalid_rule")

  def test_scanned_from_params_src_rule_matches_unscanned_hf_output(self):
    cycle, blocks = 4, 2
    cfg = _scaled_qwen35_cfg("qwen3.5-35b-a3b", num_experts=4, scan_layers=True, num_decoder_layers=cycle * blocks)
    fam_rules = weights.rules_for("qwen3.5-35b-a3b", rules.ModelSpec.from_maxtext_config(cfg))
    per_layer = _make_unscanned_mt_weights(cfg, np.random.default_rng(5))
    unscanned_src = layout.Layout(
        names=layout.Names.MAXTEXT,
        leaves={k: layout.LeafSpec(v.shape, v.dtype) for k, v in per_layer.items()},
        expert_axis_grouped=True,
    )
    hf_ref = _run_manifest(weights.src_rule(fam_rules, unscanned_src, allow_extensions=False), per_layer)

    # Re-store the same weights as scanned containers: slots 0..2 under local_layers, slot 3 under global_layer.
    layer_re = re.compile(r"^params-decoder-layers_(\d+)-(.+)$")
    stored = {k: v for k, v in per_layer.items() if layer_re.match(k) is None}
    by_layer: dict[int, dict[str, np.ndarray]] = {}
    for key, value in per_layer.items():
      if (m := layer_re.match(key)) is not None:
        by_layer.setdefault(int(m.group(1)), {})[m.group(2)] = value
    for sub in by_layer[cycle - 1]:
      stored[f"params-decoder-layers-global_layer-{sub}"] = _scan_stack(
          [by_layer[b * cycle + cycle - 1][sub] for b in range(blocks)]
      )
    for sub in by_layer[0]:
      stored[f"params-decoder-layers-local_layers-{sub}"] = _scan_stack(
          [_scan_stack([by_layer[b * cycle + s][sub] for s in range(cycle - 1)]) for b in range(blocks)]
      )

    src = layout.Layout.from_params(cfg, _nest(stored))
    assert src.leaves is not None
    self.assertEqual(set(src.leaves), set(stored))
    self.assertGreater(len(src.rules), 0)
    hf_scanned = _run_manifest(weights.src_rule(fam_rules, src, allow_extensions=False), stored)
    self.assertEqual(set(hf_scanned), set(hf_ref))
    for key, ref in hf_ref.items():
      np.testing.assert_array_equal(hf_scanned[key], ref, err_msg=key)

  def test_dense_moe_fp8_round_trip_and_legacy_hook_parity(self):
    cases = [
        ("qwen3.5-9b", 1, "bfloat16", None),
        ("qwen3.5-35b-a3b", 4, "bfloat16", None),
        ("qwen3.5-35b-a3b-fp8", 4, "float8_e4m3fn", 128),
    ]
    for model_name, num_experts, wd, bs in cases:
      cfg = _scaled_qwen35_cfg(model_name, num_experts=num_experts, weight_dtype=wd, weight_block_size=bs)
      spec = rules.ModelSpec.from_maxtext_config(cfg)
      fam_rules = weights.rules_for(model_name, spec)
      rng = np.random.default_rng(42)
      mt_weights = _make_unscanned_mt_weights(cfg, rng)
      src = layout.Layout(
          names=layout.Names.MAXTEXT,
          leaves={k: layout.LeafSpec(v.shape, v.dtype) for k, v in mt_weights.items()},
          expert_axis_grouped=True if num_experts > 1 else None,
      )
      manifest = weights.src_rule(fam_rules, src, allow_extensions=False)
      ops.validate_manifest(manifest)
      inv = ops.invert_manifest(manifest)

      hf_out = _run_manifest(manifest, mt_weights)
      mt_roundtrip = _run_manifest(inv, hf_out)
      self.assertEqual(set(mt_roundtrip), set(mt_weights), model_name)
      for k, orig in mt_weights.items():
        np.testing.assert_array_equal(mt_roundtrip[k], orig, err_msg=f"{model_name}:{k}")

      # Parity against legacy param_mapping hooks on key transforms.
      legacy_hooks = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_HOOK_FN(
          _hf_cfg_dict(cfg), cfg, scan_layers=False, saving_to_hf=True
      )
      qkvz_ref = legacy_hooks["params-decoder-layers_0-attention-in_proj_qkvz-kernel"](
          mt_weights["params-decoder-layers_0-attention-in_proj_qkvz-kernel"]
      )
      np.testing.assert_array_equal(hf_out["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"], qkvz_ref[0])
      np.testing.assert_array_equal(hf_out["model.language_model.layers.0.linear_attn.in_proj_z.weight"], qkvz_ref[1])

      ba_ref = legacy_hooks["params-decoder-layers_0-attention-in_proj_ba-kernel"](
          mt_weights["params-decoder-layers_0-attention-in_proj_ba-kernel"]
      )
      np.testing.assert_array_equal(hf_out["model.language_model.layers.0.linear_attn.in_proj_b.weight"], ba_ref[0])
      np.testing.assert_array_equal(hf_out["model.language_model.layers.0.linear_attn.in_proj_a.weight"], ba_ref[1])

      if num_experts > 1 and wd != "float8_e4m3fn":
        gate_up_ref = legacy_hooks[
            ("params-decoder-layers_0-mlp-routed_experts-wi_0", "params-decoder-layers_0-mlp-routed_experts-wi_1")
        ](
            (
                mt_weights["params-decoder-layers_0-mlp-routed_experts-wi_0"],
                mt_weights["params-decoder-layers_0-mlp-routed_experts-wi_1"],
            )
        )
        canonical_gate_up = np.concatenate(
            [
                hf_out["model.language_model.layers.0.mlp.experts.gate_proj.weight"],
                hf_out["model.language_model.layers.0.mlp.experts.up_proj.weight"],
            ],
            axis=1,
        )
        np.testing.assert_array_equal(canonical_gate_up, gate_up_ref)
        down_ref = legacy_hooks["params-decoder-layers_0-mlp-routed_experts-wo"](
            mt_weights["params-decoder-layers_0-mlp-routed_experts-wo"]
        )
        np.testing.assert_array_equal(hf_out["model.language_model.layers.0.mlp.experts.down_proj.weight"], down_ref)
      if wd == "float8_e4m3fn":
        qkvz_s_ref = legacy_hooks["params-decoder-layers_0-attention-in_proj_qkvz-kernel_scale"](
            mt_weights["params-decoder-layers_0-attention-in_proj_qkvz-kernel_scale"]
        )
        np.testing.assert_array_equal(
            hf_out["model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv"], qkvz_s_ref[0]
        )
        np.testing.assert_array_equal(
            hf_out["model.language_model.layers.0.linear_attn.in_proj_z.weight_scale_inv"], qkvz_s_ref[1]
        )

  def test_multimodal_vision_parity_and_inactive_vision_drops(self):
    cfg = _scaled_qwen35_cfg("qwen3.5-35b-a3b", num_experts=4, use_multimodal=True)
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    fam_rules = weights.rules_for("qwen3.5-35b-a3b", spec)
    vision_rules = [r for r in fam_rules if getattr(r, "tower", "language") == "vision"]
    self.assertGreater(len(vision_rules), 0)

    rng = np.random.default_rng(77)
    mt_weights = _make_unscanned_mt_weights(cfg, rng)
    src = layout.Layout(
        names=layout.Names.MAXTEXT,
        leaves={k: layout.LeafSpec(v.shape, v.dtype) for k, v in mt_weights.items()},
        expert_axis_grouped=True,
    )
    manifest = weights.src_rule(fam_rules, src, allow_extensions=False)
    ops.validate_manifest(manifest)
    inv = ops.invert_manifest(manifest)
    hf_out = _run_manifest(manifest, mt_weights)
    mt_back = _run_manifest(inv, hf_out)
    for k, orig in mt_weights.items():
      np.testing.assert_array_equal(mt_back[k], orig, err_msg=k)

    # Verify legacy to_maxtext parity on HF -> MaxText direction across vision ops.
    legacy_to_mt = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_HOOK_FN(
        _hf_cfg_dict(cfg), cfg, scan_layers=False, saving_to_hf=False
    )
    v_enc = "params-vision_encoder-Qwen3_5MoeVisionEncoder_0"
    v_proj = "params-vision_encoder-Qwen3_5MoeVisionProjector_0"
    qkv_hf = hf_out["model.visual.blocks.0.attn.qkv.weight"]
    qkv_bias_hf = hf_out["model.visual.blocks.0.attn.qkv.bias"]
    for proj in ("query", "key", "value"):
      mt_k = f"{v_enc}-blocks_0-attn-attn-{proj}-kernel"
      np.testing.assert_array_equal(mt_back[mt_k], legacy_to_mt[mt_k](qkv_hf, mt_weights[mt_k].shape))
      mt_b = f"{v_enc}-blocks_0-attn-attn-{proj}-bias"
      np.testing.assert_array_equal(mt_back[mt_b], legacy_to_mt[mt_b](qkv_bias_hf, mt_weights[mt_b].shape))
    for mt_k, hf_k in (
        (f"{v_enc}-patch_embed-proj-kernel", "model.visual.patch_embed.proj.weight"),
        (f"{v_enc}-blocks_0-attn-attn-out-kernel", "model.visual.blocks.0.attn.proj.weight"),
        (f"{v_enc}-blocks_0-mlp-kernel", "model.visual.blocks.0.mlp.linear_fc1.weight"),
        (f"{v_proj}-merger-mlp_0-kernel", "model.visual.merger.linear_fc1.weight"),
    ):
      np.testing.assert_array_equal(mt_back[mt_k], legacy_to_mt[mt_k](hf_out[hf_k], mt_weights[mt_k].shape), err_msg=mt_k)

    # Invalid vision dims raise PlanError("invalid_rule") instead of ZeroDivisionError or silent truncation.
    for bad_hs, bad_heads in ((0, 4), (32, 0), (30, 4)):
      bad_spec = dataclasses.replace(spec, vision_hidden_size=bad_hs, vision_num_heads=bad_heads)
      with self.assertRaises(errors.PlanError) as ctx:
        weights.rules_for("qwen3.5-35b-a3b", bad_spec)
      self.assertEqual(ctx.exception.kind, "invalid_rule")

    # Inactive vision drops when use_multimodal=False and hf_vision_layers is populated.
    cfg_text = _scaled_qwen35_cfg("qwen3.5-35b-a3b", num_experts=4, use_multimodal=False)
    spec_inactive = rules.ModelSpec.from_configs(cfg_text, hf_cfg={"vision_config": {"depth": 2}})
    inactive_rules = weights.rules_for("qwen3.5-35b-a3b", spec_inactive)
    drops = [r for r in inactive_rules if isinstance(r, rules.Drop)]
    self.assertTrue(any(d.side is layout.Names.HF and d.name == "model.visual.blocks.1.attn.qkv.weight" for d in drops))
    self.assertTrue(any(d.side is layout.Names.MAXTEXT and d.name == f"{v_enc}-blocks_1-mlp-kernel" for d in drops))
    self.assertTrue(all(d.optional for d in drops))
    # Inactive drops must name exactly the keys the active vision rules map, so the two templates cannot drift.
    active_mt: set[str] = set()
    active_hf: set[str] = set()
    for r in vision_rules:
      if isinstance(r, rules.WeightRenaming):
        active_mt.add(r.maxtext)
        active_hf.add(r.hf)
      elif isinstance(r, rules.WeightConverter):
        active_mt.update(r.maxtext)
        active_hf.update(r.hf)
    self.assertEqual({d.name for d in drops if d.side is layout.Names.MAXTEXT}, active_mt)
    self.assertEqual({d.name for d in drops if d.side is layout.Names.HF}, active_hf)

  def test_golden_src_rule_manifests_match_committed_testdata(self):
    testdata_dir = os.path.join(os.path.dirname(__file__), "testdata")
    update_dir = os.environ.get("UPDATE_QWEN35_GOLDENS_DIR")
    for model_name, num_experts in (("qwen3.5-9b", 1), ("qwen3.5-35b-a3b", 4)):
      cfg = _scaled_qwen35_cfg(model_name, num_experts=num_experts)
      spec = rules.ModelSpec.from_maxtext_config(cfg)
      src = layout.Layout(
          names=layout.Names.MAXTEXT,
          leaves=None,
          expert_axis_grouped=True if num_experts > 1 else None,
      )
      got = rules.src_rule(models.rules_for(model_name, spec), src, allow_extensions=False)
      if update_dir:
        out_path = os.path.join(update_dir, f"{model_name}.src_rule.json")
        with open(out_path, "w", encoding="utf-8") as f:
          json.dump(got, f, indent=2, sort_keys=True)
          f.write("\n")
        continue
      golden_path = os.path.join(testdata_dir, f"{model_name}.src_rule.json")
      with open(golden_path, encoding="utf-8") as f:
        expected = json.load(f)
      self.assertEqual(got, expected, f"Golden mismatch for {model_name}")

  def test_dynamic_hf_prefix_vocab_unpad_and_three_key_moe(self):
    cfg = _scaled_qwen35_cfg("qwen3.5-35b-a3b", num_experts=4)
    spec = dataclasses.replace(
        rules.ModelSpec.from_configs(cfg, hf_cfg={"text_config": {"vocab_size": 240}}),
        hf_prefix="model",
    )
    src = layout.Layout(names=layout.Names.MAXTEXT, leaves=None, expert_axis_grouped=True)
    manifest = rules.src_rule(models.rules_for("qwen3.5-35b-a3b", spec), src, allow_extensions=False)
    by_target = {r["target_keys"][0]: r for r in manifest["rules"] if len(r["target_keys"]) == 1}
    self.assertEqual(by_target["model.embed_tokens.weight"]["ops"], [{"unpad": {"axis": 0, "sizes": [0, 16]}}])
    self.assertEqual(
        by_target["lm_head.weight"]["ops"],
        [{"transpose": {"axes": [1, 0]}}, {"unpad": {"axis": 0, "sizes": [0, 16]}}],
    )
    for proj in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
      self.assertIn(f"model.layers.0.mlp.experts.{proj}", by_target)
    self.assertNotIn("model.layers.0.mlp.experts.gate_up_proj", by_target)

    # Verify numerical unpad/re-pad parity and 2D per-expert expansion on real weights.
    mt_weights = _make_unscanned_mt_weights(cfg, np.random.default_rng(11))
    mt_weights["params-token_embedder-embedding"][240:, :] = 0.0
    mt_weights["params-decoder-logits_dense-kernel"][:, 240:] = 0.0
    src_with_leaves = layout.Layout(
        names=layout.Names.MAXTEXT,
        leaves={k: layout.LeafSpec(v.shape, v.dtype) for k, v in mt_weights.items()},
        expert_axis_grouped=True,
    )
    manifest_2d = weights.src_rule(
        models.rules_for("qwen3.5-35b-a3b", spec), src_with_leaves, allow_extensions=False, expert_axis_grouped=False
    )
    self.assertFalse(manifest_2d["expert_axis_grouped"])
    hf_out = _run_manifest(manifest_2d, mt_weights)
    self.assertEqual(hf_out["model.embed_tokens.weight"].shape, (240, cfg.emb_dim))
    self.assertEqual(hf_out["lm_head.weight"].shape, (240, cfg.emb_dim))
    for e in range(4):
      np.testing.assert_array_equal(
          hf_out[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"],
          mt_weights["params-decoder-layers_0-mlp-routed_experts-wi_0"][e].T,
      )
    restored = _run_manifest(ops.invert_manifest(manifest_2d), hf_out)
    for k, orig in mt_weights.items():
      np.testing.assert_array_equal(restored[k], orig, err_msg=k)

  def test_dense_fp8_emits_mlp_scale_rules(self):
    cfg = _scaled_qwen35_cfg("qwen3.5-9b", weight_dtype="float8_e4m3fn", weight_block_size=128)
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    src = layout.Layout(names=layout.Names.MAXTEXT, leaves=None)
    manifest = rules.src_rule(models.rules_for("qwen3.5-9b", spec), src, allow_extensions=False)
    by_target = {r["target_keys"][0]: r for r in manifest["rules"] if len(r["target_keys"]) == 1}
    mlp_scales = [k for k in by_target if ".mlp." in k and k.endswith(".weight_scale_inv")]
    self.assertEqual(len(mlp_scales), 12)  # 3 projections x 4 layers.
    for mt_key, hf_key in (("wi_0", "gate_proj"), ("wi_1", "up_proj"), ("wo", "down_proj")):
      rule = by_target[f"model.language_model.layers.3.mlp.{hf_key}.weight_scale_inv"]
      self.assertEqual(rule["source_keys"], [f"params-decoder-layers_3-mlp-{mt_key}-kernel_scale"])
      self.assertEqual(rule["ops"], [{"transpose": {"axes": [1, 0]}}])

  def test_fp8_full_attention_rejects_head_blocking_that_disagrees_with_hf(self):
    # head_dim=64 < block 128 keeps a (2, 2, 64) key scale, but HF blocks k_proj (128, 256) into (1, 2).
    cfg = _scaled_qwen35_cfg("qwen3.5-35b-a3b", num_experts=4, weight_dtype="float8_e4m3fn", weight_block_size=128)
    cfg.head_dim = 64
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    with self.assertRaises(errors.PlanError) as ctx:
      models.rules_for("qwen3.5-35b-a3b", spec)
    self.assertEqual(ctx.exception.kind, "quant_block_indivisible")
    self.assertEqual(len(ctx.exception.problems), 1)
    self.assertIn("key/value scale", ctx.exception.problems[0])


if __name__ == "__main__":
  absltest.main()
