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

"""Tests for Qwen3.5 family rules against golden src_rule JSONs."""

import dataclasses
import json
import os
import types
import unittest

from absl.testing import absltest

from maxtext.weights import errors
from maxtext.weights import layout
from maxtext.weights import models
from maxtext.weights import rules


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


class Qwen35RegistryAndParityTest(unittest.TestCase):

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
