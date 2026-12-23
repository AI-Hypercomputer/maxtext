# Copyright 2023–2026 Google LLC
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

"""Tests for selective-layer weight-only N:M sparsity."""

import re
import types
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np
import qwix

from maxtext.checkpoint_conversion.utils import utils as conversion_utils
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
from maxtext.utils import sparsity_utils
from tests.utils.test_helpers import get_test_config_path

_RULE_2_4 = sparsity_utils.NMSparsityRule(n=2, m=4)
# Smallest valid fully-MoE overrides for the test config.
_MOE_OVERRIDES = ("num_experts=4", "num_experts_per_tok=2", "base_mlp_dim=32", "base_moe_mlp_dim=32")


def _config(*overrides):
  return pyconfig.initialize(
      ["", get_test_config_path(), *overrides],
      run_name="weight_sparsity_test",
      enable_checkpointing=False,
      skip_jax_distributed_system=True,
  )


def _sparsity_config(*overrides):
  return _config("weight_sparsity_n=2", "weight_sparsity_m=4", "use_qwix_quantization=true", *overrides)


def _fake_config(**kwargs):
  """A minimal config namespace for helpers that only read a few fields."""
  defaults = {
      "weight_sparsity_n": 2,
      "weight_sparsity_m": 4,
      "quantization": "",
      "scan_layers": False,
      "weight_sparsity_layers": "",
      "weight_sparsity_mlp_layers": "",
      "weight_sparsity_attn_layers": "",
      "weight_sparsity_experts_only": False,
      "hidden_size_per_layer_input": 0,
      "weight_sparsity_experts_only_layers": "",
      "weight_sparsity_fp8_qat": False,
      "weight_sparsity_fp8_qat_rounding": "convert",
      "num_decoder_layers": 4,
      "decoder_block": "default",
  }
  defaults.update(kwargs)
  return types.SimpleNamespace(**defaults)


class ParseLayerSpecTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("single", "3", [3]),
      ("range", "0-2", [0, 1, 2]),
      ("mixed", "0-1, 3,5-6", [0, 1, 3, 5, 6]),
  )
  def test_valid(self, spec, expected):
    self.assertEqual(sparsity_utils.parse_layer_spec(spec, num_layers=8), expected)

  @parameterized.named_parameters(
      ("not_a_number", "a", "expected indices or ranges"),
      ("empty_element", "0,,2", "expected indices or ranges"),
      ("descending_range", "3-1", "descending"),
      ("unordered", "4,2", "ascending and non-overlapping"),
      ("overlapping", "0-3,2-5", "ascending and non-overlapping"),
      ("out_of_range", "0-8", "out of range"),
  )
  def test_invalid(self, spec, error):
    with self.assertRaisesRegex(ValueError, error):
      sparsity_utils.parse_layer_spec(spec, num_layers=8)

  def test_unset_selects_all_layers(self):
    self.assertIsNone(sparsity_utils.get_sparse_layer_indices(_fake_config()))

  def test_scanned_layers_rejected(self):
    with self.assertRaisesRegex(ValueError, "scan_layers=False"):
      sparsity_utils.get_sparse_layer_indices(_fake_config(weight_sparsity_layers="0", scan_layers=True))

  @parameterized.named_parameters(
      ("both_explicit", {"weight_sparsity_mlp_layers": "0-2", "weight_sparsity_attn_layers": "0,2"}, ([0, 1, 2], [0, 2])),
      ("mlp_only", {"weight_sparsity_mlp_layers": "1,3"}, ([1, 3], [])),
      ("attn_only", {"weight_sparsity_attn_layers": "0"}, ([], [0])),
      ("fallback_all_layers", {}, (None, None)),
      ("fallback_whole_layers", {"weight_sparsity_layers": "0,2"}, ([0, 2], [0, 2])),
      ("fallback_all_layers_experts_only", {"weight_sparsity_experts_only": True}, (None, [])),
      (
          "fallback_whole_layers_experts_only",
          {"weight_sparsity_layers": "0,2", "weight_sparsity_experts_only": True},
          ([0, 2], []),
      ),
  )
  def test_get_sparse_submodule_layer_indices(self, cfg_kwargs, expected):
    self.assertEqual(sparsity_utils.get_sparse_submodule_layer_indices(_fake_config(**cfg_kwargs)), expected)

  @parameterized.named_parameters(
      ("mlp_scanned", {"weight_sparsity_mlp_layers": "0", "scan_layers": True}),
      ("attn_scanned", {"weight_sparsity_attn_layers": "0", "scan_layers": True}),
  )
  def test_submodule_indices_scanned_layers_rejected(self, cfg_kwargs):
    with self.assertRaisesRegex(ValueError, "scan_layers=False"):
      sparsity_utils.get_sparse_submodule_layer_indices(_fake_config(**cfg_kwargs))

  @parameterized.named_parameters(
      ("unset", {}, []),
      ("explicit", {"weight_sparsity_experts_only_layers": "1-2,4"}, [1, 2, 4]),
  )
  def test_get_sparse_experts_only_layer_indices(self, cfg_kwargs, expected):
    self.assertEqual(
        sparsity_utils.get_sparse_experts_only_layer_indices(_fake_config(num_decoder_layers=6, **cfg_kwargs)),
        expected,
    )

  def test_experts_only_layer_indices_scanned_layers_rejected(self):
    with self.assertRaisesRegex(ValueError, "scan_layers=False"):
      sparsity_utils.get_sparse_experts_only_layer_indices(
          _fake_config(weight_sparsity_experts_only_layers="0", scan_layers=True)
      )


class HfParamSelectionTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("dense_mlp", "model.layers.1.mlp.down_proj.weight", None, False, True),
      ("gemma4_attention", "model.language_model.layers.1.self_attn.q_proj.weight", None, False, True),
      ("qwen3_omni_text_mlp", "thinker.model.layers.1.mlp.down_proj.weight", None, False, True),
      ("qwen3_omni_visual", "thinker.visual.blocks.0.attn.proj.weight", None, False, False),
      ("qwen3_omni_audio", "thinker.audio_tower.layers.0.fc1.weight", None, False, False),
      ("kimi_k3_expert", "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight", None, True, True),
      ("llama4_mm_attention", "language_model.model.layers.1.self_attn.q_proj.weight", None, False, True),
      ("deepseek_v4_expert", "layers.1.ffn.experts.0.w1.weight", None, True, True),
      ("unselected_layer", "model.layers.2.mlp.down_proj.weight", {0, 1}, False, False),
      ("selected_layer", "model.layers.1.mlp.down_proj.weight", {0, 1}, False, True),
      ("embedding", "model.language_model.embed_tokens.weight", None, False, False),
      ("lm_head", "lm_head.weight", None, False, False),
      ("vision_tower", "model.vision_tower.encoder.layers.1.self_attn.q_proj.linear.weight", None, False, False),
      ("vision_model", "vision_model.encoder.layers.1.self_attn.q_proj.weight", None, False, False),
      ("gemma4_router", "model.language_model.layers.1.router.proj.weight", None, False, False),
      ("mixtral_style_router", "model.layers.1.mlp.gate.weight", None, False, False),
      ("shared_expert_gate", "model.layers.1.mlp.shared_expert_gate.weight", None, False, False),
      ("expert_bias_2d", "model.layers.1.mlp.experts.gate_up_proj_bias", None, True, False),
      ("dot_bias", "model.layers.1.self_attn.q_proj.bias", None, False, False),
      ("kimi_k3_kda_conv1d", "language_model.model.layers.1.self_attn.q_conv1d.weight", None, False, False),
      ("weight_scale_inv", "model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv", None, True, False),
      ("deepseek_v4_tid2eid", "layers.1.ffn.gate.tid2eid", None, False, False),
      ("deepseek_v4_compressor_ape", "layers.1.attn.compressor.ape", None, False, False),
      ("deepseek_v4_engram_embed", "layers.1.engram.embed.weight", None, False, False),
      ("deepseek_v41_engram_q_weight", "layers.1.engram.q_weight", None, False, False),
      ("deepseek_v41_engram_k_weight", "layers.1.engram.k_weight", None, False, False),
      ("deepseek_v4_hc_attn_fn", "layers.1.hc_attn_fn", None, False, False),
      ("deepseek_v4_hc_ffn_fn", "layers.1.hc_ffn_fn", None, False, False),
      ("deepseek_v4_attn_wo_a", "layers.1.attn.wo_a.weight", None, False, False),
      ("hy4_hc_attn_pre_fn", "model.layers.1.hc_attn_layer.hc_pre.hc_fn", None, False, False),
      ("hy4_hc_mlp_pre_fn", "model.layers.1.hc_mlp_layer.hc_pre.hc_fn", None, False, False),
      ("qwen38_ple_ngram_embed", "model.layers.1.ple.ple_embedding.ngram_embedding.weight", None, False, False),
      ("gate_proj_is_not_router", "model.layers.1.mlp.gate_proj.weight", None, False, True),
      ("experts_only_dense", "model.layers.1.mlp.down_proj.weight", None, True, False),
      ("experts_only_latent_down", "model.layers.1.mlp.latent_down.weight", None, True, False),
      (
          "experts_only_kimi_k3_routed_down_proj",
          "language_model.model.layers.1.block_sparse_moe.routed_expert_down_proj.weight",
          None,
          True,
          False,
      ),
      ("experts_only_shared_experts", "model.layers.1.mlp.shared_experts.down_proj.weight", None, True, False),
      ("experts_only_fused_experts", "model.language_model.layers.1.experts.gate_up_proj", None, True, True),
      ("experts_only_split_experts", "model.layers.1.mlp.experts.3.down_proj.weight", None, True, True),
      ("ple_gate_skipped", "model.language_model.layers.1.per_layer_input_gate.weight", None, False, False),
      ("ple_proj_skipped", "model.language_model.layers.1.per_layer_projection.weight", None, False, False),
  )
  def test_selection(self, hf_path, target_layers, experts_only, expected):
    self.assertEqual(sparsity_utils.is_sparsifiable_hf_param(hf_path, target_layers, experts_only), expected)

  def test_scan_layers_excludes_top_level_ple_weights(self):
    path = "model.layers.0.ple.proj.weight"
    with self.subTest(scan_layers=False):
      self.assertTrue(sparsity_utils.is_sparsifiable_hf_param(path, None, False, scan_layers=False))
    with self.subTest(scan_layers=True):
      self.assertFalse(sparsity_utils.is_sparsifiable_hf_param(path, None, False, scan_layers=True))

  @parameterized.named_parameters(
      ("default_linear", "model.layers.0.mlp.down_proj.weight", "default", -1),
      ("gpt_oss_expert_str", "model.layers.0.mlp.experts.gate_up_proj", "gpt_oss", 1),
      ("gpt_oss_expert_enum", "model.layers.0.mlp.experts.gate_up_proj", config_types.DecoderBlockType.GPT_OSS, 1),
      ("gpt_oss_non_expert", "model.layers.0.self_attn.q_proj.weight", "gpt_oss", -1),
  )
  def test_hf_param_sparsity_axis(self, hf_path, decoder_block, expected_axis):
    self.assertEqual(sparsity_utils.hf_param_sparsity_axis(hf_path, decoder_block), expected_axis)

  @parameterized.named_parameters(
      ("mlp_selected", "model.language_model.layers.5.mlp.gate_proj.weight", False, {5}, {0}, True),
      ("self_attn_unselected", "model.language_model.layers.5.self_attn.q_proj.weight", False, {5}, {0}, False),
      ("self_attn_selected", "model.language_model.layers.0.self_attn.q_proj.weight", False, {5}, {0}, True),
      ("attention_selected", "model.layers.0.attention.q_proj.weight", False, {5}, {0}, True),
      ("deepseek_v4_attn_selected", "layers.0.attn.q_proj.weight", False, {5}, {0}, True),
      ("qwen3_next_linear_attn_selected", "model.layers.0.linear_attn.in_proj_qkv.weight", False, {5}, {0}, True),
      ("experts_selected", "layers.1.ffn.experts.0.w1.weight", False, {1}, {0}, True),
      ("deepseek_v4_ffn_shared_selected", "layers.1.ffn.shared_experts.w1.weight", False, {1}, {0}, True),
      ("deepseek_v4_ffn_shared_experts_only_skipped", "layers.1.ffn.shared_experts.w1.weight", True, {1}, {0}, False),
      (
          "kimi_k3_block_sparse_moe_shared_selected",
          "model.layers.1.block_sparse_moe.shared_experts.w1.weight",
          False,
          {1},
          {0},
          True,
      ),
      (
          "kimi_k3_block_sparse_moe_shared_experts_only_skipped",
          "model.layers.1.block_sparse_moe.shared_experts.w1.weight",
          True,
          {1},
          {0},
          False,
      ),
      ("mlp_experts_only_routed", "model.language_model.layers.1.experts.gate_up_proj", True, {1}, set(), True),
      ("mlp_experts_only_dense_skipped", "model.layers.1.mlp.down_proj.weight", True, {1}, set(), False),
      ("mlp_experts_only_shared_skipped", "model.layers.1.mlp.shared_experts.down_proj.weight", True, {1}, set(), False),
      (
          "mlp_experts_only_unselected_layer",
          "model.language_model.layers.2.experts.gate_up_proj",
          True,
          {1},
          set(),
          False,
      ),
      ("attn_experts_only_skipped", "model.layers.0.self_attn.q_proj.weight", True, {1}, {0}, False),
      ("unmatched_submodule_skipped", "model.layers.0.other_proj.weight", False, {0}, {0}, False),
  )
  def test_hybrid_submodule_selection(self, hf_path, experts_only, mlp_layers, attn_layers, expected):
    actual = sparsity_utils.is_sparsifiable_hf_param(
        hf_path, None, experts_only, mlp_layers=mlp_layers, attn_layers=attn_layers
    )
    self.assertEqual(actual, expected)

  @parameterized.named_parameters(
      ("hybrid_whole_attn", "model.language_model.layers.0.self_attn.q_proj.weight", {0}, {2}, True),
      ("hybrid_whole_shared", "model.language_model.layers.0.mlp.shared_experts.down_proj.weight", {0}, {2}, True),
      ("hybrid_whole_experts", "model.language_model.layers.0.experts.gate_up_proj", {0}, {2}, True),
      ("hybrid_eo_attn_skipped", "model.language_model.layers.2.self_attn.q_proj.weight", {0}, {2}, False),
      ("hybrid_eo_shared_skipped", "model.language_model.layers.2.mlp.shared_experts.down_proj.weight", {0}, {2}, False),
      ("hybrid_eo_mlp_skipped", "model.language_model.layers.2.mlp.down_proj.weight", {0}, {2}, False),
      ("hybrid_eo_fused_experts", "model.language_model.layers.2.experts.gate_up_proj", {0}, {2}, True),
      ("hybrid_eo_split_experts", "model.layers.2.mlp.experts.3.down_proj.weight", {0}, {2}, True),
      ("hybrid_eo_router_skipped", "model.language_model.layers.2.router.proj.weight", {0}, {2}, False),
      ("hybrid_eo_gate_skipped", "model.layers.2.mlp.gate.weight", {0}, {2}, False),
      ("hybrid_unselected_skipped", "model.language_model.layers.1.experts.gate_up_proj", {0}, {2}, False),
      ("eo_only_other_layer_attn", "model.language_model.layers.0.self_attn.q_proj.weight", None, {2}, False),
      ("eo_only_other_layer_experts", "model.language_model.layers.0.experts.gate_up_proj", None, {2}, False),
      ("eo_only_selected_experts", "model.language_model.layers.2.experts.gate_up_proj", None, {2}, True),
      ("eo_only_selected_shared", "model.language_model.layers.2.mlp.shared_experts.down_proj.weight", None, {2}, False),
  )
  def test_hybrid_whole_and_experts_only_layers_selection(self, hf_path, target_layers, eo_layers, expected):
    actual = sparsity_utils.is_sparsifiable_hf_param(hf_path, target_layers, False, experts_only_layers=eo_layers)
    self.assertEqual(actual, expected)


class WeightOnlySparsityRuleTest(parameterized.TestCase):

  def test_no_rules_without_sparsity(self):
    config = _config("use_qwix_quantization=true")
    self.assertIsNone(quantizations.get_quantization_rule(config))
    self.assertIsNone(quantizations.get_qt_provider(config))

  def test_maybe_quantize_model_noop_without_sparsity_or_quantization(self):
    config = _config("use_qwix_quantization=true")
    sentinel = object()
    self.assertIs(quantizations.maybe_quantize_model(sentinel, config), sentinel)

  def test_all_layers(self):
    config = _sparsity_config()
    router_rule, rule = quantizations.get_quantization_rule(config)
    self.assertEqual(router_rule.module_path, r".*/(gate(/linear)?|shared_expert_gate|router)$")
    self.assertIsNone(router_rule.rhs_sparsity_rule)
    self.assertEqual(rule.module_path, "decoder/.*layers.*")
    self.assertEqual(rule.op_names, ("dot_general", "gmm"))
    self.assertIsNone(rule.weight_qtype)
    self.assertIsNone(rule.act_qtype)
    self.assertEqual(rule.rhs_sparsity_rule, _RULE_2_4)
    self.assertIsInstance(quantizations.get_qt_provider(config), quantizations.WeightSparsityProvider)

  def test_weight_sparsity_layers(self):
    config = _sparsity_config("scan_layers=false", "base_num_decoder_layers=4", "weight_sparsity_layers=0,2-3")
    rule = quantizations.get_quantization_rule(config)[-1]
    self.assertEqual(rule.module_path, "decoder/layers(?:_|/(?:layers/)?)(0|2|3)/.*")
    self.assertTrue(re.fullmatch(rule.module_path, "decoder/layers_2/mlp/wi_0"))
    self.assertTrue(re.fullmatch(rule.module_path, "decoder/layers/2/mlp/wi_0"))
    self.assertTrue(re.fullmatch(rule.module_path, "decoder/layers/layers/2/mlp/wi_0"))
    self.assertIsNone(re.fullmatch(rule.module_path, "decoder/layers_1/mlp/wi_0"))
    self.assertIsNone(re.fullmatch(rule.module_path, "decoder/layers/layers/1/mlp/wi_0"))
    self.assertIsNone(re.fullmatch(rule.module_path, "decoder/layers_20/mlp/wi_0"))
    self.assertIsNone(re.fullmatch(rule.module_path, "decoder/layers/layers/20/mlp/wi_0"))

  def test_experts_only(self):
    config = _sparsity_config(*_MOE_OVERRIDES, "weight_sparsity_experts_only=true")
    self.assertEqual(quantizations.get_quantization_rule(config)[-1].op_names, ("gmm",))

  def test_hybrid_submodule_rules_and_ple_exclusion(self):
    config = _sparsity_config(
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "hidden_size_per_layer_input=16",
        "vocab_size_per_layer_input=64",
        "weight_sparsity_mlp_layers=0-2",
        "weight_sparsity_attn_layers=0,2",
    )
    rules = quantizations.get_quantization_rule(config)
    self.assertLen(rules, 4)
    with self.subTest(name="router_rule"):
      # pylint: disable-next=protected-access
      self.assertEqual(rules[0].module_path, quantizations._get_router_proj_unquantized_rule().module_path)
      self.assertIsNone(rules[0].rhs_sparsity_rule)
    with self.subTest(name="ple_rule"):
      self.assertEqual(rules[1].module_path, r"decoder/.*per_layer_(input_gate|projection).*")
      self.assertIsNone(rules[1].rhs_sparsity_rule)
    with self.subTest(name="mlp_rule_matches_legacy_m3_and_moe"):
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers_0/mlp/wi_0"))
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers/1/mlp/wi_0"))
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers/layers/1/mlp/wi_0"))
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers_1/mlp_local/wi_0"))
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers_1/moe_block/wi_0"))
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers_2/MoeBlock_0"))
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers_2/MoeBlock_0/wo"))
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers_1/DeepSeekMoeBlock_0/MoeBlock_0/wi_0"))
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers_2/GptOssMlp"))
      self.assertIsNotNone(re.fullmatch(rules[2].module_path, "decoder/layers_2/GptOssMlp/wi_0"))
      self.assertIsNone(re.fullmatch(rules[2].module_path, "decoder/layers_2/MoeBlock_0_extra"))
      self.assertIsNone(re.fullmatch(rules[2].module_path, "decoder/layers_3/mlp/wi_0"))
      self.assertIsNone(re.fullmatch(rules[2].module_path, "decoder/layers/layers/3/mlp/wi_0"))
    with self.subTest(name="attn_rule_matches_legacy_m3_and_variants"):
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers_0/self_attention_local/query"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers_2/self_attention_global/out"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers/0/self_attention/query"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers/layers/0/self_attention/query"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers_2/GptOssAttention/query"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers_0/attention/query"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers_0/kda/q_proj"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers_0/self_attn/q_proj"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers/2/self_attn/o_proj"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers/layers/2/self_attn/o_proj"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers_0/linear_attn/in_proj_qkvz"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers/2/linear_attn/out_proj"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers/layers/2/linear_attn/out_proj"))
      self.assertIsNone(re.fullmatch(rules[3].module_path, "decoder/layers_1/self_attention/query"))
      self.assertIsNone(re.fullmatch(rules[3].module_path, "decoder/layers_1/self_attn/q_proj"))
      self.assertIsNone(re.fullmatch(rules[3].module_path, "decoder/layers_1/linear_attn/in_proj_qkvz"))
      self.assertIsNone(re.fullmatch(rules[3].module_path, "decoder/layers/layers/1/self_attn/q_proj"))

  @parameterized.named_parameters(
      ("deepseek", "deepseek"),
      ("glm5", "glm5"),
  )
  def test_deepseek_and_glm5_submodule_rules(self, decoder_block):
    """Unscanned DeepSeek and GLM-5 map global submodule indices to dense_layers_<i> and moe_layers_<j>."""
    config = _sparsity_config(
        *_MOE_OVERRIDES,
        f"decoder_block={decoder_block}",
        "first_num_dense_layers=1",
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "weight_sparsity_mlp_layers=0-2",
        "weight_sparsity_attn_layers=0,3",
    )
    rules = quantizations.get_quantization_rule(config)
    self.assertLen(rules, 3)
    mlp_rule, attn_rule = rules[1], rules[2]
    with self.subTest(name="mlp_rule"):
      self.assertIsNotNone(re.fullmatch(mlp_rule.module_path, "decoder/dense_layers_0/mlp/wi_0"))
      self.assertIsNotNone(re.fullmatch(mlp_rule.module_path, "decoder/moe_layers_0/DeepSeekMoeBlock_0/MoeBlock_0"))
      self.assertIsNotNone(
          re.fullmatch(mlp_rule.module_path, "decoder/moe_layers_1/DeepSeekMoeBlock_0/shared_experts/wi_0")
      )
      self.assertIsNone(re.fullmatch(mlp_rule.module_path, "decoder/moe_layers_2/DeepSeekMoeBlock_0/MoeBlock_0"))
      self.assertIsNone(re.fullmatch(mlp_rule.module_path, "decoder/layers_0/mlp/wi_0"))
    with self.subTest(name="attn_rule"):
      self.assertIsNotNone(re.fullmatch(attn_rule.module_path, "decoder/dense_layers_0/self_attention/query"))
      self.assertIsNotNone(re.fullmatch(attn_rule.module_path, "decoder/moe_layers_2/self_attention/query"))
      self.assertIsNone(re.fullmatch(attn_rule.module_path, "decoder/moe_layers_0/self_attention/query"))

  @parameterized.named_parameters(
      ("deepseek", "deepseek"),
      ("glm5", "glm5"),
  )
  def test_deepseek_and_glm5_whole_layer_rules(self, decoder_block):
    """Unscanned DeepSeek and GLM-5 map global weight_sparsity_layers to dense_layers_<i> and moe_layers_<j>."""
    config = _sparsity_config(
        *_MOE_OVERRIDES,
        f"decoder_block={decoder_block}",
        "first_num_dense_layers=1",
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "weight_sparsity_layers=0,2",
    )
    rule = quantizations.get_quantization_rule(config)[-1]
    with self.subTest(name="module_path"):
      self.assertEqual(rule.module_path, "decoder/(dense_layers_(0)|moe_layers_(1))/.*")
    with self.subTest(name="matches"):
      self.assertIsNotNone(re.fullmatch(rule.module_path, "decoder/dense_layers_0/mlp/wi_0"))
      self.assertIsNotNone(re.fullmatch(rule.module_path, "decoder/moe_layers_1/DeepSeekMoeBlock_0/MoeBlock_0"))
      self.assertIsNone(re.fullmatch(rule.module_path, "decoder/moe_layers_0/DeepSeekMoeBlock_0/MoeBlock_0"))

  def test_m3_deepseek_keeps_layers_container_rule(self):
    """m3 DeepSeek keeps all layers in `decoder/layers/layers/<i>` rather than split `dense_layers_`/`moe_layers_`."""
    cfg = _fake_config(
        decoder_block=config_types.DecoderBlockType.DEEPSEEK,
        use_m3_model=True,
        first_num_dense_layers=1,
        num_decoder_layers=4,
        weight_sparsity_mlp_layers="0,2",
        weight_sparsity_attn_layers="0",
    )
    # pylint: disable-next=protected-access
    rules = quantizations._get_weight_only_sparsity_rules(cfg)
    self.assertLen(rules, 3)
    mlp_rule, attn_rule = rules[1], rules[2]
    with self.subTest(name="mlp_rule"):
      self.assertIsNotNone(re.fullmatch(mlp_rule.module_path, "decoder/layers/0/mlp/wi_0"))
      self.assertIsNotNone(re.fullmatch(mlp_rule.module_path, "decoder/layers/layers/0/mlp/wi_0"))
      self.assertIsNotNone(re.fullmatch(mlp_rule.module_path, "decoder/layers/layers/2/moe_block/routed_experts"))
      self.assertIsNone(re.fullmatch(mlp_rule.module_path, "decoder/layers/layers/1/moe_block/routed_experts"))
      self.assertIsNone(re.fullmatch(mlp_rule.module_path, "decoder/dense_layers_0/mlp/wi_0"))
    with self.subTest(name="attn_rule"):
      self.assertIsNotNone(re.fullmatch(attn_rule.module_path, "decoder/layers/0/self_attn/q_proj"))
      self.assertIsNotNone(re.fullmatch(attn_rule.module_path, "decoder/layers/layers/0/self_attn/q_proj"))
      self.assertIsNone(re.fullmatch(attn_rule.module_path, "decoder/layers/layers/2/self_attn/q_proj"))

  def test_hybrid_whole_and_experts_only_layers_rules(self):
    config = _sparsity_config(
        *_MOE_OVERRIDES,
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "weight_sparsity_layers=0,3",
        "weight_sparsity_experts_only_layers=1-2",
    )
    rules = quantizations.get_quantization_rule(config)
    self.assertLen(rules, 3)
    whole_rule, eo_rule = rules[1], rules[2]
    with self.subTest(name="router_rule"):
      # pylint: disable-next=protected-access
      self.assertEqual(rules[0].module_path, quantizations._get_router_proj_unquantized_rule().module_path)
      self.assertIsNone(rules[0].rhs_sparsity_rule)
    with self.subTest(name="whole_rule"):
      self.assertEqual(whole_rule.module_path, "decoder/layers(?:_|/(?:layers/)?)(0|3)/.*")
      self.assertEqual(whole_rule.op_names, ("dot_general", "gmm"))
      self.assertIsNotNone(re.fullmatch(whole_rule.module_path, "decoder/layers/0/mlp/wi_0"))
      self.assertIsNotNone(re.fullmatch(whole_rule.module_path, "decoder/layers/layers/0/mlp/wi_0"))
    with self.subTest(name="experts_only_rule"):
      self.assertEqual(eo_rule.module_path, "decoder/layers(?:_|/(?:layers/)?)(1|2)/.*")
      self.assertEqual(eo_rule.op_names, ("gmm",))
      self.assertIsNotNone(re.fullmatch(eo_rule.module_path, "decoder/layers_1/mlp/moe_block/MoeBlock_0"))
      self.assertIsNotNone(re.fullmatch(eo_rule.module_path, "decoder/layers/1/moe_block/wi_0"))
      self.assertIsNotNone(re.fullmatch(eo_rule.module_path, "decoder/layers/layers/1/moe_block/wi_0"))
      self.assertIsNotNone(re.fullmatch(eo_rule.module_path, "decoder/layers_2/GptOssMlp"))
      self.assertIsNone(re.fullmatch(eo_rule.module_path, "decoder/layers_0/mlp/moe_block/MoeBlock_0"))

  @parameterized.named_parameters(
      ("deepseek", "deepseek"),
      ("glm5", "glm5"),
  )
  def test_deepseek_and_glm5_hybrid_experts_only_layers_rules(self, decoder_block):
    """Unscanned DeepSeek and GLM-5 map global indices to dense_layers_<i> and moe_layers_<j>."""
    config = _sparsity_config(
        *_MOE_OVERRIDES,
        f"decoder_block={decoder_block}",
        "first_num_dense_layers=1",
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "weight_sparsity_layers=0,3",
        "weight_sparsity_experts_only_layers=1-2",
    )
    rules = quantizations.get_quantization_rule(config)
    self.assertLen(rules, 3)
    whole_rule, eo_rule = rules[1], rules[2]
    with self.subTest(name="whole_rule"):
      self.assertEqual(whole_rule.module_path, "decoder/(dense_layers_(0)|moe_layers_(2))/.*")
      self.assertEqual(whole_rule.op_names, ("dot_general", "gmm"))
      self.assertIsNotNone(re.fullmatch(whole_rule.module_path, "decoder/dense_layers_0/mlp/wi_0"))
      self.assertIsNotNone(re.fullmatch(whole_rule.module_path, "decoder/moe_layers_2/DeepSeekMoeBlock_0/MoeBlock_0"))
      self.assertIsNone(re.fullmatch(whole_rule.module_path, "decoder/moe_layers_0/DeepSeekMoeBlock_0/MoeBlock_0"))
    with self.subTest(name="experts_only_rule"):
      self.assertEqual(eo_rule.module_path, "decoder/moe_layers_(0|1)/.*")
      self.assertEqual(eo_rule.op_names, ("gmm",))
      self.assertIsNotNone(re.fullmatch(eo_rule.module_path, "decoder/moe_layers_0/DeepSeekMoeBlock_0/MoeBlock_0"))
      self.assertIsNotNone(re.fullmatch(eo_rule.module_path, "decoder/moe_layers_1/DeepSeekMoeBlock_0/MoeBlock_0"))
      self.assertIsNone(re.fullmatch(eo_rule.module_path, "decoder/dense_layers_0/mlp/wi_0"))
      self.assertIsNone(re.fullmatch(eo_rule.module_path, "decoder/moe_layers_2/DeepSeekMoeBlock_0/MoeBlock_0"))

  def test_experts_only_layers_only_rules(self):
    config = _sparsity_config(
        *_MOE_OVERRIDES,
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "weight_sparsity_experts_only_layers=1-2",
    )
    rules = quantizations.get_quantization_rule(config)
    with self.subTest(name="count"):
      self.assertLen(rules, 2)
    with self.subTest(name="eo_rule"):
      self.assertEqual(rules[1].module_path, "decoder/layers(?:_|/(?:layers/)?)(1|2)/.*")
      self.assertEqual(rules[1].op_names, ("gmm",))


class SparsityConfigValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("layers_without_n_m", ("scan_layers=false", "weight_sparsity_layers=0"), "require weight_sparsity_n"),
      ("experts_only_without_n_m", (*_MOE_OVERRIDES, "weight_sparsity_experts_only=true"), "require weight_sparsity_n"),
      (
          "layers_with_quantization",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "quantization=fp8_full",
              "scan_layers=false",
              "weight_sparsity_layers=0",
          ),
          "only supported for weight-only sparsity",
      ),
      (
          "layers_with_scan",
          ("weight_sparsity_n=2", "weight_sparsity_m=4", "use_qwix_quantization=true", "weight_sparsity_layers=0"),
          "requires scan_layers=False",
      ),
      (
          "bad_layer_spec",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "weight_sparsity_layers=3-1",
          ),
          "descending",
      ),
      (
          "layer_out_of_range",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "base_num_decoder_layers=4",
              "weight_sparsity_layers=0-4",
          ),
          "out of range",
      ),
      (
          "experts_only_dense_model",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "weight_sparsity_experts_only=true",
          ),
          "num_experts > 1",
      ),
      ("sparsity_without_qwix", ("weight_sparsity_n=2", "weight_sparsity_m=4"), "use_qwix_quantization=True"),
      ("only_n_set", ("weight_sparsity_n=2", "use_qwix_quantization=true"), "both be set or both be None"),
      ("only_m_set", ("weight_sparsity_m=4", "use_qwix_quantization=true"), "both be set or both be None"),
      (
          "n_not_less_than_m",
          ("weight_sparsity_n=4", "weight_sparsity_m=4", "use_qwix_quantization=true"),
          "0 < weight_sparsity_n < weight_sparsity_m",
      ),
      (
          "n_non_positive",
          ("weight_sparsity_n=0", "weight_sparsity_m=4", "use_qwix_quantization=true"),
          "0 < weight_sparsity_n < weight_sparsity_m",
      ),
      (
          "fused_gmm3d_rejected",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "moe_use_fused_gmm3d=true",
          ),
          "moe_use_fused_gmm3d=True",
      ),
      (
          "unsliced_prefused_wi_rejected",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "prefuse_moe_weights=true",
              "moe_unsliced_prefused_wi=true",
          ),
          "moe_unsliced_prefused_wi=True",
      ),
      (
          "flat_fsdp_weights_rejected",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "moe_flat_fsdp_weights=true",
          ),
          "moe_flat_fsdp_weights=True",
      ),
      (
          "batch_split_schedule_rejected",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "use_batch_split_schedule=true",
          ),
          "use_batch_split_schedule=True",
      ),
      (
          "weight_sparsity_layers_and_mlp_conflict",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "weight_sparsity_layers=0",
              "weight_sparsity_mlp_layers=0",
          ),
          "Cannot set weight_sparsity_layers together",
      ),
      (
          "weight_sparsity_layers_and_attn_conflict",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "weight_sparsity_layers=0",
              "weight_sparsity_attn_layers=0",
          ),
          "Cannot set weight_sparsity_layers together",
      ),
      (
          "weight_sparsity_attn_with_experts_only",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "weight_sparsity_experts_only=true",
              "weight_sparsity_attn_layers=0",
          ),
          "Cannot set weight_sparsity_attn_layers when weight_sparsity_experts_only=True",
      ),
      (
          "weight_sparsity_mlp_with_scan",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "weight_sparsity_mlp_layers=0",
          ),
          "weight_sparsity_mlp_layers requires scan_layers=False",
      ),
      (
          "weight_sparsity_mlp_without_n_m",
          ("scan_layers=false", "weight_sparsity_mlp_layers=0"),
          "require weight_sparsity_n",
      ),
      (
          "weight_sparsity_mlp_with_quantization",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "quantization=fp8_full",
              "scan_layers=false",
              "weight_sparsity_mlp_layers=0",
          ),
          "only supported for weight-only sparsity",
      ),
      (
          "experts_only_layers_without_n_m",
          (*_MOE_OVERRIDES, "scan_layers=false", "weight_sparsity_experts_only_layers=0"),
          "require weight_sparsity_n",
      ),
      (
          "experts_only_layers_with_quantization",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "quantization=fp8_full",
              "scan_layers=false",
              "weight_sparsity_experts_only_layers=0",
          ),
          "only supported for weight-only sparsity",
      ),
      (
          "experts_only_layers_with_scan",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "weight_sparsity_experts_only_layers=0",
          ),
          "requires scan_layers=False",
      ),
      (
          "experts_only_layers_dense_model",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "weight_sparsity_experts_only_layers=0",
          ),
          "num_experts > 1",
      ),
      (
          "experts_only_layers_overlap_weight_sparsity_layers",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "base_num_decoder_layers=4",
              "weight_sparsity_layers=0-2",
              "weight_sparsity_experts_only_layers=2-3",
          ),
          "must be disjoint",
      ),
      (
          "experts_only_layers_with_mlp_conflict",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "weight_sparsity_mlp_layers=0",
              "weight_sparsity_experts_only_layers=1",
          ),
          "Cannot set weight_sparsity_experts_only_layers together",
      ),
      (
          "experts_only_layers_with_attn_conflict",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "weight_sparsity_attn_layers=0",
              "weight_sparsity_experts_only_layers=1",
          ),
          "Cannot set weight_sparsity_experts_only_layers together",
      ),
      (
          "experts_only_layers_with_experts_only_conflict",
          (
              *_MOE_OVERRIDES,
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "scan_layers=false",
              "weight_sparsity_experts_only=true",
              "weight_sparsity_experts_only_layers=0",
          ),
          "Cannot set weight_sparsity_experts_only_layers when weight_sparsity_experts_only=True",
      ),
  )
  def test_invalid(self, overrides, error):
    with self.assertRaisesRegex(ValueError, error):
      _config(*overrides)

  def test_weight_sparsity_layers_int_coercion(self):
    config = _sparsity_config("scan_layers=false", "base_num_decoder_layers=8", "weight_sparsity_layers=5")
    self.assertEqual(config.weight_sparsity_layers, "5")
    self.assertEqual(sparsity_utils.get_sparse_layer_indices(config), [5])

  def test_weight_sparsity_layers_bool_rejected(self):
    with self.assertRaises(ValueError):
      config_types.RLConfig(
          run_name="rl_bool_weight_sparsity_layers",
          model_name="qwen3-4b",
          weight_sparsity_n=2,
          weight_sparsity_m=4,
          use_qwix_quantization=True,
          scan_layers=False,
          weight_sparsity_layers=True,
      )

  @parameterized.named_parameters(
      ("missing_qwix", {"use_qwix_quantization": False}, "use_qwix_quantization=True"),
      (
          "scan_with_weight_sparsity_layers",
          {"scan_layers": True, "weight_sparsity_layers": "0"},
          "requires scan_layers=False",
      ),
      ("experts_only_dense", {"weight_sparsity_experts_only": True}, "num_experts > 1"),
      (
          "weight_sparsity_layers_and_mlp_conflict",
          {"scan_layers": False, "weight_sparsity_layers": "0", "weight_sparsity_mlp_layers": "0"},
          "Cannot set weight_sparsity_layers together",
      ),
      (
          "weight_sparsity_attn_with_experts_only",
          {
              "scan_layers": False,
              "num_experts": 4,
              "num_experts_per_tok": 2,
              "base_mlp_dim": 32,
              "base_moe_mlp_dim": 32,
              "weight_sparsity_experts_only": True,
              "weight_sparsity_attn_layers": "0",
          },
          "Cannot set weight_sparsity_attn_layers when weight_sparsity_experts_only=True",
      ),
      (
          "scan_with_weight_sparsity_mlp_layers",
          {"scan_layers": True, "weight_sparsity_mlp_layers": "0"},
          "weight_sparsity_mlp_layers requires scan_layers=False",
      ),
      (
          "scan_with_weight_sparsity_attn_layers",
          {"scan_layers": True, "weight_sparsity_attn_layers": "0"},
          "weight_sparsity_attn_layers requires scan_layers=False",
      ),
      (
          "experts_only_layers_dense_model",
          {"scan_layers": False, "weight_sparsity_experts_only_layers": "0"},
          "num_experts > 1",
      ),
      (
          "experts_only_layers_overlap",
          {
              "scan_layers": False,
              "num_experts": 4,
              "num_experts_per_tok": 2,
              "base_mlp_dim": 32,
              "base_moe_mlp_dim": 32,
              "weight_sparsity_layers": "0-2",
              "weight_sparsity_experts_only_layers": "2-3",
          },
          "must be disjoint",
      ),
      (
          "experts_only_layers_with_mlp_conflict",
          {
              "scan_layers": False,
              "num_experts": 4,
              "num_experts_per_tok": 2,
              "base_mlp_dim": 32,
              "base_moe_mlp_dim": 32,
              "weight_sparsity_mlp_layers": "0",
              "weight_sparsity_experts_only_layers": "1",
          },
          "Cannot set weight_sparsity_experts_only_layers together",
      ),
      (
          "experts_only_layers_with_attn_conflict",
          {
              "scan_layers": False,
              "num_experts": 4,
              "num_experts_per_tok": 2,
              "base_mlp_dim": 32,
              "base_moe_mlp_dim": 32,
              "weight_sparsity_attn_layers": "0",
              "weight_sparsity_experts_only_layers": "1",
          },
          "Cannot set weight_sparsity_experts_only_layers together",
      ),
      (
          "experts_only_layers_with_experts_only_conflict",
          {
              "scan_layers": False,
              "num_experts": 4,
              "num_experts_per_tok": 2,
              "base_mlp_dim": 32,
              "base_moe_mlp_dim": 32,
              "weight_sparsity_experts_only": True,
              "weight_sparsity_experts_only_layers": "0",
          },
          "Cannot set weight_sparsity_experts_only_layers when weight_sparsity_experts_only=True",
      ),
      (
          "scan_with_weight_sparsity_experts_only_layers",
          {
              "scan_layers": True,
              "num_experts": 4,
              "num_experts_per_tok": 2,
              "base_mlp_dim": 32,
              "base_moe_mlp_dim": 32,
              "weight_sparsity_experts_only_layers": "0",
          },
          "weight_sparsity_experts_only_layers requires scan_layers=False",
      ),
  )
  def test_rl_config_validates_weight_sparsity(self, extra_kwargs, error):
    kwargs = {
        "run_name": "rl_sparsity_test",
        "model_name": "qwen3-4b",
        "weight_sparsity_n": 2,
        "weight_sparsity_m": 4,
        "use_qwix_quantization": True,
        **extra_kwargs,
    }
    with self.assertRaisesRegex(ValueError, error):
      config_types.RLConfig(**kwargs)

  def test_rl_config_submodule_layers_int_coercion(self):
    cfg = config_types.RLConfig(
        run_name="rl_int_submodule_test",
        model_name="qwen3-4b",
        weight_sparsity_n=2,
        weight_sparsity_m=4,
        use_qwix_quantization=True,
        scan_layers=False,
        weight_sparsity_mlp_layers=5,
        weight_sparsity_attn_layers=2,
    )
    with self.subTest(name="mlp_layers"):
      self.assertEqual(cfg.weight_sparsity_mlp_layers, "5")
    with self.subTest(name="attn_layers"):
      self.assertEqual(cfg.weight_sparsity_attn_layers, "2")

  def test_empty_cli_override_coerces_none_to_empty_str(self):
    cfg = _sparsity_config(
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "weight_sparsity_layers=",
        "weight_sparsity_mlp_layers=0-1",
        "weight_sparsity_attn_layers=",
        "weight_sparsity_experts_only_layers=",
    )
    with self.subTest(name="layers"):
      self.assertEqual(cfg.weight_sparsity_layers, "")
    with self.subTest(name="mlp_layers"):
      self.assertEqual(cfg.weight_sparsity_mlp_layers, "0-1")
    with self.subTest(name="attn_layers"):
      self.assertEqual(cfg.weight_sparsity_attn_layers, "")
    with self.subTest(name="experts_only_layers"):
      self.assertEqual(cfg.weight_sparsity_experts_only_layers, "")

  def test_weight_sparsity_experts_only_layers_int_coercion(self):
    moe_cfg = _sparsity_config(
        *_MOE_OVERRIDES,
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "weight_sparsity_layers=0",
        "weight_sparsity_experts_only_layers=2",
    )
    with self.subTest(name="whole_layers"):
      self.assertEqual(moe_cfg.weight_sparsity_layers, "0")
    with self.subTest(name="experts_only_layers"):
      self.assertEqual(moe_cfg.weight_sparsity_experts_only_layers, "2")


class _Dense(nnx.Module):

  def __init__(self, shape, axis, key):
    self.kernel = nnx.Param(jax.random.normal(key, shape))
    self.axis = axis


class _MoE(nnx.Module):
  """Minimal LatentMoE-like block with routers, latent projections, shared MLP, and routed experts."""

  def __init__(self, key):
    keys = jax.random.split(key, 9)
    self.gate = _Dense((8, 4), (-1,), keys[0])
    self.router = _Dense((8, 4), (-1,), keys[4])
    self.shared_expert_gate = _Dense((8, 4), (-1,), keys[5])
    self.latent_down = _Dense((8, 4), (-1,), keys[6])
    self.latent_up = _Dense((4, 8), (-1,), keys[7])
    self.shared_experts = _Dense((8, 8), (-1,), keys[8])
    self.wi_0 = nnx.Param(jax.random.normal(keys[1], (4, 8, 12)))
    self.wi_1 = nnx.Param(jax.random.normal(keys[2], (4, 8, 12)))
    self.wo = nnx.Param(jax.random.normal(keys[3], (4, 12, 8)))


class _Layer(nnx.Module):

  def __init__(self, key):
    keys = jax.random.split(key, 4)
    self.query = _Dense((8, 2, 4), (-1,), keys[0])
    self.out = _Dense((2, 4, 8), (-2, -1), keys[1])
    self.linear_proj = nnx.Linear(8, 4, use_bias=False, rngs=nnx.Rngs(params=keys[3]))
    self.moe = _MoE(keys[2])


class _Decoder(nnx.Module):

  def __init__(self, num_layers, key):
    for i, layer_key in enumerate(jax.random.split(key, num_layers)):
      setattr(self, f"layers_{i}", _Layer(layer_key))


class _Model(nnx.Module):

  def __init__(self, num_layers=3):
    self.decoder = _Decoder(num_layers, jax.random.key(0))


class InitialWeightSparsityTest(parameterized.TestCase):

  def _assert_sparsified(self, actual, original, axis):
    np.testing.assert_array_equal(actual, sparsity_utils.sparsify(original, _RULE_2_4, axis=axis))

  def test_selected_layers_are_sparsified_along_contracting_axis(self):
    model = _Model()
    original = nnx.clone(model)
    count = quantizations.apply_initial_weight_sparsity(
        model, _fake_config(weight_sparsity_layers="0,2", num_decoder_layers=3)
    )
    # Per selected layer: query, out, linear_proj, latent_down, latent_up, shared_experts, wi_0, wi_1, wo = 9.
    self.assertEqual(count, 2 * 9)
    for i in (0, 2):
      layer, orig = getattr(model.decoder, f"layers_{i}"), getattr(original.decoder, f"layers_{i}")
      self._assert_sparsified(layer.query.kernel.get_value(), orig.query.kernel.get_value(), axis=0)
      self._assert_sparsified(layer.out.kernel.get_value(), orig.out.kernel.get_value(), axis=1)
      self._assert_sparsified(layer.linear_proj.kernel.get_value(), orig.linear_proj.kernel.get_value(), axis=0)
      for name in ("wi_0", "wi_1", "wo"):
        self._assert_sparsified(getattr(layer.moe, name).get_value(), getattr(orig.moe, name).get_value(), axis=1)
      # Routers and shared-expert gate are never sparsified.
      np.testing.assert_array_equal(layer.moe.gate.kernel.get_value(), orig.moe.gate.kernel.get_value())
      np.testing.assert_array_equal(layer.moe.router.kernel.get_value(), orig.moe.router.kernel.get_value())
      np.testing.assert_array_equal(
          layer.moe.shared_expert_gate.kernel.get_value(), orig.moe.shared_expert_gate.kernel.get_value()
      )
    # Unselected layers are untouched.
    jax.tree.map(np.testing.assert_array_equal, nnx.state(model.decoder.layers_1), nnx.state(original.decoder.layers_1))

  def test_experts_only_preserves_latent_and_shared_projections(self):
    model = _Model(num_layers=1)
    original = nnx.clone(model)
    count = quantizations.apply_initial_weight_sparsity(model, _fake_config(weight_sparsity_experts_only=True))
    self.assertEqual(count, 3)
    layer, orig = model.decoder.layers_0, original.decoder.layers_0
    self._assert_sparsified(layer.moe.wi_0.get_value(), orig.moe.wi_0.get_value(), axis=1)
    self._assert_sparsified(layer.moe.wi_1.get_value(), orig.moe.wi_1.get_value(), axis=1)
    self._assert_sparsified(layer.moe.wo.get_value(), orig.moe.wo.get_value(), axis=1)
    np.testing.assert_array_equal(layer.query.kernel.get_value(), orig.query.kernel.get_value())
    np.testing.assert_array_equal(layer.moe.latent_down.kernel.get_value(), orig.moe.latent_down.kernel.get_value())
    np.testing.assert_array_equal(layer.moe.latent_up.kernel.get_value(), orig.moe.latent_up.kernel.get_value())
    np.testing.assert_array_equal(layer.moe.shared_experts.kernel.get_value(), orig.moe.shared_experts.kernel.get_value())

  def test_m3_layers_list_path_supported(self):
    """Supports m3-style `decoder/layers/<i>/...` paths in addition to `decoder/layers_<i>/...`."""

    class _M3Decoder(nnx.Module):

      def __init__(self):
        self.layers = nnx.List([_Layer(jax.random.key(0)), _Layer(jax.random.key(1))])

    class _M3Model(nnx.Module):

      def __init__(self):
        self.decoder = _M3Decoder()

    model = _M3Model()
    original = nnx.clone(model)
    count = quantizations.apply_initial_weight_sparsity(
        model, _fake_config(weight_sparsity_layers="1", weight_sparsity_experts_only=True, num_decoder_layers=2)
    )
    self.assertEqual(count, 3)
    self._assert_sparsified(model.decoder.layers[1].moe.wo.get_value(), original.decoder.layers[1].moe.wo.get_value(), 1)
    jax.tree.map(np.testing.assert_array_equal, nnx.state(model.decoder.layers[0]), nnx.state(original.decoder.layers[0]))

  def test_prefused_moe_weights_and_sharding_preserved(self):
    """Sparsifies prefused (wi, wo) expert weights and preserves multi-device NamedSharding."""
    devices = np.array(jax.devices())
    mesh = jax.sharding.Mesh(devices, ("fsdp",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, None))
    num_experts = max(4, len(devices))

    class _PrefusedMoE(nnx.Module):

      def __init__(self):
        wi = jax.device_put(jax.random.normal(jax.random.key(0), (num_experts, 8, 24)), sharding)
        wo = jax.device_put(jax.random.normal(jax.random.key(1), (num_experts, 12, 8)), sharding)
        self.wi = nnx.Param(wi)
        self.wo = nnx.Param(wo)

    class _PrefusedModel(nnx.Module):

      def __init__(self):
        self.decoder = nnx.Module()
        self.decoder.layers_0 = nnx.Module()
        self.decoder.layers_0.moe = _PrefusedMoE()

    model = _PrefusedModel()
    original_wi = model.decoder.layers_0.moe.wi.get_value()
    count = quantizations.apply_initial_weight_sparsity(model, _fake_config(num_decoder_layers=1))
    self.assertEqual(count, 2)
    self._assert_sparsified(model.decoder.layers_0.moe.wi.get_value(), original_wi, axis=1)
    self.assertEqual(model.decoder.layers_0.moe.wi.get_value().sharding, sharding)

  def test_flat_2d_expert_kernel_rejected(self):
    class _FlatMoE(nnx.Module):

      def __init__(self):
        self.wi_0 = nnx.Param(jnp.ones((32, 12)))
        self.wi_1 = nnx.Param(jnp.ones((32, 12)))
        self.wo = nnx.Param(jnp.ones((48, 8)))

    class _FlatModel(nnx.Module):

      def __init__(self):
        self.decoder = nnx.Module()
        self.decoder.layers_0 = nnx.Module()
        self.decoder.layers_0.moe = _FlatMoE()

    with self.assertRaisesRegex(ValueError, r"Expected 3D \[E, in, out\] expert kernel"):
      quantizations.apply_initial_weight_sparsity(_FlatModel(), _fake_config(num_decoder_layers=1))

  def test_zero_matches_warns(self):
    class _EmptyModel(nnx.Module):
      pass

    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      count = quantizations.apply_initial_weight_sparsity(_EmptyModel(), _fake_config())
    self.assertEqual(count, 0)
    self.assertTrue(any("matched 0 kernels" in str(w.message) for w in caught))

  @parameterized.named_parameters(
      ("no_sparsity", {"weight_sparsity_n": None}),
      ("scanned_layers", {"scan_layers": True}),
  )
  def test_noop_without_sparsity_or_with_scanned_layers(self, cfg_kwargs):
    model = _Model(num_layers=1)
    original = nnx.clone(model)
    self.assertEqual(quantizations.apply_initial_weight_sparsity(model, _fake_config(**cfg_kwargs)), 0)
    jax.tree.map(np.testing.assert_array_equal, nnx.state(model), nnx.state(original))

  def test_hybrid_submodule_and_ple_initial_sparsity(self):

    class _SubMod(nnx.Module):
      pass

    class _HybridLayer(nnx.Module):
      """Minimal decoder layer with attention, dense/MoE MLPs, and PLE projections."""

      def __init__(self, key):
        keys = jax.random.split(key, 6)
        self.self_attention = _SubMod()
        self.self_attention.query = _Dense((8, 2, 4), (-1,), keys[0])
        self.mlp = _SubMod()
        self.mlp.wi_0 = _Dense((8, 12), (-1,), keys[1])
        self.DeepSeekMoeBlock_0 = _SubMod()  # pylint: disable=invalid-name
        self.DeepSeekMoeBlock_0.wi_0 = _Dense((8, 12), (-1,), keys[4])
        self.GptOssMlp = _SubMod()  # pylint: disable=invalid-name
        self.GptOssMlp.wi_0 = _Dense((8, 12), (-1,), keys[5])
        self.per_layer_input_gate = _Dense((8, 4), (-1,), keys[2])
        self.per_layer_projection = _Dense((4, 8), (-1,), keys[3])

    class _HybridModel(nnx.Module):

      def __init__(self):
        self.decoder = _SubMod()
        self.decoder.layers_0 = _HybridLayer(jax.random.key(10))
        self.decoder.layers_1 = _HybridLayer(jax.random.key(11))

    model = _HybridModel()
    original = nnx.clone(model)
    cfg = _fake_config(weight_sparsity_mlp_layers="0-1", weight_sparsity_attn_layers="0", num_decoder_layers=2)
    count = quantizations.apply_initial_weight_sparsity(model, cfg)
    # 3 MLP/MoE kernels x 2 layers (6) + self_attention on layer 0 only (1) = 7 kernels; PLE untouched.
    with self.subTest(name="count"):
      self.assertEqual(count, 7)
    with self.subTest(name="layer0_attn_sparse"):
      self._assert_sparsified(
          model.decoder.layers_0.self_attention.query.kernel.get_value(),
          original.decoder.layers_0.self_attention.query.kernel.get_value(),
          axis=0,
      )
    with self.subTest(name="layer1_attn_dense"):
      np.testing.assert_array_equal(
          model.decoder.layers_1.self_attention.query.kernel.get_value(),
          original.decoder.layers_1.self_attention.query.kernel.get_value(),
      )
    with self.subTest(name="layer0_mlp_and_moe_sparse"):
      self._assert_sparsified(
          model.decoder.layers_0.mlp.wi_0.kernel.get_value(),
          original.decoder.layers_0.mlp.wi_0.kernel.get_value(),
          axis=0,
      )
      self._assert_sparsified(
          model.decoder.layers_0.DeepSeekMoeBlock_0.wi_0.kernel.get_value(),
          original.decoder.layers_0.DeepSeekMoeBlock_0.wi_0.kernel.get_value(),
          axis=0,
      )
      self._assert_sparsified(
          model.decoder.layers_0.GptOssMlp.wi_0.kernel.get_value(),
          original.decoder.layers_0.GptOssMlp.wi_0.kernel.get_value(),
          axis=0,
      )
    with self.subTest(name="layer1_mlp_and_moe_sparse"):
      self._assert_sparsified(
          model.decoder.layers_1.mlp.wi_0.kernel.get_value(),
          original.decoder.layers_1.mlp.wi_0.kernel.get_value(),
          axis=0,
      )
      self._assert_sparsified(
          model.decoder.layers_1.DeepSeekMoeBlock_0.wi_0.kernel.get_value(),
          original.decoder.layers_1.DeepSeekMoeBlock_0.wi_0.kernel.get_value(),
          axis=0,
      )
      self._assert_sparsified(
          model.decoder.layers_1.GptOssMlp.wi_0.kernel.get_value(),
          original.decoder.layers_1.GptOssMlp.wi_0.kernel.get_value(),
          axis=0,
      )
    with self.subTest(name="ple_untouched"):
      np.testing.assert_array_equal(
          model.decoder.layers_0.per_layer_input_gate.kernel.get_value(),
          original.decoder.layers_0.per_layer_input_gate.kernel.get_value(),
      )
      np.testing.assert_array_equal(
          model.decoder.layers_0.per_layer_projection.kernel.get_value(),
          original.decoder.layers_0.per_layer_projection.kernel.get_value(),
      )
      np.testing.assert_array_equal(
          model.decoder.layers_1.per_layer_input_gate.kernel.get_value(),
          original.decoder.layers_1.per_layer_input_gate.kernel.get_value(),
      )
      np.testing.assert_array_equal(
          model.decoder.layers_1.per_layer_projection.kernel.get_value(),
          original.decoder.layers_1.per_layer_projection.kernel.get_value(),
      )

  @parameterized.named_parameters(
      ("8l_whole", {"weight_sparsity_layers": "0-3,38-41"}, 48),
      ("16l_whole", {"weight_sparsity_layers": "0-7,34-41"}, 96),
      (
          "26l_mlp_13l_attn",
          {"weight_sparsity_mlp_layers": "0-9,26-41", "weight_sparsity_attn_layers": "0-4,6-7,34,36-40"},
          118,
      ),
      (
          "42l_mlp_13l_attn",
          {"weight_sparsity_mlp_layers": "0-41", "weight_sparsity_attn_layers": "0-4,6-7,34,36-40"},
          166,
      ),
  )
  def test_gemma4_e4b_42l_kernel_counts(self, cfg_kwargs, expected_kernels):
    """Verifies exact kernel counts [48, 96, 118, 166] for 42-layer Gemma 4 E4B (18 KV-shared layers + PLE)."""

    class _SubMod(nnx.Module):
      pass

    class _Gemma4SmallStubLayer(nnx.Module):
      """Minimal Gemma 4 Small decoder layer with optional KV sharing and PLE adapters."""

      def __init__(self, key, *, share_kv: bool):
        keys = jax.random.split(key, 9)
        self.self_attention = _SubMod()
        self.self_attention.query = _Dense((8, 2, 4), (-1,), keys[0])
        if not share_kv:
          self.self_attention.key = _Dense((8, 2, 4), (-1,), keys[1])
          self.self_attention.value = _Dense((8, 2, 4), (-1,), keys[2])
        self.self_attention.out = _Dense((2, 4, 8), (-2, -1), keys[3])
        self.mlp = _SubMod()
        self.mlp.wi_0 = _Dense((8, 12), (-1,), keys[4])
        self.mlp.wi_1 = _Dense((8, 12), (-1,), keys[5])
        self.mlp.wo = _Dense((12, 8), (-1,), keys[6])
        self.per_layer_input_gate = _Dense((8, 4), (-1,), keys[7])
        self.per_layer_projection = _Dense((4, 8), (-1,), keys[8])

    class _Gemma4E4BStubModel(nnx.Module):

      def __init__(self):
        self.decoder = _SubMod()
        for idx, lk in enumerate(jax.random.split(jax.random.key(42), 42)):
          setattr(self.decoder, f"layers_{idx}", _Gemma4SmallStubLayer(lk, share_kv=idx >= 24))

    cfg = _fake_config(num_decoder_layers=42, **cfg_kwargs)
    self.assertEqual(quantizations.apply_initial_weight_sparsity(_Gemma4E4BStubModel(), cfg), expected_kernels)

  def test_m3_self_attn_and_linear_attn_initial_sparsity(self):
    """Initial submodule sparsity masks m3 `self_attn` and `linear_attn` attention submodules."""

    class _SubMod(nnx.Module):
      pass

    class _M3HybridAttnLayer(nnx.Module):
      """Minimal m3 decoder layer with either `self_attn` or `linear_attn` plus `mlp`."""

      def __init__(self, key, *, use_linear_attn: bool):
        keys = jax.random.split(key, 2)
        if use_linear_attn:
          self.linear_attn = _SubMod()
          self.linear_attn.in_proj_qkvz = _Dense((8, 12), (-1,), keys[0])
        else:
          self.self_attn = _SubMod()
          self.self_attn.q_proj = _Dense((8, 12), (-1,), keys[0])
        self.mlp = _SubMod()
        self.mlp.wi_0 = _Dense((8, 12), (-1,), keys[1])

    class _M3HybridModel(nnx.Module):
      """Minimal 2-layer m3 model with `self_attn` on layer 0 and `linear_attn` on layer 1."""

      def __init__(self):
        self.decoder = _SubMod()
        self.decoder.layers_0 = _M3HybridAttnLayer(jax.random.key(31), use_linear_attn=False)
        self.decoder.layers_1 = _M3HybridAttnLayer(jax.random.key(32), use_linear_attn=True)

    model = _M3HybridModel()
    original = nnx.clone(model)
    cfg = _fake_config(
        use_m3_model=True,
        weight_sparsity_mlp_layers="0",
        weight_sparsity_attn_layers="0-1",
        num_decoder_layers=2,
    )
    count = quantizations.apply_initial_weight_sparsity(model, cfg)
    with self.subTest(name="count"):
      self.assertEqual(count, 3)
    with self.subTest(name="layer0_self_attn_sparse"):
      self._assert_sparsified(
          model.decoder.layers_0.self_attn.q_proj.kernel.get_value(),
          original.decoder.layers_0.self_attn.q_proj.kernel.get_value(),
          axis=0,
      )
    with self.subTest(name="layer1_linear_attn_sparse"):
      self._assert_sparsified(
          model.decoder.layers_1.linear_attn.in_proj_qkvz.kernel.get_value(),
          original.decoder.layers_1.linear_attn.in_proj_qkvz.kernel.get_value(),
          axis=0,
      )
    with self.subTest(name="layer0_mlp_sparse"):
      self._assert_sparsified(
          model.decoder.layers_0.mlp.wi_0.kernel.get_value(),
          original.decoder.layers_0.mlp.wi_0.kernel.get_value(),
          axis=0,
      )
    with self.subTest(name="layer1_mlp_dense"):
      np.testing.assert_array_equal(
          model.decoder.layers_1.mlp.wi_0.kernel.get_value(),
          original.decoder.layers_1.mlp.wi_0.kernel.get_value(),
      )

  def test_m3_sequential_layers_initial_sparsity(self):
    """Initial sparsity matches `m3` `nnx.Sequential` paths (`decoder/layers/layers/<i>/...`)."""

    class _SubMod(nnx.Module):
      pass

    class _M3SeqLayer(nnx.Module):
      """Minimal m3 decoder layer inside an `nnx.Sequential` container."""

      def __init__(self, key):
        keys = jax.random.split(key, 2)
        self.self_attn = _SubMod()
        self.self_attn.q_proj = _Dense((8, 12), (-1,), keys[0])
        self.mlp = _SubMod()
        self.mlp.wi_0 = _Dense((8, 12), (-1,), keys[1])

    class _M3SeqModel(nnx.Module):
      """Minimal 2-layer m3 model using `nnx.Sequential` like `Qwen3Decoder` / `DeepSeekV3Decoder`."""

      def __init__(self):
        self.decoder = _SubMod()
        self.decoder.layers = nnx.Sequential(
            _M3SeqLayer(jax.random.key(41)),
            _M3SeqLayer(jax.random.key(42)),
        )

    model = _M3SeqModel()
    original = nnx.clone(model)
    cfg = _fake_config(
        use_m3_model=True,
        decoder_block=config_types.DecoderBlockType.DEEPSEEK,
        first_num_dense_layers=1,
        weight_sparsity_mlp_layers="0",
        weight_sparsity_attn_layers="1",
        num_decoder_layers=2,
    )
    count = quantizations.apply_initial_weight_sparsity(model, cfg)
    with self.subTest(name="count"):
      self.assertEqual(count, 2)
    with self.subTest(name="layer0_mlp_sparse_attn_dense"):
      self._assert_sparsified(
          model.decoder.layers.layers[0].mlp.wi_0.kernel.get_value(),
          original.decoder.layers.layers[0].mlp.wi_0.kernel.get_value(),
          axis=0,
      )
      np.testing.assert_array_equal(
          model.decoder.layers.layers[0].self_attn.q_proj.kernel.get_value(),
          original.decoder.layers.layers[0].self_attn.q_proj.kernel.get_value(),
      )
    with self.subTest(name="layer1_attn_sparse_mlp_dense"):
      self._assert_sparsified(
          model.decoder.layers.layers[1].self_attn.q_proj.kernel.get_value(),
          original.decoder.layers.layers[1].self_attn.q_proj.kernel.get_value(),
          axis=0,
      )
      np.testing.assert_array_equal(
          model.decoder.layers.layers[1].mlp.wi_0.kernel.get_value(),
          original.decoder.layers.layers[1].mlp.wi_0.kernel.get_value(),
      )

  def test_deepseek_submodule_initial_sparsity(self):
    """Initial submodule sparsity resolves `dense_layers_<i>` and `moe_layers_<j>` on unscanned DeepSeek."""

    class _SubMod(nnx.Module):
      pass

    class _DenseLayer(nnx.Module):
      """Minimal DeepSeek dense decoder layer."""

      def __init__(self, key):
        keys = jax.random.split(key, 2)
        self.self_attention = _SubMod()
        self.self_attention.query = _Dense((8, 2, 4), (-1,), keys[0])
        self.mlp = _SubMod()
        self.mlp.wi_0 = _Dense((8, 12), (-1,), keys[1])

    class _DeepSeekMoeLayer(nnx.Module):
      """Minimal DeepSeek MoE decoder layer with shared and routed experts."""

      def __init__(self, key):
        keys = jax.random.split(key, 3)
        self.self_attention = _SubMod()
        self.self_attention.query = _Dense((8, 2, 4), (-1,), keys[0])
        self.DeepSeekMoeBlock_0 = _SubMod()  # pylint: disable=invalid-name
        self.DeepSeekMoeBlock_0.MoeBlock_0 = _MoE(keys[1])  # pylint: disable=invalid-name
        self.DeepSeekMoeBlock_0.shared_experts = _SubMod()
        self.DeepSeekMoeBlock_0.shared_experts.wi_0 = _Dense((8, 12), (-1,), keys[2])

    class _DeepSeekModel(nnx.Module):
      """Minimal 4-layer unscanned DeepSeek model (1 dense + 3 MoE layers)."""

      def __init__(self):
        keys = jax.random.split(jax.random.key(37), 4)
        self.decoder = _SubMod()
        self.decoder.dense_layers_0 = _DenseLayer(keys[0])
        for idx in range(3):
          setattr(self.decoder, f"moe_layers_{idx}", _DeepSeekMoeLayer(keys[idx + 1]))

    base = _DeepSeekModel()
    model = nnx.clone(base)
    cfg = _fake_config(
        decoder_block=config_types.DecoderBlockType.DEEPSEEK,
        first_num_dense_layers=1,
        num_decoder_layers=4,
        weight_sparsity_mlp_layers="0,3",
        weight_sparsity_attn_layers="0,1",
    )
    count = quantizations.apply_initial_weight_sparsity(model, cfg)
    # Layer 0 (dense_layers_0): attn + mlp (2); Layer 1 (moe_layers_0): attn only (1);
    # Layer 2 (moe_layers_1): 0; Layer 3 (moe_layers_2): shared (1) + 3 _MoE dense + 3 routed = 7 -> total 10.
    with self.subTest(name="count"):
      self.assertEqual(count, 10)
    with self.subTest(name="dense_layer0_both_sparse"):
      self._assert_sparsified(
          model.decoder.dense_layers_0.self_attention.query.kernel.get_value(),
          base.decoder.dense_layers_0.self_attention.query.kernel.get_value(),
          axis=0,
      )
      self._assert_sparsified(
          model.decoder.dense_layers_0.mlp.wi_0.kernel.get_value(),
          base.decoder.dense_layers_0.mlp.wi_0.kernel.get_value(),
          axis=0,
      )
    with self.subTest(name="moe_layer0_attn_only"):
      self._assert_sparsified(
          model.decoder.moe_layers_0.self_attention.query.kernel.get_value(),
          base.decoder.moe_layers_0.self_attention.query.kernel.get_value(),
          axis=0,
      )
      np.testing.assert_array_equal(
          model.decoder.moe_layers_0.DeepSeekMoeBlock_0.shared_experts.wi_0.kernel.get_value(),
          base.decoder.moe_layers_0.DeepSeekMoeBlock_0.shared_experts.wi_0.kernel.get_value(),
      )
      np.testing.assert_array_equal(
          model.decoder.moe_layers_0.DeepSeekMoeBlock_0.MoeBlock_0.wi_0.get_value(),
          base.decoder.moe_layers_0.DeepSeekMoeBlock_0.MoeBlock_0.wi_0.get_value(),
      )
    with self.subTest(name="moe_layer1_untouched"):
      jax.tree.map(
          np.testing.assert_array_equal, nnx.state(model.decoder.moe_layers_1), nnx.state(base.decoder.moe_layers_1)
      )
    with self.subTest(name="moe_layer2_mlp_only"):
      np.testing.assert_array_equal(
          model.decoder.moe_layers_2.self_attention.query.kernel.get_value(),
          base.decoder.moe_layers_2.self_attention.query.kernel.get_value(),
      )
      self._assert_sparsified(
          model.decoder.moe_layers_2.DeepSeekMoeBlock_0.shared_experts.wi_0.kernel.get_value(),
          base.decoder.moe_layers_2.DeepSeekMoeBlock_0.shared_experts.wi_0.kernel.get_value(),
          axis=0,
      )
      self._assert_sparsified(
          model.decoder.moe_layers_2.DeepSeekMoeBlock_0.MoeBlock_0.wi_0.get_value(),
          base.decoder.moe_layers_2.DeepSeekMoeBlock_0.MoeBlock_0.wi_0.get_value(),
          axis=1,
      )

  def _build_shared_moe_model(self):
    """Builds a 3-layer stub model with attention, shared experts, and RoutedMoE blocks."""

    class _SubMod(nnx.Module):
      pass

    class _SharedMoeLayer(nnx.Module):
      """Minimal MoE decoder layer with attention, shared experts, and MoeBlock_0."""

      def __init__(self, key):
        keys = jax.random.split(key, 5)
        self.self_attention = _SubMod()
        self.self_attention.query = _Dense((8, 2, 4), (-1,), keys[0])
        self.self_attention.out = _Dense((2, 4, 8), (-2, -1), keys[1])
        self.mlp = _SubMod()
        self.mlp.moe_block = _SubMod()
        # Match MaxText's RoutedAndSharedMoE attribute name ("MoeBlock_0").
        self.mlp.moe_block.MoeBlock_0 = _MoE(keys[2])  # pylint: disable=invalid-name
        self.mlp.moe_block.shared_experts = _SubMod()
        self.mlp.moe_block.shared_experts.wi_0 = _Dense((8, 12), (-1,), keys[3])
        self.mlp.moe_block.shared_experts.wo = _Dense((12, 8), (-1,), keys[4])

    class _SharedMoeModel(nnx.Module):

      def __init__(self):
        self.decoder = _SubMod()
        for idx, lk in enumerate(jax.random.split(jax.random.key(21), 3)):
          setattr(self.decoder, f"layers_{idx}", _SharedMoeLayer(lk))

    return _SharedMoeModel()

  def _assert_moe_experts_sparsified(self, actual_moe, orig_moe):
    """Asserts all 3 routed expert kernels are 2:4-sparsified along axis 1 while the router gate stays dense."""
    self._assert_sparsified(actual_moe.wi_0.get_value(), orig_moe.wi_0.get_value(), axis=1)
    self._assert_sparsified(actual_moe.wi_1.get_value(), orig_moe.wi_1.get_value(), axis=1)
    self._assert_sparsified(actual_moe.wo.get_value(), orig_moe.wo.get_value(), axis=1)
    np.testing.assert_array_equal(actual_moe.gate.kernel.get_value(), orig_moe.gate.kernel.get_value())

  def test_hybrid_whole_and_experts_only_layers_with_shared_experts(self):
    base = self._build_shared_moe_model()
    hybrid_model = nnx.clone(base)
    # Hybrid: layer 0 is whole-layer sparse (10 kernels); layer 1 is experts-only (3 kernels); layer 2 is dense.
    hybrid_count = quantizations.apply_initial_weight_sparsity(
        hybrid_model,
        _fake_config(weight_sparsity_layers="0", weight_sparsity_experts_only_layers="1", num_decoder_layers=3),
    )

    l0, o0 = hybrid_model.decoder.layers_0, base.decoder.layers_0
    l1, o1 = hybrid_model.decoder.layers_1, base.decoder.layers_1
    with self.subTest(name="count"):
      self.assertEqual(hybrid_count, 13)
    with self.subTest(name="layer0_whole_layer_sparse"):
      self._assert_sparsified(
          l0.self_attention.query.kernel.get_value(), o0.self_attention.query.kernel.get_value(), axis=0
      )
      self._assert_sparsified(l0.self_attention.out.kernel.get_value(), o0.self_attention.out.kernel.get_value(), axis=1)
      self._assert_sparsified(
          l0.mlp.moe_block.shared_experts.wi_0.kernel.get_value(),
          o0.mlp.moe_block.shared_experts.wi_0.kernel.get_value(),
          axis=0,
      )
      self._assert_sparsified(
          l0.mlp.moe_block.shared_experts.wo.kernel.get_value(),
          o0.mlp.moe_block.shared_experts.wo.kernel.get_value(),
          axis=0,
      )
      self._assert_moe_experts_sparsified(l0.mlp.moe_block.MoeBlock_0, o0.mlp.moe_block.MoeBlock_0)
    with self.subTest(name="layer1_experts_only_sparse"):
      self._assert_moe_experts_sparsified(l1.mlp.moe_block.MoeBlock_0, o1.mlp.moe_block.MoeBlock_0)
      np.testing.assert_array_equal(
          l1.self_attention.query.kernel.get_value(), o1.self_attention.query.kernel.get_value()
      )
      np.testing.assert_array_equal(l1.self_attention.out.kernel.get_value(), o1.self_attention.out.kernel.get_value())
      np.testing.assert_array_equal(
          l1.mlp.moe_block.shared_experts.wi_0.kernel.get_value(),
          o1.mlp.moe_block.shared_experts.wi_0.kernel.get_value(),
      )
      np.testing.assert_array_equal(
          l1.mlp.moe_block.shared_experts.wo.kernel.get_value(),
          o1.mlp.moe_block.shared_experts.wo.kernel.get_value(),
      )
    with self.subTest(name="layer2_untouched"):
      jax.tree.map(
          np.testing.assert_array_equal, nnx.state(hybrid_model.decoder.layers_2), nnx.state(base.decoder.layers_2)
      )

  def test_experts_only_layers_alone_with_shared_experts(self):
    base = self._build_shared_moe_model()
    eo_only_model = nnx.clone(base)
    eo_only_count = quantizations.apply_initial_weight_sparsity(
        eo_only_model,
        _fake_config(weight_sparsity_experts_only_layers="1", num_decoder_layers=3),
    )

    with self.subTest(name="count"):
      self.assertEqual(eo_only_count, 3)
    with self.subTest(name="layer1_experts_sparse"):
      self._assert_moe_experts_sparsified(
          eo_only_model.decoder.layers_1.mlp.moe_block.MoeBlock_0, base.decoder.layers_1.mlp.moe_block.MoeBlock_0
      )
    with self.subTest(name="layer0_untouched"):
      jax.tree.map(
          np.testing.assert_array_equal, nnx.state(eo_only_model.decoder.layers_0), nnx.state(base.decoder.layers_0)
      )
    with self.subTest(name="layer2_untouched"):
      jax.tree.map(
          np.testing.assert_array_equal, nnx.state(eo_only_model.decoder.layers_2), nnx.state(base.decoder.layers_2)
      )

  def test_deepseek_hybrid_experts_only_initial_sparsity(self):
    """Initial sparsity resolves dense_layers_<i> and moe_layers_<j> on unscanned DeepSeek models."""

    class _SubMod(nnx.Module):
      pass

    class _DenseLayer(nnx.Module):
      """Minimal DeepSeek dense decoder layer."""

      def __init__(self, key):
        keys = jax.random.split(key, 2)
        self.self_attention = _SubMod()
        self.self_attention.query = _Dense((8, 2, 4), (-1,), keys[0])
        self.mlp = _SubMod()
        self.mlp.wi_0 = _Dense((8, 12), (-1,), keys[1])

    class _DeepSeekMoeLayer(nnx.Module):
      """Minimal DeepSeek MoE decoder layer with shared experts and routed experts."""

      def __init__(self, key):
        keys = jax.random.split(key, 3)
        self.self_attention = _SubMod()
        self.self_attention.query = _Dense((8, 2, 4), (-1,), keys[0])
        self.DeepSeekMoeBlock_0 = _SubMod()  # pylint: disable=invalid-name
        self.DeepSeekMoeBlock_0.MoeBlock_0 = _MoE(keys[1])  # pylint: disable=invalid-name
        self.DeepSeekMoeBlock_0.shared_experts = _SubMod()
        self.DeepSeekMoeBlock_0.shared_experts.wi_0 = _Dense((8, 12), (-1,), keys[2])

    class _DeepSeekModel(nnx.Module):
      """Minimal 4-layer unscanned DeepSeek model (1 dense + 3 MoE layers)."""

      def __init__(self):
        keys = jax.random.split(jax.random.key(29), 4)
        self.decoder = _SubMod()
        self.decoder.dense_layers_0 = _DenseLayer(keys[0])
        for idx in range(3):
          setattr(self.decoder, f"moe_layers_{idx}", _DeepSeekMoeLayer(keys[idx + 1]))

    base = _DeepSeekModel()
    model = nnx.clone(base)
    cfg = _fake_config(
        decoder_block=config_types.DecoderBlockType.DEEPSEEK,
        first_num_dense_layers=1,
        num_decoder_layers=4,
        weight_sparsity_layers="0,3",
        weight_sparsity_experts_only_layers="1",
    )
    count = quantizations.apply_initial_weight_sparsity(model, cfg)

    # Layer 0 (dense_layers_0): 2 kernels; Layer 1 (moe_layers_0): 3 routed kernels;
    # Layer 2 (moe_layers_1): 0 kernels; Layer 3 (moe_layers_2): 8 kernels (attn + shared + 3 _MoE dense + 3 routed).
    with self.subTest(name="count"):
      self.assertEqual(count, 13)
    with self.subTest(name="dense_layer0_whole_sparse"):
      self._assert_sparsified(
          model.decoder.dense_layers_0.self_attention.query.kernel.get_value(),
          base.decoder.dense_layers_0.self_attention.query.kernel.get_value(),
          axis=0,
      )
      self._assert_sparsified(
          model.decoder.dense_layers_0.mlp.wi_0.kernel.get_value(),
          base.decoder.dense_layers_0.mlp.wi_0.kernel.get_value(),
          axis=0,
      )
    with self.subTest(name="moe_layer0_experts_only"):
      self._assert_moe_experts_sparsified(
          model.decoder.moe_layers_0.DeepSeekMoeBlock_0.MoeBlock_0,
          base.decoder.moe_layers_0.DeepSeekMoeBlock_0.MoeBlock_0,
      )
      np.testing.assert_array_equal(
          model.decoder.moe_layers_0.self_attention.query.kernel.get_value(),
          base.decoder.moe_layers_0.self_attention.query.kernel.get_value(),
      )
      np.testing.assert_array_equal(
          model.decoder.moe_layers_0.DeepSeekMoeBlock_0.shared_experts.wi_0.kernel.get_value(),
          base.decoder.moe_layers_0.DeepSeekMoeBlock_0.shared_experts.wi_0.kernel.get_value(),
      )
    with self.subTest(name="moe_layer1_untouched"):
      jax.tree.map(
          np.testing.assert_array_equal, nnx.state(model.decoder.moe_layers_1), nnx.state(base.decoder.moe_layers_1)
      )
    with self.subTest(name="moe_layer2_whole_sparse"):
      self._assert_moe_experts_sparsified(
          model.decoder.moe_layers_2.DeepSeekMoeBlock_0.MoeBlock_0,
          base.decoder.moe_layers_2.DeepSeekMoeBlock_0.MoeBlock_0,
      )
      self._assert_sparsified(
          model.decoder.moe_layers_2.self_attention.query.kernel.get_value(),
          base.decoder.moe_layers_2.self_attention.query.kernel.get_value(),
          axis=0,
      )
      self._assert_sparsified(
          model.decoder.moe_layers_2.DeepSeekMoeBlock_0.shared_experts.wi_0.kernel.get_value(),
          base.decoder.moe_layers_2.DeepSeekMoeBlock_0.shared_experts.wi_0.kernel.get_value(),
          axis=0,
      )


class ExportSparsityTest(parameterized.TestCase):

  def test_export_masks_selected_decoder_weights(self):
    """Sparsifies selected linear/expert weights while keeping routers, biases, conv1d, tables, and other layers dense."""
    rng = np.random.default_rng(0)
    expected_sparse = {
        "model.language_model.layers.0.self_attn.q_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.0.experts.gate_up_proj": rng.normal(size=(2, 6, 8)).astype(np.float32),
        "thinker.model.layers.0.mlp.down_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "language_model.model.layers.0.block_sparse_moe.experts.0.w1.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "layers.0.ffn.experts.0.w1.weight": rng.normal(size=(6, 8)).astype(np.float32),
    }
    expected_untouched = {
        "model.language_model.layers.0.router.proj.weight": rng.normal(size=(2, 8)).astype(np.float32),
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": rng.normal(size=(1, 8)).astype(np.float32),
        "model.language_model.layers.0.mlp.experts.gate_up_proj_bias": rng.normal(size=(2, 8)).astype(np.float32),
        "language_model.model.layers.0.self_attn.q_conv1d.weight": rng.normal(size=(8, 1, 4)).astype(np.float32),
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_inv": rng.normal(size=(4, 8)).astype(
            np.float32
        ),
        "layers.0.ffn.gate.tid2eid": rng.normal(size=(8, 4)).astype(np.float32),
        "layers.0.attn.compressor.ape": rng.normal(size=(4, 8)).astype(np.float32),
        "layers.0.engram.embed.weight": rng.normal(size=(4, 8)).astype(np.float32),
        "layers.0.engram.q_weight": rng.normal(size=(4, 8)).astype(np.float32),
        "layers.0.engram.k_weight": rng.normal(size=(4, 8)).astype(np.float32),
        "layers.0.hc_attn_fn": rng.normal(size=(4, 8)).astype(np.float32),
        "layers.0.hc_ffn_fn": rng.normal(size=(4, 8)).astype(np.float32),
        "layers.0.attn.wo_a.weight": rng.normal(size=(4, 8)).astype(np.float32),
        "model.layers.0.hc_attn_layer.hc_pre.hc_fn": rng.normal(size=(4, 8)).astype(np.float32),
        "model.layers.0.hc_mlp_layer.hc_pre.hc_fn": rng.normal(size=(4, 8)).astype(np.float32),
        "model.layers.0.ple.ple_embedding.ngram_embedding.weight": rng.normal(size=(4, 8)).astype(np.float32),
        "model.language_model.layers.0.input_layernorm.weight": rng.normal(size=(8,)).astype(np.float32),
        "model.language_model.layers.1.self_attn.q_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "thinker.visual.blocks.0.attn.proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "thinker.audio_tower.layers.0.fc1.weight": rng.normal(size=(6, 8)).astype(np.float32),
    }
    all_weights = list(expected_sparse.items()) + list(expected_untouched.items())
    config = _fake_config(weight_sparsity_layers="0", num_decoder_layers=2)
    # pylint: disable-next=protected-access
    exported = dict(conversion_utils._maybe_sparsify_outputs(all_weights, config))

    for name, weight in expected_sparse.items():
      with self.subTest(sparse=name):
        np.testing.assert_array_equal(exported[name], sparsity_utils.sparsify(jnp.asarray(weight), _RULE_2_4, axis=-1))
    for name, weight in expected_untouched.items():
      with self.subTest(untouched=name):
        np.testing.assert_array_equal(exported[name], weight)

  def test_export_experts_only_preserves_latent_and_shared_projections(self):
    """Under weight_sparsity_experts_only, only routed experts are masked; dense/shared paths stay untouched."""
    rng = np.random.default_rng(2)
    expected_sparse = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.layers.0.mlp.experts.gate_up_proj": rng.normal(size=(2, 6, 8)).astype(np.float32),
        "language_model.model.layers.0.block_sparse_moe.experts.0.w1.weight": rng.normal(size=(6, 8)).astype(np.float32),
    }
    expected_untouched = {
        "model.layers.0.mlp.latent_down.weight": rng.normal(size=(4, 8)).astype(np.float32),
        "language_model.model.layers.0.block_sparse_moe.routed_expert_down_proj.weight": rng.normal(size=(4, 8)).astype(
            np.float32
        ),
        "model.layers.0.mlp.shared_experts.gate_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.layers.0.self_attn.q_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
    }
    all_weights = list(expected_sparse.items()) + list(expected_untouched.items())
    config = _fake_config(weight_sparsity_layers="0", num_decoder_layers=1, weight_sparsity_experts_only=True)
    # pylint: disable-next=protected-access
    exported = dict(conversion_utils._maybe_sparsify_outputs(all_weights, config))

    for name, weight in expected_sparse.items():
      with self.subTest(sparse=name):
        np.testing.assert_array_equal(exported[name], sparsity_utils.sparsify(jnp.asarray(weight), _RULE_2_4, axis=-1))
    for name, weight in expected_untouched.items():
      with self.subTest(untouched=name):
        np.testing.assert_array_equal(exported[name], weight)

  def test_export_all_layers_excludes_mtp_and_scanned_ple(self):
    """When weight_sparsity_layers='', MTP layers (>= num_decoder_layers) and scanned .ple. tensors remain dense."""
    rng = np.random.default_rng(3)
    decoder_w = rng.normal(size=(6, 8)).astype(np.float32)
    mtp_w = rng.normal(size=(6, 8)).astype(np.float32)
    ple_w = rng.normal(size=(6, 8)).astype(np.float32)
    weights = [
        ("model.layers.0.mlp.down_proj.weight", decoder_w),
        ("model.layers.2.mlp.down_proj.weight", mtp_w),
        ("model.layers.0.ple.proj.weight", ple_w),
    ]
    config = _fake_config(weight_sparsity_layers="", num_decoder_layers=2, scan_layers=True)
    # pylint: disable-next=protected-access
    exported = dict(conversion_utils._maybe_sparsify_outputs(weights, config))
    with self.subTest(name="decoder_layer"):
      np.testing.assert_array_equal(
          exported["model.layers.0.mlp.down_proj.weight"],
          sparsity_utils.sparsify(jnp.asarray(decoder_w), _RULE_2_4, axis=-1),
      )
    with self.subTest(name="mtp_layer_untouched"):
      np.testing.assert_array_equal(exported["model.layers.2.mlp.down_proj.weight"], mtp_w)
    with self.subTest(name="scanned_ple_untouched"):
      np.testing.assert_array_equal(exported["model.layers.0.ple.proj.weight"], ple_w)

  @parameterized.named_parameters(
      ("all_layers", "", {0, 1, 2, 3}, {4}),
      ("subset_layer_1", "1", {2, 3}, {0, 1, 4}),
  )
  def test_export_gemma2_paired_layers(self, layers_spec, sparse_hf_layers, dense_hf_layers):
    """Gemma 2 pairs two HF decoder layers (2*i, 2*i+1) per MaxText decoder layer."""
    rng = np.random.default_rng(4)
    weights = {f"model.layers.{i}.mlp.down_proj.weight": rng.normal(size=(6, 8)).astype(np.float32) for i in range(5)}
    config = _fake_config(
        weight_sparsity_layers=layers_spec,
        num_decoder_layers=2,
        decoder_block=config_types.DecoderBlockType.GEMMA2,
    )
    # pylint: disable-next=protected-access
    exported = dict(conversion_utils._maybe_sparsify_outputs(list(weights.items()), config))
    for i in sparse_hf_layers:
      name = f"model.layers.{i}.mlp.down_proj.weight"
      with self.subTest(sparse_hf_layer=i):
        np.testing.assert_array_equal(
            exported[name], sparsity_utils.sparsify(jnp.asarray(weights[name]), _RULE_2_4, axis=-1)
        )
    for i in dense_hf_layers:
      name = f"model.layers.{i}.mlp.down_proj.weight"
      with self.subTest(dense_hf_layer=i):
        np.testing.assert_array_equal(exported[name], weights[name])

  def test_export_gpt_oss_experts_sparsified_along_axis_1(self):
    rng = np.random.default_rng(1)
    expert_w = rng.normal(size=(2, 8, 6)).astype(np.float32)
    weights = [("model.layers.0.mlp.experts.gate_up_proj", expert_w)]
    config = _fake_config(weight_sparsity_layers="0", num_decoder_layers=1, decoder_block="gpt_oss")
    # pylint: disable-next=protected-access
    exported = dict(conversion_utils._maybe_sparsify_outputs(weights, config))
    np.testing.assert_array_equal(
        exported["model.layers.0.mlp.experts.gate_up_proj"],
        sparsity_utils.sparsify(jnp.asarray(expert_w), _RULE_2_4, axis=1),
    )

  def _assert_exported_sparsity(self, exported, weights, sparsified_names):
    """Asserts that `sparsified_names` are 2:4-masked along axis -1 and all other weights stay unchanged."""
    failures = []
    for name, weight in weights.items():
      expected = (
          np.asarray(sparsity_utils.sparsify(jnp.asarray(weight), _RULE_2_4, axis=-1))
          if name in sparsified_names
          else weight
      )
      if not np.array_equal(exported[name], expected):
        failures.append(f"{name}: expected {'sparse' if name in sparsified_names else 'dense'} match")
    if failures:
      self.fail("Exported sparsity mismatches:\n" + "\n".join(failures))

  def test_export_hybrid_submodule_and_ple_exclusion(self):
    rng = np.random.default_rng(2)
    weights = {
        "model.language_model.layers.0.mlp.gate_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.0.mlp.gate_proj.bias": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.0.self_attn.q_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.0.per_layer_input_gate.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.0.per_layer_projection.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.1.mlp.gate_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.1.self_attn.q_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
    }
    config = _fake_config(weight_sparsity_mlp_layers="0", weight_sparsity_attn_layers="1", num_decoder_layers=2)
    # pylint: disable-next=protected-access
    exported = dict(conversion_utils._maybe_sparsify_outputs(list(weights.items()), config))

    self._assert_exported_sparsity(
        exported,
        weights,
        {
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.1.self_attn.q_proj.weight",
        },
    )

  def test_export_gemma2_paired_layers_hybrid_submodule(self):
    """Gemma 2 pairs two HF decoder layers (2*i, 2*i+1) per MaxText layer for hybrid MLP/attn specs."""
    rng = np.random.default_rng(5)
    weights = {}
    for i in range(5):
      weights[f"model.layers.{i}.mlp.down_proj.weight"] = rng.normal(size=(6, 8)).astype(np.float32)
      weights[f"model.layers.{i}.self_attn.q_proj.weight"] = rng.normal(size=(6, 8)).astype(np.float32)
    config = _fake_config(
        weight_sparsity_mlp_layers="0",
        weight_sparsity_attn_layers="1",
        num_decoder_layers=2,
        decoder_block=config_types.DecoderBlockType.GEMMA2,
    )
    # pylint: disable-next=protected-access
    exported = dict(conversion_utils._maybe_sparsify_outputs(list(weights.items()), config))

    self._assert_exported_sparsity(
        exported,
        weights,
        {
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.1.mlp.down_proj.weight",
            "model.layers.2.self_attn.q_proj.weight",
            "model.layers.3.self_attn.q_proj.weight",
        },
    )

  def test_export_noop_without_sparsity(self):
    weights = [("model.layers.0.mlp.down_proj.weight", np.ones((4, 8), np.float32))]
    config = _fake_config(weight_sparsity_n=None)
    # pylint: disable-next=protected-access
    self.assertIs(conversion_utils._maybe_sparsify_outputs(weights, config), weights)

  @parameterized.named_parameters(
      ("str_fp8_full", "fp8_full"),
      ("enum_fp8_full", config_types.QuantizationType.FP8_FULL),
  )
  def test_export_noop_with_quantization(self, quantization):
    weights = [("model.layers.0.mlp.down_proj.weight", np.ones((4, 8), np.float32))]
    config = _fake_config(quantization=quantization)
    # pylint: disable-next=protected-access
    self.assertIs(conversion_utils._maybe_sparsify_outputs(weights, config), weights)

  def test_export_noop_on_minimal_config_without_sparsity_attrs(self):
    weights = [("model.layers.0.mlp.down_proj.weight", np.ones((4, 8), np.float32))]
    # pylint: disable-next=protected-access
    self.assertIs(conversion_utils._maybe_sparsify_outputs(weights, types.SimpleNamespace()), weights)

  def test_process_maxtext_param_sparsifies_unscanned_layer(self):
    """End-to-end process_maxtext_param applies N:M sparsity along HF input axis on an unscanned layer."""
    mt_weight = jax.random.normal(jax.random.key(9), (8, 6), jnp.float32)
    hf_path = "model.layers.0.mlp.down_proj.weight"
    unscanned_cfg = _fake_config(
        weight_sparsity_layers="0",
        num_decoder_layers=2,
        scan_layers=False,
        weight_dtype="float32",
        model_name="default",
    )
    unscanned_out = dict(
        conversion_utils.process_maxtext_param(
            maxtext_param_key="params-decoder-layers_0-mlp-wo-kernel",
            maxtext_param_weight=mt_weight,
            param_map={"params-decoder-layers_0-mlp-wo-kernel": hf_path},
            hook_fn_map={"params-decoder-layers_0-mlp-wo-kernel": lambda w, _shape: jnp.swapaxes(w, -1, -2)},
            hf_shape_map={hf_path: (6, 8)},
            maxtext_config=unscanned_cfg,
        )
    )
    expected_l0 = np.asarray(sparsity_utils.sparsify(mt_weight.T, _RULE_2_4, axis=-1))
    np.testing.assert_array_equal(unscanned_out[hf_path], expected_l0)

  def test_process_maxtext_param_sparsifies_scanned_layers(self):
    """End-to-end process_maxtext_param masks all layers when exporting scanned weights."""
    scanned_weight = jax.random.normal(jax.random.key(10), (2, 8, 6), jnp.float32)
    hf_paths = [
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    ]
    scanned_cfg = _fake_config(
        weight_sparsity_layers="",
        num_decoder_layers=2,
        scan_layers=True,
        param_scan_axis=0,
        weight_dtype="float32",
        model_name="default",
    )
    scanned_out = dict(
        conversion_utils.process_maxtext_param(
            maxtext_param_key="params-decoder-layers-mlp-wo-kernel",
            maxtext_param_weight=scanned_weight,
            param_map={"params-decoder-layers-mlp-wo-kernel": hf_paths},
            hook_fn_map={"params-decoder-layers-mlp-wo-kernel": lambda w, _shape: jnp.swapaxes(w, -1, -2)},
            hf_shape_map={p: (6, 8) for p in hf_paths},
            maxtext_config=scanned_cfg,
        )
    )
    for i, path in enumerate(hf_paths):
      with self.subTest(layer=i):
        np.testing.assert_array_equal(
            scanned_out[path], np.asarray(sparsity_utils.sparsify(scanned_weight[i].T, _RULE_2_4, axis=-1))
        )

  def test_process_maxtext_param_sparsifies_stacked_scanned_moe(self):
    """End-to-end process_maxtext_param Case 4 masks 2D [experts][layers] scanned MoE exports."""
    # Shape: [num_experts=2, num_layers=2, in_dim=8, out_dim=6]
    moe_weight = jax.random.normal(jax.random.key(11), (2, 2, 8, 6), jnp.float32)
    hf_paths = [
        [f"model.layers.{layer}.mlp.experts.{expert}.down_proj.weight" for layer in range(2)] for expert in range(2)
    ]
    moe_cfg = _fake_config(
        weight_sparsity_layers="",
        weight_sparsity_experts_only=True,
        num_decoder_layers=2,
        scan_layers=True,
        param_scan_axis=0,
        weight_dtype="float32",
        model_name="default",
    )
    flat_paths = [p for row in hf_paths for p in row]
    exported = dict(
        conversion_utils.process_maxtext_param(
            maxtext_param_key="params-decoder-layers-MoeBlock_0-wo",
            maxtext_param_weight=moe_weight,
            param_map={"params-decoder-layers-MoeBlock_0-wo": hf_paths},
            hook_fn_map={"params-decoder-layers-MoeBlock_0-wo": lambda w, _shape: jnp.swapaxes(w, -1, -2)},
            hf_shape_map={p: (6, 8) for p in flat_paths},
            maxtext_config=moe_cfg,
        )
    )
    for expert in range(2):
      for layer in range(2):
        path = hf_paths[expert][layer]
        with self.subTest(expert=expert, layer=layer):
          expected = np.asarray(sparsity_utils.sparsify(moe_weight[expert, layer].T, _RULE_2_4, axis=-1))
          np.testing.assert_array_equal(exported[path], expected)

  def test_export_hybrid_whole_and_experts_only_layers(self):
    rng = np.random.default_rng(1)
    weights = {
        "model.language_model.layers.0.self_attn.q_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.0.mlp.shared_experts.down_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.0.experts.gate_up_proj": rng.normal(size=(2, 6, 8)).astype(np.float32),
        "model.language_model.layers.1.self_attn.q_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.1.mlp.shared_experts.down_proj.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.language_model.layers.1.experts.gate_up_proj": rng.normal(size=(2, 6, 8)).astype(np.float32),
        "model.language_model.layers.2.experts.gate_up_proj": rng.normal(size=(2, 6, 8)).astype(np.float32),
    }
    config = _fake_config(weight_sparsity_layers="0", weight_sparsity_experts_only_layers="1", num_decoder_layers=3)
    # pylint: disable-next=protected-access
    exported = dict(conversion_utils._maybe_sparsify_outputs(list(weights.items()), config))

    self._assert_exported_sparsity(
        exported,
        weights,
        {
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.mlp.shared_experts.down_proj.weight",
            "model.language_model.layers.0.experts.gate_up_proj",
            "model.language_model.layers.1.experts.gate_up_proj",
        },
    )


class SparsifyAndProviderTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("zero_n", 0, 4),
      ("n_equals_m", 4, 4),
      ("n_gt_m", 5, 4),
  )
  def test_nm_sparsity_rule_validation(self, n, m):
    with self.assertRaisesRegex(ValueError, "Expected 0 < n < m"):
      sparsity_utils.NMSparsityRule(n=n, m=m)

  @parameterized.named_parameters(
      ("2d_axis0", (8, 3), (((1,), (0,)), ((), ())), 0),
      ("2d_axis1", (3, 8), (((1,), (1,)), ((), ())), 1),
      ("3d_multi_contracting_einsum_order", (6, 8, 3), (((3, 2), (1, 0)), ((), ())), 1),
  )
  def test_sparsify_along_contracting_axis(self, shape, dimension_numbers, contracting_axis):
    x = jax.random.normal(jax.random.key(0), shape, jnp.float32)
    y = sparsity_utils.sparsify(x, _RULE_2_4, dimension_numbers)
    self.assertTrue(jnp.array_equal(y, sparsity_utils.sparsify(x, _RULE_2_4, axis=contracting_axis)))
    moved = jnp.moveaxis(y, contracting_axis, -1)
    groups = moved.reshape(moved.shape[:-1] + (moved.shape[-1] // 4, 4))
    self.assertTrue(jnp.all(jnp.count_nonzero(groups, axis=-1) == 2))

  def test_sparsify_gradient_and_cse_barrier(self):
    x = jax.random.normal(jax.random.key(2), (8, 4), jnp.float32)
    upstream = jax.random.normal(jax.random.key(3), (8, 4), jnp.float32)
    dims = (((1,), (0,)), ((), ()))

    def loss(w):
      return jnp.sum(sparsity_utils.sparsify(w, _RULE_2_4, dims) * upstream)

    grad_fn = jax.jit(jax.value_and_grad(loss))
    _, grad = grad_fn(x)
    keep = sparsity_utils.sparsify(x, _RULE_2_4, dims) != 0
    np.testing.assert_array_equal(grad, jnp.where(keep, upstream, 0.0))

    hlo = grad_fn.lower(x).compile().as_text()
    self.assertIn("/jvp()/top_k", hlo)
    self.assertIn("/transpose(jvp())/top_k", hlo)

  def test_sparsify_fallback_mask_matches_qwix_and_validates_divisibility(self):
    x = jax.random.normal(jax.random.key(4), (2, 8, 3), jnp.float32)
    expected = sparsity_utils.sparsify(x, _RULE_2_4, axis=1)
    with mock.patch.object(sparsity_utils, "_QWIX_MASK_SUPPORTS_AXIS", False):
      actual = sparsity_utils.sparsify(x, _RULE_2_4, axis=1)
      with self.assertRaisesRegex(ValueError, "not divisible by M=4"):
        sparsity_utils.sparsify(jnp.ones((2, 6, 3)), _RULE_2_4, axis=1)
    np.testing.assert_array_equal(actual, expected)

  def test_sparsify_errors(self):
    with self.assertRaisesRegex(ValueError, r"not divisible by M(\*stride)?=4"):
      sparsity_utils.sparsify(jnp.ones((6, 4)), _RULE_2_4, (((1,), (0,)), ((), ())))
    with self.assertRaisesRegex(ValueError, "out of range"):
      sparsity_utils.sparsify(jnp.ones((8, 4)), _RULE_2_4, axis=2)
    with self.assertRaisesRegex(ValueError, "no contracting dimension"):
      sparsity_utils.sparsify(jnp.ones((8, 4)), _RULE_2_4, (((), ()), ((), ())))
    with self.assertRaisesRegex(ValueError, "requires either dimension_numbers or an explicit axis"):
      sparsity_utils.sparsify(jnp.ones((8, 4)), _RULE_2_4)

  def test_weight_sparsity_provider_masks_weights_and_skips_activations(self):
    rule = quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
        rhs_sparsity_rule=_RULE_2_4,
        op_names=("dot_general", "einsum"),
    )
    provider = quantizations.WeightSparsityProvider([rule])

    class ToyLayer(nnx.Module):
      """Minimal module exercising dot_general and einsum (both operand orders) plus activation matmuls."""

      def __init__(self):
        self.kernel = nnx.Param(jax.random.normal(jax.random.key(0), (8, 3), jnp.float32))

      def __call__(self, x):
        dg = jax.lax.dot_general(
            x,
            self.kernel.get_value(),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        dg_swapped = jax.lax.dot_general(
            self.kernel.get_value(),
            x,
            (((0,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).T
        es = jnp.einsum("bi,io->bo", x, self.kernel.get_value(), preferred_element_type=jnp.float32, optimize="auto")
        es_swapped = jnp.einsum("io,bi->bo", self.kernel.get_value(), x, preferred_element_type=jnp.float32)
        act_mm = jax.lax.dot_general(
            jnp.ones((1, 4), dtype=jnp.bfloat16),
            jnp.ones((4, 1), dtype=jnp.bfloat16),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        return dg, dg_swapped, es, es_swapped, act_mm

    layer = ToyLayer()
    x = jax.random.normal(jax.random.key(1), (2, 8), jnp.float32)
    sparse_layer = qwix.quantize_model(layer, provider, x)
    dg, dg_swapped, es, es_swapped, act_mm = sparse_layer(x)

    expected = x @ sparsity_utils.sparsify(layer.kernel.get_value(), _RULE_2_4, axis=0)
    np.testing.assert_allclose(dg, expected, atol=1e-5)
    np.testing.assert_allclose(dg_swapped, expected, atol=1e-5)
    np.testing.assert_allclose(es, expected, atol=1e-5)
    np.testing.assert_allclose(es_swapped, expected, atol=1e-5)
    np.testing.assert_array_equal(act_mm, jnp.array([[4.0]], dtype=jnp.float32))

  def test_routed_moe_gmm_sparsity_forward_and_backward_parity(self):
    """End-to-end RoutedMoE gmm N:M hook matches manually sparsified experts in forward and backward."""
    cfg = _sparsity_config(
        "hardware=cpu",
        "num_experts=4",
        "num_experts_per_tok=2",
        "base_emb_dim=8",
        "base_mlp_dim=8",
        "base_moe_mlp_dim=8",
        "dtype=float32",
        "weight_dtype=float32",
        "megablox=false",
        "sparse_matmul=false",
        "weight_sparsity_experts_only=true",
        "scan_layers=false",
        "per_device_batch_size=1",
        "max_target_length=4",
    )
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    x = jax.random.normal(jax.random.key(7), (jax.device_count(), 4, 8), jnp.float32)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref_moe = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          weight_dtype=jnp.float32,
          dtype=jnp.float32,
          rngs=nnx.Rngs(params=0),
      )
      qwix_moe = nnx.clone(ref_moe)
      provider = quantizations.WeightSparsityProvider(
          [
              quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
                  rhs_sparsity_rule=_RULE_2_4,
                  op_names=("gmm",),
              ),
          ]
      )
      qwix_moe = qwix.quantize_model(qwix_moe, provider, x)

      # Pre-sparsify ref_moe's routed experts along axis=1 (router gate stays dense).
      for name in ("wi_0", "wi_1", "wo"):
        param = getattr(ref_moe, name)
        param.set_value(sparsity_utils.sparsify(param.get_value(), _RULE_2_4, axis=1))

      @nnx.jit
      def run_val_and_grad(mod, inp):
        def loss_fn(m):
          out, _, _ = m(inp)
          return jnp.sum(out * out)

        return nnx.value_and_grad(loss_fn)(mod)

      actual_loss, actual_grads = run_val_and_grad(qwix_moe, x)
      ref_loss, ref_grads = run_val_and_grad(ref_moe, x)

    np.testing.assert_allclose(actual_loss, ref_loss, rtol=1e-5, atol=1e-5)
    # Routed expert gradients match ref_moe on kept positions and are strictly zero on pruned positions.
    for name in ("wi_0", "wi_1", "wo"):
      keep = sparsity_utils.sparsify(getattr(qwix_moe, name).get_value(), _RULE_2_4, axis=1) != 0
      g_actual = getattr(actual_grads, name).get_value()
      g_ref = getattr(ref_grads, name).get_value()
      np.testing.assert_allclose(g_actual, jnp.where(keep, g_ref, 0.0), rtol=1e-5, atol=1e-5)
    # Router gate gradient is unmasked and matches ref_moe identically.
    np.testing.assert_allclose(
        actual_grads.gate.kernel.get_value(), ref_grads.gate.kernel.get_value(), rtol=1e-5, atol=1e-5
    )

  def test_weight_sparsity_provider_hybrid_submodule_and_ple_forward(self):
    """Forward pass through WeightSparsityProvider masks selected MLP/attn modules while keeping PLE dense."""

    class _LinearProj(nnx.Module):

      def __init__(self, key):
        self.kernel = nnx.Param(jax.random.normal(key, (8, 4), jnp.float32))

      def __call__(self, x):
        return jax.lax.dot_general(
            x, self.kernel.get_value(), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    class _SubMod(nnx.Module):
      pass

    class _HybridForwardLayer(nnx.Module):
      """Minimal decoder layer exercising forward dot_general across attn, MLP, and PLE."""

      def __init__(self, key):
        keys = jax.random.split(key, 4)
        self.self_attention = _SubMod()
        self.self_attention.query = _LinearProj(keys[0])
        self.mlp = _SubMod()
        self.mlp.wi_0 = _LinearProj(keys[1])
        self.per_layer_input_gate = _LinearProj(keys[2])
        self.per_layer_projection = _LinearProj(keys[3])

      def __call__(self, x):
        return (
            self.self_attention.query(x),
            self.mlp.wi_0(x),
            self.per_layer_input_gate(x),
            self.per_layer_projection(x),
        )

    class _HybridForwardModel(nnx.Module):

      def __init__(self):
        self.decoder = _SubMod()
        self.decoder.layers_0 = _HybridForwardLayer(jax.random.key(30))
        self.decoder.layers_1 = _HybridForwardLayer(jax.random.key(31))

      def __call__(self, x):
        return self.decoder.layers_0(x), self.decoder.layers_1(x)

    config = _sparsity_config(
        "scan_layers=false",
        "base_num_decoder_layers=2",
        "hidden_size_per_layer_input=16",
        "vocab_size_per_layer_input=64",
        "weight_sparsity_mlp_layers=0-1",
        "weight_sparsity_attn_layers=0",
    )
    provider = quantizations.get_qt_provider(config)
    model = _HybridForwardModel()
    x = jax.random.normal(jax.random.key(32), (2, 8), jnp.float32)
    quantized_model = qwix.quantize_model(model, provider, x)
    (l0_attn, l0_mlp, l0_ple_gate, l0_ple_proj), (l1_attn, l1_mlp, l1_ple_gate, l1_ple_proj) = quantized_model(x)

    l0 = model.decoder.layers_0
    l1 = model.decoder.layers_1
    with self.subTest(name="layer0_attn_sparse"):
      np.testing.assert_allclose(
          l0_attn, x @ sparsity_utils.sparsify(l0.self_attention.query.kernel.get_value(), _RULE_2_4, axis=0), atol=1e-5
      )
    with self.subTest(name="layer1_attn_dense"):
      np.testing.assert_allclose(l1_attn, x @ l1.self_attention.query.kernel.get_value(), atol=1e-5)
    with self.subTest(name="layer0_mlp_sparse"):
      np.testing.assert_allclose(
          l0_mlp, x @ sparsity_utils.sparsify(l0.mlp.wi_0.kernel.get_value(), _RULE_2_4, axis=0), atol=1e-5
      )
    with self.subTest(name="layer1_mlp_sparse"):
      np.testing.assert_allclose(
          l1_mlp, x @ sparsity_utils.sparsify(l1.mlp.wi_0.kernel.get_value(), _RULE_2_4, axis=0), atol=1e-5
      )
    with self.subTest(name="layer0_ple_dense"):
      np.testing.assert_allclose(l0_ple_gate, x @ l0.per_layer_input_gate.kernel.get_value(), atol=1e-5)
      np.testing.assert_allclose(l0_ple_proj, x @ l0.per_layer_projection.kernel.get_value(), atol=1e-5)
    with self.subTest(name="layer1_ple_dense"):
      np.testing.assert_allclose(l1_ple_gate, x @ l1.per_layer_input_gate.kernel.get_value(), atol=1e-5)
      np.testing.assert_allclose(l1_ple_proj, x @ l1.per_layer_projection.kernel.get_value(), atol=1e-5)

  def test_weight_sparsity_provider_all_layers_ple_exclusion_forward(self):
    """Forward pass through WeightSparsityProvider excludes PLE adapters even when all decoder layers are sparse."""

    class _LinearProj(nnx.Module):

      def __init__(self, key):
        self.kernel = nnx.Param(jax.random.normal(key, (8, 4), jnp.float32))

      def __call__(self, x):
        return jax.lax.dot_general(
            x, self.kernel.get_value(), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    class _SubMod(nnx.Module):
      pass

    class _PleLayer(nnx.Module):
      """Minimal decoder layer exercising forward dot_general across MLP and PLE."""

      def __init__(self, key):
        keys = jax.random.split(key, 3)
        self.mlp = _SubMod()
        self.mlp.wi_0 = _LinearProj(keys[0])
        self.per_layer_input_gate = _LinearProj(keys[1])
        self.per_layer_projection = _LinearProj(keys[2])

      def __call__(self, x):
        return self.mlp.wi_0(x), self.per_layer_input_gate(x), self.per_layer_projection(x)

    class _PleModel(nnx.Module):

      def __init__(self):
        self.decoder = _SubMod()
        self.decoder.layers_0 = _PleLayer(jax.random.key(40))

      def __call__(self, x):
        return self.decoder.layers_0(x)

    config = _sparsity_config(
        "scan_layers=false",
        "base_num_decoder_layers=1",
        "hidden_size_per_layer_input=16",
        "vocab_size_per_layer_input=64",
    )
    provider = quantizations.get_qt_provider(config)
    model = _PleModel()
    x = jax.random.normal(jax.random.key(41), (2, 8), jnp.float32)
    quantized_model = qwix.quantize_model(model, provider, x)
    mlp_out, ple_gate_out, ple_proj_out = quantized_model(x)

    l0 = model.decoder.layers_0
    with self.subTest(name="mlp_sparse"):
      np.testing.assert_allclose(
          mlp_out, x @ sparsity_utils.sparsify(l0.mlp.wi_0.kernel.get_value(), _RULE_2_4, axis=0), atol=1e-5
      )
    with self.subTest(name="ple_gate_dense"):
      np.testing.assert_allclose(ple_gate_out, x @ l0.per_layer_input_gate.kernel.get_value(), atol=1e-5)
    with self.subTest(name="ple_proj_dense"):
      np.testing.assert_allclose(ple_proj_out, x @ l0.per_layer_projection.kernel.get_value(), atol=1e-5)

  def _run_hybrid_moe_provider_parity(self, *, sparse_layers: str, eo_layers: str):
    """Runs forward and backward parity on a 3-layer MoE model quantized via `WeightSparsityProvider`."""
    overrides = [
        "hardware=cpu",
        "num_experts=4",
        "num_experts_per_tok=2",
        "base_num_decoder_layers=3",
        "base_emb_dim=8",
        "base_mlp_dim=8",
        "base_moe_mlp_dim=8",
        "dtype=float32",
        "weight_dtype=float32",
        "megablox=false",
        "sparse_matmul=false",
        "scan_layers=false",
        "per_device_batch_size=1",
        "max_target_length=4",
        f"weight_sparsity_experts_only_layers={eo_layers}",
    ]
    if sparse_layers:
      overrides.append(f"weight_sparsity_layers={sparse_layers}")
    cfg = _sparsity_config(*overrides)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    x = jax.random.normal(jax.random.key(51), (jax.device_count(), 4, 8), jnp.float32)

    class _LinearProj3D(nnx.Module):
      """Minimal 3D-activation linear projection using `dot_general`."""

      def __init__(self, key):
        self.kernel = nnx.Param(jax.random.normal(key, (8, 8), jnp.float32))

      def __call__(self, inp):
        return jax.lax.dot_general(
            inp, self.kernel.get_value(), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    class _SubMod(nnx.Module):
      pass

    class _MoeDecoderLayer(nnx.Module):
      """Minimal MoE layer combining `self_attention`, `shared_experts`, and `RoutedMoE` (with `gate`)."""

      def __init__(self, layer_seed):
        keys = jax.random.split(jax.random.key(layer_seed), 2)
        self.self_attention = _SubMod()
        self.self_attention.query = _LinearProj3D(keys[0])
        self.mlp = _SubMod()
        self.mlp.moe_block = _SubMod()
        self.mlp.moe_block.shared_experts = _SubMod()
        self.mlp.moe_block.shared_experts.wi_0 = _LinearProj3D(keys[1])
        self.mlp.moe_block.MoeBlock_0 = moe.RoutedMoE(  # pylint: disable=invalid-name
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", "mlp"),
            intermediate_dim=cfg.moe_mlp_dim,
            weight_dtype=jnp.float32,
            dtype=jnp.float32,
            rngs=nnx.Rngs(params=layer_seed + 100),
        )

      def __call__(self, inp):
        attn_out = self.self_attention.query(inp)
        shared_out = self.mlp.moe_block.shared_experts.wi_0(inp)
        routed_out, _, _ = self.mlp.moe_block.MoeBlock_0(inp)
        return attn_out + shared_out + routed_out

    class _MultiLayerMoeModel(nnx.Module):
      """Minimal 3-layer unscanned MoE decoder."""

      def __init__(self):
        self.decoder = _SubMod()
        for idx in range(3):
          setattr(self.decoder, f"layers_{idx}", _MoeDecoderLayer(60 + idx))

      def __call__(self, inp):
        out = inp
        layer_outputs = []
        for idx in range(3):
          out = out + 0.1 * getattr(self.decoder, f"layers_{idx}")(out)
          layer_outputs.append(out)
        return tuple(layer_outputs)

    whole_set = set(sparsity_utils.parse_layer_spec(sparse_layers)) if sparse_layers else set()
    eo_set = set(sparsity_utils.parse_layer_spec(eo_layers)) if eo_layers else set()

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref_model = _MultiLayerMoeModel()
      qwix_model = nnx.clone(ref_model)
      provider = quantizations.get_qt_provider(cfg)
      qwix_model = qwix.quantize_model(qwix_model, provider, x)

      # Pre-sparsify ref_model according to the expected whole-layer / experts-only / dense contract.
      for idx in range(3):
        layer = getattr(ref_model.decoder, f"layers_{idx}")
        if idx in whole_set:
          layer.self_attention.query.kernel.set_value(
              sparsity_utils.sparsify(layer.self_attention.query.kernel.get_value(), _RULE_2_4, axis=0)
          )
          layer.mlp.moe_block.shared_experts.wi_0.kernel.set_value(
              sparsity_utils.sparsify(layer.mlp.moe_block.shared_experts.wi_0.kernel.get_value(), _RULE_2_4, axis=0)
          )
        if idx in whole_set or idx in eo_set:
          routed = layer.mlp.moe_block.MoeBlock_0
          for name in ("wi_0", "wi_1", "wo"):
            param = getattr(routed, name)
            param.set_value(sparsity_utils.sparsify(param.get_value(), _RULE_2_4, axis=1))

      @nnx.jit
      def run_val_and_grad(mod, inp):
        def loss_fn(m):
          outputs = m(inp)
          return jnp.sum(outputs[-1] * outputs[-1]), outputs

        return nnx.value_and_grad(loss_fn, has_aux=True)(mod)

      (actual_loss, actual_outputs), actual_grads = run_val_and_grad(qwix_model, x)
      (ref_loss, ref_outputs), ref_grads = run_val_and_grad(ref_model, x)

    return actual_loss, ref_loss, actual_outputs, ref_outputs, actual_grads, ref_grads, qwix_model

  def _assert_multilayer_moe_parity(
      self,
      *,
      actual_loss,
      ref_loss,
      actual_outputs,
      ref_outputs,
      actual_grads,
      ref_grads,
      qwix_model,
      whole_layers: set[int],
      eo_layers: set[int],
  ):
    """Collects and reports any forward or gradient mismatches across all 3 MoE layers."""
    failures = []

    def _check_close(label, actual, expected):
      if not np.allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5):
        max_diff = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        failures.append(f"{label}: max_abs_diff={max_diff:.3e}")

    _check_close("loss", actual_loss, ref_loss)
    for idx, (act_out, exp_out) in enumerate(zip(actual_outputs, ref_outputs)):
      _check_close(f"layer_{idx}.forward_out", act_out, exp_out)
      act_l = getattr(actual_grads.decoder, f"layers_{idx}")
      ref_l = getattr(ref_grads.decoder, f"layers_{idx}")
      mod_l = getattr(qwix_model.decoder, f"layers_{idx}")

      attn_exp = ref_l.self_attention.query.kernel.get_value()
      shared_exp = ref_l.mlp.moe_block.shared_experts.wi_0.kernel.get_value()
      if idx in whole_layers:
        attn_keep = sparsity_utils.sparsify(mod_l.self_attention.query.kernel.get_value(), _RULE_2_4, axis=0) != 0
        shared_keep = (
            sparsity_utils.sparsify(mod_l.mlp.moe_block.shared_experts.wi_0.kernel.get_value(), _RULE_2_4, axis=0) != 0
        )
        attn_exp = jnp.where(attn_keep, attn_exp, 0.0)
        shared_exp = jnp.where(shared_keep, shared_exp, 0.0)
      _check_close(f"layer_{idx}.self_attention.query.grad", act_l.self_attention.query.kernel.get_value(), attn_exp)
      _check_close(
          f"layer_{idx}.shared_experts.wi_0.grad", act_l.mlp.moe_block.shared_experts.wi_0.kernel.get_value(), shared_exp
      )
      # Router gate stays unmasked on every layer.
      _check_close(
          f"layer_{idx}.gate.grad",
          act_l.mlp.moe_block.MoeBlock_0.gate.kernel.get_value(),
          ref_l.mlp.moe_block.MoeBlock_0.gate.kernel.get_value(),
      )
      for name in ("wi_0", "wi_1", "wo"):
        exp_g = getattr(ref_l.mlp.moe_block.MoeBlock_0, name).get_value()
        if idx in whole_layers or idx in eo_layers:
          keep = (
              sparsity_utils.sparsify(getattr(mod_l.mlp.moe_block.MoeBlock_0, name).get_value(), _RULE_2_4, axis=1) != 0
          )
          exp_g = jnp.where(keep, exp_g, 0.0)
        _check_close(
            f"layer_{idx}.MoeBlock_0.{name}.grad", getattr(act_l.mlp.moe_block.MoeBlock_0, name).get_value(), exp_g
        )

    if failures:
      self.fail("Hybrid MoE WeightSparsityProvider parity failed:\n" + "\n".join(failures))

  def test_weight_sparsity_provider_hybrid_whole_and_experts_only_fwd_bwd(self):
    """End-to-end WeightSparsityProvider dispatch for hybrid whole-layer + experts-only + dense MoE layers."""
    actual_loss, ref_loss, actual_outputs, ref_outputs, actual_grads, ref_grads, qwix_model = (
        self._run_hybrid_moe_provider_parity(sparse_layers="0", eo_layers="1")
    )
    self._assert_multilayer_moe_parity(
        actual_loss=actual_loss,
        ref_loss=ref_loss,
        actual_outputs=actual_outputs,
        ref_outputs=ref_outputs,
        actual_grads=actual_grads,
        ref_grads=ref_grads,
        qwix_model=qwix_model,
        whole_layers={0},
        eo_layers={1},
    )

  def test_weight_sparsity_provider_experts_only_layers_alone_fwd_bwd(self):
    """End-to-end WeightSparsityProvider dispatch for weight_sparsity_experts_only_layers alone."""
    actual_loss, ref_loss, actual_outputs, ref_outputs, actual_grads, ref_grads, qwix_model = (
        self._run_hybrid_moe_provider_parity(sparse_layers="", eo_layers="1")
    )
    self._assert_multilayer_moe_parity(
        actual_loss=actual_loss,
        ref_loss=ref_loss,
        actual_outputs=actual_outputs,
        ref_outputs=ref_outputs,
        actual_grads=actual_grads,
        ref_grads=ref_grads,
        qwix_model=qwix_model,
        whole_layers=set(),
        eo_layers={1},
    )


if __name__ == "__main__":
  absltest.main()
