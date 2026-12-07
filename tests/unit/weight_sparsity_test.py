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

import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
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
      "weight_sparsity_experts_only": False,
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


if __name__ == "__main__":
  absltest.main()
