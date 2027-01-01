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

"""Unit tests for muon_utils.py."""

# pylint: disable=protected-access

import contextlib
import io
import os
import unittest
from unittest import mock

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from flax import linen as nn
from flax import nnx
from optax.contrib._muon import MuonDimensionNumbers as mdn

from maxtext.common.common_types import DecoderBlockType
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import nnx_scan
from maxtext.optimizers import optimizers
from maxtext.utils import maxtext_muon_utils, maxtext_utils, model_creation_utils, muon_utils
from maxtext.utils.globals import MAXTEXT_PKG_DIR


class TestIsPathContainAny(unittest.TestCase):
  """Tests for _is_path_contain_any helper."""

  def test_returns_true_when_any_element_in_path(self):
    self.assertTrue(muon_utils._is_path_contain_any(("bias", "scale"), ("decoder", "bias")))

  def test_returns_false_when_no_element_in_path(self):
    self.assertFalse(muon_utils._is_path_contain_any(("bias", "scale"), ("decoder", "kernel")))

  def test_empty_tuples_returns_false(self):
    self.assertFalse(muon_utils._is_path_contain_any((), ("decoder", "kernel")))


class TestTransformLogic(unittest.TestCase):
  """Tests for transform_logic: covers every branch of the mapping."""

  # --- 1. Exclusions ---
  def test_scale_is_excluded(self):
    self.assertIsNone(muon_utils.transform_logic(("decoder", "norm", "scale")))

  def test_bias_is_excluded(self):
    self.assertIsNone(muon_utils.transform_logic(("decoder", "dense", "bias")))

  def test_bias_variant_is_excluded(self):
    # Bias names (e.g., in MoE with mlp_bias=True) are excluded across all expert projections.
    self.assertIsNone(muon_utils.transform_logic(("decoder", "moe_block", "wi_0_bias")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "GptOssMlp", "wi_0_bias")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "GptOssMlp", "wi_1_bias")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "GptOssMlp", "wo_bias")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "mlp", "mlp_bias")))

  def test_embedding_is_excluded(self):
    self.assertIsNone(muon_utils.transform_logic(("token_embedder", "embedding")))

  def test_logits_dense_is_excluded(self):
    self.assertIsNone(muon_utils.transform_logic(("decoder", "logits_dense", "kernel")))

  def test_attn_res_proj_is_excluded(self):
    self.assertIsNone(
        muon_utils.transform_logic(("decoder", "layers_0", "self_attention_res_proj", "kernel"), shape=(256, 1))
    )
    self.assertIsNone(muon_utils.transform_logic(("decoder", "layers_0", "mlp_res_proj", "kernel"), shape=(256, 1)))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "output_attn_res_proj", "kernel"), shape=(256, 1)))
    self.assertIsNone(
        muon_utils.transform_logic(("decoder", "scanned_blocks", "layers_0", "mlp_res_proj", "kernel"), shape=(256, 2, 1))
    )

  # --- 2.1 MoE ---
  def test_moe_wi_0_uses_last_two_axes(self):
    self.assertEqual(muon_utils.transform_logic(("decoder", "MoeBlock_0", "wi_0")), mdn((-2,), (-1,)))

  def test_moe_wi_1_uses_last_two_axes(self):
    self.assertEqual(muon_utils.transform_logic(("decoder", "MoeBlock_0", "wi_1")), mdn((-2,), (-1,)))

  def test_moe_wo_uses_last_two_axes(self):
    self.assertEqual(muon_utils.transform_logic(("decoder", "MoeBlock_0", "wo")), mdn((-2,), (-1,)))

  def test_moe_prefused_wi_uses_last_two_axes(self):
    self.assertEqual(muon_utils.transform_logic(("decoder", "MoeBlock_0", "wi")), mdn((-2,), (-1,)))
    self.assertEqual(muon_utils.transform_logic(("decoder", "routed_experts", "wi")), mdn((-2,), (-1,)))

  def test_qwen3_moe_block(self):
    self.assertEqual(muon_utils.transform_logic(("decoder", "moe_block", "wi_0")), mdn((-2,), (-1,)))
    self.assertEqual(muon_utils.transform_logic(("decoder", "moe_block", "wo")), mdn((-2,), (-1,)))

  def test_gpt_oss_mlp_moe(self):
    self.assertEqual(muon_utils.transform_logic(("decoder", "GptOssMlp", "wi_0")), mdn((-2,), (-1,)))
    self.assertEqual(muon_utils.transform_logic(("decoder", "GptOssMlp", "wo")), mdn((-2,), (-1,)))

  def test_moe_gate_uses_standard_axes(self):
    # 'gate' is a 2D router matrix [in_features, (num_layers), num_experts] -> standard (0,), (-1,).
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "MoeBlock_0", "gate", "kernel")),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "MoeBlock_0", "gate", "kernel"), include_routers=True),
        mdn((0,), (-1,)),
    )

  def test_moe_gate_excluded_when_include_routers_false(self):
    # When include_routers=False, MoE router/gate weights return None and optimize with AdamW.
    self.assertIsNone(muon_utils.transform_logic(("decoder", "MoeBlock_0", "gate", "kernel"), include_routers=False))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "moe_block", "gate", "kernel"), include_routers=False))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "GptOssMlp", "gate", "kernel"), include_routers=False))
    self.assertIsNone(
        muon_utils.transform_logic(
            ("decoder", "routed_experts", "gate", "kernel"),
            include_routers=False,
        )
    )
    self.assertIsNone(
        muon_utils.transform_logic(
            ("decoder", "DeepSeekMoeBlock_0", "MoeBlock_0", "gate", "kernel"),
            include_routers=False,
        )
    )
    self.assertIsNone(
        muon_utils.transform_logic(
            ("decoder", "Llama4MoEBlock_0", "MoeBlock_0", "gate", "kernel"),
            include_routers=False,
        )
    )
    self.assertIsNone(muon_utils.transform_logic(("decoder", "routed_moe", "gate", "kernel"), include_routers=False))

  def test_deepseek_and_llama4_routed_experts_use_last_two_axes(self):
    # Routed experts inside DeepSeek / LLaMA 4 MoE blocks are 3D/4D and use last two axes.
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "DeepSeekMoeBlock_0", "MoeBlock_0", "wi_0")),
        mdn((-2,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "DeepSeekMoeBlock_0", "MoeBlock_0", "wo")),
        mdn((-2,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "Llama4MoEBlock_0", "MoeBlock_0", "wi_0")),
        mdn((-2,), (-1,)),
    )

  def test_moe_shared_experts_use_standard_axes(self):
    # Shared experts in DeepSeek/LLaMA 4 are standard 2D MLPs and must not use routed expert axes.
    self.assertEqual(
        muon_utils.transform_logic(
            (
                "decoder",
                "DeepSeekMoeBlock_0",
                "shared_experts",
                "wi_0",
                "kernel",
            ),
            include_routers=True,
        ),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(
            (
                "decoder",
                "DeepSeekMoeBlock_0",
                "shared_experts",
                "wi_0",
                "kernel",
            ),
            include_routers=False,
        ),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(
            ("decoder", "DeepSeekMoeBlock_0", "shared_experts", "wo", "kernel"),
            include_routers=True,
        ),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(
            ("decoder", "Llama4MoEBlock_0", "shared_experts", "wi_0", "kernel"),
            include_routers=True,
        ),
        mdn((0,), (-1,)),
    )

  def test_moe_expert_weights_unaffected_by_include_routers_false(self):
    # Expert weights (wi, wo, gate_up_proj) must remain mdn((-2,), (-1,)) even if include_routers=False.
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "MoeBlock_0", "wi_0"), include_routers=False),
        mdn((-2,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "MoeBlock_0", "wi_1"), include_routers=False),
        mdn((-2,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "MoeBlock_0", "wo"), include_routers=False),
        mdn((-2,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "MoeBlock_0", "gate_up_proj"), include_routers=False),
        mdn((-2,), (-1,)),
    )

  def test_dense_mlp_gate_proj_unaffected_by_include_routers_false(self):
    # Dense MLP gate projections (e.g. SwiGLU) are not MoE routers and must remain standard mdn.
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "mlp", "gate_proj"), include_routers=False),
        mdn((0,), (-1,)),
    )

  def test_gate_up_proj_uses_last_two_axes(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "MoeBlock_0", "gate_up_proj")),
        mdn((-2,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "mlp", "gate_proj")),
        mdn((0,), (-1,)),
    )

  def test_1d_tensor_is_excluded(self):
    self.assertIsNone(muon_utils.transform_logic(("decoder", "mlp", "custom_param"), shape=(512,)))

  def test_2d_attention_projections_use_2d_axes(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "query"), shape=(512, 512)),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "out"), shape=(512, 512)),
        mdn((0,), (-1,)),
    )

  # --- 2.2 Self-attention ---
  def test_self_attention_out_projection(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "out")),
        mdn((0, -2), (-1,)),
    )

  def test_self_attention_query_projection(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "query")),
        mdn((0,), (-2, -1)),
    )

  def test_self_attention_key_projection(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "key")),
        mdn((0,), (-2, -1)),
    )

  def test_self_attention_value_projection(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "value")),
        mdn((0,), (-2, -1)),
    )

  def test_self_attention_wq_b_and_wkv_b(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "wq_b")),
        mdn((0,), (-2, -1)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "wkv_b")),
        mdn((0,), (-2, -1)),
    )

  def test_self_attention_per_head_qkv_projections(self):
    for proj_name in muon_utils.ATTENTION_QKV_NAMES:
      path = ("decoder", "self_attention", proj_name)
      self.assertEqual(
          muon_utils.transform_logic(path, shape=(512, 8, 64), per_head_qkv=False),
          mdn((0,), (-2, -1)),
      )
      self.assertEqual(
          muon_utils.transform_logic(path, shape=(512, 8, 64), per_head_qkv=True),
          mdn((0,), (-1,)),
      )
    # 2D QKV stays standard and `out` stays flattened across heads.
    self.assertEqual(
        muon_utils.transform_logic(
            ("decoder", "self_attention", "query"),
            shape=(512, 512),
            per_head_qkv=True,
        ),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(
            ("decoder", "self_attention", "out"),
            shape=(8, 64, 512),
            per_head_qkv=True,
        ),
        mdn((0, -2), (-1,)),
    )

  def test_self_attention_mla_wq_a_is_standard(self):
    # wq_a / wkv_a are MLA down-projections; they fall through the self_attention branch
    # to standard mdn((0,), (-1,)).
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "wq_a")),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "wkv_a")),
        mdn((0,), (-1,)),
    )

  def test_self_attention_mla_output_gate(self):
    # Head-expanded MLA g_proj (Kimi-K3): [emb, heads, v_head_dim] (unscanned) / [emb, layers, heads, v_head_dim]
    # (scanned) orthogonalizes [emb, heads * v_head_dim] like wq_b / wkv_b.
    for shape in ((256, 4, 32), (256, 2, 4, 32)):
      self.assertEqual(
          muon_utils.transform_logic(("decoder", "layers_3", "self_attention", "g_proj", "kernel"), shape=shape),
          mdn((0,), (-2, -1)),
      )
    # Flat 2D g_proj (e.g. KDA) keeps the standard mapping.
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "layers_0", "self_attention", "g_proj", "kernel"), shape=(256, 128)),
        mdn((0,), (-1,)),
    )
    # A flat g_proj under a scanned stack is 3D [emb, layers, out]: the layer axis stays a batch axis.
    for path in (
        ("decoder", "scanned_blocks", "layers_0", "self_attention", "g_proj", "kernel"),  # Kimi-K3 scanned KDA
        ("decoder", "layers", "self_attention", "g_proj", "kernel"),  # e.g. Ming scanned KDA / MLA
    ):
      self.assertEqual(muon_utils.transform_logic(path, shape=(256, 22, 128)), mdn((0,), (-1,)))
    # The scanned head-expanded MLA gate is 4D and keeps the head-aware mapping.
    self.assertEqual(
        muon_utils.transform_logic(
            ("decoder", "scanned_blocks", "layers_3", "self_attention", "g_proj", "kernel"), shape=(256, 22, 4, 32)
        ),
        mdn((0,), (-2, -1)),
    )

  def test_kimi_k3_scanned_kda_out_is_standard(self):
    # Kimi-K3 scanned KDA `out` is a flat [in, layers, out] projection, not a head-expanded [heads, head_dim, out].
    self.assertEqual(
        muon_utils.transform_logic(
            ("decoder", "scanned_blocks", "layers_0", "self_attention", "out", "kernel"), shape=(384, 22, 256)
        ),
        mdn((0,), (-1,)),
    )
    # Scanned MLA `out` is 4D [heads, layers, head_dim, out] and keeps the head-aware mapping.
    self.assertEqual(
        muon_utils.transform_logic(
            ("decoder", "scanned_blocks", "layers_3", "self_attention", "out", "kernel"), shape=(4, 22, 32, 256)
        ),
        mdn((0, -2), (-1,)),
    )

  # --- 3. Standard ---
  def test_standard_weight(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "mlp", "kernel")),
        mdn((0,), (-1,)),
    )

  # --- 4. DeepSeek V4 Specific ---
  def test_deepseek_v4_exclusions(self):
    # Scale, beta, base, sinks, and tid2eid nested segments should be excluded (None)
    self.assertIsNone(muon_utils.transform_logic(("decoder", "hc_head", "hc_scale")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "hc_head", "hc_base")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "layers", "layers_0", "mhc_attention", "res_beta")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "layers", "layers_0", "mhc_attention", "res_alpha_scale")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "layers", "layers_0", "self_attention", "sinks")))
    self.assertIsNone(
        muon_utils.transform_logic(("decoder", "layers", "layers_0", "mlp", "MoeBlock_0", "gate", "tid2eid"))
    )
    self.assertIsNone(
        muon_utils.transform_logic(("decoder", "layers", "layers_0", "self_attention", "rotary_embedding", "inv_freq"))
    )

  def test_deepseek_v4_mhc_alpha_projections(self):
    # Alpha projection matrices in MHC are 2D dense linear projections
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "layers", "layers_0", "mhc_attention", "pre_alpha")),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "layers", "layers_0", "mhc_attention", "post_alpha")),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "layers", "layers_0", "mhc_attention", "res_alpha")),
        mdn((0,), (-1,)),
    )

  def test_deepseek_v4_self_attention_grouped_projection(self):
    # o_a_proj is a grouped linear layer [o_groups, (layers), in_features_per_group, out_features_per_group]
    # with reduction on in_features_per_group (-2) and output on out_features_per_group (-1)
    self.assertEqual(muon_utils.transform_logic(("decoder", "self_attention", "o_a_proj")), mdn((-2,), (-1,)))

  def test_deepseek_v4_position_bias_is_standard_weight(self):
    # position_bias in DeepSeek V4 compressed attention is a 2D weight matrix (not a 1D bias vector),
    # so it receives standard Muon dimension numbers mdn((0,), (-1,)).
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "csa_compressor", "position_bias")),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "self_attention", "hca_compressor", "position_bias")),
        mdn((0,), (-1,)),
    )

  # --- 5. Qwen3-Next Specific ---
  def test_qwen3_next_moe_routed_experts(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "mlp", "routed_experts", "wi_0")),
        mdn((-2,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "mlp", "routed_experts", "wi_1")),
        mdn((-2,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "mlp", "routed_experts", "wo")),
        mdn((-2,), (-1,)),
    )

  def test_qwen3_next_gdn_projections(self):
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "gdn", "in_proj_qkvz")),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "gdn", "in_proj_ba")),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "gdn", "out_proj")),
        mdn((0,), (-1,)),
    )

  def test_muir_and_gdn_out_proj_and_in_proj_qkv(self):
    # Muir self_attention out_proj stays head-expanded; GDN/non-self_attention out_proj stays flat 2D.
    self.assertEqual(
        muon_utils.transform_logic(("decoder", "layers_0", "self_attention", "out_proj", "kernel"), shape=(4, 16, 64)),
        mdn((0, -2), (-1,)),
    )
    for path, shape in (
        (("decoder", "attention", "out_proj", "kernel"), (64, 4, 16, 64)),
        (("decoder", "layers", "self_attn", "out_proj", "kernel"), (64, 2, 64)),
    ):
      self.assertEqual(muon_utils.transform_logic(path, shape=shape), mdn((0,), (-1,)))
    # Muir in_proj_qkv honors both scan_layers and num_scan_axes, including under SCANNED_LAYER_NAMES paths.
    qkv_path = ("decoder", "layers", "self_attention", "in_proj_qkv", "kernel")
    for kw, shape in (
        ({"scan_layers": False}, (64, 4, 3, 16)),
        ({"scan_layers": True}, (64, 2, 4, 3, 16)),
        ({"num_scan_axes": 0}, (64, 4, 3, 16)),
        ({"num_scan_axes": 1}, (64, 2, 4, 3, 16)),
    ):
      self.assertEqual(muon_utils.transform_logic(qkv_path, shape=shape, **kw), mdn((0,), (-3, -2, -1)))
    self.assertEqual(muon_utils.transform_logic(qkv_path, shape=(64, 2, 2, 4, 16), num_scan_axes=2), mdn((0,), (-2, -1)))
    self.assertEqual(
        muon_utils.transform_logic(qkv_path, shape=(64, 4, 3, 16), num_scan_axes=0, per_head_qkv=True),
        mdn((0,), (-1,)),
    )
    self.assertEqual(
        muon_utils.get_stacked_dimension_numbers(qkv_path, shape=(2, 64, 4, 3, 16), scan_axes=(0,), scan_layers=None),
        mdn((1,), (-3, -2, -1)),
    )

  def test_qwen3_next_exclusions(self):
    self.assertIsNone(muon_utils.transform_logic(("decoder", "gdn", "A_log")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "gdn", "dt_bias")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "gdn", "conv1d")))
    self.assertIsNone(muon_utils.transform_logic(("decoder", "mlp", "shared_expert_gate")))


class TestGetTransformTree(unittest.TestCase):
  """Tests for get_transform_tree: recursive dict walk that applies transform_logic."""

  def test_nested_dict_is_walked(self):
    tree = {"decoder": {"self_attention": {"out": 0}, "mlp": {"kernel": 0}}}
    result = muon_utils.get_transform_tree(tree)
    self.assertEqual(result["decoder"]["self_attention"]["out"], mdn((0, -2), (-1,)))
    self.assertEqual(result["decoder"]["mlp"]["kernel"], mdn((0,), (-1,)))

  def test_excluded_leaves_become_none(self):
    tree = {"decoder": {"norm": {"scale": 0}}}
    self.assertIsNone(muon_utils.get_transform_tree(tree)["decoder"]["norm"]["scale"])

  def test_non_dict_leaf_at_root_returns_transform(self):
    # If the tree itself is a leaf, path=() and transform_logic returns the standard mdn.
    self.assertEqual(muon_utils.get_transform_tree(0), mdn((0,), (-1,)))

  def test_get_transform_tree_with_include_routers_toggle(self):
    tree = {
        "decoder": {
            "MoeBlock_0": {
                "gate": {"kernel": 0},
                "wi_0": 0,
            },
            "mlp": {"gate_proj": 0},
        }
    }
    result_true = muon_utils.get_transform_tree(tree, include_routers=True)
    self.assertEqual(result_true["decoder"]["MoeBlock_0"]["gate"]["kernel"], mdn((0,), (-1,)))
    self.assertEqual(result_true["decoder"]["MoeBlock_0"]["wi_0"], mdn((-2,), (-1,)))
    self.assertEqual(result_true["decoder"]["mlp"]["gate_proj"], mdn((0,), (-1,)))

    result_false = muon_utils.get_transform_tree(tree, include_routers=False)
    self.assertIsNone(result_false["decoder"]["MoeBlock_0"]["gate"]["kernel"])
    self.assertEqual(result_false["decoder"]["MoeBlock_0"]["wi_0"], mdn((-2,), (-1,)))
    self.assertEqual(result_false["decoder"]["mlp"]["gate_proj"], mdn((0,), (-1,)))


class _AttentionSubModule(nnx.Module):

  def __init__(self):
    self.out = nnx.Param(jnp.ones((2, 4, 8)))


class _MoeSubModule(nnx.Module):

  def __init__(self):
    self.gate = nnx.Module()
    self.gate.kernel = nnx.Param(jnp.ones((4, 8)))
    self.wi_0 = nnx.Param(jnp.ones((8, 4, 8)))


class _MoeLikeNNXModel(nnx.Module):
  """Small NNX model whose param paths exercise the NNX branch of get_muon_weight_dimension_numbers."""

  def __init__(self, rngs):
    # Names are chosen so transform_logic matches each of the meaningful branches:
    # - w_standard: default mdn
    # - self_attention.out: attention-out mdn
    # - scale: excluded (None)
    # - MoeBlock_0: router gate + routed expert weights
    self.w_standard = nnx.Param(jnp.ones((4, 8)))
    self.self_attention = _AttentionSubModule()
    self.scale = nnx.Param(jnp.ones((8,)))
    self.MoeBlock_0 = _MoeSubModule()


class TestGetMuonWeightDimensionNumbersNNX(parameterized.TestCase):
  """Covers the NNX branch of get_muon_weight_dimension_numbers (isinstance(model, nnx.Module))."""

  def setUp(self):
    self.model = _MoeLikeNNXModel(rngs=nnx.Rngs(0))

  def test_nnx_model_dispatches_to_tree_map_with_path(self):
    """NNX branch should produce an nnx.State tree with transform_logic applied per leaf."""
    result = muon_utils.get_muon_weight_dimension_numbers(self.model, config=None)

    # Result is an nnx.State whose top-level keys mirror the model attributes.
    self.assertIn("w_standard", result)
    self.assertIn("self_attention", result)
    self.assertIn("out", result["self_attention"])
    self.assertIn("scale", result)

    # NNX Variables are walked by jax.tree_util.tree_map_with_path, so the returned
    # tree replaces each Variable's value with transform_logic(path_strings).
    # 'scale' matches the exclusion branch → value is None.
    self.assertIsNone(result["scale"])
    # 'w_standard' does not trigger any special rule → standard mdn.
    self.assertEqual(result["w_standard"], mdn((0,), (-1,)))
    self.assertEqual(result["self_attention"]["out"], mdn((0, -2), (-1,)))
    self.assertEqual(result["MoeBlock_0"]["gate"]["kernel"], mdn((0,), (-1,)))
    self.assertEqual(result["MoeBlock_0"]["wi_0"], mdn((-2,), (-1,)))

  def test_nnx_model_respects_muon_include_routers_config(self):
    cfg_true = mock.MagicMock(muon_include_routers=True)
    result_true = muon_utils.get_muon_weight_dimension_numbers(self.model, config=cfg_true)
    self.assertEqual(result_true["MoeBlock_0"]["gate"]["kernel"], mdn((0,), (-1,)))
    self.assertEqual(result_true["MoeBlock_0"]["wi_0"], mdn((-2,), (-1,)))

    cfg_false = mock.MagicMock(muon_include_routers=False)
    result_false = muon_utils.get_muon_weight_dimension_numbers(self.model, config=cfg_false)
    self.assertIsNone(result_false["MoeBlock_0"]["gate"]["kernel"])
    self.assertEqual(result_false["MoeBlock_0"]["wi_0"], mdn((-2,), (-1,)))

  @parameterized.named_parameters(
      {"testcase_name": "optax_muon", "sharded": False, "with_config": True},
      {"testcase_name": "maxtext_muon", "sharded": True, "with_config": True},
      {"testcase_name": "optax_muon_no_config", "sharded": False, "with_config": False},
      {"testcase_name": "maxtext_muon_no_config", "sharded": True, "with_config": False},
  )
  def test_split_mhc_alphas_reduce_rate_and_embed_axes(self, sharded, with_config):
    model = nnx.Module()
    model.mhc_attention = nnx.Module()
    model.mhc_attention.pre_alpha = nnx.Param(jnp.ones((4, 8, 4)))
    model.mhc_mlp = nnx.Module()
    model.mhc_mlp.res_alpha = _scanned_param((4, 2, 8, 16), 1, (None, "layers", "activation_embed", None))
    # The flat [k*d, n] layout keeps the standard 2D rule.
    model.mhc_mlp.post_alpha = nnx.Param(jnp.ones((32, 4)))
    config = mock.Mock(mhc_split_axis_contraction=True, muon_include_routers=True, logical_axis_rules=())

    if sharded:
      mesh = jax.sharding.Mesh(jax.devices()[:1], ("data",))
      result = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(
          model, config if with_config else None, mesh=mesh
      )
    else:
      result = muon_utils.get_muon_weight_dimension_numbers(model, config if with_config else None)

    def axes(dim):
      return dim.reduction_axis, dim.output_axis

    self.assertEqual(axes(result["mhc_attention"]["pre_alpha"]), ((0, 1), (-1,)))
    self.assertEqual(axes(result["mhc_mlp"]["res_alpha"]), ((0, 2), (-1,)))
    self.assertEqual(axes(result["mhc_mlp"]["post_alpha"]), ((0,), (-1,)))

  def test_nnx_verbose_path_executes_print_debug(self):
    """verbose=True should also execute _print_structure_debug without raising."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      muon_utils.get_muon_weight_dimension_numbers(self.model, config=None, verbose=True)
    self.assertIn("Model Structure", buf.getvalue())
    self.assertIn("Muon Dimension Numbers", buf.getvalue())


class TestPrintStructureDebug(unittest.TestCase):
  """Covers both branches of get_leaf_info inside _print_structure_debug."""

  def test_handles_logically_partitioned_leaf(self):
    """Linen leaves are nn.LogicallyPartitioned; the helper should return {shape, names}."""
    leaf = nn.LogicallyPartitioned(value=jax.ShapeDtypeStruct((4, 8), jnp.float32), names=("embed", "mlp"))
    tree = {"params": {"kernel": leaf}}

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      muon_utils._print_structure_debug(
          tree,
          muon_weight_dimension_numbers={"params": {"kernel": mdn((0,), (-1,))}},
      )
    out = buf.getvalue()
    self.assertIn("(4, 8)", out)
    self.assertIn("embed", out)

  def test_handles_shape_dtype_struct_leaf(self):
    """NNX abstract leaves are ShapeDtypeStruct directly; the helper should return {shape}."""
    tree = {"kernel": jax.ShapeDtypeStruct((16, 32), jnp.float32)}

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      muon_utils._print_structure_debug(tree, muon_weight_dimension_numbers={"kernel": mdn((0,), (-1,))})
    out = buf.getvalue()
    self.assertIn("(16, 32)", out)


class TestLayerScanInvariance(unittest.TestCase):
  """Verifies Muon dimension mapping is invariant to layer scanning."""

  def test_transform_tree_identical_with_and_without_layer_scan(self):
    """Parameter paths return identical dimension specs with/without scan."""
    unscanned_tree = {
        "decoder": {
            "self_attention": {
                "query": jax.ShapeDtypeStruct((512, 8, 64), jnp.float32),
                "out": jax.ShapeDtypeStruct((8, 64, 512), jnp.float32),
            },
            "mlp": {
                "wi_0": jax.ShapeDtypeStruct((512, 2048), jnp.float32),
                "wo": jax.ShapeDtypeStruct((2048, 512), jnp.float32),
            },
            "norm": {
                "scale": jax.ShapeDtypeStruct((512,), jnp.float32),
            },
        }
    }
    # Place layer dimension (num_layers=12) on axis 1 (param_scan_axis=1) for
    # all layers to simulate layer scanning.
    scanned_tree = {
        "decoder": {
            "self_attention": {
                "query": jax.ShapeDtypeStruct((512, 12, 8, 64), jnp.float32),
                "out": jax.ShapeDtypeStruct((8, 12, 64, 512), jnp.float32),
            },
            "mlp": {
                "wi_0": jax.ShapeDtypeStruct((512, 12, 2048), jnp.float32),
                "wo": jax.ShapeDtypeStruct((2048, 12, 512), jnp.float32),
            },
            "norm": {
                "scale": jax.ShapeDtypeStruct((512, 12), jnp.float32),
            },
        }
    }

    unscanned_mdn = muon_utils.get_transform_tree(unscanned_tree)
    scanned_mdn = muon_utils.get_transform_tree(scanned_tree)

    self.assertEqual(unscanned_mdn, scanned_mdn)

  def test_relative_dimensions_resolve_consistent_matrix_features(self):
    """Dimension numbers index same feature axes regardless of scan axis."""
    # Standard MLP: 2D unscanned vs 3D scanned (param_scan_axis = 1, num_layers = 12)
    mlp_unscanned_shape = (512, 2048)
    mlp_scanned_shape = (512, 12, 2048)
    mlp_mdn = muon_utils.transform_logic(("decoder", "mlp", "kernel"))

    # Reduction axis (0) and Output axis (-1) point to identical feature sizes
    self.assertEqual(mlp_unscanned_shape[mlp_mdn.reduction_axis[0]], 512)
    self.assertEqual(mlp_scanned_shape[mlp_mdn.reduction_axis[0]], 512)
    self.assertEqual(mlp_unscanned_shape[mlp_mdn.output_axis[0]], 2048)
    self.assertEqual(mlp_scanned_shape[mlp_mdn.output_axis[0]], 2048)

    # Attention QKV: 3D unscanned vs 4D scanned (param_scan_axis = 1, num_layers = 12)
    qkv_unscanned_shape = (512, 8, 64)
    qkv_scanned_shape = (512, 12, 8, 64)
    qkv_mdn = muon_utils.transform_logic(("decoder", "self_attention", "query"))

    self.assertEqual(qkv_unscanned_shape[qkv_mdn.reduction_axis[0]], 512)
    self.assertEqual(qkv_scanned_shape[qkv_mdn.reduction_axis[0]], 512)
    self.assertEqual(tuple(qkv_unscanned_shape[ax] for ax in qkv_mdn.output_axis), (8, 64))
    self.assertEqual(tuple(qkv_scanned_shape[ax] for ax in qkv_mdn.output_axis), (8, 64))

    # Attention Out: 3D unscanned vs 4D scanned (param_scan_axis = 1, num_layers = 12)
    out_unscanned_shape = (8, 64, 512)
    out_scanned_shape = (8, 12, 64, 512)
    out_mdn = muon_utils.transform_logic(("decoder", "self_attention", "out"))

    self.assertEqual(
        tuple(out_unscanned_shape[ax] for ax in out_mdn.reduction_axis),
        (8, 64),
    )
    self.assertEqual(
        tuple(out_scanned_shape[ax] for ax in out_mdn.reduction_axis),
        (8, 64),
    )
    self.assertEqual(out_unscanned_shape[out_mdn.output_axis[0]], 512)
    self.assertEqual(out_scanned_shape[out_mdn.output_axis[0]], 512)


def _scanned_param(shape, scan_axis, logical_axes, partition_name="layers"):
  """An nnx.Param carrying the scan metadata `nnx_scan.create_scanned_layers` attaches."""
  return nnx.Param(
      jnp.zeros(shape),
      sharding_names=logical_axes,
      **{nnx.PARTITION_NAME: partition_name, "param_scan_axis": scan_axis},
  )


class TestScanAxes(unittest.TestCase):
  """get_scan_axes reads the layer axes of a scanned parameter from its metadata."""

  def test_unscanned_param_has_no_scan_axes(self):
    self.assertEqual(muon_utils.get_scan_axes(nnx.Param(jnp.zeros((4, 8)))), ())

  def test_scan_axis_comes_from_metadata(self):
    self.assertEqual(muon_utils.get_scan_axes(_scanned_param((3, 4, 8), 0, ("layers", "embed", "mlp"))), (0,))
    self.assertEqual(muon_utils.get_scan_axes(_scanned_param((4, 3, 8), 1, ("embed", "layers", "mlp"))), (1,))

  def test_nested_block_scan_adds_the_local_layers_axis(self):
    param = _scanned_param((2, 3, 4, 8), 0, ("layers", "local_layers", "embed", "mlp"))
    self.assertEqual(muon_utils.get_scan_axes(param), (0, 1))
    param = _scanned_param((4, 2, 3, 8), 1, ("embed", "layers", "local_layers", "mlp"))
    self.assertEqual(muon_utils.get_scan_axes(param), (1, 2))

  def test_list_logical_axes(self):
    param = _scanned_param((4, 2, 3, 8), 1, ["embed", "layers", "local_layers", "mlp"])
    self.assertEqual(muon_utils.get_scan_axes(param), (1, 2))

  def test_nested_scan_of_list_named_layers(self):
    # create_scanned_layers normalizes list logical axes, so a nested stack still records its local_layers axis.
    class Layer(nnx.Module):

      def __init__(self, rngs):
        del rngs  # Unused.
        self.kernel = nnx.Param(jnp.zeros((4, 8)), sharding_names=["embed", "mlp"])

    class Block(nnx.Module):

      def __init__(self, rngs):
        self.local_layers = nnx_scan.create_scanned_layers(
            Layer, length=3, param_scan_axis=1, metadata_axis_name="local_layers", rngs=rngs
        )

    blocks = nnx_scan.create_scanned_layers(
        Block, length=2, param_scan_axis=1, metadata_axis_name="layers", rngs=nnx.Rngs(0)
    )
    self.assertEqual(blocks.local_layers.kernel.get_value().shape, (4, 2, 3, 8))
    self.assertEqual(muon_utils.get_scan_axes(blocks.local_layers.kernel), (1, 2))

  def test_inner_scan_alone_is_a_single_axis(self):
    param = _scanned_param((3, 4, 8), 0, ("local_layers", "embed", "mlp"), partition_name="local_layers")
    self.assertEqual(muon_utils.get_scan_axes(param), (0,))

  def test_stack_too_low_rank_for_the_scan_axis_keeps_it_in_front(self):
    self.assertEqual(muon_utils.get_scan_axes(_scanned_param((3,), 1, ("layers",))), (0,))


class TestToStackedLayout(unittest.TestCase):
  """to_stacked_layout maps feature-axis dimension numbers onto the stacked layout."""

  def test_identity_without_scan_axes_or_numbers(self):
    self.assertEqual(muon_utils.to_stacked_layout(mdn((0,), (-1,)), 2, ()), mdn((0,), (-1,)))
    self.assertIsNone(muon_utils.to_stacked_layout(None, 3, (0,)))

  def test_scan_axis_1_leaves_the_numbers_unchanged(self):
    self.assertEqual(muon_utils.to_stacked_layout(mdn((0,), (-1,)), 3, (1,)), mdn((0,), (-1,)))
    self.assertEqual(muon_utils.to_stacked_layout(mdn((0, -2), (-1,)), 4, (1,)), mdn((0, -2), (-1,)))

  def test_scan_axis_0_shifts_the_leading_feature_axes(self):
    # [layers, in, out]: reduce over `in`, not over the layers.
    self.assertEqual(muon_utils.to_stacked_layout(mdn((0,), (-1,)), 3, (0,)), mdn((1,), (-1,)))
    # [layers, heads, head_dim, out]
    self.assertEqual(muon_utils.to_stacked_layout(mdn((0, -2), (-1,)), 4, (0,)), mdn((1, -2), (-1,)))
    # [layers, experts, in, out]
    self.assertEqual(muon_utils.to_stacked_layout(mdn((-2,), (-1,)), 4, (0,)), mdn((-2,), (-1,)))

  def test_stacked_vectors_are_left_alone(self):
    # [layers, features]: one feature axis, so reduction and output cannot both be feature axes.
    self.assertEqual(muon_utils.to_stacked_layout(mdn((0,), (-1,)), 2, (0,)), mdn((0,), (-1,)))

  def test_nested_scan_axes(self):
    # [blocks, local, in, out] and [in, blocks, local, out]
    self.assertEqual(muon_utils.to_stacked_layout(mdn((0,), (-1,)), 4, (0, 1)), mdn((2,), (-1,)))
    self.assertEqual(muon_utils.to_stacked_layout(mdn((0,), (-1,)), 4, (1, 2)), mdn((0,), (-1,)))


class _ScannedNNXModel(nnx.Module):
  """Layers stacked on axis 0, as `param_scan_axis=0` lays them out."""

  def __init__(self):
    self.layers = nnx.Module()
    self.layers.mlp = _scanned_param((3, 4, 8), 0, ("layers", "embed", "mlp"))
    self.layers.self_attention = nnx.Module()
    self.layers.self_attention.out = _scanned_param((3, 2, 4, 8), 0, ("layers", "heads", "kv", "embed"))


class TestScannedNNXModel(unittest.TestCase):
  """get_muon_weight_dimension_numbers never reduces over a scanned parameter's layer axis."""

  def test_layer_axis_is_skipped(self):
    result = muon_utils.get_muon_weight_dimension_numbers(_ScannedNNXModel(), config=None)
    self.assertEqual(result["layers"]["mlp"], mdn((1,), (-1,)))
    self.assertEqual(result["layers"]["self_attention"]["out"], mdn((1, -2), (-1,)))


def _dimension_numbers_by_path(model_name, param_scan_axis, sharded=False, per_head_qkv=False, extra_args=()):
  """Returns {path: (shape, scan axes, Muon dimension numbers)} for every parameter of `model_name`.

  `sharded` selects MaxText's Muon (`ShardedMuonDimensionNumbers`) over Optax's (`MuonDimensionNumbers`).
  `extra_args` are further `key=value` config overrides.
  """
  config = pyconfig.initialize(
      [
          None,
          os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml"),
          f"model_name={model_name}",
          f"param_scan_axis={param_scan_axis}",
          f"muon_per_head_qkv={per_head_qkv}",
          "attention=dot_product",
          "skip_jax_distributed_system=True",
          # A layer count unlike any feature dim, so that indexing a layer axis cannot pass for a feature axis.
          "override_model_config=True",
          "base_num_decoder_layers=20",
          *extra_args,
      ]
  )
  mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  _, model = model_creation_utils.create_nnx_abstract_model(config, mesh)
  _, params, _ = nnx.split(model, nnx.Param, ...)
  if sharded:
    dimension_numbers = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(model, config, mesh=mesh)
  else:
    dimension_numbers = muon_utils.get_muon_weight_dimension_numbers(model, config)
  return {
      tuple(path): (variable.get_value().shape, muon_utils.get_scan_axes(variable), dim)
      for (path, variable), (_, dim) in zip(nnx.to_flat_state(params), nnx.to_flat_state(dimension_numbers), strict=True)
  }


class TestScannedLayoutDimensionNumbers(parameterized.TestCase):
  """Muon reduces over the same feature axes of a real model whatever its param_scan_axis."""

  @parameterized.product(
      model_name=("llama3.1-8b", "qwen3-30b-a3b", "qwen3-next-80b-a3b", "deepseek3-test"), sharded=(False, True)
  )
  def test_feature_axes_match_across_scan_axes(self, model_name, sharded):
    layer_major = _dimension_numbers_by_path(model_name, param_scan_axis=0, sharded=sharded)
    feature_major = _dimension_numbers_by_path(model_name, param_scan_axis=1, sharded=sharded)
    self.assertEqual(layer_major.keys(), feature_major.keys())

    def sizes(shape, axes):
      return tuple(shape[axis] for axis in axes)

    def feature_spec(shape, scan_axes, sharding):
      # The partitioning of each feature axis, with the layer-scan axes dropped.
      self.assertLessEqual(len(sharding.spec), len(shape))
      spec = tuple(sharding.spec) + (None,) * (len(shape) - len(sharding.spec))
      return tuple(entry for axis, entry in enumerate(spec) if axis not in scan_axes)

    remapped = 0
    for path, (shape, scan_axes, dim) in layer_major.items():
      reference_shape, reference_scan_axes, reference_dim = feature_major[path]
      with self.subTest(path=path):
        self.assertEqual(dim is None, reference_dim is None)
        if dim is None:
          continue
        self.assertEqual(sizes(shape, dim.reduction_axis), sizes(reference_shape, reference_dim.reduction_axis))
        self.assertEqual(sizes(shape, dim.output_axis), sizes(reference_shape, reference_dim.output_axis))
        if sharded:
          self.assertEqual(
              feature_spec(shape, scan_axes, dim.sharding),
              feature_spec(reference_shape, reference_scan_axes, reference_dim.sharding),
          )
        remapped += (dim.reduction_axis, dim.output_axis) != (reference_dim.reduction_axis, reference_dim.output_axis)
    # The scanned parameters' dimension numbers do move with the layer axis.
    self.assertGreater(remapped, 0)

  @parameterized.product(model_name=("llama3.1-8b", "deepseek3-test"), sharded=(False, True))
  def test_per_head_qkv_on_real_models(self, model_name, sharded):
    """muon_per_head_qkv=True drops the head axis from QKV outputs, leaves `out` flattened, and is scan-axis invariant."""
    default_ax0 = _dimension_numbers_by_path(model_name, param_scan_axis=0, sharded=sharded, per_head_qkv=False)
    per_head_ax0 = _dimension_numbers_by_path(model_name, param_scan_axis=0, sharded=sharded, per_head_qkv=True)
    per_head_ax1 = _dimension_numbers_by_path(model_name, param_scan_axis=1, sharded=sharded, per_head_qkv=True)

    changed_qkv = 0
    checked_out = 0
    for path, (shape, _, dim_default) in default_ax0.items():
      _, _, dim_ph0 = per_head_ax0[path]
      shape1, _, dim_ph1 = per_head_ax1[path]
      if dim_default is None:
        self.assertIsNone(dim_ph0)
        continue
      self.assertIsNotNone(dim_ph0)
      self.assertIsNotNone(dim_ph1)
      # Feature sizes must match across param_scan_axis=0 and 1.
      self.assertEqual(
          tuple(shape[ax] for ax in dim_ph0.reduction_axis),
          tuple(shape1[ax] for ax in dim_ph1.reduction_axis),
      )
      self.assertEqual(
          tuple(shape[ax] for ax in dim_ph0.output_axis),
          tuple(shape1[ax] for ax in dim_ph1.output_axis),
      )
      is_attn = any(block in path for block in muon_utils.ATTENTION_BLOCK_NAMES)
      is_qkv = is_attn and any(name in path for name in muon_utils.ATTENTION_QKV_NAMES) and len(shape) > 2
      if is_qkv:
        # Per-head QKV drops the head axis from output_axis, leaving only the last axis (head_dim).
        self.assertEqual(len(dim_default.output_axis), 2)
        self.assertEqual(dim_ph0.output_axis, (-1,))
        self.assertEqual(dim_ph0.reduction_axis, dim_default.reduction_axis)
        changed_qkv += 1
      else:
        # All non-QKV parameters (including attention `out`) are unchanged.
        self.assertEqual(dim_ph0.reduction_axis, dim_default.reduction_axis)
        self.assertEqual(dim_ph0.output_axis, dim_default.output_axis)
        if is_attn and "out" in path and len(shape) > 2:
          checked_out += 1

    self.assertGreater(changed_qkv, 0)
    self.assertGreater(checked_out, 0)


class _PrefusedMoeNNXModel(nnx.Module):
  """NNX model containing a pre-fused routed MoE `wi` parameter and non-prefused leaves."""

  def __init__(self):
    self.MoeBlock_0 = nnx.Module()  # pylint: disable=invalid-name
    self.MoeBlock_0.gate = nnx.Module()
    self.MoeBlock_0.gate.kernel = nnx.Param(jnp.ones((4, 8)))
    self.MoeBlock_0.wi = nnx.Param(jnp.ones((8, 4, 16)))
    self.MoeBlock_0.wo = nnx.Param(jnp.ones((8, 8, 4)))
    self.shared_experts = nnx.Module()
    self.shared_experts.wi = nnx.Param(jnp.ones((4, 16)))
    self.scale = nnx.Param(jnp.ones((4,)))


class TestPrefusedMoeWiHelpers(unittest.TestCase):
  """Tests for is_prefused_moe_wi_path and get_split_output_chunks_tree for pre-fused MoE."""

  def test_is_prefused_moe_wi_path(self):
    self.assertTrue(muon_utils.is_prefused_moe_wi_path(("decoder", "MoeBlock_0", "wi"), shape=(8, 4, 16)))
    self.assertTrue(muon_utils.is_prefused_moe_wi_path(("decoder", "routed_experts", "wi")))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("decoder", "MoeBlock_0", "wi_0")))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("decoder", "MoeBlock_0", "wo")))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("decoder", "MoeBlock_0", "wi_scale")))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("decoder", "MoeBlock_0", "wi_bias")))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("decoder", "DeepSeekMoeBlock_0", "shared_experts", "wi")))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("decoder", "moe_block", "shared_experts", "wi")))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("decoder", "moe_block", "shared_expert", "wi")))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("decoder", "mlp", "wi")))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("decoder", "MoeBlock_0", "wi"), shape=(8,)))

  def test_get_split_output_chunks_tree_returns_none_when_disabled_or_absent(self):
    model = _PrefusedMoeNNXModel()
    self.assertIsNone(muon_utils.get_split_output_chunks_tree(model, config=None))
    self.assertIsNone(muon_utils.get_split_output_chunks_tree(model, config=mock.MagicMock()))
    cfg_false = mock.MagicMock()
    cfg_false.prefuse_moe_weights = False
    cfg_false.muon_per_head_qkv = False
    self.assertIsNone(muon_utils.get_split_output_chunks_tree(model, config=cfg_false))

    cfg_true = mock.MagicMock()
    cfg_true.prefuse_moe_weights = True
    cfg_true.muon_per_head_qkv = False
    dense_model = _MoeLikeNNXModel(rngs=nnx.Rngs(0))
    self.assertIsNone(muon_utils.get_split_output_chunks_tree(dense_model, config=cfg_true))

  def test_get_split_output_chunks_tree_marks_only_routed_wi(self):
    model = _PrefusedMoeNNXModel()
    cfg_true = mock.MagicMock()
    cfg_true.prefuse_moe_weights = True
    cfg_true.muon_per_head_qkv = False
    chunks = muon_utils.get_split_output_chunks_tree(model, config=cfg_true)
    self.assertIsNotNone(chunks)
    pure_chunks = nnx.to_pure_dict(chunks)
    self.assertEqual(pure_chunks["MoeBlock_0"]["wi"], 2)
    self.assertEqual(pure_chunks["MoeBlock_0"]["wo"], 1)
    self.assertEqual(pure_chunks["MoeBlock_0"]["gate"]["kernel"], 1)
    self.assertEqual(pure_chunks["shared_experts"]["wi"], 1)
    self.assertEqual(pure_chunks["scale"], 1)


class TestPerHeadMuonQkv(unittest.TestCase):
  """Tests for Kimi-K3 Per-Head Muon dimension numbers and output chunk splitting."""

  def test_per_head_qkv_transform_logic(self):
    for name in ("query", "key", "value", "wq_b", "wkv_b"):
      path = ("decoder", "layers_3", "self_attention", name, "kernel")
      self.assertEqual(muon_utils.transform_logic(path, shape=(64, 8, 32), per_head_qkv=True), mdn((0,), (-1,)))
      self.assertEqual(muon_utils.transform_logic(path, shape=(64, 8, 32), per_head_qkv=False), mdn((0,), (-2, -1)))
    # Output projection and MLA output gate remain full-matrix even with per_head_qkv=True.
    out_path = ("decoder", "layers_3", "self_attention", "out", "kernel")
    gate_path = ("decoder", "layers_3", "self_attention", "g_proj", "kernel")
    self.assertEqual(muon_utils.transform_logic(out_path, shape=(8, 32, 256), per_head_qkv=True), mdn((0, -2), (-1,)))
    self.assertEqual(muon_utils.transform_logic(gate_path, shape=(256, 8, 32), per_head_qkv=True), mdn((0,), (-2, -1)))

    # Linen get_transform_tree threads per_head_qkv consistently.
    linen_tree = {
        "decoder": {
            "layers_3": {
                "self_attention": {
                    "wq_b": {"kernel": jnp.zeros((64, 8, 32))},
                    "out": {"kernel": jnp.zeros((8, 32, 256))},
                }
            }
        }
    }
    res_per_head = muon_utils.get_transform_tree(linen_tree, per_head_qkv=True)
    self.assertEqual(res_per_head["decoder"]["layers_3"]["self_attention"]["wq_b"]["kernel"], mdn((0,), (-1,)))
    self.assertEqual(res_per_head["decoder"]["layers_3"]["self_attention"]["out"]["kernel"], mdn((0, -2), (-1,)))

  def test_get_split_output_chunks_per_head_qkv(self):
    cfg = mock.MagicMock()
    cfg.decoder_block = DecoderBlockType.KIMI_LINEAR
    cfg.prefuse_moe_weights = False
    cfg.muon_per_head_qkv = True
    cfg.num_query_heads = 8
    cfg.qk_nope_head_dim = 32
    cfg.v_head_dim = 32

    # KDA flat Q/K/V split by num_query_heads; G/out/decay projections stay 1.
    for proj in ("q_proj", "k_proj", "v_proj"):
      path = ("decoder", "layers_0", "self_attention", proj, "kernel")
      self.assertEqual(muon_utils.get_split_output_chunks(path, shape=(256, 256), config=cfg), 8)
    for proj in ("g_proj", "out", "f_a_proj", "f_b_proj", "b_proj"):
      path = ("decoder", "layers_0", "self_attention", proj, "kernel")
      self.assertEqual(muon_utils.get_split_output_chunks(path, shape=(256, 256), config=cfg), 1)
    # Non-KDA models (e.g. DeepSeek-V4 indexer q_proj) and indexer paths must NOT be split by KDA_QKV_NAMES.
    indexer_path = ("decoder", "layers_2", "self_attention", "csa_compressor", "indexer", "q_proj", "kernel")
    self.assertEqual(muon_utils.get_split_output_chunks(indexer_path, shape=(16, 128), config=cfg), 1)
    ds4_cfg = mock.MagicMock()
    ds4_cfg.decoder_block = DecoderBlockType.DEEPSEEK4
    ds4_cfg.prefuse_moe_weights = False
    ds4_cfg.muon_per_head_qkv = True
    ds4_cfg.num_query_heads = 8
    self.assertEqual(muon_utils.get_split_output_chunks(indexer_path, shape=(16, 128), config=ds4_cfg), 1)
    self.assertEqual(
        muon_utils.get_split_output_chunks(
            ("decoder", "layers_0", "self_attention", "q_proj", "kernel"), shape=(256, 256), config=ds4_cfg
        ),
        1,
    )
    # MLA wkv_b splits into K and V (2 chunks); wq_b uses head axis directly (1 chunk).
    wkv_b_path = ("decoder", "layers_3", "self_attention", "wkv_b", "kernel")
    wq_b_path = ("decoder", "layers_3", "self_attention", "wq_b", "kernel")
    self.assertEqual(muon_utils.get_split_output_chunks(wkv_b_path, shape=(32, 8, 64), config=cfg), 2)
    self.assertEqual(muon_utils.get_split_output_chunks(wq_b_path, shape=(64, 8, 48), config=cfg), 1)

    # Unequal qk_nope_head_dim != v_head_dim raises ValueError on MLA wkv_b.
    cfg.v_head_dim = 16
    with self.assertRaisesRegex(ValueError, "qk_nope_head_dim == v_head_dim"):
      muon_utils.get_split_output_chunks(wkv_b_path, shape=(32, 8, 48), config=cfg)

  def test_kimi_k3_feature_axes_match_across_scan_axes(self):
    """Kimi-K3 Muon dimension numbers and split chunks stay consistent across param_scan_axis=0 and 1."""

    def _kimi_dims(psa):
      cfg = pyconfig.initialize(
          [
              None,
              os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml"),
              "model_name=kimi-k3",
              "override_model_config=True",
              "opt_type=muon",
              "muon_type=maxtext_muon",
              "muon_per_head_qkv=True",
              f"param_scan_axis={psa}",
              "base_num_decoder_layers=13",
              "full_attn_layers=[3,7,11,12]",
              "base_emb_dim=128",
              "base_mlp_dim=256",
              "base_moe_mlp_dim=64",
              "moe_intermediate_size=64",
              "shared_intermediate_size=128",
              "routed_expert_hidden_size=64",
              "moe_expert_input_dim=64",
              "moe_router_input_dim=128",
              "base_num_query_heads=4",
              "base_num_kv_heads=4",
              "head_dim=32",
              "qk_nope_head_dim=32",
              "qk_rope_head_dim=16",
              "v_head_dim=32",
              "q_lora_rank=32",
              "kv_lora_rank=16",
              "num_experts=4",
              "num_experts_per_tok=2",
              "vocab_size=128",
              "attn_res_block_size=4",
              "attention=dot_product",
              "skip_jax_distributed_system=True",
          ]
      )
      mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      _, model = model_creation_utils.create_nnx_abstract_model(cfg, mesh)
      _, params, _ = nnx.split(model, nnx.Param, ...)
      dims = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(model, cfg, mesh=mesh)
      return {
          tuple(path): (var.get_value().shape, dim)
          for (path, var), (_, dim) in zip(nnx.to_flat_state(params), nnx.to_flat_state(dims), strict=True)
      }

    d0 = _kimi_dims(0)
    d1 = _kimi_dims(1)
    self.assertEqual(d0.keys(), d1.keys())
    for path, (s0, dim0) in d0.items():
      s1, dim1 = d1[path]
      if any("res_proj" in str(p) for p in path):
        self.assertIsNone(dim0)
        self.assertIsNone(dim1)
        continue
      self.assertEqual(dim0 is None, dim1 is None)
      if dim0 is None:
        continue
      self.assertEqual(tuple(s0[a] for a in dim0.reduction_axis), tuple(s1[a] for a in dim1.reduction_axis))
      self.assertEqual(tuple(s0[a] for a in dim0.output_axis), tuple(s1[a] for a in dim1.output_axis))
      self.assertEqual(dim0.split_output_chunks, dim1.split_output_chunks)
      if path[-2:] == ("wkv_b", "kernel"):
        self.assertEqual(dim0.split_output_chunks, 2)
      elif path[-2:] in (("q_proj", "kernel"), ("k_proj", "kernel"), ("v_proj", "kernel")):
        self.assertEqual(dim0.split_output_chunks, 4)


class TestOptaxAndMaxTextMuonAgree(parameterized.TestCase):
  """Optax's and MaxText's Muon contract the same axes of every parameter."""

  @parameterized.product(split_axis_contraction=(False, True), param_scan_axis=(0, 1))
  def test_deepseek4_mhc_dimension_numbers_match(self, split_axis_contraction, param_scan_axis):
    extra_args = (f"mhc_split_axis_contraction={split_axis_contraction}",)
    optax_dims = _dimension_numbers_by_path("deepseek4-tiny", param_scan_axis, sharded=False, extra_args=extra_args)
    maxtext_dims = _dimension_numbers_by_path("deepseek4-tiny", param_scan_axis, sharded=True, extra_args=extra_args)
    self.assertEqual(optax_dims.keys(), maxtext_dims.keys())

    alphas = 0
    for path, (shape, scan_axes, dim) in optax_dims.items():
      maxtext_dim = maxtext_dims[path][2]
      with self.subTest(path=path):
        self.assertEqual(dim is None, maxtext_dim is None)
        if dim is None:
          continue
        self.assertEqual((dim.reduction_axis, dim.output_axis), (maxtext_dim.reduction_axis, maxtext_dim.output_axis))
        if any(name in path for name in ("pre_alpha", "post_alpha", "res_alpha")):
          alphas += 1
          # The alphas always contract the whole k*d input, flat or split.
          n_features = len(shape) - len(scan_axes)
          self.assertLen(dim.reduction_axis, n_features - 1)
    self.assertGreater(alphas, 0)


_MINI_GLM5_OVERRIDES = (
    "override_model_config=True",
    "base_num_decoder_layers=6",
    "first_num_dense_layers=2",
    "base_emb_dim=128",
    "base_mlp_dim=256",
    "base_moe_mlp_dim=64",
    "base_num_query_heads=4",
    "base_num_kv_heads=4",
    "q_lora_rank=64",
    "kv_lora_rank=32",
    "qk_nope_head_dim=24",
    "qk_rope_head_dim=8",
    "v_head_dim=32",
    "num_experts=8",
    "num_experts_per_tok=2",
    "indexer_n_heads=4",
    "indexer_head_dim=16",
    "indexer_topk=32",
    "vocab_size=256",
    "attention=dot_product",
    "sparse_matmul=False",
    "megablox=False",
    "skip_jax_distributed_system=True",
)


def _mini_glm5_argv(model_name, extra_args=()):
  """Builds compact pyconfig argv for mini GLM-5.1 and GLM-5.2 unit tests."""
  args = [
      None,
      os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml"),
      f"model_name={model_name}",
      *_MINI_GLM5_OVERRIDES,
  ]
  if model_name == "glm5.2-744b":
    args.append("index_share_pattern=FFFSFS")
  args.extend(extra_args)
  return args


class TestGlm5Muon(parameterized.TestCase):
  """Validates Muon config checks, dimension numbers, and updates for GLM-5.1 and GLM-5.2."""

  @parameterized.parameters("glm5.1-744b", "glm5.2-744b")
  def test_glm5_muon_config_validation(self, model_name):
    base_cfg = pyconfig.initialize_pydantic(
        _mini_glm5_argv(model_name, ("opt_type=muon", "muon_type=optax_muon", "muon_use_all_to_all=False"))
    )
    self.assertEqual(base_cfg.decoder_block, DecoderBlockType.GLM5)
    self.assertEqual(base_cfg.opt_type, "muon")

    base_data = base_cfg.model_dump()
    maxtext_muon_cfg = config_types.MaxTextConfig.model_validate(
        {
            **base_data,
            "muon_type": "maxtext_muon",
            "muon_use_all_to_all": True,
            "muon_consistent_rms": 0.2,
            "muon_weight_decay": 0.1,
            "muon_include_routers": False,
            "use_qk_clip": True,
        }
    )
    self.assertEqual(maxtext_muon_cfg.decoder_block, DecoderBlockType.GLM5)
    self.assertEqual(maxtext_muon_cfg.opt_type, "muon")

    # Uneven MLA K/V head dims (192 != 256) remain rejected for per-head QKV splitting.
    with self.assertRaisesRegex(ValueError, "qk_nope_head_dim == v_head_dim"):
      config_types.MaxTextConfig.model_validate({**base_data, "muon_per_head_qkv": True})

    # Flattened MoE FSDP weights remain rejected under Muon.
    with self.assertRaisesRegex(ValueError, "moe_flat_fsdp_weights"):
      config_types.MaxTextConfig.model_validate({**base_data, "moe_flat_fsdp_weights": True})

  @parameterized.parameters("glm5.1-744b", "glm5.2-744b")
  def test_glm5_dimension_numbers_match_across_scan_axes_and_backends(self, model_name):
    cfg_ax0 = pyconfig.initialize(
        _mini_glm5_argv(
            model_name,
            ("opt_type=muon", "muon_type=maxtext_muon", "muon_use_all_to_all=True", "param_scan_axis=0"),
        )
    )
    cfg_ax1 = cfg_ax0.replace(param_scan_axis=1)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg_ax0), cfg_ax0.mesh_axes)
    _, model_ax0 = model_creation_utils.create_nnx_abstract_model(cfg_ax0, mesh)
    _, model_ax1 = model_creation_utils.create_nnx_abstract_model(cfg_ax1, mesh)
    _, params_ax0, _ = nnx.split(model_ax0, nnx.Param, ...)
    _, params_ax1, _ = nnx.split(model_ax1, nnx.Param, ...)
    flat_params_ax0 = nnx.to_flat_state(params_ax0)
    flat_params_ax1 = nnx.to_flat_state(params_ax1)

    def _extract(model, flat_params, cfg, sharded):
      dims = (
          maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(model, cfg, mesh=mesh)
          if sharded
          else muon_utils.get_muon_weight_dimension_numbers(model, cfg)
      )
      return {
          tuple(path): (var.get_value().shape, muon_utils.get_scan_axes(var), dim)
          for (path, var), (_, dim) in zip(flat_params, nnx.to_flat_state(dims), strict=True)
      }

    def _feature_sizes(shape, axes):
      return tuple(shape[a] for a in axes)

    def _feature_spec(shape, scan_axes, sharding):
      spec = tuple(sharding.spec) + (None,) * (len(shape) - len(sharding.spec))
      return tuple(entry for axis, entry in enumerate(spec) if axis not in scan_axes)

    for include_routers in (True, False):
      cfg0 = cfg_ax0.replace(muon_include_routers=include_routers)
      cfg1 = cfg_ax1.replace(muon_include_routers=include_routers)
      optax_ax0 = _extract(model_ax0, flat_params_ax0, cfg0, sharded=False)
      optax_ax1 = _extract(model_ax1, flat_params_ax1, cfg1, sharded=False)
      maxtext_ax0 = _extract(model_ax0, flat_params_ax0, cfg0, sharded=True)
      maxtext_ax1 = _extract(model_ax1, flat_params_ax1, cfg1, sharded=True)

      self.assertEqual(optax_ax0.keys(), optax_ax1.keys())
      self.assertEqual(optax_ax0.keys(), maxtext_ax0.keys())
      self.assertEqual(optax_ax0.keys(), maxtext_ax1.keys())

      saw_routed_moe = 0
      saw_mla_head_proj = 0
      saw_router = False
      for path in optax_ax0:
        s0, sa0, d_o0 = optax_ax0[path]
        s1, sa1, d_o1 = optax_ax1[path]
        _, _, d_m0 = maxtext_ax0[path]
        _, _, d_m1 = maxtext_ax1[path]
        with self.subTest(include_routers=include_routers, path=path):
          # Optax and MaxText Muon agree on exclusion and axes.
          self.assertEqual(d_o0 is None, d_m0 is None)
          self.assertEqual(d_o0 is None, d_o1 is None)
          self.assertEqual(d_o1 is None, d_m1 is None)

          if "gate" in path and "MoeBlock_0" in path:
            saw_router = True
            if not include_routers:
              self.assertIsNone(d_o0)
              continue
            self.assertIsNotNone(d_o0)
            self.assertEqual(_feature_sizes(s0, d_o0.reduction_axis), (128,))
            self.assertEqual(_feature_sizes(s0, d_o0.output_axis), (8,))

          if any(seg in ("embedding", "logits_dense", "scale", "bias") for seg in path):
            self.assertIsNone(d_o0)
            continue

          self.assertIsNotNone(d_o0)
          self.assertEqual((d_o0.reduction_axis, d_o0.output_axis), (d_m0.reduction_axis, d_m0.output_axis))
          self.assertEqual((d_o1.reduction_axis, d_o1.output_axis), (d_m1.reduction_axis, d_m1.output_axis))
          # Same feature sizes and feature shardings across param_scan_axis=0 and 1.
          self.assertEqual(_feature_sizes(s0, d_o0.reduction_axis), _feature_sizes(s1, d_o1.reduction_axis))
          self.assertEqual(_feature_sizes(s0, d_o0.output_axis), _feature_sizes(s1, d_o1.output_axis))
          self.assertEqual(_feature_spec(s0, sa0, d_m0.sharding), _feature_spec(s1, sa1, d_m1.sharding))

          if path[-1] in ("wi_0", "wi_1", "wo") and "MoeBlock_0" in path:
            saw_routed_moe += 1
            expected = ((128,), (64,)) if path[-1] in ("wi_0", "wi_1") else ((64,), (128,))
            self.assertEqual((_feature_sizes(s0, d_o0.reduction_axis), _feature_sizes(s0, d_o0.output_axis)), expected)
          elif path[-2:] == ("wq_b", "kernel") and "indexer" not in path:
            saw_mla_head_proj += 1
            self.assertEqual(_feature_sizes(s0, d_o0.reduction_axis), (64,))
            self.assertEqual(_feature_sizes(s0, d_o0.output_axis), (4, 32))
          elif path[-2:] == ("wkv_b", "kernel"):
            saw_mla_head_proj += 1
            self.assertEqual(_feature_sizes(s0, d_o0.reduction_axis), (32,))
            self.assertEqual(_feature_sizes(s0, d_o0.output_axis), (4, 56))
          elif path[-2:] == ("out", "kernel"):
            saw_mla_head_proj += 1
            self.assertEqual(_feature_sizes(s0, d_o0.reduction_axis), (4, 32))
            self.assertEqual(_feature_sizes(s0, d_o0.output_axis), (128,))

      self.assertTrue(saw_router)
      self.assertEqual(saw_routed_moe, 3)
      self.assertEqual(saw_mla_head_proj, 6)

  @parameterized.parameters("glm5.1-744b", "glm5.2-744b")
  def test_glm5_unscanned_dimension_numbers(self, model_name):
    extra = [
        "opt_type=muon",
        "muon_type=maxtext_muon",
        "muon_use_all_to_all=True",
        "scan_layers=False",
        "prune_shared_indexers=True",
        "base_num_decoder_layers=3",
        "first_num_dense_layers=1",
    ]
    if model_name == "glm5.2-744b":
      extra.append("index_share_pattern=FFS")
    cfg = pyconfig.initialize(_mini_glm5_argv(model_name, extra))
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    _, model = model_creation_utils.create_nnx_abstract_model(cfg, mesh)
    optax_dims = muon_utils.get_muon_weight_dimension_numbers(model, cfg)
    maxtext_dims = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(model, cfg, mesh=mesh)
    flat_optax = nnx.to_flat_state(optax_dims)
    for (p_o, d_o), (p_m, d_m) in zip(flat_optax, nnx.to_flat_state(maxtext_dims), strict=True):
      self.assertEqual(p_o, p_m)
      self.assertEqual(d_o is None, d_m is None)
      if d_o is not None:
        self.assertEqual((d_o.reduction_axis, d_o.output_axis), (d_m.reduction_axis, d_m.output_axis))
    # Verify GLM-5.2 prunes the shared layer's indexer while retaining full layers' indexers.
    shared_layer_indexer = [p for p, _ in flat_optax if "moe_layers_1" in p and "indexer" in p]
    if model_name == "glm5.2-744b":
      self.assertEmpty(shared_layer_indexer)
    else:
      self.assertNotEmpty(shared_layer_indexer)

  def test_glm5_maxtext_muon_optimizer_update_is_finite(self):
    cfg = pyconfig.initialize(
        _mini_glm5_argv(
            "glm5.2-744b",
            (
                "opt_type=muon",
                "muon_type=maxtext_muon",
                "muon_use_all_to_all=True",
                "muon_consistent_rms=0.2",
                "muon_weight_decay=0.1",
                "muon_include_routers=False",
                "base_num_decoder_layers=4",
                "first_num_dense_layers=1",
                "base_emb_dim=16",
                "base_mlp_dim=32",
                "base_moe_mlp_dim=16",
                "base_num_query_heads=2",
                "base_num_kv_heads=2",
                "q_lora_rank=16",
                "kv_lora_rank=8",
                "qk_nope_head_dim=12",
                "qk_rope_head_dim=4",
                "v_head_dim=16",
                "num_experts=4",
                "indexer_n_heads=2",
                "indexer_head_dim=8",
                "indexer_topk=16",
                "vocab_size=32",
                "index_share_pattern=FFSS",
                "dtype=bfloat16",
                "weight_dtype=bfloat16",
                "mu_dtype=bfloat16",
            ),
        )
    )
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh)

    def _lr_schedule(_step):
      return jnp.asarray(1e-3, dtype=jnp.float32)

    tx = optimizers.get_optimizer(cfg, _lr_schedule, model=abstract_model, mesh=mesh)
    _, abstract_params, _ = nnx.split(abstract_model, nnx.Param, ...)
    self.assertGreater(len(jax.tree.leaves(abstract_params)), 30)

    # Fuse init, update, and finiteness/nonzero checks into one JIT so both dense-grad
    # (GLM-5.1) and zero-indexer-grad (GLM-5.2 IndexShare) cases share one compilation.
    @jax.jit
    def _run_step(param_val, grad_val, zero_indexer_grads):
      params = jax.tree.map(lambda s: jnp.broadcast_to(param_val.astype(s.dtype), s.shape), abstract_params)
      opt_state = tx.init(params)

      def _make_grad(path, leaf):
        val = jnp.broadcast_to(grad_val.astype(leaf.dtype), leaf.shape)
        if any(getattr(k, "key", None) == "indexer" for k in path):
          return jnp.where(zero_indexer_grads, jnp.zeros_like(leaf), val)
        return val

      grads = jax.tree.map_with_path(_make_grad, params)
      updates, _ = tx.update(grads, opt_state, params)
      param_leaves = jax.tree.leaves(params)
      update_leaves = jax.tree.leaves(updates)
      self.assertEqual(len(update_leaves), len(param_leaves))
      for p_leaf, u_leaf in zip(param_leaves, update_leaves, strict=True):
        self.assertEqual(u_leaf.shape, p_leaf.shape)
      all_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(u)) for u in update_leaves]))
      nonzero_updates = jnp.sum(jnp.stack([jnp.any(u != 0).astype(jnp.int32) for u in update_leaves]))
      return all_finite, nonzero_updates

    param_val = jnp.asarray(0.05, dtype=jnp.float32)
    grad_val = jnp.asarray(1e-2, dtype=jnp.float32)
    for zero_indexer_grads in (False, True):
      with self.subTest(zero_indexer_grads=zero_indexer_grads):
        all_finite, nonzero_updates = _run_step(param_val, grad_val, jnp.bool_(zero_indexer_grads))
        self.assertTrue(bool(all_finite))
        self.assertGreater(int(nonzero_updates), 0)


if __name__ == "__main__":
  unittest.main()
