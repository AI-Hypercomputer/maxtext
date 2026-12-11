# Copyright 2023–2025 Google LLC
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

"""Tests for verifying FLOPs calculation in maxtext_utils.py"""

from typing import Any
import unittest
from unittest.mock import MagicMock
from absl.testing import parameterized

from maxtext.configs import pyconfig
from maxtext.utils import maxtext_utils
from maxtext.utils.maxtext_utils import calculate_tflops_training_per_device
from tests.utils.test_helpers import get_test_config_path


class FlopCalculation(parameterized.TestCase):
  """Tests for verifying FLOP calculation in MaxText"""

  def _get_model_config_args(
      self, model_name: str, max_target_length: int | None = None, per_device_batch_size: int | None = None
  ):
    """Returns the config args for a given model name, target length and batch size."""
    config_args = [None, get_test_config_path(f"models/{model_name}.yml"), "run_name=test"]
    if max_target_length is not None:
      config_args.append(f"max_target_length={max_target_length}")
    if per_device_batch_size is not None:
      config_args.append(f"per_device_batch_size={per_device_batch_size}")
    config_args.append("skip_jax_distributed_system=True")
    return config_args

  def _initialize_model_config(
      self,
      model_name: str,
      max_target_length: int | None = None,
      per_device_batch_size: int | None = None,
      **overrides: Any,
  ):
    """Initializes the model config."""
    config_args = self._get_model_config_args(
        model_name, max_target_length=max_target_length, per_device_batch_size=per_device_batch_size
    )
    return pyconfig.initialize(config_args, enable_checkpointing=False, **overrides)

  def assertFlopsAlmostEqual(self, flops1, flops2, rel_tol=5e-2):
    """Assert that two FLOPs values are almost equal, within 5% relative tolerance."""
    self.assertTrue(
        abs(flops1 - flops2) / max(abs(flops1), abs(flops2)) <= rel_tol,
        f"FLOPs values are not equal: {flops1} != {flops2} (rel_tol={rel_tol:.2e})",
    )

  def compute_regular_attention_flops_per_device(self, kwargs: dict) -> float:
    """
    Computes the attention TFLOPs per device for a Llama-style and Mixtral-style model.
    """
    # Configuration parameters from kwargs
    B = kwargs["per_device_batch_size"]
    S = kwargs["max_target_length"]
    N = kwargs["base_num_decoder_layers"]

    # Model dimensions
    D_head = kwargs["head_dim"]
    H_q = kwargs["base_num_query_heads"]

    # Attention flops
    # The factor of 2 is 1 for QK^T and 1 for SV.
    # 3 for forward plus backward pass
    # This accounts for causal masking.
    attention_flops = 2 * 3 * N * B * (S**2) * H_q * D_head

    return attention_flops / 1e12  # return tflops

  # ========== Unit Tests for Direct FLOP Calculation Functions ==========
  def compute_deepseek_attention_flops_per_device(self, kwargs: dict) -> float:
    """
    Computes the total training TFLOPs per device for a DeepSeek-style model.
    """
    # Configuration parameters
    B = kwargs["per_device_batch_size"]
    S = kwargs["max_target_length"]
    N = kwargs["base_num_decoder_layers"]

    # Attention FLOPs (MLA) - per layer
    qk_nope_hd = kwargs["qk_nope_head_dim"]
    qk_rope_hd = kwargs["qk_rope_head_dim"]
    v_hd = kwargs["v_head_dim"]
    H_q = kwargs["base_num_query_heads"]

    # Attention flops
    # 3 for forward plus backward pass
    # This accounts for causal masking.
    attention_flops = 3 * N * B * (S**2) * H_q * (qk_nope_hd + qk_rope_hd + v_hd)

    return attention_flops / 1e12  # Convert to TFLOPs (10^12)

  def compute_gpt_attention_flops_per_device(self, kwargs: dict) -> float:
    """
    Computes the total training TFLOPs per device for a GPT-style model.
    """
    # Configuration parameters from kwargs
    B = kwargs["per_device_batch_size"]
    S = kwargs["max_target_length"]
    W = kwargs["sliding_window_size"]
    N = kwargs["base_num_decoder_layers"]

    # Model dimensions
    D_head = kwargs["head_dim"]
    H_q = kwargs["base_num_query_heads"]

    # Attention flops (mixed with global and local_sliding attentions)
    # The factor of 2 is 1 for QK^T and 1 for SV.
    # 3 for forward plus backward pass
    # This accounts for causal masking.
    attention_flops = 2 * 3 * B * (N / 2 * S**2 + N / 2 * W**2) * H_q * D_head

    return attention_flops / 1e12  # return tflops

  def compute_qwen3_next_attention_flops_per_device(self, kwargs: dict) -> float:
    """
    Computes the total training TFLOPs per device for a Qwen3-Next model.
    Only counts the attention mechanism operations (non-weights).
    """
    B = kwargs["per_device_batch_size"]
    S = kwargs["max_target_length"]
    N = kwargs["base_num_decoder_layers"]
    cycle_interval = kwargs["inhomogeneous_layer_cycle_interval"]

    # Layer counts
    num_full_layers = N // cycle_interval
    num_linear_layers = N - num_full_layers

    # 1. Full Attention FLOPs (Causal)
    D_head = kwargs["head_dim"]
    H_q = kwargs["base_num_query_heads"]
    # 2 for QK^T and SV, 3 for fwd+bwd.
    # Note: maxtext_utils divides by 2 for causal masking.
    # Formula: 2 * 3 * B * S^2 * H * D
    full_attn_flops = 2 * 3 * num_full_layers * B * (S**2) * H_q * D_head

    # 2. Linear Attention (Gated Delta Net) FLOPs
    H_v = kwargs["gdn_num_value_heads"]
    D_k = kwargs["gdn_key_head_dim"]
    D_v = kwargs["gdn_value_head_dim"]
    C = kwargs["gdn_chunk_size"]

    # Formulas from maxtext_utils.calculate_gated_delta_net_flops_per_device
    flops_intra = 2 * B * S * H_v * C * (2 * D_k + D_v) + (B * H_v * S * C**2)
    flops_inter = (2 * B * S * H_v * C * (D_k + D_v)) + (6 * B * S * H_v * D_k * D_v)

    # 3 for fwd+bwd
    linear_attn_flops = 3 * num_linear_layers * (flops_intra + flops_inter)

    return (full_attn_flops + linear_attn_flops) / 1e12

  def test_qwen3_next_flops(self):
    """Test Qwen3-Next Flops calculation"""
    cfg = self._initialize_model_config(
        "qwen3-next-80b-a3b",
        max_target_length=4096,
        per_device_batch_size=1,
    )
    kwargs = cfg.get_keys()

    # 1. Calculate Attention TFLOPs
    attention_tflops = self.compute_qwen3_next_attention_flops_per_device(kwargs)

    # 2. Calculate Learnable Weight Active Params
    # Config Shortcuts
    emb_dim = kwargs["base_emb_dim"]
    vocab = kwargs["vocab_size"]
    N = kwargs["base_num_decoder_layers"]

    # MoE Active Params (per layer)
    # FFN uses SwiGLU (3 matrices), Qwen3-Next has 1 shared + N routed experts
    # Params = Gate + Shared + Routed
    # Gate: emb_dim * num_experts
    # Expert: 3 * emb_dim * moe_mlp_dim
    moe_mlp_dim = kwargs["base_moe_mlp_dim"]
    num_experts = kwargs["num_experts"]
    num_routed = kwargs["num_experts_per_tok"]

    params_moe_layer = (
        (emb_dim * num_experts) + (3 * emb_dim * moe_mlp_dim * 1) + (3 * emb_dim * moe_mlp_dim * num_routed)
    )

    # Full Attention Params (per full layer)
    Hq = kwargs["base_num_query_heads"]
    Hkv = kwargs["base_num_kv_heads"]
    Hd = kwargs["head_dim"]
    # Q, K, V, Out projections
    params_full_attn = (emb_dim * (Hq + 2 * Hkv) * Hd) + (Hq * Hd * emb_dim)

    # GDN Linear Attention Params (per linear layer)
    Hk_g = kwargs["gdn_num_key_heads"]
    Hv_g = kwargs["gdn_num_value_heads"]
    Dk_g = kwargs["gdn_key_head_dim"]
    Dv_g = kwargs["gdn_value_head_dim"]
    K_conv = kwargs["gdn_conv_kernel_dim"]

    K_dim = Hk_g * Dk_g
    V_dim = Hv_g * Dv_g

    # Projections: qkvz (in->2K+2V), ba (in->2Hv), out (V->in)
    params_gdn_proj = (emb_dim * (2 * K_dim + 2 * V_dim)) + (emb_dim * 2 * Hv_g) + (V_dim * emb_dim)
    # Conv: depthwise on 2K+V
    params_gdn_conv = (2 * K_dim + V_dim) * K_conv

    params_gdn_layer = params_gdn_proj + params_gdn_conv

    # Total Active Params
    # 12 Full Layers, 36 Linear Layers
    num_full = N // kwargs["inhomogeneous_layer_cycle_interval"]
    num_linear = N - num_full

    total_active_params = (
        (vocab * emb_dim)
        + (num_full * (params_full_attn + params_moe_layer))
        + (num_linear * (params_gdn_layer + params_moe_layer))
    )

    # Weight TFLOPs = 6 * B * S * P
    B = kwargs["per_device_batch_size"]
    S = kwargs["max_target_length"]
    weight_tflops = 6 * B * S * total_active_params / 1e12

    golden_tflops = weight_tflops + attention_tflops

    # Run Calculation
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)

    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  @parameterized.named_parameters(
      ("dense_9b", "qwen3.5-9b", 32, 0),
      ("dense_27b", "qwen3.8-27b", 64, 0),
      ("moe_35b", "qwen3.5-35b-a3b", 0, 40),
      ("moe_397b", "qwen3.5-397b-a17b", 0, 60),
  )
  def test_qwen3_5_dense_moe_layers(self, model_name, dense_layers, moe_layers):
    """Qwen3.5 uses either dense FFNs or MoE FFNs in every decoder layer."""
    cfg = self._initialize_model_config(model_name)
    self.assertEqual(maxtext_utils.get_dense_moe_layers(cfg), (dense_layers, moe_layers))

  def _assert_qwen3_5_dense_flops(self, model_name):
    """Asserts calculated training TFLOPs match the analytical formula for dense Qwen3.5/3.8 models."""
    cfg = self._initialize_model_config(
        model_name,
        max_target_length=4096,
        per_device_batch_size=1,
    )
    kwargs = cfg.get_keys()

    # 1. Calculate Attention TFLOPs
    attention_tflops = self.compute_qwen3_next_attention_flops_per_device(kwargs)

    # 2. Calculate Learnable Weight Active Params
    emb_dim = kwargs["base_emb_dim"]
    vocab = kwargs["vocab_size"]
    N = kwargs["base_num_decoder_layers"]

    # Dense MLP Active Params (per layer)
    # FFN uses SwiGLU (3 matrices: gate_proj, up_proj, down_proj)
    mlp_dim = kwargs["base_mlp_dim"]
    params_dense_mlp = 3 * emb_dim * mlp_dim

    # Full Attention Params (per full layer)
    Hq = kwargs["base_num_query_heads"]
    Hkv = kwargs["base_num_kv_heads"]
    Hd = kwargs["head_dim"]
    params_full_attn = (emb_dim * (Hq + 2 * Hkv) * Hd) + (Hq * Hd * emb_dim)

    # GDN Linear Attention Params (per linear layer)
    Hk_g = kwargs["gdn_num_key_heads"]
    Hv_g = kwargs["gdn_num_value_heads"]
    Dk_g = kwargs["gdn_key_head_dim"]
    Dv_g = kwargs["gdn_value_head_dim"]
    K_conv = kwargs["gdn_conv_kernel_dim"]

    K_dim = Hk_g * Dk_g
    V_dim = Hv_g * Dv_g

    params_gdn_proj = (emb_dim * (2 * K_dim + 2 * V_dim)) + (emb_dim * 2 * Hv_g) + (V_dim * emb_dim)
    params_gdn_conv = (2 * K_dim + V_dim) * K_conv
    params_gdn_layer = params_gdn_proj + params_gdn_conv

    # Total Active Params
    num_full = N // kwargs["inhomogeneous_layer_cycle_interval"]
    num_linear = N - num_full

    total_active_params = (
        (vocab * emb_dim)
        + (num_full * (params_full_attn + params_dense_mlp))
        + (num_linear * (params_gdn_layer + params_dense_mlp))
    )

    B = kwargs["per_device_batch_size"]
    S = kwargs["max_target_length"]
    weight_tflops = 6 * B * S * total_active_params / 1e12

    golden_tflops = weight_tflops + attention_tflops

    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)

    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_qwen3_5_9b_flops(self):
    """Test Qwen3.5-9B dense model Flops calculation"""
    self._assert_qwen3_5_dense_flops("qwen3.5-9b")

  def test_qwen3_8_27b_flops(self):
    """Test Qwen3.8-27B dense model Flops calculation"""
    self._assert_qwen3_5_dense_flops("qwen3.8-27b")

  def test_llama3_3_70b_flops(self):
    """Test Llama3.3 70b Flops calculation with default parameters"""
    cfg = self._initialize_model_config(
        "llama3.3-70b",
        max_target_length=2048,
        per_device_batch_size=12,
    )
    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length
    attention_flops = self.compute_regular_attention_flops_per_device(kwargs)
    # Llama3.3-70b has ~69.5B non-embedding + unembedding active parameters
    golden_param_size = 69.5e9
    golden_tflops = 6 * B * S * golden_param_size / 1e12 + attention_flops
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)
    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_llama3_1_8b_flops(self):
    """Test Llama3.1 8b Flops calculation with default parameters"""
    cfg = self._initialize_model_config(
        "llama3.1-8b",
        max_target_length=2048,
        per_device_batch_size=4,
    )
    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length
    attention_flops = self.compute_regular_attention_flops_per_device(kwargs)
    # LLaMA3.1-8b has ~8.03B parameters (7.50B excluding input embedding lookup)
    golden_param_size = 7.50e9
    golden_tflops = 6 * B * S * golden_param_size / 1e12 + attention_flops
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)
    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_qwen3_30b_a3b_flops(self):
    """Test Qwen3 30B-A3B Flops calculation"""
    cfg = self._initialize_model_config(
        "qwen3-30b-a3b",
        max_target_length=8192,
        per_device_batch_size=4,
    )
    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length
    attention_flops = self.compute_regular_attention_flops_per_device(kwargs)
    # qwen3-30b-a3b has ~3.05B active parameters
    golden_param_size = 3.05e9
    golden_tflops = 6 * B * S * golden_param_size / 1e12 + attention_flops
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)
    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_deepseek3_test_flops(self):
    """Test DeepSeek3-test FLops calculation"""
    cfg = self._initialize_model_config(
        "deepseek3-test",
        max_target_length=8192,
        per_device_batch_size=4,
    )
    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length
    attention_flops = self.compute_deepseek_attention_flops_per_device(kwargs)
    # deepseek3-test has ~4.47B active parameters
    golden_param_size = 4.47e9
    golden_tflops = 6 * B * S * golden_param_size / 1e12 + attention_flops
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)
    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_deepseek_mla_no_q_lora_flops(self):
    """Test MLA FLOPs calculation when q_lora_rank == 0 (direct Q projection)."""
    cfg = self._initialize_model_config(
        "deepseek3-test",
        max_target_length=8192,
        per_device_batch_size=4,
        override_model_config=True,
        q_lora_rank=0,
    )
    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length
    attention_flops = self.compute_deepseek_attention_flops_per_device(kwargs)
    # deepseek3-test with q_lora_rank=0 has ~2.89B active parameters
    golden_param_size = 2.89e9
    golden_tflops = 6 * B * S * golden_param_size / 1e12 + attention_flops
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)
    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_gpt_oss_20b_flops(self):
    """Test GPT OSS 20B Flops calculation"""
    cfg = self._initialize_model_config(
        "gpt-oss-20b",
        max_target_length=8192,
        per_device_batch_size=4,
    )
    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length
    attention_flops = self.compute_gpt_attention_flops_per_device(kwargs)
    # gpt-oss-20b has ~3.6B active parameters
    # https://openai.com/index/introducing-gpt-oss/
    golden_param_size = 3.6e9
    golden_tflops = 6 * B * S * golden_param_size / 1e12 + attention_flops
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)
    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_qwen3_custom_30b_a3b_flops(self):
    """Test Qwen3 Custom 30B-A3B (compressed-latent MoE) FLOPs calculation.

    The custom variant compresses attention output and MoE input to
    attention_output_dim = moe_expert_input_dim = 768 (vs emb_dim = 2048),
    then up-projects 768 -> 2048 once per layer. ~2.86B active parameters
    per token (48 layers x (Q/K/V/O + gate + 8 routed experts + up_proj)
    + unembedding).
    """
    cfg = self._initialize_model_config(
        "qwen3-custom-30b-a3b",
        max_target_length=2048,
        per_device_batch_size=4,
    )
    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length
    attention_flops = self.compute_regular_attention_flops_per_device(kwargs)
    golden_param_size = 2.86e9  # active params per token
    golden_tflops = 6 * B * S * golden_param_size / 1e12 + attention_flops
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)
    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_deepseek32_671b_flops(self):
    """Test DeepSeek3.2-671b FLops calculation"""
    cfg = self._initialize_model_config(
        "deepseek3.2-671b",
        max_target_length=4096,
        per_device_batch_size=4,
        attention="dot_product",
    )
    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length
    attention_flops = self.compute_deepseek_attention_flops_per_device(kwargs)
    # deepseek3-671b has ~37B active parameters
    # https://arxiv.org/pdf/2412.19437
    golden_param_size = 37e9
    golden_tflops = 6 * B * S * golden_param_size / 1e12 + attention_flops
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)
    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_deepseek4_284b_flops(self):
    """Test DeepSeek V4 284B MFU FLOP calculation"""
    cfg = self._initialize_model_config(
        "deepseek4-284b",
        max_target_length=4096,
        per_device_batch_size=4,
        attention="dot_product",
    )
    B = cfg.per_device_batch_size
    S = cfg.max_target_length

    # Calculate analytical active parameters per token
    embedding_params = cfg.vocab_size * cfg.emb_dim
    wq_params = (cfg.emb_dim * cfg.q_lora_rank) + (cfg.q_lora_rank * cfg.num_query_heads * cfg.head_dim)
    wkv_params = cfg.emb_dim * (cfg.num_kv_heads * cfg.head_dim)
    o_params = (cfg.num_query_heads * cfg.head_dim * cfg.o_lora_rank) + (cfg.o_groups * cfg.o_lora_rank * cfg.emb_dim)
    base_attn_params = wq_params + wkv_params + o_params

    k = cfg.mhc_expansion_rate
    mhc_norm_params = k * cfg.emb_dim
    pre_alpha_params = k * cfg.emb_dim * k + 1 + k
    post_alpha_params = k * cfg.emb_dim * k + 1 + k
    res_alpha_params = k * cfg.emb_dim * (k * k) + 1 + (k * k)
    mhc_params_per_layer = 2 * (mhc_norm_params + pre_alpha_params + post_alpha_params + res_alpha_params)

    gate_params = cfg.emb_dim * cfg.num_experts
    active_experts = cfg.num_experts_per_tok + cfg.shared_experts
    moe_ffn_params = gate_params + (active_experts * 3 * cfg.emb_dim * cfg.moe_mlp_dim)

    hca_pooler_params = cfg.emb_dim * cfg.head_dim
    csa_pooler_params = cfg.emb_dim * (2 * cfg.head_dim)
    idx_proj_params = (cfg.q_lora_rank * cfg.indexer_n_heads * cfg.indexer_head_dim) + (cfg.emb_dim * cfg.indexer_n_heads)
    idx_pool_params = cfg.emb_dim * (2 * cfg.indexer_head_dim)
    csa_indexer_params = idx_proj_params + idx_pool_params

    c_ratios = getattr(cfg, "compress_ratios", [])
    num_hca_layers = c_ratios.count(128)
    num_csa_layers = c_ratios.count(4)

    total_active_params = (
        embedding_params
        + cfg.num_decoder_layers * (base_attn_params + mhc_params_per_layer + moe_ffn_params)
        + num_hca_layers * hca_pooler_params
        + num_csa_layers * (csa_pooler_params + csa_indexer_params)
    )

    calculated_total, calculated_weight, calculated_attn = calculate_tflops_training_per_device(cfg, log=False)

    golden_weight_flops = 6 * B * S * total_active_params / 1e12
    golden_total_flops = golden_weight_flops + calculated_attn

    # Verify our calculated FLOPs align within 5% tolerance of the standard 6BP analytical baseline
    self.assertFlopsAlmostEqual(calculated_total, golden_total_flops)
    self.assertFlopsAlmostEqual(calculated_weight, golden_weight_flops)

  def test_deepseek4_mtp_flops(self):
    """Test that DeepSeek-V4 supports MTP layers and accounts for their FLOPs."""
    common_kwargs = {
        "max_target_length": 4096,
        "per_device_batch_size": 4,
        "attention": "dot_product",
    }
    cfg_no_mtp = self._initialize_model_config("deepseek4-284b", mtp_num_layers=0, **common_kwargs)
    cfg_with_mtp = self._initialize_model_config("deepseek4-284b", mtp_num_layers=1, **common_kwargs)

    tflops_no_mtp, _, _ = calculate_tflops_training_per_device(cfg_no_mtp)
    tflops_with_mtp, _, _ = calculate_tflops_training_per_device(cfg_with_mtp)

    # The auxiliary MTP layer is real extra compute, so it must show up in the estimate.
    self.assertGreater(tflops_with_mtp, tflops_no_mtp)

  def test_deepseek4_1600b_flops(self):
    """Test DeepSeek V4 1600B MFU FLOP calculation"""
    cfg = self._initialize_model_config(
        "deepseek4-1600b",
        max_target_length=4096,
        per_device_batch_size=1,
        attention="dot_product",
    )
    B = cfg.per_device_batch_size
    S = cfg.max_target_length

    # DeepSeek-V4-Pro has ~48.4B active parameters per token (6 routed + 1 shared expert).
    golden_param_size = 48.4e9
    calculated_total, calculated_weight, calculated_attn = calculate_tflops_training_per_device(cfg, log=False)
    golden_weight_flops = 6 * B * S * golden_param_size / 1e12
    golden_total_flops = golden_weight_flops + calculated_attn
    self.assertFlopsAlmostEqual(calculated_total, golden_total_flops)
    self.assertFlopsAlmostEqual(calculated_weight, golden_weight_flops)

  def test_custom_engram_flops(self):
    """Test model with Engram Flops calculation"""
    cfg = self._initialize_model_config(
        "deepseek3-test",
        max_target_length=8192,
        per_device_batch_size=4,
    )
    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length
    G = cfg.mhc_expansion_rate
    D = cfg.base_emb_dim
    K = cfg.engram_kernel_size
    H = cfg.engram_num_heads
    H_D = cfg.engram_head_dim
    L = len(cfg.engram_layers)
    N = cfg.engram_max_ngram_size

    attention_flops = self.compute_deepseek_attention_flops_per_device(kwargs)
    # deepseek3-test has ~4.47B active parameters
    golden_param_size = 4.47e9

    # calculate Engram active params
    engram_dim = H * H_D * (N - 1)
    key_params = engram_dim * (G * D)
    value_params = engram_dim * D
    conv_params = K * (G * D)
    engram_active_params = L * (key_params + value_params + conv_params)
    golden_tflops = 6 * B * S * (golden_param_size + engram_active_params) / 1e12 + attention_flops

    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)
    self.assertFlopsAlmostEqual(calculated_tflops, golden_tflops)

  def test_calculate_gemma2_tflops_training_per_device(self):
    """Test calculate_gemma2_tflops_training_per_device."""
    config = MagicMock()
    config.per_device_batch_size = 2
    config.max_target_length = 8192
    config.sliding_window_size = 4096
    config.num_query_heads = 8
    config.head_dim = 128
    config.num_decoder_layers = 10
    config.share_kv_projections = False
    config.global_head_dim = None
    config.global_num_kv_heads = None

    total_ffn_flops = 100
    qkv_flops = 200
    projection_flops = 150
    embedding_flops = 50

    attention_tflops, learnable_weight_tflops = maxtext_utils.calculate_gemma2_tflops_training_per_device(
        config, total_ffn_flops, qkv_flops, projection_flops, embedding_flops
    )

    B = config.per_device_batch_size
    T = config.max_target_length
    W = config.sliding_window_size
    H = config.num_query_heads
    D = config.head_dim

    expected_global = 2 * B * T * T * H * D
    expected_local = 4 * B * (T * W - 0.5 * W * W) * H * D
    expected_causal = expected_global + expected_local

    expected_attention_tflops = expected_causal * config.num_decoder_layers * 3 / 10**12

    self.assertAlmostEqual(attention_tflops, expected_attention_tflops, places=5)

    expected_learnable = (
        total_ffn_flops + qkv_flops + projection_flops
    ) * config.num_decoder_layers * 2 + embedding_flops
    expected_learnable_tflops = expected_learnable * 3 / 10**12
    self.assertAlmostEqual(learnable_weight_tflops, expected_learnable_tflops, places=5)

  def test_calculate_mixed_attention_model_tflops_training_per_device(self):
    """Test calculate_mixed_attention_model_tflops_training_per_device."""
    config = MagicMock()
    config.per_device_batch_size = 2
    config.max_target_length = 8192
    config.sliding_window_size = 4096
    config.num_query_heads = 8
    config.head_dim = 128
    config.num_decoder_layers = 10
    config.share_kv_projections = False
    config.global_head_dim = None
    config.global_num_kv_heads = None

    config.num_kv_heads = 4
    config.emb_dim = 512

    total_ffn_flops = 100
    embedding_flops = 50
    attention_pattern_length = 5

    qkv_flops = (
        2
        * config.per_device_batch_size
        * config.max_target_length
        * config.emb_dim
        * (config.num_query_heads + 2 * config.num_kv_heads)
        * config.head_dim
    )
    projection_flops = (
        2
        * config.per_device_batch_size
        * config.max_target_length
        * config.emb_dim
        * config.num_query_heads
        * config.head_dim
    )

    attention_tflops, learnable_weight_tflops = maxtext_utils.calculate_mixed_attention_model_tflops_training_per_device(
        config, total_ffn_flops, qkv_flops, projection_flops, embedding_flops, attention_pattern_length
    )

    B = config.per_device_batch_size
    T = config.max_target_length
    W = config.sliding_window_size
    H = config.num_query_heads
    D = config.head_dim

    num_global = 10 // 5
    num_local = 10 - num_global

    expected_global_per_layer = 2 * B * T * T * H * D
    expected_local_per_layer = 4 * B * (T * W - 0.5 * W * W) * H * D
    expected_causal = num_global * expected_global_per_layer + num_local * expected_local_per_layer

    expected_attention_tflops = expected_causal * 3 / 10**12

    self.assertAlmostEqual(attention_tflops, expected_attention_tflops, places=5)

    expected_learnable = (
        total_ffn_flops * config.num_decoder_layers
        + (qkv_flops + projection_flops) * config.num_decoder_layers
        + embedding_flops
    )
    expected_learnable_tflops = expected_learnable * 3 / 10**12
    self.assertAlmostEqual(learnable_weight_tflops, expected_learnable_tflops, places=5)

  def test_calculate_gemma4_tflops_training_per_device(self):
    """Test calculate_gemma4_tflops_training_per_device."""
    config = MagicMock()
    config.per_device_batch_size = 2
    config.max_target_length = 8192
    config.sliding_window_size = 4096
    config.num_query_heads = 16
    config.num_kv_heads = 8
    config.head_dim = 256
    config.num_decoder_layers = 12
    config.share_kv_projections = True
    config.global_head_dim = 512
    config.global_num_kv_heads = 2
    config.emb_dim = 2816

    total_ffn_flops = 0
    embedding_flops = 0

    attention_tflops, learnable_weight_tflops = maxtext_utils.calculate_gemma4_tflops_training_per_device(
        config, total_ffn_flops, embedding_flops, attention_pattern_length=6
    )

    B = config.per_device_batch_size
    T = config.max_target_length
    W = config.sliding_window_size
    H = config.num_query_heads
    D = config.head_dim
    GD = config.global_head_dim

    num_global = 12 // 6
    num_local = 12 - num_global

    expected_global_per_layer = 2 * B * T * T * H * GD
    expected_local_per_layer = 4 * B * (T * W - 0.5 * W * W) * H * D
    expected_causal = num_global * expected_global_per_layer + num_local * expected_local_per_layer

    expected_attention_tflops = expected_causal * 3 / 10**12

    self.assertAlmostEqual(attention_tflops, expected_attention_tflops, places=5)

    # Weights checking
    # local: share_kv_projections = False -> kv_multiplier = 2
    # qkv + proj
    expected_local_weights = (2 * B * T * config.emb_dim * (H + 2 * config.num_kv_heads) * D) + (
        2 * B * T * config.emb_dim * H * D
    )
    expected_global_weights = (2 * B * T * config.emb_dim * (H + 1 * config.global_num_kv_heads) * GD) + (
        2 * B * T * config.emb_dim * H * GD
    )

    expected_learnable = num_local * expected_local_weights + num_global * expected_global_weights
    expected_learnable_tflops = expected_learnable * 3 / 10**12

    self.assertAlmostEqual(learnable_weight_tflops, expected_learnable_tflops, places=5)

  def test_calculate_gemma4_vision_layers_tflops_per_device(self):
    """Gemma4 vision tower: 672x960 image -> 2520 patches -> 27 full-attention blocks -> 280 soft tokens."""
    cfg = MagicMock()
    cfg.per_device_batch_size = 2
    cfg.max_num_images_per_example = 1
    cfg.num_channels_for_vit = 3
    cfg.image_size_for_vit = [672, 960]
    cfg.patch_size_for_vit = 16
    cfg.hidden_size_for_vit = 1152
    cfg.intermediate_size_for_vit = 4304
    cfg.num_hidden_layers_for_vit = 27
    cfg.vision_output_length = 280
    cfg.emb_dim = 5376
    cfg.freeze_vision_encoder_params = True

    B, S, D, M, L = 2, 2520, 1152, 4304, 27
    patch = 2 * B * S * 768 * D
    # Per block: q, k, v and output projections, and the three matrices of the gated MLP.
    encoder = (4 * 2 * B * S * D * D + 3 * 2 * B * S * D * M) * L
    projector = 2 * B * 280 * D * 5376
    attn = 4 * B * S * S * D * L

    total, weight, attention = maxtext_utils.calculate_gemma4_vision_layers_tflops_per_device(cfg)
    self.assertAlmostEqual(weight, (patch + encoder + 3 * projector) / 1e12, places=6)
    self.assertAlmostEqual(attention, attn / 1e12, places=6)
    self.assertAlmostEqual(total, weight + attention, places=6)

    # Unfrozen: everything is fwd + bwd + optimizer; two images per example double it.
    cfg.freeze_vision_encoder_params = False
    cfg.max_num_images_per_example = 2
    total, weight, attention = maxtext_utils.calculate_gemma4_vision_layers_tflops_per_device(cfg)
    self.assertAlmostEqual(weight, 2 * 3 * (patch + encoder + projector) / 1e12, places=6)
    self.assertAlmostEqual(attention, 2 * 3 * attn / 1e12, places=6)

  def test_calculate_llama4_attention_tflops(self):
    """Test calculate_llama4_attention_tflops."""
    config = MagicMock()
    config.num_decoder_layers = 16
    config.max_target_length = 4096
    config.chunk_attn_window_size = 1024
    config.nope_layer_interval = 4
    config.per_device_batch_size = 2
    config.num_query_heads = 16
    config.head_dim = 128

    attention_tflops = maxtext_utils.calculate_llama4_attention_tflops(config)

    # Manual calculation
    num_global_layers = 16 // 4  # 4
    num_chunked_layers = 16 - 4  # 12
    global_flops = 4 * 2 * config.max_target_length**2 * config.num_query_heads * config.head_dim

    num_chunks = 4096 // 1024  # 4
    chunked_complexity = num_chunks * config.chunk_attn_window_size**2
    chunked_flops = 4 * 2 * chunked_complexity * config.num_query_heads * config.head_dim

    noncausal = (num_global_layers * global_flops) + (num_chunked_layers * chunked_flops)
    expected_attention_tflops = (noncausal / 2) * 3 / 10**12

    self.assertAlmostEqual(attention_tflops, expected_attention_tflops, places=5)

  def test_full_attention_tflops_doubles_global_layers_only(self):
    """Non-causal attention_type='full' doubles global layers while keeping causal/linear layers intact."""
    # Standard dense decoder (Llama3-8B): all layers are global.
    llama_global = self._initialize_model_config(
        "llama3.1-8b", max_target_length=8192, per_device_batch_size=1, attention_type="global"
    )
    llama_full = self._initialize_model_config(
        "llama3.1-8b", max_target_length=8192, per_device_batch_size=1, attention_type="full"
    )
    total_c, wt_c, attn_c = calculate_tflops_training_per_device(llama_global, log=False)
    total_f, wt_f, attn_f = calculate_tflops_training_per_device(llama_full, log=False)
    self.assertAlmostEqual(wt_f, wt_c, places=8)
    self.assertAlmostEqual(attn_f, 2.0 * attn_c, places=8)
    self.assertAlmostEqual(total_f, wt_f + attn_f, places=8)
    self.assertGreater(total_f, total_c)

    # Gemma2: 1 global + 1 local_sliding per decoder layer.
    gemma2_cfg = MagicMock()
    gemma2_cfg.per_device_batch_size = 2
    gemma2_cfg.max_target_length = 4096
    gemma2_cfg.sliding_window_size = 512
    gemma2_cfg.num_query_heads = 8
    gemma2_cfg.head_dim = 128
    gemma2_cfg.num_decoder_layers = 4
    gemma2_cfg.attention_type = "global"
    g2_attn_c, g2_wt_c = maxtext_utils.calculate_gemma2_tflops_training_per_device(gemma2_cfg, 0, 0, 0, 0)
    gemma2_cfg.attention_type = "full"
    g2_attn_f, g2_wt_f = maxtext_utils.calculate_gemma2_tflops_training_per_device(gemma2_cfg, 0, 0, 0, 0)
    expected_g2_delta = 2 * 2 * (4096**2) * 8 * 128 * 4 * 3 / 10**12
    self.assertAlmostEqual(g2_wt_f, g2_wt_c, places=8)
    self.assertAlmostEqual(g2_attn_f - g2_attn_c, expected_g2_delta, places=5)

    # Mixed attention (Gemma3/GPT-OSS): global layers double, sliding layers unchanged.
    mixed_cfg = MagicMock()
    mixed_cfg.per_device_batch_size = 2
    mixed_cfg.max_target_length = 4096
    mixed_cfg.sliding_window_size = 512
    mixed_cfg.num_query_heads = 8
    mixed_cfg.head_dim = 128
    mixed_cfg.num_decoder_layers = 12
    mixed_cfg.attention_type = "global"
    m_attn_c, m_wt_c = maxtext_utils.calculate_mixed_attention_model_tflops_training_per_device(
        mixed_cfg, 0, 0, 0, 0, attention_pattern_length=6
    )
    mixed_cfg.attention_type = "full"
    m_attn_f, m_wt_f = maxtext_utils.calculate_mixed_attention_model_tflops_training_per_device(
        mixed_cfg, 0, 0, 0, 0, attention_pattern_length=6
    )
    expected_m_delta = (12 // 6) * 2 * 2 * (4096**2) * 8 * 128 * 3 / 10**12
    self.assertAlmostEqual(m_wt_f, m_wt_c, places=8)
    self.assertAlmostEqual(m_attn_f - m_attn_c, expected_m_delta, places=5)

    # Gemma4: global layers double (using global_head_dim), sliding layers unchanged.
    g4_cfg = MagicMock()
    g4_cfg.per_device_batch_size = 2
    g4_cfg.max_target_length = 4096
    g4_cfg.sliding_window_size = 512
    g4_cfg.num_query_heads = 16
    g4_cfg.num_kv_heads = 8
    g4_cfg.head_dim = 128
    g4_cfg.global_head_dim = 256
    g4_cfg.global_num_kv_heads = 2
    g4_cfg.share_kv_projections = True
    g4_cfg.num_decoder_layers = 12
    g4_cfg.emb_dim = 1024
    g4_cfg.attention_type = "global"
    g4_attn_c, g4_wt_c = maxtext_utils.calculate_gemma4_tflops_training_per_device(
        g4_cfg, 0, 0, attention_pattern_length=6
    )
    g4_cfg.attention_type = "full"
    g4_attn_f, g4_wt_f = maxtext_utils.calculate_gemma4_tflops_training_per_device(
        g4_cfg, 0, 0, attention_pattern_length=6
    )
    expected_g4_delta = (12 // 6) * 2 * 2 * (4096**2) * 16 * 256 * 3 / 10**12
    self.assertAlmostEqual(g4_wt_f, g4_wt_c, places=8)
    self.assertAlmostEqual(g4_attn_f - g4_attn_c, expected_g4_delta, places=5)

    # Gemma4 small (e2b, period-5 -> 7 global layers, 28 local sliding layers).
    g4s_cfg = MagicMock()
    g4s_cfg.model_name = "gemma4-e2b"
    g4s_cfg.per_device_batch_size = 1
    g4s_cfg.max_target_length = 2048
    g4s_cfg.sliding_window_size = 512
    g4s_cfg.num_query_heads = 8
    g4s_cfg.num_kv_heads = 1
    g4s_cfg.head_dim = 256
    g4s_cfg.global_head_dim = 512
    g4s_cfg.global_num_kv_heads = 0
    g4s_cfg.num_decoder_layers = 35
    g4s_cfg.num_kv_shared_layers = 20
    g4s_cfg.use_double_wide_mlp = True
    g4s_cfg.emb_dim = 1536
    g4s_cfg.mlp_dim = 6144
    g4s_cfg.mlp_activations = ["gelu", "linear"]
    g4s_cfg.hidden_size_per_layer_input = 256
    g4s_cfg.attention_type = "global"
    g4s_attn_c, g4s_wt_c = maxtext_utils.calculate_gemma4_small_tflops_training_per_device(g4s_cfg, 0)
    g4s_cfg.attention_type = "full"
    g4s_attn_f, g4s_wt_f = maxtext_utils.calculate_gemma4_small_tflops_training_per_device(g4s_cfg, 0)
    expected_g4s_delta = 7 * 2 * 1 * (2048**2) * 8 * 512 * 3 / 10**12
    self.assertAlmostEqual(g4s_wt_f, g4s_wt_c, places=8)
    self.assertAlmostEqual(g4s_attn_f - g4s_attn_c, expected_g4s_delta, places=5)

    # Llama4: global NoPE layers double, chunked layers stay causal.
    l4_cfg = MagicMock()
    l4_cfg.num_decoder_layers = 16
    l4_cfg.max_target_length = 4096
    l4_cfg.chunk_attn_window_size = 1024
    l4_cfg.nope_layer_interval = 4
    l4_cfg.per_device_batch_size = 2
    l4_cfg.num_query_heads = 16
    l4_cfg.head_dim = 128
    l4_cfg.attention_type = "global"
    l4_attn_c = maxtext_utils.calculate_llama4_attention_tflops(l4_cfg)
    l4_cfg.attention_type = "full"
    l4_attn_f = maxtext_utils.calculate_llama4_attention_tflops(l4_cfg)
    expected_l4_delta = (16 // 4) * 2 * 2 * (4096**2) * 16 * 128 * 3 / 10**12
    self.assertAlmostEqual(l4_attn_f - l4_attn_c, expected_l4_delta, places=5)

    # Qwen3-Next hybrid: global attention layers double, Gated Delta Net linear layers unchanged.
    qwen_c = self._initialize_model_config(
        "qwen3-next-80b-a3b", max_target_length=4096, per_device_batch_size=1, attention_type="global"
    )
    qwen_f = self._initialize_model_config(
        "qwen3-next-80b-a3b", max_target_length=4096, per_device_batch_size=1, attention_type="full"
    )
    _, qw_c, qa_c = calculate_tflops_training_per_device(qwen_c, log=False)
    _, qw_f, qa_f = calculate_tflops_training_per_device(qwen_f, log=False)
    num_global = qwen_c.num_decoder_layers // qwen_c.inhomogeneous_layer_cycle_interval
    expected_q_delta = num_global * 2 * 1 * (4096**2) * qwen_c.num_query_heads * qwen_c.head_dim * 3 / 10**12
    self.assertAlmostEqual(qw_f, qw_c, places=6)
    self.assertAlmostEqual(qa_f - qa_c, expected_q_delta, places=4)

  def test_calculate_gemma4_tflops_training_per_device_shared_kv(self):
    """Test calculate_gemma4_tflops_training_per_device_shared_kv."""
    config = MagicMock()
    config.per_device_batch_size = 2
    config.max_target_length = 8192
    config.sliding_window_size = 1024
    config.num_query_heads = 32
    config.num_kv_heads = 8
    config.head_dim = 128
    config.num_decoder_layers = 12
    config.share_kv_projections = True
    config.global_head_dim = 128
    config.global_num_kv_heads = 8
    config.emb_dim = 4096

    total_ffn_flops_all_layers = 123456789
    embedding_flops = 333333333

    attention_tflops, learnable_weight_tflops = maxtext_utils.calculate_gemma4_tflops_training_per_device(
        config, total_ffn_flops_all_layers, embedding_flops, attention_pattern_length=6
    )

    B = config.per_device_batch_size
    T = config.max_target_length
    W = min(config.sliding_window_size, config.max_target_length)
    H = config.num_query_heads
    D = config.head_dim
    GD = config.global_head_dim
    GKH = config.global_num_kv_heads

    num_global = 12 // 6
    num_local = 12 - num_global

    expected_global_per_layer = 2 * B * T * T * H * GD
    expected_local_per_layer = 4 * B * (T * W - 0.5 * W * W) * H * D
    expected_causal = num_global * expected_global_per_layer + num_local * expected_local_per_layer

    expected_attention_tflops = expected_causal * 3 / 10**12

    self.assertAlmostEqual(attention_tflops, expected_attention_tflops, places=5)

    kv_multiplier = 1 if config.share_kv_projections else 2
    expected_global_qkv_flops_per_layer = 2 * B * T * config.emb_dim * (H + kv_multiplier * GKH) * GD
    expected_global_projection_flops_per_layer = 2 * B * T * config.emb_dim * H * GD

    expected_local_qkv_flops_per_layer = 2 * B * T * config.emb_dim * (H + 2 * config.num_kv_heads) * D
    expected_local_projection_flops_per_layer = 2 * B * T * config.emb_dim * H * D

    expected_learnable = (
        total_ffn_flops_all_layers
        + (expected_local_qkv_flops_per_layer + expected_local_projection_flops_per_layer) * num_local
        + (expected_global_qkv_flops_per_layer + expected_global_projection_flops_per_layer) * num_global
        + embedding_flops
    )
    expected_learnable_tflops = expected_learnable * 3 / 10**12

    self.assertAlmostEqual(learnable_weight_tflops, expected_learnable_tflops, places=5)

  def test_calculate_gemma4_small_tflops_e2b(self):
    """E2B: KV sharing (20 of 35 layers), double-wide MLP on shared, period-5 pattern, PLE."""
    config = MagicMock()
    config.model_name = "gemma4-e2b"
    config.per_device_batch_size = 1
    config.max_target_length = 2048
    config.sliding_window_size = 512
    config.num_query_heads = 8
    config.num_kv_heads = 1
    config.head_dim = 256
    config.global_head_dim = 512
    config.global_num_kv_heads = 0  # falls back to num_kv_heads
    config.num_decoder_layers = 35
    config.num_kv_shared_layers = 20
    config.use_double_wide_mlp = True
    config.emb_dim = 1536
    config.mlp_dim = 6144
    config.mlp_activations = ["gelu", "linear"]
    config.hidden_size_per_layer_input = 256

    embedding_flops = 12345
    attn_tflops, learn_tflops = maxtext_utils.calculate_gemma4_small_tflops_training_per_device(config, embedding_flops)

    b = config.per_device_batch_size
    s = config.max_target_length
    w = min(config.sliding_window_size, s)
    h = config.num_query_heads
    d = config.head_dim
    gd = config.global_head_dim

    # E2B period-5 -> 7 global, 28 local; KV sharing starts at layer 15
    # so layers 15..34 are shared. Global layers are i=4,9,14,19,24,29,34
    # -> 4 of those 7 global are shared, 3 are unshared.
    # Local 28 total, 16 shared, 12 unshared.
    num_global = 7
    num_local = 28
    num_global_unshared = 3
    num_local_unshared = 12

    expected_attn = num_global * 2 * b * s * s * h * gd + num_local * 4 * b * (s * w - 0.5 * w**2) * h * d
    expected_attn_tflops = expected_attn * 3 / 10**12
    self.assertAlmostEqual(attn_tflops, expected_attn_tflops, places=5)

    qo_global_per_layer = 2 * (2 * b * s * config.emb_dim * h * gd)
    qo_local_per_layer = 2 * (2 * b * s * config.emb_dim * h * d)
    kv_global = 2 * b * s * config.emb_dim * (2 * config.num_kv_heads) * gd
    kv_local = 2 * b * s * config.emb_dim * (2 * config.num_kv_heads) * d

    projection_flops = (
        num_global * qo_global_per_layer
        + num_local * qo_local_per_layer
        + num_global_unshared * kv_global
        + num_local_unshared * kv_local
    )

    ffn_per_layer = 2 * b * s * config.mlp_dim * config.emb_dim * 3  # gate+up (2 acts) + down
    num_unshared = config.num_decoder_layers - config.num_kv_shared_layers
    # use_double_wide_mlp doubles ffn on shared layers
    ffn_flops = num_unshared * ffn_per_layer + config.num_kv_shared_layers * 2 * ffn_per_layer

    ple = config.hidden_size_per_layer_input
    ple_flops = 2 * b * s * config.emb_dim * (config.num_decoder_layers * ple) + config.num_decoder_layers * (
        2 * 2 * b * s * config.emb_dim * ple
    )

    expected_learn = (projection_flops + ffn_flops + ple_flops + embedding_flops) * 3 / 10**12
    self.assertAlmostEqual(learn_tflops, expected_learn, places=5)

  def test_calculate_gemma4_small_tflops_e4b(self):
    """E4B: KV sharing (18 of 42 layers), no double-wide MLP, period-6, PLE."""
    config = MagicMock()
    config.model_name = "gemma4-e4b"
    config.per_device_batch_size = 1
    config.max_target_length = 2048
    config.sliding_window_size = 512
    config.num_query_heads = 8
    config.num_kv_heads = 2
    config.head_dim = 256
    config.global_head_dim = 512
    config.global_num_kv_heads = 0
    config.num_decoder_layers = 42
    config.num_kv_shared_layers = 18
    config.use_double_wide_mlp = False
    config.emb_dim = 2560
    config.mlp_dim = 10240
    config.mlp_activations = ["gelu", "linear"]
    config.hidden_size_per_layer_input = 256

    embedding_flops = 99999
    attn_tflops, learn_tflops = maxtext_utils.calculate_gemma4_small_tflops_training_per_device(config, embedding_flops)

    b = config.per_device_batch_size
    s = config.max_target_length
    w = min(config.sliding_window_size, s)
    h = config.num_query_heads
    d = config.head_dim
    gd = config.global_head_dim

    # E4B period-6 -> 7 global, 35 local; sharing starts at layer 24.
    # Global layers are i=5,11,17,23,29,35,41 -> 3 of those 7 global are shared,
    # 4 unshared. Local 35 total, 15 shared, 20 unshared.
    num_global = 7
    num_local = 35
    num_global_unshared = 4
    num_local_unshared = 20

    expected_attn = num_global * 2 * b * s * s * h * gd + num_local * 4 * b * (s * w - 0.5 * w**2) * h * d
    expected_attn_tflops = expected_attn * 3 / 10**12
    self.assertAlmostEqual(attn_tflops, expected_attn_tflops, places=5)

    qo_global_per_layer = 2 * (2 * b * s * config.emb_dim * h * gd)
    qo_local_per_layer = 2 * (2 * b * s * config.emb_dim * h * d)
    kv_global = 2 * b * s * config.emb_dim * (2 * config.num_kv_heads) * gd
    kv_local = 2 * b * s * config.emb_dim * (2 * config.num_kv_heads) * d

    projection_flops = (
        num_global * qo_global_per_layer
        + num_local * qo_local_per_layer
        + num_global_unshared * kv_global
        + num_local_unshared * kv_local
    )

    ffn_per_layer = 2 * b * s * config.mlp_dim * config.emb_dim * 3
    # No double-wide -> all 42 layers use plain ffn_per_layer
    ffn_flops = config.num_decoder_layers * ffn_per_layer

    ple = config.hidden_size_per_layer_input
    ple_flops = 2 * b * s * config.emb_dim * (config.num_decoder_layers * ple) + config.num_decoder_layers * (
        2 * 2 * b * s * config.emb_dim * ple
    )

    expected_learn = (projection_flops + ffn_flops + ple_flops + embedding_flops) * 3 / 10**12
    self.assertAlmostEqual(learn_tflops, expected_learn, places=5)

  def test_calculate_routed_and_shared_ffn_tflops_per_device(self):
    """Test calculate_routed_and_shared_ffn_tflops_per_device."""
    config = MagicMock()
    config.decoder_block = maxtext_utils.DecoderBlockType.DEEPSEEK
    config.per_device_batch_size = 1
    config.max_target_length = 2048
    config.emb_dim = 1024
    config.first_num_dense_layers = 2
    config.num_decoder_layers = 8
    config.num_experts = 4
    config.mlp_dim = 2048
    config.moe_mlp_dim = 1024
    config.shared_experts = 1
    config.num_experts_per_tok = 2
    config.mlp_activations = ["silu", "linear"]

    ffn_tflops = maxtext_utils.calculate_routed_and_shared_ffn_tflops_per_device(config)

    B = config.per_device_batch_size
    T = config.max_target_length
    E = config.emb_dim
    N = config.num_experts

    gate_flops = 2 * B * T * E * N

    # dense ffn mamtul (silu: 2 * mlp_dim)
    dense_ffn1 = 2 * B * T * E * (2 * config.mlp_dim)
    dense_ffn2 = 2 * B * T * config.mlp_dim * E
    dense_flops_per_layer = dense_ffn1 + dense_ffn2

    # moe ffn mamtul
    moe_ffn1 = 2 * B * T * E * (2 * config.moe_mlp_dim)
    moe_ffn2 = 2 * B * T * config.moe_mlp_dim * E
    moe_flops_per_expert = moe_ffn1 + moe_ffn2

    shared_flops = moe_flops_per_expert * config.shared_experts
    routed_flops = moe_flops_per_expert * config.num_experts_per_tok

    # layers
    dense_layers = config.first_num_dense_layers
    moe_layers = config.num_decoder_layers - config.first_num_dense_layers

    expected_total = (dense_flops_per_layer * dense_layers) + ((gate_flops + shared_flops + routed_flops) * moe_layers)

    self.assertAlmostEqual(ffn_tflops, expected_total, places=5)

  def test_mtp_dense_flops(self):
    """Test model with MTP modules on a Dense architecture (Llama3.1)."""
    # Inject MTP modules during initialization
    cfg = self._initialize_model_config(
        "llama3.1-8b",
        max_target_length=2048,
        per_device_batch_size=4,
        mtp_num_layers=2,
    )

    kwargs = cfg.get_keys()
    B = cfg.per_device_batch_size
    S = cfg.max_target_length

    # 1. Base Llama3.1-8b FLOPs
    base_attention_flops = self.compute_regular_attention_flops_per_device(kwargs)
    # LLaMA3.1-8b has ~7.50B active parameters (excluding input embedding lookup)
    golden_base_param_size = 7.50e9
    golden_base_tflops = 6 * B * S * golden_base_param_size / 1e12 + base_attention_flops

    # 2. MTP Module Active Params (Per Module) for Dense
    # MTP acts as a final layer replica without vocab embeddings or output projections.
    Hq = kwargs["base_num_query_heads"]
    Hkv = kwargs["base_num_kv_heads"]
    Hd = kwargs["head_dim"]
    emb_dim = kwargs["base_emb_dim"]
    mlp_dim = kwargs["base_mlp_dim"]

    # Attention Params: Q, K, V, and Out projections
    attn_params = (emb_dim * (Hq + 2 * Hkv) * Hd) + (Hq * Hd * emb_dim)

    # FFN Params: Llama uses SwiGLU, which consists of 3 matrices (Gate, Up, Down)
    ffn_params = 3 * emb_dim * mlp_dim

    # Total MTP Params
    mtp_active_params = (attn_params + ffn_params) * cfg.mtp_num_layers
    mtp_weight_tflops = 6 * B * S * mtp_active_params / 1e12

    # MTP Attention FLOPs (Causal)
    # 2 for QK^T and SV operations. 3 for fwd + bwd passes.
    mtp_attention_tflops = 2 * 3 * cfg.mtp_num_layers * B * (S**2) * Hq * Hd / 1e12

    # Final Expected TFLOPs
    golden_total_tflops = golden_base_tflops + mtp_weight_tflops + mtp_attention_tflops

    # Run Calculation
    calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)

    self.assertFlopsAlmostEqual(calculated_tflops, golden_total_tflops)

  def test_hy4_preview_flops(self):
    """Checks HY4 dense/MoE layer counts and its periodic full-indexer/iHC FLOPs."""
    config = self._initialize_model_config(
        "hy4-preview",
        max_target_length=4096,
        per_device_batch_size=1,
        use_dpo=False,
        mtp_num_layers=0,
    )
    batch_size = config.per_device_batch_size
    seq_len = config.max_target_length
    emb_dim = config.emb_dim
    num_layers = config.num_decoder_layers
    num_dense_layers = config.first_num_dense_layers
    num_moe_layers = num_layers - num_dense_layers

    self.assertEqual(maxtext_utils.get_dense_moe_layers(config), (num_dense_layers, num_moe_layers))

    dense_ffn_flops = (
        2 * batch_size * seq_len * emb_dim * config.mlp_dim * (len(config.mlp_activations) + 1) * num_dense_layers
    )
    router_flops_per_layer = 2 * batch_size * seq_len * emb_dim * config.num_experts
    expert_flops_per_layer = (
        2
        * batch_size
        * seq_len
        * emb_dim
        * config.moe_mlp_dim
        * (len(config.mlp_activations) + 1)
        * (config.shared_experts + config.num_experts_per_tok)
    )
    ffn_flops = dense_ffn_flops + num_moe_layers * (router_flops_per_layer + expert_flops_per_layer)

    qk_head_dim_sum = config.qk_nope_head_dim + config.qk_rope_head_dim
    q_flops = (
        2
        * batch_size
        * seq_len
        * (emb_dim * config.q_lora_rank + config.q_lora_rank * config.num_query_heads * qk_head_dim_sum)
    )
    kv_flops = (
        2
        * batch_size
        * seq_len
        * (
            emb_dim * (config.kv_lora_rank + config.qk_rope_head_dim)
            + config.kv_lora_rank * config.num_query_heads * (config.qk_nope_head_dim + config.v_head_dim)
        )
    )
    output_projection_flops = 2 * batch_size * seq_len * emb_dim * config.num_query_heads * config.v_head_dim
    indexer_projection_per_layer, indexer_scoring_per_layer = maxtext_utils.calculate_indexer_tflops_per_device(config)
    num_full_indexer_layers = (
        num_dense_layers
        + (num_moe_layers + config.inhomogeneous_layer_cycle_interval - 1) // config.inhomogeneous_layer_cycle_interval
    )
    indexer_mask_ratio = maxtext_utils.calculate_indexer_mask_ratio(config.indexer_topk, seq_len)
    attention_per_layer = (
        2
        * batch_size
        * seq_len
        * seq_len
        * config.num_query_heads
        * (qk_head_dim_sum + config.v_head_dim)
        * indexer_mask_ratio
    )

    hc_rate = config.mhc_expansion_rate
    tokens = batch_size * seq_len
    hc_block = (
        2 * tokens * (hc_rate * emb_dim) * (2 * hc_rate) + 2 * tokens * hc_rate * emb_dim + tokens * hc_rate * emb_dim
    )
    hc_head = 2 * tokens * (hc_rate * emb_dim) * hc_rate + 2 * tokens * hc_rate * emb_dim
    hc_flops = 2 * num_layers * hc_block + hc_head
    embedding_flops = 2 * batch_size * seq_len * emb_dim * config.vocab_size
    expected_weight = (
        (ffn_flops + (q_flops + kv_flops + 2 * output_projection_flops) * num_layers + hc_flops + embedding_flops)
        * 3
        / 10**12
        * config.gradient_accumulation_steps
    )
    expected_weight += (
        indexer_projection_per_layer * num_full_indexer_layers / 10**12 * config.gradient_accumulation_steps
    )
    expected_attention = (
        (attention_per_layer * num_layers * 3 + indexer_scoring_per_layer * num_full_indexer_layers)
        / 10**12
        * config.gradient_accumulation_steps
    )

    total, weight, attention = calculate_tflops_training_per_device(config, log=False)
    self.assertAlmostEqual(weight, expected_weight, delta=expected_weight * 1e-9)
    self.assertAlmostEqual(attention, expected_attention, delta=expected_attention * 1e-9)
    self.assertAlmostEqual(total, expected_weight + expected_attention, delta=total * 1e-9)

    # seq_len <= indexer_topk bypasses the indexer: dense causal attention and no indexer FLOPs,
    # so weight FLOPs are the non-indexer weight FLOPs scaled linearly by sequence length.
    short_seq_len = config.indexer_topk
    short_config = self._initialize_model_config(
        "hy4-preview", max_target_length=short_seq_len, per_device_batch_size=batch_size
    )
    _, short_weight, short_attention = calculate_tflops_training_per_device(short_config, log=False)
    indexer_weight = indexer_projection_per_layer * num_full_indexer_layers / 10**12 * config.gradient_accumulation_steps
    expected_short_weight = (expected_weight - indexer_weight) * short_seq_len / seq_len
    expected_short_attention = (
        (3 * num_layers * batch_size * short_seq_len**2 * config.num_query_heads * (qk_head_dim_sum + config.v_head_dim))
        / 10**12
        * config.gradient_accumulation_steps
    )
    self.assertAlmostEqual(short_weight, expected_short_weight, delta=expected_short_weight * 1e-9)
    self.assertAlmostEqual(short_attention, expected_short_attention, delta=expected_short_attention * 1e-9)

  def test_mtp_moe_flops(self):
    """Test model with MTP modules on an MoE architecture (DeepSeek, with and without Q-LoRA)."""
    for q_lora_rank, golden_base_param_size in ((1536, 4.47e9), (0, 2.89e9)):
      with self.subTest(q_lora_rank=q_lora_rank):
        cfg = self._initialize_model_config(
            "deepseek3-test",
            max_target_length=8192,
            per_device_batch_size=4,
            mtp_num_layers=2,
            override_model_config=True,
            q_lora_rank=q_lora_rank,
        )

        kwargs = cfg.get_keys()
        B = cfg.per_device_batch_size
        S = cfg.max_target_length

        # 1. Base DeepSeek FLOPs
        base_attention_flops = self.compute_deepseek_attention_flops_per_device(kwargs)
        golden_base_tflops = 6 * B * S * golden_base_param_size / 1e12 + base_attention_flops

        # 2. MTP Module Active Params for MoE (DeepSeek style)
        emb_dim = kwargs["base_emb_dim"]
        num_experts = kwargs["num_experts"]
        moe_mlp_dim = kwargs["base_moe_mlp_dim"]
        shared_experts = kwargs.get("shared_experts", 1)
        num_experts_per_tok = kwargs["num_experts_per_tok"]

        # FFN Params (Gate + Shared + Routed)
        # SwiGLU requires 3 matrices (Gate, Up, Down) per expert
        gate_params = emb_dim * num_experts
        shared_params = 3 * emb_dim * moe_mlp_dim * shared_experts
        routed_params = 3 * emb_dim * moe_mlp_dim * num_experts_per_tok
        ffn_params = gate_params + shared_params + routed_params

        # MLA Attention Params (Q, KV, and Out Projections)
        qk_nope_hd = kwargs["qk_nope_head_dim"]
        qk_rope_hd = kwargs["qk_rope_head_dim"]
        v_hd = kwargs["v_head_dim"]
        H_q = kwargs["base_num_query_heads"]
        kv_lora_rank = kwargs.get("kv_lora_rank", 0)

        qk_head_dim_sum = qk_nope_hd + qk_rope_hd
        if q_lora_rank == 0:
          q_params = emb_dim * H_q * qk_head_dim_sum
        else:
          q_params = emb_dim * q_lora_rank + q_lora_rank * H_q * qk_head_dim_sum

        kv_params = emb_dim * (kv_lora_rank + qk_rope_hd) + kv_lora_rank * H_q * (qk_nope_hd + v_hd)
        proj_params = emb_dim * H_q * v_hd
        attn_params = q_params + kv_params + proj_params

        # Total MTP Active Params
        mtp_active_params = (attn_params + ffn_params) * cfg.mtp_num_layers
        mtp_weight_tflops = 6 * B * S * mtp_active_params / 1e12

        # 3. MTP Attention FLOPs
        # Causal attention flops for MLA (3 for fwd + bwd pass)
        mtp_attention_tflops = 3 * cfg.mtp_num_layers * B * (S**2) * H_q * (qk_nope_hd + qk_rope_hd + v_hd) / 1e12

        # Final Expected TFLOPs
        golden_total_tflops = golden_base_tflops + mtp_weight_tflops + mtp_attention_tflops

        # Run Calculation
        calculated_tflops, _, _ = calculate_tflops_training_per_device(cfg)

        self.assertFlopsAlmostEqual(calculated_tflops, golden_total_tflops)

  # ========== Parameterized Tests for Multiple Standard Models ==========

  # Published active-param counts (billions). Anchors the reference against
  # external ground truth so symmetric ref/code bugs don't cancel out silently.
  PUBLISHED_ACTIVE_PARAMS_B = {
      "gemma4-26b": 3.82,
  }

  def _verify_flops(self, model_name, max_target_length=1):
    """
    Verifies that for a given sequence length, the total compute matches exactly what we
    expect from manual parameter extraction using the `6 * active_params * tokens` estimation rule,
    plus the expected attention flops.
    """
    config_args = [
        None,
        get_test_config_path(f"models/{model_name}.yml"),
        "run_name=test",
        f"max_target_length={max_target_length}",
        "per_device_batch_size=1",
        "skip_jax_distributed_system=True",
    ]
    config = pyconfig.initialize(config_args, enable_checkpointing=False)
    tflops, _, attention_tflops = calculate_tflops_training_per_device(config)

    # 1. Determine layer counts (dense vs MoE)
    num_dense, num_moe = maxtext_utils.get_dense_moe_layers(config)

    # 2. Calculate FFN (Feed-Forward Network) parameters
    dense_ffn_params = (config.emb_dim * config.mlp_dim * 2 + config.mlp_dim * config.emb_dim) * num_dense
    shared_expert_mlp_dim = maxtext_utils.get_shared_expert_mlp_dim(config)
    moe_ffn_params = (
        (config.emb_dim * config.num_experts)  # gate (router module)
        + (
            (config.emb_dim * shared_expert_mlp_dim * 2 + shared_expert_mlp_dim * config.emb_dim) * config.shared_experts
        )  # shared experts
        + (
            (config.emb_dim * config.moe_mlp_dim * 2 + config.moe_mlp_dim * config.emb_dim) * config.num_experts_per_tok
        )  # routed experts
    ) * num_moe
    total_ffn_params = dense_ffn_params + moe_ffn_params

    # 3. Calculate embedding parameters
    embedding_params = config.vocab_size * config.emb_dim
    # If not sharing weights, there is a separate unembedding layer
    if getattr(config, "logits_via_embedding", False) is False:
      embedding_params += config.vocab_size * config.emb_dim

    # 4. Resolve attention pattern lengths based on architecture (local sliding vs global causal)
    attention_pattern_length = getattr(config, "attention_pattern_length", config.num_decoder_layers)
    if not attention_pattern_length:
      attention_pattern_length = config.num_decoder_layers

    if getattr(config, "decoder_block", None) == maxtext_utils.DecoderBlockType.GPT_OSS:
      attention_pattern_length = 2
    elif getattr(config, "decoder_block", None) in (
        maxtext_utils.DecoderBlockType.GEMMA4,
        maxtext_utils.DecoderBlockType.GEMMA3,
    ):
      attention_pattern_length = 6

    num_global_layers = config.num_decoder_layers // attention_pattern_length
    num_local_layers = config.num_decoder_layers - num_global_layers

    # 5. Calculate QKV and Projection parameters based on attention type
    if getattr(config, "attention_type", "") == "mla":
      # Multi-Head Latent Attention (MLA) used in DeepSeek models
      qk_head_dim_sum = config.qk_nope_head_dim + config.qk_rope_head_dim
      if config.q_lora_rank == 0:
        q_params = config.emb_dim * config.num_query_heads * qk_head_dim_sum
      else:
        q_params = config.emb_dim * config.q_lora_rank + config.q_lora_rank * config.num_query_heads * qk_head_dim_sum

      kv_params = config.emb_dim * (
          config.kv_lora_rank + config.qk_rope_head_dim
      ) + config.kv_lora_rank * config.num_query_heads * (config.qk_nope_head_dim + config.v_head_dim)
      proj_params = config.emb_dim * config.num_query_heads * config.v_head_dim
      total_qkv_proj_params = (q_params + kv_params + proj_params) * config.num_decoder_layers
    elif getattr(config, "decoder_block", None) in (
        maxtext_utils.DecoderBlockType.QWEN3_NEXT,
        maxtext_utils.DecoderBlockType.QWEN3_5,
    ):
      # Interleaved Full Attention and Gated Delta Net (Linear Attention)
      cycle_interval = config.inhomogeneous_layer_cycle_interval
      num_full_attn_layers = config.num_decoder_layers // cycle_interval
      num_linear_attn_layers = config.num_decoder_layers - num_full_attn_layers

      local_kv_multiplier = 1 if getattr(config, "share_kv_projections", False) else 2
      qkv_params = config.emb_dim * (config.num_query_heads + local_kv_multiplier * config.num_kv_heads) * config.head_dim
      proj_params = config.emb_dim * config.num_query_heads * config.head_dim

      H_k = config.gdn_num_key_heads
      H_v = config.gdn_num_value_heads
      D_k = config.gdn_key_head_dim
      D_v = config.gdn_value_head_dim
      K_conv = config.gdn_conv_kernel_dim
      K_dim = H_k * D_k
      V_dim = H_v * D_v

      # in_proj_qkvz + in_proj_ba + out_proj
      gdn_proj_params = config.emb_dim * (2 * K_dim + 2 * V_dim + 2 * H_v) + config.emb_dim * V_dim
      gdn_conv_params = K_conv * (2 * K_dim + V_dim)

      total_qkv_proj_params = (qkv_params + proj_params) * num_full_attn_layers + (
          gdn_proj_params + gdn_conv_params
      ) * num_linear_attn_layers
    else:
      # Standard Attention (MHA / GQA / MQA) with local window variations
      global_head_dim = getattr(config, "global_head_dim", config.head_dim) or config.head_dim
      global_num_kv_heads = getattr(config, "global_num_kv_heads", config.num_kv_heads) or config.num_kv_heads

      # Local window layer parameters
      # Local layers NEVER share KV projections in Gemma 4
      local_kv_multiplier = 2
      local_qkv_params = (
          config.emb_dim
          * (config.num_query_heads + local_kv_multiplier * config.num_kv_heads)
          * config.head_dim
          * num_local_layers
      )
      local_proj_params = config.emb_dim * config.num_query_heads * config.head_dim * num_local_layers

      # Global full attention layer parameters
      global_kv_multiplier = 1 if getattr(config, "share_kv_projections", False) else 2
      global_qkv_params = (
          config.emb_dim
          * (config.num_query_heads + global_kv_multiplier * global_num_kv_heads)
          * global_head_dim
          * num_global_layers
      )
      global_proj_params = config.emb_dim * config.num_query_heads * global_head_dim * num_global_layers

      total_qkv_proj_params = local_qkv_params + local_proj_params + global_qkv_params + global_proj_params

    active_params = total_ffn_params + total_qkv_proj_params + embedding_params

    expected_flops_from_params = 6 * active_params * config.per_device_batch_size * config.max_target_length / 10**12
    # If not sharing weights, active_params counts both embedding and unembedding matrices.
    # However, embedding lookup is a gather operation and does not use dense math (FLOPs).
    # We must subtract its FLOP equivalent from the expected result so it matches the physical math.
    if getattr(config, "logits_via_embedding", False) is False:
      expected_flops_from_params -= (
          6 * (config.vocab_size * config.emb_dim) * config.per_device_batch_size * config.max_target_length / 10**12
      )

    expected_total_flops = expected_flops_from_params + attention_tflops

    print(
        f"\nActive params for {model_name} (seq_len={max_target_length}): {active_params}, "
        f"Expected TFLOPs: {expected_total_flops} (Computed TFLOPs: {tflops})"
    )

    # 5% margin for approximations and any edge cases
    self.assertAlmostEqual(tflops, expected_total_flops, delta=max(expected_total_flops * 0.05, 0.001))

    # Anchor active_params against published value (2% tol) when known.
    expected_active_b = self.PUBLISHED_ACTIVE_PARAMS_B.get(model_name)
    if expected_active_b is not None:
      expected_active = expected_active_b * 1e9
      self.assertAlmostEqual(
          active_params,
          expected_active,
          delta=expected_active * 0.02,
          msg=f"{model_name}: computed {active_params / 1e9:.3f}B active, expected {expected_active_b:.2f}B",
      )

  def _verify_short_sequence_flops(self, model_name):
    """Verifies short sequence flops."""
    self._verify_flops(model_name, max_target_length=1)

  def _verify_long_sequence_flops(self, model_name):
    """Verifies long sequence flops."""
    self._verify_flops(model_name, max_target_length=8192)

  @parameterized.parameters(
      ("llama3.1-8b",),
      ("llama3.3-70b",),
      ("llama4-17b-16e",),
      ("gemma3-4b",),
      ("gemma3-12b",),
      ("gemma3-27b",),
      ("gemma4-26b",),
      ("gemma4-31b",),
      ("gpt-oss-20b",),
      ("gpt-oss-120b",),
      ("qwen3-8b",),
      ("qwen3-next-80b-a3b",),
      ("deepseek3-671b",),
      ("glm5.1-744b",),
      ("glm5.2-744b",),
  )
  def test_short_sequence_flops(self, model_name):
    """
    Validates that the computed TFLOPs match the `6 * active_params * tokens` estimation
    for various standard models when attention FLOPs are isolated (e.g. sequence length = 1)
    """
    self._verify_short_sequence_flops(model_name)

  @parameterized.parameters(
      ("llama3.1-8b",),
      ("llama3.3-70b",),
      ("llama4-17b-16e",),
      ("gemma3-4b",),
      ("gemma3-12b",),
      ("gemma3-27b",),
      ("gemma4-26b",),
      ("gemma4-31b",),
      ("gpt-oss-20b",),
      ("gpt-oss-120b",),
      ("qwen3-8b",),
      ("qwen3-next-80b-a3b",),
      ("deepseek3-671b",),
  )
  def test_long_sequence_flops(self, model_name):
    """
    Validates that the computed TFLOPs match the `6 * active_params * tokens` estimation
    plus expected attention flops for various standard models with a long sequence length.
    """
    self._verify_long_sequence_flops(model_name)

  def test_glm5_and_index_share_flops(self):
    """Verifies GLM-5.1 and GLM-5.2 TFLOP calculation including 21/78 IndexShare scaling."""
    # 1. Short sequence (max_target_length == indexer_topk == 2048): indexer is bypassed, so 5.1 == 5.2.
    cfg_51_short = self._initialize_model_config("glm5.1-744b", max_target_length=2048, per_device_batch_size=1)
    cfg_52_short = self._initialize_model_config("glm5.2-744b", max_target_length=2048, per_device_batch_size=1)
    self.assertEqual(maxtext_utils.get_dense_moe_layers(cfg_51_short), (3, 75))
    self.assertEqual(maxtext_utils.get_dense_moe_layers(cfg_52_short), (3, 75))

    short_51 = calculate_tflops_training_per_device(cfg_51_short)
    short_52 = calculate_tflops_training_per_device(cfg_52_short)
    for val_51, val_52 in zip(short_51, short_52):
      self.assertFlopsAlmostEqual(val_51, val_52)

    # 2. Long sequence (max_target_length=4096 > indexer_topk=2048): GLM-5.2 scales indexer FLOPs by 21/78.
    cfg_51_long = self._initialize_model_config("glm5.1-744b", max_target_length=4096, per_device_batch_size=1)
    cfg_52_long = self._initialize_model_config("glm5.2-744b", max_target_length=4096, per_device_batch_size=1)
    total_51, weight_51, attn_51 = calculate_tflops_training_per_device(cfg_51_long)
    total_52, weight_52, attn_52 = calculate_tflops_training_per_device(cfg_52_long)

    indexer_proj_flops, indexer_scoring_flops = maxtext_utils.calculate_indexer_tflops_per_device(cfg_51_long)
    num_layers = cfg_51_long.num_decoder_layers  # 78
    shared_layer_fraction = (78 - 21) / 78  # 57 / 78 Shared layers skip indexer compute

    expected_weight_savings = 3 * num_layers * indexer_proj_flops * shared_layer_fraction / 1e12
    expected_attn_savings = 3 * num_layers * indexer_scoring_flops * shared_layer_fraction / 1e12

    self.assertGreater(total_51, total_52)
    self.assertFlopsAlmostEqual(weight_51 - weight_52, expected_weight_savings)
    self.assertFlopsAlmostEqual(attn_51 - attn_52, expected_attn_savings)
    self.assertFlopsAlmostEqual(total_51 - total_52, expected_weight_savings + expected_attn_savings)


class DeepSeekV4ProConfigSmokeTest(unittest.TestCase):
  """Validates deepseek4-1600b config and component initialization."""

  def test_deepseek4_1600b_config(self):
    cfg = pyconfig.initialize_pydantic(
        ["", "src/maxtext/configs/base.yml", "model_name=deepseek4-1600b", "enable_checkpointing=false"]
    )
    self.assertEqual(cfg.model_name, "deepseek4-1600b")
    self.assertEqual(cfg.emb_dim, 7168)
    self.assertEqual(cfg.num_decoder_layers, 61)
    self.assertEqual(cfg.num_experts, 384)
    self.assertEqual(cfg.num_experts_per_tok, 6)
    self.assertEqual(cfg.indexer_topk, 1024)
    self.assertEqual(cfg.mhc_expansion_rate, 4)
    self.assertTrue(cfg.float32_gate_logits)
    self.assertTrue(cfg.indexer_sparse_training)

  def test_deepseek4_284b_config(self):
    cfg = pyconfig.initialize_pydantic(
        ["", "src/maxtext/configs/base.yml", "model_name=deepseek4-284b", "enable_checkpointing=false"]
    )
    self.assertEqual(cfg.model_name, "deepseek4-284b")
    self.assertEqual(cfg.emb_dim, 4096)
    self.assertEqual(cfg.num_decoder_layers, 43)
    self.assertEqual(cfg.num_experts, 256)
    self.assertEqual(cfg.num_experts_per_tok, 6)
    self.assertEqual(cfg.indexer_topk, 512)
    self.assertEqual(cfg.mhc_expansion_rate, 4)
    self.assertTrue(cfg.float32_gate_logits)


if __name__ == "__main__":
  unittest.main()
