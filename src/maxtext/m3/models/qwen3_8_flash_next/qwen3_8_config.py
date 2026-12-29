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

"""Model Garden config for Qwen3.8-Flash-Next (GDN/QSA hybrid MoE with PLE and MTP)."""

from typing import Any, ClassVar, Literal

from maxtext.m3.configs.moe_config import MoEKernel
from maxtext.m3.models.model_config import ModelConfig
from pydantic import Field, model_validator


class Qwen3_8FlashNextConfig(ModelConfig):  # pylint: disable=invalid-name
  """Frozen HuggingFace-native architecture configuration for Qwen3.8-Flash-Next."""

  model_type: str = Field("qwen3_next", description="HuggingFace model_type identifier.")
  vocab_size: int = Field(248320, gt=0)
  hidden_size: int = Field(..., gt=0)
  num_hidden_layers: int = Field(..., gt=0)
  num_attention_heads: int = Field(..., gt=0)
  num_key_value_heads: int = Field(..., gt=0)
  head_dim: int = Field(256, gt=0)
  rms_norm_eps: float = Field(1e-6, gt=0.0)
  tie_word_embeddings: bool = False
  param_scan_axis: int = Field(0, ge=0, description="Scanned-layer stacking axis (m3-native checkpoints use 0).")

  # Hyper-Connections (HC)
  hc_count: int = Field(4, gt=0)
  hc_lowrank: int = Field(..., gt=0)

  # MoE parameters
  shared_expert_intermediate_size: int = Field(..., gt=0)
  moe_intermediate_size: int = Field(..., gt=0)
  n_routed_experts: int = Field(..., gt=0)
  num_experts_per_tok: int = Field(..., gt=0)
  n_shared_experts: int = Field(1, ge=0)
  routed_scaling_factor: float = Field(1.0, gt=0.0)
  norm_topk_prob: bool = True
  router_aux_loss_coef: float = Field(
      0.001, ge=0.0, description="MoE load-balance loss weight folded into `aux_loss` (scaled by `aux_loss_weight`)."
  )

  # Gated DeltaNet (GDN) linear attention
  full_attention_interval: int = Field(4, gt=0)
  linear_conv_kernel_dim: int = Field(4, gt=0)
  linear_key_head_dim: int = Field(128, gt=0)
  linear_value_head_dim: int = Field(128, gt=0)
  linear_num_key_heads: int = Field(..., gt=0)
  linear_num_value_heads: int = Field(..., gt=0)
  gdn_chunk_size: int = Field(64, gt=0)
  gdn_output_gate_activation: str = Field("sigmoid")
  use_qk_norm_in_gdn: bool = True
  # Runtime kernel selection (numerics/performance only; no effect on parameters or checkpoints), not architecture.
  # TODO(m3): move to a TrainingConfig kernel section once one exists.
  gdn_chunk_inverse: Literal["solve", "block_doubling"] = Field("block_doubling")
  gdn_kernel_backend: Literal["auto", "tokamax", "jax"] = Field("auto")
  use_hc_pallas: bool = Field(False)
  use_gdn_conv_pallas: bool = Field(False)

  # RoPE & interleaved M-RoPE
  rope_theta: float = Field(10_000_000.0, gt=0.0)
  partial_rotary_factor: float = Field(0.25, gt=0.0, le=1.0)
  mrope_section: tuple[int, int, int] = Field((11, 11, 10))

  # QSA & Indexer
  indexer_n_heads: int = Field(4, gt=0)
  indexer_kv_heads: int = Field(1, gt=0)
  indexer_head_dim: int = Field(128, gt=0)
  indexer_compress_ratio: int = Field(4, gt=0)
  indexer_budget: int = Field(2048, gt=0)
  # Runtime kernel selection (numerics/performance only; no effect on parameters or checkpoints), not architecture.
  # TODO(m3): move to a TrainingConfig kernel section once one exists.
  qsa_indexer_mask: Literal["gather", "reshape"] = Field("gather")
  qsa_attention_kernel: Literal["dense", "flash", "pallas"] = Field("dense")
  qsa_pallas_bkv: int = Field(0, ge=0)
  qsa_pallas_bkv_dkv: int = Field(0, ge=0)
  qsa_indexer_approx_topk: bool = Field(False)

  # Per-Layer Embedding (PLE)
  use_ple_layer: bool = True
  ple_layer_id: int = Field(1, ge=0)
  ple_embed_dim: int = Field(..., gt=0)
  ple_conv_kernel_size: int = Field(4, gt=0)
  ngram_size: int = Field(3, gt=0)
  heads_per_ngram: int = Field(8, gt=0)
  ngram_vocab_size_base: int = Field(20_000_000, gt=0)
  make_ngram_vocab_size_divisible_by: int = Field(128, gt=0)
  split_ngram_parts: int = Field(128, gt=0)
  ple_seed: int = Field(1234)
  eos_token_id: int = Field(248044, ge=0)

  # Multi-Token Prediction (MTP)
  num_nextn_predict_layers: int = Field(1, ge=0, le=1)
  mtp_loss_scaling_factor: float = Field(
      0.1,
      ge=0.0,
      description="MTP loss weight folded into `aux_loss` (scaled again by `TrainingConfig.aux_loss_weight`).",
  )

  @model_validator(mode="after")
  def _validate_qwen3_8_invariants(self) -> "Qwen3_8FlashNextConfig":
    """Validates hybrid layer cycle, RoPE/M-RoPE geometry, MoE, indexer, and PLE invariants."""
    if self.num_attention_heads % self.num_key_value_heads != 0:
      raise ValueError(
          f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
          f"num_key_value_heads ({self.num_key_value_heads})."
      )
    if self.num_hidden_layers % self.full_attention_interval != 0:
      raise ValueError(
          f"num_hidden_layers ({self.num_hidden_layers}) must be divisible by "
          f"full_attention_interval ({self.full_attention_interval})."
      )
    rotary_dim_f = self.head_dim * self.partial_rotary_factor
    if not rotary_dim_f.is_integer() or int(rotary_dim_f) % 2 != 0:
      raise ValueError(f"head_dim * partial_rotary_factor ({rotary_dim_f:g}) must be an even integer for RoPE.")
    rotary_dim = int(rotary_dim_f)
    if any(s < 0 for s in self.mrope_section) or sum(self.mrope_section) != rotary_dim // 2:
      raise ValueError(
          f"mrope_section ({self.mrope_section}) entries must be non-negative and sum to "
          f"rotary_dim // 2 ({rotary_dim // 2})."
      )
    if self.indexer_n_heads % self.indexer_kv_heads != 0:
      raise ValueError(
          f"indexer_n_heads ({self.indexer_n_heads}) must be divisible by " f"indexer_kv_heads ({self.indexer_kv_heads})."
      )
    if self.use_ple_layer and not 0 <= self.ple_layer_id < self.num_hidden_layers:
      raise ValueError(
          f"ple_layer_id ({self.ple_layer_id}) must be in [0, {self.num_hidden_layers}) when use_ple_layer is True."
      )
    if not 1 <= self.num_experts_per_tok <= self.n_routed_experts:
      raise ValueError(f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.n_routed_experts}].")
    if self.linear_num_value_heads % self.linear_num_key_heads != 0:
      raise ValueError(
          f"linear_num_value_heads ({self.linear_num_value_heads}) must be divisible by "
          f"linear_num_key_heads ({self.linear_num_key_heads})."
      )
    if self.use_ple_layer and self.eos_token_id >= self.vocab_size:
      raise ValueError(
          f"eos_token_id ({self.eos_token_id}) must be < vocab_size ({self.vocab_size}) when use_ple_layer is True."
      )
    return self

  def supported_mesh_axes(self) -> frozenset[str]:
    """Mesh axes Qwen3.8-Flash-Next implements (`MODEL_SUPPORTED_MESH_AXES`)."""
    return frozenset({"data", "fsdp", "fsdp_transpose", "context", "tensor", "tensor_sequence", "expert"})

  def uses_moe_executor(self) -> bool:
    """Qwen3.8-Flash-Next runs routed experts through `m3/core/moe.py` (`MODEL_MOE_EXECUTOR_SUPPORT`)."""
    return True

  def supports_sharding_presets(self) -> bool:
    """Qwen3.8-Flash-Next resolves `sharding_from_config(config)` (`MODEL_SHARDING_PRESET_SUPPORT`)."""
    return True

  def supports_routed_bias_update(self) -> bool:
    """Qwen3.8-Flash-Next does not implement `routed_bias_update_rate > 0` yet."""
    return False

  def default_moe_kernel(self) -> MoEKernel:
    return "gmm_v2"

  def num_routed_experts(self) -> int:
    return self.n_routed_experts

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    """Returns dims that must divide evenly by the `tensor` and `expert` mesh axis sizes."""
    return {
        "tensor": {"num_attention_heads": self.num_attention_heads, "num_key_value_heads": self.num_key_value_heads},
        "expert": {"n_routed_experts": self.n_routed_experts},
    }

  MODEL_CONSTRUCTOR: ClassVar[str] = "qwen3_8_flash_next.modeling_qwen3_8_flash_next:create_qwen3_8_flash_next_model"
  FLOPS_CALCULATOR: ClassVar[str] = "qwen3_8_flash_next.qwen3_8_flops:calculate_qwen3_8_flash_next_tflops_per_device"
  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {
      "decoder_block": "qwen3_next",
      "use_m3_model": True,
      "enable_dropout": False,
  }
  PYCONFIG_KEYS: ClassVar[dict[str, str]] = {
      "base_emb_dim": "hidden_size",
      "base_num_decoder_layers": "num_hidden_layers",
      "base_num_query_heads": "num_attention_heads",
      "base_num_kv_heads": "num_key_value_heads",
      "head_dim": "head_dim",
      "vocab_size": "vocab_size",
      "normalization_layer_epsilon": "rms_norm_eps",
      "logits_via_embedding": "tie_word_embeddings",
      "hc_count": "hc_count",
      "hc_lowrank": "hc_lowrank",
      "base_mlp_dim": "shared_expert_intermediate_size",
      "base_moe_mlp_dim": "moe_intermediate_size",
      "num_experts": "n_routed_experts",
      "num_experts_per_tok": "num_experts_per_tok",
      "shared_experts": "n_shared_experts",
      "routed_scaling_factor": "routed_scaling_factor",
      "norm_topk_prob": "norm_topk_prob",
      "load_balance_loss_weight": "router_aux_loss_coef",
      "inhomogeneous_layer_cycle_interval": "full_attention_interval",
      "gdn_conv_kernel_dim": "linear_conv_kernel_dim",
      "gdn_key_head_dim": "linear_key_head_dim",
      "gdn_value_head_dim": "linear_value_head_dim",
      "gdn_num_key_heads": "linear_num_key_heads",
      "gdn_num_value_heads": "linear_num_value_heads",
      "gdn_chunk_size": "gdn_chunk_size",
      "gdn_output_gate_activation": "gdn_output_gate_activation",
      "use_qk_norm_in_gdn": "use_qk_norm_in_gdn",
      "gdn_chunk_inverse": "gdn_chunk_inverse",
      "gdn_kernel_backend": "gdn_kernel_backend",
      "use_hc_pallas": "use_hc_pallas",
      "use_gdn_conv_pallas": "use_gdn_conv_pallas",
      "rope_max_timescale": "rope_theta",
      "partial_rotary_factor": "partial_rotary_factor",
      "mrope_section": "mrope_section",
      "index_n_heads": "indexer_n_heads",
      "index_kv_heads": "indexer_kv_heads",
      "index_head_dim": "indexer_head_dim",
      "index_select_block_size": "indexer_compress_ratio",
      "index_select_budget": "indexer_budget",
      "qsa_indexer_mask": "qsa_indexer_mask",
      "qsa_attention_kernel": "qsa_attention_kernel",
      "qsa_pallas_bkv": "qsa_pallas_bkv",
      "qsa_pallas_bkv_dkv": "qsa_pallas_bkv_dkv",
      "qsa_indexer_approx_topk": "qsa_indexer_approx_topk",
      "use_ple_layer": "use_ple_layer",
      "ple_layer_id": "ple_layer_id",
      "ple_embed_dim": "ple_embed_dim",
      "ple_conv_kernel_size": "ple_conv_kernel_size",
      "ngram_size": "ngram_size",
      "heads_per_ngram": "heads_per_ngram",
      "ngram_vocab_size_base": "ngram_vocab_size_base",
      "make_ngram_vocab_size_divisible_by": "make_ngram_vocab_size_divisible_by",
      "split_ngram_parts": "split_ngram_parts",
      "ple_seed": "ple_seed",
      "ple_eos_token_id": "eos_token_id",
      "mtp_num_layers": "num_nextn_predict_layers",
      "mtp_loss_scaling_factor": "mtp_loss_scaling_factor",
      "param_scan_axis": "param_scan_axis",
  }

  @classmethod
  def _extract_pyconfig_kwargs(cls, config: Any) -> dict[str, Any]:
    """Reads `PYCONFIG_KEYS`, defaulting `qwen4-*` legacy configs to `model_type='qwen4_moe_text'`."""
    kwargs = super()._extract_pyconfig_kwargs(config)
    if kwargs.get("model_type", "qwen3_next") == "qwen3_next" and str(kwargs.get("model_name", "")).startswith("qwen4-"):
      kwargs["model_type"] = "qwen4_moe_text"
    return kwargs

  @classmethod
  def qwen3_8_flash_next(cls) -> "Qwen3_8FlashNextConfig":
    """Returns the `qwen3.8-flash-next` architecture configuration."""
    return cls(
        model_name="qwen3.8-flash-next",
        hidden_size=2560,
        num_hidden_layers=48,
        num_attention_heads=24,
        num_key_value_heads=2,
        shared_expert_intermediate_size=640,
        moe_intermediate_size=640,
        n_routed_experts=512,
        num_experts_per_tok=10,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        hc_lowrank=320,
        ple_embed_dim=2560,
    )

  @classmethod
  def qwen3_8_flash_next_mini(cls) -> "Qwen3_8FlashNextConfig":
    """Returns `qwen3.8-flash-next-mini`: the same architecture shrunk to one 4-layer cycle for CPU/CI tests."""
    return cls(
        model_name="qwen3.8-flash-next-mini",
        vocab_size=1024,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        hc_lowrank=32,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        gdn_chunk_size=16,
        mrope_section=(3, 3, 2),  # 2 * sum = 16 = head_dim * partial_rotary_factor.
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_budget=16,
        ple_embed_dim=256,
        heads_per_ngram=2,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        eos_token_id=3,  # In range for the 1024-token vocabulary.
    )

  @classmethod
  def qwen4_35b_a3b(cls) -> "Qwen3_8FlashNextConfig":
    """Returns the `qwen4-35b-a3b` architecture configuration (`Qwen/Qwen4-35B-A3B`)."""
    return cls(
        model_name="qwen4-35b-a3b",
        model_type="qwen4_moe_text",
        hidden_size=2048,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        shared_expert_intermediate_size=512,
        moe_intermediate_size=512,
        n_routed_experts=256,
        num_experts_per_tok=8,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        hc_lowrank=256,
        ple_embed_dim=2048,
        ngram_vocab_size_base=10_000_000,
        make_ngram_vocab_size_divisible_by=512,
        num_nextn_predict_layers=0,
    )
