# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model Garden config for the Qwen3-MoE model family."""

from typing import Any, ClassVar

from maxtext.m3.configs.moe_config import MoEKernel
from maxtext.m3.models.model_config import ModelConfig
from pydantic import Field, model_validator


class Qwen3MoeConfig(ModelConfig):
  """Frozen architecture configuration for the Qwen3-MoE model family (every layer MoE, no shared experts)."""

  model_type: str = Field("qwen3_moe", description="HuggingFace model_type identifier.")
  vocab_size: int = Field(151936, gt=0, description="Vocabulary size.")
  hidden_size: int = Field(..., gt=0, description="Model hidden / embedding dimension.")
  moe_intermediate_size: int = Field(..., gt=0, description="Per-expert feed-forward dimension.")
  num_hidden_layers: int = Field(..., gt=0, description="Number of transformer decoder layers.")
  num_attention_heads: int = Field(..., gt=0, description="Number of attention query heads.")
  num_key_value_heads: int = Field(..., gt=0, description="Number of grouped-query KV heads.")
  head_dim: int = Field(128, gt=0, description="Per-head attention dimension.")
  rms_norm_eps: float = Field(1e-6, gt=0.0, description="RMSNorm epsilon.")
  rope_theta: float = Field(..., gt=0.0, description="RoPE base period / max timescale.")
  rope_min_timescale: float = Field(1.0, gt=0.0, description="RoPE minimum timescale.")
  use_qk_norm: bool = Field(True, description="Whether to apply RMSNorm to Q and K before RoPE.")
  tie_word_embeddings: bool = Field(False, description="Whether input and output embeddings are tied.")
  num_experts: int = Field(..., gt=0, description="Number of routed experts.")
  num_experts_per_tok: int = Field(8, gt=0, description="Experts selected per token.")
  norm_topk_prob: bool = Field(True, description="Whether to renormalize the top-k routing weights.")
  router_aux_loss_coef: float = Field(0.0, ge=0.0, description="Load-balancing auxiliary loss weight.")
  # Runtime numerics selection (no effect on parameters or checkpoints), not architecture.
  # TODO(m3): move to a TrainingConfig kernel/numerics section once one exists.
  logits_dot_in_fp32: bool = Field(False, description="Compute output vocabulary projection dot in float32.")
  cast_logits_to_fp32: bool = Field(True, description="Cast output logits to float32.")

  @model_validator(mode="after")
  def _validate_geometry(self) -> "Qwen3MoeConfig":
    """Validates attention head divisibility, even RoPE `head_dim`, and `num_experts_per_tok <= num_experts`."""
    if self.num_attention_heads % self.num_key_value_heads != 0:
      raise ValueError(
          f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
          f"num_key_value_heads ({self.num_key_value_heads})."
      )
    if self.head_dim % 2 != 0:
      raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE.")
    if self.num_experts_per_tok > self.num_experts:
      raise ValueError(
          f"num_experts_per_tok ({self.num_experts_per_tok}) must not exceed num_experts ({self.num_experts})."
      )
    return self

  def supported_mesh_axes(self) -> frozenset[str]:
    """Mesh axes Qwen3-MoE implements (source of `QWEN3_MOE_MESH_AXES` and `MODEL_SUPPORTED_MESH_AXES`)."""
    return frozenset({"data", "fsdp", "tensor", "expert"})

  def uses_moe_executor(self) -> bool:
    """Qwen3-MoE runs routed experts through `m3/core/moe.py` (`MODEL_MOE_EXECUTOR_SUPPORT`)."""
    return True

  def supports_routed_bias_update(self) -> bool:
    """Qwen3-MoE does not implement `routed_bias_update_rate > 0` yet."""
    return False

  def default_moe_kernel(self) -> MoEKernel:
    return "gmm_v2"

  def num_routed_experts(self) -> int:
    return self.num_experts

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    """Returns dims that must divide evenly by the `tensor` and `expert` mesh axis sizes."""
    return {
        "tensor": {"num_attention_heads": self.num_attention_heads, "num_key_value_heads": self.num_key_value_heads},
        "expert": {"num_experts": self.num_experts},
    }

  MODEL_CONSTRUCTOR: ClassVar[str] = "qwen3_moe.modeling_qwen3_moe:create_qwen3_moe_model"
  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {
      "decoder_block": "qwen3_moe",
      "mlp_activations": ["silu", "linear"],
      "enable_dropout": False,
  }
  PYCONFIG_KEYS: ClassVar[dict[str, str]] = {
      "base_emb_dim": "hidden_size",
      # Every layer is MoE, so the model YAMLs set `base_mlp_dim` to the per-expert dimension too.
      "base_mlp_dim": "moe_intermediate_size",
      "base_moe_mlp_dim": "moe_intermediate_size",
      "base_num_decoder_layers": "num_hidden_layers",
      "base_num_query_heads": "num_attention_heads",
      "base_num_kv_heads": "num_key_value_heads",
      "head_dim": "head_dim",
      "vocab_size": "vocab_size",
      "normalization_layer_epsilon": "rms_norm_eps",
      "rope_max_timescale": "rope_theta",
      "rope_min_timescale": "rope_min_timescale",
      "use_qk_norm": "use_qk_norm",
      "logits_via_embedding": "tie_word_embeddings",
      "num_experts": "num_experts",
      "num_experts_per_tok": "num_experts_per_tok",
      "norm_topk_prob": "norm_topk_prob",
      "load_balance_loss_weight": "router_aux_loss_coef",
      "logits_dot_in_fp32": "logits_dot_in_fp32",
      "cast_logits_to_fp32": "cast_logits_to_fp32",
  }

  @classmethod
  def qwen3_30b_a3b(cls) -> "Qwen3MoeConfig":
    """Returns the `qwen3-30b-a3b` architecture configuration."""
    return cls(
        model_name="qwen3-30b-a3b",
        hidden_size=2048,
        moe_intermediate_size=768,
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        rope_theta=10_000_000.0,
        num_experts=128,
    )

  @classmethod
  def qwen3_30b_a3b_base(cls) -> "Qwen3MoeConfig":
    """Returns the `qwen3-30b-a3b-base` architecture configuration (differs from `qwen3-30b-a3b` only in RoPE)."""
    return cls(
        model_name="qwen3-30b-a3b-base",
        hidden_size=2048,
        moe_intermediate_size=768,
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        rope_theta=1_000_000.0,
        num_experts=128,
    )

  @classmethod
  def qwen3_235b_a22b(cls) -> "Qwen3MoeConfig":
    """Returns the `qwen3-235b-a22b` architecture configuration."""
    return cls(
        model_name="qwen3-235b-a22b",
        hidden_size=4096,
        moe_intermediate_size=1536,
        num_hidden_layers=94,
        num_attention_heads=64,
        num_key_value_heads=4,
        rope_theta=5_000_000.0,
        num_experts=128,
        router_aux_loss_coef=0.001,
    )

  @classmethod
  def qwen3_480b_a35b(cls) -> "Qwen3MoeConfig":
    """Returns the `qwen3-480b-a35b` architecture configuration."""
    return cls(
        model_name="qwen3-480b-a35b",
        hidden_size=6144,
        moe_intermediate_size=2560,
        num_hidden_layers=62,
        num_attention_heads=96,
        num_key_value_heads=8,
        rope_theta=10_000_000.0,
        num_experts=160,
    )
