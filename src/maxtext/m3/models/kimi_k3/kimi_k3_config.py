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

"""Model Garden config for the Kimi-K3 model family (hybrid KDA/MLA, Latent MoE with SiTU, AttnRes)."""

from typing import Any, ClassVar, Literal

from maxtext.m3.models.model_config import ModelConfig
from pydantic import Field, model_validator

# 0-indexed full (MLA) attention layers for the released 93-layer Kimi-K3 architecture:
# 23 cycles of [3 KDA + 1 MLA] plus final layer 92 MLA.
_KIMI_K3_93L_FULL_ATTN_LAYERS: tuple[int, ...] = (
    3,
    7,
    11,
    15,
    19,
    23,
    27,
    31,
    35,
    39,
    43,
    47,
    51,
    55,
    59,
    63,
    67,
    71,
    75,
    79,
    83,
    87,
    91,
    92,
)


class KimiK3Config(ModelConfig):
  """Frozen architecture configuration for the Kimi-K3 model family."""

  model_type: str = Field("kimi_linear", description="HuggingFace model_type identifier.")
  vocab_size: int = Field(163840, gt=0, description="Vocabulary size.")
  hidden_size: int = Field(7168, gt=0, description="Model hidden / embedding dimension.")
  intermediate_size: int = Field(33792, gt=0, description="Feed-forward dimension of the dense (layer 0) MLP.")
  moe_intermediate_size: int = Field(3072, gt=0, description="Per-expert feed-forward dimension.")
  routed_expert_hidden_size: int = Field(3584, gt=0, description="Latent hidden dimension for routed MoE experts.")
  num_hidden_layers: int = Field(93, gt=0, description="Number of transformer decoder layers.")
  first_k_dense_replace: int = Field(1, ge=0, description="Number of leading dense-MLP layers before Latent MoE.")
  rms_norm_eps: float = Field(1e-5, gt=0.0, description="RMSNorm epsilon (MLA q/kv low-rank norms use 1e-6).")
  tie_word_embeddings: bool = Field(False, description="Whether input and output embeddings are tied.")

  # Hybrid attention schedule & Attention Residuals (AttnRes).
  inhomogeneous_layer_cycle_interval: int = Field(4, gt=0, description="Number of layers per repeating KDA/MLA cycle.")
  full_attn_layers: tuple[int, ...] = Field(
      _KIMI_K3_93L_FULL_ATTN_LAYERS,
      description="0-indexed decoder layers using full (NoPE MLA) attention; all others use KDA linear attention.",
  )
  attn_res_block_size: int = Field(12, gt=0, description="Layer interval between AttnRes block commits.")

  # Multi-head latent attention (NoPE MLA with per-head output gate).
  num_attention_heads: int = Field(96, gt=0, description="Number of query heads (shared by MLA and KDA).")
  num_key_value_heads: int = Field(96, gt=0, description="Number of KV heads (equal to num_attention_heads).")
  head_dim: int = Field(128, gt=0, description="Per-head dimension for KDA linear attention.")
  q_lora_rank: int = Field(1536, ge=0, description="MLA query low-rank latent dimension.")
  kv_lora_rank: int = Field(512, gt=0, description="MLA key/value low-rank latent dimension.")
  qk_nope_head_dim: int = Field(128, gt=0, description="MLA per-head query/key NoPE dimension.")
  qk_rope_head_dim: int = Field(64, gt=0, description="MLA per-head query/key unrotated PE slice dimension.")
  v_head_dim: int = Field(128, gt=0, description="MLA per-head value dimension.")
  float32_logits: bool = Field(True, description="Compute MLA attention softmax logits in float32.")

  # Kimi Delta Attention (KDA) linear attention parameters.
  short_conv_kernel_size: int = Field(4, gt=0, description="Depthwise causal 1D convolution kernel size for KDA.")
  kda_gate_lower_bound: float | None = Field(
      -5.0,
      lt=0.0,
      description="KDA bounded-sigmoid decay lower bound (negative), or None for the softplus gate.",
  )
  kda_chunk_size: int = Field(64, gt=0, description="Chunk size for the chunked WY KDA recurrence.")
  # Runtime kernel selection (no effect on parameters or checkpoints).
  # TODO(m3): move to a TrainingConfig kernel/numerics section once one exists.
  kda_compute_dtype: Literal["float32", "bfloat16"] = Field(
      "float32", description="Precision of q/k/v entering the KDA core (decay/cumsum/state are always float32)."
  )
  kda_kernel: Literal["jax", "tokamax"] = Field("jax", description="KDA chunked core backend ('jax' or 'tokamax').")
  kda_tokamax_implementation: Literal["auto", "mosaic", "xla_chunked", "xla"] = Field(
      "auto", description="Backend selector when kda_kernel='tokamax'."
  )
  kda_tokamax_remat_safe: bool = Field(
      True, description="Disable tokamax KDA's effectful checkify beta check so jax.checkpoint can rematerialize it."
  )
  kda_max_num_segments: int = Field(
      0, ge=0, description="Static upper bound on packed documents per row for tokamax KDA (0 disables varlen)."
  )

  # Latent MoE: sigmoid routing with float32 gate logits, aux-loss-free bias, and shared experts.
  n_routed_experts: int = Field(896, gt=0, description="Number of routed experts.")
  num_experts_per_tok: int = Field(16, gt=0, description="Number of routed experts selected per token.")
  n_shared_experts: int = Field(2, ge=0, description="Number of shared (always active) experts.")
  routed_scaling_factor: float = Field(1.0, gt=0.0, description="Scale applied to routed expert weights.")
  scoring_func: str = Field("sigmoid", description="Router score function.")
  float32_gate_logits: bool = Field(True, description="Compute router gate matmul and scores in float32.")
  router_aux_loss_coef: float = Field(0.0, ge=0.0, description="Load-balancing auxiliary loss weight.")

  # Context / RoPE metadata (Kimi-K3 MLA is NoPE; retained for YAML/pyconfig parity).
  max_position_embeddings: int = Field(1048576, gt=0, description="Maximum sequence length.")
  original_max_position_embeddings: int = Field(1048576, gt=0, description="Pre-extension context length.")
  rope_theta: float = Field(500000.0, gt=0.0, description="RoPE base period (unused by NoPE MLA).")

  # Runtime output-head numerics (no effect on parameters or checkpoints).
  logits_dot_in_fp32: bool = Field(False, description="Compute output vocabulary projection dot in float32.")
  cast_logits_to_fp32: bool = Field(True, description="Cast output logits to float32.")

  @property
  def shared_intermediate_size(self) -> int:
    """Combined intermediate width of the shared experts (`moe_intermediate_size * n_shared_experts`)."""
    return self.moe_intermediate_size * self.n_shared_experts

  @property
  def qk_head_dim(self) -> int:
    """Total MLA query/key head dimension (`qk_nope_head_dim + qk_rope_head_dim`)."""
    return self.qk_nope_head_dim + self.qk_rope_head_dim

  @model_validator(mode="after")
  def _validate_geometry(self) -> "KimiK3Config":
    """Validates Kimi-K3 attention heads, layer indices, dense prefix, and Latent MoE invariants."""
    if self.num_key_value_heads != self.num_attention_heads:
      raise ValueError(
          f"num_key_value_heads ({self.num_key_value_heads}) must equal "
          f"num_attention_heads ({self.num_attention_heads}) for Kimi-K3."
      )
    if self.first_k_dense_replace > self.num_hidden_layers:
      raise ValueError(
          f"first_k_dense_replace ({self.first_k_dense_replace}) must not exceed "
          f"num_hidden_layers ({self.num_hidden_layers})."
      )
    if self.num_experts_per_tok > self.n_routed_experts:
      raise ValueError(
          f"num_experts_per_tok ({self.num_experts_per_tok}) must not exceed n_routed_experts ({self.n_routed_experts})."
      )
    if self.scoring_func != "sigmoid":
      raise ValueError(f"Kimi-K3 requires scoring_func='sigmoid'; got {self.scoring_func!r}.")
    bad_layers = [idx for idx in self.full_attn_layers if not 0 <= idx < self.num_hidden_layers]
    if bad_layers:
      raise ValueError(
          f"full_attn_layers contains out-of-range indices {bad_layers} for num_hidden_layers={self.num_hidden_layers}."
      )
    if self.kda_kernel == "tokamax" and self.kda_gate_lower_bound is None:
      raise ValueError("kda_kernel='tokamax' requires kda_gate_lower_bound to be set.")
    return self

  def supported_mesh_axes(self) -> frozenset[str]:
    """Mesh axes Kimi-K3 implements (source of `KIMI_K3_MESH_AXES` and `MODEL_SUPPORTED_MESH_AXES`)."""
    return frozenset({"data", "fsdp", "tensor", "expert"})

  def uses_moe_executor(self) -> bool:
    return True

  def supports_float32_gate_logits(self) -> bool:
    return True

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    """Returns dims that must divide evenly by the `tensor` and `expert` mesh axis sizes."""
    return {
        "tensor": {"num_attention_heads": self.num_attention_heads},
        "expert": {"n_routed_experts": self.n_routed_experts},
    }

  MODEL_CONSTRUCTOR: ClassVar[str] = "kimi_k3.modeling_kimi_k3:create_kimi_k3_model"
  FLOPS_CALCULATOR: ClassVar[str] = "kimi_k3.kimi_k3_flops:calculate_kimi_k3_tflops_per_device"

  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {
      "decoder_block": "kimi_linear",
      "attention_type": "mla",
      "mlp_activations": ["situ_gate", "situ_linear"],
      "routed_bias": True,
      "rope_type": "yarn",
      "packing": False,
      "enable_dropout": False,
      "tokenizer_type": "huggingface",
      "tokenizer_trust_remote_code": True,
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
      "q_lora_rank": "q_lora_rank",
      "kv_lora_rank": "kv_lora_rank",
      "qk_nope_head_dim": "qk_nope_head_dim",
      "qk_rope_head_dim": "qk_rope_head_dim",
      "v_head_dim": "v_head_dim",
      "float32_logits": "float32_logits",
      "short_conv_kernel_size": "short_conv_kernel_size",
      "kda_gate_lower_bound": "kda_gate_lower_bound",
      "kda_chunk_size": "kda_chunk_size",
      "kda_compute_dtype": "kda_compute_dtype",
      "kda_kernel": "kda_kernel",
      "kda_tokamax_implementation": "kda_tokamax_implementation",
      "kda_tokamax_remat_safe": "kda_tokamax_remat_safe",
      "kda_max_num_segments": "kda_max_num_segments",
      "inhomogeneous_layer_cycle_interval": "inhomogeneous_layer_cycle_interval",
      "full_attn_layers": "full_attn_layers",
      "attn_res_block_size": "attn_res_block_size",
      "first_num_dense_layers": "first_k_dense_replace",
      "base_mlp_dim": "intermediate_size",
      "shared_intermediate_size": "shared_intermediate_size",
      "base_moe_mlp_dim": "moe_intermediate_size",
      "moe_intermediate_size": "moe_intermediate_size",
      "routed_expert_hidden_size": "routed_expert_hidden_size",
      "num_experts": "n_routed_experts",
      "num_experts_per_tok": "num_experts_per_tok",
      "shared_experts": "n_shared_experts",
      "num_shared_experts": "n_shared_experts",
      "routed_scaling_factor": "routed_scaling_factor",
      "routed_score_func": "scoring_func",
      "moe_expert_input_dim": "routed_expert_hidden_size",
      "moe_router_input_dim": "hidden_size",
      "float32_gate_logits": "float32_gate_logits",
      "load_balance_loss_weight": "router_aux_loss_coef",
      "max_position_embeddings": "max_position_embeddings",
      "original_max_position_embeddings": "original_max_position_embeddings",
      "rope_max_timescale": "rope_theta",
      "logits_dot_in_fp32": "logits_dot_in_fp32",
      "cast_logits_to_fp32": "cast_logits_to_fp32",
  }

  @classmethod
  def kimi_k3(cls) -> "KimiK3Config":
    """Returns the full 93-layer `kimi-k3` architecture configuration."""
    return cls(model_name="kimi-k3")
