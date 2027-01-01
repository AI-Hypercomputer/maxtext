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

"""Model Garden config for the DeepSeek-V3 model family (MLA attention, sigmoid-routed MoE with shared experts)."""

from typing import Any, ClassVar

from maxtext.m3.configs.moe_config import MoEKernel
from maxtext.m3.models.model_config import ModelConfig
from pydantic import Field, model_validator


class DeepseekV3Config(ModelConfig):
  """Frozen architecture configuration for the DeepSeek-V3 model family."""

  model_type: str = Field("deepseek_v3", description="HuggingFace model_type identifier.")
  vocab_size: int = Field(129280, gt=0, description="Vocabulary size.")
  hidden_size: int = Field(..., gt=0, description="Model hidden / embedding dimension.")
  intermediate_size: int = Field(..., gt=0, description="Feed-forward dimension of the dense (non-MoE) layers.")
  moe_intermediate_size: int = Field(..., gt=0, description="Per-expert feed-forward dimension.")
  num_hidden_layers: int = Field(..., gt=0, description="Number of transformer decoder layers.")
  first_k_dense_replace: int = Field(3, ge=0, description="Number of leading dense layers before the MoE layers.")
  rms_norm_eps: float = Field(1e-6, gt=0.0, description="RMSNorm epsilon.")
  tie_word_embeddings: bool = Field(False, description="Whether input and output embeddings are tied.")

  # Multi-head latent attention (MLA).
  num_attention_heads: int = Field(..., gt=0, description="Number of attention heads.")
  num_key_value_heads: int = Field(..., gt=0, description="Number of KV heads (MLA: equal to num_attention_heads).")
  q_lora_rank: int = Field(..., ge=0, description="Query low-rank latent dimension.")
  kv_lora_rank: int = Field(512, gt=0, description="Key/value low-rank latent dimension.")
  qk_nope_head_dim: int = Field(128, gt=0, description="Per-head query/key dimension without RoPE.")
  qk_rope_head_dim: int = Field(64, gt=0, description="Per-head query/key dimension that carries RoPE.")
  v_head_dim: int = Field(128, gt=0, description="Per-head value dimension.")

  # YaRN RoPE (HuggingFace `rope_theta`, `max_position_embeddings` and `rope_scaling`).
  rope_theta: float = Field(10_000.0, gt=0.0, description="RoPE base period / max timescale.")
  max_position_embeddings: int = Field(163840, gt=0, description="Maximum (extended) sequence length.")
  original_max_position_embeddings: int = Field(4096, gt=0, description="Pre-YaRN training context length.")
  rope_scaling_factor: float = Field(40.0, gt=0.0, description="YaRN context extension factor.")
  beta_fast: float = Field(32.0, gt=0.0, description="YaRN high-frequency boundary (rotations).")
  beta_slow: float = Field(1.0, gt=0.0, description="YaRN low-frequency boundary (rotations).")
  mscale: float = Field(1.0, gt=0.0, description="YaRN attention temperature scale.")
  rope_interleave: bool = Field(True, description="Whether RoPE rotates interleaved (even, odd) pairs.")
  rope_truncate: bool = Field(True, description="Whether YaRN truncates the correction range to whole dimensions.")
  rope_attention_scaling: bool = Field(False, description="Whether YaRN scales the RoPE output by its mscale.")

  # MoE: sigmoid routing with an aux-loss-free balancing bias, optional group-limited routing, and shared experts.
  n_routed_experts: int = Field(..., gt=0, description="Number of routed experts.")
  num_experts_per_tok: int = Field(8, gt=0, description="Experts selected per token.")
  n_shared_experts: int = Field(1, ge=0, description="Number of shared (always active) experts.")
  routed_scaling_factor: float = Field(2.5, gt=0.0, description="Scale applied to the routed experts' output.")
  scoring_func: str = Field("sigmoid", description="Router score function.")
  # The model YAMLs leave group-limited routing off; DeepSeek's reference setting is `n_group=8`, `topk_group=4`.
  n_group: int | None = Field(None, ge=1, description="Number of expert groups for group-limited routing (None: off).")
  topk_group: int | None = Field(None, ge=1, description="Expert groups each token may route to (None: off).")
  # Match HuggingFace DeepseekV3Config (`norm_topk_prob=True`) and `deepseek3-*.yml`.
  norm_topk_prob: bool = Field(True, description="Whether to renormalize the top-k routing weights.")
  router_aux_loss_coef: float = Field(0.0, ge=0.0, description="Load-balancing auxiliary loss weight.")
  # Runtime numerics selection (no effect on parameters or checkpoints), not architecture.
  # TODO(m3): move to a TrainingConfig kernel/numerics section once one exists.
  logits_dot_in_fp32: bool = Field(False, description="Compute output vocabulary projection dot in float32.")
  cast_logits_to_fp32: bool = Field(True, description="Cast output logits to float32.")

  @model_validator(mode="after")
  def _validate_geometry(self) -> "DeepseekV3Config":
    """Validates MLA heads, the dense-layer prefix, top-k bounds, and group-limited routing settings."""
    if self.num_key_value_heads != self.num_attention_heads:
      raise ValueError(
          f"num_key_value_heads ({self.num_key_value_heads}) must equal "
          f"num_attention_heads ({self.num_attention_heads}) for MLA."
      )
    if self.qk_rope_head_dim % 2 != 0:
      raise ValueError(f"qk_rope_head_dim ({self.qk_rope_head_dim}) must be even for RoPE.")
    if self.first_k_dense_replace > self.num_hidden_layers:
      raise ValueError(
          f"first_k_dense_replace ({self.first_k_dense_replace}) must not exceed "
          f"num_hidden_layers ({self.num_hidden_layers})."
      )
    if self.num_experts_per_tok > self.n_routed_experts:
      raise ValueError(
          f"num_experts_per_tok ({self.num_experts_per_tok}) must not exceed n_routed_experts ({self.n_routed_experts})."
      )
    if (self.n_group is None) != (self.topk_group is None):
      raise ValueError(f"Set both n_group and topk_group or neither; got {self.n_group} and {self.topk_group}.")
    if self.n_group is not None and self.topk_group is not None:
      if self.n_routed_experts % self.n_group != 0:
        raise ValueError(f"n_routed_experts ({self.n_routed_experts}) must be divisible by n_group ({self.n_group}).")
      if self.topk_group > self.n_group:
        raise ValueError(f"topk_group ({self.topk_group}) must not exceed n_group ({self.n_group}).")
    return self

  def supported_mesh_axes(self) -> frozenset[str]:
    """Mesh axes DeepSeek-V3 implements (source of `DEEPSEEK_V3_MESH_AXES` and `MODEL_SUPPORTED_MESH_AXES`)."""
    return frozenset({"data", "fsdp", "tensor", "expert"})

  def uses_moe_executor(self) -> bool:
    """DeepSeek-V3 runs routed experts through `m3/core/moe.py` (`MODEL_MOE_EXECUTOR_SUPPORT`)."""
    return True

  def supports_routed_bias_update(self) -> bool:
    """DeepSeek-V3 does not implement `routed_bias_update_rate > 0` yet."""
    return False

  def default_moe_kernel(self) -> MoEKernel:
    return "gmm_v2"

  def num_routed_experts(self) -> int:
    return self.n_routed_experts

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    """Returns dims that must divide evenly by the `tensor` and `expert` mesh axis sizes."""
    return {
        "tensor": {"num_attention_heads": self.num_attention_heads},
        "expert": {"n_routed_experts": self.n_routed_experts},
    }

  MODEL_CONSTRUCTOR: ClassVar[str] = "deepseek_v3.modeling_deepseek_v3:create_deepseek_v3_model"
  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {
      "decoder_block": "deepseek",
      "attention_type": "mla",
      "mlp_activations": ["silu", "linear"],
      "routed_bias": True,
      "rope_type": "yarn",
      "enable_dropout": False,
  }
  PYCONFIG_KEYS: ClassVar[dict[str, str]] = {
      "base_emb_dim": "hidden_size",
      "base_mlp_dim": "intermediate_size",
      "base_moe_mlp_dim": "moe_intermediate_size",
      "base_num_decoder_layers": "num_hidden_layers",
      "base_num_query_heads": "num_attention_heads",
      "base_num_kv_heads": "num_key_value_heads",
      "first_num_dense_layers": "first_k_dense_replace",
      "vocab_size": "vocab_size",
      "normalization_layer_epsilon": "rms_norm_eps",
      "logits_via_embedding": "tie_word_embeddings",
      "q_lora_rank": "q_lora_rank",
      "kv_lora_rank": "kv_lora_rank",
      "qk_nope_head_dim": "qk_nope_head_dim",
      "qk_rope_head_dim": "qk_rope_head_dim",
      "v_head_dim": "v_head_dim",
      "rope_max_timescale": "rope_theta",
      "max_position_embeddings": "max_position_embeddings",
      "original_max_position_embeddings": "original_max_position_embeddings",
      "rope_factor": "rope_scaling_factor",
      "beta_fast": "beta_fast",
      "beta_slow": "beta_slow",
      "mscale": "mscale",
      "rope_interleave": "rope_interleave",
      "rope_truncate": "rope_truncate",
      "rope_attention_scaling": "rope_attention_scaling",
      "num_experts": "n_routed_experts",
      "num_experts_per_tok": "num_experts_per_tok",
      "shared_experts": "n_shared_experts",
      "routed_scaling_factor": "routed_scaling_factor",
      "routed_score_func": "scoring_func",
      "n_routing_groups": "n_group",
      "topk_routing_group": "topk_group",
      "norm_topk_prob": "norm_topk_prob",
      "load_balance_loss_weight": "router_aux_loss_coef",
      "logits_dot_in_fp32": "logits_dot_in_fp32",
      "cast_logits_to_fp32": "cast_logits_to_fp32",
  }

  @classmethod
  def _extract_pyconfig_kwargs(cls, config: Any) -> dict[str, Any]:
    """Reads `PYCONFIG_KEYS`, clamping `first_k_dense_replace` on shrunk legacy pyconfigs."""
    kwargs = super()._extract_pyconfig_kwargs(config)
    n_layers = kwargs.get("num_hidden_layers")
    n_dense = kwargs.get("first_k_dense_replace", cls.model_fields["first_k_dense_replace"].default)
    if n_layers is not None and n_dense is not None and n_dense > n_layers:
      kwargs["first_k_dense_replace"] = n_layers
    return kwargs

  @classmethod
  def deepseek3_671b(cls) -> "DeepseekV3Config":
    """Returns the `deepseek3-671b` architecture configuration."""
    return cls(
        model_name="deepseek3-671b",
        hidden_size=7168,
        intermediate_size=18432,
        moe_intermediate_size=2048,
        num_hidden_layers=61,
        num_attention_heads=128,
        num_key_value_heads=128,
        q_lora_rank=1536,
        n_routed_experts=256,
    )

  @classmethod
  def deepseek3_tiny(cls) -> "DeepseekV3Config":
    """Returns `deepseek3-tiny`: the 671B layout with small widths and 16 experts, for tests."""
    return cls(
        model_name="deepseek3-tiny",
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=64,
        num_hidden_layers=61,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=32,
        kv_lora_rank=16,
        n_routed_experts=16,
    )
