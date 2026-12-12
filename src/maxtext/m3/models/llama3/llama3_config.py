# Copyright 2026 Google LLC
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

"""Model Garden config for the LLaMA 3 dense model family."""

from typing import Any, ClassVar

from maxtext.m3.models.model_config import ModelConfig
from pydantic import Field, model_validator


class Llama3Config(ModelConfig):
  """Frozen architecture configuration for the LLaMA 3.1 / 3.3 dense model family.

  `modeling_llama3.py` selects the LLaMA 3.1 RoPE frequency scaling from `model_name` (`llama3.1*`).
  TODO(m3): add a `rope_scaling` field once the modeling reads `Llama3Config` directly.
  """

  model_type: str = Field("llama", description="HuggingFace model_type identifier.")
  vocab_size: int = Field(128256, gt=0, description="Vocabulary size.")
  hidden_size: int = Field(..., gt=0, description="Model hidden / embedding dimension.")
  intermediate_size: int = Field(..., gt=0, description="Feed-forward intermediate dimension.")
  num_hidden_layers: int = Field(..., gt=0, description="Number of transformer decoder layers.")
  num_attention_heads: int = Field(..., gt=0, description="Number of attention query heads.")
  num_key_value_heads: int = Field(8, gt=0, description="Number of grouped-query KV heads.")
  head_dim: int = Field(128, gt=0, description="Per-head attention dimension.")
  rms_norm_eps: float = Field(1e-5, gt=0.0, description="RMSNorm epsilon.")
  rope_theta: float = Field(500_000.0, gt=0.0, description="RoPE base period / max timescale.")
  tie_word_embeddings: bool = Field(False, description="Whether input and output embeddings are tied.")
  # Runtime numerics selection (no effect on parameters or checkpoints), not architecture.
  # TODO(m3): move to a TrainingConfig kernel/numerics section once one exists.
  logits_dot_in_fp32: bool = Field(False, description="Compute output vocabulary projection dot in float32.")
  cast_logits_to_fp32: bool = Field(True, description="Cast output logits to float32.")

  @model_validator(mode="after")
  def _validate_attention_geometry(self) -> "Llama3Config":
    """Validates attention head divisibility and even RoPE `head_dim`."""
    if self.num_attention_heads % self.num_key_value_heads != 0:
      raise ValueError(
          f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
          f"num_key_value_heads ({self.num_key_value_heads})."
      )
    if self.head_dim % 2 != 0:
      raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE.")
    return self

  # `supported_mesh_axes()` keeps the `ModelConfig` default (every axis but `stage`), which
  # `MODEL_SUPPORTED_MESH_AXES` takes for every LLaMA 3 model.

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    """Returns dims that must divide evenly by the `tensor` mesh axis size."""
    return {
        "tensor": {"num_attention_heads": self.num_attention_heads, "num_key_value_heads": self.num_key_value_heads},
    }

  MODEL_CONSTRUCTOR: ClassVar[str] = "llama3.modeling_llama3:create_llama3_model"
  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {
      "decoder_block": "llama2",
      "mlp_activations": ["silu", "linear"],
      "enable_dropout": False,
  }
  PYCONFIG_KEYS: ClassVar[dict[str, str]] = {
      "base_emb_dim": "hidden_size",
      "base_mlp_dim": "intermediate_size",
      "base_num_decoder_layers": "num_hidden_layers",
      "base_num_query_heads": "num_attention_heads",
      "base_num_kv_heads": "num_key_value_heads",
      "head_dim": "head_dim",
      "vocab_size": "vocab_size",
      "normalization_layer_epsilon": "rms_norm_eps",
      "rope_max_timescale": "rope_theta",
      "logits_via_embedding": "tie_word_embeddings",
      "logits_dot_in_fp32": "logits_dot_in_fp32",
      "cast_logits_to_fp32": "cast_logits_to_fp32",
  }

  @classmethod
  def llama3_1_8b(cls) -> "Llama3Config":
    """Returns the `llama3.1-8b` architecture configuration."""
    return cls(
        model_name="llama3.1-8b",
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=32,
        num_attention_heads=32,
    )

  @classmethod
  def llama3_1_70b(cls) -> "Llama3Config":
    """Returns the `llama3.1-70b` architecture configuration."""
    return cls(
        model_name="llama3.1-70b",
        hidden_size=8192,
        intermediate_size=28672,
        num_hidden_layers=80,
        num_attention_heads=64,
    )

  @classmethod
  def llama3_1_405b(cls) -> "Llama3Config":
    """Returns the `llama3.1-405b` architecture configuration."""
    return cls(
        model_name="llama3.1-405b",
        hidden_size=16384,
        intermediate_size=53248,
        num_hidden_layers=126,
        num_attention_heads=128,
    )

  @classmethod
  def llama3_3_70b(cls) -> "Llama3Config":
    """Returns the `llama3.3-70b` architecture configuration."""
    return cls(
        model_name="llama3.3-70b",
        hidden_size=8192,
        intermediate_size=28672,
        num_hidden_layers=80,
        num_attention_heads=64,
    )
