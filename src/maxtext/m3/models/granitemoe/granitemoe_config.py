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

"""Model Garden config for the GraniteMoE model family."""

from collections.abc import Mapping
import json
import os
import types
from typing import Any, ClassVar, Literal

from maxtext.configs.components import DType
from maxtext.m3.configs.moe_config import MoEKernel
from maxtext.m3.models.model_config import coerce_dtype
from maxtext.m3.models.model_config import ModelConfig
from pydantic import Field, model_validator


def _normalize_dtype_attr(value: Any) -> Any:
  """Strips a leading `'torch.'` prefix from `torch.dtype`-like objects for `coerce_dtype`."""
  if value is None or isinstance(value, (DType, str)):
    return value
  text = str(value)
  if text.startswith("torch."):
    return text.removeprefix("torch.")
  return value


class _DtypeNormalizedConfig:
  """Lightweight proxy normalizing `torch.dtype` values on `dtype` / `weight_dtype`."""

  def __init__(self, wrapped: Any, dtype: Any, weight_dtype: Any):
    self._wrapped = wrapped
    self.dtype = dtype
    self.weight_dtype = weight_dtype

  def __getattr__(self, name: str) -> Any:
    return getattr(self._wrapped, name)


class GraniteMoeModelConfig(ModelConfig):
  """Frozen HuggingFace-native architecture configuration for GraniteMoE."""

  model_type: str = Field("granitemoe", description="HuggingFace model_type identifier.")
  vocab_size: int = Field(49155, gt=0, description="Vocabulary size.")
  hidden_size: int = Field(..., gt=0, description="Model hidden / embedding dimension.")
  intermediate_size: int = Field(..., gt=0, description="Per-expert SwiGLU intermediate dimension.")
  num_hidden_layers: int = Field(..., gt=0, description="Number of transformer decoder layers.")
  num_attention_heads: int = Field(..., gt=0, description="Number of attention query heads.")
  num_key_value_heads: int = Field(..., gt=0, description="Number of grouped-query KV heads.")
  num_local_experts: int = Field(..., gt=0, description="Number of routed MoE experts per layer.")
  num_experts_per_tok: int = Field(..., gt=0, description="Active top-k experts per token.")
  rms_norm_eps: float = Field(1e-6, gt=0.0, description="RMSNorm epsilon.")
  rope_theta: float = Field(10000.0, gt=0.0, description="RoPE base period / max timescale.")
  attention_bias: bool = Field(False, description="Include bias terms in Q/K/V/O projections.")
  attention_dropout: float = Field(0.0, ge=0.0, lt=1.0, description="Attention dropout probability.")
  hidden_act: Literal["silu"] = Field("silu", description="Expert MLP activation function.")
  tie_word_embeddings: bool = Field(True, description="Whether input and output embeddings are tied.")
  embedding_multiplier: float = Field(12.0, description="Scaling factor applied to input embeddings.")
  attention_multiplier: float = Field(0.015625, gt=0.0, description="Attention logit scaling factor.")
  residual_multiplier: float = Field(0.22, description="Residual branch scaling multiplier.")
  logits_scaling: float = Field(6.0, description="Output logits divisor (must be non-zero).")
  router_aux_loss_coef: float = Field(
      0.0, ge=0.0, description="MoE load-balance loss weight folded into `aux_loss` (scaled by `aux_loss_weight`)."
  )
  param_scan_axis: int = Field(0, ge=0, description="Scanned-layer stacking axis (m3-native checkpoints use 0).")

  @model_validator(mode="after")
  def _validate_granitemoe_invariants(self) -> "GraniteMoeModelConfig":
    """Validates GraniteMoE head divisibility, MoE expert bounds, and non-zero logit scaling."""
    if self.hidden_size % self.num_attention_heads != 0:
      raise ValueError(
          f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})."
      )
    head_dim = self.hidden_size // self.num_attention_heads
    if head_dim % 2 != 0:
      raise ValueError(f"head_dim ({head_dim}) must be even for RoPE.")
    if self.num_attention_heads % self.num_key_value_heads != 0:
      raise ValueError(
          f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
          f"num_key_value_heads ({self.num_key_value_heads})."
      )
    if not 1 <= self.num_experts_per_tok <= self.num_local_experts:
      raise ValueError(f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.num_local_experts}].")
    if self.logits_scaling == 0.0:
      raise ValueError("logits_scaling must be non-zero.")
    return self

  @property
  def head_dim(self) -> int:
    return self.hidden_size // self.num_attention_heads

  def supported_mesh_axes(self) -> frozenset[str]:
    """Mesh axes GraniteMoE implements (`MODEL_SUPPORTED_MESH_AXES`)."""
    return frozenset({"data", "fsdp", "tensor", "expert"})

  def uses_moe_executor(self) -> bool:
    """GraniteMoE runs routed experts through `m3/core/moe.py` (`MODEL_MOE_EXECUTOR_SUPPORT`)."""
    return True

  def default_moe_kernel(self) -> MoEKernel:
    return "ragged_dot"

  def num_routed_experts(self) -> int:
    return self.num_local_experts

  def supports_sharded_ragged_dot(self) -> bool:
    """GraniteMoE runs sharded `ragged_dot` inside its own `shard_map` (`MODEL_SHARDED_RAGGED_DOT_SUPPORT`)."""
    return True

  def supports_routed_bias_update(self) -> bool:
    """GraniteMoE does not implement `routed_bias_update_rate > 0` yet."""
    return False

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    """Returns dims that must divide evenly by the `tensor` and `expert` mesh axis sizes."""
    return {
        "tensor": {"num_attention_heads": self.num_attention_heads, "num_key_value_heads": self.num_key_value_heads},
        "expert": {"num_local_experts": self.num_local_experts},
    }

  MODEL_CONSTRUCTOR: ClassVar[str] = ":create_granitemoe_model"
  FLOPS_CALCULATOR: ClassVar[str] = ":calculate_granitemoe_tflops_per_device"
  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {
      "use_m3_model": True,
      "mlp_activations": ["silu", "linear"],
      "enable_dropout": False,
      "tokenizer_type": "huggingface",
  }
  PYCONFIG_KEYS: ClassVar[dict[str, str]] = {
      "model_name": "model_name",
      "param_scan_axis": "param_scan_axis",
      "base_emb_dim": "hidden_size",
      "base_num_query_heads": "num_attention_heads",
      "base_num_kv_heads": "num_key_value_heads",
      "base_mlp_dim": "intermediate_size",
      "base_moe_mlp_dim": "intermediate_size",
      "base_num_decoder_layers": "num_hidden_layers",
      "head_dim": "head_dim",  # Derived (`hidden_size // num_attention_heads`).
      "num_experts": "num_local_experts",
      "num_experts_per_tok": "num_experts_per_tok",
      "vocab_size": "vocab_size",
      "normalization_layer_epsilon": "rms_norm_eps",
      "rope_max_timescale": "rope_theta",
      "logits_via_embedding": "tie_word_embeddings",
      "load_balance_loss_weight": "router_aux_loss_coef",
  }

  @classmethod
  def _extract_pyconfig_kwargs(cls, config: Any) -> dict[str, Any]:
    """Reads `PYCONFIG_KEYS` and GraniteMoE-only fields from a legacy pyconfig or mapping."""
    if isinstance(config, Mapping):
      config = types.SimpleNamespace(**config)
    if hasattr(config, "use_m3_model") and not config.use_m3_model:
      raise ValueError("GraniteMoe requires use_m3_model=True.")
    raw_dtype = getattr(config, "dtype", None)
    if raw_dtype is None:
      raw_dtype = getattr(config, "torch_dtype", None)
    raw_weight_dtype = getattr(config, "weight_dtype", None)
    norm_dtype = _normalize_dtype_attr(raw_dtype)
    norm_weight_dtype = _normalize_dtype_attr(raw_weight_dtype)
    parent_cfg = (
        _DtypeNormalizedConfig(config, norm_dtype, norm_weight_dtype)
        if (norm_dtype is not getattr(config, "dtype", None) or norm_weight_dtype is not raw_weight_dtype)
        else config
    )
    kwargs = super()._extract_pyconfig_kwargs(parent_cfg)
    # `PYCONFIG_KEYS` maps `base_moe_mlp_dim` after `base_mlp_dim`; restore `base_mlp_dim` when `base_moe_mlp_dim` is -1.
    if kwargs.get("intermediate_size") == -1:
      mlp_val = getattr(config, "mlp_dim", None)
      if mlp_val is None:
        mlp_val = getattr(config, "base_mlp_dim", None)
      if mlp_val is not None and mlp_val > 0:
        kwargs["intermediate_size"] = mlp_val
    # Accept GraniteMoE-only and HF-native field names when given a legacy pyconfig, HF PreTrainedConfig, or dict.
    for field in cls.model_fields:
      if hasattr(config, field):
        val = getattr(config, field)
        if val is not None:
          if cls.model_fields[field].annotation is DType:
            val = coerce_dtype(_normalize_dtype_attr(val))
          kwargs[field] = val
    return kwargs

  @classmethod
  def from_hf_config_json(
      cls,
      path_or_dict: str | os.PathLike[str] | Mapping[str, Any],
      **overrides: Any,
  ) -> "GraniteMoeModelConfig":
    """Loads `GraniteMoeModelConfig` from an HF `config.json` file, directory, or parsed dict."""
    if isinstance(path_or_dict, Mapping):
      raw = dict(path_or_dict)
    else:
      cfg_path = os.fspath(path_or_dict)
      if os.path.isdir(cfg_path):
        cfg_path = os.path.join(cfg_path, "config.json")
      with open(cfg_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    filtered = {k: v for k, v in raw.items() if k in cls.model_fields and v is not None}
    filtered.update(overrides)
    return cls(**filtered)

  @classmethod
  def granite_3_0_1b_a400m(cls) -> "GraniteMoeModelConfig":
    """Returns the `granite-3.0-1b-a400m` architecture configuration."""
    return cls(
        model_name="granite-3.0-1b-a400m",
        hidden_size=1024,
        intermediate_size=512,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_local_experts=32,
        num_experts_per_tok=8,
    )
