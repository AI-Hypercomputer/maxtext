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

"""Model Garden config for the Amazon Ergo MoE model family."""

from collections.abc import Mapping
import enum
import math
import types
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from maxtext.configs.components import DType
from maxtext.m3.models.model_config import ModelConfig
from pydantic import Field, field_validator, model_validator

if TYPE_CHECKING:
  from maxtext.m3.configs.training_config import TrainingConfig
  from maxtext.m3.models.ergo.modeling_ergo import ErgoConfig


_DEFAULT_MOE_INTERMEDIATE_SIZE = 4096


def _require_int(value: Any, name: str) -> int:
  """Converts `value` to `int`, rejecting booleans, floats, and non-integer types."""
  if isinstance(value, (bool, float)) or not isinstance(value, (int, str)):
    raise ValueError(f"{name} must be an integer; got {value!r}.")
  return int(value)


class ErgoModelConfig(ModelConfig):
  """Frozen architecture configuration for Amazon Ergo (`ergo-1.1t`, `ergo-mini`)."""

  model_type: str = Field("ergo", description="HuggingFace model_type identifier.")
  model_name: str = Field("ergo-1.1t", description="Registered preset name.")
  vocab_size: int = Field(262144, gt=0, description="Vocabulary size.")
  hidden_size: int = Field(8192, gt=0, description="Hidden / embedding dimension.")
  num_hidden_layers: int = Field(64, gt=0, description="Total number of decoder layers.")
  num_attention_heads: int = Field(64, gt=0, description="Number of attention query heads.")
  num_key_value_heads: int = Field(8, gt=0, description="Number of grouped-query KV heads.")
  head_dim: int = Field(128, gt=0, description="Per-head attention dimension.")
  first_dense_intermediate_size: int = Field(32768, gt=0, description="Dense MLP intermediate width.")
  num_dense_blocks: int = Field(1, ge=0, description="Leading dense layer count.")
  moe_intermediate_size: int = Field(4096, gt=0, description="Routed expert intermediate width.")
  shared_experts: int = Field(2, description="Number of shared experts (must be >= 1).")
  num_experts: int = Field(256, gt=0, description="Total number of routed experts.")
  num_experts_per_tok: int = Field(8, gt=0, description="Top-k experts selected per token.")
  moe_routed_scaling_factor: float = Field(math.sqrt(8), gt=0.0, description="MoE routing score multiplier.")
  sliding_window: int = Field(512, gt=0, description="Local sliding attention window size.")
  global_attention_every_n_layers: int = Field(4, gt=0, description="Global attention cadence across layers.")
  global_attention_scale: float | None = Field(None, gt=0.0, description="Optional global attention scale override.")
  max_position_embeddings: int = Field(1048576, gt=0, description="Maximum sequence position for RoPE.")
  rms_norm_eps: float = Field(1e-12, gt=0.0, description="RMSNorm epsilon.")
  rope_theta: float = Field(1_000_000.0, gt=0.0, description="RoPE base period.")
  initializer_range: float = Field(0.02, gt=0.0, description="Normal initializer standard deviation.")
  tie_word_embeddings: bool = Field(False, description="Whether input/output embeddings are tied.")
  router_aux_loss_coef: float = Field(0.0, ge=0.0, description="MoE load-balancing auxiliary loss weight.")
  float32_logits: bool = Field(True, description="Cast attention QK logits to float32 before softmax.")
  compute_dtype: DType = Field(DType.BFLOAT16, description="Compute activation dtype.")
  param_dtype: DType = Field(DType.BFLOAT16, description="Parameter storage dtype.")
  param_scan_axis: Literal[0] = Field(0, description="Scanned super-block stacking axis (m3 native axis 0).")

  @property
  def shared_intermediate_size(self) -> int:
    """Total shared-expert intermediate width (`shared_experts * moe_intermediate_size`)."""
    return self.shared_experts * self.moe_intermediate_size

  @field_validator("shared_experts")
  @classmethod
  def _validate_shared_experts(cls, value: int) -> int:
    """Enforces at least one shared expert on Ergo MoE blocks."""
    if value < 1:
      raise ValueError(f"Ergo requires shared_experts >= 1; got {value}.")
    return value

  @model_validator(mode="before")
  @classmethod
  def _translate_shared_intermediate_size(cls, data: Any) -> Any:
    """Translates optional `shared_intermediate_size` inputs into `shared_experts`."""
    if not isinstance(data, Mapping) or "shared_intermediate_size" not in data:
      return data
    out = dict(data)
    raw_shared_inter = out.pop("shared_intermediate_size")
    if raw_shared_inter is None:
      return out
    shared_inter = _require_int(raw_shared_inter, "shared_intermediate_size")
    moe_inter = _require_int(out.get("moe_intermediate_size", _DEFAULT_MOE_INTERMEDIATE_SIZE), "moe_intermediate_size")
    if moe_inter <= 0 or shared_inter <= 0 or shared_inter % moe_inter != 0:
      raise ValueError(
          f"shared_intermediate_size ({shared_inter}) must be a positive multiple of "
          f"moe_intermediate_size ({moe_inter})."
      )
    derived_n = shared_inter // moe_inter
    if "shared_experts" in out and _require_int(out["shared_experts"], "shared_experts") != derived_n:
      raise ValueError(
          f"shared_intermediate_size ({shared_inter}) conflicts with shared_experts={out['shared_experts']} "
          f"and moe_intermediate_size={moe_inter}."
      )
    out["shared_experts"] = derived_n
    return out

  @model_validator(mode="after")
  def _validate_architecture(self) -> "ErgoModelConfig":
    """Validates GQA divisibility, even RoPE `head_dim`, top-k bounds, and 4-layer super-block cadence."""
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
    if self.num_hidden_layers < 4 or (self.num_hidden_layers - 4) % 4 != 0:
      raise ValueError(
          f"num_hidden_layers ({self.num_hidden_layers}) must be >= 4 and satisfy (num_hidden_layers - 4) % 4 == 0."
      )
    if self.num_dense_blocks != 1:
      raise ValueError(f"Ergo 4-layer super-block layout requires num_dense_blocks == 1; got {self.num_dense_blocks}.")
    if self.global_attention_every_n_layers != 4:
      raise ValueError(
          "Ergo 4-layer super-block layout requires global_attention_every_n_layers == 4; "
          f"got {self.global_attention_every_n_layers}."
      )
    return self

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    """Returns dimensions that must divide the `tensor` and `expert` mesh axis sizes."""
    return {
        "tensor": {
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
        },
        "expert": {"num_experts": self.num_experts},
    }

  MODEL_CONSTRUCTOR: ClassVar[str] = "ergo.modeling_ergo:create_ergo_model"
  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {
      "use_m3_model": True,
      "enable_dropout": False,
      "tokenizer_type": "huggingface",
      "megablox": False,
      "use_tokamax_gmm": True,
      "use_gmm_v2": True,
      "use_ragged_sort": False,
      "sparse_matmul": True,
      "capacity_factor": -1.0,
      "ragged_buffer_factor": -1.0,
      "moe_dropless_buffer_factor": -1.0,
      "sa_gqa_head_stacking": False,
  }
  PYCONFIG_KEYS: ClassVar[dict[str, str]] = {
      "base_emb_dim": "hidden_size",
      "base_num_decoder_layers": "num_hidden_layers",
      "base_num_query_heads": "num_attention_heads",
      "base_num_kv_heads": "num_key_value_heads",
      "head_dim": "head_dim",
      "vocab_size": "vocab_size",
      "base_mlp_dim": "first_dense_intermediate_size",
      "first_num_dense_layers": "num_dense_blocks",
      "base_moe_mlp_dim": "moe_intermediate_size",
      "shared_experts": "shared_experts",
      "num_experts": "num_experts",
      "num_experts_per_tok": "num_experts_per_tok",
      "routed_scaling_factor": "moe_routed_scaling_factor",
      "sliding_window_size": "sliding_window",
      "inhomogeneous_layer_cycle_interval": "global_attention_every_n_layers",
      "max_position_embeddings": "max_position_embeddings",
      "normalization_layer_epsilon": "rms_norm_eps",
      "rope_max_timescale": "rope_theta",
      "logits_via_embedding": "tie_word_embeddings",
      "load_balance_loss_weight": "router_aux_loss_coef",
      "float32_logits": "float32_logits",
      "param_scan_axis": "param_scan_axis",
  }

  def to_pyconfig_dict(self) -> dict[str, Any]:
    """Serializes `ErgoModelConfig` into `pyconfig` keys, converting integral `rope_max_timescale` to `int`."""
    out = super().to_pyconfig_dict()
    assert out is not None
    theta = out.get("rope_max_timescale")
    if isinstance(theta, float) and theta.is_integer():
      out["rope_max_timescale"] = int(theta)
    out["weight_dtype"] = self.param_dtype.value
    out["dtype"] = self.compute_dtype.value
    return out

  @classmethod
  def from_config(cls, config: Any) -> "ErgoModelConfig":
    """Reads `ErgoModelConfig` or translates a `MaxTextConfig`-style object or mapping."""
    if isinstance(config, cls):
      return config
    cfg = types.SimpleNamespace(**config) if isinstance(config, Mapping) else config
    parsed = super().from_config(cfg)
    try:
      explicit_shared = cfg.shared_intermediate_size
    except AttributeError:
      explicit_shared = None
    if explicit_shared is None:
      return parsed
    data = parsed.model_dump(exclude_unset=True)
    try:
      has_shared_experts = cfg.shared_experts is not None
    except AttributeError:
      has_shared_experts = False
    if not has_shared_experts:
      data.pop("shared_experts", None)
    data["shared_intermediate_size"] = explicit_shared
    return cls.model_validate(data)

  def to_ergo_config(self, train_cfg: "TrainingConfig | None" = None) -> "ErgoConfig":
    """Converts `ErgoModelConfig` + optional `TrainingConfig` to runtime `ErgoConfig`."""
    from maxtext.m3.models.ergo import modeling_ergo  # pylint: disable=import-outside-toplevel

    extra: dict[str, Any] = {}
    if train_cfg is not None:
      bias_rate = train_cfg.routed_bias_update_rate
      if bias_rate != 0.0:
        raise ValueError(f"Ergo does not support non-zero routed_bias_update_rate ({bias_rate}).")
      remat_val = train_cfg.transforms.remat_policy
      extra = {
          "scan_layers": bool(train_cfg.transforms.scan_layers),
          "remat_policy": remat_val.value if isinstance(remat_val, enum.Enum) else remat_val,
          "max_target_length": int(train_cfg.max_target_length),
      }
    return modeling_ergo.ErgoConfig(
        vocab_size=self.vocab_size,
        hidden_size=self.hidden_size,
        num_hidden_layers=self.num_hidden_layers,
        num_attention_heads=self.num_attention_heads,
        num_key_value_heads=self.num_key_value_heads,
        head_dim=self.head_dim,
        first_dense_intermediate_size=self.first_dense_intermediate_size,
        num_dense_blocks=self.num_dense_blocks,
        moe_intermediate_size=self.moe_intermediate_size,
        shared_intermediate_size=self.shared_intermediate_size,
        num_experts=self.num_experts,
        num_experts_per_tok=self.num_experts_per_tok,
        moe_routed_scaling_factor=self.moe_routed_scaling_factor,
        sliding_window=self.sliding_window,
        global_attention_every_n_layers=self.global_attention_every_n_layers,
        global_attention_scale=self.global_attention_scale,
        max_position_embeddings=self.max_position_embeddings,
        rms_norm_eps=self.rms_norm_eps,
        rope_theta=self.rope_theta,
        initializer_range=self.initializer_range,
        tie_word_embeddings=self.tie_word_embeddings,
        router_aux_loss_coef=self.router_aux_loss_coef,
        dtype=self.compute_dtype.value,
        weight_dtype=self.param_dtype.value,
        param_scan_axis=self.param_scan_axis,
        float32_logits=self.float32_logits,
        **extra,
    )

  @classmethod
  def ergo_1_1t(cls) -> "ErgoModelConfig":
    """Returns the canonical `ergo-1.1t` architecture configuration."""
    return cls()

  @classmethod
  def ergo_mini(cls) -> "ErgoModelConfig":
    """Returns the 12-layer CPU/TPU mini-twin configuration (`ergo-mini`)."""
    return cls(
        model_name="ergo-mini",
        vocab_size=1024,
        hidden_size=256,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        first_dense_intermediate_size=512,
        moe_intermediate_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        sliding_window=16,
    )
