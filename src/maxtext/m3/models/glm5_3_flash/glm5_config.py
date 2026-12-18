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

"""Model Garden config for GLM-5.3-Flash (hybrid KDA/MLA + MoE)."""

from typing import Any, ClassVar, Literal

from maxtext.configs.components import DType
from maxtext.m3.configs.moe_config import MoEKernel
from maxtext.m3.models.model_config import ModelConfig, coerce_dtype
from pydantic import Field, ValidationInfo, field_validator, model_validator

# Hub safetensors layer index of the NextN MTP layer.
MTP_LAYER_INDEX = 45

_GLM_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "layer_types",
        "indexer_types",
        "mtp_indexer_type",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "linear_lower_bound",
        "kda_implementation",
        "dsa_attention_implementation",
        "index_kpool",
        "index_kpool_always_select_tail",
        "hc_eps",
    }
)


def default_layer_types(num_hidden_layers: int) -> tuple[str, ...]:
  """Generates the 3:1 KDA:MLA hybrid attention schedule."""
  pattern = ("linear_attention", "linear_attention", "linear_attention", "full_attention")
  return tuple(pattern[i % 4] for i in range(num_hidden_layers))


def default_indexer_types(num_hidden_layers: int) -> tuple[str, ...]:
  """Generates all-'full' indexer types for `num_hidden_layers`."""
  return ("full",) * num_hidden_layers


class Glm5ModelConfig(ModelConfig):
  """Frozen HuggingFace-native architecture configuration for GLM-5.3-Flash."""

  model_type: str = Field("glm5_next_text", description="HuggingFace text_config model_type identifier.")
  # GLM-5 parity/checkpoint paths also run in float64 (`--weight_dtype=float64`, fp64 parity tests).
  param_dtype: DType | Literal["float64"] = Field(DType.FLOAT32, description="Master parameter storage dtype.")
  compute_dtype: DType | Literal["float64"] = Field(
      DType.BFLOAT16, description="Forward/backward activation compute dtype."
  )
  param_scan_axis: Literal[0] = Field(
      0, description="Scanned-layer stacking axis (GLM-5.3-Flash always stacks on axis 0)."
  )
  vocab_size: int = Field(154880, gt=0)
  hidden_size: int = Field(..., gt=0)
  intermediate_size: int = Field(..., gt=0)
  num_hidden_layers: int = Field(..., gt=0)
  first_k_dense_replace: int = Field(3, ge=0)
  layer_types: tuple[str, ...] | None = Field(
      None,
      description="Per-layer attention type tuple ('linear_attention' or 'full_attention').",
  )
  indexer_types: tuple[str, ...] | None = Field(
      None,
      description="Per-layer sparse indexer type tuple (currently 'full').",
  )
  mtp_indexer_type: Literal["full"] = Field("full", description="Sparse indexer type for MTP layers.")

  # Hybrid KDA linear attention parameters
  linear_num_key_heads: int = Field(..., gt=0)
  linear_num_value_heads: int = Field(..., gt=0)
  linear_key_head_dim: int = Field(128, gt=0)
  linear_value_head_dim: int = Field(128, gt=0)
  linear_conv_kernel_dim: int = Field(4, gt=0)
  linear_lower_bound: float | None = Field(-5.0)
  # Runtime kernel selection (numerics/performance only; no effect on parameters or checkpoints), not architecture.
  # TODO(m3): move to a TrainingConfig kernel section once one exists.
  kda_implementation: Literal["xla", "xla_chunked", "mosaic"] = Field("mosaic")

  # MLA / DSA attention parameters (NoPE: qk_rope_head_dim == 0)
  num_attention_heads: int = Field(..., gt=0)
  num_key_value_heads: int = Field(..., gt=0)
  q_lora_rank: int = Field(..., ge=0)
  kv_lora_rank: int = Field(512, gt=0)
  qk_nope_head_dim: int = Field(..., gt=0)
  qk_rope_head_dim: int = Field(0, ge=0)
  v_head_dim: int = Field(256, gt=0)
  use_indexer: bool = True
  dsa_attention_implementation: Literal["dense_mask"] = Field("dense_mask")  # Runtime kernel selection (see above).
  index_n_heads: int = Field(32, gt=0)
  index_head_dim: int = Field(128, gt=0)
  index_topk: int = Field(2048, gt=0)
  index_kpool: int = Field(4, ge=1)
  index_kpool_always_select_tail: bool = True
  indexer_loss_scaling_factor: float = Field(
      0.0,
      ge=0.0,
      description="Indexer KL loss weight folded into `aux_loss` (scaled again by `TrainingConfig.aux_loss_weight`).",
  )

  # MoE & Hyper-Connection parameters (native HuggingFace field names)
  moe_intermediate_size: int = Field(2048, gt=0)
  n_routed_experts: int = Field(..., gt=0)
  num_experts_per_tok: int = Field(8, gt=0)
  n_shared_experts: int = Field(1, ge=0)
  n_group: int = Field(1, ge=1)
  topk_group: int = Field(1, ge=1)
  routed_scaling_factor: float = Field(2.5, gt=0.0)
  norm_topk_prob: bool = True
  scoring_func: str = Field("sigmoid")
  swiglu_limit: float = Field(10.0, gt=0.0)
  # The aux-loss-free router-bias step size is a runtime update rule: `TrainingConfig.routed_bias_update_rate`.
  router_aux_loss_coef: float = Field(
      0.001, ge=0.0, description="MoE load-balance loss weight folded into `aux_loss` (scaled by `aux_loss_weight`)."
  )
  hc_mult: int = Field(4, gt=0)
  hc_sinkhorn_iters: int = Field(20, gt=0)
  hc_eps: float = Field(1e-6, gt=0.0)
  rms_norm_eps: float = Field(1e-5, gt=0.0)
  tie_word_embeddings: Literal[False] = Field(False, description="GLM-5.3-Flash has no tied input/output embedding.")
  num_nextn_predict_layers: int = Field(1, ge=0, le=1)
  mtp_loss_scaling_factor: float = Field(
      0.1,
      ge=0.0,
      description="MTP loss weight folded into `aux_loss` (scaled again by `TrainingConfig.aux_loss_weight`).",
  )

  @field_validator("compute_dtype", "param_dtype", mode="before")
  @classmethod
  def _coerce_glm5_dtype(cls, value: Any, info: ValidationInfo) -> DType | Literal["float64"]:
    """Normalizes `DType`, strings, and NumPy/JAX dtype objects without importing JAX."""
    raw = getattr(value, "name", None) or getattr(value, "__name__", None) or value
    try:
      result: DType | Literal["float64"] = "float64" if raw == "float64" else coerce_dtype(value)
    except ValueError as err:
      if info.field_name == "param_dtype":
        raise ValueError(
            f"Glm5ModelConfig.param_dtype must be one of 'float32', 'bfloat16', 'float64'; got {value!r}."
        ) from err
      raise
    if info.field_name == "param_dtype" and result not in (DType.FLOAT32, DType.BFLOAT16, "float64"):
      raise ValueError(f"Glm5ModelConfig.param_dtype must be one of 'float32', 'bfloat16', 'float64'; got {value!r}.")
    return result

  @model_validator(mode="after")
  def _validate_schedules_and_invariants(self) -> "Glm5ModelConfig":
    """Validates the resolved hybrid layer/indexer schedules and MLA/KDA/MoE invariants."""
    l_types = self.resolved_layer_types
    i_types = self.resolved_indexer_types
    if len(l_types) != self.num_hidden_layers:
      raise ValueError(f"len(layer_types) ({len(l_types)}) must equal num_hidden_layers ({self.num_hidden_layers}).")
    if len(i_types) != self.num_hidden_layers:
      raise ValueError(f"len(indexer_types) ({len(i_types)}) must equal num_hidden_layers ({self.num_hidden_layers}).")
    for idx, lt in enumerate(l_types):
      if lt not in ("linear_attention", "full_attention"):
        raise ValueError(f"layer_types[{idx}] invalid: {lt!r}.")
    for idx, it in enumerate(i_types):
      if it != "full":
        raise ValueError(f"Shared indexer unsupported: indexer_types[{idx}]={it!r}.")
    if self.indexer_loss_scaling_factor != 0.0:
      raise ValueError(f"indexer_loss_scaling_factor != 0 is unsupported (FU-D3): {self.indexer_loss_scaling_factor}.")
    if self.qk_rope_head_dim != 0:
      raise ValueError(f"GLM-5.3-Flash requires NoPE (qk_rope_head_dim=0), got {self.qk_rope_head_dim}.")
    if self.num_key_value_heads != self.num_attention_heads:
      raise ValueError(
          f"num_key_value_heads ({self.num_key_value_heads}) must equal "
          f"num_attention_heads ({self.num_attention_heads})."
      )
    min_dense = 1 if self.num_hidden_layers > 1 else 0
    if not min_dense <= self.first_k_dense_replace <= self.num_hidden_layers:
      raise ValueError(
          f"first_k_dense_replace ({self.first_k_dense_replace}) must be in [{min_dense}, {self.num_hidden_layers}]."
      )
    if self.linear_num_key_heads != self.linear_num_value_heads:
      raise ValueError("linear_num_key_heads must equal linear_num_value_heads.")
    if self.linear_key_head_dim != self.linear_value_head_dim:
      raise ValueError("linear_key_head_dim must equal linear_value_head_dim.")
    if self.index_topk % self.index_kpool != 0:
      raise ValueError(f"index_topk ({self.index_topk}) must be divisible by index_kpool ({self.index_kpool}).")
    if self.kda_implementation in ("xla_chunked", "mosaic") and self.linear_lower_bound is None:
      raise ValueError(f"linear_lower_bound cannot be None when kda_implementation={self.kda_implementation!r}.")
    if not 1 <= self.num_experts_per_tok <= self.n_routed_experts:
      raise ValueError(f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.n_routed_experts}].")
    return self

  # Derived schedules are plain properties (not stored, not `@computed_field`) so the frozen config is never mutated
  # after validation and `Glm5ModelConfig(**cfg.model_dump())` round trips still work under `extra="forbid"`.
  @property
  def resolved_layer_types(self) -> tuple[str, ...]:
    """Per-layer attention schedule: `layer_types` with HF `deepseek_sparse_attention` mapped to `full_attention`,
    or the default 3:1 KDA:MLA pattern when unset."""
    if self.layer_types is None:
      return default_layer_types(self.num_hidden_layers)
    return tuple("full_attention" if lt == "deepseek_sparse_attention" else lt for lt in self.layer_types)

  @property
  def resolved_indexer_types(self) -> tuple[str, ...]:
    """Per-layer sparse indexer schedule: `indexer_types`, or all `'full'` when unset."""
    return default_indexer_types(self.num_hidden_layers) if self.indexer_types is None else tuple(self.indexer_types)

  @property
  def qk_head_dim(self) -> int:
    """Derived query/key head dimension (`qk_nope_head_dim + qk_rope_head_dim`)."""
    return self.qk_nope_head_dim + self.qk_rope_head_dim

  @property
  def linear_num_heads(self) -> int:
    """Alias for `linear_num_key_heads` matching HuggingFace `linear_attn_config.num_heads`."""
    return self.linear_num_key_heads

  @property
  def linear_head_dim(self) -> int:
    """Alias for `linear_key_head_dim` matching HuggingFace `linear_attn_config.head_dim`."""
    return self.linear_key_head_dim

  def supported_mesh_axes(self) -> frozenset[str]:
    """Mesh axes GLM-5.3-Flash implements (`MODEL_SUPPORTED_MESH_AXES`)."""
    return frozenset({"data", "fsdp", "tensor", "expert"})

  def uses_moe_executor(self) -> bool:
    """GLM-5.3-Flash runs routed experts through `m3/core/moe.py` (`MODEL_MOE_EXECUTOR_SUPPORT`)."""
    return True

  def supports_packing(self) -> bool:
    """GLM-5.3-Flash supports unpacked `{0, 1}` segment IDs only (FU-D5)."""
    return False

  def supports_routed_bias_update(self) -> bool:
    """GLM-5.3-Flash does not implement `routed_bias_update_rate != 0` yet (FU-D4)."""
    return False

  def default_moe_kernel(self) -> MoEKernel:
    return "gmm_v2"

  def num_routed_experts(self) -> int:
    return self.n_routed_experts

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    """Returns dims that must divide evenly by the `tensor` and `expert` mesh axis sizes."""
    return {
        "tensor": {
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "linear_num_key_heads": self.linear_num_key_heads,
        },
        "expert": {"n_routed_experts": self.n_routed_experts},
    }

  MODEL_CONSTRUCTOR: ClassVar[str] = ":create_glm5_3_flash_model"
  FLOPS_CALCULATOR: ClassVar[str] = ":calculate_glm5_3_flash_tflops_per_device"
  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {
      # Required by the `MaxTextConfig` validator when `use_indexer` is true.
      "attention_type": "mla",
      "attention": "dot_product",
      "packing": False,
      "use_m3_model": True,
  }
  PYCONFIG_KEYS: ClassVar[dict[str, str]] = {
      "param_scan_axis": "param_scan_axis",
      "base_emb_dim": "hidden_size",
      "base_num_query_heads": "num_attention_heads",
      "base_num_kv_heads": "num_key_value_heads",
      "base_mlp_dim": "intermediate_size",
      "base_moe_mlp_dim": "moe_intermediate_size",
      "base_num_decoder_layers": "num_hidden_layers",
      "vocab_size": "vocab_size",
      "normalization_layer_epsilon": "rms_norm_eps",
      "logits_via_embedding": "tie_word_embeddings",
      "num_experts": "n_routed_experts",
      "num_experts_per_tok": "num_experts_per_tok",
      "shared_experts": "n_shared_experts",
      "routed_scaling_factor": "routed_scaling_factor",
      "first_num_dense_layers": "first_k_dense_replace",
      "q_lora_rank": "q_lora_rank",
      "kv_lora_rank": "kv_lora_rank",
      "qk_nope_head_dim": "qk_nope_head_dim",
      "qk_rope_head_dim": "qk_rope_head_dim",
      "v_head_dim": "v_head_dim",
      "use_indexer": "use_indexer",
      "indexer_n_heads": "index_n_heads",
      "indexer_head_dim": "index_head_dim",
      "indexer_topk": "index_topk",
      "indexer_loss_scaling_factor": "indexer_loss_scaling_factor",
      "routed_score_func": "scoring_func",
      "norm_topk_prob": "norm_topk_prob",
      "n_routing_groups": "n_group",
      "topk_routing_group": "topk_group",
      "mhc_expansion_rate": "hc_mult",
      "sinkhorn_iterations": "hc_sinkhorn_iters",
      "mtp_num_layers": "num_nextn_predict_layers",
      "mtp_loss_scaling_factor": "mtp_loss_scaling_factor",
      "load_balance_loss_weight": "router_aux_loss_coef",
      "mlp_activations_limit": "swiglu_limit",
  }

  @classmethod
  def _extract_pyconfig_kwargs(cls, config: Any) -> dict[str, Any]:
    """Reads `PYCONFIG_KEYS` and GLM-5-only fields from a legacy pyconfig object."""
    if hasattr(config, "use_m3_model") and not config.use_m3_model:
      raise ValueError(
          "glm5.3-flash requires use_m3_model=True; legacy decoder_block is not supported for GLM-5.3-Flash."
      )
    kwargs = super()._extract_pyconfig_kwargs(config)
    for field in _GLM_ONLY_FIELDS:
      if hasattr(config, field):
        kwargs[field] = getattr(config, field)
    # KDA head counts have no `MaxTextConfig` field; default to the GLM-5.3-Flash preset value when absent.
    kwargs.setdefault("linear_num_key_heads", 64)
    kwargs.setdefault("linear_num_value_heads", 64)
    return kwargs

  @classmethod
  def from_config(cls, config: Any, **overrides: Any) -> "Glm5ModelConfig":
    """Returns `config` if it is a `Glm5ModelConfig` (with optional overrides), else reads a pyconfig object."""
    if "num_hidden_layers" in overrides:
      overrides = dict(overrides)
      if not isinstance(config, cls) or overrides["num_hidden_layers"] != config.num_hidden_layers:
        overrides.setdefault("layer_types", None)
        overrides.setdefault("indexer_types", None)
    return super().from_config(config, **overrides)

  @classmethod
  def glm5_3_flash(cls, **overrides: Any) -> "Glm5ModelConfig":
    """Returns the `glm5.3-flash` architecture configuration, with optional validated overrides."""
    defaults: dict[str, Any] = {
        "model_name": "glm5.3-flash",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 45,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "n_routed_experts": 288,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 256,
        "linear_num_key_heads": 64,
        "linear_num_value_heads": 64,
    }
    defaults.update(overrides)
    return cls(**defaults)

  @classmethod
  def mini_config(cls, **overrides: Any) -> "Glm5ModelConfig":
    """Constructs a 5-layer mini `Glm5ModelConfig` covering L0..L4 permutations."""
    overrides = dict(overrides)
    n = overrides.setdefault("num_hidden_layers", 5)
    overrides.setdefault("first_k_dense_replace", min(3, n))
    overrides.setdefault("num_nextn_predict_layers", 0)
    return cls.glm5_3_flash(**overrides)
