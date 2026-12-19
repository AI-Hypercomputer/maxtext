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

"""Model Garden configuration for the Inkling-2 MoE model family."""

import math
from typing import Any, ClassVar, Literal

from maxtext.m3.configs.moe_config import MoEKernel
from maxtext.m3.models.model_config import ModelConfig
from pydantic import Field, model_validator

_MINI_LOOP_DEFAULTS: dict[str, Any] = {
    "model_type": "inkling2_loop_text",
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "num_attention_heads": 24,
    "moe_intermediate_size": 1152,
    "n_routed_experts": 128,
    "loop_layer_index_start": 6,
    "loop_layer_index_end": 18,
    "loop_num_passes": 3,
    "loop_gate_rank": 64,
}


class Inkling2Config(ModelConfig):
  """Frozen HuggingFace-native architecture configuration for Inkling-2."""

  model_type: Literal["inkling2_text", "inkling2_loop_text"] = Field("inkling2_text")
  param_scan_axis: Literal[0] = Field(0, description="Scanned-layer stacking axis (0 for m3-native checkpoints).")
  vocab_size: int = Field(201024, gt=0)
  unpadded_vocab_size: int = Field(200058, gt=0)
  eos_token_id: int = Field(200006, ge=0)
  hidden_size: int = Field(..., gt=0)
  num_hidden_layers: int = Field(..., gt=0)
  num_attention_heads: int = Field(..., gt=0)
  num_key_value_heads: int = Field(8, gt=0)
  head_dim: int = Field(128, gt=0)
  swa_num_attention_heads: int | None = Field(None, gt=0)
  swa_num_key_value_heads: int | None = Field(None, gt=0)
  swa_head_dim: int | None = Field(None, gt=0)
  sliding_window_size: int = Field(1024, gt=0)
  d_rel: int = Field(16, gt=0)
  rel_extent: int = Field(1024, gt=0)
  # Published Inkling-2 checkpoints set 8192 explicitly, overriding the 128000 transformers class default.
  log_scaling_n_floor: int = Field(8192, gt=0)
  log_scaling_alpha: float = Field(0.1, ge=0.0)
  layer_types: tuple[Literal["hybrid_sliding", "hybrid"], ...] | None = Field(None)
  max_position_embeddings: int = Field(1048576, gt=0)
  rms_norm_eps: float = Field(1e-6, gt=0.0)
  conv_kernel_size: int = Field(4, gt=0)
  moe_intermediate_size: int = Field(..., gt=0)
  n_routed_experts: int = Field(..., gt=0)
  num_experts_per_tok: int = Field(8, gt=0)
  route_scale: float = Field(8.0, gt=0.0)
  scoring_func: Literal["sigmoid"] = Field("sigmoid")
  norm_topk_prob: Literal[True] = Field(True)
  qk_l2_clip_threshold: float = Field(16.0 * math.sqrt(2.0), gt=0.0)
  rel_l2_clip_threshold: float = Field(8.0, gt=0.0)
  n_layers_per_attn_res_block: int = Field(6, gt=0)
  mlp_gate_softcap: float = Field(4.0, gt=0.0)
  mlp_up_softcap: float = Field(25.0, gt=0.0)
  final_logit_softcapping: float = Field(30.0, gt=0.0)
  tie_word_embeddings: Literal[False] = Field(False)
  loop_layer_index_start: int | None = Field(None, gt=0)
  loop_layer_index_end: int | None = Field(None, gt=0)
  loop_num_passes: int = Field(1, ge=1)
  loop_gate_rank: int | None = Field(None, gt=0)

  @model_validator(mode="after")
  def _validate_invariants(self) -> "Inkling2Config":
    """Validates vocabulary bounds, attention geometry, MoE counts, and loop boundaries."""
    if self.unpadded_vocab_size > self.vocab_size:
      raise ValueError(f"unpadded_vocab_size ({self.unpadded_vocab_size}) must be <= vocab_size ({self.vocab_size}).")
    if self.eos_token_id >= self.unpadded_vocab_size:
      raise ValueError(f"eos_token_id ({self.eos_token_id}) must be < unpadded_vocab_size ({self.unpadded_vocab_size}).")
    if len(self.resolved_layer_types) != self.num_hidden_layers:
      raise ValueError(
          f"len(layer_types) ({len(self.resolved_layer_types)}) must equal num_hidden_layers ({self.num_hidden_layers})."
      )
    if self.num_attention_heads % self.num_key_value_heads != 0:
      raise ValueError(
          f"num_attention_heads ({self.num_attention_heads}) must divide by "
          f"num_key_value_heads ({self.num_key_value_heads})."
      )
    swa_q, swa_kv = self.resolved_swa_num_attention_heads, self.resolved_swa_num_key_value_heads
    if swa_q % swa_kv != 0:
      raise ValueError(f"swa_num_attention_heads ({swa_q}) must divide by swa_num_key_value_heads ({swa_kv}).")
    if self.num_experts_per_tok > self.n_routed_experts:
      raise ValueError(
          f"num_experts_per_tok ({self.num_experts_per_tok}) must be <= n_routed_experts ({self.n_routed_experts})."
      )
    self._validate_loop_invariants()
    return self

  def _validate_loop_invariants(self) -> None:
    """Validates consistency between `model_type` and looped-core parameters."""
    start, end, gate_rank = self.loop_layer_index_start, self.loop_layer_index_end, self.loop_gate_rank
    if start is None or end is None or gate_rank is None:
      if start is not None or end is not None or gate_rank is not None:
        raise ValueError(
            "loop_layer_index_start, loop_layer_index_end, and loop_gate_rank must all be set or all be None."
        )
      if self.loop_num_passes != 1:
        raise ValueError(f"Non-looped config requires loop_num_passes=1; got {self.loop_num_passes}.")
      if self.model_type != "inkling2_text":
        raise ValueError(f"Non-looped config requires model_type='inkling2_text'; got {self.model_type!r}.")
      return
    if self.model_type != "inkling2_loop_text":
      raise ValueError(f"Looped config requires model_type='inkling2_loop_text'; got {self.model_type!r}.")
    block = self.n_layers_per_attn_res_block
    if not 0 < start < end <= self.num_hidden_layers:
      raise ValueError(f"Looped core [{start}, {end}) must satisfy 0 < start < end <= {self.num_hidden_layers}.")
    if start % block != 0 or end % block != 0:
      raise ValueError(f"loop_layer_index_start ({start}) and end ({end}) must be multiples of {block}.")

  # Plain properties (not `@computed_field`) keep `model_dump()` round-trips valid under `extra="forbid"`.
  @property
  def resolved_layer_types(self) -> tuple[Literal["hybrid_sliding", "hybrid"], ...]:
    """Per-layer attention schedule (defaults to every 6th layer being full attention)."""
    if self.layer_types is not None:
      return self.layer_types
    # Matches HF configuration_inkling2{,_loop}.py default schedule (every 6th layer is full attention).
    return tuple("hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(self.num_hidden_layers))

  @property
  def is_looped(self) -> bool:
    """Whether the configuration enables looped core passes."""
    return self.loop_layer_index_start is not None

  @property
  def total_num_hidden_layers(self) -> int:
    """Effective decoder layer count visited per forward pass, counting looped passes."""
    if self.loop_layer_index_start is None or self.loop_layer_index_end is None:
      return self.num_hidden_layers
    return self.num_hidden_layers + (self.loop_num_passes - 1) * (self.loop_layer_index_end - self.loop_layer_index_start)

  @property
  def resolved_swa_num_attention_heads(self) -> int:
    """Sliding-window query head count, falling back to `num_attention_heads`."""
    return self.num_attention_heads if self.swa_num_attention_heads is None else self.swa_num_attention_heads

  @property
  def resolved_swa_num_key_value_heads(self) -> int:
    """Sliding-window key/value head count, falling back to `num_key_value_heads`."""
    return self.num_key_value_heads if self.swa_num_key_value_heads is None else self.swa_num_key_value_heads

  @property
  def resolved_swa_head_dim(self) -> int:
    """Sliding-window head dimension, falling back to `head_dim`."""
    return self.head_dim if self.swa_head_dim is None else self.swa_head_dim

  def supported_mesh_axes(self) -> frozenset[str]:
    """Mesh axes supported for Inkling-2."""
    return frozenset({"data", "fsdp", "tensor", "expert"})

  def uses_moe_executor(self) -> bool:
    """Inkling-2 runs routed experts through `m3/core/moe.py`."""
    return True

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
            "swa_num_attention_heads": self.resolved_swa_num_attention_heads,
            "swa_num_key_value_heads": self.resolved_swa_num_key_value_heads,
        },
        "expert": {"n_routed_experts": self.n_routed_experts},
    }

  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {"use_m3_model": True, "enable_dropout": False}
  PYCONFIG_KEYS: ClassVar[dict[str, str]] = {
      "param_scan_axis": "param_scan_axis",
      "base_emb_dim": "hidden_size",
      "base_mlp_dim": "moe_intermediate_size",
      "base_moe_mlp_dim": "moe_intermediate_size",
      "base_num_decoder_layers": "num_hidden_layers",
      "base_num_query_heads": "num_attention_heads",
      "base_num_kv_heads": "num_key_value_heads",
      "head_dim": "head_dim",
      "vocab_size": "unpadded_vocab_size",
      "normalization_layer_epsilon": "rms_norm_eps",
      "logits_via_embedding": "tie_word_embeddings",
      "sliding_window_size": "sliding_window_size",
      "num_experts": "n_routed_experts",
      "num_experts_per_tok": "num_experts_per_tok",
      "routed_scaling_factor": "route_scale",
      "routed_score_func": "scoring_func",
      "norm_topk_prob": "norm_topk_prob",
      "final_logits_soft_cap": "final_logit_softcapping",
  }

  @classmethod
  def _extract_pyconfig_kwargs(cls, config: Any) -> dict[str, Any]:
    """Seeds preset defaults for known Inkling-2 names, then applies pyconfig and Inkling-only fields."""
    presets = {
        "inkling2-mini": cls.inkling2_mini,
        "inkling2-small": cls.inkling2_small,
        "inkling2-tiny": cls.inkling2_tiny,
    }
    raw_name = getattr(config, "model_name", None)
    norm_name = raw_name.replace("-Instruct", "") if isinstance(raw_name, str) else ""
    if (preset := presets.get(norm_name)) is not None:
      kwargs = preset().model_dump(round_trip=True)
      kwargs.update(super()._extract_pyconfig_kwargs(config))
    else:
      kwargs = super()._extract_pyconfig_kwargs(config)
    excluded = (
        set(cls.PYCONFIG_KEYS)
        | set(cls.PYCONFIG_KEYS.values())
        | {"model_name", "compute_dtype", "param_dtype", "param_scan_axis"}
    )

    def _read_opt(attr: str) -> Any:
      try:
        return getattr(config, attr)
      except AttributeError:
        return None

    # Real MaxTextConfig objects carry YaRN max_position_embeddings from base.yml; do not overwrite preset defaults.
    has_yarn_defaults = _read_opt("original_max_position_embeddings") is not None
    for field in cls.model_fields:
      if field in excluded or (field == "max_position_embeddings" and has_yarn_defaults):
        continue
      if (val := _read_opt(field)) is not None:
        kwargs[field] = val
    return kwargs

  @classmethod
  def inkling2_mini(cls, **overrides: Any) -> "Inkling2Config":
    """Returns the `inkling2-mini` looped architecture configuration."""
    return cls(**({"model_name": "inkling2-mini", **_MINI_LOOP_DEFAULTS} | overrides))

  @classmethod
  def inkling2_small(cls, **overrides: Any) -> "Inkling2Config":
    """Returns the `inkling2-small` non-looped architecture configuration."""
    defaults: dict[str, Any] = {
        "model_name": "inkling2-small",
        "model_type": "inkling2_text",
        "hidden_size": 4608,
        "num_hidden_layers": 48,
        "num_attention_heads": 48,
        "moe_intermediate_size": 2304,
        "n_routed_experts": 384,
        "log_scaling_n_floor": 8192,
    }
    return cls(**(defaults | overrides))

  @classmethod
  def inkling2_tiny(cls, **overrides: Any) -> "Inkling2Config":
    """Returns the `inkling2-tiny` configuration matching the tiny reference specification."""
    defaults: dict[str, Any] = {
        "model_name": "inkling2-tiny",
        "model_type": "inkling2_loop_text",
        "vocab_size": 128,
        "unpadded_vocab_size": 120,
        "eos_token_id": 119,
        "hidden_size": 64,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "sliding_window_size": 6,
        "d_rel": 4,
        "rel_extent": 6,
        "log_scaling_n_floor": 4,
        "log_scaling_alpha": 0.2,
        "layer_types": ("hybrid_sliding", "hybrid") * 4,
        "max_position_embeddings": 128,
        "moe_intermediate_size": 32,
        "n_routed_experts": 6,
        "num_experts_per_tok": 2,
        "qk_l2_clip_threshold": 2.0,
        "rel_l2_clip_threshold": 1.5,
        "n_layers_per_attn_res_block": 2,
        "loop_layer_index_start": 2,
        "loop_layer_index_end": 6,
        "loop_num_passes": 3,
        "loop_gate_rank": 16,
    }
    return cls(**(defaults | overrides))
