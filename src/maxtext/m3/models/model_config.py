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

"""Base `ModelConfig` for m3 Model Garden families."""

import copy
import enum
from typing import Any, ClassVar

from maxtext.configs.components import DType
from maxtext.m3.configs.moe_config import MoEKernel, kernel_pyconfig_flags
from pydantic import BaseModel, ConfigDict, Field

# `MaxTextConfig` keys that use a value (not None) to mean "off"; m3 fields use None.
PYCONFIG_NONE_VALUES: dict[str, Any] = {"final_logits_soft_cap": 0.0, "n_routing_groups": -1, "topk_routing_group": -1}
# `pyconfig` scales these `base_*` keys by `global_parameter_scale` into the derived key, which readers should use.
PYCONFIG_DERIVED_KEYS: dict[str, str] = {
    "base_emb_dim": "emb_dim",
    "base_mlp_dim": "mlp_dim",
    "base_moe_mlp_dim": "moe_mlp_dim",
    "base_num_decoder_layers": "num_decoder_layers",
    "base_num_query_heads": "num_query_heads",
    "base_num_kv_heads": "num_kv_heads",
}


def coerce_dtype(value: Any) -> DType:
  """Converts a `DType`, string, NumPy/JAX dtype object, or scalar type to `DType` without importing JAX."""
  if isinstance(value, DType):
    return value
  if isinstance(value, str):
    return DType(value)
  if hasattr(value, "value"):
    return DType(str(value.value))
  if hasattr(value, "name"):
    return DType(str(value.name))
  type_name = getattr(value, "__name__", None)
  if isinstance(type_name, str):
    return DType(type_name)
  return DType(str(value))


class ModelConfig(BaseModel):
  """Frozen, strictly validated base architecture configuration for m3 Model Garden families.

  Uses native HuggingFace field names (`model_type`, `vocab_size`, `hidden_size`, `num_hidden_layers`).
  Concrete model families subclass `ModelConfig` inside `src/maxtext/m3/models/<family>/`.
  """

  model_config = ConfigDict(extra="forbid", frozen=True)

  # `MaxTextConfig` mapping (transitional, used by `to_pyconfig_dict()` and the `from_pyconfig` bridge):
  # `{pyconfig_key: field}` for values read from this config, and fixed `{pyconfig_key: value}` settings.
  # The family's model constructor and optional TFLOPs calculator, as `"<module>:<function>"` relative to the
  # `maxtext.m3.models` package (an empty module names the package itself). `models.MODEL_REGISTRY` and
  # `models.MODEL_FLOPS_REGISTRY` resolve them for every registered preset, keeping this module free of modeling imports.
  MODEL_CONSTRUCTOR: ClassVar[str] = ""
  FLOPS_CALCULATOR: ClassVar[str] = ""
  PYCONFIG_KEYS: ClassVar[dict[str, str]] = {}
  PYCONFIG_CONSTANTS: ClassVar[dict[str, Any]] = {}

  model_type: str = Field(..., description="HuggingFace architecture family identifier.")
  vocab_size: int = Field(..., gt=0, description="Vocabulary size.")
  hidden_size: int = Field(..., gt=0, description="Model hidden / embedding dimension.")
  num_hidden_layers: int = Field(..., gt=0, description="Number of transformer decoder layers.")
  model_name: str = Field("", description="Canonical registered model identifier.")
  param_dtype: DType = Field(DType.FLOAT32, description="Master parameter storage dtype.")
  compute_dtype: DType = Field(DType.BFLOAT16, description="Forward/backward activation compute dtype.")
  param_scan_axis: int = Field(
      1,
      ge=0,
      description="Default scanned-layer stacking axis (1 matches `train.py` checkpoints; m3-native families use 0).",
  )

  def supported_mesh_axes(self) -> frozenset[str]:
    """Returns the mesh axes this family implements; `validate_training_config` rejects any other axis set != 1.

    Defaults to every axis `m3/core/sharding.py` shards over. Families that do not implement an axis yet (e.g.
    `context` or `tensor_sequence`) override this to a subset.
    """
    return frozenset({"data", "fsdp", "fsdp_transpose", "context", "tensor", "tensor_sequence", "expert"})

  def supports_explicit_sharding(self) -> bool:
    """Whether this family implements `shard_mode='explicit'` (`MODEL_EXPLICIT_SHARDING_SUPPORT`)."""
    return False

  def uses_moe_executor(self) -> bool:
    """Whether this family runs routed experts through `m3/core/moe.py` (`MODEL_MOE_EXECUTOR_SUPPORT`)."""
    return False

  def supports_sharded_ragged_dot(self) -> bool:
    """Whether this family's own `shard_map` supports sharded `ragged_dot` (`MODEL_SHARDED_RAGGED_DOT_SUPPORT`)."""
    return False

  def supports_vllm_serving(self) -> bool:
    """Whether this family supports external paged `kv_caches` for vLLM serving (`MODEL_VLLM_SERVING_SUPPORT`)."""
    return False

  def supports_sharding_presets(self) -> bool:
    """Whether this family resolves `sharding_from_config(config)` (`MODEL_SHARDING_PRESET_SUPPORT`)."""
    return False

  def supports_packing(self) -> bool:
    """Whether this family supports multi-document sequence packing (`decoder_segment_ids > 1`)."""
    return True

  def supports_routed_bias_update(self) -> bool:
    """Whether this family supports auxiliary-loss-free `RouterBias` updates (`routed_bias_update_rate > 0`)."""
    return True

  def supports_fsdp_as_dp_for_attn(self) -> bool:
    """Whether this family declares weights matched by `FSDPasDPForAttn` (`MODEL_FSDP_AS_DP_FOR_ATTN_SUPPORT`)."""
    return False

  def mesh_divisibility_constraints(self) -> dict[str, dict[str, int]]:
    """Returns `{mesh_axis: {field_name: value}}` dims that must divide evenly by that mesh axis size.

    Families override this (e.g. `{"tensor": {"num_attention_heads": ...}, "expert": {"num_experts": ...}}`) so
    cross-config checks use each family's own field names instead of guessing attribute names.
    """
    return {}

  def default_moe_kernel(self) -> MoEKernel | None:
    """Returns the routed-expert kernel this family runs when `TrainingConfig.moe.kernel` is None (None if dense)."""
    return None

  def num_routed_experts(self) -> int:
    """Returns the number of routed experts per MoE layer, read from the family's own field (0 if dense).

    A method rather than a `num_experts` property: Pydantic refuses a subclass field (Qwen3-MoE's `num_experts`)
    that shadows a parent attribute.
    """
    return 0

  def to_pyconfig_dict(self) -> dict[str, Any] | None:
    """Returns `MaxTextConfig` field values built from `PYCONFIG_KEYS` / `PYCONFIG_CONSTANTS`, or None if unmapped.

    Transitional: remove together with the `pyconfig.py` registry fallback once pre-training no longer reads
    `base.yml`.
    """
    if not self.PYCONFIG_KEYS and not self.PYCONFIG_CONSTANTS:
      return None
    out = copy.deepcopy(self.PYCONFIG_CONSTANTS)
    # The kernel booleans that select the family's default kernel, so `base.yml`-driven runs use it too.
    if (kernel := self.default_moe_kernel()) is not None:
      out.update(kernel_pyconfig_flags(kernel))
    for key, field in self.PYCONFIG_KEYS.items():
      value = getattr(self, field)
      if value is None:
        value = PYCONFIG_NONE_VALUES.get(key)
      elif isinstance(value, enum.Enum):
        value = value.value
      elif isinstance(value, tuple):
        value = list(value)
      out[key] = value
    return out

  @classmethod
  def _extract_pyconfig_kwargs(cls, config: Any) -> dict[str, Any]:
    """Reads `PYCONFIG_KEYS` plus common model fields from a `MaxTextConfig`-style object."""
    from maxtext.configs.types import MaxTextConfig  # pylint: disable=import-outside-toplevel

    keys = {
        "model_name": "model_name",
        "dtype": "compute_dtype",
        "weight_dtype": "param_dtype",
        "param_scan_axis": "param_scan_axis",
        **cls.PYCONFIG_KEYS,
    }
    kwargs: dict[str, Any] = {}
    for key, field in keys.items():
      if field not in cls.model_fields:  # Derived property, e.g. GraniteMoE `head_dim`.
        continue
      # `pyconfig` scales `base_*` keys (e.g. `base_emb_dim`) by `global_parameter_scale` into the derived key.
      value = getattr(config, PYCONFIG_DERIVED_KEYS.get(key, key), None)
      if value is None:
        value = getattr(config, key, None)
      if value is None and cls.model_fields[field].is_required() and key in MaxTextConfig.model_fields:
        value = MaxTextConfig.model_fields[key].get_default(call_default_factory=True)
      if value is None:
        continue
      if cls.model_fields[field].annotation is DType:
        value = coerce_dtype(value)
      elif isinstance(value, enum.Enum):
        value = value.value
      if key in PYCONFIG_NONE_VALUES and value == PYCONFIG_NONE_VALUES[key]:
        value = None
      kwargs[field] = value
    return kwargs

  @classmethod
  def from_config(cls, config: Any, **overrides: Any) -> "ModelConfig":
    """Returns `config` if it is a `cls` (with optional validated `overrides`), else reads a `MaxTextConfig`-style object.

    Also reads `model_name`, `dtype` (`compute_dtype`), `weight_dtype` (`param_dtype`), and `param_scan_axis`. A key
    that is absent or None on `config` keeps the field default; for a required field it takes the `MaxTextConfig`
    default, as `pyconfig` would. Transitional, like `PYCONFIG_KEYS`.
    """
    if isinstance(config, cls):
      if not overrides:
        return config
      return type(config).model_validate({**config.model_dump(round_trip=True), **overrides})
    if isinstance(config, ModelConfig):
      # Another family's config has none of the `pyconfig` keys, so reading it would silently build defaults.
      raise TypeError(f"{cls.__name__}.from_config got a {type(config).__name__}; pass a {cls.__name__} or a pyconfig.")
    kwargs = cls._extract_pyconfig_kwargs(config)
    kwargs.update(overrides)
    return cls(**kwargs)

  @classmethod
  def from_model_name(cls, model_name: str, **overrides: Any) -> "ModelConfig":
    """Returns a frozen `ModelConfig` for `model_name`, applying strictly validated `overrides`."""
    from maxtext.m3.models.registry import get_model_config  # pylint: disable=import-outside-toplevel

    return get_model_config(model_name, cls, **overrides)
