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

"""Model Garden configuration registry."""

from collections.abc import Callable
from typing import Any

from maxtext.m3.models.deepseek_v3.deepseek_v3_config import DeepseekV3Config
from maxtext.m3.models.ergo.ergo_config import ErgoModelConfig
from maxtext.m3.models.glm5_3_flash.glm5_config import Glm5ModelConfig
from maxtext.m3.models.granitemoe.granitemoe_config import GraniteMoeModelConfig
from maxtext.m3.models.llama3.llama3_config import Llama3Config
from maxtext.m3.models.model_config import ModelConfig
from maxtext.m3.models.qwen3.qwen3_config import Qwen3Config
from maxtext.m3.models.qwen3_8_flash_next.qwen3_8_config import Qwen3_8FlashNextConfig
from maxtext.m3.models.qwen3_moe.qwen3_moe_config import Qwen3MoeConfig
from maxtext.m3.models.qwen3_vl.qwen3_vl_config import Qwen3VLConfig

# Zero-argument preset factory (e.g. a `ModelConfig` subclass or a `@classmethod` preset).
ModelConfigFactory = Callable[[], ModelConfig]

MODEL_GARDEN_REGISTRY: dict[str, ModelConfigFactory] = {
    "deepseek3-671b": DeepseekV3Config.deepseek3_671b,
    "deepseek3-tiny": DeepseekV3Config.deepseek3_tiny,
    "ergo-1.1t": ErgoModelConfig.ergo_1_1t,
    "ergo-mini": ErgoModelConfig.ergo_mini,
    "glm5.3-flash": Glm5ModelConfig.glm5_3_flash,
    "granite-3.0-1b-a400m": GraniteMoeModelConfig.granite_3_0_1b_a400m,
    "granitemoe": GraniteMoeModelConfig.granite_3_0_1b_a400m,
    "llama3.1-8b": Llama3Config.llama3_1_8b,
    "llama3.1-70b": Llama3Config.llama3_1_70b,
    "llama3.1-405b": Llama3Config.llama3_1_405b,
    "llama3.3-70b": Llama3Config.llama3_3_70b,
    "qwen3-0.6b": Qwen3Config.qwen3_0_6b,
    "qwen3-30b-a3b": Qwen3MoeConfig.qwen3_30b_a3b,
    "qwen3-30b-a3b-base": Qwen3MoeConfig.qwen3_30b_a3b_base,
    "qwen3-235b-a22b": Qwen3MoeConfig.qwen3_235b_a22b,
    "qwen3-480b-a35b": Qwen3MoeConfig.qwen3_480b_a35b,
    "qwen3-vl-2b": Qwen3VLConfig.qwen3_vl_2b,
    "qwen3.8-flash-next": Qwen3_8FlashNextConfig.qwen3_8_flash_next,
    "qwen3.8-flash-next-mini": Qwen3_8FlashNextConfig.qwen3_8_flash_next_mini,
}


def normalize_model_name(model_name: str) -> str:
  """Strips the `-Instruct` suffix matching `pyconfig.py` lookup behavior."""
  return model_name.replace("-Instruct", "")


def get_model_config(
    model_name: str,
    expected_cls: type[ModelConfig] = ModelConfig,
    **overrides: Any,
) -> ModelConfig:
  """Returns a frozen `ModelConfig` for `model_name`, applying strictly validated `overrides`."""
  resolved_model_name = normalize_model_name(model_name)
  if resolved_model_name not in MODEL_GARDEN_REGISTRY:
    available = ", ".join(sorted(MODEL_GARDEN_REGISTRY)) or "(none)"
    raise KeyError(f"Unknown m3 model {model_name!r}. Available models: {available}.")

  base_cfg = MODEL_GARDEN_REGISTRY[resolved_model_name]()
  if not isinstance(base_cfg, expected_cls):
    raise TypeError(
        f"Model {model_name!r} resolves to {type(base_cfg).__name__}, which is not a {expected_cls.__name__}."
    )
  if not overrides:
    return base_cfg
  # Re-validate (not `model_copy(update=...)`) so `extra="forbid"`, bounds, and family validators still apply.
  # `exclude_unset` keeps only explicitly set values (defaults re-apply), and `round_trip` omits `@computed_field`s
  # so they are recomputed from the overrides. Derived dims must be `@computed_field`s, not stored fields.
  merged = {**base_cfg.model_dump(round_trip=True, exclude_unset=True), **overrides}
  return type(base_cfg).model_validate(merged)


def get_pyconfig_model_dict(model_name: str) -> dict[str, Any] | None:
  """Returns transitional `MaxTextConfig` field overrides for a YAML-free registered model, or `None`."""
  try:
    return get_model_config(model_name).to_pyconfig_dict()
  except KeyError:
    return None
