# Copyright 2023–2025 Google LLC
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
"""
Test suite for validating MaxText YAML configurations against Pydantic models.

This test suite uses explicit, hardcoded lists of configuration files grouped
by model family (e.g., gemma, llama) to test them directly against the Pydantic
`MaxTextConfig` model. It avoids programmatic file discovery and the complex
`pyconfig.initialize` function to provide fast, targeted feedback on validation
errors like "Extra inputs are not permitted."
"""

import os
import functools
from copy import deepcopy

import pytest

import yaml

from pydantic import ValidationError
from yaml import YAMLError

from maxtext.configs import pyconfig
from maxtext.configs import types as pydantic_types
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

# Define the root directory where configuration files are located.
CONFIGS_DIR = MAXTEXT_CONFIGS_DIR


@functools.lru_cache(maxsize=None)
def load_and_merge_yamls(yaml_path: str) -> dict:
  """
  Recursively loads a YAML file and merges it with its base configurations.

  A cache is used to avoid re-reading and re-parsing the same base files
  multiple times (e.g., base.yml).

  Args:
      yaml_path: The absolute path to the YAML file to load.

  Returns:
      A single merged dictionary representing the fully resolved configuration.
  """
  with open(yaml_path, "rt", encoding="utf-8") as f:
    data = yaml.safe_load(f)

  if data and "base_config" in data:
    base_path_str = data["base_config"]
    # base_config paths are relative to the current YAML file's directory.
    base_path = os.path.abspath(os.path.join(os.path.dirname(yaml_path), base_path_str))
    if not os.path.exists(base_path):
      # Fallback to the main configs directory
      base_path = os.path.join(CONFIGS_DIR, base_path_str)

    base_data = deepcopy(load_and_merge_yamls(base_path))
    # The child's values overwrite the base's values.
    base_data.update(data)
    return base_data

  return data if data is not None else {}


def run_config_validation(config_file_path: str):
  """
  Core validation logic: loads, merges, and validates a single config file.
  """
  print(f"\nTesting configuration file: {config_file_path}")
  try:
    # Step 1: Load the YAML file and all its parents.
    config_dict = load_and_merge_yamls(config_file_path)

    # Pre-process dictionary to align with Pydantic model before validation.
    if "base_config" in config_dict:
      del config_dict["base_config"]
    if "num_epochs" in config_dict:
      config_dict["num_epoch"] = config_dict.pop("num_epochs")
    for key, value in config_dict.items():
      if isinstance(value, str) and value.lower() == "none":
        config_dict[key] = None

    # Step 2: Attempt to instantiate the Pydantic model.
    # This is where validation happens. If there are extra fields,
    # missing fields, or type mismatches, a ValidationError is raised.
    if "rl.yml" in config_file_path:
      pydantic_instance = pydantic_types.RLConfig(**config_dict)
    else:
      pydantic_instance = pydantic_types.MaxTextConfig(**config_dict)

    # Step 3: Test the "emit" part by dumping the model back to a dict.
    dumped_config = pydantic_instance.model_dump()
    assert isinstance(dumped_config, dict), "model_dump() did not return a dictionary."

  except ValidationError as e:
    pytest.fail(f"Pydantic validation FAILED for {config_file_path}:\n{e}", pytrace=False)
  except (TypeError, IOError, YAMLError) as e:
    pytest.fail(f"An unexpected error occurred for {config_file_path}:\n{type(e).__name__}: {e}", pytrace=True)


# ==============================================================================
# Begin Test Functions
# ==============================================================================

# --- Test Group 1: Base and Top-Level Configs ---

BASE_CONFIGS = [
    os.path.join(CONFIGS_DIR, "base.yml"),
    os.path.join(CONFIGS_DIR, "post_train", "dpo.yml"),
    os.path.join(CONFIGS_DIR, "gpu/gpu_smoke_test.yml"),
    os.path.join(CONFIGS_DIR, "post_train", "rl.yml"),
    os.path.join(CONFIGS_DIR, "post_train", "rl_mt_jt.yml"),
    os.path.join(CONFIGS_DIR, "post_train", "sft.yml"),
    os.path.join(CONFIGS_DIR, "post_train", "sft-vision-chartqa.yml"),
    os.path.join(CONFIGS_DIR, "post_train", "sft-vision-slidevqa.yml"),
    os.path.join(CONFIGS_DIR, "post_train", "sft-vision-synthetic.yml"),
    os.path.join(CONFIGS_DIR, "tpu/tpu_smoke_test.yml"),
]


@pytest.mark.parametrize("config_file", BASE_CONFIGS)
def test_base_configs(config_file):
  run_config_validation(config_file)


# --- Test Group 2: Gemma Model Family ---

GEMMA_CONFIGS = [
    os.path.join(CONFIGS_DIR, "models", "deprecated", "gemma-2b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "gemma-7b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "gemma2-2b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "gemma2-9b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "gemma2-27b.yml"),
    os.path.join(CONFIGS_DIR, "models", "gemma3-4b.yml"),
    os.path.join(CONFIGS_DIR, "models", "gemma3-12b.yml"),
    os.path.join(CONFIGS_DIR, "models", "gemma3-27b.yml"),
    os.path.join(CONFIGS_DIR, "models", "gemma4-12b.yml"),
    os.path.join(CONFIGS_DIR, "models", "gemma4-e2b.yml"),
    os.path.join(CONFIGS_DIR, "models", "gemma4-e4b.yml"),
]


@pytest.mark.parametrize("config_file", GEMMA_CONFIGS)
def test_gemma_configs(config_file):
  run_config_validation(config_file)


# --- Test Group 3: Llama Model Family ---

LLAMA_CONFIGS = [
    os.path.join(CONFIGS_DIR, "gpu", "models", "llama2_7b.yml"),
    os.path.join(CONFIGS_DIR, "gpu", "models", "llama2_70b.yml"),
    os.path.join(CONFIGS_DIR, "gpu", "models", "llama3_8b.yml"),
    os.path.join(CONFIGS_DIR, "gpu", "models", "llama3_70b.yml"),
    os.path.join(CONFIGS_DIR, "gpu", "models", "llama3.1_405b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "llama2-7b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "llama2-13b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "llama2-70b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "llama3-8b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "llama3-70b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "llama3-405b.yml"),
    os.path.join(CONFIGS_DIR, "models", "llama3.1-8b.yml"),
    os.path.join(CONFIGS_DIR, "models", "llama3.1-70b.yml"),
    os.path.join(CONFIGS_DIR, "models", "llama3.1-405b.yml"),
    os.path.join(CONFIGS_DIR, "models", "llama3.3-70b.yml"),
    os.path.join(CONFIGS_DIR, "models", "llama4-17b-16e.yml"),
    os.path.join(CONFIGS_DIR, "models", "llama4-17b-128e.yml"),
]


@pytest.mark.parametrize("config_file", LLAMA_CONFIGS)
def test_llama_configs(config_file):
  run_config_validation(config_file)


# --- Test Group 4: GPT Model Family ---

GPT_CONFIGS = [
    os.path.join(CONFIGS_DIR, "models", "deprecated", "gpt3-52k.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "gpt3-6b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "gpt3-22b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "gpt3-175b.yml"),
    os.path.join(CONFIGS_DIR, "models", "gpt-oss-20b.yml"),
    os.path.join(CONFIGS_DIR, "models", "gpt-oss-120b.yml"),
]


@pytest.mark.parametrize("config_file", GPT_CONFIGS)
def test_gpt_configs(config_file):
  run_config_validation(config_file)


# --- Test Group 5: DeepSeek Model Family ---

DEEPSEEK_CONFIGS = [
    os.path.join(CONFIGS_DIR, "models", "deprecated", "deepseek2-16b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "deepseek2-236b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deepseek3-test.yml"),
    os.path.join(CONFIGS_DIR, "models", "deepseek3-671b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deepseek3-671b-2dfsdp.yml"),
    os.path.join(CONFIGS_DIR, "models", "deepseek3-671b-batchsplit.yml"),
    os.path.join(CONFIGS_DIR, "models", "deepseek4-tiny.yml"),
    os.path.join(CONFIGS_DIR, "models", "deepseek4-284b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deepseek4-1600b.yml"),
]


@pytest.mark.parametrize("config_file", DEEPSEEK_CONFIGS)
def test_deepseek_configs(config_file):
  run_config_validation(config_file)


# --- Test Group 6: Mistral & Mixtral Model Family ---

MISTRAL_CONFIGS = [
    os.path.join(CONFIGS_DIR, "models", "deprecated", "mistral-7b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "mixtral-8x7b.yml"),
    os.path.join(CONFIGS_DIR, "models", "deprecated", "mixtral-8x22b.yml"),
    os.path.join(CONFIGS_DIR, "gpu", "models", "mixtral_8x1b.yml"),
    os.path.join(CONFIGS_DIR, "gpu", "models", "mixtral_8x2b.yml"),
    os.path.join(CONFIGS_DIR, "gpu", "models", "mixtral_8x7b.yml"),
]


@pytest.mark.parametrize("config_file", MISTRAL_CONFIGS)
def test_mistral_configs(config_file):
  run_config_validation(config_file)


# --- Test Group 7: Qwen Model Family ---

QWEN_CONFIGS = [
    os.path.join(CONFIGS_DIR, "models", "qwen3-0.6b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-4b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-4b-thinking-2507.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-8b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-14b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-32b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-235b-a22b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-30b-a3b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-480b-a35b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-next-80b-a3b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3-omni-30b-a3b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3.5-9b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3.5-35b-a3b.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3.5-35b-a3b-fp8.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3.5-397b-a17b-fp8.yml"),
    os.path.join(CONFIGS_DIR, "models", "qwen3.8-2.4t-a95b.yml"),
]


@pytest.mark.parametrize("config_file", QWEN_CONFIGS)
def test_qwen_configs(config_file):
  run_config_validation(config_file)


# --- Test Group 8: Kimi Model Family ---

KIMI_CONFIGS = [
    os.path.join(CONFIGS_DIR, "models", "kimi-k2-1t.yml"),
    os.path.join(CONFIGS_DIR, "models", "kimi-k3.yml"),
]


@pytest.mark.parametrize("config_file", KIMI_CONFIGS)
def test_kimi_configs(config_file):
  run_config_validation(config_file)


# --- Test Group 9: Inference-specific Configs ---

INFERENCE_CONFIGS = [
    os.path.join(CONFIGS_DIR, "inference", "inference.yml"),
    os.path.join(CONFIGS_DIR, "inference", "inference_jetstream.yml"),
    os.path.join(CONFIGS_DIR, "tpu", "v5e", "llama2_70b_v5e-16.yml"),
    os.path.join(CONFIGS_DIR, "tpu", "v5e", "llama3_70b_v5e-16.yml"),
    os.path.join(CONFIGS_DIR, "tpu", "v5e", "llama3_405b_v5e-64.yml"),
    os.path.join(CONFIGS_DIR, "tpu", "v6e", "inference", "llama4_maverick_v6e-64.yml"),
    os.path.join(
        CONFIGS_DIR,
        "inference",
        "multihost",
        "disaggregation",
        "llama3_405b_v6e-16-16.yml",
    ),
    os.path.join(
        CONFIGS_DIR,
        "inference",
        "multihost",
        "interleaved",
        "llama2_70b_v5e-16.yml",
    ),
    os.path.join(
        CONFIGS_DIR,
        "inference",
        "multihost",
        "interleaved",
        "llama3_70b_v5e-16.yml",
    ),
    os.path.join(
        CONFIGS_DIR,
        "inference",
        "multihost",
        "interleaved",
        "llama3_405b_v5e-64.yml",
    ),
]


@pytest.mark.parametrize("config_file", INFERENCE_CONFIGS)
def test_inference_configs(config_file):
  run_config_validation(config_file)


# --- Test Group: use_weight_planner validation ---


def _base_config_with(**overrides):
  config_dict = deepcopy(load_and_merge_yamls(os.path.join(CONFIGS_DIR, "base.yml")))
  config_dict = {key: None if value == "None" else value for key, value in config_dict.items()}
  config_dict.update(overrides)
  return pydantic_types.MaxTextConfig(**config_dict)


def test_weight_planner_flags_default_off():
  config = _base_config_with()
  assert config.use_weight_planner is False
  assert config.weight_sync_manifest_check is False


def test_weight_planner_accepts_default_rollout():
  assert _base_config_with(use_weight_planner=True, weight_sync_manifest_check=True).use_weight_planner is True


WEIGHT_PLANNER_UNSUPPORTED = [
    ({"rollout_backend": "vllm_torchax"}, "rollout_backend != 'maxtext'"),
    ({"fp8_moe": True}, "fp8_moe"),
    ({"rollout_fp8_moe": True}, "rollout_fp8_moe"),
    ({"weight_dtype": "float8_e4m3fn"}, "weight_dtype='float8_e4m3fn'"),
]


def _rl_config_with(**overrides):
  return pydantic_types.RLConfig(model_name="gemma4-26b", **overrides)


# RL training builds an RLConfig, which does not inherit MaxTextConfig's validator.
@pytest.mark.parametrize("make_config", [_base_config_with, _rl_config_with])
@pytest.mark.parametrize("overrides, named", WEIGHT_PLANNER_UNSUPPORTED)
def test_weight_planner_rejects_unsupported(make_config, overrides, named):
  # Each combination is valid without the planner, so the planner check is what rejects it.
  make_config(**overrides)
  with pytest.raises(ValidationError, match=f"does not yet support: {named}\\."):
    make_config(use_weight_planner=True, **overrides)


# The legacy fp8 MoE bools and the MoE dtype enums are kept in sync on both config classes; RLConfig does not
# inherit MaxTextConfig's validator, so it calls the shared helpers itself.
@pytest.mark.parametrize("make_config", [_base_config_with, _rl_config_with])
@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"moe_quant_dtype": "fp8"}, {"fp8_moe": True, "fp8_moe_fake_quant": False, "rollout_fp8_moe": False}),
        ({"moe_fake_quant_dtype": "fp8"}, {"fp8_moe": False, "fp8_moe_fake_quant": True, "rollout_fp8_moe": False}),
        ({"rollout_moe_dtype": "fp8"}, {"fp8_moe": False, "fp8_moe_fake_quant": False, "rollout_fp8_moe": True}),
        ({"fp8_moe": True}, {"moe_quant_dtype": "fp8"}),
        ({"rollout_fp8_moe": True}, {"rollout_moe_dtype": "fp8"}),
        ({"rollout_moe_dtype": "fp4"}, {"rollout_fp8_moe": False, "rollout_moe_dtype": "fp4"}),
    ],
)
def test_moe_dtype_aliases_resolve(make_config, overrides, expected):
  config = make_config(**overrides)
  for key, value in expected.items():
    assert getattr(config, key) == value, key


@pytest.mark.parametrize("make_config", [_base_config_with, _rl_config_with])
@pytest.mark.parametrize(
    "overrides",
    [
        {"fp8_moe": True, "moe_quant_dtype": "fp4"},
        {"fp8_moe_fake_quant": True, "moe_fake_quant_dtype": "fp4"},
        {"rollout_fp8_moe": True, "rollout_moe_dtype": "fp4"},
    ],
)
def test_moe_dtype_alias_conflicts_rejected(make_config, overrides):
  with pytest.raises(ValidationError, match="conflicts with"):
    make_config(**overrides)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"moe_fake_quant_dtype": "fp4", "moe_quant_dtype": "fp4"}, "moe_fake_quant_dtype='fp4'"),
        ({"moe_fake_quant_dtype": "fp8", "moe_weight_block_size": 128}, "moe_fake_quant_dtype='fp8'"),
        ({"rollout_moe_dtype": "fp8", "moe_weight_block_size": 128}, "rollout_fp8_moe requires"),
    ],
)
def test_rl_config_moe_quant_cross_field_checks(overrides, match):
  _rl_config_with(num_experts=8)
  with pytest.raises(ValidationError, match=match):
    _rl_config_with(num_experts=8, **overrides)


@pytest.mark.parametrize("make_config", [_base_config_with, _rl_config_with])
def test_weight_planner_rejects_rollout_moe_dtype_fp8(make_config):
  # `rollout_moe_dtype='fp8'` reaches the planner check as `rollout_fp8_moe` once the alias is resolved.
  with pytest.raises(ValidationError, match="does not yet support: rollout_fp8_moe"):
    make_config(use_weight_planner=True, rollout_moe_dtype="fp8")


@pytest.mark.parametrize("enable_single_controller", [True, False])
def test_cross_region_diloco_config_initializes(enable_single_controller):
  """Validates the cross-region Streaming DiLoCo recipe via pyconfig."""
  config_path = os.path.join(
      CONFIGS_DIR,
      "tpu",
      "v5p",
      "qwen3_30b_streaming_diloco_cross_region.yml",
  )
  cfg = pyconfig.initialize(
      [
          "configs_test.py",
          config_path,
          f"enable_single_controller={str(enable_single_controller).lower()}",
          "run_name=cross_region_diloco_config_test",
          "base_output_directory=/tmp/cross_region_diloco_config_test",
          "skip_jax_distributed_system=true",
      ]
  )
  assert cfg.enable_single_controller == enable_single_controller
  assert cfg.dcn_diloco_parallelism == 2
  assert cfg.num_diloco_fragments == 49
  assert cfg.diloco_bucketize_non_scanned
  assert not cfg.enable_checkpointing


def test_resolve_model_config_path_respects_explicit_configs_dir(tmp_path):
  """Ensures explicit configs_dir stays isolated from MAXTEXT_CONFIGS_DIR."""
  pkg_dir = tmp_path / "pkg_configs"
  sub_dir = tmp_path / "custom_configs" / "post_train"
  sub_dir.mkdir(parents=True)
  config_path = str(sub_dir / "sft.yml")

  resolved, is_deprecated = pyconfig.resolve_model_config_path(
      config_path,
      "gemma-2b",
      configs_dir=str(pkg_dir),
  )
  assert resolved == os.path.join(str(pkg_dir), "models", "gemma-2b.yml")
  assert not is_deprecated
