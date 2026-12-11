# Copyright 2023–2026 Google LLC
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

"""Checks the HF configs that `to_huggingface` writes as the exported config.json."""

import os
import unittest

import omegaconf
import pytest

from maxtext.checkpoint_conversion.utils import hf_model_configs
from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

pytestmark = [pytest.mark.decoupled_target]


def _global_rope_theta(hf_config):
  """Returns the RoPE theta HF uses for the full-attention layers of `hf_config`."""
  text_config = getattr(hf_config, "text_config", None) or hf_config
  rope_parameters = getattr(text_config, "rope_parameters", None) or {}
  if "full_attention" in rope_parameters:
    rope_parameters = rope_parameters["full_attention"]
  return rope_parameters.get("rope_theta")


class HFModelConfigsTest(unittest.TestCase):

  def test_rope_theta_matches_maxtext_model_config(self):
    """The exported config.json must use the RoPE theta the MaxText model was run with."""
    checked = 0
    for model_name, hf_config in hf_model_configs.HF_MODEL_CONFIGS.items():
      model_config_path, _ = pyconfig.resolve_model_config_path(os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"), model_name)
      if not os.path.exists(model_config_path):
        continue
      rope_max_timescale = omegaconf.OmegaConf.load(model_config_path).get("rope_max_timescale")
      hf_theta = _global_rope_theta(hf_config)
      if rope_max_timescale is None or hf_theta is None:
        continue
      with self.subTest(model_name=model_name):
        self.assertEqual(float(hf_theta), float(rope_max_timescale))
      checked += 1
    self.assertGreater(checked, 20)

  def test_gemma3_matches_released_text_config(self):
    for model_name in ("gemma3-4b", "gemma3-12b", "gemma3-27b"):
      with self.subTest(model_name=model_name):
        text_config = hf_model_configs.HF_MODEL_CONFIGS[model_name].text_config
        self.assertEqual(text_config.rope_parameters["full_attention"]["rope_theta"], 1_000_000.0)
        self.assertEqual(text_config.rope_parameters["full_attention"]["rope_type"], "linear")
        self.assertEqual(text_config.rope_parameters["full_attention"]["factor"], 8.0)
        self.assertEqual(text_config.rope_parameters["sliding_attention"]["rope_theta"], 10_000.0)
        # MaxText's "gelu" is jax.nn.gelu, i.e. the tanh approximation.
        self.assertEqual(text_config.hidden_activation, "gelu_pytorch_tanh")

  def test_gemma2_9b_query_pre_attn_scalar(self):
    # Gemma 2 9B scales queries by head_dim**-0.5 (256), unlike 27B (hidden_size / num_heads = 144).
    self.assertEqual(hf_model_configs.HF_MODEL_CONFIGS["gemma2-9b"].query_pre_attn_scalar, 256)
    self.assertEqual(hf_model_configs.HF_MODEL_CONFIGS["gemma2-27b"].query_pre_attn_scalar, 144)

  def test_llama31_405b_uses_llama3_rope(self):
    hf_config = hf_model_configs.HF_MODEL_CONFIGS["llama3.1-405b"]
    self.assertEqual(hf_config.rope_parameters, hf_model_configs.HF_MODEL_CONFIGS["llama3.1-70b"].rope_parameters)

  def test_qwen3_4b_thinking_2507_context(self):
    hf_config = hf_model_configs.HF_MODEL_CONFIGS["qwen3-4b-thinking-2507"]
    self.assertEqual(hf_config.rope_parameters["rope_theta"], 5_000_000.0)
    self.assertEqual(hf_config.max_position_embeddings, 262_144)
    # Qwen3-4B (April release) keeps its own values.
    self.assertEqual(hf_model_configs.HF_MODEL_CONFIGS["qwen3-4b"].rope_parameters["rope_theta"], 1_000_000.0)


if __name__ == "__main__":
  unittest.main()
