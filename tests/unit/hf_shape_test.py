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

"""Tests for the Hugging Face export of Gemma 4 E2B / E4B: the shape map and the weights it covers."""

import unittest
from unittest import mock

from absl.testing import parameterized
import numpy as np
import pytest

from maxtext.checkpoint_conversion.utils import hf_model_configs
from maxtext.checkpoint_conversion.utils import hf_shape
from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.checkpoint_conversion.utils import utils

pytestmark = [pytest.mark.decoupled_target]

_STD_SCALE = "params-vision_encoder-Gemma4VisionEncoderLayer_0-std_scale"
_STD_BIAS = "params-vision_encoder-Gemma4VisionEncoderLayer_0-std_bias"
_BOUNDS = (".input_min", ".input_max", ".output_min", ".output_max")


def _tiny_config(**vision_overrides):
  """A config shaped like the Hugging Face one of E2B, with small sizes that all differ from each other."""
  return {
      "text_config": {
          "num_hidden_layers": 2,
          "hidden_size": 4,
          "intermediate_size": 8,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "num_global_key_value_heads": 1,
          "head_dim": 3,
          "global_head_dim": 9,
          "vocab_size": 16,
          "layer_types": ["sliding_attention", "full_attention"],
      },
      "vision_config": {
          "hidden_size": 6,
          "intermediate_size": 14,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 5,
          "position_embedding_size": 7,
          "patch_size": 2,
          "standardize": False,
          "use_clipped_linears": True,
      }
      | vision_overrides,
  }


def _vision_shapes(config):
  shapes = hf_shape.GEMMA4_SMALL_HF_WEIGHTS_TO_SHAPE(config)
  return {key: shape for key, shape in shapes.items() if key.startswith(("model.vision_tower.", "model.embed_vision."))}


def _maxtext_config():
  return mock.Mock(use_multimodal=True, use_clipped_linears_for_vit=True, v_norm_with_scale=False)


class Gemma4SmallVisionShapeTest(parameterized.TestCase):

  def test_vision_shapes(self):
    expected = {
        "model.vision_tower.patch_embedder.input_proj.weight": [6, 12],
        "model.vision_tower.patch_embedder.position_embedding_table": [2, 7, 6],
        "model.embed_vision.embedding_projection.weight": [4, 6],
    }
    for i in range(2):
      layer = f"model.vision_tower.encoder.layers.{i}"
      expected |= {
          f"{layer}.self_attn.q_proj.linear.weight": [10, 6],
          f"{layer}.self_attn.k_proj.linear.weight": [5, 6],
          f"{layer}.self_attn.v_proj.linear.weight": [5, 6],
          f"{layer}.self_attn.o_proj.linear.weight": [6, 10],
          f"{layer}.self_attn.q_norm.weight": [5],
          f"{layer}.self_attn.k_norm.weight": [5],
          f"{layer}.input_layernorm.weight": [6],
          f"{layer}.post_attention_layernorm.weight": [6],
          f"{layer}.pre_feedforward_layernorm.weight": [6],
          f"{layer}.post_feedforward_layernorm.weight": [6],
          f"{layer}.mlp.gate_proj.linear.weight": [14, 6],
          f"{layer}.mlp.up_proj.linear.weight": [14, 6],
          f"{layer}.mlp.down_proj.linear.weight": [6, 14],
      }
      for projection in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
        expected |= {f"{layer}.{projection}{bound}": [] for bound in _BOUNDS}
      for projection in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        expected |= {f"{layer}.{projection}{bound}": [] for bound in _BOUNDS}

    self.assertEqual(_vision_shapes(_tiny_config()), expected)

  def test_std_weights_only_with_standardize(self):
    shapes = _vision_shapes(_tiny_config(standardize=True))

    self.assertEqual(shapes["model.vision_tower.std_scale"], [6])
    self.assertEqual(shapes["model.vision_tower.std_bias"], [6])

  def test_no_clip_bounds_without_clipped_linears(self):
    shapes = _vision_shapes(_tiny_config(use_clipped_linears=False))

    self.assertEmpty([key for key in shapes if key.endswith(_BOUNDS)])

  def test_no_vision_shapes_without_vision_config(self):
    config = _tiny_config()
    del config["vision_config"]

    self.assertEmpty(_vision_shapes(config))

  @parameterized.parameters("gemma4-e2b", "gemma4-e4b")
  def test_every_exported_weight_of_the_real_config_has_a_shape(self, model_name):
    config = hf_model_configs.HF_MODEL_CONFIGS[model_name].to_dict()
    shapes = hf_shape.GEMMA4_SMALL_HF_WEIGHTS_TO_SHAPE(config)
    mapping = param_mapping.GEMMA4_SMALL_MAXTEXT_TO_HF_PARAM_MAPPING(config, _maxtext_config(), saving_to_hf=True)
    targets = [target for target in mapping.values() if target is not None]

    self.assertEmpty([target for target in targets if target not in shapes])
    self.assertLen([target for target in targets if target.endswith(_BOUNDS)], 16 * 7 * 4)


class Gemma4SmallStdExportTest(parameterized.TestCase):
  """E2B / E4B checkpoints have no std_scale / std_bias."""

  def test_export_skips_std_weights(self):
    config = _tiny_config()
    mapping = param_mapping.GEMMA4_SMALL_MAXTEXT_TO_HF_PARAM_MAPPING(config, _maxtext_config(), saving_to_hf=True)
    hooks = param_mapping.GEMMA4_SMALL_MAXTEXT_TO_HF_PARAM_HOOK_FN(config, _maxtext_config(), saving_to_hf=True)
    shapes = hf_shape.GEMMA4_SMALL_HF_WEIGHTS_TO_SHAPE(config)

    for key in (_STD_SCALE, _STD_BIAS):
      self.assertEqual(utils.process_maxtext_param(key, np.ones(6), mapping, hooks, shapes, _maxtext_config()), [])

  def test_export_writes_every_hugging_face_weight_once(self):
    mapping = param_mapping.GEMMA4_SMALL_MAXTEXT_TO_HF_PARAM_MAPPING(_tiny_config(), _maxtext_config(), saving_to_hf=True)
    targets = [target for target in mapping.values() if target is not None]

    self.assertLen(set(targets), len(targets))

  def test_import_fills_std_weights_from_a_placeholder(self):
    mapping = param_mapping.GEMMA4_SMALL_MAXTEXT_TO_HF_PARAM_MAPPING(_tiny_config(), _maxtext_config())

    self.assertEqual(mapping[_STD_SCALE], "model.vision_tower.encoder.layers.0.input_layernorm.weight")
    self.assertEqual(mapping[_STD_BIAS], "model.vision_tower.encoder.layers.0.input_layernorm.weight")


if __name__ == "__main__":
  unittest.main()
