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

"""Tests Gemma 4 template HF configs used during checkpoint export."""

import copy
import runpy
import sys
import unittest
from unittest import mock

from maxtext.checkpoint_conversion.to_huggingface import _validate_or_update_architecture
from maxtext.checkpoint_conversion.utils import hf_model_configs
from maxtext.configs import pyconfig
from tests.utils.test_helpers import get_test_config_path
import transformers


class Gemma4HFModelConfigTest(unittest.TestCase):
  """Tests Gemma 4 31B dense template HF config and validation."""

  def _init_gemma4_31b_config(self):
    return pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        model_name="gemma4-31b",
        run_name="test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
    )

  def test_gemma4_31b_clears_moe_intermediate_size_from_26b(self):
    hf_cfg = hf_model_configs.HF_MODEL_CONFIGS["gemma4-31b"]
    self.assertIsNone(hf_model_configs.gemma4_31b_dict["text_config"]["moe_intermediate_size"])
    self.assertIsNone(hf_cfg.to_dict()["text_config"]["moe_intermediate_size"])
    self.assertIsNone(hf_cfg.text_config.moe_intermediate_size)
    self.assertEqual(hf_model_configs.gemma4_26b_dict["text_config"]["moe_intermediate_size"], 704)

  def test_gemma4_31b_validate_or_update_architecture_no_override(self):
    real_cfg = self._init_gemma4_31b_config()
    hf_cfg = hf_model_configs.HF_MODEL_CONFIGS["gemma4-31b"]
    _validate_or_update_architecture(hf_cfg, real_cfg, override=False)

    stale_cfg = copy.deepcopy(hf_cfg)
    stale_cfg.text_config.moe_intermediate_size = 704
    with self.assertRaisesRegex(ValueError, "moe_intermediate_size"):
      _validate_or_update_architecture(stale_cfg, real_cfg, override=False)

  def test_gemma4_fallback_configs_preserve_model_types_and_validate(self):
    real_cfg = self._init_gemma4_31b_config()
    with mock.patch.object(transformers, "Gemma4Config", side_effect=AttributeError, create=True):
      reloaded_ns = runpy.run_path(hf_model_configs.__file__)

    fallback_configs = reloaded_ns["HF_MODEL_CONFIGS"]
    fallback_cls = reloaded_ns["_Gemma4Config"]
    fallback_text_cls = reloaded_ns["_Gemma4TextConfig"]
    for key in ("gemma4-26b", "gemma4-31b", "gemma4-e2b", "gemma4-e4b"):
      with self.subTest(model=key):
        cfg = fallback_configs[key]
        self.assertIsInstance(cfg, fallback_cls)
        self.assertIsInstance(cfg.text_config, fallback_text_cls)
        cfg_dict = cfg.to_dict()
        self.assertEqual(cfg_dict["model_type"], "gemma4")
        self.assertEqual(cfg_dict["text_config"]["model_type"], "gemma4_text")
        self.assertTrue(cfg.text_config.use_cache)
        self.assertTrue(cfg_dict["text_config"]["use_cache"])
        diff_dict = cfg.to_diff_dict()
        self.assertEqual(diff_dict["model_type"], "gemma4")
        self.assertEqual(diff_dict["text_config"]["model_type"], "gemma4_text")
        self.assertNotIn("id2label", diff_dict["text_config"])
        self.assertNotIn("return_dict", diff_dict["text_config"])

    fallback_31b = fallback_configs["gemma4-31b"]
    self.assertIsNone(fallback_31b.text_config.moe_intermediate_size)
    self.assertIsNone(fallback_31b.to_dict()["text_config"]["moe_intermediate_size"])
    self.assertEqual(fallback_configs["gemma4-26b"].text_config.moe_intermediate_size, 704)
    _validate_or_update_architecture(fallback_31b, real_cfg, override=False)

    stale_cfg = copy.deepcopy(fallback_31b)
    stale_cfg.text_config.moe_intermediate_size = 704
    with self.assertRaisesRegex(ValueError, "moe_intermediate_size"):
      _validate_or_update_architecture(stale_cfg, real_cfg, override=False)


if __name__ == "__main__":
  unittest.main()
