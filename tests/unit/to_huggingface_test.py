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

"""Unit tests for unquantized Hugging Face config export in to_huggingface.py."""

import contextlib
import copy
import json
import tempfile
import types
import unittest
from unittest import mock

from maxtext.checkpoint_conversion import to_huggingface
from maxtext.checkpoint_conversion.utils import hf_model_configs
import transformers


class UnquantizedExportConfigTest(unittest.TestCase):
  """Tests stripping quantization metadata from HF configs written alongside unquantized weights."""

  def test_strips_quantization_fields_single_none_and_nested_text_config(self):
    # pylint: disable=protected-access
    cfg = types.SimpleNamespace(
        model_type="deepseek_v4",
        hidden_size=64,
        quantization_config={"quant_method": "fp8"},
        expert_dtype="fp4",
    )
    exported = to_huggingface._unquantized_export_config(cfg)
    self.assertIsNot(exported, cfg)
    self.assertFalse(hasattr(exported, "quantization_config"))
    self.assertFalse(hasattr(exported, "expert_dtype"))
    self.assertEqual(exported.hidden_size, 64)
    self.assertEqual(cfg.quantization_config, {"quant_method": "fp8"})
    self.assertEqual(cfg.expert_dtype, "fp4")

    # Single-attribute and explicit None-only attributes are also deleted (avoiding PretrainedConfig v4/v5 issues).
    for attrs in (
        {"quantization_config": {"quant_method": "fp8"}},
        {"expert_dtype": "fp4"},
        {"quantization_config": None},
        {"expert_dtype": None},
    ):
      with self.subTest(attrs=attrs):
        single = types.SimpleNamespace(model_type="test", **attrs)
        stripped = to_huggingface._unquantized_export_config(single)
        self.assertIsNot(stripped, single)
        for attr in attrs:
          self.assertFalse(hasattr(stripped, attr))
          self.assertTrue(hasattr(single, attr))

    # Nested text_config (object and dict) is stripped without mutating the input template.
    nested_obj = types.SimpleNamespace(
        model_type="multimodal",
        text_config=transformers.PretrainedConfig(quantization_config={"quant_method": "fp8"}, expert_dtype="fp4"),
    )
    stripped_obj = to_huggingface._unquantized_export_config(nested_obj)
    self.assertNotIn("quantization_config", stripped_obj.text_config.to_dict())
    self.assertNotIn("expert_dtype", stripped_obj.text_config.to_dict())
    self.assertTrue(hasattr(nested_obj.text_config, "quantization_config"))

    nested_dict = types.SimpleNamespace(
        model_type="multimodal",
        text_config={"quantization_config": {"quant_method": "fp8"}, "hidden_size": 32},
    )
    stripped_dict = to_huggingface._unquantized_export_config(nested_dict)
    self.assertEqual(stripped_dict.text_config, {"hidden_size": 32})
    self.assertIn("quantization_config", nested_dict.text_config)

    clean = types.SimpleNamespace(model_type="gemma4", hidden_size=64)
    self.assertIs(to_huggingface._unquantized_export_config(clean), clean)
    # pylint: enable=protected-access

  def test_main_strips_quantization_metadata_before_mapping_and_saving(self):
    cases = (
        ("deepseek4-284b", ("quantization_config", "expert_dtype")),
        ("deepseek4-1600b", ("quantization_config", "expert_dtype")),
        ("deepseek4.1-flash", ("quantization_config",)),
    )
    seen_mapping_cfg = {}
    captured_saved = []
    seen_in_validate = []

    def fake_validate(hf_cfg, max_cfg, override=False):
      del max_cfg, override
      seen_in_validate.append(any(hasattr(hf_cfg, k) for k in ("quantization_config", "expert_dtype")))
      hf_cfg.export_mutated_marker = True

    def fake_get_mappings(model_key, scan, hf_cfg_dict, mt_cfg):
      del model_key, scan, mt_cfg
      seen_mapping_cfg.update(hf_cfg_dict)
      return {"param_mapping": {"params-a": "a"}, "shape_mapping": {"a": (1,)}, "hook_fn_mapping": {}}

    def fake_save(*args, **kwargs):
      del kwargs
      captured_saved.append(args[9])

    for model_name, expected_keys in cases:
      with self.subTest(model_name=model_name):
        template = copy.deepcopy(hf_model_configs.HF_MODEL_CONFIGS[model_name])
        for key in expected_keys:
          self.assertTrue(hasattr(template, key), (model_name, key))

        seen_mapping_cfg.clear()
        captured_saved.clear()
        seen_in_validate.clear()

        with tempfile.TemporaryDirectory() as tmpdir:
          fake_cfg = types.SimpleNamespace(
              load_full_state_path="",
              load_parameters_path="/tmp/ckpt",
              lora=types.SimpleNamespace(lora_restore_path=""),
              base_output_directory=tmpdir,
              run_name="test",
              model_name=model_name,
              hf_access_token=None,
              tokenizer_trust_remote_code=False,
              use_multimodal=False,
              ds41_dspark_num_layers=0,
              scan_layers=False,
          )
          with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(to_huggingface.pyconfig, "initialize_pydantic", return_value=fake_cfg))
            stack.enter_context(mock.patch.object(to_huggingface, "verify_and_sync_scan_layers", return_value=fake_cfg))
            stack.enter_context(mock.patch.object(to_huggingface.max_utils, "print_system_information"))
            stack.enter_context(mock.patch.object(to_huggingface, "load_orbax_checkpoint", return_value={"params": {}}))
            stack.enter_context(mock.patch.dict(to_huggingface.HF_MODEL_CONFIGS, {model_name: template}))
            stack.enter_context(
                mock.patch.object(to_huggingface, "_validate_or_update_architecture", side_effect=fake_validate)
            )
            stack.enter_context(mock.patch.object(to_huggingface, "_should_apply_yarn_rope_config", return_value=False))
            stack.enter_context(
                mock.patch.object(to_huggingface.AutoTokenizer, "from_pretrained", return_value=mock.Mock())
            )
            stack.enter_context(mock.patch.object(to_huggingface, "_get_model_mappings", side_effect=fake_get_mappings))
            stack.enter_context(
                mock.patch.object(to_huggingface, "detect_and_extract_checkpoint", return_value={"params-a": None})
            )
            stack.enter_context(
                mock.patch.object(to_huggingface, "validate_and_filter_param_map_keys", return_value=["params-a"])
            )
            stack.enter_context(mock.patch.object(to_huggingface, "_transform_and_save_weights", side_effect=fake_save))
            stack.enter_context(mock.patch.object(to_huggingface, "print_peak_memory"))
            to_huggingface.main([""])

        self.assertEqual(seen_in_validate, [False])
        self.assertFalse(hasattr(template, "export_mutated_marker"))
        self.assertEqual(len(captured_saved), 1)
        exported = captured_saved[0]
        self.assertIsNot(exported, template)
        self.assertTrue(getattr(exported, "export_mutated_marker", False))
        for key in ("quantization_config", "expert_dtype"):
          self.assertNotIn(key, seen_mapping_cfg)
          self.assertNotIn(key, exported.to_dict())
          self.assertNotIn(key, exported.to_diff_dict())
          self.assertNotIn(key, json.loads(exported.to_json_string()))
        for key in expected_keys:
          self.assertTrue(hasattr(template, key))


if __name__ == "__main__":
  unittest.main()
