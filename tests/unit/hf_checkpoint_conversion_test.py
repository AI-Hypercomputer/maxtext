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

"""Tests for kernels"""

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace  # pylint: disable=no-name-in-module
from unittest import mock
from unittest.mock import MagicMock
import numpy as np
from safetensors.numpy import save_file as numpy_save_file
from maxtext.utils.max_utils import permute_to_match_maxtext_rope, unpermute_from_match_maxtext_rope
from maxtext.checkpoint_conversion import to_huggingface as to_hf
from maxtext.checkpoint_conversion.to_huggingface import (
    _apply_yarn_rope_config,
    _get_lora_delta,
    _transform_and_save_weights,
    _transform_weights_to_adapter,
    _transform_weights_to_full_model,
    _validate_or_update_architecture,
)
from maxtext.checkpoint_conversion.to_maxtext import (
    convert_hf_lora_key_to_maxtext,
    _process_and_stack_weights,
)
from maxtext.checkpoint_conversion.utils import hf_model_configs
from maxtext.checkpoint_conversion.utils.hf_shape import (
    GEMMA4_HF_WEIGHTS_TO_SHAPE,
    _get_gemma4_layer_attention_dims,
)
from maxtext.checkpoint_conversion.utils import utils as conv_utils
from maxtext.checkpoint_conversion.utils.utils import (
    _recursive_update,
    load_orbax_checkpoint,
    load_passthrough_hf_weights_by_prefix,
)


class HFCheckpointConversionTest(unittest.TestCase):

  def test_huggingface_to_maxtext_back_to_huggingface_flow(self):
    base_num_query_heads = 16
    head_dim = 32
    wq = np.arange(base_num_query_heads * head_dim * base_num_query_heads * head_dim, dtype=np.float16).reshape(
        base_num_query_heads * head_dim, base_num_query_heads * head_dim
    )
    wq1 = wq.transpose()
    wq2 = np.reshape(wq1, [base_num_query_heads * head_dim, base_num_query_heads, head_dim])

    wq3 = permute_to_match_maxtext_rope(wq2)
    stack_shape = (1,)
    x = np.zeros(stack_shape + wq3.shape, dtype=np.float16)
    x[0, ...] = wq3
    x = np.transpose(x, axes=(1, 0, 2, 3))

    x = x[:, 0, :, :]
    wq4 = unpermute_from_match_maxtext_rope(x, "llama3.1")
    wq5 = wq4.reshape(base_num_query_heads * head_dim, base_num_query_heads * head_dim)
    wq6 = wq5.transpose()

    if not np.array_equal(wq, wq6):
      print("Test failed: wq does not match wq6")

    if not np.array_equal(wq1, wq5):
      print("Test failed: wq1 does not match wq5")

    if not np.array_equal(wq2, wq4):
      print("Test failed: wq2 does not match wq4")

  def test_apply_yarn_rope_config_preserves_existing_hf_fields(self):
    hf_config = SimpleNamespace(
        rope_theta=10_000,
        rope_scaling={
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 40.0,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
            "original_max_position_embeddings": 4096,
            "rope_theta": 10_000,
            "type": "yarn",
        },
    )
    max_config = SimpleNamespace(
        beta_fast=32,
        beta_slow=1,
        rope_factor=40,
        original_max_position_embeddings=4096,
        rope_max_timescale=10_000,
        rope_truncate=True,
    )

    _apply_yarn_rope_config(hf_config, max_config)

    self.assertEqual(hf_config.rope_theta, 10_000)
    self.assertEqual(hf_config.rope_scaling["type"], "yarn")
    self.assertEqual(hf_config.rope_scaling["mscale"], 0.707)
    self.assertEqual(hf_config.rope_scaling["mscale_all_dim"], 0.707)
    self.assertTrue(hf_config.rope_scaling["truncate"])


class MaxTextToHFLoRAConversionTest(unittest.TestCase):
  """Tests the conversion modes (Base, Adapter, Merged) in to_huggingface with LoRA support."""

  def setUp(self):
    super().setUp()
    self.base_key = "params-decoder-layers-layers_0-self_attention-query-kernel"
    self.a_key = self.base_key + "_lora_a"
    self.b_key = self.base_key + "_lora_b"
    self.scaling = 2.0

    # Simple weights for verification
    # W: (10, 2, 20), A: (10, 2, 4), B: (4, 2, 20)
    self.w_base = np.ones((10, 2, 20), dtype=np.float32)
    self.w_a = np.ones((10, 2, 4), dtype=np.float32) * 0.5
    self.w_b = np.ones((4, 2, 20), dtype=np.float32) * 0.5

    # Expected Merged: W + (B@A)*scaling
    # B@A for each head: (20, 4) @ (4, 10) -> (20, 10) wait, MaxText shapes:
    # MaxText A: (in, heads, rank), B: (rank, heads, out)
    # Merging logic: matmul(A[:, i, :], B[:, i, :]) -> (in, out)
    # head_delta = (0.5 * 0.5) * rank * scaling = 0.25 * 4 * 2.0 = 2.0
    # W_merged head = 1.0 + 2.0 = 3.0
    self.expected_merged_val = 3.0

  def test_get_lora_delta(self):
    lora_dict = {self.a_key: self.w_a, self.b_key: self.w_b}
    delta = _get_lora_delta(self.base_key, lora_dict, self.scaling)

    self.assertEqual(delta.shape, (10, 2, 20))
    self.assertTrue(np.allclose(delta, 2.0))

  def test_transform_weights_to_adapter(self):
    param_map = {self.base_key: "model.layers.0.self_attn.q_proj.weight"}
    lora_dict = {self.a_key: self.w_a, self.b_key: self.w_b}

    weights, modules = _transform_weights_to_adapter(param_map, lora_dict)

    self.assertIn("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", weights)
    self.assertIn("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", weights)
    self.assertEqual(weights["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"].shape, (4, 10))
    self.assertEqual(weights["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"].shape, (20, 4))
    self.assertIn("q_proj", modules)

    # 1. Scanned standard linear Case A (3D): [num_layers, input_dim, rank] & [num_layers, rank, output_dim]
    param_map_scanned_a = {
        "params-decoder-scanned_blocks-mlp-wi_0-kernel": [
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.1.mlp.gate_proj.weight",
        ]
    }
    # num_layers = 2, input_dim = 10, rank = 4, output_dim = 20
    data_a_scanned_a = np.ones((2, 10, 4), dtype=np.float32) * 0.5
    data_b_scanned_a = np.ones((2, 4, 20), dtype=np.float32) * 0.5
    lora_dict_scanned_a = {
        "params-decoder-scanned_blocks-mlp-wi_0-kernel_lora_a": data_a_scanned_a,
        "params-decoder-scanned_blocks-mlp-wi_0-kernel_lora_b": data_b_scanned_a,
    }
    weights_sa, _ = _transform_weights_to_adapter(param_map_scanned_a, lora_dict_scanned_a)
    self.assertIn("base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight", weights_sa)
    self.assertIn("base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight", weights_sa)
    # Since layer dimension is axis 0, layer 0 is data_a_scanned_a[0, :, :], which has shape (10, 4), transpose -> (4, 10)
    self.assertEqual(weights_sa["base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight"].shape, (4, 10))
    self.assertEqual(weights_sa["base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight"].shape, (20, 4))

    # 2. Scanned standard linear Case B (3D): [input_dim, num_layers, rank] & [rank, num_layers, output_dim]
    param_map_scanned_b = {
        "params-decoder-scanned_blocks-mlp-wo-kernel": [
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.1.mlp.down_proj.weight",
        ]
    }
    # num_layers = 2, input_dim = 10, rank = 4, output_dim = 20
    data_a_scanned_b = np.ones((10, 2, 4), dtype=np.float32) * 0.5
    data_b_scanned_b = np.ones((4, 2, 20), dtype=np.float32) * 0.5
    lora_dict_scanned_b = {
        "params-decoder-scanned_blocks-mlp-wo-kernel_lora_a": data_a_scanned_b,
        "params-decoder-scanned_blocks-mlp-wo-kernel_lora_b": data_b_scanned_b,
    }
    weights_sb, _ = _transform_weights_to_adapter(param_map_scanned_b, lora_dict_scanned_b)
    self.assertIn("base_model.model.model.layers.0.mlp.down_proj.lora_A.weight", weights_sb)
    self.assertIn("base_model.model.model.layers.0.mlp.down_proj.lora_B.weight", weights_sb)
    # Since layer dimension is axis 1, layer 0 is data_a_scanned_b[:, 0, :], which has shape (10, 4), transpose -> (4, 10)
    self.assertEqual(weights_sb["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"].shape, (4, 10))
    self.assertEqual(weights_sb["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"].shape, (20, 4))

  def test_transform_weights_to_full_model_merged(self):
    config = MagicMock()
    config.lora.lora_alpha = 32.0
    config.lora.lora_rank = 16.0  # scaling = 2.0

    state_dict = {self.base_key: self.w_base, self.a_key: self.w_a, self.b_key: self.w_b}
    param_map = {self.base_key: "model.layers.0.self_attn.q_proj.weight"}

    # Mock process_maxtext_param to just return the weight
    orig_proc = to_hf.process_maxtext_param
    to_hf.process_maxtext_param = lambda k, w, pm, hfm, sm, c: [(pm[k], w)]

    try:
      weights = _transform_weights_to_full_model(config, [self.base_key], state_dict, param_map, {}, {})
    finally:
      to_hf.process_maxtext_param = orig_proc

    self.assertIn("model.layers.0.self_attn.q_proj.weight", weights)
    self.assertTrue(np.allclose(weights["model.layers.0.self_attn.q_proj.weight"], self.expected_merged_val))

  def test_get_lora_delta_scanned_and_unscanned_variants(self):
    cases = [
        # (name, key, shape_a, shape_b, expected_shape, expected_val)
        ("2d_linear", "params-decoder-layers-layers_0-mlp-wi_0-kernel", (10, 4), (4, 20), (10, 20), 2.0),
        (
            "3d_unscanned_attn",
            "params-decoder-layers-layers_0-self_attention-query-kernel",
            (10, 2, 4),
            (4, 2, 20),
            (10, 2, 20),
            2.0,
        ),
        (
            "3d_scanned_linear_a",
            "params-decoder-scanned_blocks-mlp-wi_0-kernel",
            (3, 10, 4),
            (3, 4, 20),
            (3, 10, 20),
            2.0,
        ),
        ("3d_scanned_linear_b", "params-decoder-scanned_blocks-mlp-wo-kernel", (10, 3, 4), (4, 3, 20), (10, 3, 20), 2.0),
        (
            "4d_scanned_attn",
            "params-decoder-scanned_blocks-self_attention-query-kernel",
            (3, 10, 2, 4),
            (3, 4, 2, 20),
            (3, 10, 2, 20),
            2.0,
        ),
        ("edge_case_a", "params-decoder-scanned_blocks-mlp-wi_0-kernel", (3, 3, 3), (3, 3, 20), (3, 3, 20), 1.5),
        ("edge_case_b", "params-decoder-scanned_blocks-mlp-wo-kernel", (3, 3, 3), (3, 3, 20), (3, 3, 20), 1.5),
    ]

    for name, key, shape_a, shape_b, expected_shape, expected_val in cases:
      with self.subTest(name=name):
        state_dict = {
            f"{key}_lora_a": np.ones(shape_a, dtype=np.float32) * 0.5,
            f"{key}_lora_b": np.ones(shape_b, dtype=np.float32) * 0.5,
        }
        delta = _get_lora_delta(key, state_dict, 2.0)
        self.assertEqual(delta.shape, expected_shape)
        self.assertTrue(np.allclose(delta, expected_val))


class HFToMaxTextLoRAConversionTest(unittest.TestCase):
  """Tests the conversion logic in to_maxtext with LoRA support."""

  def test_convert_hf_lora_key_to_maxtext(self):
    param_mapping = {
        "params-decoder-layers-layers_0-self_attention-query-kernel": "model.layers.0.self_attn.q_proj.weight",
        "params-decoder-layers-layers_1-mlp-wi_0-kernel": [
            "model.layers.1.mlp.gate_proj.weight",
            "model.layers.1.mlp.up_proj.weight",
        ],
    }

    # Simple 1-to-1
    mt_key, idx = convert_hf_lora_key_to_maxtext(
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", param_mapping
    )
    self.assertEqual(mt_key, "params-decoder-layers-layers_0-self_attention-query-kernel")
    self.assertIsNone(idx)

    # Scanned/List mapping
    mt_key, idx = convert_hf_lora_key_to_maxtext(
        "base_model.model.model.layers.1.mlp.up_proj.lora_B.weight", param_mapping
    )
    self.assertEqual(mt_key, "params-decoder-layers-layers_1-mlp-wi_0-kernel")
    self.assertEqual(idx, 1)

  def test_process_and_stack_weights(self):
    config = MagicMock()
    config.model_name = "llama3.1-8b"
    config.head_dim = 128

    # 1. Non-scanned case
    indexed = {0: np.ones((10, 20))}
    stacked = _process_and_stack_weights(indexed, False, 1, 0, np.float32, "test", "suffix", config)
    self.assertEqual(stacked.shape, (20, 10))  # Transposed

    # 2. Scanned case (stacking along layers)
    indexed = {0: np.ones((10, 20)) * 1.0, 1: np.ones((10, 20)) * 2.0}
    stacked = _process_and_stack_weights(indexed, True, 2, 0, np.float32, "test", "suffix", config)
    self.assertEqual(stacked.shape, (2, 20, 10))
    self.assertEqual(stacked[1, 0, 0], 2.0)


class ParamKeyPartsFromPathTest(unittest.TestCase):
  """Tests param_key_parts_from_path with different path tuple entries."""

  def test_param_key_parts_from_path(self):
    # pylint: disable=import-outside-toplevel
    from maxtext.checkpoint_conversion.utils.utils import param_key_parts_from_path

    # Mock JAX/NNX path key components
    class MockDictKey:

      def __init__(self, key):
        self.key = key

    class MockSequenceKey:

      def __init__(self, idx):
        self.idx = idx

    class MockGetAttrKey:

      def __init__(self, name):
        self.name = name

    # Test basic string path keys
    path = (
        MockDictKey("decoder"),
        MockGetAttrKey("layers"),
        MockSequenceKey(0),
        MockDictKey("kernel"),
        MockDictKey("value"),
    )
    result = param_key_parts_from_path(path)
    self.assertEqual(result, ["decoder", "layers_0", "kernel"])

    # Test pure string path
    path = ("decoder", "layers", "kernel")
    result = param_key_parts_from_path(path)
    self.assertEqual(result, ["decoder", "layers", "kernel"])

    # Test trailing value segment dropped
    path = ("decoder", "layers", "kernel", "value")
    result = param_key_parts_from_path(path)
    self.assertEqual(result, ["decoder", "layers", "kernel"])

    # Test numeric string round-trip folding
    path = ("decoder", "layers", "0", "kernel")
    result = param_key_parts_from_path(path)
    self.assertEqual(result, ["decoder", "layers_0", "kernel"])

  def test_get_maxtext_model_info(self):
    # pylint: disable=import-outside-toplevel
    from maxtext.configs import pyconfig
    from tests.utils.test_helpers import get_test_config_path
    from maxtext.checkpoint_conversion.to_maxtext import get_maxtext_model_info

    # Initialize a small test config
    cfg = pyconfig.initialize(
        [
            None,
            get_test_config_path(),
            "run_name=gemma4_small_test",
            "decoder_block=gemma4_small",
            "model_name=gemma4-e2b",
            "scan_layers=False",
            "attention=dot_product",
            "num_decoder_layers=2",
            "num_kv_shared_layers=1",
            "base_emb_dim=128",
            "base_num_query_heads=4",
            "base_num_kv_heads=4",
            "base_mlp_dim=256",
            "dtype=float32",
            "weight_dtype=float32",
            "hidden_size_per_layer_input=128",
            "vocab_size_per_layer_input=256",
            "vocab_size=256",
            "skip_jax_distributed_system=True",
        ],
        override_model_config=True,
    )

    model_info, treedef = get_maxtext_model_info(cfg)
    self.assertIsNotNone(model_info)
    self.assertIsNotNone(treedef)
    self.assertTrue(any("decoder" in k for k in model_info))


class CheckpointMergingTest(unittest.TestCase):
  """Tests the recursive_update and load_orbax_checkpoint functions to ensure we don't overwrite weights."""

  def test_recursive_update(self):

    base = {
        "params": {
            "decoder": {
                "layers": {
                    "kernel": np.ones((4, 4)),
                }
            }
        }
    }
    lora = {
        "params": {
            "decoder": {
                "layers": {
                    "kernel_lora_a": np.ones((4, 2)),
                    "kernel_lora_b": np.ones((2, 4)),
                }
            }
        }
    }

    merged = {}
    _recursive_update(merged, base)
    _recursive_update(merged, lora)

    # Verify that both base and lora weights are present and not overwritten
    self.assertIn("kernel", merged["params"]["decoder"]["layers"])
    self.assertIn("kernel_lora_a", merged["params"]["decoder"]["layers"])
    self.assertIn("kernel_lora_b", merged["params"]["decoder"]["layers"])
    np.testing.assert_array_equal(merged["params"]["decoder"]["layers"]["kernel"], np.ones((4, 4)))
    np.testing.assert_array_equal(merged["params"]["decoder"]["layers"]["kernel_lora_a"], np.ones((4, 2)))
    np.testing.assert_array_equal(merged["params"]["decoder"]["layers"]["kernel_lora_b"], np.ones((2, 4)))

  @unittest.mock.patch("maxtext.checkpoint_conversion.utils.utils.ocp.Checkpointer")
  @unittest.mock.patch("maxtext.checkpoint_conversion.utils.utils.epath.Path")
  @unittest.mock.patch("maxtext.checkpoint_conversion.utils.utils.jax.devices")
  def test_load_orbax_checkpoint_recursive_merge(self, mock_jax_devices, _mock_path, mock_checkpointer_cls):

    # Mock jax devices
    mock_jax_devices.return_value = [MagicMock()]

    # Mock Orbax Checkpointer and its restore results
    mock_ckptr = MagicMock()
    mock_checkpointer_cls.return_value = mock_ckptr

    # Base checkpoint metadata and content
    base_metadata = MagicMock()
    base_metadata.item_metadata.tree = {"params": {"decoder": {"layers": {"kernel": MagicMock(shape=(4, 4))}}}}
    base_restore_content = {"params": {"decoder": {"layers": {"kernel": np.ones((4, 4))}}}}

    # LoRA checkpoint metadata and content
    lora_metadata = MagicMock()
    lora_metadata.item_metadata.tree = {
        "params": {
            "decoder": {
                "layers": {
                    "kernel_lora_a": MagicMock(shape=(4, 2)),
                    "kernel_lora_b": MagicMock(shape=(2, 4)),
                }
            }
        }
    }
    lora_restore_content = {
        "params": {
            "decoder": {
                "layers": {
                    "kernel_lora_a": np.ones((4, 2)),
                    "kernel_lora_b": np.ones((2, 4)),
                }
            }
        }
    }

    # Mock metadata and restore calls
    mock_ckptr.metadata.side_effect = [base_metadata, lora_metadata]
    mock_ckptr.restore.side_effect = [base_restore_content, lora_restore_content]

    # Create dummy config
    config = MagicMock()
    config.checkpoint_storage_concurrent_gb = 8
    config.checkpoint_storage_use_ocdbt = True
    config.checkpoint_storage_use_zarr3 = True
    config.load_parameters_path = "gs://base-bucket/checkpoints"
    config.lora.lora_restore_path = "gs://lora-bucket/checkpoints"

    # Load and merge
    merged = load_orbax_checkpoint(config)

    # Assert checkpointer was called twice and restored both
    self.assertEqual(mock_ckptr.restore.call_count, 2)

    # Verify that the keys are recursively merged correctly!
    self.assertIn("kernel", merged["params"]["decoder"]["layers"])
    self.assertIn("kernel_lora_a", merged["params"]["decoder"]["layers"])
    self.assertIn("kernel_lora_b", merged["params"]["decoder"]["layers"])


class Gemma3And4CheckpointConversionTest(unittest.TestCase):
  """Explicitly tests Gemma 3 and Gemma 4 formats for base, adapter-only, and merged weight transformations."""

  def test_gemma3_base_and_adapter_conversion(self):
    # Gemma 3 configuration simulation
    # Scanned layers weight shapes
    # Query weight: [layers, input_dim, heads, head_dim]
    # For Gemma 3: 4D tensor for attention query
    key = "params-decoder-scanned_blocks-self_attention-query-kernel"
    a_key = key + "_lora_a"
    b_key = key + "_lora_b"

    # 4D scanned attention shapes: [num_layers, input_dim, heads, rank]
    # num_layers = 2, input_dim = 16, heads = 2, rank = 4, output_dim = 16
    data_a = np.ones((2, 16, 2, 4), dtype=np.float32) * 0.5
    data_b = np.ones((2, 4, 2, 16), dtype=np.float32) * 0.5

    param_map = {
        key: [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.self_attn.q_proj.weight",
        ]
    }
    lora_dict = {a_key: data_a, b_key: data_b}

    # 1. Test Adapter-only transformation
    weights, _ = _transform_weights_to_adapter(param_map, lora_dict)
    self.assertIn("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", weights)
    self.assertIn("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", weights)
    self.assertIn("base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight", weights)
    self.assertIn("base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight", weights)

    # 2. Test Delta contraction / Merged transformation math
    delta = _get_lora_delta(key, lora_dict, lora_scaling=2.0)
    # Expected delta shape matches original query weight shape: [2, 16, 2, 16]
    self.assertEqual(delta.shape, (2, 16, 2, 16))
    # Math: einsum("lipr,lrpo->lipo", A, B) * 2.0
    # For each slice: matmul(0.5, 0.5) * rank * scaling = 0.25 * 4 * 2.0 = 2.0
    self.assertTrue(np.allclose(delta, 2.0))

  def test_gemma4_base_and_adapter_conversion(self):
    # Gemma 4 configuration simulation
    # Scanned layers standard linear weight shapes (e.g. gate_proj, up_proj)
    # 3D scanned linear shape Case A: [num_layers, input_dim, rank] & [num_layers, rank, output_dim]
    key = "params-decoder-scanned_blocks-mlp-wi_0-kernel"
    a_key = key + "_lora_a"
    b_key = key + "_lora_b"

    # num_layers = 2, input_dim = 16, rank = 4, output_dim = 32
    data_a = np.ones((2, 16, 4), dtype=np.float32) * 0.5
    data_b = np.ones((2, 4, 32), dtype=np.float32) * 0.5

    param_map = {
        key: [
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.1.mlp.gate_proj.weight",
        ]
    }
    lora_dict = {a_key: data_a, b_key: data_b}

    # 1. Test Adapter-only transformation
    weights, _ = _transform_weights_to_adapter(param_map, lora_dict)
    self.assertIn("base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight", weights)
    self.assertIn("base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight", weights)

    # 2. Test Delta contraction / Merged transformation math
    delta = _get_lora_delta(key, lora_dict, lora_scaling=2.0)
    # Expected delta shape matches original gate weight shape: [2, 16, 32]
    self.assertEqual(delta.shape, (2, 16, 32))
    # Math: einsum("lir,lro->lio", A, B) * 2.0 -> 0.25 * 4 * 2.0 = 2.0
    self.assertTrue(np.allclose(delta, 2.0))

  def test_validate_architecture_multimodal_nested_text_config(self):
    class MockTextConfig:
      """Mock TextConfig for testing."""

      def __init__(self):
        self.hidden_size = 2816
        self.intermediate_size = 2112
        self.num_hidden_layers = 30
        self.num_attention_heads = 16
        self.vocab_size = 262144
        self.global_head_dim = 512
        self.num_global_key_value_heads = 2

      @property
      def head_dim(self):
        raise RuntimeError("Ambiguous per-layer attribute")

      @property
      def num_key_value_heads(self):
        raise RuntimeError("Ambiguous per-layer attribute")

    text_cfg = MockTextConfig()
    hf_config = SimpleNamespace(text_config=text_cfg)
    max_config = SimpleNamespace(
        emb_dim=2816,
        mlp_dim=2112,
        num_decoder_layers=30,
        num_query_heads=16,
        global_num_kv_heads=2,
        global_head_dim=512,
        vocab_size=262144,
        attention_type="dot_product",
        model_name="gemma4-26b",
    )

    # Should validate nested text_config without error
    _validate_or_update_architecture(hf_config, max_config, override=False)

  def test_gemma4_shape_mapping_per_layer_config(self):
    cfg = {
        "text_config": {
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "num_hidden_layers": 6,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "num_global_key_value_heads": 2,
            "vocab_size": 262144,
            "num_experts": 128,
            "moe_intermediate_size": 704,
            "per_layer_config": {
                "05": {"head_dim": 512, "num_key_value_heads": 2},
            },
        }
    }
    shapes = GEMMA4_HF_WEIGHTS_TO_SHAPE(cfg)
    # Layer 0: sliding window attention
    self.assertEqual(shapes["model.layers.0.self_attn.q_proj.weight"], [4096, 2816])
    self.assertEqual(shapes["model.layers.0.self_attn.k_proj.weight"], [2048, 2816])
    # Layer 5: global full attention from per_layer_config
    self.assertEqual(shapes["model.layers.5.self_attn.q_proj.weight"], [8192, 2816])
    self.assertEqual(shapes["model.layers.5.self_attn.k_proj.weight"], [1024, 2816])
    self.assertEqual(shapes["model.layers.5.self_attn.q_norm.weight"], [512])

  def test_get_gemma4_layer_attention_dims(self):
    text_cfg = {
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 256,
        "global_head_dim": 512,
        "num_global_key_value_heads": 2,
        "per_layer_config": {
            "05": {"head_dim": 512, "num_key_value_heads": 2},
        },
    }
    # Sliding layer (layer 0)
    q, kv, norm = _get_gemma4_layer_attention_dims(text_cfg, 0, is_global=False)
    self.assertEqual(q, 16 * 256)
    self.assertEqual(kv, 8 * 256)
    self.assertEqual(norm, 256)

    # Global layer with per_layer_config override (layer 5)
    q, kv, norm = _get_gemma4_layer_attention_dims(text_cfg, 5, is_global=True)
    self.assertEqual(q, 16 * 512)
    self.assertEqual(kv, 2 * 512)
    self.assertEqual(norm, 512)

  def test_gemma4_12b_validate_or_update_architecture_no_override(self):
    from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
    from tests.utils.test_helpers import get_test_config_path  # pylint: disable=import-outside-toplevel

    real_cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        model_name="gemma4-12b",
        run_name="test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
    )
    hf_cfg = hf_model_configs.HF_MODEL_CONFIGS["gemma4-12b"]
    with self.subTest(name="text_config_is_attribute_object"):
      self.assertEqual(hf_cfg.text_config.hidden_size, real_cfg.base_emb_dim)
      self.assertEqual(hf_cfg.text_config.num_hidden_layers, real_cfg.base_num_decoder_layers)
    with self.subTest(name="registry_config"):
      _validate_or_update_architecture(hf_cfg, real_cfg, override=False)

  def test_gemma4_12b_validate_or_update_architecture_rejects_mismatch(self):
    # pylint: disable=import-outside-toplevel
    from maxtext.configs import pyconfig
    from tests.utils.test_helpers import get_test_config_path

    real_cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        model_name="gemma4-12b",
        run_name="test",
        enable_checkpointing=False,
        base_num_decoder_layers=4,
        skip_jax_distributed_system=True,
        override_model_config=True,
    )
    hf_cfg = hf_model_configs.HF_MODEL_CONFIGS["gemma4-12b"]
    with self.assertRaisesRegex(ValueError, "num_hidden_layers"):
      _validate_or_update_architecture(hf_cfg, real_cfg, override=False)

  def test_gemma4_12b_encoder_free_passthrough(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      kept = {
          "model.vision_embedder.patch_dense.weight": np.arange(12, dtype=np.float32).reshape(3, 4),
          "model.embed_vision.embedding_projection.weight": np.ones((4, 4), dtype=np.float32),
          "model.embed_audio.embedding_projection.weight": np.full((4, 2), 2.5, dtype=np.float32),
      }
      ignored = {"model.language_model.layers.0.mlp.gate_proj.weight": np.zeros((4, 4), dtype=np.float32)}
      numpy_save_file({**kept, **ignored}, os.path.join(tmpdir, "model.safetensors"))
      # pylint: disable=protected-access
      loaded = load_passthrough_hf_weights_by_prefix(tmpdir, to_hf._ENCODER_FREE_PASSTHROUGH_PREFIXES)
      self.assertEqual(set(loaded), set(kept))
      np.testing.assert_array_equal(
          loaded["model.vision_embedder.patch_dense.weight"], kept["model.vision_embedder.patch_dense.weight"]
      )
      np.testing.assert_array_equal(
          loaded["model.embed_vision.embedding_projection.weight"],
          kept["model.embed_vision.embedding_projection.weight"],
      )
      np.testing.assert_array_equal(
          loaded["model.embed_audio.embedding_projection.weight"],
          kept["model.embed_audio.embedding_projection.weight"],
      )

  def test_passthrough_skips_gcs_source(self):
    # pylint: disable=protected-access
    with mock.patch.object(conv_utils.max_logging, "warning") as mock_warn:
      loaded = load_passthrough_hf_weights_by_prefix("gs://bucket/model", to_hf._ENCODER_FREE_PASSTHROUGH_PREFIXES)
    self.assertEqual(loaded, {})
    mock_warn.assert_called_once()

  def test_passthrough_hub_downloads_only_matching_shards(self):
    """Hub repo passthrough uses model.safetensors.index.json to download only needed shards."""
    # pylint: disable=protected-access
    with tempfile.TemporaryDirectory() as tmpdir:
      shard_needed = os.path.join(tmpdir, "model-00001-of-00002.safetensors")
      shard_unused = os.path.join(tmpdir, "model-00002-of-00002.safetensors")
      index_file = os.path.join(tmpdir, "model.safetensors.index.json")
      kept_arr = np.arange(6, dtype=np.float32).reshape(2, 3)
      numpy_save_file({"model.vision_embedder.patch_dense.weight": kept_arr}, shard_needed)
      numpy_save_file({"model.language_model.layers.0.mlp.gate_proj.weight": np.zeros((2, 2), np.float32)}, shard_unused)
      with open(index_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "weight_map": {
                    "model.vision_embedder.patch_dense.weight": "model-00001-of-00002.safetensors",
                    "model.language_model.layers.0.mlp.gate_proj.weight": "model-00002-of-00002.safetensors",
                }
            },
            f,
        )

      downloaded = []

      def _fake_download(repo_id, filename, token=None):
        del repo_id, token
        downloaded.append(filename)
        return os.path.join(tmpdir, filename)

      with mock.patch.object(conv_utils, "hf_hub_download", side_effect=_fake_download):
        loaded = load_passthrough_hf_weights_by_prefix("org/fake-repo", to_hf._ENCODER_FREE_PASSTHROUGH_PREFIXES)
      self.assertEqual(downloaded, ["model.safetensors.index.json", "model-00001-of-00002.safetensors"])
      self.assertEqual(set(loaded), {"model.vision_embedder.patch_dense.weight"})
      np.testing.assert_array_equal(loaded["model.vision_embedder.patch_dense.weight"], kept_arr)

  def test_passthrough_local_skips_existing_keys(self):
    """Local passthrough omits keys already present in `existing_keys`."""
    # pylint: disable=protected-access
    with tempfile.TemporaryDirectory() as tmpdir:
      existing_key = "model.vision_embedder.patch_dense.weight"
      fresh_key = "model.embed_vision.embedding_projection.weight"
      fresh_arr = np.arange(8, dtype=np.float32).reshape(2, 4)
      numpy_save_file(
          {existing_key: np.ones((2, 2), dtype=np.float32), fresh_key: fresh_arr},
          os.path.join(tmpdir, "model.safetensors"),
      )
      loaded = load_passthrough_hf_weights_by_prefix(
          tmpdir,
          to_hf._ENCODER_FREE_PASSTHROUGH_PREFIXES,
          existing_keys={existing_key},
      )
      with self.subTest(name="only_fresh_key_loaded"):
        self.assertEqual(set(loaded), {fresh_key})
      with self.subTest(name="values_match"):
        np.testing.assert_array_equal(loaded[fresh_key], fresh_arr)

  def test_passthrough_hub_existing_keys_skips_shard_download(self):
    """Hub passthrough skips downloading shards whose matching keys are all in `existing_keys`."""
    # pylint: disable=protected-access
    with tempfile.TemporaryDirectory() as tmpdir:
      existing_key = "model.vision_embedder.patch_dense.weight"
      fresh_key = "model.embed_vision.embedding_projection.weight"
      fresh_arr = np.arange(6, dtype=np.float32).reshape(2, 3)
      shard_skipped = os.path.join(tmpdir, "model-00001-of-00002.safetensors")
      shard_needed = os.path.join(tmpdir, "model-00002-of-00002.safetensors")
      index_file = os.path.join(tmpdir, "model.safetensors.index.json")
      numpy_save_file({existing_key: np.ones((2, 2), dtype=np.float32)}, shard_skipped)
      numpy_save_file({fresh_key: fresh_arr}, shard_needed)
      with open(index_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "weight_map": {
                    existing_key: "model-00001-of-00002.safetensors",
                    fresh_key: "model-00002-of-00002.safetensors",
                }
            },
            f,
        )
      downloaded = []

      def _fake_download(repo_id, filename, token=None):
        del repo_id, token
        downloaded.append(filename)
        return os.path.join(tmpdir, filename)

      with mock.patch.object(conv_utils, "hf_hub_download", side_effect=_fake_download):
        loaded = load_passthrough_hf_weights_by_prefix(
            "org/fake-repo",
            to_hf._ENCODER_FREE_PASSTHROUGH_PREFIXES,
            existing_keys={existing_key},
        )
      with self.subTest(name="skipped_existing_shard"):
        self.assertEqual(downloaded, ["model.safetensors.index.json", "model-00002-of-00002.safetensors"])
      with self.subTest(name="loaded_only_fresh_key"):
        self.assertEqual(set(loaded), {fresh_key})
        np.testing.assert_array_equal(loaded[fresh_key], fresh_arr)

  def test_passthrough_hub_falls_back_to_single_file_safetensors(self):
    # pylint: disable=protected-access
    with tempfile.TemporaryDirectory() as tmpdir:
      single_file = os.path.join(tmpdir, "model.safetensors")
      kept_arr = np.arange(6, dtype=np.float32).reshape(2, 3)
      numpy_save_file({"model.vision_embedder.patch_dense.weight": kept_arr}, single_file)
      downloaded = []

      def _fake_download(repo_id, filename, token=None):
        del repo_id, token
        downloaded.append(filename)
        if filename == "model.safetensors.index.json":
          raise FileNotFoundError("no index")
        return single_file

      with mock.patch.object(conv_utils, "hf_hub_download", side_effect=_fake_download):
        loaded = load_passthrough_hf_weights_by_prefix("org/single-file", to_hf._ENCODER_FREE_PASSTHROUGH_PREFIXES)
      self.assertEqual(downloaded, ["model.safetensors.index.json", "model.safetensors"])
      self.assertEqual(set(loaded), {"model.vision_embedder.patch_dense.weight"})
      np.testing.assert_array_equal(loaded["model.vision_embedder.patch_dense.weight"], kept_arr)

  def test_passthrough_hub_returns_empty_when_no_safetensors_exist(self):
    # pylint: disable=protected-access
    with (
        mock.patch.object(conv_utils, "hf_hub_download", side_effect=conv_utils.EntryNotFoundError("missing")),
        mock.patch.object(conv_utils.max_logging, "warning") as mock_warn,
    ):
      loaded = load_passthrough_hf_weights_by_prefix("org/tokenizer-only", to_hf._ENCODER_FREE_PASSTHROUGH_PREFIXES)
    with self.subTest(name="empty_dict"):
      self.assertEqual(loaded, {})
    with self.subTest(name="warning_logged"):
      mock_warn.assert_called_once()

  def test_passthrough_falls_back_to_raw_slice_on_type_error(self):
    # pylint: disable=protected-access
    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt = os.path.join(tmpdir, "model.safetensors")
      kept_arr = np.arange(6, dtype=np.float32).reshape(2, 3)
      numpy_save_file({"model.vision_embedder.patch_dense.weight": kept_arr}, ckpt)

      class _FailingHandle:
        """Minimal safe_open stub whose get_tensor raises TypeError to exercise raw-slice fallback."""

        def __enter__(self):
          return self

        def __exit__(self, exc_type, exc, tb):
          return False

        def keys(self):
          return ["model.vision_embedder.patch_dense.weight"]

        def get_tensor(self, key):
          del key
          raise TypeError("unsupported dtype")

      with mock.patch.object(conv_utils, "safe_open", return_value=_FailingHandle()):
        loaded = load_passthrough_hf_weights_by_prefix(tmpdir, to_hf._ENCODER_FREE_PASSTHROUGH_PREFIXES)
      self.assertEqual(set(loaded), {"model.vision_embedder.patch_dense.weight"})
      np.testing.assert_array_equal(loaded["model.vision_embedder.patch_dense.weight"], kept_arr)

  def _run_transform_and_save_for_model_type(self, model_type: str, vision_config: dict):
    """Helper calling _transform_and_save_weights with stubbed transform/save and returning passthrough mock."""
    config = SimpleNamespace(use_multimodal=False)
    hf_config_obj = SimpleNamespace(to_dict=lambda: {"model_type": model_type, "vision_config": vision_config})
    base_weights = {"model.language_model.embed_tokens.weight": np.zeros((2, 2), dtype=np.float32)}
    extra_weights = {"model.vision_embedder.patch_dense.weight": np.ones((2, 2), dtype=np.float32)}
    with (
        mock.patch.object(to_hf, "_transform_weights_to_full_model", return_value=dict(base_weights)),
        mock.patch.object(to_hf, "load_passthrough_hf_weights_by_prefix", return_value=extra_weights) as mock_pass,
        mock.patch.object(to_hf, "save_model_files") as mock_save,
    ):
      _transform_and_save_weights(
          config=config,
          lora_restore_path="",
          load_parameters_path="/fake/ckpt",
          param_map={},
          maxtext_state_dict={},
          filtered_map_keys=[],
          hook_fn_map={},
          shape_map={},
          output_directory="/fake/out",
          hf_config_obj=hf_config_obj,
          tokenizer=None,
          processor=None,
          passthrough_source="/fake/src",
          hf_token=None,
      )
    return mock_pass, mock_save

  def test_transform_and_save_weights_calls_passthrough_for_gemma4_unified(self):
    mock_pass, mock_save = self._run_transform_and_save_for_model_type("gemma4_unified", {"mm_embed_dim": 3840})
    mock_pass.assert_called_once()
    saved_weights = mock_save.call_args.args[0]
    self.assertIn("model.vision_embedder.patch_dense.weight", saved_weights)

  def test_transform_and_save_weights_skips_passthrough_for_qwen3_vl(self):
    mock_pass, mock_save = self._run_transform_and_save_for_model_type("qwen3_vl", {"depth": 24})
    mock_pass.assert_not_called()
    self.assertNotIn("model.vision_embedder.patch_dense.weight", mock_save.call_args.args[0])

  def test_transform_and_save_weights_skips_passthrough_for_qwen3_5(self):
    mock_pass, mock_save = self._run_transform_and_save_for_model_type("qwen3_5", {"depth": 24})
    mock_pass.assert_not_called()
    self.assertNotIn("model.vision_embedder.patch_dense.weight", mock_save.call_args.args[0])

  def test_transform_and_save_weights_skips_passthrough_for_gemma4(self):
    mock_pass, mock_save = self._run_transform_and_save_for_model_type("gemma4", {"num_hidden_layers": 27})
    mock_pass.assert_not_called()
    self.assertNotIn("model.vision_embedder.patch_dense.weight", mock_save.call_args.args[0])


if __name__ == "__main__":
  unittest.main()
