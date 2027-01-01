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

"""Tests for to_maxtext.py"""

import contextlib
import dataclasses
import json
import os
import struct
import tempfile
import threading
import types
import unittest
from unittest import mock
from absl.testing import absltest
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import orbax.checkpoint as ocp
import pytest
import transformers

try:
  import torch
except ImportError:
  torch = None

pytestmark = [pytest.mark.decoupled_target]

from maxtext.checkpoint_conversion import to_maxtext
from maxtext.checkpoint_conversion.to_maxtext import (
    _build_multi_axis_stacked_tensor,
    _build_single_axis_stacked_tensor,
    _convert_tensor_to_numpy,
    _extract_conversion_args,
    _param_save_dtype,
    resolve_scale_key,
)
from maxtext.checkpoint_conversion.utils import dequantize
from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.checkpoint_conversion.utils.dequantize import dequantize_fp8_scale_inv
from maxtext.checkpoint_conversion.utils import utils as conversion_utils
from maxtext.checkpoint_conversion.utils.utils import (
    load_hf_dict_from_transformers,
    load_orbax_checkpoint,
    process_maxtext_param,
)
from maxtext.configs.types import DType


class ResolveScaleKeyTest(unittest.TestCase):

  def test_exact_match(self):
    container = {"model.layers.0.mlp.gate.weight": 1}
    self.assertEqual(resolve_scale_key("model.layers.0.mlp.gate.weight", container), "model.layers.0.mlp.gate.weight")

  def test_weight_scale_to_weight_scale_inv_fallback(self):
    container = {"model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": 1}
    resolved = resolve_scale_key("model.layers.0.mlp.experts.0.gate_proj.weight_scale", container)
    self.assertEqual(resolved, "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv")

  def test_unmatched_key_returns_original(self):
    container = {}
    self.assertEqual(
        resolve_scale_key("model.layers.0.mlp.experts.0.gate_proj.weight_scale", container),
        "model.layers.0.mlp.experts.0.gate_proj.weight_scale",
    )


class ConvertTensorToNumpyTest(unittest.TestCase):

  def test_torch_float8_e4m3fn_to_numpy(self):
    if torch is None:
      self.skipTest("torch not available")
    t = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32).to(torch.float8_e4m3fn)
    arr = _convert_tensor_to_numpy(t, save_dtype="float8_e4m3fn")
    self.assertEqual(arr.dtype, ml_dtypes.float8_e4m3fn)
    self.assertEqual(arr.shape, (3,))

  def test_torch_float8_e4m3fn_to_float32(self):
    if torch is None:
      self.skipTest("torch not available")
    t = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32).to(torch.float8_e4m3fn)
    arr = _convert_tensor_to_numpy(t, save_dtype="float32")
    self.assertEqual(arr.dtype, np.float32)

  def test_torch_bfloat16_to_numpy(self):
    if torch is None:
      self.skipTest("torch not available")
    t = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    arr = _convert_tensor_to_numpy(t, save_dtype="bfloat16")
    self.assertEqual(arr.dtype, ml_dtypes.bfloat16)

  def test_numpy_passthrough(self):
    arr_in = np.array([1.0, 2.0], dtype=np.float32)
    arr_out = _convert_tensor_to_numpy(arr_in, save_dtype="float8_e4m3fn")
    self.assertTrue(np.array_equal(arr_in, arr_out))


class ParamSaveDtypeTest(unittest.TestCase):
  """DeepSeek-V4 router bias and tid2eid must not be rounded to bf16."""

  def test_router_state_saved_as_float32(self):
    self.assertEqual(_param_save_dtype("MoEBiasVar-decoder-layers_3-mlp-MoeBlock_0-gate-bias", "bfloat16"), "float32")
    self.assertEqual(_param_save_dtype("Tid2EidVar-decoder-layers_0-mlp-MoeBlock_0-tid2eid", "bfloat16"), "float32")

  def test_other_params_keep_save_dtype(self):
    self.assertEqual(_param_save_dtype("params-decoder-layers_3-mlp-MoeBlock_0-gate-kernel", "bfloat16"), "bfloat16")
    self.assertEqual(_param_save_dtype(("params-a", "params-b"), "bfloat16"), "bfloat16")

  def test_model_specific_float32_params(self):
    muse_fp32_keys = (
        "params-decoder-scanned_blocks-layers_0-moe_block-gate-kernel",
        "params-decoder-scanned_blocks-layers_0-moe_block-gate-bias",
        "params-decoder-scanned_blocks-layers_0-post_attention_residual_gate-gate",
        "params-decoder-layers_0-post_feedforward_residual_gate-gate",
    )
    for key in muse_fp32_keys:
      self.assertEqual(_param_save_dtype(key, "bfloat16", "muse-spark-816b-a42b"), "float32")
      self.assertEqual(_param_save_dtype(key, DType.BFLOAT16, "muse-spark-816b-a42b"), "float32")
      self.assertEqual(_param_save_dtype(key, jnp.bfloat16, "muse-spark-816b-a42b"), "float32")
      self.assertEqual(_param_save_dtype(key, "bfloat16", "qwen3-30b-a3b"), "bfloat16")
      self.assertEqual(_param_save_dtype(key, "bfloat16"), "bfloat16")

    ds4_models = ("deepseek4-tiny", "deepseek4-284b", "deepseek4-1600b")
    ds4_fp32_keys = (
        "params-decoder-layers_0-mhc_attention-pre_alpha",
        "params-decoder-layers_0-mhc_attention-pre_beta",
        "params-decoder-layers_0-mhc_attention-pre_alpha_scale",
        "params-decoder-layers_0-mhc_attention-post_alpha",
        "params-decoder-layers_0-mhc_attention-post_beta",
        "params-decoder-layers_0-mhc_attention-post_alpha_scale",
        "params-decoder-layers_0-mhc_attention-res_alpha",
        "params-decoder-layers_0-mhc_attention-res_beta",
        "params-decoder-layers_0-mhc_attention-res_alpha_scale",
        "params-decoder-layers_0-mhc_mlp-pre_alpha",
        "params-decoder-layers_0-mhc_mlp-pre_beta",
        "params-decoder-layers_0-mhc_mlp-pre_alpha_scale",
        "params-decoder-layers_0-mhc_mlp-post_alpha",
        "params-decoder-layers_0-mhc_mlp-post_beta",
        "params-decoder-layers_0-mhc_mlp-post_alpha_scale",
        "params-decoder-layers_0-mhc_mlp-res_alpha",
        "params-decoder-layers_0-mhc_mlp-res_beta",
        "params-decoder-layers_0-mhc_mlp-res_alpha_scale",
        "params-decoder-layers_2-self_attention-csa_compressor-position_bias",
        "params-decoder-layers_2-self_attention-csa_compressor-indexer-position_bias",
        "params-decoder-layers_3-self_attention-hca_compressor-position_bias",
    )
    for key in ds4_fp32_keys:
      for model_name in ds4_models:
        self.assertEqual(_param_save_dtype(key, "bfloat16", model_name), "float32", (model_name, key))
      self.assertEqual(_param_save_dtype(key, "bfloat16", "qwen3-30b-a3b"), "bfloat16", key)
      self.assertEqual(_param_save_dtype(key, "bfloat16"), "bfloat16", key)
    regular_key = "params-decoder-layers_0-self_attention-wq_a-kernel"
    for model_name in ds4_models:
      self.assertEqual(_param_save_dtype(regular_key, "bfloat16", model_name), "bfloat16", model_name)

  def test_process_maxtext_param_preserves_full_precision_keys(self):
    arr = np.array([1.1234567, -0.9876543], dtype=np.float32)
    gate_key = "params-decoder-layers_0-post_attention_residual_gate-gate"
    proj_key = "params-decoder-layers_0-self_attention-query-kernel"
    param_map = {gate_key: "hf.gate", proj_key: "hf.proj"}
    hf_shape_map = {"hf.gate": [2], "hf.proj": [2]}
    cfg = types.SimpleNamespace(weight_dtype=DType.BFLOAT16, model_name="muse-spark-816b-a42b")
    gate_outputs = process_maxtext_param(gate_key, arr, param_map, {}, hf_shape_map, cfg)
    proj_outputs = process_maxtext_param(proj_key, arr, param_map, {}, hf_shape_map, cfg)
    self.assertEqual(len(gate_outputs), 1)
    self.assertEqual(len(proj_outputs), 1)
    gate_out, proj_out = gate_outputs[0][1], proj_outputs[0][1]
    self.assertEqual(gate_out.dtype, np.float32)
    np.testing.assert_array_equal(gate_out, arr)
    self.assertEqual(proj_out.dtype, ml_dtypes.bfloat16)

  def test_load_orbax_checkpoint_preserves_full_precision_keys(self):
    fp32_vals = np.array([47.3456789, -16.061234], dtype=np.float32)
    ckpt_tree = {
        "params": {
            "params": {
                "decoder": {
                    "layers_0": {
                        "post_attention_residual_gate": {"gate": fp32_vals},
                        "moe_block": {"gate": {"kernel": fp32_vals}},
                        "self_attention": {"query": {"kernel": fp32_vals}},
                    }
                }
            },
            "MoEBiasVar": {"decoder": {"layers_0": {"moe_block": {"gate": {"bias": fp32_vals}}}}},
        }
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_dir = f"{tmpdir}/ckpt"
      ckptr = ocp.Checkpointer(ocp.PyTreeCheckpointHandler())
      ckptr.save(ckpt_dir, args=ocp.args.PyTreeSave(ckpt_tree))
      cfg = types.SimpleNamespace(
          load_parameters_path=ckpt_dir,
          lora=types.SimpleNamespace(lora_restore_path=""),
          checkpoint_storage_concurrent_gb=1,
          checkpoint_storage_use_ocdbt=True,
          checkpoint_storage_use_zarr3=False,
          weight_dtype=jnp.bfloat16,
          model_name="muse-spark-816b-a42b",
      )
      restored = load_orbax_checkpoint(cfg)
    layers_0 = restored["params"]["params"]["decoder"]["layers_0"]
    bias = restored["params"]["MoEBiasVar"]["decoder"]["layers_0"]["moe_block"]["gate"]["bias"]
    self.assertEqual(layers_0["post_attention_residual_gate"]["gate"].dtype, jnp.float32)
    np.testing.assert_array_equal(np.asarray(layers_0["post_attention_residual_gate"]["gate"]), fp32_vals)
    self.assertEqual(layers_0["moe_block"]["gate"]["kernel"].dtype, jnp.float32)
    self.assertEqual(bias.dtype, jnp.float32)
    np.testing.assert_array_equal(np.asarray(bias), fp32_vals)
    self.assertEqual(layers_0["self_attention"]["query"]["kernel"].dtype, jnp.bfloat16)

  def test_non_bf16_save_dtype_unchanged(self):
    self.assertEqual(_param_save_dtype("MoEBiasVar-x", "float8_e4m3fn"), "float8_e4m3fn")
    self.assertEqual(_param_save_dtype("Tid2EidVar-x", "float32"), "float32")

  def test_kimi_k3_kda_f32_tensors_saved_as_float32(self):
    """Kimi-K3 KDA tensors the release stores in F32 stay float32 under --save_dtype=bfloat16."""
    prefix = "params-decoder-layers_1-self_attention-"
    for name in ("A_log", "dt_bias", "q_conv1d-kernel", "k_conv1d-kernel", "v_conv1d-kernel", "o_norm-scale"):
      self.assertEqual(_param_save_dtype(prefix + name, "bfloat16", "kimi-k3"), "float32", name)
    for name in ("q_proj-kernel", "out-kernel", "g_proj-kernel", "b_proj-kernel"):
      self.assertEqual(_param_save_dtype(prefix + name, "bfloat16", "kimi-k3"), "bfloat16", name)
    self.assertEqual(_param_save_dtype(prefix + "A_log", "float8_e4m3fn", "kimi-k3"), "float8_e4m3fn")

  def test_kimi_k3_suffixes_do_not_affect_other_models(self):
    key = "params-decoder-layers_1-self_attention-A_log"
    self.assertEqual(_param_save_dtype(key, "bfloat16"), "bfloat16")
    self.assertEqual(_param_save_dtype(key, "bfloat16", "qwen3-next-80b-a3b"), "bfloat16")

  def test_float32_path_is_exact(self):
    if torch is None:
      self.skipTest("torch not available")
    ids = torch.tensor([255, 257, 259, 383], dtype=torch.int64)
    bias = torch.tensor([47.3456789, 16.06], dtype=torch.float32)
    np.testing.assert_array_equal(_convert_tensor_to_numpy(ids, "float32"), [255.0, 257.0, 259.0, 383.0])
    np.testing.assert_array_equal(_convert_tensor_to_numpy(bias, "float32"), bias.numpy())
    # bf16 rounds both, which is the defect the float32 override avoids.
    self.assertFalse(np.array_equal(_convert_tensor_to_numpy(ids, "bfloat16").astype(np.float32), ids.numpy()))
    self.assertFalse(np.array_equal(_convert_tensor_to_numpy(bias, "bfloat16").astype(np.float32), bias.numpy()))


class DeepSeekDequantizeTest(unittest.TestCase):
  """Dequantization keeps non-quantized tensors in their source dtype."""

  def test_non_quantized_tensors_keep_dtype(self):
    if torch is None:
      self.skipTest("torch not available")
    from safetensors.torch import load_file, save_file  # pylint: disable=import-outside-toplevel
    from maxtext.checkpoint_conversion.standalone_scripts import deepseek_dequantize  # pylint: disable=import-outside-toplevel

    tensors = {
        "layers.0.ffn.w1.weight": torch.ones(128, 128).to(torch.float8_e4m3fn),
        "layers.0.ffn.w1.scale": torch.full((1, 1), 2.0, dtype=torch.float32),
        "layers.0.attention_norm.weight": torch.ones(128, dtype=torch.float32),
        "layers.3.ffn.gate.bias": torch.tensor([47.3456789, 16.06], dtype=torch.float32),
        "layers.0.ffn.gate.tid2eid": torch.tensor([[255, 257], [259, 383]], dtype=torch.int64),
    }
    ds4_fp32_hf_keys = (
        "layers.0.hc_attn_fn",
        "layers.0.hc_attn_base",
        "layers.0.hc_attn_scale",
        "layers.0.hc_ffn_fn",
        "layers.0.hc_ffn_base",
        "layers.0.hc_ffn_scale",
        "hc_head_fn",
        "hc_head_base",
        "hc_head_scale",
        "mtp.0.hc_head_fn",
        "mtp.0.hc_head_base",
        "mtp.0.hc_head_scale",
        "layers.0.attn.attn_sink",
        "layers.2.attn.compressor.ape",
        "layers.2.attn.indexer.compressor.ape",
    )
    for key in ds4_fp32_hf_keys:
      tensors[key] = torch.tensor([1.1234567, -0.9876543], dtype=torch.float32)
    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
      save_file(tensors, os.path.join(src, "model-00001.safetensors"))
      with open(os.path.join(src, "model.safetensors.index.json"), "w", encoding="utf8") as f:
        json.dump({"weight_map": {k: "model-00001.safetensors" for k in tensors}}, f)
      # convert_model sets the global torch default dtype.
      self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
      deepseek_dequantize.convert_model(src, dst)
      out = load_file(os.path.join(dst, "model-00001.safetensors"))
    self.assertEqual(out["layers.0.ffn.w1.weight"].dtype, torch.bfloat16)
    self.assertTrue(torch.all(out["layers.0.ffn.w1.weight"] == 2.0))
    self.assertNotIn("layers.0.ffn.w1.scale", out)
    self.assertEqual(out["layers.0.attention_norm.weight"].dtype, torch.bfloat16)
    self.assertTrue(torch.equal(out["layers.3.ffn.gate.bias"], tensors["layers.3.ffn.gate.bias"]))
    self.assertTrue(torch.equal(out["layers.0.ffn.gate.tid2eid"], tensors["layers.0.ffn.gate.tid2eid"]))
    for key in ds4_fp32_hf_keys:
      self.assertEqual(out[key].dtype, torch.float32, key)
      self.assertTrue(torch.equal(out[key], tensors[key]), key)


class ExtractConversionArgsTest(unittest.TestCase):

  def test_extract_mixed_flags(self):
    args = [
        "base.yml",
        "model_name=qwen3.5-35b-a3b-fp8",
        "save_dtype=float8_e4m3fn",
        "--lazy_load_tensors=false",
        "eager_load_method=safetensors",
        "--simulated_cpu_devices_count=4",
        "steps=10",
    ]
    extracted, remaining = _extract_conversion_args(args)
    self.assertEqual(extracted["save_dtype"], "float8_e4m3fn")
    self.assertEqual(extracted["lazy_load_tensors"], False)
    self.assertEqual(extracted["eager_load_method"], "safetensors")
    self.assertEqual(extracted["simulated_cpu_devices_count"], 4)
    self.assertEqual(remaining, ["base.yml", "model_name=qwen3.5-35b-a3b-fp8", "steps=10"])


class CompositeStackingAndAutoModelCascadeTest(unittest.TestCase):

  def test_build_single_and_multi_axis_stacked_tensor_with_list_target_shape(self):
    hf_tensors = {
        "layer0": np.arange(12, dtype=np.float32).reshape(4, 3),
        "layer1": (np.arange(12, dtype=np.float32).reshape(4, 3) + 100.0),
    }
    seen_slice_shapes = []

    def split_hook(tensor, slice_shape):
      seen_slice_shapes.append(slice_shape)
      return np.stack([tensor[:2, :], tensor[2:, :]], axis=-1)

    cfg = types.SimpleNamespace(scan_layers=True, param_scan_axis=1)
    mt_key = ("params-decoder-scanned_blocks-wi_0", "params-decoder-scanned_blocks-wi_1")
    target_shapes = [(2, 2, 3), (2, 2, 3)]
    stacked = _build_single_axis_stacked_tensor(
        ["layer0", "layer1"],
        hf_tensors.__getitem__,
        split_hook,
        target_shapes,
        cfg,
        mt_key=mt_key,
    )
    self.assertEqual(seen_slice_shapes, [[(2, 3), (2, 3)], [(2, 3), (2, 3)]])
    # Hook returns (2, 3, 2_parts) with composite parts on the trailing axis; stacking 2 layers at
    # param_scan_axis=1 yields (2, 2_layers, 3, 2_parts) so `stacked[..., i]` matches `(2, 2, 3)`.
    self.assertEqual(stacked.shape, (2, 2, 3, 2))
    np.testing.assert_array_equal(stacked[:, 0, :, 0], hf_tensors["layer0"][:2, :])
    np.testing.assert_array_equal(stacked[:, 1, :, 1], hf_tensors["layer1"][2:, :])

    seen_multi_shapes = []

    def multi_hook(tensor, slice_shape):
      seen_multi_shapes.append(slice_shape)
      return np.stack([tensor[:2, :], tensor[2:, :]], axis=-1)

    multi = _build_multi_axis_stacked_tensor(
        [["layer0", "layer1"]],
        hf_tensors.__getitem__,
        multi_hook,
        [(1, 2, 2, 3), (1, 2, 2, 3)],
        cfg,
        mt_key=mt_key,
    )
    self.assertEqual(seen_multi_shapes, [[(2, 3), (2, 3)], [(2, 3), (2, 3)]])
    self.assertEqual(multi.shape, (1, 2, 2, 3, 2))
    np.testing.assert_array_equal(multi[0, 0, :, :, 0], hf_tensors["layer0"][:2, :])
    np.testing.assert_array_equal(multi[0, 1, :, :, 1], hf_tensors["layer1"][2:, :])

  def test_load_hf_dict_from_transformers_tries_image_text_to_text_before_base_automodel(self):
    fake_vlm = mock.MagicMock()
    fake_vlm.state_dict.return_value = {"language_model.lm_head.weight": np.ones((4, 2), dtype=np.float32)}
    call_order = []

    def fail_causal_lm(*args, **kwargs):
      del args, kwargs
      call_order.append("AutoModelForCausalLM")
      raise ValueError("Unrecognized configuration class for AutoModelForCausalLM")

    def succeed_vlm(*args, **kwargs):
      del args, kwargs
      call_order.append("AutoModelForImageTextToText")
      return fake_vlm

    def fail_if_called(*args, **kwargs):
      del args, kwargs
      call_order.append("AutoModel")
      raise AssertionError("Base AutoModel should not be called when AutoModelForImageTextToText succeeds")

    fake_causal_lm_cls = types.SimpleNamespace(__name__="AutoModelForCausalLM", from_pretrained=fail_causal_lm)
    fake_vlm_cls = types.SimpleNamespace(__name__="AutoModelForImageTextToText", from_pretrained=succeed_vlm)
    fake_base_cls = types.SimpleNamespace(__name__="AutoModel", from_pretrained=fail_if_called)

    # Patch the class attributes on the modules (not `.from_pretrained` on the classes) so the test works
    # both after Copybara's import-path rewrite and in torch-less OSS CI where `transformers` AutoModel*
    # classes are `DummyObject` stubs whose `.from_pretrained` lookup raises `ImportError`.
    with (
        mock.patch.object(conversion_utils, "AutoModelForCausalLM", fake_causal_lm_cls),
        mock.patch.object(transformers, "AutoModelForImageTextToText", fake_vlm_cls),
        mock.patch.object(transformers, "AutoModel", fake_base_cls),
    ):
      state_dict = load_hf_dict_from_transformers("meta-models/Muse-Spark-Open-816B-A42B", token="tok", dtype="float32")

    self.assertEqual(call_order, ["AutoModelForCausalLM", "AutoModelForImageTextToText"])
    self.assertIn("language_model.lm_head.weight", state_dict)


class SaveWeightsToCheckpointTest(unittest.TestCase):
  """Tests that save_weights_to_checkpoint sizes the Orbax save buffers from the config."""

  def _save_real(self, config):
    """Runs save_weights_to_checkpoint end-to-end into a temp dir and returns build_context's concurrent GB."""
    build_ctx = conversion_utils.checkpointing.checkpoint_context.build_context
    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        mock.patch.object(conversion_utils.checkpointing.checkpoint_context, "build_context", wraps=build_ctx) as spy,
    ):
      before = set(threading.enumerate())
      try:
        conversion_utils.save_weights_to_checkpoint(
            tmp_dir,
            {"w": np.zeros((2, 2), dtype=np.float32)},
            device_count=1,
            use_ocdbt=True,
            use_zarr3=True,
            config=config,
        )
      finally:
        # Let Orbax async tmp-dir threads finish on aborted saves before tmp_dir is removed.
        for t in set(threading.enumerate()) - before:
          if "_target_setting_result" in t.name:
            threading.Thread.join(t, timeout=5)
    return spy.call_args.kwargs["checkpoint_storage_concurrent_gb"]

  def test_passes_checkpoint_storage_concurrent_gb_from_config(self):
    self.assertEqual(self._save_real(types.SimpleNamespace(checkpoint_storage_concurrent_gb=40)), 40)

  def test_zero_concurrent_gb_is_forwarded_and_rejected_by_orbax(self):
    with self.assertRaisesRegex(ValueError, "Must provide positive"):
      self._save_real(types.SimpleNamespace(checkpoint_storage_concurrent_gb=0))

  def test_keeps_the_manager_default_without_config(self):
    for config in (None, types.SimpleNamespace(), types.SimpleNamespace(checkpoint_storage_concurrent_gb=None)):
      with self.subTest(config=config):
        self.assertEqual(self._save_real(config), 96)


def _write_raw_safetensors(path: str, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
  """Writes a minimal safetensors file from raw `(dtype_code, array)` pairs without requiring torch."""
  header = {}
  chunks = []
  offset = 0
  for name, (dtype_code, arr) in tensors.items():
    raw = np.ascontiguousarray(arr).tobytes()
    header[name] = {"dtype": dtype_code, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
    chunks.append(raw)
    offset += len(raw)
  header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))
    f.write(header_bytes)
    for chunk in chunks:
      f.write(chunk)


class CheckpointShardPathValidationTest(unittest.TestCase):
  """Tests shard path validation, Hub blob-store handling, and bounded SafeTensors reads."""

  def test_lexical_and_local_shard_path_validation(self):
    # pylint: disable=protected-access
    tensors = {"layers.0.weight": ("F32", np.ones((2, 2), dtype=np.float32))}
    with tempfile.TemporaryDirectory() as tmpdir:
      single_dir = os.path.join(tmpdir, "single")
      os.makedirs(single_dir)
      single_path = os.path.join(single_dir, "model.safetensors")
      _write_raw_safetensors(single_path, tensors)

      for bad in ("", None, 123, ["a"], "foo\x00.safetensors", "/etc/passwd", "\\abs\\shard", "a\\b.safetensors"):
        with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "non-empty relative path"):
          conversion_utils.validate_local_shard_path(bad, single_dir)
      for bad in (".", "./", "a/./b.safetensors", "a//b.safetensors", "../escape.safetensors", "a/../../b.safetensors"):
        with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "not allowed"):
          conversion_utils.validate_local_shard_path(bad, single_dir)
      for bad in ("C:foo.safetensors", "C:/foo.safetensors", "sub/C:foo.safetensors"):
        with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "drive-prefix"):
          conversion_utils.validate_local_shard_path(bad, single_dir)
      with self.assertRaisesRegex(ValueError, r"must end with '\.safetensors'"):
        conversion_utils.validate_relative_shard_path("config.json", require_safetensors=True)

      # Non-existent paths fail when must_exist=True and resolve inside local_dir when must_exist=False.
      with self.assertRaisesRegex(ValueError, "does not exist"):
        conversion_utils.validate_local_shard_path("missing.safetensors", single_dir, require_safetensors=True)
      staged = conversion_utils.validate_local_shard_path(
          "sub/new.safetensors", single_dir, require_safetensors=True, must_exist=False
      )
      self.assertEqual(staged, os.path.join(os.path.realpath(single_dir), "sub", "new.safetensors"))

      os.symlink(".", os.path.join(single_dir, "self.safetensors"))
      with self.assertRaisesRegex(ValueError, "escapes"):
        conversion_utils.validate_local_shard_path("self.safetensors", single_dir)
      os.makedirs(os.path.join(single_dir, "subdir"))
      with self.assertRaisesRegex(ValueError, "regular file"):
        conversion_utils.validate_local_shard_path("subdir", single_dir)

      # Local paths are re-validated (not cached); remote downloads are cached and validated before download.
      local_loader = to_maxtext.LazyHFLoader(single_dir, token=None)
      local_loader.get_tensor("layers.0.weight")
      self.assertEqual(local_loader._local_shard_paths, {})
      with (
          mock.patch.object(to_maxtext, "list_repo_files", return_value=["model.safetensors"]),
          mock.patch.object(to_maxtext, "hf_hub_download", return_value=single_path) as dl_spy,
      ):
        remote = to_maxtext.LazyHFLoader("org/repo", token=None)
        remote.get_tensor("layers.0.weight")
        remote.get_tensor("layers.0.weight")
        self.assertEqual(dl_spy.call_count, 1)
        for bad_remote in ("", ".", 123, ["a.safetensors"], {}, "foo\x00bar.safetensors", "config.json"):
          with self.subTest(bad_remote=bad_remote), self.assertRaisesRegex(ValueError, "Invalid checkpoint shard path"):
            remote._resolve_shard_path(bad_remote)
        self.assertEqual(dl_spy.call_count, 1)

      # Escaping shard symlinks are rejected across lazy, eager, index, and passthrough loaders.
      escape_dir = os.path.join(tmpdir, "escape")
      os.makedirs(escape_dir)
      os.symlink(single_path, os.path.join(escape_dir, "model.safetensors"))
      with self.assertRaisesRegex(ValueError, "escapes"):
        to_maxtext.LazyHFLoader(escape_dir, token=None).get_tensor("layers.0.weight")
      with self.assertRaisesRegex(ValueError, "escapes"):
        conversion_utils.load_hf_dict_from_safetensors(escape_dir, token=None, revision=None, framework="np")
      with self.assertRaisesRegex(ValueError, "escapes"):
        conversion_utils.load_passthrough_hf_weights_by_prefix(escape_dir, ("layers.",))

      bad_remote_idx = os.path.join(tmpdir, "bad_remote.index.json")
      with open(bad_remote_idx, "w", encoding="utf-8") as f:
        json.dump({"weight_map": {"layers.0.weight": "../escape.safetensors"}}, f)
      with (
          mock.patch.object(conversion_utils, "hf_hub_download", return_value=bad_remote_idx) as pass_dl,
          self.assertRaisesRegex(ValueError, "not allowed"),
      ):
        conversion_utils.load_passthrough_hf_weights_by_prefix("org/bad", ("layers.",))
      self.assertEqual(pass_dl.call_count, 1)

      idx_path = os.path.join(tmpdir, "model.safetensors.index.json")
      with open(idx_path, "w", encoding="utf-8") as f:
        json.dump({"weight_map": {"layers.0.weight": "model.safetensors"}}, f)
      escape_idx_dir = os.path.join(tmpdir, "escape_idx")
      os.makedirs(escape_idx_dir)
      os.symlink(idx_path, os.path.join(escape_idx_dir, "model.safetensors.index.json"))
      with self.assertRaisesRegex(ValueError, "escapes"):
        to_maxtext.LazyHFLoader(escape_idx_dir, token=None)

      bad_idx_dir = os.path.join(tmpdir, "bad_idx")
      os.makedirs(bad_idx_dir)
      for payload, pattern in (("[]", "JSON object"), ('{"weight_map": []}', "weight_map")):
        with open(os.path.join(bad_idx_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
          f.write(payload)
        with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, pattern):
          to_maxtext.LazyHFLoader(bad_idx_dir, token=None)
    # pylint: enable=protected-access

  def test_hf_hub_blobs_and_shared_blob_store(self):
    tensors = {"layers.0.weight": ("F32", np.ones((2, 2), dtype=np.float32))}
    with tempfile.TemporaryDirectory() as tmpdir:
      outside = os.path.join(tmpdir, "outside.safetensors")
      _write_raw_safetensors(outside, tensors)

      hub_root = os.path.join(tmpdir, "hub")
      repo_dir = os.path.join(hub_root, "models--org--demo")
      blobs_dir = os.path.join(repo_dir, "blobs")
      snap_dir = os.path.join(repo_dir, "snapshots", "rev1")
      talker_dir = os.path.join(snap_dir, "talker")
      os.makedirs(blobs_dir)
      os.makedirs(talker_dir)
      blob_file = os.path.join(blobs_dir, "sha256deadbeef")
      _write_raw_safetensors(blob_file, tensors)
      os.symlink("../../blobs/sha256deadbeef", os.path.join(snap_dir, "model.safetensors"))
      os.symlink("../../../blobs/sha256deadbeef", os.path.join(talker_dir, "model.safetensors"))
      os.symlink(outside, os.path.join(snap_dir, "outside.safetensors"))
      self.assertEqual(
          conversion_utils.validate_local_shard_path("model.safetensors", snap_dir), os.path.realpath(blob_file)
      )
      self.assertEqual(
          conversion_utils.validate_local_shard_path("model.safetensors", talker_dir), os.path.realpath(blob_file)
      )
      with self.assertRaisesRegex(ValueError, "escapes"):
        conversion_utils.validate_local_shard_path("outside.safetensors", snap_dir)
      # Reject staging target into blobs/ when must_exist=False.
      with self.assertRaisesRegex(ValueError, "escapes"):
        conversion_utils.validate_local_shard_path("model.safetensors", snap_dir, must_exist=False)

      # Reject nested subdirectory entries and `.incomplete` files inside repo blobs/.
      nested_dir = os.path.join(blobs_dir, "sub")
      os.makedirs(nested_dir)
      nested_file = os.path.join(nested_dir, "blob")
      _write_raw_safetensors(nested_file, tensors)
      os.symlink("../../blobs/sub/blob", os.path.join(snap_dir, "nested.safetensors"))
      inc_file = os.path.join(blobs_dir, "etag.incomplete")
      _write_raw_safetensors(inc_file, tensors)
      os.symlink("../../blobs/etag.incomplete", os.path.join(snap_dir, "inc.safetensors"))
      for name in ("nested.safetensors", "inc.safetensors"):
        with self.subTest(name=name), self.assertRaisesRegex(ValueError, "escapes"):
          conversion_utils.validate_local_shard_path(name, snap_dir)

      # Reject symlinked blobs/ directory (even when accessed via a symlinked checkpoint root) and bare `models--`.
      sym_repo = os.path.join(tmpdir, "unpacked", "models--x")
      sym_snap = os.path.join(sym_repo, "snapshots", "rev1")
      os.makedirs(sym_snap)
      os.symlink(tmpdir, os.path.join(sym_repo, "blobs"))
      os.symlink(outside, os.path.join(sym_snap, "model.safetensors"))
      alias_ckpt = os.path.join(tmpdir, "unpacked", "ckpt")
      os.symlink(sym_snap, alias_ckpt)
      with self.assertRaisesRegex(ValueError, "escapes"):
        conversion_utils.validate_local_shard_path("model.safetensors", alias_ckpt)

      bare_repo = os.path.join(tmpdir, "bare", "models--")
      bare_blobs = os.path.join(bare_repo, "blobs")
      bare_snap = os.path.join(bare_repo, "snapshots", "rev1")
      os.makedirs(bare_blobs)
      os.makedirs(bare_snap)
      _write_raw_safetensors(os.path.join(bare_blobs, "etag"), tensors)
      os.symlink("../../blobs/etag", os.path.join(bare_snap, "model.safetensors"))
      with self.assertRaisesRegex(ValueError, "escapes"):
        conversion_utils.validate_local_shard_path("model.safetensors", bare_snap)

      # Allow two-hop huggingface_hub v1 shared blob store only when marked and routed through repo blobs/.
      xet_hash = "ab" + "0123456789abcdef" * 3 + "0123456789abcd"
      shared_dir = os.path.join(hub_root, "blobs")
      prefix_dir = os.path.join(shared_dir, "ab")
      os.makedirs(prefix_dir)
      shared_file = os.path.join(prefix_dir, xet_hash)
      _write_raw_safetensors(shared_file, tensors)
      hop1 = os.path.join(blobs_dir, "etag_xet")
      os.symlink(f"../../blobs/ab/{xet_hash}", hop1)
      os.symlink("../../blobs/etag_xet", os.path.join(snap_dir, "xet.safetensors"))
      os.symlink(f"../../../blobs/ab/{xet_hash}", os.path.join(snap_dir, "direct_xet.safetensors"))
      # Unmarked shared blobs dir is rejected.
      with self.assertRaisesRegex(ValueError, "escapes"):
        conversion_utils.validate_local_shard_path("xet.safetensors", snap_dir)
      # Adding the regular marker file permits two-hop xet.safetensors, while a direct link stays rejected.
      marker = os.path.join(shared_dir, ".huggingface-shared-blobs")
      with open(marker, "w", encoding="utf-8") as f:
        f.write("1\n")
      self.assertEqual(
          conversion_utils.validate_local_shard_path("xet.safetensors", snap_dir), os.path.realpath(shared_file)
      )
      with self.assertRaisesRegex(ValueError, "escapes"):
        conversion_utils.validate_local_shard_path("direct_xet.safetensors", snap_dir)

  def test_read_safetensors_bounds_nofollow_and_malformed_inputs(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      valid = os.path.join(tmpdir, "valid.safetensors")
      _write_raw_safetensors(valid, {"x": ("F32", np.array([1.0, 2.0], dtype=np.float32))})
      np.testing.assert_array_equal(conversion_utils.read_safetensor_slice(valid, "x"), np.array([1.0, 2.0]))

      if hasattr(os, "O_NOFOLLOW"):
        link = os.path.join(tmpdir, "link.safetensors")
        os.symlink(valid, link)
        with self.assertRaisesRegex(ValueError, "regular file"):
          conversion_utils.read_safetensor_slice(link, "x", follow_symlinks=False)

      with self.assertRaisesRegex(ValueError, "metadata"):
        conversion_utils.read_safetensor_slice(valid, "__metadata__")

      for name, raw_bytes, pattern in (
          ("short.safetensors", b"\x01\x02", "header length"),
          ("zero.safetensors", struct.pack("<Q", 0), "header length"),
          ("huge.safetensors", struct.pack("<Q", 999999) + b"{}", "header length"),
      ):
        bad_file = os.path.join(tmpdir, name)
        with open(bad_file, "wb") as f:
          f.write(raw_bytes)
        with self.subTest(bad_file=name), self.assertRaisesRegex(ValueError, pattern):
          conversion_utils.read_safetensor_slice(bad_file, "x")

      # UTF-16 header and deeply nested JSON raise ValueError (not Unicode/RecursionError).
      utf16_hdr = json.dumps({"x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}).encode("utf-16")
      utf16_file = os.path.join(tmpdir, "utf16.safetensors")
      with open(utf16_file, "wb") as f:
        f.write(struct.pack("<Q", len(utf16_hdr)) + utf16_hdr + b"\x00")
      with self.assertRaisesRegex(ValueError, "header JSON"):
        conversion_utils.read_safetensor_slice(utf16_file, "x")

      # Patch json.loads because CPython's C-stack recursion threshold varies across Python versions.
      nested_idx = os.path.join(tmpdir, "nested.index.json")
      with open(nested_idx, "wb") as f:
        f.write(b"{}")
      with (
          mock.patch.object(conversion_utils.json, "loads", side_effect=RecursionError("depth")),
          self.assertRaisesRegex(ValueError, "index JSON"),
      ):
        conversion_utils.read_safetensors_index_weight_map(nested_idx, "nested.index.json")
      with (
          mock.patch.object(conversion_utils.json, "loads", side_effect=RecursionError("depth")),
          self.assertRaisesRegex(ValueError, "header JSON"),
      ):
        conversion_utils.read_safetensor_slice(valid, "x")

      # Unknown dtype, out-of-bounds offsets, excessive rank, and oversized dimension raise ValueError concisely.
      cases = [
          ("bad_dtype.safetensors", {"x": {"dtype": "F4", "shape": [2], "data_offsets": [0, 2]}}, "Unsupported"),
          ("bad_off.safetensors", {"x": {"dtype": "U8", "shape": [2], "data_offsets": [2, 1]}}, "Out-of-bounds"),
          ("bad_rank.safetensors", {"x": {"dtype": "U8", "shape": [1] * 65, "data_offsets": [0, 1]}}, "shape"),
          ("big_dim.safetensors", {"x": {"dtype": "U8", "shape": [10**4000, 0], "data_offsets": [0, 0]}}, "shape"),
      ]
      for name, hdr_obj, pattern in cases:
        bad_file = os.path.join(tmpdir, name)
        hdr = json.dumps(hdr_obj).encode("utf-8")
        with open(bad_file, "wb") as f:
          f.write(struct.pack("<Q", len(hdr)) + hdr + b"\x00\x00")
        with self.subTest(bad_file=name), self.assertRaisesRegex(ValueError, pattern) as cm:
          conversion_utils.read_safetensor_slice(bad_file, "x")
        self.assertLess(len(str(cm.exception)), 500)

      if hasattr(os, "mkfifo"):
        fifo_path = os.path.join(tmpdir, "pipe.safetensors")
        os.mkfifo(fifo_path)
        with self.assertRaisesRegex(ValueError, "regular file"):
          conversion_utils.read_safetensor_slice(fifo_path, "x")


class Glm5Fp8ScaleInvDequantTest(unittest.TestCase):
  """Tests block-wise FP8 `weight_scale_inv` dequantization for GLM-5 checkpoints."""

  def test_dequantize_fp8_scale_inv_partial_exact_3d_and_validation(self):
    # Partial trailing blocks (130 x 129 -> 2 x 2 blocks) and interior block boundaries.
    weight = np.ones((130, 129), dtype=ml_dtypes.float8_e4m3fn)
    scale = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    out = dequantize_fp8_scale_inv(weight, scale)
    self.assertEqual(out.dtype, np.float32)
    self.assertEqual(out.shape, (130, 129))
    self.assertEqual(out[0, 0], 2.0)
    self.assertEqual(out[127, 127], 2.0)
    self.assertEqual(out[127, 128], 3.0)
    self.assertEqual(out[128, 127], 4.0)
    self.assertEqual(out[129, 128], 5.0)

    # Exact multiple path (reshape broadcast) with 3D leading dimension and 0-size axis.
    weight_3d = np.full((2, 128, 256), 1.5, dtype=ml_dtypes.float8_e4m3fn)
    scale_3d = np.array([[[1.0, 2.0]], [[3.0, 4.0]]], dtype=np.float32)
    out_3d = dequantize_fp8_scale_inv(weight_3d, scale_3d)
    self.assertEqual(out_3d.shape, (2, 128, 256))
    self.assertEqual(out_3d[0, 0, 127], 1.5)
    self.assertEqual(out_3d[0, 0, 128], 3.0)
    self.assertEqual(out_3d[1, 127, 255], 6.0)
    empty_out = dequantize_fp8_scale_inv(
        np.empty((0, 128), dtype=ml_dtypes.float8_e4m3fn), np.empty((0, 1), dtype=np.float32)
    )
    self.assertEqual(empty_out.shape, (0, 128))
    self.assertEqual(empty_out.dtype, np.float32)
    # Zero-size non-multiple trailing shapes return immediately without allocating index arrays.
    for w_shape, s_shape in (
        ((0, 10**11 + 1), (0, -(-(10**11 + 1) // 128))),
        ((10**11 + 1, 0), (-(-(10**11 + 1) // 128), 0)),
        ((0, 1, 10**11 + 1), (0, 1, -(-(10**11 + 1) // 128))),
    ):
      with self.subTest(empty_shape=w_shape):
        res = dequantize_fp8_scale_inv(
            np.empty(w_shape, dtype=ml_dtypes.float8_e4m3fn), np.empty(s_shape, dtype=np.float32)
        )
        self.assertEqual((res.shape, res.dtype), (w_shape, np.float32))

    # 3D partial trailing blocks across multiple row and column tiles (including mid-block splits).
    for shape, tile_elems in (((2, 5, 3), 18), ((2, 3, 5), 6)):
      with (
          self.subTest(tiled_shape=shape, tile_elems=tile_elems),
          mock.patch.object(dequantize, "_FP8_DEQUANT_TILE_ELEMS", tile_elems),
      ):
        lead, rows, cols = shape
        w_t = ((np.arange(lead * rows * cols, dtype=np.float32).reshape(shape) % 7) - 3.0).astype(ml_dtypes.float8_e4m3fn)
        s_shape = (lead, -(-rows // 2), -(-cols // 2))
        s_t = np.arange(1, int(np.prod(s_shape)) + 1, dtype=np.float32).reshape(s_shape) * np.float32(0.25)
        out_t = dequantize_fp8_scale_inv(w_t, s_t, block_size=(2, 2))
        expected_t = w_t.astype(np.float32) * np.repeat(np.repeat(s_t, 2, axis=-2), 2, axis=-1)[..., :rows, :cols]
        np.testing.assert_allclose(out_t, expected_t, rtol=1e-6, atol=0.0)

    # Single non-divisible axis, asymmetric block_size, non-constant weights, and non-float32 scale dtype.
    single_axis_w = np.arange(1, 128 * 129 + 1, dtype=np.float32).reshape(128, 129) % 7 + 0.5
    single_axis_fp8 = single_axis_w.astype(ml_dtypes.float8_e4m3fn)
    single_axis_s = np.array([[2.0, 0.5]], dtype=np.float16)
    single_axis_out = dequantize_fp8_scale_inv(single_axis_fp8, single_axis_s)
    expected_sa = single_axis_fp8.astype(np.float32).copy()
    expected_sa[:, :128] *= 2.0
    expected_sa[:, 128:] *= 0.5
    np.testing.assert_allclose(single_axis_out, expected_sa, rtol=1e-6, atol=0.0)

    asym_w = np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 1.0, 4.0, 3.0, 6.0], [0.5, 1.5, 2.5, 3.0, 4.0]]).astype(
        ml_dtypes.float8_e4m3fn
    )
    asym_s = np.array([[2.0, 0.5], [4.0, 1.5]], dtype=ml_dtypes.bfloat16)
    asym_out = dequantize_fp8_scale_inv(asym_w, asym_s, block_size=(2, 4))
    expected_asym = asym_w.astype(np.float32) * np.array(
        [[2.0, 2.0, 2.0, 2.0, 0.5], [2.0, 2.0, 2.0, 2.0, 0.5], [4.0, 4.0, 4.0, 4.0, 1.5]], dtype=np.float32
    )
    np.testing.assert_allclose(asym_out, expected_asym, rtol=1e-6, atol=0.0)

    with self.assertRaisesRegex(ValueError, "weight_scale_inv shape"):
      dequantize_fp8_scale_inv(weight, np.ones((1, 2), dtype=np.float32))
    with self.assertRaisesRegex(ValueError, "weight_scale_inv shape"):
      dequantize_fp8_scale_inv(weight, np.ones((1, 2, 2), dtype=np.float32))
    with self.assertRaisesRegex(ValueError, "at least 2 dimensions"):
      dequantize_fp8_scale_inv(np.ones((4,), dtype=ml_dtypes.float8_e4m3fn), np.ones((1,), dtype=np.float32))
    with self.assertRaisesRegex(ValueError, "Expected float8_e4m3fn weight"):
      dequantize_fp8_scale_inv(np.ones((128, 128), dtype=np.float32), np.ones((1, 1), dtype=np.float32))
    with self.assertRaisesRegex(ValueError, "Expected floating-point weight_scale_inv"):
      dequantize_fp8_scale_inv(weight, np.full((2, 2), 127, dtype=np.uint8))
    for bad_bs in ((0, 128), (-1, 128), (True, 128), (128.0, 128), (128,)):
      with self.subTest(block_size=bad_bs), self.assertRaisesRegex(ValueError, "block_size"):
        dequantize_fp8_scale_inv(weight, scale, block_size=bad_bs)

  def test_fp8_scale_inv_getter_contract_dtypes_and_mismatches(self):
    # pylint: disable=protected-access
    exact_scale = np.float32(0.1234567)  # Not representable in bfloat16; catches dropped dtype="float32".
    store = {
        "layer.q.weight": np.full((128, 128), 2.0, dtype=ml_dtypes.float8_e4m3fn),
        "layer.q.weight_scale_inv": np.array([[exact_scale]], dtype=np.float32),
        "layer.norm.weight": np.array([1.25], dtype=np.float32),
        "layer.bias": np.array([0.75], dtype=np.float32),
        "layer.unscaled_fp8.weight": np.ones((4, 4), dtype=ml_dtypes.float8_e4m3fn),
        "layer.unscaled_e5m2": np.ones((4, 4), dtype=ml_dtypes.float8_e5m2),
        "layer.unscaled_e8m0": np.ones((4, 4), dtype=ml_dtypes.float8_e8m0fnu),
        "layer.bf16_with_scale.weight": np.ones((128, 128), dtype=ml_dtypes.bfloat16),
        "layer.bf16_with_scale.weight_scale_inv": np.array([[2.0]], dtype=np.float32),
        "layer.u8_scale.weight": np.ones((128, 128), dtype=ml_dtypes.float8_e4m3fn),
        "layer.u8_scale.weight_scale_inv": np.array([[127]], dtype=np.uint8),
    }
    if hasattr(ml_dtypes, "float8_e4m3fnuz"):
      store["layer.unscaled_fnuz.weight"] = np.ones((4, 4), dtype=ml_dtypes.float8_e4m3fnuz)
    unmapped_dtypes = {"layer.unmapped.weight": "F8_E4M3FNUZ"}
    calls = []

    def raw_getter(key, dtype=None):
      calls.append((key, dtype))
      arr = store[key]
      effective = dtype if dtype is not None else "bfloat16"
      if effective == "float32":
        return arr.astype(np.float32)
      if effective == "float8_e4m3fn":
        # Mirrors _convert_tensor_to_numpy: preserves float8_e4m3fn/bfloat16/float32 without casting bf16 -> fp8.
        return arr
      return arr.astype(ml_dtypes.bfloat16)

    def get_raw_dtype(key):
      if key in unmapped_dtypes:
        return unmapped_dtypes[key]
      return store[key].dtype if key in store else None

    getter_bf16 = to_maxtext._block_dequantizing_getter(
        raw_getter, store.__contains__, "bfloat16", get_raw_dtype, to_maxtext._FP8_SCALE_INV_DEQUANT_SPEC
    )

    q_f32 = getter_bf16("layer.q.weight", dtype="float32")
    self.assertEqual(q_f32.dtype, np.float32)
    np.testing.assert_allclose(q_f32, np.float32(2.0) * exact_scale, rtol=1e-7, atol=0.0)
    self.assertEqual(calls[-2:], [("layer.q.weight", "float8_e4m3fn"), ("layer.q.weight_scale_inv", "float32")])

    q_bf16 = getter_bf16("layer.q.weight", dtype=DType.BFLOAT16)
    self.assertEqual(q_bf16.dtype, ml_dtypes.bfloat16)
    np.testing.assert_allclose(q_bf16.astype(np.float32), np.float32(2.0 * exact_scale), rtol=1e-2)

    norm_f32 = getter_bf16("layer.norm.weight", dtype="float32")
    self.assertEqual(norm_f32.dtype, np.float32)
    self.assertEqual(calls[-1], ("layer.norm.weight", "float32"))
    bias = getter_bf16("layer.bias")
    self.assertEqual(bias.dtype, ml_dtypes.bfloat16)
    self.assertEqual(calls[-1], ("layer.bias", None))

    bad_targets = (
        "float16",
        "float8_e4m3fn",
        DType.FLOAT8_E4M3FN,
        ml_dtypes.float8_e4m3fn,
        jnp.float8_e4m3fn,
        "int8",
        "object",
    )
    for bad_target in bad_targets:
      with self.subTest(bad_target=bad_target), self.assertRaisesRegex(ValueError, "cannot be saved as"):
        getter_bf16("layer.q.weight", dtype=bad_target)
    with self.assertRaisesRegex(ValueError, "unsupported target dtype"):
      getter_bf16("layer.q.weight", dtype="not_a_dtype")
    getter_fp8 = to_maxtext._block_dequantizing_getter(
        raw_getter, store.__contains__, "float8_e4m3fn", get_raw_dtype, to_maxtext._FP8_SCALE_INV_DEQUANT_SPEC
    )
    with self.assertRaisesRegex(ValueError, "cannot be saved as"):
      getter_fp8("layer.q.weight")

    with self.assertRaisesRegex(ValueError, "missing sibling layer.unscaled_fp8.weight_scale_inv"):
      getter_bf16("layer.unscaled_fp8.weight")
    with self.assertRaisesRegex(ValueError, r"non-'\.weight' float8_e5m2"):
      getter_bf16("layer.unscaled_e5m2")
    with self.assertRaisesRegex(ValueError, r"non-'\.weight' float8_e8m0fnu"):
      getter_bf16("layer.unscaled_e8m0")
    if hasattr(ml_dtypes, "float8_e4m3fnuz"):
      with self.assertRaisesRegex(ValueError, "missing sibling layer.unscaled_fnuz.weight_scale_inv"):
        getter_bf16("layer.unscaled_fnuz.weight")
    with self.assertRaisesRegex(ValueError, "unsupported unmapped tensor dtype 'F8_E4M3FNUZ'"):
      getter_bf16("layer.unmapped.weight")
    with self.assertRaisesRegex(ValueError, "expected float8_e4m3fn"):
      getter_bf16("layer.bf16_with_scale.weight")
    with self.assertRaisesRegex(ValueError, r"float16, bfloat16, float32, or float64"):
      getter_bf16("layer.u8_scale.weight")

    # `_array_np_dtype` distinguishes unmapped dtype strings from absent objects and covers torch custom floats.
    self.assertEqual(to_maxtext._array_np_dtype(types.SimpleNamespace(dtype="custom_fp")), "custom_fp")
    self.assertIsNone(to_maxtext._array_np_dtype(object()))
    if torch is not None:
      self.assertEqual(to_maxtext._array_np_dtype(torch.zeros((1,), dtype=torch.bfloat16)), np.dtype(ml_dtypes.bfloat16))
      self.assertEqual(
          to_maxtext._array_np_dtype(torch.zeros((1,), dtype=torch.float32).to(torch.float8_e4m3fn)),
          np.dtype(ml_dtypes.float8_e4m3fn),
      )
      for dt_name in ("float8_e5m2", "float8_e4m3fnuz"):
        if hasattr(torch, dt_name):
          t_fp8 = torch.zeros((1,), dtype=torch.float32).to(getattr(torch, dt_name))
          ml_dt = getattr(ml_dtypes, dt_name, None)
          expected = np.dtype(ml_dt) if ml_dt is not None else str(t_fp8.dtype)
          self.assertEqual(to_maxtext._array_np_dtype(t_fp8), expected)
      self.assertEqual(to_maxtext._array_np_dtype(torch.zeros((1,), dtype=torch.float32)), np.dtype(np.float32))

    # Missing key without sibling scale delegates to raw_getter so index-share fallback can run.
    with self.assertRaises(KeyError):
      getter_bf16("layer.missing.weight")
    # pylint: enable=protected-access

  def test_lazy_hf_loader_tensor_specs_caching_and_torchless_fp8(self):
    # pylint: disable=protected-access
    tensors = {
        "layer.q.weight": ("F8_E4M3", np.full((128, 128), 2.0, dtype=ml_dtypes.float8_e4m3fn)),
        "layer.q.weight_scale_inv": ("F32", np.array([[0.5]], dtype=np.float32)),
        "layer.norm.weight": ("F32", np.array([1.25], dtype=np.float32)),
        "layer.bias_f16": ("F16", np.array([0.75], dtype=np.float16)),
        "layer.bf16": ("BF16", np.array([0.5], dtype=ml_dtypes.bfloat16)),
        "layer.ids": ("I32", np.array([7], dtype=np.int32)),
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      single_dir = os.path.join(tmpdir, "single")
      os.makedirs(single_dir)
      single_path = os.path.join(single_dir, "model.safetensors")
      _write_raw_safetensors(single_path, tensors)

      loader = to_maxtext.LazyHFLoader(single_dir, token=None, save_dtype="bfloat16")
      with (
          mock.patch.object(
              conversion_utils, "_parse_safetensors_header", wraps=conversion_utils._parse_safetensors_header
          ) as parse_spy,
          mock.patch.object(to_maxtext, "safe_open", wraps=to_maxtext.safe_open) as open_spy,
      ):
        specs = loader.tensor_specs()
        self.assertEqual(specs["layer.q.weight"], ((128, 128), np.dtype(ml_dtypes.float8_e4m3fn)))
        self.assertEqual(specs["layer.q.weight_scale_inv"], ((1, 1), np.dtype(np.float32)))
        self.assertEqual(
            loader.tensor_specs(("layer.q.weight", "layer.missing.weight")),
            {"layer.q.weight": ((128, 128), np.dtype(ml_dtypes.float8_e4m3fn))},
        )
        with mock.patch.object(loader, "tensor_specs", wraps=loader.tensor_specs) as specs_spy:
          self.assertTrue(to_maxtext._loader_has_key(loader, "layer.q.weight_scale_inv"))
          self.assertFalse(to_maxtext._loader_has_key(loader, "layer.missing.weight"))
          self.assertEqual(
              specs_spy.call_args_list,
              [mock.call(("layer.q.weight_scale_inv",)), mock.call(("layer.missing.weight",))],
          )
        self.assertIsNone(to_maxtext._loader_raw_dtype(loader, "layer.missing.weight"))
        self.assertEqual(parse_spy.call_count, 1)
        self.assertEqual(open_spy.call_count, 0)
      self.assertEqual(loader._local_shard_paths, {})

      # Replacing a local single-file shard invalidates the cached header metadata immediately.
      updated_dir = os.path.join(tmpdir, "updated")
      os.makedirs(updated_dir)
      updated_path = os.path.join(updated_dir, "model.safetensors")
      _write_raw_safetensors(updated_path, {"layer.q.weight": ("F32", np.ones((2,), dtype=np.float32))})
      updated_loader = to_maxtext.LazyHFLoader(updated_dir, token=None, save_dtype="bfloat16")
      self.assertEqual(updated_loader.tensor_specs()["layer.q.weight"], ((2,), np.dtype(np.float32)))
      _write_raw_safetensors(updated_path, {"layer.q.weight": ("F16", np.ones((2,), dtype=np.float16))})
      st = os.stat(updated_path)
      os.utime(updated_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
      self.assertEqual(updated_loader.tensor_specs()["layer.q.weight"], ((2,), np.dtype(np.float16)))

      # Unmapped SafeTensors dtype codes (e.g. C64, supported by safetensors but absent from _RAW_SAFETENSORS_DTYPES)
      # are returned as raw strings instead of None.
      unmapped_dir = os.path.join(tmpdir, "unmapped")
      os.makedirs(unmapped_dir)
      _write_raw_safetensors(
          os.path.join(unmapped_dir, "model.safetensors"),
          {"layer.c64.weight": ("C64", np.ones((4,), dtype=np.complex64))},
      )
      unmapped_loader = to_maxtext.LazyHFLoader(unmapped_dir, token=None, save_dtype="bfloat16")
      self.assertEqual(unmapped_loader.tensor_specs(), {"layer.c64.weight": ((4,), "C64")})
      has_key_u, get_dt_u = to_maxtext._make_key_metadata_accessors(unmapped_loader, None)
      unmapped_getter = to_maxtext._block_dequantizing_getter(
          unmapped_loader.get_tensor, has_key_u, "bfloat16", get_dt_u, to_maxtext._FP8_SCALE_INV_DEQUANT_SPEC
      )
      with self.assertRaisesRegex(ValueError, "unsupported unmapped tensor dtype 'C64'"):
        unmapped_getter("layer.c64.weight")

      # Torch-less LazyHFLoader.get_tensor must read F8_E4M3 via read_safetensor_slice when is_ds41=False.
      with mock.patch.object(to_maxtext, "torch", None):
        raw_fp8 = loader.get_tensor("layer.q.weight", dtype="float8_e4m3fn")
        self.assertEqual(raw_fp8.dtype, np.dtype(ml_dtypes.float8_e4m3fn))
        # Default save_dtype="bfloat16" casts ml_dtypes FP8 floats to bfloat16 (not missed by np.issubdtype).
        self.assertEqual(loader.get_tensor("layer.q.weight").dtype, ml_dtypes.bfloat16)
        has_key_s, get_dt_s = to_maxtext._make_key_metadata_accessors(loader, None)
        getter = to_maxtext._block_dequantizing_getter(
            loader.get_tensor, has_key_s, "bfloat16", get_dt_s, to_maxtext._FP8_SCALE_INV_DEQUANT_SPEC
        )
        np.testing.assert_allclose(getter("layer.q.weight").astype(np.float32), 1.0)
        # Non-FP8 floating tensors cast to bfloat16 under save_dtype="bfloat16"; ints and explicit f32 stay untouched.
        self.assertEqual(loader.get_tensor("layer.norm.weight").dtype, ml_dtypes.bfloat16)
        self.assertEqual(loader.get_tensor("layer.bias_f16").dtype, ml_dtypes.bfloat16)
        self.assertEqual(loader.get_tensor("layer.bf16").dtype, ml_dtypes.bfloat16)
        self.assertEqual(loader.get_tensor("layer.ids").dtype, np.int32)
        self.assertEqual(loader.get_tensor("layer.norm.weight", dtype="float32").dtype, np.float32)
      # Default _convert_tensor_to_numpy(arr, "bfloat16", is_ds41=False) keeps legacy passthrough identity.
      arr_f32 = np.array([1.25, -2.5], dtype=np.float32)
      self.assertIs(_convert_tensor_to_numpy(arr_f32, save_dtype="bfloat16", is_ds41=False), arr_f32)

      # Multi-shard indexed checkpoint: key lookup parses 0 headers, filtered tensor_specs parses only the requested shard.
      idx_dir = os.path.join(tmpdir, "indexed")
      os.makedirs(idx_dir)
      s1 = "model-00001-of-00002.safetensors"
      s2 = "model-00002-of-00002.safetensors"
      s2_alias = "model-alias-of-00002.safetensors"
      _write_raw_safetensors(os.path.join(idx_dir, s1), {"layer.q.weight": tensors["layer.q.weight"]})
      _write_raw_safetensors(os.path.join(idx_dir, s2), {"layer.q.weight_scale_inv": tensors["layer.q.weight_scale_inv"]})
      os.symlink(s2, os.path.join(idx_dir, s2_alias))
      with open(os.path.join(idx_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "weight_map": {
                    "layer.q.weight": s1,
                    "layer.q.weight_scale_inv": s2,
                    "layer.alias_scale_inv": s2_alias,
                }
            },
            f,
        )
      idx_loader = to_maxtext.LazyHFLoader(idx_dir, token=None, save_dtype="bfloat16")
      with mock.patch.object(
          conversion_utils, "_parse_safetensors_header", wraps=conversion_utils._parse_safetensors_header
      ) as idx_parse_spy:
        self.assertTrue(to_maxtext._loader_has_key(idx_loader, "layer.q.weight_scale_inv"))
        self.assertFalse(to_maxtext._loader_has_key(idx_loader, "layer.absent.weight"))
        self.assertEqual(idx_parse_spy.call_count, 0)
        self.assertEqual(
            idx_loader.tensor_specs(("layer.q.weight",)),
            {"layer.q.weight": ((128, 128), np.dtype(ml_dtypes.float8_e4m3fn))},
        )
        self.assertEqual(idx_parse_spy.call_count, 1)
        # In-directory symlink alias shares the cached parsed header via file identity.
        self.assertEqual(
            idx_loader.tensor_specs(("layer.q.weight_scale_inv", "layer.alias_scale_inv")),
            {"layer.q.weight_scale_inv": ((1, 1), np.dtype(np.float32))},
        )
        self.assertEqual(idx_parse_spy.call_count, 2)
        self.assertEqual(
            idx_loader.tensor_specs(),
            {
                "layer.q.weight": ((128, 128), np.dtype(ml_dtypes.float8_e4m3fn)),
                "layer.q.weight_scale_inv": ((1, 1), np.dtype(np.float32)),
            },
        )
        self.assertEqual(idx_parse_spy.call_count, 2)

      # Bounded LRU cache evicts older shards when total cached entries exceed the cap and skips oversized shards.
      with mock.patch.object(to_maxtext, "_MAX_CACHED_SHARD_SPEC_ENTRIES", 1):
        lru_loader = to_maxtext.LazyHFLoader(idx_dir, token=None, save_dtype="bfloat16")
        with mock.patch.object(
            conversion_utils, "_parse_safetensors_header", wraps=conversion_utils._parse_safetensors_header
        ) as lru_parse_spy:
          lru_loader.tensor_specs(("layer.q.weight",))
          lru_loader.tensor_specs(("layer.q.weight_scale_inv",))
          lru_loader.tensor_specs(("layer.q.weight",))
          self.assertEqual(lru_parse_spy.call_count, 3)
          self.assertEqual(lru_loader._shard_specs_entries, 1)
        oversized_loader = to_maxtext.LazyHFLoader(single_dir, token=None, save_dtype="bfloat16")
        oversized_loader.tensor_specs()
        self.assertEqual(oversized_loader._shard_specs_entries, 0)
        # Empty shard headers still charge 1 entry so they are evicted under the cap.
        empty_dir = os.path.join(tmpdir, "empty_shards")
        os.makedirs(empty_dir)
        for ename in ("e1.safetensors", "e2.safetensors"):
          hdr = b"{}"
          with open(os.path.join(empty_dir, ename), "wb") as f:
            f.write(struct.pack("<Q", len(hdr)) + hdr)
        with open(os.path.join(empty_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
          json.dump({"weight_map": {"k1": "e1.safetensors", "k2": "e2.safetensors"}}, f)
        empty_loader = to_maxtext.LazyHFLoader(empty_dir, token=None)
        empty_loader.tensor_specs()
        self.assertEqual(len(empty_loader._shard_specs), 1)
        self.assertEqual(empty_loader._shard_specs_entries, 1)

      # Indexed tensor_specs groups interleaved keys by shard (parsing each shard once even with caching disabled)
      # and rejects null/unhashable weight_map entries with ValueError.
      with (
          mock.patch.object(to_maxtext, "_MAX_CACHED_SHARD_SPEC_ENTRIES", 0),
          mock.patch.object(
              conversion_utils, "_parse_safetensors_header", wraps=conversion_utils._parse_safetensors_header
          ) as grp_parse_spy,
      ):
        grp_loader = to_maxtext.LazyHFLoader(idx_dir, token=None)
        grp_loader.tensor_specs(("layer.q.weight", "layer.q.weight_scale_inv", "layer.q.weight"))
        self.assertEqual(grp_parse_spy.call_count, 2)
      for bad_val in (None, ["model.safetensors"]):
        bad_idx_dir = os.path.join(tmpdir, f"bad_wm_{type(bad_val).__name__}")
        os.makedirs(bad_idx_dir)
        with open(os.path.join(bad_idx_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
          json.dump({"weight_map": {"k": bad_val}}, f)
        bad_wm_loader = to_maxtext.LazyHFLoader(bad_idx_dir, token=None)
        with self.assertRaisesRegex(ValueError, "non-empty relative path"):
          bad_wm_loader.tensor_specs(("k",))

      # Both "np" and "flax" return the raw fallback FP8/E8M0 dtype set; invalid dtype codes fail concisely.
      self.assertEqual(
          conversion_utils.safetensors_raw_fallback_dtypes("flax"),
          conversion_utils.safetensors_raw_fallback_dtypes("np"),
      )
      for label, bad_dt in (("long", "A" * 1000), ("list", [1, 2, 3])):
        bad_dt_path = os.path.join(tmpdir, f"bad_dt_{label}.safetensors")
        hdr = json.dumps({"x": {"dtype": bad_dt, "shape": [1], "data_offsets": [0, 1]}}).encode("utf-8")
        with open(bad_dt_path, "wb") as f:
          f.write(struct.pack("<Q", len(hdr)) + hdr + b"\x00")
        with self.subTest(bad_hdr_dt=label), self.assertRaisesRegex(ValueError, "Unsupported") as cm:
          conversion_utils.read_safetensors_header_specs(bad_dt_path)
        self.assertLess(len(str(cm.exception)), 500)

      # Raw dtype lookup follows `resolve_scale_key` for `*.weight_scale` -> `*.weight_scale_inv` in lazy and eager modes.
      alias_dir = os.path.join(tmpdir, "scale_alias")
      os.makedirs(alias_dir)
      _write_raw_safetensors(
          os.path.join(alias_dir, "model-00001-of-00001.safetensors"),
          {"layer.x.weight_scale_inv": ("F8_E4M3", np.ones((2,), dtype=ml_dtypes.float8_e4m3fn))},
      )
      with open(os.path.join(alias_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {"layer.x.weight_scale_inv": "model-00001-of-00001.safetensors"}}, f)
      alias_loader = to_maxtext.LazyHFLoader(alias_dir, token=None, save_dtype="bfloat16")
      eager_alias = {"layer.x.weight_scale_inv": np.ones((2,), dtype=ml_dtypes.float8_e4m3fn)}
      for label, has_k, get_dt in (
          ("lazy", *to_maxtext._make_key_metadata_accessors(alias_loader, None)),
          ("eager", *to_maxtext._make_key_metadata_accessors(None, eager_alias)),
      ):
        with self.subTest(scale_alias=label):
          self.assertEqual(get_dt("layer.x.weight_scale"), np.dtype(ml_dtypes.float8_e4m3fn))
          wrapped = to_maxtext._block_dequantizing_getter(
              lambda _k, **_kw: np.zeros((2,), dtype=np.float32),
              has_k,
              "bfloat16",
              get_dt,
              to_maxtext._FP8_SCALE_INV_DEQUANT_SPEC,
          )
          with self.assertRaisesRegex(ValueError, "unpaired non-'.weight' float8_e4m3fn"):
            wrapped("layer.x.weight_scale")

      # Eager numpy loading parses the SafeTensors header once per shard across multiple FP8 tensors.
      multi_fp8_dir = os.path.join(tmpdir, "multi_fp8")
      os.makedirs(multi_fp8_dir)
      multi_fp8_path = os.path.join(multi_fp8_dir, "model.safetensors")
      _write_raw_safetensors(
          multi_fp8_path,
          {
              "a.weight": ("F8_E4M3", np.ones((2, 2), dtype=ml_dtypes.float8_e4m3fn)),
              "b.weight": ("F8_E4M3", np.full((2, 2), 2.0, dtype=ml_dtypes.float8_e4m3fn)),
              "c.weight": ("F8_E5M2", np.ones((2, 2), dtype=ml_dtypes.float8_e5m2)),
          },
      )
      with mock.patch.object(
          conversion_utils, "_parse_safetensors_header", wraps=conversion_utils._parse_safetensors_header
      ) as eager_parse_spy:
        loaded_fp8 = conversion_utils.load_hf_dict_from_safetensors(multi_fp8_dir, None, None, framework="np")
      self.assertEqual(eager_parse_spy.call_count, 1)
      self.assertEqual(loaded_fp8["a.weight"].dtype, ml_dtypes.float8_e4m3fn)
      self.assertEqual(loaded_fp8["c.weight"].dtype, ml_dtypes.float8_e5m2)

      if hasattr(os, "O_NOFOLLOW"):
        with self.assertRaisesRegex(ValueError, "regular file"):
          conversion_utils.read_safetensors_header_specs(os.path.join(idx_dir, s2_alias), follow_symlinks=False)
      if hasattr(os, "mkfifo"):
        fifo_hdr = os.path.join(tmpdir, "hdr_pipe.safetensors")
        os.mkfifo(fifo_hdr)
        with self.assertRaisesRegex(ValueError, "regular file"):
          conversion_utils.read_safetensors_header_specs(fifo_hdr)

      # Unindexed eager key iteration yields lazily and deduplicates aliased inodes.
      lazy_scan_dir = os.path.join(tmpdir, "lazy_scan")
      os.makedirs(lazy_scan_dir)
      _write_raw_safetensors(
          os.path.join(lazy_scan_dir, "01.safetensors"), {"a.weight": ("F32", np.ones((1,), np.float32))}
      )
      os.symlink("01.safetensors", os.path.join(lazy_scan_dir, "02_alias.safetensors"))
      _write_raw_safetensors(
          os.path.join(lazy_scan_dir, "03_scale.safetensors"),
          {"a.weight_scale_inv": ("F32", np.ones((1, 1), np.float32))},
      )
      _write_raw_safetensors(
          os.path.join(lazy_scan_dir, "04_tail.safetensors"), {"b.weight": ("F32", np.ones((1,), np.float32))}
      )
      with mock.patch.object(
          conversion_utils, "_parse_safetensors_header", wraps=conversion_utils._parse_safetensors_header
      ) as scan_parse_spy:
        self.assertTrue(to_maxtext._has_scale_inv_key(to_maxtext._read_eager_checkpoint_keys(lazy_scan_dir)))
      self.assertEqual(scan_parse_spy.call_count, 2)

      escape_idx_dir = os.path.join(tmpdir, "escape_idx")
      os.makedirs(escape_idx_dir)
      os.symlink(
          os.path.join(idx_dir, "model.safetensors.index.json"),
          os.path.join(escape_idx_dir, "model.safetensors.index.json"),
      )
      with self.assertRaisesRegex(ValueError, "escapes"):
        to_maxtext._read_eager_checkpoint_keys(escape_idx_dir)

      # Remote single-file checkpoint downloads once across repeated tensor_specs calls.
      with (
          mock.patch.object(to_maxtext, "list_repo_files", return_value=["model.safetensors"]),
          mock.patch.object(to_maxtext, "hf_hub_download", return_value=single_path) as dl_spy,
      ):
        remote_loader = to_maxtext.LazyHFLoader("org/repo", token=None, save_dtype="bfloat16")
        self.assertIn("layer.q.weight", remote_loader.tensor_specs())
        self.assertEqual(remote_loader.tensor_specs(("layer.nope",)), {})
        self.assertEqual(dl_spy.call_count, 1)
    # pylint: enable=protected-access

  def test_main_wires_fp8_scale_inv_for_glm5_lazy_eager_and_rejects_fp8_upfront(self):
    mt_key = "params-decoder-layers_0-q"
    tensors = {
        "layer.q.weight": ("F8_E4M3", np.full((128, 128), 2.0, dtype=ml_dtypes.float8_e4m3fn)),
        "layer.q.weight_scale_inv": ("F32", np.array([[0.25]], dtype=np.float32)),
        "layer.norm.weight": ("F32", np.full((128, 128), 1.5, dtype=np.float32)),
        "model.layers.1.self_attn.indexer.wq_b.weight": ("F8_E4M3", np.ones((128, 128), dtype=ml_dtypes.float8_e4m3fn)),
        "model.layers.1.self_attn.indexer.wq_b.weight_scale_inv": ("F32", np.array([[0.5]], dtype=np.float32)),
        "model.layers.2.self_attn.indexer.wq_b.weight": ("F8_E4M3", np.ones((128, 128), dtype=ml_dtypes.float8_e4m3fn)),
        "model.layers.2.self_attn.indexer.wq_b.weight_scale_inv": ("F32", np.ones((2, 2), dtype=np.float32)),
    }
    fake_hf_cfg = types.SimpleNamespace(to_dict=lambda: {})

    with tempfile.TemporaryDirectory() as tmpdir:
      hf_dir = os.path.join(tmpdir, "hf")
      os.makedirs(hf_dir)
      shard_name = "model-00001-of-00001.safetensors"
      _write_raw_safetensors(os.path.join(hf_dir, shard_name), tensors)
      with open(os.path.join(hf_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {k: shard_name for k in tensors}}, f)

      last_info_calls = []

      def _run(
          model_name,
          lazy,
          save_dtype="bfloat16",
          hf_key="layer.q.weight",
          use_index_share=False,
          torch_none=True,
          model_dir=hf_dir,
      ):
        captured = []
        last_info_calls.clear()
        fake_cfg = types.SimpleNamespace(
            model_name=model_name,
            base_output_directory=os.path.join(tmpdir, "out"),
            run_name="test",
            hf_access_token=None,
            hf_lora_adapter_path="",
            load_parameters_path="",
            use_multimodal=False,
            use_index_share=use_index_share,
            index_share_pattern="FFSS",
            num_decoder_layers=4,
            scan_layers=False,
            checkpoint_storage_use_ocdbt=False,
            checkpoint_storage_use_zarr3=False,
        )
        with contextlib.ExitStack() as stack:
          stack.enter_context(mock.patch.object(to_maxtext.pyconfig, "initialize", return_value=fake_cfg))
          stack.enter_context(mock.patch.object(to_maxtext.max_utils, "print_system_information"))
          stack.enter_context(mock.patch.dict(to_maxtext.HF_IDS, {model_name: model_dir}))
          stack.enter_context(mock.patch.dict(to_maxtext.HF_MODEL_CONFIGS, {model_name: fake_hf_cfg}))
          stack.enter_context(
              mock.patch.dict(to_maxtext.PARAM_MAPPING, {model_name: lambda *_a, **_kw: {mt_key: hf_key}})
          )
          stack.enter_context(mock.patch.dict(to_maxtext.HOOK_FNS, {model_name: lambda *_a, **_kw: {}}))
          info_spy = stack.enter_context(
              mock.patch.object(
                  to_maxtext,
                  "get_maxtext_model_info",
                  return_value=({mt_key: (0, (128, 128))}, jax.tree_util.tree_structure([0])),
              )
          )
          stack.enter_context(
              mock.patch.object(
                  to_maxtext,
                  "save_weights_to_checkpoint",
                  side_effect=lambda _d, params, *_a, **_kw: captured.append(np.asarray(params[0])),
              )
          )
          if torch_none:
            stack.enter_context(mock.patch.object(to_maxtext, "torch", None))
          try:
            to_maxtext.main(["", f"model_name={model_name}"], lazy_load_tensors=lazy, save_dtype=save_dtype)
          finally:
            last_info_calls.append(info_spy.call_count)
        return captured[0]

      for model_name in ("glm5.1-744b", "glm5.2-744b"):
        for lazy in (True, False):
          with self.subTest(model_name=model_name, lazy=lazy):
            arr = _run(model_name, lazy=lazy)
            self.assertEqual(arr.dtype, ml_dtypes.bfloat16)
            np.testing.assert_allclose(arr.astype(np.float32), 0.5)

      if torch is not None:
        for lazy in (True, False):
          with self.subTest(torch_lazy=lazy):
            arr_pt = _run("glm5.1-744b", lazy=lazy, torch_none=False)
            self.assertEqual(arr_pt.dtype, ml_dtypes.bfloat16)
            np.testing.assert_allclose(arr_pt.astype(np.float32), 0.5)

      # Unlisted model stays unwrapped (weight is not multiplied by 0.25), and torch-less FP8/f32 cast to bf16.
      unlisted = _run("qwen3-0.6b", lazy=True)
      self.assertEqual(unlisted.dtype, ml_dtypes.bfloat16)
      np.testing.assert_allclose(unlisted.astype(np.float32), 2.0)
      for lazy in (True, False):
        with self.subTest(norm_cast_lazy=lazy):
          norm_arr = _run("glm5.1-744b", lazy=lazy, hf_key="layer.norm.weight")
          self.assertEqual(norm_arr.dtype, ml_dtypes.bfloat16)

      # Shared indexer layer: mismatched scale is not swallowed, and missing layer 3 resolves FP8 donor layer 1 -> 0.5.
      for lazy in (True, False):
        with self.subTest(index_share_lazy=lazy):
          with self.assertRaisesRegex(ValueError, "weight_scale_inv shape"):
            _run(
                "glm5.2-744b",
                lazy=lazy,
                hf_key="model.layers.2.self_attn.indexer.wq_b.weight",
                use_index_share=True,
            )
          shared = _run(
              "glm5.2-744b",
              lazy=lazy,
              hf_key="model.layers.3.self_attn.indexer.wq_b.weight",
              use_index_share=True,
          )
          self.assertEqual(shared.dtype, ml_dtypes.bfloat16)
          np.testing.assert_allclose(shared.astype(np.float32), 0.5)
      # pylint: disable=protected-access
      with self.assertRaisesRegex(ValueError, "weight_scale_inv shape"):
        to_maxtext._resolve_shared_indexer_tensor(
            "model.layers.3.self_attn.indexer.wq_b.weight",
            mock.Mock(side_effect=ValueError("weight_scale_inv shape")),
            config=types.SimpleNamespace(use_index_share=True, index_share_pattern="FFSS", num_decoder_layers=4),
        )
      # pylint: enable=protected-access

      # Disallowed save_dtype fails fast before get_maxtext_model_info and eager load_hf_dict_from_safetensors.
      single_fp8_dir = os.path.join(tmpdir, "single_fp8")
      os.makedirs(single_fp8_dir)
      _write_raw_safetensors(os.path.join(single_fp8_dir, "model.safetensors"), tensors)
      for model_dir_label, model_dir in (("indexed", hf_dir), ("single_file", single_fp8_dir)):
        for lazy in (True, False):
          with (
              self.subTest(upfront_reject=model_dir_label, lazy=lazy),
              mock.patch.object(
                  to_maxtext, "load_hf_dict_from_safetensors", side_effect=AssertionError("loaded eagerly")
              ),
              self.assertRaisesRegex(ValueError, "cannot be saved as float8_e4m3fn"),
          ):
            _run("glm5.1-744b", lazy=lazy, save_dtype="float8_e4m3fn", model_dir=model_dir)
          self.assertEqual(last_info_calls, [0])

      # Remote eager pre-check downloads only model.safetensors.index.json and rejects before snapshot_download.
      with (
          mock.patch.object(
              to_maxtext, "hf_hub_download", return_value=os.path.join(hf_dir, "model.safetensors.index.json")
          ) as idx_dl_spy,
          mock.patch.object(to_maxtext, "load_hf_dict_from_safetensors", side_effect=AssertionError("loaded eagerly")),
          self.assertRaisesRegex(ValueError, "cannot be saved as float8_e4m3fn"),
      ):
        _run("glm5.1-744b", lazy=False, save_dtype="float8_e4m3fn", model_dir="org/glm5-fp8")
      self.assertEqual(idx_dl_spy.call_count, 1)
      self.assertEqual(last_info_calls, [0])

      # Remote unindexed repo (EntryNotFoundError on index) still rejects disallowed save_dtype post-load, pre-model-info.
      with (
          mock.patch.object(to_maxtext, "hf_hub_download", side_effect=to_maxtext.EntryNotFoundError("no index")),
          mock.patch.object(
              to_maxtext,
              "load_hf_dict_from_safetensors",
              return_value={
                  "layer.q.weight": np.full((128, 128), 2.0, dtype=ml_dtypes.float8_e4m3fn),
                  "layer.q.weight_scale_inv": np.array([[0.25]], dtype=np.float32),
              },
          ),
          self.assertRaisesRegex(ValueError, "cannot be saved as float8_e4m3fn"),
      ):
        _run("glm5.1-744b", lazy=False, save_dtype="float8_e4m3fn", model_dir="org/glm5-unindexed")
      self.assertEqual(last_info_calls, [0])

      # Unindexed local shard without model.safetensors is rejected upfront before eager loading or model info.
      unindexed_dir = os.path.join(tmpdir, "unindexed_fp8")
      os.makedirs(unindexed_dir)
      _write_raw_safetensors(os.path.join(unindexed_dir, "model-00001-of-00001.safetensors"), tensors)
      with (
          mock.patch.object(to_maxtext, "load_hf_dict_from_safetensors", side_effect=AssertionError("loaded eagerly")),
          self.assertRaisesRegex(ValueError, "cannot be saved as float8_e4m3fn"),
      ):
        _run("glm5.1-744b", lazy=False, save_dtype="float8_e4m3fn", model_dir=unindexed_dir)
      self.assertEqual(last_info_calls, [0])

      # Cross-shard (weight, weight_scale_inv) lookup under lazy=True.
      xshard_dir = os.path.join(tmpdir, "cross_shard")
      os.makedirs(xshard_dir)
      _write_raw_safetensors(
          os.path.join(xshard_dir, "model-00001-of-00002.safetensors"),
          {"layer.q.weight": tensors["layer.q.weight"]},
      )
      _write_raw_safetensors(
          os.path.join(xshard_dir, "model-00002-of-00002.safetensors"),
          {"layer.q.weight_scale_inv": tensors["layer.q.weight_scale_inv"]},
      )
      with open(os.path.join(xshard_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "weight_map": {
                    "layer.q.weight": "model-00001-of-00002.safetensors",
                    "layer.q.weight_scale_inv": "model-00002-of-00002.safetensors",
                }
            },
            f,
        )
      xshard_arr = _run("glm5.1-744b", lazy=True, model_dir=xshard_dir)
      self.assertEqual(xshard_arr.dtype, ml_dtypes.bfloat16)
      np.testing.assert_allclose(xshard_arr.astype(np.float32), 0.5)

      # save_dtype="float32" preserves float32 precision with a non-bfloat16-representable scale.
      f32_dir = os.path.join(tmpdir, "f32_scale")
      os.makedirs(f32_dir)
      exact_scale = np.float32(0.1234567)
      _write_raw_safetensors(
          os.path.join(f32_dir, "model.safetensors"),
          {
              "layer.q.weight": ("F8_E4M3", np.full((128, 128), 2.0, dtype=ml_dtypes.float8_e4m3fn)),
              "layer.q.weight_scale_inv": ("F32", np.array([[exact_scale]], dtype=np.float32)),
          },
      )
      for lazy in (True, False):
        with self.subTest(f32_exact_lazy=lazy):
          f32_arr = _run("glm5.1-744b", lazy=lazy, save_dtype="float32", model_dir=f32_dir)
          self.assertEqual(f32_arr.dtype, np.float32)
          np.testing.assert_allclose(f32_arr, np.float32(2.0) * exact_scale, rtol=1e-7, atol=0.0)

      # BF16-only checkpoint (no *.weight_scale_inv) is preserved when save_dtype="float8_e4m3fn".
      bf16_dir = os.path.join(tmpdir, "bf16_only")
      os.makedirs(bf16_dir)
      _write_raw_safetensors(
          os.path.join(bf16_dir, "model.safetensors"),
          {"layer.norm.weight": ("BF16", np.full((128, 128), 1.5, dtype=ml_dtypes.bfloat16))},
      )
      for lazy in (True, False):
        with self.subTest(bf16_only_lazy=lazy):
          bf16_arr = _run(
              "glm5.1-744b", lazy=lazy, save_dtype="float8_e4m3fn", hf_key="layer.norm.weight", model_dir=bf16_dir
          )
          self.assertEqual(bf16_arr.dtype, ml_dtypes.bfloat16)
          np.testing.assert_allclose(bf16_arr.astype(np.float32), 1.5)


class DeepSeekV4ToMaxTextTest(unittest.TestCase):
  """Tests DeepSeek-V4 block-scale dequantization, unpaired-dtype guards, and `to_maxtext` wiring."""

  def test_helpers_reexports_dequant_and_fallback(self):
    # pylint: disable=protected-access
    self.assertIs(param_mapping.dequantize_block_scaled, dequantize.dequantize_block_scaled)
    self.assertIs(param_mapping._FP4_E2M1_VALUES, dequantize._FP4_E2M1_VALUES)
    self.assertTrue(to_maxtext._is_tid2eid_key("Tid2EidVar-decoder-layers_0-table"))
    self.assertTrue(to_maxtext._is_tid2eid_key(("Tid2EidVar-a", "Tid2EidVar-b")))
    self.assertFalse(to_maxtext._is_tid2eid_key(("Tid2EidVar-a", "params-b")))
    self.assertFalse(to_maxtext._is_tid2eid_key(()))
    self.assertFalse(to_maxtext._is_tid2eid_key(b"Tid2EidVar-a"))
    self.assertFalse(to_maxtext._is_tid2eid_key({"Tid2EidVar-a"}))
    self.assertFalse(to_maxtext._is_tid2eid_key("params-decoder-layers_0-table"))

    # JAX array UE8M0 bitcast, packed FP4, 0xFF -> NaN, and numeric uint8 compatibility in dequantize_block_scaled.
    w_fp8 = np.full((4, 4), 1.5, dtype=jnp.float8_e4m3fn)
    s_u8_2 = np.array([[128]], dtype=np.uint8)
    jax_out = dequantize.dequantize_deepseek_v4_block_scaled((jnp.asarray(w_fp8), jnp.asarray(s_u8_2)))
    self.assertEqual(jax_out.dtype, jnp.bfloat16)
    np.testing.assert_allclose(np.asarray(jax_out, dtype=np.float32), 3.0)
    v41_out = dequantize.dequantize_block_scaled((w_fp8, np.array([[2]], dtype=np.uint8)))
    np.testing.assert_allclose(np.asarray(v41_out, dtype=np.float32), 3.0)
    packed_fp4 = np.full((2, 2), np.uint8(0xA2), dtype=np.uint8).view(np.int8)
    fp4_out = dequantize.dequantize_deepseek_v4_block_scaled((packed_fp4, s_u8_2))
    self.assertEqual((fp4_out.shape, fp4_out.dtype), ((2, 4), jnp.bfloat16))
    np.testing.assert_allclose(
        np.asarray(fp4_out, dtype=np.float32), np.tile(np.array([2.0, -2.0], dtype=np.float32), (2, 2))
    )
    nan_out = dequantize.dequantize_deepseek_v4_block_scaled((w_fp8, np.array([[255]], dtype=np.uint8)))
    self.assertTrue(np.isnan(np.asarray(nan_out, dtype=np.float32)).all())

    # Empty-axis preservation and non-divisible tiled CPU dequantization.
    empty_w = np.empty((0, 4), dtype=jnp.float8_e4m3fn)
    empty_s = np.empty((0, 1), dtype=np.uint8)
    empty_np = dequantize.dequantize_deepseek_v4_block_scaled((empty_w, empty_s))
    self.assertEqual((empty_np.shape, empty_np.dtype), ((0, 4), jnp.bfloat16))
    empty_jax = dequantize.dequantize_deepseek_v4_block_scaled((jnp.asarray(empty_w), jnp.asarray(empty_s)))
    self.assertEqual((empty_jax.shape, empty_jax.dtype), ((0, 4), jnp.bfloat16))
    with mock.patch.object(dequantize, "_FP8_DEQUANT_TILE_ELEMS", 4):
      nd_w = np.ones((5, 5), dtype=jnp.float8_e4m3fn)
      nd_s = np.array([[1, 2], [4, 8]], dtype=np.uint8)
      nd_out = np.asarray(dequantize.dequantize_block_scaled((nd_w, nd_s)), dtype=np.float32)
    expected_nd = np.repeat(np.repeat(nd_s.astype(np.float32), 3, axis=0)[:5], 3, axis=1)[:, :5]
    np.testing.assert_array_equal(nd_out, expected_nd)

    # Rank, zero-size, bounds, unused-scale, divisibility, dtype, and array-type validation.
    for label, bad_w, bad_s, pattern in (
        ("1d_weight", np.ones((4,), dtype=jnp.float8_e4m3fn), s_u8_2, "Expected 2D"),
        ("3d_scale", w_fp8, np.full((1, 1, 1), 127, dtype=np.uint8), "Expected 2D"),
        ("zero_scale", w_fp8, np.empty((0, 1), dtype=np.uint8), "out of bounds"),
        (
            "empty_mismatch",
            np.empty((2 * 10**10 + 1, 0), dtype=jnp.float8_e4m3fn),
            np.full((2, 1), 127, dtype=np.uint8),
            "empty",
        ),
        ("empty_oversized", empty_w, np.empty((0, 5), dtype=np.uint8), "exceeds"),
        ("oversized_scale", w_fp8, np.full((1, 5), 127, dtype=np.uint8), "out of bounds"),
        ("unused_scale", np.ones((10, 4), dtype=jnp.float8_e4m3fn), np.full((6, 1), 127, dtype=np.uint8), "unused"),
    ):
      with self.subTest(bad_shape=label), self.assertRaisesRegex(ValueError, pattern):
        dequantize.dequantize_block_scaled((bad_w, bad_s))
      with self.subTest(bad_shape_ds4=label), self.assertRaisesRegex(ValueError, pattern):
        dequantize.dequantize_deepseek_v4_block_scaled((bad_w, bad_s))
    for label, bad_w, bad_s in (
        ("partial_131", np.ones((131, 128), dtype=jnp.float8_e4m3fn), np.full((2, 1), 127, dtype=np.uint8)),
        ("indivisible_3", np.ones((128, 128), dtype=jnp.float8_e4m3fn), np.full((3, 1), 127, dtype=np.uint8)),
    ):
      with self.subTest(non_divisible=label), self.assertRaisesRegex(ValueError, "not divisible"):
        dequantize.dequantize_deepseek_v4_block_scaled((bad_w, bad_s))
    for bad_w in (
        np.ones((4, 4), dtype=np.float32),
        np.ones((4, 4), dtype=ml_dtypes.bfloat16),
        np.ones((4, 4), dtype=np.uint8),
    ):
      with self.subTest(bad_w_dtype=bad_w.dtype), self.assertRaisesRegex(ValueError, "float8_e4m3fn or int8"):
        dequantize.dequantize_deepseek_v4_block_scaled((bad_w, s_u8_2))
    for bad_s in (
        np.ones((1, 1), dtype=np.float32),
        np.ones((1, 1), dtype=np.int8),
        np.ones((1, 1), dtype=jnp.float8_e4m3fn),
    ):
      with self.subTest(bad_s_dtype=bad_s.dtype), self.assertRaisesRegex(ValueError, "uint8 or float8_e8m0fnu"):
        dequantize.dequantize_deepseek_v4_block_scaled((w_fp8, bad_s))
    with self.assertRaisesRegex(TypeError, "matching NumPy or JAX"):
      dequantize.dequantize_deepseek_v4_block_scaled((jnp.asarray(w_fp8), s_u8_2))
    devices = jax.devices()
    if len(devices) >= 4:
      mesh_2x2 = jax.sharding.Mesh(np.array(devices[:4]).reshape(2, 2), ("x", "y"))
      w_sh = jax.device_put(w_fp8, jax.sharding.NamedSharding(mesh_2x2, jax.sharding.PartitionSpec("x")))
      s_sh = jax.device_put(
          np.full((4, 1), 127, dtype=np.uint8), jax.sharding.NamedSharding(mesh_2x2, jax.sharding.PartitionSpec("y"))
      )
      with self.assertRaisesRegex(ValueError, "cannot be dequantized per shard"):
        dequantize.dequantize_deepseek_v4_block_scaled((w_sh, s_sh))

    with tempfile.TemporaryDirectory() as tmpdir:
      # Remote single-file download is cached across tensor_specs and get_tensor.
      single_path = os.path.join(tmpdir, "model.safetensors")
      _write_raw_safetensors(single_path, {"layers.0.attn.wq_a.weight": ("F32", np.ones((2, 2), dtype=np.float32))})
      with (
          mock.patch.object(to_maxtext, "list_repo_files", return_value=["model.safetensors"]),
          mock.patch.object(to_maxtext, "hf_hub_download", return_value=single_path) as dl_spy,
      ):
        remote = to_maxtext.LazyHFLoader("org/repo", token=None)
        self.assertEqual(remote.tensor_specs(), {"layers.0.attn.wq_a.weight": ((2, 2), np.dtype(np.float32))})
        remote.get_tensor("layers.0.attn.wq_a.weight")
        self.assertEqual(dl_spy.call_count, 1)

      # When torch is installed without float8_e8m0fnu, is_ds41=True still falls back to read_safetensor_slice.
      e8m0_dir = os.path.join(tmpdir, "e8m0")
      os.makedirs(e8m0_dir)
      e8m0_arr = np.array([[128]], dtype=np.uint8).view(ml_dtypes.float8_e8m0fnu)
      _write_raw_safetensors(os.path.join(e8m0_dir, "model.safetensors"), {"s": ("F8_E8M0", e8m0_arr)})
      fake_torch = types.SimpleNamespace(Tensor=type("_FakeTensor", (), {}))

      @contextlib.contextmanager
      def _attr_error_open(*_a, **_kw):
        yield types.SimpleNamespace(get_tensor=mock.Mock(side_effect=AttributeError("no float8_e8m0fnu")))

      ds4_loader = to_maxtext.LazyHFLoader(e8m0_dir, token=None, is_ds41=True)
      plain_loader = to_maxtext.LazyHFLoader(e8m0_dir, token=None, is_ds41=False)
      with (
          mock.patch.object(to_maxtext, "torch", fake_torch),
          mock.patch.object(to_maxtext, "safe_open", side_effect=_attr_error_open),
      ):
        got_e8m0 = ds4_loader.get_tensor("s")
        self.assertEqual(got_e8m0.dtype, ml_dtypes.float8_e8m0fnu)
        np.testing.assert_array_equal(got_e8m0.view(np.uint8), np.array([[128]], dtype=np.uint8))
        with self.assertRaisesRegex(AttributeError, "no float8_e8m0fnu"):
          plain_loader.get_tensor("s")
    # pylint: enable=protected-access

  def test_main_deepseek4_quantized_bf16_guards_and_lora(self):
    default_mt_key = "params-decoder-layers_0-self_attention-wq_a-kernel"
    base_cfg_dict = {"quantization_config": {"quant_method": "fp8", "scale_fmt": "ue8m0"}}
    last_info_calls = []

    def _run_main(
        tmpdir,
        name,
        tensors=None,
        *,
        model_name="deepseek4-284b",
        mt_key=default_mt_key,
        target_shape=(4, 4),
        save_dtype="bfloat16",
        hf_source="layers.0.attn.wq_a.weight",
        merge_mode=False,
        lazy_load_tensors=True,
        force_torch_none=True,
        custom_hook=None,
        model_dir=None,
    ):
      last_info_calls.clear()
      if model_dir is None:
        hf_dir = os.path.join(tmpdir, name)
        os.makedirs(hf_dir)
        _write_raw_safetensors(os.path.join(hf_dir, "model.safetensors"), tensors)
      else:
        hf_dir = model_dir
      fake_hf_cfg = types.SimpleNamespace(to_dict=lambda: dict(base_cfg_dict))
      seen = {}

      def fake_map(cfg_dict, mt_cfg, scan, **kwargs):
        del cfg_dict, mt_cfg, scan
        seen["map_kwargs"] = kwargs
        return {mt_key: hf_source}

      def fake_hook(cfg_dict, mt_cfg, scan, **kwargs):
        del cfg_dict, mt_cfg, scan
        seen["hook_kwargs"] = kwargs

        def _hook(value, shape):
          seen["hook_input"] = value
          return custom_hook(value, shape) if custom_hook is not None else value

        return {mt_key: _hook}

      fake_cfg = types.SimpleNamespace(
          model_name=model_name,
          base_output_directory=os.path.join(tmpdir, f"out_{name}"),
          run_name="test",
          hf_access_token=None,
          hf_lora_adapter_path="/tmp/fake_lora" if merge_mode else "",
          load_parameters_path="/tmp/fake_base" if merge_mode else "",
          use_multimodal=False,
          use_index_share=False,
          scan_layers=False,
          checkpoint_storage_use_ocdbt=False,
          checkpoint_storage_use_zarr3=False,
      )
      orig_loader = to_maxtext.LazyHFLoader
      orig_eager = to_maxtext.load_hf_dict_from_safetensors

      def loader_spy(*args, **kwargs):
        seen["is_ds41"] = kwargs.get("is_ds41")
        return orig_loader(*args, **kwargs)

      def eager_spy(*args, **kwargs):
        seen["st_framework"] = kwargs.get("framework")
        return orig_eager(*args, **kwargs)

      with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(to_maxtext.pyconfig, "initialize", return_value=fake_cfg))
        stack.enter_context(mock.patch.object(to_maxtext.max_utils, "print_system_information"))
        stack.enter_context(mock.patch.object(to_maxtext, "LazyHFLoader", side_effect=loader_spy))
        if model_dir is None:
          stack.enter_context(mock.patch.object(to_maxtext, "load_hf_dict_from_safetensors", side_effect=eager_spy))
        stack.enter_context(
            mock.patch.object(to_maxtext, "_setup_merge_mode_getter", side_effect=lambda g, *_a, **_kw: g)
        )
        stack.enter_context(mock.patch.dict(to_maxtext.HF_IDS, {model_name: hf_dir}))
        stack.enter_context(mock.patch.dict(to_maxtext.HF_MODEL_CONFIGS, {model_name: fake_hf_cfg}))
        stack.enter_context(mock.patch.dict(to_maxtext.PARAM_MAPPING, {model_name: fake_map}))
        stack.enter_context(mock.patch.dict(to_maxtext.HOOK_FNS, {model_name: fake_hook}))
        info_spy = stack.enter_context(
            mock.patch.object(
                to_maxtext,
                "get_maxtext_model_info",
                return_value=({mt_key: (0, target_shape)}, jax.tree_util.tree_structure([0])),
            )
        )
        stack.enter_context(
            mock.patch.object(
                to_maxtext,
                "save_weights_to_checkpoint",
                side_effect=lambda _d, params, *_a, **_kw: seen.__setitem__("saved", np.asarray(params[0])),
            )
        )
        if force_torch_none or torch is None:
          stack.enter_context(mock.patch.object(to_maxtext, "torch", None))
        try:
          to_maxtext.main(
              ["", f"model_name={model_name}"],
              lazy_load_tensors=lazy_load_tensors,
              save_dtype=save_dtype,
          )
        finally:
          last_info_calls.append(info_spy.call_count)
      return seen

    mini_hf_dict = {
        **base_cfg_dict,
        "num_hidden_layers": 4,
        "n_routed_experts": 2,
        "num_hash_layers": 3,
        "compress_ratios": [0, 0, 4, 128],
        "num_nextn_predict_layers": 1,
    }
    mini_cfg = types.SimpleNamespace(
        model_name="deepseek4-284b",
        scan_layers=True,
        num_experts=2,
        base_num_decoder_layers=4,
        first_num_hash_layers=3,
        compress_ratios=[0, 0, 4, 128],
        mtp_num_layers=1,
        param_scan_axis=1,
        rope_type="default",
        mhc_split_axis_contraction=False,
        emb_dim=64,
        mhc_expansion_rate=4,
        base_num_query_heads=4,
        head_dim=16,
        q_lora_rank=16,
        o_groups=2,
        o_lora_rank=16,
        indexer_n_heads=2,
        indexer_head_dim=16,
        use_indexer=True,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      w_arr = np.full((4, 4), 1.5, dtype=ml_dtypes.float8_e4m3fn)
      s_arr = np.full((1, 1), 128, dtype=np.uint8)  # 2**(128 - 127) = 2.0
      q_tensors = {
          "layers.0.attn.wq_a.weight": ("F8_E4M3", w_arr),
          "layers.0.attn.wq_a.scale": ("U8", s_arr),
      }
      torch_modes = (True,) if torch is None else (False, True)
      for save_dtype, expected_dt in (("bfloat16", ml_dtypes.bfloat16), ("float32", np.float32)):
        for lazy in (True, False):
          for no_torch in torch_modes if save_dtype == "bfloat16" else (True,):
            with self.subTest(save_dtype=save_dtype, lazy=lazy, force_torch_none=no_torch):
              seen_q = _run_main(
                  tmpdir,
                  f"q_{save_dtype}_{lazy}_{no_torch}",
                  q_tensors,
                  save_dtype=save_dtype,
                  lazy_load_tensors=lazy,
                  force_torch_none=no_torch,
              )
              self.assertEqual(seen_q["map_kwargs"], {})
              self.assertEqual(seen_q["hook_kwargs"], {"saving_to_hf": False})
              self.assertEqual(seen_q["hook_input"].dtype, expected_dt)
              np.testing.assert_allclose(seen_q["hook_input"].astype(np.float32), 3.0)
              self.assertEqual(seen_q["saved"].dtype, expected_dt)
              np.testing.assert_allclose(seen_q["saved"].astype(np.float32), 3.0)
              if lazy:
                self.assertTrue(seen_q["is_ds41"])
              else:
                self.assertEqual(seen_q["st_framework"], "flax" if no_torch else "pt")

      # Paired I8 (packed FP4 0xA2 -> [1.0, -1.0]) + U8/F8_E8M0 (128 -> 2.0) end-to-end through the getter wrapper.
      packed_fp4 = np.full((2, 2), np.uint8(0xA2), dtype=np.uint8).view(np.int8)
      expected_fp4 = np.tile(np.array([2.0, -2.0], dtype=np.float32), (2, 2))
      for scale_code, scale_arr in (
          ("U8", np.array([[128]], dtype=np.uint8)),
          ("F8_E8M0", np.array([[128]], dtype=np.uint8).view(ml_dtypes.float8_e8m0fnu)),
      ):
        fp4_tensors = {
            "layers.0.attn.wq_a.weight": ("I8", packed_fp4),
            "layers.0.attn.wq_a.scale": (scale_code, scale_arr),
        }
        for save_dtype, expected_dt in (("bfloat16", ml_dtypes.bfloat16), ("float32", np.float32)):
          with self.subTest(fp4_scale=scale_code, save_dtype=save_dtype):
            seen_fp4 = _run_main(
                tmpdir,
                f"fp4_{scale_code}_{save_dtype}",
                fp4_tensors,
                target_shape=(2, 4),
                save_dtype=save_dtype,
            )
            self.assertEqual(seen_fp4["saved"].dtype, expected_dt)
            np.testing.assert_allclose(seen_fp4["saved"].astype(np.float32), expected_fp4)

      # Real MTP 2-tuple hook receives already-dequantized (e_proj, h_proj) and preserves `.T` orientation.
      mtp_key = "params-mtp_block-mtp_layer_1-mtp_1_projection-kernel"
      mtp_hook = to_maxtext.HOOK_FNS["deepseek4-284b"](mini_hf_dict, mini_cfg, scan_layers=False, saving_to_hf=False)[
          mtp_key
      ]
      e_w = np.arange(1, 25, dtype=np.float32).reshape(4, 6).astype(ml_dtypes.float8_e4m3fn)
      h_w = (np.arange(1, 25, dtype=np.float32) * 0.5).reshape(4, 6).astype(ml_dtypes.float8_e4m3fn)
      e_s = np.array([[127, 128], [128, 127]], dtype=np.uint8)
      h_s = np.array([[128, 127], [127, 128]], dtype=np.uint8)
      mtp_tensors = {
          "mtp.0.e_proj.weight": ("F8_E4M3", e_w),
          "mtp.0.e_proj.scale": ("U8", e_s),
          "mtp.0.h_proj.weight": ("F8_E4M3", h_w),
          "mtp.0.h_proj.scale": ("U8", h_s),
      }
      seen_mtp = _run_main(
          tmpdir,
          "mtp_real",
          mtp_tensors,
          mt_key=mtp_key,
          target_shape=(12, 4),
          hf_source=("mtp.0.e_proj.weight", "mtp.0.h_proj.weight"),
          custom_hook=mtp_hook,
      )
      e_exp = (e_w.astype(np.float32) * np.repeat(np.repeat([[1.0, 2.0], [2.0, 1.0]], 2, 0), 3, 1)).astype(
          ml_dtypes.bfloat16
      )
      h_exp = (h_w.astype(np.float32) * np.repeat(np.repeat([[2.0, 1.0], [1.0, 2.0]], 2, 0), 3, 1)).astype(
          ml_dtypes.bfloat16
      )
      np.testing.assert_allclose(seen_mtp["saved"][:6].astype(np.float32), e_exp.astype(np.float32).T)
      np.testing.assert_allclose(seen_mtp["saved"][6:].astype(np.float32), h_exp.astype(np.float32).T)

      # Pre-dequantized checkpoint supports LoRA merge; non-DS4 and DS4.1 keep their own `is_ds41` flag.
      bf16_tensors = {"layers.0.attn.wq_a.weight": ("F32", np.ones((4, 4), dtype=np.float32))}
      seen_bf16 = _run_main(tmpdir, "bf16", bf16_tensors, merge_mode=True)
      self.assertEqual(seen_bf16["map_kwargs"], {})
      seen_ds41 = _run_main(tmpdir, "ds41", q_tensors, model_name="deepseek4.1-flash")
      self.assertTrue(seen_ds41["is_ds41"])
      self.assertEqual(seen_ds41["hook_input"].dtype, ml_dtypes.float8_e4m3fn)
      seen_other = _run_main(tmpdir, "other", bf16_tensors, model_name="qwen3-30b-a3b")
      self.assertFalse(seen_other["is_ds41"])

      for idx, bad_dtype in enumerate(("float8_e4m3fn", DType.FLOAT8_E4M3FN, "float16")):
        with self.subTest(bad_dtype=bad_dtype), self.assertRaisesRegex(ValueError, "not supported"):
          _run_main(tmpdir, f"bad_dt_{idx}", q_tensors, save_dtype=bad_dtype)

      scale_inv_tensors = {
          "layers.0.attn.wq_a.weight": ("F8_E4M3", w_arr),
          "layers.0.attn.wq_a.weight_scale_inv": ("F32", np.ones((1, 1), dtype=np.float32)),
      }
      with self.assertRaisesRegex(ValueError, "deepseek_dequantize.py"):
        _run_main(tmpdir, "scale_inv", scale_inv_tensors)
      mixed_tensors = {**q_tensors, "layers.0.attn.wq_a.weight_scale_inv": ("F32", np.ones((1, 1), dtype=np.float32))}
      with self.assertRaisesRegex(ValueError, "deepseek_dequantize.py"):
        _run_main(tmpdir, "mixed_scales", mixed_tensors)

      # Eager mode rejects incompatible checkpoints upfront before loading shards or building abstract model info.
      eager_single = os.path.join(tmpdir, "eager_single")
      os.makedirs(eager_single)
      _write_raw_safetensors(os.path.join(eager_single, "model.safetensors"), q_tensors)
      eager_idx = os.path.join(tmpdir, "eager_idx")
      os.makedirs(eager_idx)
      _write_raw_safetensors(os.path.join(eager_idx, "s.safetensors"), scale_inv_tensors)
      eager_idx_json = os.path.join(eager_idx, "model.safetensors.index.json")
      with open(eager_idx_json, "w", encoding="utf-8") as f:
        json.dump({"weight_map": {k: "s.safetensors" for k in scale_inv_tensors}}, f)
      eager_xshard = os.path.join(tmpdir, "eager_xshard")
      os.makedirs(eager_xshard)
      _write_raw_safetensors(os.path.join(eager_xshard, "part1.safetensors"), q_tensors)
      _write_raw_safetensors(os.path.join(eager_xshard, "part2.safetensors"), scale_inv_tensors)
      for label, mdir, kwargs, pattern in (
          ("single_bad_dtype", eager_single, {"save_dtype": "float8_e4m3fn"}, "not supported"),
          ("single_merge", eager_single, {"merge_mode": True}, "Merging LoRA into a quantized DeepSeek-V4"),
          ("indexed_scale_inv", eager_idx, {}, "deepseek_dequantize.py"),
          ("xshard_mixed", eager_xshard, {}, "deepseek_dequantize.py"),
      ):
        with (
            self.subTest(eager_upfront=label),
            mock.patch.object(to_maxtext, "load_hf_dict_from_safetensors", side_effect=AssertionError("loaded eagerly")),
            self.assertRaisesRegex(ValueError, pattern),
        ):
          _run_main(tmpdir, f"up_{label}", lazy_load_tensors=False, model_dir=mdir, **kwargs)
        self.assertEqual(last_info_calls, [0])
      with (
          mock.patch.object(to_maxtext, "hf_hub_download", return_value=eager_idx_json) as idx_dl_spy,
          mock.patch.object(to_maxtext, "load_hf_dict_from_safetensors", side_effect=AssertionError("loaded eagerly")),
          self.assertRaisesRegex(ValueError, "deepseek_dequantize.py"),
      ):
        _run_main(tmpdir, "up_remote", lazy_load_tensors=False, model_dir="org/ds4-scale-inv")
      self.assertEqual(idx_dl_spy.call_count, 1)
      self.assertEqual(last_info_calls, [0])

      # Paired mismatched weight/scale dtypes, unpaired 1-byte preserved dtypes, and unmapped dtypes raise ValueError.
      with self.assertRaisesRegex(ValueError, "expected float8_e4m3fn or int8"):
        _run_main(
            tmpdir,
            "bad_pair_w",
            {
                "layers.0.attn.wq_a.weight": ("BF16", np.ones((4, 4), dtype=ml_dtypes.bfloat16)),
                "layers.0.attn.wq_a.scale": ("U8", s_arr),
            },
        )
      bad_f32_scale = {
          "layers.0.attn.wq_a.weight": ("F8_E4M3", w_arr),
          "layers.0.attn.wq_a.scale": ("F32", np.ones((1, 1), dtype=np.float32)),
      }
      bad_f32_idx_dir = os.path.join(tmpdir, "bad_pair_s_idx")
      os.makedirs(bad_f32_idx_dir)
      _write_raw_safetensors(os.path.join(bad_f32_idx_dir, "model-00001-of-00001.safetensors"), bad_f32_scale)
      with open(os.path.join(bad_f32_idx_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {k: "model-00001-of-00001.safetensors" for k in bad_f32_scale}}, f)
      for label, kwargs in (
          ("lazy_single", {"tensors": bad_f32_scale, "lazy_load_tensors": True}),
          ("eager_single", {"tensors": bad_f32_scale, "lazy_load_tensors": False}),
          ("lazy_indexed", {"model_dir": bad_f32_idx_dir, "lazy_load_tensors": True}),
          ("eager_indexed", {"model_dir": bad_f32_idx_dir, "lazy_load_tensors": False}),
      ):
        with (
            self.subTest(bad_f32_scale=label),
            mock.patch.object(to_maxtext, "load_hf_dict_from_safetensors", side_effect=AssertionError("loaded eagerly")),
            self.assertRaisesRegex(ValueError, r"expected uint8 or float8_e8m0fnu.*deepseek_dequantize\.py"),
        ):
          _run_main(tmpdir, f"bad_pair_s_{label}", **kwargs)
        self.assertEqual(last_info_calls, [0])

      # A valid uint8 scale followed by a float32 scale is still rejected upfront in eager and single-file lazy modes.
      mixed_dtype_scales = {
          "layers.0.attn.wq_a.weight": ("F8_E4M3", w_arr),
          "layers.0.attn.wq_a.scale": ("U8", s_arr),
          "layers.1.attn.wq_a.scale": ("F32", np.ones((1, 1), dtype=np.float32)),
      }
      mixed_idx_dir = os.path.join(tmpdir, "mixed_scale_dt_idx")
      os.makedirs(mixed_idx_dir)
      _write_raw_safetensors(os.path.join(mixed_idx_dir, "model-00001-of-00001.safetensors"), mixed_dtype_scales)
      with open(os.path.join(mixed_idx_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {k: "model-00001-of-00001.safetensors" for k in mixed_dtype_scales}}, f)
      for label, kwargs in (
          ("lazy_single", {"tensors": mixed_dtype_scales, "lazy_load_tensors": True}),
          ("eager_single", {"tensors": mixed_dtype_scales, "lazy_load_tensors": False}),
          ("eager_indexed", {"model_dir": mixed_idx_dir, "lazy_load_tensors": False}),
      ):
        with (
            self.subTest(mixed_scale_dt=label),
            mock.patch.object(to_maxtext, "load_hf_dict_from_safetensors", side_effect=AssertionError("loaded eagerly")),
            self.assertRaisesRegex(ValueError, r"layers\.1\.attn\.wq_a\.scale.*deepseek_dequantize\.py"),
        ):
          _run_main(tmpdir, f"mixed_scale_dt_{label}", **kwargs)
        self.assertEqual(last_info_calls, [0])

      unpaired_fp8 = {"layers.0.attn.wq_a.weight": ("F8_E4M3", w_arr)}
      for dt in ("bfloat16", "float32"):
        with self.subTest(unpaired_fp8_dt=dt), self.assertRaisesRegex(ValueError, "unpaired float8_e4m3fn"):
          _run_main(tmpdir, f"unpaired_fp8_{dt}", unpaired_fp8, save_dtype=dt)
      mtp_unpaired = {"mtp.0.e_proj.weight": ("F8_E4M3", w_arr), "mtp.0.h_proj.weight": ("F8_E4M3", w_arr)}
      with self.assertRaisesRegex(ValueError, "unpaired float8_e4m3fn"):
        _run_main(tmpdir, "mtp_unpaired", mtp_unpaired, hf_source=("mtp.0.e_proj.weight", "mtp.0.h_proj.weight"))

      unpaired_e5m2 = {"layers.0.attn.wq_a.weight": ("F8_E5M2", np.ones((4, 4), dtype=ml_dtypes.float8_e5m2))}
      unpaired_e8m0 = {"layers.0.attn.wq_a.weight": ("F8_E8M0", np.ones((4, 4), dtype=ml_dtypes.float8_e8m0fnu))}
      unpaired_i8 = {"layers.0.attn.wq_a.weight": ("I8", np.ones((4, 4), dtype=np.int8))}
      unpaired_u8 = {"layers.0.attn.wq_a.weight": ("U8", np.ones((4, 4), dtype=np.uint8))}
      unmapped = {"layers.0.attn.wq_a.weight": ("C64", np.ones((4, 4), dtype=np.complex64))}
      for label, raw_tensors, save_dtype, pattern in (
          ("e5m2_bf16", unpaired_e5m2, "bfloat16", "unpaired float8_e5m2"),
          ("e8m0_bf16", unpaired_e8m0, "bfloat16", "unpaired float8_e8m0fnu"),
          ("i8_bf16", unpaired_i8, "bfloat16", "unpaired int8"),
          ("u8_bf16", unpaired_u8, "bfloat16", "unpaired uint8"),
          ("e5m2_fp8", unpaired_e5m2, "float8_e4m3fn", "unpaired float8_e5m2"),
          ("i8_fp8", unpaired_i8, "float8_e4m3fn", "unpaired int8"),
          ("unmapped_c64", unmapped, "bfloat16", "unsupported unmapped tensor dtype 'C64'"),
      ):
        with self.subTest(unpaired=label), self.assertRaisesRegex(ValueError, pattern):
          _run_main(tmpdir, f"unpaired_{label}", raw_tensors, save_dtype=save_dtype)

      # Unpaired F8_E4M3 is allowed when saving to float8_e4m3fn; Tid2EidVar- int8/uint8 upcast to float32 while
      # FP8 Tid2EidVar- tensors and eager PyTorch FNUZ FP8 tensors are rejected.
      seen_fp8_ok = _run_main(tmpdir, "fp8_ok", unpaired_fp8, save_dtype="float8_e4m3fn")
      self.assertEqual(seen_fp8_ok["saved"].dtype, ml_dtypes.float8_e4m3fn)
      tid_key = "Tid2EidVar-decoder-layers_0-tid2eid"
      seen_tid_i8 = _run_main(tmpdir, "tid_i8", unpaired_i8, mt_key=tid_key)
      self.assertEqual(seen_tid_i8["saved"].dtype, np.float32)
      np.testing.assert_array_equal(seen_tid_i8["saved"], np.ones((4, 4), dtype=np.float32))
      tid_u8_tensors = {"layers.0.attn.wq_a.weight": ("U8", np.full((4, 4), 255, dtype=np.uint8))}
      for tid_save_dt in ("bfloat16", "float8_e4m3fn"):
        seen_tid_u8 = _run_main(tmpdir, f"tid_u8_{tid_save_dt}", tid_u8_tensors, mt_key=tid_key, save_dtype=tid_save_dt)
        self.assertEqual(seen_tid_u8["saved"].dtype, np.float32)
        np.testing.assert_array_equal(seen_tid_u8["saved"], np.full((4, 4), 255.0, dtype=np.float32))
      tid_i64_tensors = {"layers.0.attn.wq_a.weight": ("I64", np.full((4, 4), 383, dtype=np.int64))}
      seen_tid_i64 = _run_main(tmpdir, "tid_i64_fp8", tid_i64_tensors, mt_key=tid_key, save_dtype="float8_e4m3fn")
      self.assertEqual(seen_tid_i64["saved"].dtype, np.float32)
      np.testing.assert_array_equal(seen_tid_i64["saved"], np.full((4, 4), 383.0, dtype=np.float32))
      for label, raw_tensors, save_dtype, pattern in (
          ("e4m3_bf16", unpaired_fp8, "bfloat16", "unpaired float8_e4m3fn"),
          ("e4m3_fp8", unpaired_fp8, "float8_e4m3fn", "unpaired float8_e4m3fn"),
          ("e5m2_bf16", unpaired_e5m2, "bfloat16", "unpaired float8_e5m2"),
          ("e8m0_bf16", unpaired_e8m0, "bfloat16", "unpaired float8_e8m0fnu"),
      ):
        with self.subTest(tid_fp8=label), self.assertRaisesRegex(ValueError, pattern):
          _run_main(tmpdir, f"tid_bad_{label}", raw_tensors, mt_key=tid_key, save_dtype=save_dtype)

      if torch is not None:
        t_bf16 = torch.ones((2, 2), dtype=torch.bfloat16)
        self.assertEqual(_convert_tensor_to_numpy(t_bf16, "float32", is_ds41=True).dtype, np.float32)
        for dt_name in ("float8_e4m3fnuz", "float8_e5m2fnuz"):
          if hasattr(torch, dt_name):
            t_fnuz = torch.ones((4, 4), dtype=torch.float32).to(getattr(torch, dt_name))
            with (
                self.subTest(eager_fnuz=dt_name),
                mock.patch.object(
                    to_maxtext, "load_hf_dict_from_safetensors", return_value={"layers.0.attn.wq_a.weight": t_fnuz}
                ),
                self.assertRaisesRegex(ValueError, f"(unpaired|unsupported unmapped).*{dt_name}"),
            ):
              _run_main(
                  tmpdir,
                  f"eager_{dt_name}",
                  {"layers.0.attn.wq_a.weight": ("F32", np.ones((4, 4), dtype=np.float32))},
                  lazy_load_tensors=False,
                  force_torch_none=False,
              )

      with self.assertRaisesRegex(ValueError, "Merging LoRA into a quantized DeepSeek-V4"):
        _run_main(tmpdir, "merge", q_tensors, merge_mode=True)
      # pylint: disable=protected-access
      disallow_spec = dataclasses.replace(
          to_maxtext._DS4_BLOCK_DEQUANT_SPEC, disallow_paired_error=to_maxtext._DS4_MERGE_ERROR
      )
      disallow_getter = to_maxtext._block_dequantizing_getter(
          mock.Mock(side_effect=AssertionError("fetched paired weight")),
          lambda k: k == "w.scale",
          "bfloat16",
          lambda _k: np.dtype(ml_dtypes.float8_e4m3fn),
          disallow_spec,
      )
      with self.assertRaisesRegex(ValueError, "Merging LoRA into a quantized DeepSeek-V4"):
        disallow_getter("w.weight")
      # pylint: enable=protected-access

    # Real DeepSeek-V4 mapping stays unpaired (no include_block_scales) and standalone LoRA adapter works scanned.
    self.assertEqual(
        to_maxtext.PARAM_MAPPING["deepseek4-284b"](mini_hf_dict, mini_cfg, scan_layers=False)[default_mt_key],
        "layers.0.attn.wq_a.weight",
    )
    lora_weights = {
        "layers.0.attn.wq_a.lora_A.weight": np.ones((4, 16), dtype=np.float32),
        "layers.3.attn.wq_a.lora_A.weight": np.ones((4, 16), dtype=np.float32),
    }
    with mock.patch.dict(
        to_maxtext.HF_MODEL_CONFIGS,
        {"deepseek4-284b": types.SimpleNamespace(to_dict=lambda: dict(mini_hf_dict))},
    ):
      adapter_tree = to_maxtext.convert_lora_to_maxtext_adapter(mini_cfg, lora_weights, save_dtype="bfloat16")
    unrolled = adapter_tree["decoder"]["layers_0"]["self_attention"]["wq_a"]["kernel_lora_a"]["value"]
    scanned = adapter_tree["decoder"]["scanned_blocks"]["layers_0"]["self_attention"]["wq_a"]["kernel_lora_a"]["value"]
    self.assertEqual((unrolled.shape, unrolled.dtype), ((16, 4), ml_dtypes.bfloat16))
    self.assertEqual((scanned.shape, scanned.dtype), ((16, 1, 4), ml_dtypes.bfloat16))


if __name__ == "__main__":
  absltest.main()
