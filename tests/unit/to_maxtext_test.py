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

"""Tests for to_maxtext.py"""

import json
import os
import struct
import tempfile
import threading
import types
import unittest
from unittest import mock
from absl.testing import absltest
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


if __name__ == "__main__":
  absltest.main()
