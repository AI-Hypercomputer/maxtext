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

import contextlib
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
from maxtext.checkpoint_conversion.utils.param_mapping import dequantize_fp8_scale_inv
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
        "layer.bf16_with_scale.weight": np.ones((128, 128), dtype=ml_dtypes.bfloat16),
        "layer.bf16_with_scale.weight_scale_inv": np.array([[2.0]], dtype=np.float32),
        "layer.u8_scale.weight": np.ones((128, 128), dtype=ml_dtypes.float8_e4m3fn),
        "layer.u8_scale.weight_scale_inv": np.array([[127]], dtype=np.uint8),
    }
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
      return store[key].dtype if key in store else None

    getter_bf16 = to_maxtext._fp8_scale_inv_dequantizing_getter(raw_getter, store.__contains__, "bfloat16", get_raw_dtype)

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

    bad_targets = ("float8_e4m3fn", DType.FLOAT8_E4M3FN, ml_dtypes.float8_e4m3fn, jnp.float8_e4m3fn, "int8", "object")
    for bad_target in bad_targets:
      with self.subTest(bad_target=bad_target), self.assertRaisesRegex(ValueError, "cannot be saved as"):
        getter_bf16("layer.q.weight", dtype=bad_target)
    getter_fp8 = to_maxtext._fp8_scale_inv_dequantizing_getter(
        raw_getter, store.__contains__, "float8_e4m3fn", get_raw_dtype
    )
    with self.assertRaisesRegex(ValueError, "cannot be saved as"):
      getter_fp8("layer.q.weight")

    with self.assertRaisesRegex(ValueError, "missing sibling layer.unscaled_fp8.weight_scale_inv"):
      getter_bf16("layer.unscaled_fp8.weight")
    with self.assertRaisesRegex(ValueError, "missing sibling layer.unscaled_e5m2_scale_inv"):
      getter_bf16("layer.unscaled_e5m2")
    with self.assertRaisesRegex(ValueError, "expected float8_e4m3fn"):
      getter_bf16("layer.bf16_with_scale.weight")
    with self.assertRaisesRegex(ValueError, "expected floating-point scale dtype"):
      getter_bf16("layer.u8_scale.weight")

    # Missing key without sibling scale delegates to raw_getter so index-share fallback can run.
    with self.assertRaises(KeyError):
      getter_bf16("layer.missing.weight")
    # pylint: enable=protected-access

  def test_lazy_hf_loader_has_key_caching_dtype_security_and_torchless_fp8(self):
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
      with mock.patch.object(to_maxtext, "safe_open", wraps=to_maxtext.safe_open) as open_spy:
        self.assertTrue(loader.has_key("layer.q.weight"))
        self.assertTrue(loader.has_key("layer.q.weight_scale_inv"))
        self.assertFalse(loader.has_key("layer.missing.weight"))
        self.assertEqual(open_spy.call_count, 1)

      self.assertEqual(loader.get_tensor_dtype("layer.q.weight"), np.dtype(ml_dtypes.float8_e4m3fn))
      self.assertEqual(loader.get_tensor_dtype("layer.q.weight_scale_inv"), np.dtype(np.float32))
      self.assertIsNone(loader.get_tensor_dtype("layer.missing.weight"))

      # Torch-less LazyHFLoader.get_tensor must read F8_E4M3 via read_safetensor_slice when is_ds41=False.
      with mock.patch.object(to_maxtext, "torch", None):
        raw_fp8 = loader.get_tensor("layer.q.weight", dtype="float8_e4m3fn")
        self.assertEqual(raw_fp8.dtype, np.dtype(ml_dtypes.float8_e4m3fn))
        getter = to_maxtext._fp8_scale_inv_dequantizing_getter(
            loader.get_tensor, loader.has_key, "bfloat16", loader.get_tensor_dtype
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

      # Indexed local checkpoint.
      idx_dir = os.path.join(tmpdir, "indexed")
      os.makedirs(idx_dir)
      shard_name = "model-00001-of-00001.safetensors"
      _write_raw_safetensors(os.path.join(idx_dir, shard_name), tensors)
      with open(os.path.join(idx_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {k: shard_name for k in tensors}}, f)
      idx_loader = to_maxtext.LazyHFLoader(idx_dir, token=None, save_dtype="bfloat16")
      self.assertTrue(idx_loader.has_key("layer.q.weight_scale_inv"))
      self.assertFalse(idx_loader.has_key("layer.absent.weight"))
      self.assertEqual(idx_loader.get_tensor_dtype("layer.q.weight"), np.dtype(ml_dtypes.float8_e4m3fn))

      # Disallowed relative segments, drive prefixes, and escaping symlinks are rejected, including via direct get_tensor.
      outside = os.path.join(tmpdir, "outside.safetensors")
      _write_raw_safetensors(outside, tensors)
      for bad in ("../outside.safetensors", ".", "./", "a/./b.safetensors"):
        with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "not allowed"):
          to_maxtext._validate_local_shard_path(bad, single_dir)
      with self.assertRaisesRegex(ValueError, "non-empty relative path"):
        to_maxtext._validate_local_shard_path("C:outside.safetensors", single_dir)
      bad_idx_dir = os.path.join(tmpdir, "bad_indexed")
      os.makedirs(bad_idx_dir)
      with open(os.path.join(bad_idx_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {"layer.q.weight": "../outside.safetensors"}}, f)
      with self.assertRaisesRegex(ValueError, "not allowed"):
        to_maxtext.LazyHFLoader(bad_idx_dir, token=None, save_dtype="bfloat16").get_tensor("layer.q.weight")
      escape_dir = os.path.join(tmpdir, "escape")
      os.makedirs(escape_dir)
      os.symlink(outside, os.path.join(escape_dir, "model.safetensors"))
      escape_loader = to_maxtext.LazyHFLoader(escape_dir, token=None, save_dtype="bfloat16")
      with self.assertRaisesRegex(ValueError, "escapes"):
        escape_loader.get_tensor("layer.q.weight")
      with self.assertRaisesRegex(ValueError, "escapes"):
        escape_loader.has_key("layer.q.weight")

      # Remote single-file checkpoint downloads once across repeated has_key calls.
      with (
          mock.patch.object(to_maxtext, "list_repo_files", return_value=["model.safetensors"]),
          mock.patch.object(to_maxtext, "hf_hub_download", return_value=single_path) as dl_spy,
      ):
        remote_loader = to_maxtext.LazyHFLoader("org/repo", token=None, save_dtype="bfloat16")
        self.assertTrue(remote_loader.has_key("layer.q.weight"))
        self.assertFalse(remote_loader.has_key("layer.nope"))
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

      def _run(model_name, lazy, save_dtype="bfloat16", hf_key="layer.q.weight", use_index_share=False, torch_none=True):
        captured = []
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
          stack.enter_context(mock.patch.dict(to_maxtext.HF_IDS, {model_name: hf_dir}))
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
          except ValueError:
            if save_dtype == "float8_e4m3fn":
              self.assertEqual(info_spy.call_count, 0)
            raise
        return captured[0]

      for model_name in ("glm5.1-744b", "glm5.2-744b"):
        for lazy in (True, False):
          with self.subTest(model_name=model_name, lazy=lazy):
            arr = _run(model_name, lazy=lazy)
            np.testing.assert_allclose(arr.astype(np.float32), 0.5)

      if torch is not None:
        arr_pt = _run("glm5.1-744b", lazy=True, torch_none=False)
        np.testing.assert_allclose(arr_pt.astype(np.float32), 0.5)

      # Unlisted model stays unwrapped (weight is not multiplied by 0.25), and torch-less eager/lazy f32 casts to bf16.
      unlisted = _run("qwen3-0.6b", lazy=True)
      np.testing.assert_allclose(unlisted.astype(np.float32), 2.0)
      for lazy in (True, False):
        with self.subTest(norm_cast_lazy=lazy):
          norm_arr = _run("glm5.1-744b", lazy=lazy, hf_key="layer.norm.weight")
          self.assertEqual(norm_arr.dtype, ml_dtypes.bfloat16)

      # Corrupt scale shape on a shared indexer layer must NOT be swallowed by index-share fallback.
      with self.assertRaisesRegex(ValueError, "weight_scale_inv shape"):
        _run(
            "glm5.2-744b",
            lazy=True,
            hf_key="model.layers.2.self_attn.indexer.wq_b.weight",
            use_index_share=True,
        )

      # Disallowed save_dtype fails fast before get_maxtext_model_info and eager load_hf_dict_from_safetensors.
      for lazy in (True, False):
        with (
            self.subTest(upfront_reject_lazy=lazy),
            mock.patch.object(to_maxtext, "load_hf_dict_from_safetensors", side_effect=AssertionError("loaded eagerly")),
            self.assertRaisesRegex(ValueError, "cannot be saved as float8_e4m3fn"),
        ):
          _run("glm5.1-744b", lazy=lazy, save_dtype="float8_e4m3fn")


if __name__ == "__main__":
  absltest.main()
