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


class DeepSeekV4ToMaxTextTest(unittest.TestCase):
  """Tests DeepSeek-V4 block-scale detection, safety guards, and `to_maxtext` wiring."""

  def test_has_block_scales_and_path_validation(self):
    # pylint: disable=protected-access
    self.assertTrue(to_maxtext._has_block_scales(None, {"layers.0.attn.wq_a.scale": np.ones((1,))}))
    self.assertFalse(to_maxtext._has_block_scales(None, {"layers.0.attn.wq_a.weight": np.ones((1,))}))

    tensors = {
        "layers.0.attn.wq_a.weight": ("F8_E4M3", np.ones((4, 4), dtype=ml_dtypes.float8_e4m3fn)),
        "layers.0.attn.wq_a.scale": ("U8", np.full((1, 1), 127, dtype=np.uint8)),
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      idx_dir = os.path.join(tmpdir, "idx")
      os.makedirs(idx_dir)
      _write_raw_safetensors(os.path.join(idx_dir, "s.safetensors"), tensors)
      with open(os.path.join(idx_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {k: "s.safetensors" for k in tensors}}, f)
      self.assertTrue(to_maxtext._has_block_scales(to_maxtext.LazyHFLoader(idx_dir, token=None), None))

      single_dir = os.path.join(tmpdir, "single")
      os.makedirs(single_dir)
      single_path = os.path.join(single_dir, "model.safetensors")
      _write_raw_safetensors(single_path, {"layers.0.attn.wq_a.weight": ("F32", np.ones((2, 2), dtype=np.float32))})
      self.assertFalse(to_maxtext._has_block_scales(to_maxtext.LazyHFLoader(single_dir, token=None), None))

      # Remote single-file download is cached in _local_shard_paths across get_keys and get_tensor.
      with (
          mock.patch.object(to_maxtext, "list_repo_files", return_value=["model.safetensors"]),
          mock.patch.object(to_maxtext, "hf_hub_download", return_value=single_path) as dl_spy,
      ):
        remote = to_maxtext.LazyHFLoader("org/repo", token=None)
        self.assertFalse(to_maxtext._has_block_scales(remote, None))
        remote.get_tensor("layers.0.attn.wq_a.weight")
        self.assertEqual(dl_spy.call_count, 1)

      bad_paths = (
          "",
          None,
          ".",
          "./",
          "a/./b.safetensors",
          "a//b.safetensors",
          "/etc/passwd",
          "\\abs\\shard",
          "C:foo.safetensors",
          "C:/foo.safetensors",
          "../escape.safetensors",
          "a/../../b.safetensors",
      )
      for bad in bad_paths:
        with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Invalid checkpoint shard path"):
          to_maxtext._validate_local_shard_path(bad, single_dir)

      # Escaping symlink and directory entries are rejected (matching mtp.py local shard containment).
      escape_dir = os.path.join(tmpdir, "escape")
      os.makedirs(escape_dir)
      os.symlink(single_path, os.path.join(escape_dir, "model.safetensors"))
      escape_loader = to_maxtext.LazyHFLoader(escape_dir, token=None)
      with self.assertRaisesRegex(ValueError, "escapes"):
        escape_loader.get_keys()
      with self.assertRaisesRegex(ValueError, "escapes"):
        escape_loader.get_tensor("layers.0.attn.wq_a.weight")
      os.makedirs(os.path.join(single_dir, "subdir"))
      with self.assertRaisesRegex(ValueError, "regular file"):
        to_maxtext._validate_local_shard_path("subdir", single_dir)
    # pylint: enable=protected-access

  def test_main_deepseek4_quantized_bf16_guards_and_lora(self):
    mt_key = "params-decoder-layers_0-self_attention-wq_a-kernel"
    base_cfg_dict = {"quantization_config": {"quant_method": "fp8", "scale_fmt": "ue8m0"}}
    fake_hf_cfg = types.SimpleNamespace(to_dict=lambda: dict(base_cfg_dict))

    def _run_main(tmpdir, name, tensors, *, hf_source="layers.0.attn.wq_a.weight", merge_mode=False):
      hf_dir = os.path.join(tmpdir, name)
      os.makedirs(hf_dir)
      _write_raw_safetensors(os.path.join(hf_dir, "model.safetensors"), tensors)
      seen = {}

      def fake_map(cfg_dict, _mt_cfg, _scan, **kwargs):
        seen["has_qcfg"] = "quantization_config" in cfg_dict
        seen["map_kwargs"] = kwargs
        return {mt_key: hf_source}

      def fake_hook(_cfg_dict, _mt_cfg, _scan, **kwargs):
        seen["hook_kwargs"] = kwargs
        return {mt_key: (lambda pair, _shape: np.zeros((4, 4), dtype=ml_dtypes.bfloat16))}

      fake_cfg = types.SimpleNamespace(
          model_name="deepseek4-284b",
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

      def loader_spy(*args, **kwargs):
        seen["is_ds41"] = kwargs.get("is_ds41")
        return orig_loader(*args, **kwargs)

      with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(to_maxtext.pyconfig, "initialize", return_value=fake_cfg))
        stack.enter_context(mock.patch.object(to_maxtext.max_utils, "print_system_information"))
        stack.enter_context(mock.patch.object(to_maxtext, "LazyHFLoader", side_effect=loader_spy))
        stack.enter_context(mock.patch.dict(to_maxtext.HF_IDS, {"deepseek4-284b": hf_dir}))
        stack.enter_context(mock.patch.dict(to_maxtext.HF_MODEL_CONFIGS, {"deepseek4-284b": fake_hf_cfg}))
        stack.enter_context(mock.patch.dict(to_maxtext.PARAM_MAPPING, {"deepseek4-284b": fake_map}))
        stack.enter_context(mock.patch.dict(to_maxtext.HOOK_FNS, {"deepseek4-284b": fake_hook}))
        stack.enter_context(
            mock.patch.object(
                to_maxtext,
                "get_maxtext_model_info",
                return_value=({mt_key: (0, (4, 4))}, jax.tree_util.tree_structure([0])),
            )
        )
        stack.enter_context(
            mock.patch.object(
                to_maxtext,
                "save_weights_to_checkpoint",
                side_effect=lambda _d, params, *_a, **_kw: np.asarray(params[0]),
            )
        )
        stack.enter_context(mock.patch.object(to_maxtext, "torch", None))
        to_maxtext.main(["", "model_name=deepseek4-284b"], lazy_load_tensors=True, save_dtype="bfloat16")
      return seen

    with tempfile.TemporaryDirectory() as tmpdir:
      q_tensors = {
          "layers.0.attn.wq_a.weight": ("F8_E4M3", np.ones((4, 4), dtype=ml_dtypes.float8_e4m3fn)),
          "layers.0.attn.wq_a.scale": ("U8", np.full((1, 1), 127, dtype=np.uint8)),
      }
      seen_q = _run_main(tmpdir, "q", q_tensors, hf_source=("layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.scale"))
      self.assertTrue(seen_q["has_qcfg"])
      self.assertTrue(seen_q["is_ds41"])
      self.assertEqual(seen_q["map_kwargs"], {"include_block_scales": True})
      self.assertEqual(seen_q["hook_kwargs"], {"saving_to_hf": False, "include_block_scales": True})

      bf16_tensors = {"layers.0.attn.wq_a.weight": ("F32", np.ones((4, 4), dtype=np.float32))}
      seen_bf16 = _run_main(tmpdir, "bf16", bf16_tensors)
      self.assertFalse(seen_bf16["has_qcfg"])
      self.assertEqual(seen_bf16["map_kwargs"], {})

      scale_inv_tensors = {
          "layers.0.attn.wq_a.weight": ("F8_E4M3", np.ones((4, 4), dtype=ml_dtypes.float8_e4m3fn)),
          "layers.0.attn.wq_a.weight_scale_inv": ("F32", np.ones((1, 1), dtype=np.float32)),
      }
      with self.assertRaisesRegex(ValueError, "deepseek_dequantize.py"):
        _run_main(tmpdir, "scale_inv", scale_inv_tensors)

      unpaired_fp8 = {"layers.0.attn.wq_a.weight": ("F8_E4M3", np.ones((4, 4), dtype=ml_dtypes.float8_e4m3fn))}
      with self.assertRaisesRegex(ValueError, "unpaired float8_e4m3fn"):
        _run_main(tmpdir, "unpaired_fp8", unpaired_fp8)

      unpaired_e5m2 = {"layers.0.attn.wq_a.weight": ("F8_E5M2", np.ones((4, 4), dtype=ml_dtypes.float8_e5m2))}
      with self.assertRaisesRegex(ValueError, "unpaired float8_e5m2"):
        _run_main(tmpdir, "unpaired_e5m2", unpaired_e5m2)
      if torch is not None:
        t_e5m2 = torch.ones((2, 2), dtype=torch.float32).to(torch.float8_e5m2)
        self.assertEqual(_convert_tensor_to_numpy(t_e5m2, "bfloat16", is_ds41=True).dtype, ml_dtypes.float8_e5m2)

      with self.assertRaisesRegex(ValueError, "Merging LoRA into a quantized DeepSeek-V4"):
        _run_main(tmpdir, "merge", q_tensors, merge_mode=True)

    # Standalone LoRA adapter conversion uses the real mapping (with quantization_config) without pairing scales.
    lora_cfg = types.SimpleNamespace(
        model_name="deepseek4-284b",
        scan_layers=False,
        num_experts=2,
        base_num_decoder_layers=4,
        first_num_hash_layers=3,
        compress_ratios=[0, 0, 4, 128],
        mtp_num_layers=0,
        param_scan_axis=1,
        rope_type="default",
    )
    mini_hf_dict = {
        **base_cfg_dict,
        "num_hidden_layers": 4,
        "n_routed_experts": 2,
        "num_hash_layers": 3,
        "compress_ratios": [0, 0, 4, 128],
    }
    lora_weights = {"layers.0.attn.wq_a.lora_A.weight": np.ones((4, 16), dtype=np.float32)}
    with mock.patch.dict(
        to_maxtext.HF_MODEL_CONFIGS,
        {"deepseek4-284b": types.SimpleNamespace(to_dict=lambda: dict(mini_hf_dict))},
    ):
      adapter_tree = to_maxtext.convert_lora_to_maxtext_adapter(lora_cfg, lora_weights, save_dtype="bfloat16")
    self.assertTrue(adapter_tree)


if __name__ == "__main__":
  absltest.main()
