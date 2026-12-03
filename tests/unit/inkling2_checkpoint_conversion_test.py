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

"""Unit tests for Inkling 2 Mini checkpoint conversion (`to_maxtext` and `to_huggingface`)."""

import copy
from functools import partial
import json
import os
import sys
import tempfile
import unittest

from absl.testing import parameterized
from etils import epath
from flax import nnx
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import orbax.checkpoint as ocp
from safetensors.numpy import save_file as safetensors_save_file

from maxtext.checkpoint_conversion import to_huggingface
from maxtext.checkpoint_conversion import to_maxtext
from maxtext.checkpoint_conversion.utils import utils as conversion_utils
from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS, inkling2_mini_dict
from maxtext.checkpoint_conversion.utils.hf_shape import HF_SHAPE
from maxtext.checkpoint_conversion.utils.param_mapping import (
    HOOK_FNS,
    OptionalHFKey,
    PARAM_MAPPING,
    _dequantize_inkling2_experts,
)
from maxtext.checkpoint_conversion.utils.tensor_handling import single_stack_axis
from maxtext.configs import pyconfig
from maxtext.utils import checkpoint_dtype_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path

try:
  import torch  # pylint: disable=g-import-not-at-top

  HAS_TORCH = True
except ImportError:
  torch = None
  HAS_TORCH = False

_E2M1_REF = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _synthetic_hf_config(
    *,
    num_layers: int = 8,
    block_size: int = 2,
    core_start: int = 2,
    core_end: int = 6,
    num_experts: int = 4,
) -> dict:
  """Builds a minimal non-square Inkling 2 HF text config covering prelude, 2-block core, and coda."""
  cfg = copy.deepcopy(inkling2_mini_dict)
  cfg.update(
      vocab_size=96,
      unpadded_vocab_size=88,
      hidden_size=64,
      num_hidden_layers=num_layers,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=16,
      swa_num_attention_heads=4,
      swa_num_key_value_heads=2,
      swa_head_dim=16,
      sliding_window_size=16,
      d_rel=8,
      rel_extent=16,
      log_scaling_n_floor=32,
      conv_kernel_size=4,
      moe_intermediate_size=32,
      n_routed_experts=num_experts,
      num_experts_per_tok=2,
      n_layers_per_attn_res_block=block_size,
      layer_types=["hybrid" if (i + 1) % block_size == 0 else "hybrid_sliding" for i in range(num_layers)],
      loop_layer_index_start=core_start,
      loop_layer_index_end=core_end,
      loop_num_passes=3,
      loop_gate_rank=16,
  )
  return cfg


def _maxtext_cli_overrides(hf_cfg: dict) -> dict:
  return {
      "model_name": "inkling2-mini",
      "override_model_config": True,
      "base_emb_dim": hf_cfg["hidden_size"],
      "base_num_query_heads": hf_cfg["num_attention_heads"],
      "base_num_kv_heads": hf_cfg["num_key_value_heads"],
      "head_dim": hf_cfg["head_dim"],
      "base_mlp_dim": hf_cfg["moe_intermediate_size"],
      "base_moe_mlp_dim": hf_cfg["moe_intermediate_size"],
      "base_num_decoder_layers": hf_cfg["num_hidden_layers"],
      "vocab_size": hf_cfg["vocab_size"],
      "unpadded_vocab_size": hf_cfg["unpadded_vocab_size"],
      "attn_res_block_size": hf_cfg["n_layers_per_attn_res_block"],
      "inkling2_core_start": hf_cfg["loop_layer_index_start"],
      "inkling2_core_end": hf_cfg["loop_layer_index_end"],
      "inkling2_num_passes": hf_cfg["loop_num_passes"],
      "inkling2_message_gate_rank": hf_cfg["loop_gate_rank"],
      "inkling2_d_rel": hf_cfg["d_rel"],
      "inkling2_rel_extent": hf_cfg["rel_extent"],
      "sliding_window_size": hf_cfg["sliding_window_size"],
      "inkling2_log_scaling_n_floor": float(hf_cfg["log_scaling_n_floor"]),
      "short_conv_kernel_size": hf_cfg["conv_kernel_size"],
      "num_experts": hf_cfg["n_routed_experts"],
      "num_experts_per_tok": hf_cfg["num_experts_per_tok"],
      "max_target_length": 16,
      "per_device_batch_size": 1,
      "megablox": False,
      "hardware": "cpu",
      "skip_jax_distributed_system": True,
  }


def _synthetic_maxtext_config(hf_cfg: dict, *, scan_layers=False, param_scan_axis=1, weight_dtype="float32"):
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path()],
      **_maxtext_cli_overrides(hf_cfg),
      dtype="float32",
      weight_dtype=weight_dtype,
      matmul_precision="highest",
      packing=False,
      enable_checkpointing=False,
      scan_layers=scan_layers,
      param_scan_axis=param_scan_axis,
  )


def _flatten_hf_primary_keys(hf_value) -> list[str]:
  if isinstance(hf_value, list):
    return [k for item in hf_value for k in _flatten_hf_primary_keys(item)]
  if isinstance(hf_value, tuple):
    return [str(k) for k in hf_value if not isinstance(k, OptionalHFKey)]
  return [str(hf_value)]


def _make_synthetic_hf_state(hf_cfg: dict, *, quantized: bool = False, seed: int = 0) -> dict[str, np.ndarray]:
  """Builds a synthetic `model.llm.*` state dict (with mixed NVFP4 + MXFP8 experts when `quantized`)."""
  rng = np.random.default_rng(seed)
  shapes = HF_SHAPE["inkling2-mini"](hf_cfg)
  nvfp4_cutoff = max(1, hf_cfg["num_hidden_layers"] - hf_cfg["n_layers_per_attn_res_block"])
  state = {}
  for key, shape in shapes.items():
    if isinstance(key, tuple):
      continue
    shape_t = tuple(shape)
    if quantized and key.endswith((".w13_weight", ".w2_weight")):
      e, rows, cols = shape_t[0], shape_t[1], shape_t[2]
      if int(key.split(".")[3]) < nvfp4_cutoff:
        state[key] = rng.integers(0, 256, size=(e, rows, cols // 2), dtype=np.uint8)
        state[f"{key}_scale"] = rng.uniform(0.25, 2.0, size=(e, rows, cols // 16)).astype(ml_dtypes.float8_e4m3fn)
        state[f"{key}_amax"] = rng.uniform(0.5, 4.0, size=(e,)).astype(np.float32)
        state[f"{key}_outer_scale_denominator"] = np.array([2688.0], dtype=np.float32)
      else:
        state[key] = rng.uniform(-2.0, 2.0, size=(e, rows, cols)).astype(ml_dtypes.float8_e4m3fn)
        state[f"{key}_scale"] = rng.integers(123, 131, size=(e, rows, cols // 32), dtype=np.uint8)
    else:
      state[key] = (rng.standard_normal(shape_t) * 0.1).astype(np.float32)
  return state


def _convert_hf_state_in_memory(hf_state, hf_cfg, mt_cfg, abstract_dict, *, save_dtype="float32", lazy=False):
  """Runs `to_maxtext`'s per-parameter loading and hook pipeline in memory."""
  param_map = PARAM_MAPPING["inkling2-mini"](hf_cfg, mt_cfg, mt_cfg.scan_layers)
  hook_map = HOOK_FNS["inkling2-mini"](hf_cfg, mt_cfg, mt_cfg.scan_layers, saving_to_hf=False)
  filtered_keys = conversion_utils.validate_and_filter_param_map_keys(param_map.keys(), set(abstract_dict.keys()))

  def _getter(key, dtype=None):
    if key is None:
      return None
    str_key = str(key)
    if str_key not in hf_state:
      if isinstance(key, OptionalHFKey):
        return None
      raise ValueError(f"Missing HF key: {key}")
    return to_maxtext._convert_tensor_to_numpy(hf_state[str_key], dtype or save_dtype)  # pylint: disable=protected-access

  final_weights = [None] * len(abstract_dict)
  for mt_key in filtered_keys:
    hf_keys = param_map[mt_key]
    hook_fn = hook_map.get(mt_key)
    idx_or_indices, shape_or_shapes = to_maxtext._get_maxtext_indices_and_shapes(  # pylint: disable=protected-access
        mt_key, abstract_dict
    )
    param_dtype = checkpoint_dtype_utils.param_save_dtype(mt_key, save_dtype, "inkling2-mini")
    if to_maxtext._needs_raw_hf_tensors(hf_keys):  # pylint: disable=protected-access
      getter = partial(_getter, dtype="raw")
      target_np_dtype = to_maxtext._target_numpy_dtype(param_dtype)  # pylint: disable=protected-access

      def _cast_hook(weight, target_shape, _hook=hook_fn, _dtype=target_np_dtype):
        out = to_maxtext.apply_hook_fns(weight, target_shape, _hook)
        return out.astype(_dtype) if getattr(out, "dtype", None) != _dtype else out

      eff_hook = _cast_hook
    else:
      getter = _getter if param_dtype == save_dtype else partial(_getter, dtype=param_dtype)
      eff_hook = hook_fn

    load_fn = to_maxtext._get_hf_loading_function(  # pylint: disable=protected-access
        hf_keys, getter, eff_hook, shape_or_shapes, mt_cfg, mt_key
    )
    to_maxtext._get_maxtext_weight(  # pylint: disable=protected-access
        load_fn, idx_or_indices, shape_or_shapes, mt_key, final_weights, param_dtype, lazy
    )

  idx_to_key = {idx: k for k, (idx, _) in abstract_dict.items()}
  return {idx_to_key[i]: np.array(w) for i, w in enumerate(final_weights)}


def _export_mt_state_in_memory(mt_state, hf_cfg, mt_cfg) -> dict[str, np.ndarray]:
  """Runs `to_huggingface`'s `process_maxtext_param` export pipeline in memory."""
  mappings = to_huggingface._get_model_mappings(  # pylint: disable=protected-access
      "inkling2-mini", mt_cfg.scan_layers, hf_cfg, mt_cfg
  )
  filtered = conversion_utils.validate_and_filter_param_map_keys(mappings["param_mapping"], set(mt_state.keys()))
  exported = {}
  for key in filtered:
    weight = [jnp.asarray(mt_state[sub]) for sub in key] if isinstance(key, tuple) else jnp.asarray(mt_state[key])
    for hf_k, hf_v in conversion_utils.process_maxtext_param(
        key, weight, mappings["param_mapping"], mappings["hook_fn_mapping"], mappings["shape_mapping"], mt_cfg
    ):
      exported[hf_k] = hf_v
  return exported


class Inkling2CheckpointConversionTest(parameterized.TestCase):
  """Torch-free tests for Inkling 2 Mini checkpoint mappings, quantization hooks, and Orbax round-trips."""

  def test_registrations_and_full_model_shape_schema(self):
    for registry in (
        HF_MODEL_CONFIGS,
        HF_SHAPE,
        PARAM_MAPPING,
        HOOK_FNS,
        checkpoint_dtype_utils.FULL_PRECISION_SUFFIXES_BY_MODEL,
    ):
      self.assertIn("inkling2-mini", registry)

    shape_fn = HF_SHAPE["inkling2-mini"]
    shapes = shape_fn(HF_MODEL_CONFIGS["inkling2-mini"])
    self.assertEqual(shapes, shape_fn(inkling2_mini_dict))
    self.assertEqual(shapes, shape_fn({"text_config": inkling2_mini_dict}))
    self.assertLen([k for k in shapes if isinstance(k, str)], 694)
    self.assertEqual(shapes["model.llm.attn_res.attn_queries.0"], [2304])
    self.assertEqual(shapes["model.llm.attn_res.attn_queries.4"], [3, 2304])
    self.assertNotIn("model.llm.attn_res.attn_queries.23", shapes)
    self.assertEqual(shapes["model.llm.middle_cycle_cross_pass_queries"], [24, 2304])

  def test_nvfp4_mxfp8_dequant_and_w13_deinterleave_exact(self):
    rng = np.random.default_rng(42)
    # Non-multiple of 8 experts exercises partial tail chunking.
    num_experts, rows, cols = 11, 12, 64

    codes = rng.integers(0, 256, size=(num_experts, rows, cols // 2), dtype=np.uint8)
    codes[0, 0, :16] = np.arange(16, dtype=np.uint8)
    codes[0, 1, :16] = (np.arange(16, dtype=np.uint8) << 4) | np.arange(15, -1, -1, dtype=np.uint8)
    scale_fp8 = rng.uniform(0.125, 4.0, size=(num_experts, rows, cols // 16)).astype(ml_dtypes.float8_e4m3fn)
    amax = rng.uniform(0.5, 5.0, size=(num_experts,)).astype(np.float32)
    denom = np.array([2688.0], dtype=np.float32)

    got_nvfp4 = _dequantize_inkling2_experts(codes, scale_fp8, amax, denom)
    ref_vals = np.stack([_E2M1_REF[codes & 0xF], _E2M1_REF[codes >> 4]], axis=-1).reshape(
        num_experts, rows, cols // 16, 16
    )
    ref_nvfp4 = (ref_vals * scale_fp8.astype(np.float32)[..., None] * (amax / denom)[:, None, None, None]).reshape(
        num_experts, rows, cols
    )
    np.testing.assert_array_equal(got_nvfp4, ref_nvfp4)

    w_fp8 = rng.uniform(-3.0, 3.0, size=(num_experts, rows, cols)).astype(ml_dtypes.float8_e4m3fn)
    scale_u8 = rng.integers(120, 135, size=(num_experts, rows, cols // 32), dtype=np.uint8)
    got_mxfp8 = _dequantize_inkling2_experts(w_fp8, scale_u8, None, None)
    ref_mxfp8 = (
        w_fp8.astype(np.float32).reshape(num_experts, rows, cols // 32, 32)
        * np.exp2(scale_u8.astype(np.float32) - 127.0)[..., None]
    ).reshape(num_experts, rows, cols)
    np.testing.assert_array_equal(got_mxfp8, ref_mxfp8)

    w_bf16 = rng.standard_normal((num_experts, rows, cols)).astype(ml_dtypes.bfloat16)
    got_raw = _dequantize_inkling2_experts(w_bf16, None, None, None)
    self.assertEqual(got_raw.dtype, ml_dtypes.bfloat16)
    np.testing.assert_array_equal(got_raw, w_bf16)

    hf_cfg = _synthetic_hf_config(num_layers=6, block_size=2, core_start=2, core_end=4, num_experts=num_experts)
    hooks_to_mt = HOOK_FNS["inkling2-mini"](hf_cfg, None, scan_layers=False, saving_to_hf=False)
    hooks_to_hf = HOOK_FNS["inkling2-mini"](hf_cfg, None, scan_layers=False, saving_to_hf=True)
    w13_key = ("params-decoder-layers_0-moe_block-wi_0", "params-decoder-layers_0-moe_block-wi_1")
    stacked = hooks_to_mt[w13_key]((codes, scale_fp8, amax, denom), None)
    wi_0, wi_1 = stacked[..., 0], stacked[..., 1]
    np.testing.assert_array_equal(wi_0, ref_nvfp4[:, 0::2, :].transpose(0, 2, 1))
    np.testing.assert_array_equal(wi_1, ref_nvfp4[:, 1::2, :].transpose(0, 2, 1))
    self.assertFalse(np.array_equal(wi_0, ref_nvfp4[:, : rows // 2, :].transpose(0, 2, 1)))
    (reconstructed,) = hooks_to_hf[w13_key]([wi_0, wi_1], None)
    np.testing.assert_array_equal(reconstructed, ref_nvfp4)

  @parameterized.named_parameters(
      ("unscanned", False, 1),
      ("scanned_axis1", True, 1),
      ("scanned_axis0", True, 0),
  )
  def test_key_bijection_roundtrip_and_scanned_restack(self, scan_layers, param_scan_axis):
    hf_cfg = _synthetic_hf_config()
    mt_cfg = _synthetic_maxtext_config(hf_cfg, scan_layers=scan_layers, param_scan_axis=param_scan_axis)
    abstract_dict, _ = to_maxtext.get_maxtext_model_info(mt_cfg)
    param_map = PARAM_MAPPING["inkling2-mini"](hf_cfg, mt_cfg, scan_layers=scan_layers)
    hooks_to_mt = HOOK_FNS["inkling2-mini"](hf_cfg, mt_cfg, scan_layers=scan_layers, saving_to_hf=False)
    hooks_to_hf = HOOK_FNS["inkling2-mini"](hf_cfg, mt_cfg, scan_layers=scan_layers, saving_to_hf=True)

    mapped_flat = [sub for k in param_map for sub in (k if isinstance(k, tuple) else (k,))]
    self.assertEqual(len(mapped_flat), len(set(mapped_flat)))
    self.assertEqual(set(abstract_dict), set(mapped_flat))
    self.assertEqual(sorted(set(hooks_to_mt) - set(param_map)), [])
    self.assertEqual(sorted(set(hooks_to_hf) - set(param_map)), [])

    primary_hf = [k for v in param_map.values() for k in _flatten_hf_primary_keys(v)]
    expected_hf = {k for k in HF_SHAPE["inkling2-mini"](hf_cfg) if isinstance(k, str)}
    self.assertEqual(len(primary_hf), len(set(primary_hf)))
    self.assertEqual(set(primary_hf), expected_hf)

    quant_hf = _make_synthetic_hf_state(hf_cfg, quantized=True, seed=7)
    mt_eager = _convert_hf_state_in_memory(quant_hf, hf_cfg, mt_cfg, abstract_dict, lazy=False)
    mt_lazy = _convert_hf_state_in_memory(quant_hf, hf_cfg, mt_cfg, abstract_dict, lazy=True)
    for k, (_, expected_shape) in abstract_dict.items():
      self.assertEqual(mt_eager[k].shape, expected_shape, k)
      np.testing.assert_array_equal(mt_eager[k], mt_lazy[k], err_msg=k)

    exported_hf = _export_mt_state_in_memory(mt_eager, hf_cfg, mt_cfg)
    self.assertEqual(set(exported_hf), expected_hf)
    mt_rt = _convert_hf_state_in_memory(exported_hf, hf_cfg, mt_cfg, abstract_dict, lazy=True)
    for k in abstract_dict:
      np.testing.assert_array_equal(mt_rt[k], mt_eager[k], err_msg=k)

    if scan_layers:
      mt_u_cfg = _synthetic_maxtext_config(hf_cfg, scan_layers=False, param_scan_axis=param_scan_axis)
      abs_u, _ = to_maxtext.get_maxtext_model_info(mt_u_cfg)
      unscanned = _convert_hf_state_in_memory(quant_hf, hf_cfg, mt_u_cfg, abs_u, lazy=False)
      checked = set()
      for key, val in mt_lazy.items():
        if "-scanned_blocks-sub_layer_" not in key:
          np.testing.assert_array_equal(val, unscanned[key], err_msg=key)
          checked.add(key)
          continue
        prefix, rest = key.split("-scanned_blocks-sub_layer_", 1)
        sub_str, suffix = rest.split("-", 1)
        axis = single_stack_axis(key, mt_cfg, val.shape)
        for b in range(2):
          ref_key = f"{prefix}-layers_{2 + b * 2 + int(sub_str)}-{suffix}"
          np.testing.assert_array_equal(np.take(val, b, axis=axis), unscanned[ref_key], err_msg=f"{key}[{b}]")
          checked.add(ref_key)
      self.assertEqual(checked, set(unscanned))

  @parameterized.named_parameters(("unscanned", False), ("scanned", True))
  def test_strict_fp32_preservation_matches_bfloat16_model(self, scan_layers):
    """Under `save_dtype='bfloat16'`, every converted leaf dtype must match the live BF16 abstract model."""
    hf_cfg = _synthetic_hf_config()
    mt_cfg = _synthetic_maxtext_config(hf_cfg, scan_layers=scan_layers, weight_dtype="bfloat16")
    mesh = maxtext_utils.get_mesh_from_config(mt_cfg)
    _, abs_model = model_creation_utils.create_nnx_abstract_model(mt_cfg, mesh=mesh)
    model_dtypes = {}
    for path, var in nnx.to_flat_state(nnx.state(abs_model)):
      key = checkpoint_dtype_utils.format_nnx_path_as_param_key(path, var)
      if key.startswith(("params-", "MoEBiasVar-")):
        model_dtypes[key] = np.dtype(var.get_value().dtype)

    abstract_dict, _ = to_maxtext.get_maxtext_model_info(mt_cfg)
    converted = _convert_hf_state_in_memory(
        _make_synthetic_hf_state(hf_cfg, quantized=True, seed=13),
        hf_cfg,
        mt_cfg,
        abstract_dict,
        save_dtype="bfloat16",
        lazy=True,
    )
    self.assertEqual(set(converted), set(model_dtypes))
    fp32_count = 0
    for key, arr in converted.items():
      self.assertEqual(arr.dtype, model_dtypes[key], f"Converted dtype mismatch vs abstract model on {key}")
      fp32_count += int(arr.dtype == np.float32)
    self.assertGreater(fp32_count, 0)

  def test_end_to_end_to_maxtext_and_orbax_restore(self):
    """Torch-free synthetic safetensors -> `to_maxtext.main` -> Orbax restore round-trip."""
    hf_cfg = _synthetic_hf_config(num_layers=6, block_size=2, core_start=2, core_end=4)
    hf_state = _make_synthetic_hf_state(hf_cfg, quantized=False, seed=29)
    with tempfile.TemporaryDirectory() as tmpdir:
      hf_dir = os.path.join(tmpdir, "hf")
      orbax_dir = os.path.join(tmpdir, "orbax")
      os.makedirs(hf_dir)
      with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(hf_cfg, f)
      safetensors_save_file(hf_state, os.path.join(hf_dir, "model.safetensors"))

      overrides = _maxtext_cli_overrides(hf_cfg)
      cli_args = [
          "to_maxtext.py",
          get_test_config_path(),
          *(f"{k}={v}" for k, v in overrides.items()),
          f"base_output_directory={orbax_dir}",
          "run_name=ink2_e2e",
          "scan_layers=True",
          "weight_dtype=bfloat16",
          "enable_checkpointing=True",
          "async_checkpointing=False",
      ]
      to_maxtext.main(
          args=cli_args,
          hf_model_path=hf_dir,
          lazy_load_tensors=False,
          eager_load_method="safetensors",
          save_dtype="bfloat16",
          simulated_cpu_devices_count=1,
      )

      items_dir = epath.Path(orbax_dir) / "0" / "items"
      self.assertTrue(items_dir.is_dir())
      mt_cfg = pyconfig.initialize(
          cli_args, load_parameters_path=str(items_dir), weight_dtype="bfloat16", enable_checkpointing=False
      )
      ckptr = ocp.Checkpointer(
          ocp.PyTreeCheckpointHandler(
              use_ocdbt=mt_cfg.checkpoint_storage_use_ocdbt, use_zarr3=mt_cfg.checkpoint_storage_use_zarr3
          )
      )
      meta_tree = ckptr.metadata(items_dir).item_metadata.tree["params"]
      self.assertIn("params", meta_tree)
      self.assertIn("MoEBiasVar", meta_tree)
      gate_meta = meta_tree["params"]["decoder"]["layers_0"]["moe_block"]["gate"]["kernel"]
      wi0_meta = meta_tree["params"]["decoder"]["scanned_blocks"]["sub_layer_0"]["moe_block"]["wi_0"]
      self.assertEqual(str(gate_meta.dtype), "float32")
      self.assertEqual(str(wi0_meta.dtype), "bfloat16")

  def test_to_huggingface_validate_or_update_architecture(self):
    base_kwargs = {
        "model_name": "inkling2-mini",
        "max_target_length": 16,
        "per_device_batch_size": 1,
        "enable_checkpointing": False,
        "hardware": "cpu",
        "skip_jax_distributed_system": True,
    }
    full_mt_cfg = pyconfig.initialize([sys.argv[0], get_test_config_path()], **base_kwargs)
    to_huggingface._validate_or_update_architecture(  # pylint: disable=protected-access
        copy.deepcopy(HF_MODEL_CONFIGS["inkling2-mini"]), full_mt_cfg, override=False
    )

    small_mt_cfg = _synthetic_maxtext_config(_synthetic_hf_config())
    hf_override = copy.deepcopy(HF_MODEL_CONFIGS["inkling2-mini"])
    with self.assertRaisesRegex(ValueError, "mismatch|Configuration"):
      to_huggingface._validate_or_update_architecture(  # pylint: disable=protected-access
          hf_override, small_mt_cfg, override=False
      )
    to_huggingface._validate_or_update_architecture(  # pylint: disable=protected-access
        hf_override, small_mt_cfg, override=True
    )
    self.assertEqual(hf_override.num_hidden_layers, 8)
    self.assertEqual(hf_override.loop_layer_index_end, 6)
    self.assertEqual(hf_override.layer_types, ["hybrid_sliding", "hybrid"] * 4)

    uncapped_cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()], override_model_config=True, final_logits_soft_cap=0.0, **base_kwargs
    )
    with self.assertRaisesRegex(ValueError, "final_logit_softcapping"):
      to_huggingface._validate_or_update_architecture(  # pylint: disable=protected-access
          copy.deepcopy(HF_MODEL_CONFIGS["inkling2-mini"]), uncapped_cfg, override=True
      )

  def test_convert_tensor_to_numpy_and_eager_backend_guard(self):
    for arr in (np.array([0, 100000], dtype=np.int32), np.arange(8, dtype=np.uint8), np.array([True, False])):
      out = to_maxtext._convert_tensor_to_numpy(arr, "bfloat16")  # pylint: disable=protected-access
      self.assertEqual(out.dtype, arr.dtype)
      np.testing.assert_array_equal(out, arr)
    for arr in (
        np.array([1.25, -2.5], dtype=np.float32),
        np.array([0.5, -1.5], dtype=ml_dtypes.float8_e4m3fn),
        np.array([1.25, -2.5], dtype=ml_dtypes.bfloat16),
    ):
      out = to_maxtext._convert_tensor_to_numpy(arr, "bfloat16")  # pylint: disable=protected-access
      self.assertEqual(out.dtype, ml_dtypes.bfloat16)
      np.testing.assert_array_equal(out, arr.astype(np.float32).astype(ml_dtypes.bfloat16))

    with self.assertRaisesRegex(ValueError, "eager_load_method='safetensors'"):
      to_maxtext.main(
          args=[
              "to_maxtext.py",
              get_test_config_path(),
              "model_name=inkling2-mini",
              "hardware=cpu",
              "skip_jax_distributed_system=True",
              "max_target_length=16",
              "per_device_batch_size=1",
          ],
          lazy_load_tensors=False,
          eager_load_method="transformers",
          hf_model_path="/nonexistent",
      )


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for torch tensor and LazyHFLoader tests")
class Inkling2TorchConversionTest(parameterized.TestCase):
  """PyTorch raw-dtype pass-through and `LazyHFLoader` `OptionalHFKey` tests."""

  def test_convert_tensor_to_numpy_raw_passthrough(self):
    raw_u8 = to_maxtext._convert_tensor_to_numpy(  # pylint: disable=protected-access
        torch.arange(256, dtype=torch.uint8), "raw"
    )
    self.assertEqual(raw_u8.dtype, np.uint8)
    np.testing.assert_array_equal(raw_u8, np.arange(256, dtype=np.uint8))

    fp8_t = torch.tensor([0.5, -1.5, 4.0, 240.0], dtype=torch.float8_e4m3fn)
    raw_fp8 = to_maxtext._convert_tensor_to_numpy(fp8_t, "raw")  # pylint: disable=protected-access
    self.assertEqual(raw_fp8.dtype, ml_dtypes.float8_e4m3fn)
    np.testing.assert_array_equal(raw_fp8.astype(np.float32), fp8_t.float().numpy())

    bf16_t = torch.tensor([1.0 + 2**-7, -3.25], dtype=torch.bfloat16)
    raw_bf16 = to_maxtext._convert_tensor_to_numpy(bf16_t, "raw")  # pylint: disable=protected-access
    self.assertEqual(raw_bf16.dtype, ml_dtypes.bfloat16)
    np.testing.assert_array_equal(raw_bf16.astype(np.float32), bf16_t.float().numpy())

  @parameterized.named_parameters(("single_file", False), ("indexed", True))
  def test_lazy_hf_loader_optional_keys(self, indexed):
    with tempfile.TemporaryDirectory() as tmpdir:
      tensors = {
          "model.llm.embed.weight": np.arange(16, dtype=np.float32).reshape(4, 4),
          "model.llm.layers.0.mlp.experts.w2_weight": np.arange(256, dtype=np.uint8).reshape(2, 8, 16),
      }
      safetensors_save_file(tensors, os.path.join(tmpdir, "model.safetensors"))
      if indexed:
        with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
          json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, f)

      loader = to_maxtext.LazyHFLoader(tmpdir, token=None, save_dtype="bfloat16")
      got_u8 = loader.get_tensor("model.llm.layers.0.mlp.experts.w2_weight", dtype="raw")
      self.assertEqual(got_u8.dtype, np.uint8)
      np.testing.assert_array_equal(got_u8, tensors["model.llm.layers.0.mlp.experts.w2_weight"])
      self.assertIsNone(loader.get_tensor(OptionalHFKey("model.llm.layers.0.mlp.experts.w2_weight_scale"), dtype="raw"))
      with self.assertRaisesRegex(ValueError, "does_not_exist"):
        loader.get_tensor("model.llm.does_not_exist")


if __name__ == "__main__":
  unittest.main()
