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

"""Pure-JAX/NumPy checkpoint conversion tests for MaxText Flint (`flint-40b`, `flint-v1.1`).

Runs on every PR `cpu-unit` job without requiring `torch` or `transformers.models.flint`.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from unittest import mock

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import flax.traverse_util
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file as save_safetensors_np
import transformers

from maxtext.checkpoint_conversion import to_huggingface
from maxtext.checkpoint_conversion.utils import (
    hf_model_configs,
    hf_shape,
    load_dynamic,
    param_mapping,
    utils as ckpt_utils,
)
from maxtext.configs import pyconfig
from maxtext.models import flint_layout
from maxtext.utils import maxtext_utils, model_creation_utils
from maxtext.utils.globals import HF_IDS, MAXTEXT_CONFIGS_DIR

BASE_CONFIG = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")

# 6-layer layout with first_num_dense=1, cycle=2 gives scan_layout=(1, 2, 5):
# num_blocks=2 != num_experts=4 (so axis=0 vs axis=1 cannot be transposed silently) plus an unrolled tail.
EMB, Q_HEADS, KV_HEADS, HEAD_DIM = 32, 4, 2, 8
MLP_DIM, MOE_MLP_DIM, EXPERTS, TOPK, SHARED_EXPERTS = 48, 16, 4, 2, 2
SWA_WINDOW, VOCAB = 3, 64


def _make_config(**kwargs):
  """Builds a small MaxText `flint-v1.1` config for fast checkpoint conversion tests."""
  overrides = {
      "model_name": "flint-v1.1",
      "override_model_config": True,
      "base_emb_dim": EMB,
      "base_num_query_heads": Q_HEADS,
      "base_num_kv_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "base_mlp_dim": MLP_DIM,
      "base_moe_mlp_dim": MOE_MLP_DIM,
      "num_experts": EXPERTS,
      "num_experts_per_tok": TOPK,
      "shared_experts": SHARED_EXPERTS,
      "first_num_dense_layers": 1,
      "inhomogeneous_layer_cycle_interval": 2,
      "sliding_window_size": SWA_WINDOW,
      "vocab_size": VOCAB,
      "base_num_decoder_layers": 6,
      "per_device_batch_size": 1,
      "max_target_length": 16,
      "max_position_embeddings": 64,
      "scan_layers": False,
      "attention": "dot_product",
      "sparse_matmul": False,
      "megablox": False,
      "use_tokamax_gmm": False,
      "use_tokamax_splash": False,
      "remat_policy": "none",
      "capacity_factor": -1,
      "load_balance_loss_weight": 0.0,
      "matmul_precision": "highest",
      "dtype": "float32",
      "weight_dtype": "float32",
      "float32_logits": True,
      "float32_qk_product": True,
      "float32_gate_logits": True,
      "logits_dot_in_fp32": True,
      "dropout_rate": 0.0,
      "skip_jax_distributed_system": True,
      "hardware": "cpu",
  }
  overrides.update(kwargs)
  return pyconfig.initialize(["", BASE_CONFIG], **overrides)


def _tiny_hf_cfg(num_layers: int = 6, first_dense: int = 1, num_experts: int = EXPERTS) -> dict:
  return {
      "hidden_size": EMB,
      "vocab_size": VOCAB,
      "num_hidden_layers": num_layers,
      "num_attention_heads": Q_HEADS,
      "num_key_value_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "intermediate_size": MLP_DIM,
      "moe_intermediate_size": MOE_MLP_DIM,
      "shared_expert_intermediate_size": SHARED_EXPERTS * MOE_MLP_DIM,
      "num_experts": num_experts,
      "mlp_only_layers": list(range(min(num_layers, first_dense))),
  }


def _collect_hf_keys(node) -> list[str]:
  if isinstance(node, list):
    out = []
    for item in node:
      out.extend(_collect_hf_keys(item))
    return out
  return [node]


def _synthesize_hf_weights(shape_map: dict[str, list[int]], seed: int = 60, *, bf16_non_sinks: bool = False):
  """Generates deterministic synthetic HF weights from `FLINT_HF_WEIGHTS_TO_SHAPE` without `torch`."""
  rng = np.random.RandomState(seed)
  weights = {}
  for key, shape in shape_map.items():
    if key.endswith("norm.weight"):
      arr = (1.0 + 0.08 * rng.randn(*shape)).astype(np.float32)
    elif key.endswith("softmax_offset"):
      arr = (0.5 * rng.randn(*shape)).astype(np.float32)
    else:
      arr = (0.08 * rng.randn(*shape)).astype(np.float32)
    if bf16_non_sinks and not key.endswith("softmax_offset"):
      arr = arr.astype(ml_dtypes.bfloat16)
    weights[key] = arr
  return weights


def _make_jit_forward(model, cfg, mesh):
  """Returns `(run, params, rest)` for stateless `enable_dropout=False` calls without mutating `model`."""
  view = nnx.merge(*nnx.split(model), copy=True)
  nnx.pop(view, nnx.RngState, nnx.RngCount)
  graphdef, params, rest = nnx.split(view, nnx.Param, ...)

  @jax.jit
  def _run(p, r, kw):
    return nnx.merge(graphdef, p, r, copy=True)(**kw, enable_dropout=False)

  def run(p=params, r=rest, /, **call_kwargs):
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return _run(p, r, call_kwargs)

  return run, params, rest


def _materialize_from_loaded_params(abstract_model, loaded_params_dict):
  """Populates an abstract NNX model directly from `load_safetensors_dynamic_state` output."""
  nnx.pop(abstract_model, nnx.RngState, nnx.RngCount)
  graphdef, abs_params, abs_rest = nnx.split(abstract_model, nnx.Param, ...)
  flat_loaded = flax.traverse_util.flatten_dict(loaded_params_dict)
  params_flat = [(path, var.replace(flat_loaded[tuple(map(str, path))])) for path, var in nnx.to_flat_state(abs_params)]
  rest_flat = []
  for path, var in nnx.to_flat_state(abs_rest):
    spec = var.get_value()
    arr = jnp.zeros(spec.shape, dtype=spec.dtype)
    if getattr(spec, "sharding", None) is not None:
      arr = jax.device_put(arr, spec.sharding)
    rest_flat.append((path, var.replace(arr)))
  return nnx.merge(graphdef, nnx.from_flat_state(params_flat), nnx.from_flat_state(rest_flat))


class FlintCheckpointRegistryAndConfigTest(unittest.TestCase):
  """Tests `HF_IDS`, registry aliases, 49L key coverage, `C16` overrides, `C17` layout/axis, and `C19` config."""

  def test_hf_ids_alias_registries_and_49layer_coverage(self):
    self.assertEqual(HF_IDS["flint-40b"], "RecursiveSI/flint")
    self.assertEqual(HF_IDS["flint-v1.1"], "RecursiveSI/flint-v1.1")
    for registry in (
        hf_model_configs.HF_MODEL_CONFIGS,
        hf_shape.HF_SHAPE,
        param_mapping.PARAM_MAPPING,
        param_mapping.HOOK_FNS,
    ):
      self.assertIs(registry["flint-40b"], registry["flint-v1.1"])

    cfg49 = pyconfig.initialize(
        ["", BASE_CONFIG], model_name="flint-v1.1", skip_jax_distributed_system=True, hardware="cpu"
    )
    expected_full = tuple(i for i in range(49) if flint_layout.is_full_attention_layer(i, cfg49))
    self.assertEqual(hf_model_configs._FLINT_FULL_ATTN_LAYERS, expected_full)  # pylint: disable=protected-access
    self.assertEqual(hf_model_configs.flint_v1_1_dict["no_rope_layer_indices"], list(expected_full))
    self.assertEqual(
        hf_model_configs.flint_v1_1_dict["layer_types"],
        ["full_attention" if i in expected_full else "sliding_attention" for i in range(49)],
    )

    hf_cfg = hf_model_configs.HF_MODEL_CONFIGS["flint-v1.1"].to_dict()
    self.assertEqual(hf_cfg["model_type"], "flint")
    shapes = hf_shape.HF_SHAPE["flint-v1.1"](hf_cfg)
    # 3 global + 2 * 12 dense + 47 * (9 attn/norm + 1 gate + 3 shared + 256 * 3 experts) = 36,734 tensors.
    self.assertEqual(len(shapes), 36734)
    for scan_layers in (False, True):
      pmap = param_mapping.PARAM_MAPPING["flint-v1.1"](hf_cfg, None, scan_layers=scan_layers)
      mapped_keys = [k for v in pmap.values() for k in _collect_hf_keys(v)]
      self.assertEqual(len(mapped_keys), 36734, f"scan_layers={scan_layers}")
      self.assertEqual(set(mapped_keys), set(shapes.keys()), f"scan_layers={scan_layers}")

  def test_flint_hf_config_and_fallback_use_cache(self):
    raw_dict = hf_model_configs.flint_v1_1_dict
    active = hf_model_configs.HF_MODEL_CONFIGS["flint-v1.1"]
    self.assertEqual(active.model_type, "flint")
    self.assertTrue(getattr(active, "use_cache", False))
    parsed = json.loads(active.to_json_string())
    self.assertEqual(parsed["model_type"], "flint")
    self.assertTrue(parsed["use_cache"])
    for extra_key in ("no_rope_layer_indices", "router_score_function", "softmax_type", "use_sliding_window"):
      self.assertEqual(parsed[extra_key], raw_dict[extra_key])

    if hasattr(transformers, "FlintConfig"):
      native = transformers.FlintConfig(**raw_dict)  # pytype: disable=module-attr
      self.assertIsInstance(active, transformers.FlintConfig)  # pytype: disable=module-attr
      self.assertTrue(native.use_cache)
      self.assertIsNotNone(getattr(native, "rope_parameters", None))

    # Exercise the FlintV11Config fallback path explicitly regardless of installed transformers version.
    fallback = hf_model_configs.FlintV11Config(**raw_dict)
    fb_json = json.loads(fallback.to_json_string())
    self.assertEqual(fallback.model_type, "flint")
    self.assertTrue(fallback.use_cache)
    self.assertEqual(fb_json["model_type"], "flint")
    self.assertTrue(fb_json["use_cache"])
    for extra_key in ("no_rope_layer_indices", "router_score_function", "softmax_type", "use_sliding_window"):
      self.assertEqual(fb_json[extra_key], raw_dict[extra_key])

    self.assertTrue(hf_model_configs.FlintV11Config().use_cache)
    fallback_false = hf_model_configs.FlintV11Config(**{**raw_dict, "use_cache": False})
    self.assertFalse(fallback_false.use_cache)
    self.assertFalse(json.loads(fallback_false.to_json_string())["use_cache"])
    self.assertTrue(hf_model_configs.FlintV11Config.from_dict(dict(raw_dict)).use_cache)
    self.assertFalse(hf_model_configs.FlintV11Config.from_dict({**raw_dict, "use_cache": False}).use_cache)

  def test_to_huggingface_validate_or_update_architecture(self):
    # pylint: disable=protected-access
    base_cfg = hf_model_configs.HF_MODEL_CONFIGS["flint-v1.1"]
    orig_snapshot = copy.deepcopy(base_cfg.to_dict())

    # override=False rejects derived-only mismatches even when core dimensions stay 49L.
    cfg_sw = pyconfig.initialize(
        ["", BASE_CONFIG],
        model_name="flint-v1.1",
        override_model_config=True,
        sliding_window_size=257,
        skip_jax_distributed_system=True,
        hardware="cpu",
    )
    with self.assertRaisesRegex(ValueError, "sliding_window"):
      to_huggingface._validate_or_update_architecture(copy.deepcopy(base_cfg), cfg_sw, override=False)

    cfg13 = pyconfig.initialize(
        ["", BASE_CONFIG],
        model_name="flint-v1.1",
        override_model_config=True,
        base_num_decoder_layers=13,
        first_num_dense_layers=1,
        base_moe_mlp_dim=64,
        shared_experts=1,
        sliding_window_size=129,
        skip_jax_distributed_system=True,
        hardware="cpu",
    )
    with self.assertRaisesRegex(ValueError, "layer_types"):
      to_huggingface._validate_or_update_architecture(copy.deepcopy(base_cfg), cfg13, override=False)

    overridden = copy.deepcopy(base_cfg)
    to_huggingface._validate_or_update_architecture(overridden, cfg13, override=True)
    self.assertEqual(overridden.num_hidden_layers, 13)
    self.assertEqual(len(overridden.layer_types), 13)
    self.assertEqual(overridden.layer_types[12], "full_attention")
    expected_full = [i for i in range(13) if flint_layout.is_full_attention_layer(i, cfg13)]
    self.assertEqual(overridden.no_rope_layer_indices, expected_full)
    self.assertEqual(overridden.mlp_only_layers, [0])
    self.assertEqual(overridden.shared_expert_intermediate_size, 64)
    self.assertEqual(overridden.sliding_window, 129)
    mappings13 = to_huggingface._get_model_mappings("flint-v1.1", False, overridden.to_dict(), cfg13)
    self.assertEqual(
        {k for v in mappings13["param_mapping"].values() for k in _collect_hf_keys(v)},
        set(mappings13["shape_mapping"].keys()),
    )

    # num_experts=1 makes all layers dense in both mlp_only_layers and shape_mapping.
    cfg_dense = _make_config(
        base_num_decoder_layers=4, num_experts=1, first_num_dense_layers=1, inhomogeneous_layer_cycle_interval=4
    )
    dense_hf = copy.deepcopy(base_cfg)
    to_huggingface._validate_or_update_architecture(dense_hf, cfg_dense, override=True)
    self.assertEqual(dense_hf.mlp_only_layers, [0, 1, 2, 3])
    dense_map = to_huggingface._get_model_mappings("flint-v1.1", False, dense_hf.to_dict(), cfg_dense)
    self.assertEqual(
        {k for v in dense_map["param_mapping"].values() for k in _collect_hf_keys(v)},
        set(dense_map["shape_mapping"].keys()),
    )
    self.assertFalse(any(".experts." in k for k in dense_map["shape_mapping"]))

    # to_huggingface.main with override_model_architecture=True deep-copies the shared singleton.
    class _StopAfterValidate(RuntimeError):
      pass

    seen = []
    orig_validate = to_huggingface._validate_or_update_architecture

    def _capture_validate(hf_obj, max_cfg, override):
      orig_validate(hf_obj, max_cfg, override)
      seen.append(hf_obj)
      raise _StopAfterValidate()

    with (
        mock.patch.object(to_huggingface, "verify_and_sync_scan_layers", side_effect=lambda c: c),
        mock.patch.object(to_huggingface, "load_orbax_checkpoint", return_value={}),
        mock.patch.object(to_huggingface, "_validate_or_update_architecture", side_effect=_capture_validate),
        self.assertRaises(_StopAfterValidate),
    ):
      to_huggingface.main(
          [
              "to_huggingface.py",
              BASE_CONFIG,
              "model_name=flint-v1.1",
              "override_model_config=True",
              "base_num_decoder_layers=13",
              "load_parameters_path=/tmp/unused_flint_ckpt",
              "skip_jax_distributed_system=True",
              "hardware=cpu",
              "--override_model_architecture=True",
          ]
      )
    self.assertEqual(len(seen), 1)
    self.assertIsNot(seen[0], base_cfg)
    self.assertEqual(seen[0].num_hidden_layers, 13)
    self.assertEqual(base_cfg.to_dict(), orig_snapshot)
    # pylint: enable=protected-access

  def test_flint_layout_dims_and_param_scan_axis_contracts(self):
    dims = param_mapping._flint_layout_dims  # pylint: disable=protected-access
    self.assertEqual(dims({"num_hidden_layers": 13, "num_experts": 4, "mlp_only_layers": None}, None), (13, 4, 2, 4))
    self.assertEqual(dims({"num_hidden_layers": 13, "num_experts": 4, "mlp_only_layers": []}, None), (13, 4, 0, 4))
    self.assertEqual(
        dims(
            {"num_hidden_layers": 13, "num_experts": 4},
            {
                "num_decoder_layers": 0,
                "num_experts": 0,
                "first_num_dense_layers": 0,
                "inhomogeneous_layer_cycle_interval": 0,
            },
        ),
        (0, 0, 0, 0),
    )

    hf_13 = _tiny_hf_cfg(num_layers=13, first_dense=2, num_experts=4)
    wi0_key = "params-decoder-scanned_blocks-layers_0-moe_block-MoeBlock_0-wi_0"
    map_ax0 = param_mapping.FLINT_MAXTEXT_TO_HF_PARAM_MAPPING(hf_13, {"param_scan_axis": 0}, scan_layers=True)
    self.assertEqual((len(map_ax0[wi0_key]), len(map_ax0[wi0_key][0])), (2, 4))
    for mt_cfg in ({"param_scan_axis": 1}, {"param_scan_axis": None}, None):
      map_ax1 = param_mapping.FLINT_MAXTEXT_TO_HF_PARAM_MAPPING(hf_13, mt_cfg, scan_layers=True)
      self.assertEqual((len(map_ax1[wi0_key]), len(map_ax1[wi0_key][0])), (4, 2))

    for bad_axis in (2, -1):
      with self.assertRaisesRegex(
          NotImplementedError, r"flint scanned checkpoint conversion supports param_scan_axis in \(0, 1\), got "
      ):
        param_mapping.FLINT_MAXTEXT_TO_HF_PARAM_MAPPING(hf_13, {"param_scan_axis": bad_axis}, scan_layers=True)

    # num_blocks == 0 (N=3 or cycle=0) does not emit scanned_blocks and allows any param_scan_axis.
    map_n3 = param_mapping.FLINT_MAXTEXT_TO_HF_PARAM_MAPPING(
        _tiny_hf_cfg(num_layers=3, first_dense=2), {"param_scan_axis": 2}, scan_layers=True
    )
    self.assertFalse(any("scanned_blocks" in k for k in map_n3))
    map_c0 = param_mapping.FLINT_MAXTEXT_TO_HF_PARAM_MAPPING(
        _tiny_hf_cfg(num_layers=6, first_dense=2),
        {"inhomogeneous_layer_cycle_interval": 0, "param_scan_axis": 2},
        scan_layers=True,
    )
    self.assertFalse(any("scanned_blocks" in k for k in map_c0))
    self.assertIn("params-decoder-layers_5-moe_block-MoeBlock_0-wi_0", map_c0)


class FlintSafetensorsRoundtripTest(unittest.TestCase):
  """Tests streaming vs non-streaming safetensors loading, `param_scan_axis=0/1`, and bf16 export."""

  def _roundtrip_case(
      self,
      tmpdir: str,
      hf_weights: dict[str, np.ndarray],
      tiny_hf_cfg: dict,
      *,
      model_name: str = "flint-v1.1",
      scan_layers: bool = False,
      param_scan_axis: int = 1,
      weight_dtype: str = "float32",
      check_streaming_parity: bool = True,
      **cfg_extra,
  ):
    """Loads safetensors (optionally checking streaming vs non-streaming) and exports back."""
    cfg_st = _make_config(
        model_name=model_name,
        scan_layers=scan_layers,
        param_scan_axis=param_scan_axis,
        weight_dtype=weight_dtype,
        safetensors_dynamic_streaming=True,
        **cfg_extra,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg_st)
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(cfg_st, mesh=mesh)
    abstract_params = nnx.state(abstract_model, nnx.Param)
    _, stream_out = load_dynamic.load_safetensors_dynamic_state(tmpdir, abstract_params, cfg_st)
    flat_st = flax.traverse_util.flatten_dict(stream_out["params"], sep="-")

    if check_streaming_parity:
      cfg_ns = cfg_st.replace(safetensors_dynamic_streaming=False)
      _, nonstream_out = load_dynamic.load_safetensors_dynamic_state(tmpdir, abstract_params, cfg_ns)
      flat_ns = flax.traverse_util.flatten_dict(nonstream_out["params"], sep="-")
      self.assertEqual(set(flat_ns), set(flat_st))
      for k, ns_val in flat_ns.items():
        np.testing.assert_array_equal(
            np.asarray(jax.device_get(flat_st[k])),
            np.asarray(jax.device_get(ns_val)),
            err_msg=f"Streaming diff at {k} (scan={scan_layers}, axis={param_scan_axis})",
        )

    mappings = to_huggingface._get_model_mappings(model_name, scan_layers, tiny_hf_cfg, cfg_st)  # pylint: disable=protected-access
    pmap, shape_map, hooks_to_hf = mappings["param_mapping"], mappings["shape_mapping"], mappings["hook_fn_mapping"]
    exported = {}
    for mt_key in pmap:
      flat_key = mt_key[len("params-") :] if mt_key.startswith("params-") else mt_key
      weight = jax.device_get(flat_st[flat_key])
      for hf_k, hf_arr in ckpt_utils.process_maxtext_param(mt_key, weight, pmap, hooks_to_hf, shape_map, cfg_st):
        exported[hf_k] = np.asarray(hf_arr)
    self.assertEqual(set(exported), set(hf_weights))
    return cfg_st, mesh, abstract_model, stream_out["params"], exported

  def test_safetensors_streaming_and_roundtrip_all_scan_axes(self):
    tiny_hf = _tiny_hf_cfg(num_layers=6, first_dense=1)
    hf_weights = _synthesize_hf_weights(hf_shape.FLINT_HF_WEIGHTS_TO_SHAPE(tiny_hf), seed=60)
    batch, seq = jax.device_count(), 4  # > SWA_WINDOW=3
    ids = jnp.asarray(np.random.RandomState(61).randint(0, VOCAB, (batch, seq)), jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None], (batch, seq))
    seg = jnp.ones((batch, seq), jnp.int32)

    ref_logits = None
    loaded_ax1_flat = None
    with tempfile.TemporaryDirectory() as tmpdir:
      save_safetensors_np(hf_weights, os.path.join(tmpdir, "model.safetensors"))
      # `flint-40b` shares identical registry entries and non-tokenizer YAML keys with `flint-v1.1` and
      # runs an end-to-end load+export roundtrip in `test_bfloat16_export_preserves_fp32_sinks_and_bf16_weights`.
      for scan_layers, axis in ((False, 1), (True, 1), (True, 0)):
        # `hf_streaming_load_test.py::test_matches_in_memory_transform` covers generic scanned/unscanned
        # streaming-vs-nonstreaming parity; check it once here on Flint's primary `(True, 1)` layout while
        # keeping bit-exact streaming load + export checks on all three layouts.
        cfg_st, mesh, abs_model, loaded_params, exported = self._roundtrip_case(
            tmpdir,
            hf_weights,
            tiny_hf,
            scan_layers=scan_layers,
            param_scan_axis=axis,
            check_streaming_parity=(scan_layers and axis == 1),
        )
        for hf_k, orig_arr in hf_weights.items():
          np.testing.assert_array_equal(exported[hf_k], orig_arr, err_msg=f"{hf_k} scan={scan_layers} axis={axis}")
        flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="-")
        if scan_layers and axis == 0:
          # Compare `param_scan_axis=0` tensors bit-exact against `axis=1` via `np.moveaxis` instead of a
          # third 4-device forward compile (runtime `axis=0` parity is checked in `flint_layers_test.py`).
          self.assertEqual(set(flat_loaded), set(loaded_ax1_flat))
          for k, arr_ax1 in loaded_ax1_flat.items():
            arr_ax0 = np.asarray(jax.device_get(flat_loaded[k]))
            expected = np.moveaxis(arr_ax1, 1, 0) if ("scanned_blocks" in k and arr_ax1.ndim > 1) else arr_ax1
            np.testing.assert_array_equal(arr_ax0, expected, err_msg=f"axis=0 vs axis=1 diff at {k}")
          continue
        if scan_layers and axis == 1:
          loaded_ax1_flat = {k: np.asarray(jax.device_get(v)) for k, v in flat_loaded.items()}
        model = _materialize_from_loaded_params(abs_model, loaded_params)
        run, _, _ = _make_jit_forward(model, cfg_st, mesh)
        logits = run(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg)
        if ref_logits is None:
          ref_logits = logits
        else:
          np.testing.assert_allclose(np.asarray(logits), np.asarray(ref_logits), atol=1e-4, rtol=1e-4)

  # Scheduled-only zero-block safetensors round-trip (`N=3`, `first_num_dense=2`, `cycle=4`); PR runs cover
  # `(1, 2, 5)` streaming round-trips across all scan axes in `test_safetensors_streaming_and_roundtrip_all_scan_axes`
  # and `N=3` / `cycle=0` key mapping in `test_flint_layout_dims_and_param_scan_axis_contracts`.
  @pytest.mark.scheduled_only
  def test_safetensors_roundtrip_zero_blocks(self):
    tiny_n3 = _tiny_hf_cfg(num_layers=3, first_dense=2)
    hf_n3 = _synthesize_hf_weights(hf_shape.FLINT_HF_WEIGHTS_TO_SHAPE(tiny_n3), seed=62)
    with tempfile.TemporaryDirectory() as tmpdir:
      save_safetensors_np(hf_n3, os.path.join(tmpdir, "model.safetensors"))
      _, _, _, _, exported_n3 = self._roundtrip_case(
          tmpdir,
          hf_n3,
          tiny_n3,
          scan_layers=True,
          base_num_decoder_layers=3,
          first_num_dense_layers=2,
          inhomogeneous_layer_cycle_interval=4,
          check_streaming_parity=False,
      )
      for hf_k, orig_arr in hf_n3.items():
        np.testing.assert_array_equal(exported_n3[hf_k], orig_arr, err_msg=f"N=3 {hf_k}")

  def test_bfloat16_export_preserves_fp32_sinks_and_bf16_weights(self):
    # N=4, first_dense=1, cycle=2 gives scan_layout=(1, 1, 3): covers prefix, scanned, and tail dtypes
    # while exercising the `flint-40b` alias end-to-end.
    tiny_hf = _tiny_hf_cfg(num_layers=4, first_dense=1)
    hf_bf16 = _synthesize_hf_weights(hf_shape.FLINT_HF_WEIGHTS_TO_SHAPE(tiny_hf), seed=63, bf16_non_sinks=True)
    with tempfile.TemporaryDirectory() as tmpdir:
      save_safetensors_np(hf_bf16, os.path.join(tmpdir, "model.safetensors"))
      _, _, _, _, exported = self._roundtrip_case(
          tmpdir,
          hf_bf16,
          tiny_hf,
          model_name="flint-40b",
          scan_layers=True,
          param_scan_axis=1,
          base_num_decoder_layers=4,
          weight_dtype="bfloat16",
          dtype="bfloat16",
          check_streaming_parity=False,
      )
      for hf_k, orig_arr in hf_bf16.items():
        if hf_k.endswith("softmax_offset"):
          self.assertEqual(exported[hf_k].dtype, np.float32, hf_k)
        else:
          self.assertEqual(exported[hf_k].dtype, ml_dtypes.bfloat16, hf_k)
        np.testing.assert_array_equal(exported[hf_k], orig_arr, err_msg=f"bf16 {hf_k}")


if __name__ == "__main__":
  unittest.main()
