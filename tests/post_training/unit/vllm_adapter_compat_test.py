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

"""Unit tests for the JAX compatibility patches and hybrid hooks of the MaxText vLLM adapter."""

import gc
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest import mock

import pytest

pytest.importorskip("vllm")
pytest.importorskip("tpu_inference")

pytestmark = pytest.mark.post_training

import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import torch
from maxtext.integration.vllm import maxtext_vllm_adapter
from maxtext.integration.vllm.maxtext_vllm_adapter import adapter

_MISSING = object()


def _fake_reciprocal(x, *, approx=False):
  del approx
  return 1.0 / x


class PatchPallasTpuReciprocalTest(unittest.TestCase):
  """Tests for `patch_pallas_tpu_reciprocal`."""

  _PATCHED_ATTRS = ("reciprocal", "DeviceIdType", "semaphore_signal", "semaphore_wait", "annotate")

  def setUp(self):
    super().setUp()
    # The patch mutates the shared `jax.experimental.pallas.tpu` module, so restore all patched attrs after each test.
    originals = {attr: vars(pltpu).get(attr, _MISSING) for attr in self._PATCHED_ATTRS}

    def restore():
      for attr, original in originals.items():
        if original is _MISSING:
          vars(pltpu).pop(attr, None)
        else:
          setattr(pltpu, attr, original)

    self.addCleanup(restore)

  def test_aliases_pl_reciprocal_when_pltpu_lacks_it(self):
    """JAX < 0.11.2 only exports `reciprocal` from `jax.experimental.pallas`."""
    vars(pltpu).pop("reciprocal", None)
    with mock.patch.object(pl, "reciprocal", _fake_reciprocal, create=True):
      adapter.patch_pallas_tpu_reciprocal()
    self.assertIs(pltpu.reciprocal, _fake_reciprocal)

  def test_keeps_existing_pltpu_reciprocal(self):
    """JAX >= 0.11.2 already exports `pltpu.reciprocal`, which must be left untouched."""
    existing = object()
    pltpu.reciprocal = existing
    adapter.patch_pallas_tpu_reciprocal()
    self.assertIs(pltpu.reciprocal, existing)

  def test_aliases_pallas_tpu_helpers_and_noop_annotate(self):
    """Aliases DeviceIdType/semaphore_signal/semaphore_wait from `pl` and adds a no-op `annotate` when absent."""
    fake_pltpu = types.ModuleType("fake_pltpu")
    fake_pl = types.ModuleType("fake_pl")
    fake_pl.reciprocal = _fake_reciprocal
    fake_pl.DeviceIdType = object()
    fake_pl.semaphore_signal = object()
    fake_pl.semaphore_wait = object()
    with mock.patch.object(adapter, "pltpu", fake_pltpu), mock.patch.object(adapter, "pl", fake_pl):
      adapter.patch_pallas_tpu_reciprocal()
    self.assertIs(fake_pltpu.reciprocal, fake_pl.reciprocal)
    self.assertIs(fake_pltpu.DeviceIdType, fake_pl.DeviceIdType)
    self.assertIs(fake_pltpu.semaphore_signal, fake_pl.semaphore_signal)
    self.assertIs(fake_pltpu.semaphore_wait, fake_pl.semaphore_wait)
    sentinel = object()
    self.assertIs(fake_pltpu.annotate(sentinel, some_flag=True), sentinel)

  def test_keeps_existing_pallas_tpu_helpers_and_annotate(self):
    """Existing JAX >= 0.11.2 attributes on `pltpu` must not be overwritten."""
    existing = {attr: object() for attr in ("DeviceIdType", "semaphore_signal", "semaphore_wait", "annotate")}
    for attr, obj in existing.items():
      setattr(pltpu, attr, obj)
    adapter.patch_pallas_tpu_reciprocal()
    for attr, obj in existing.items():
      self.assertIs(getattr(pltpu, attr), obj)

  def test_reciprocal_runs_in_pallas_kernel(self):
    """`pltpu.reciprocal(x, approx=True)`, as called by tpu-inference kernels, traces and runs."""
    adapter.patch_pallas_tpu_reciprocal()

    def kernel(x_ref, o_ref):
      o_ref[...] = pltpu.reciprocal(x_ref[...], approx=True)

    x = jnp.full((8, 128), 4.0, dtype=jnp.float32)
    out = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), interpret=True)(x)
    np.testing.assert_allclose(np.asarray(out), 0.25, rtol=1e-2)


class RegisterTest(unittest.TestCase):
  """Tests for `register` and native-vs-fallback hybrid hook dispatch."""

  def _run_register(self, *, supports_native_hooks: bool):
    """Runs `register()` under mocked hook availability and returns patch mocks."""
    with (
        mock.patch.object(maxtext_vllm_adapter, "get_multimodal_handler", return_value=None),
        mock.patch.object(maxtext_vllm_adapter, "register_model"),
        mock.patch.object(maxtext_vllm_adapter.MaxTextForCausalLM, "supports_multimodal", False),
        mock.patch.object(
            maxtext_vllm_adapter, "tpu_inference_supports_jax_hybrid_models", return_value=supports_native_hooks
        ),
        mock.patch.object(adapter, "patch_vllm_hybrid_model_config") as mock_patch_hybrid_cfg,
        mock.patch.object(adapter, "patch_kv_cache_manager") as mock_patch_kcm,
        mock.patch.object(adapter, "patch_pallas_tpu_reciprocal") as mock_patch_reciprocal,
    ):
      maxtext_vllm_adapter.register()
    return mock_patch_hybrid_cfg, mock_patch_kcm, mock_patch_reciprocal

  def test_register_uses_native_hooks_when_supported(self):
    mock_patch_hybrid_cfg, mock_patch_kcm, mock_patch_reciprocal = self._run_register(supports_native_hooks=True)
    mock_patch_hybrid_cfg.assert_called_once_with()
    mock_patch_kcm.assert_not_called()
    mock_patch_reciprocal.assert_called_once_with()

  def test_register_falls_back_to_kv_cache_patch_when_unsupported(self):
    mock_patch_hybrid_cfg, mock_patch_kcm, mock_patch_reciprocal = self._run_register(supports_native_hooks=False)
    mock_patch_hybrid_cfg.assert_called_once_with()
    mock_patch_kcm.assert_called_once_with()
    mock_patch_reciprocal.assert_called_once_with()

  def test_patch_kv_cache_manager_skips_when_native_hooks_exist(self):
    def original_spec(_self):
      return {}

    class NativeKVCacheManager:

      def _jax_hybrid_mamba_layer_configs(self):
        return {}

      get_kv_cache_spec = original_spec

    fake_kcm_mod = types.ModuleType("tpu_inference.runner.kv_cache_manager")
    fake_kcm_mod.KVCacheManager = NativeKVCacheManager
    with mock.patch.dict(sys.modules, {"tpu_inference.runner.kv_cache_manager": fake_kcm_mod}):
      adapter.patch_kv_cache_manager()

    self.assertIs(NativeKVCacheManager.get_kv_cache_spec, original_spec)


class HybridHooksTest(unittest.TestCase):
  """`MaxTextForCausalLM` classmethods used by tpu-inference's JAX hybrid hooks."""

  def setUp(self):
    super().setUp()
    self.vllm_config = object()
    maxtext_config = SimpleNamespace(
        decoder_block="qwen3_5",
        base_num_decoder_layers=8,
        inhomogeneous_layer_cycle_interval=4,
        gdn_num_value_heads=2,
        gdn_num_key_heads=1,
        gdn_key_head_dim=4,
        gdn_value_head_dim=8,
        gdn_conv_kernel_dim=4,
    )
    patcher = mock.patch.object(adapter, "_maxtext_config_for", return_value=maxtext_config)
    self.mock_config_for = patcher.start()
    self.addCleanup(patcher.stop)

  def test_is_hybrid_config(self):
    cls = adapter.MaxTextForCausalLM
    self.assertTrue(cls.is_hybrid_config(SimpleNamespace(layer_types=["linear_attention", "full_attention"])))
    self.assertFalse(cls.is_hybrid_config(SimpleNamespace(model_type="llama")))

  def test_layer_types_and_state_layout(self):
    cls = adapter.MaxTextForCausalLM
    self.assertEqual(cls.get_hybrid_layer_types(self.vllm_config), ["mamba", "mamba", "mamba", "attention"] * 2)
    # conv_dim = 2 * key_dim + value_dim = 2 * 4 + 16 = 24.
    self.assertEqual(cls.get_mamba_state_shape_from_config(self.vllm_config), ((3, 24), (2, 4, 8)))
    self.assertEqual(cls.get_mamba_state_dtype_from_config(self.vllm_config), (torch.bfloat16, torch.float32))
    self.mock_config_for.assert_called_with(self.vllm_config)


class MaxTextConfigCachingAndWiringTest(unittest.TestCase):
  """Tests `_maxtext_config_for` eviction and `generate_maxtext_config` wiring."""

  # pylint: disable=protected-access

  def test_maxtext_config_for_caches_per_vllm_config_and_evicts_on_gc(self):
    class WeakrefableConfig:
      """Minimal weakrefable config stub (types.SimpleNamespace has no __weakref__)."""

    cfg_a = WeakrefableConfig()
    cfg_b = WeakrefableConfig()
    id_a = id(cfg_a)
    id_b = id(cfg_b)
    self.addCleanup(adapter._MAXTEXT_CONFIG_BY_VLLM_CONFIG.pop, id_a, None)
    self.addCleanup(adapter._MAXTEXT_CONFIG_BY_VLLM_CONFIG.pop, id_b, None)

    with mock.patch.object(adapter, "generate_maxtext_config", side_effect=lambda _cfg: SimpleNamespace()) as mock_gen:
      res_a1 = adapter._maxtext_config_for(cfg_a)
      res_a2 = adapter._maxtext_config_for(cfg_a)
      res_b = adapter._maxtext_config_for(cfg_b)
      call_count = mock_gen.call_count
      mock_gen.reset_mock()

    self.assertIs(res_a1, res_a2)
    self.assertIsNot(res_a1, res_b)
    self.assertEqual(call_count, 2)

    del mock_gen
    del cfg_a
    gc.collect()
    self.assertNotIn(id_a, adapter._MAXTEXT_CONFIG_BY_VLLM_CONFIG)
    self.assertIn(id_b, adapter._MAXTEXT_CONFIG_BY_VLLM_CONFIG)

    del cfg_b
    gc.collect()
    self.assertNotIn(id_b, adapter._MAXTEXT_CONFIG_BY_VLLM_CONFIG)

  def test_maxtext_config_for_handles_non_weakrefable_config(self):
    stub = object()
    self.addCleanup(adapter._MAXTEXT_CONFIG_BY_VLLM_CONFIG.pop, id(stub), None)

    with mock.patch.object(
        adapter, "generate_maxtext_config", side_effect=lambda cfg: SimpleNamespace(source=cfg)
    ) as mock_gen:
      first = adapter._maxtext_config_for(stub)
      second = adapter._maxtext_config_for(stub)

    self.assertIs(first, second)
    self.assertEqual(mock_gen.call_count, 1)

  def test_generate_maxtext_config_wires_gdn_mamba_block_size(self):
    def make_vllm_config(enable_prefix_caching: bool):
      return SimpleNamespace(
          additional_config={"maxtext_config": {}},
          load_config=SimpleNamespace(load_format="auto"),
          sharding_config=SimpleNamespace(tp_size=1, expert_size=1, attn_dp_size=1, attn_dp_expert_size=1),
          parallel_config=SimpleNamespace(enable_expert_parallel=False),
          model_config=SimpleNamespace(
              is_hybrid=False,
              hf_config=SimpleNamespace(num_key_value_heads=4, layer_types=["linear_attention", "full_attention"]),
          ),
          cache_config=SimpleNamespace(
              enable_prefix_caching=enable_prefix_caching,
              block_size=256,
              mamba_block_size=None,
          ),
      )

    sentinel = object()
    with mock.patch.object(adapter.pyconfig, "initialize", return_value=sentinel) as mock_init:
      out_enabled = adapter.generate_maxtext_config(make_vllm_config(True))
      self.assertIs(out_enabled, sentinel)
      self.assertEqual(mock_init.call_args.kwargs["gdn_mamba_block_size"], 256)

      out_disabled = adapter.generate_maxtext_config(make_vllm_config(False))
      self.assertIs(out_disabled, sentinel)
      self.assertNotIn("gdn_mamba_block_size", mock_init.call_args.kwargs)

  def test_generate_maxtext_config_does_not_mutate_additional_config(self):
    caller_maxtext_config = {"load_parameters_path": "gs://bucket/ckpt", "log_config": False}
    snapshot = dict(caller_maxtext_config)
    vllm_config = SimpleNamespace(
        additional_config={"maxtext_config": caller_maxtext_config},
        load_config=SimpleNamespace(load_format="dummy"),
        sharding_config=SimpleNamespace(tp_size=4, expert_size=1, attn_dp_size=1, attn_dp_expert_size=1),
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
        model_config=SimpleNamespace(
            is_hybrid=False,
            hf_config=SimpleNamespace(
                num_key_value_heads=2,
                num_global_key_value_heads=2,
                moe_intermediate_size=128,
                layer_types=["linear_attention", "full_attention"],
            ),
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            block_size=256,
            mamba_block_size=None,
        ),
    )

    sentinel = object()
    with (
        mock.patch.object(adapter.pltpu, "get_tpu_info", side_effect=RuntimeError("no tpu")),
        mock.patch.object(adapter.pyconfig, "initialize", return_value=sentinel) as mock_init,
    ):
      out = adapter.generate_maxtext_config(vllm_config)

    self.assertIs(out, sentinel)
    self.assertIs(vllm_config.additional_config["maxtext_config"], caller_maxtext_config)
    self.assertEqual(caller_maxtext_config, snapshot)
    self.assertEqual(
        mock_init.call_args.kwargs,
        {
            "load_parameters_path": "",
            "log_config": False,
            "base_num_kv_heads": 4,
            "global_num_kv_heads": 4,
            "padded_base_moe_mlp_dim": 1024,
            "gdn_mamba_block_size": 256,
        },
    )

  def test_generate_maxtext_config_dummy_load_format_load_parameters_path(self):
    cases = (
        ("dummy_non_empty", "dummy", "gs://bucket/ckpt", "", True),
        ("dummy_empty", "dummy", "", "", False),
        ("dummy_omitted", "dummy", _MISSING, "", False),
        ("auto_non_empty", "auto", "gs://bucket/ckpt", "gs://bucket/ckpt", False),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      for name, load_format, input_path, expected_path, expect_warning in cases:
        with self.subTest(name=name):
          caller_maxtext_config = {
              "log_config": False,
              "jax_cache_dir": "",
              "base_output_directory": tmpdir,
          }
          if input_path is not _MISSING:
            caller_maxtext_config["load_parameters_path"] = input_path
          snapshot = dict(caller_maxtext_config)
          vllm_config = SimpleNamespace(
              additional_config={"maxtext_config": caller_maxtext_config},
              load_config=SimpleNamespace(load_format=load_format),
              sharding_config=SimpleNamespace(tp_size=1, expert_size=1, attn_dp_size=1, attn_dp_expert_size=1),
              parallel_config=SimpleNamespace(enable_expert_parallel=False),
              model_config=SimpleNamespace(
                  is_hybrid=False,
                  hf_config=SimpleNamespace(num_key_value_heads=4),
              ),
              cache_config=SimpleNamespace(
                  enable_prefix_caching=False,
                  block_size=16,
                  mamba_block_size=None,
              ),
          )

          with mock.patch.object(adapter.max_logging, "log") as mock_log:
            cfg = adapter.generate_maxtext_config(vllm_config)

          self.assertEqual(cfg.load_parameters_path, expected_path)
          self.assertEqual(caller_maxtext_config, snapshot)
          warned = any(
              "load_parameters_path is set when using dummy load format" in str(call) for call in mock_log.call_args_list
          )
          self.assertEqual(warned, expect_warning)


if __name__ == "__main__":
  unittest.main()
