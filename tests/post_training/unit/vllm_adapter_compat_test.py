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
import os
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

from flax import nnx
import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import torch
from maxtext.common import checkpointing
from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
from maxtext.integration.vllm import maxtext_vllm_adapter
from maxtext.integration.vllm.maxtext_vllm_adapter import adapter
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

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

  def test_register_gates_multimodal_on_use_multimodal(self):
    fake_handler = mock.Mock()
    model_cls = maxtext_vllm_adapter.MaxTextForCausalLM
    had_factory = "_processor_factory" in model_cls.__dict__
    orig_factory = model_cls.__dict__.get("_processor_factory")

    def _restore_factory():
      if had_factory:
        setattr(model_cls, "_processor_factory", orig_factory)
      elif "_processor_factory" in model_cls.__dict__:
        delattr(model_cls, "_processor_factory")

    self.addCleanup(_restore_factory)
    with (
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch.object(maxtext_vllm_adapter, "get_multimodal_handler", return_value=fake_handler),
        mock.patch.object(maxtext_vllm_adapter, "register_model"),
        mock.patch.object(model_cls, "supports_multimodal", False),
        mock.patch.object(maxtext_vllm_adapter, "tpu_inference_supports_jax_hybrid_models", return_value=True),
        mock.patch.object(adapter, "patch_vllm_hybrid_model_config"),
        mock.patch.object(adapter, "patch_pallas_tpu_reciprocal"),
    ):
      os.environ.pop("MAXTEXT_MODEL_NAME", None)
      os.environ.pop("MAXTEXT_USE_MULTIMODAL", None)

      maxtext_vllm_adapter.register(SimpleNamespace(model_name="qwen3-vl-2b", use_multimodal=False))
      self.assertEqual(os.environ["MAXTEXT_USE_MULTIMODAL"], "0")
      self.assertFalse(model_cls.supports_multimodal)
      fake_handler.register_processor.assert_not_called()

      # Spawned worker invoking register() with config=None inherits MAXTEXT_USE_MULTIMODAL="0".
      maxtext_vllm_adapter.register()
      self.assertFalse(model_cls.supports_multimodal)
      fake_handler.register_processor.assert_not_called()

      maxtext_vllm_adapter.register(SimpleNamespace(model_name="qwen3-vl-2b", use_multimodal=True))
      self.assertEqual(os.environ["MAXTEXT_USE_MULTIMODAL"], "1")
      self.assertTrue(model_cls.supports_multimodal)
      fake_handler.register_processor.assert_called_once_with(model_cls)

      setattr(model_cls, "_processor_factory", object())
      maxtext_vllm_adapter.register(SimpleNamespace(model_name="qwen3-vl-2b", use_multimodal=False))
      self.assertNotIn("_processor_factory", model_cls.__dict__)
      self.assertFalse(model_cls.supports_multimodal)

      # Unset MAXTEXT_USE_MULTIMODAL preserves default-enabled behavior for config=None callers.
      os.environ.pop("MAXTEXT_USE_MULTIMODAL", None)
      maxtext_vllm_adapter.register()
      self.assertTrue(model_cls.supports_multimodal)
      self.assertEqual(fake_handler.register_processor.call_count, 2)

      for raw, expected in (("f", False), ("n", False), ("off", False), ("true", True), ("y", True), ("on", True)):
        os.environ["MAXTEXT_USE_MULTIMODAL"] = raw
        maxtext_vllm_adapter.register()
        self.assertEqual(model_cls.supports_multimodal, expected)

      for invalid in ("", "   ", "maybe", "disabled", "none"):
        os.environ["MAXTEXT_USE_MULTIMODAL"] = invalid
        with self.assertRaisesRegex(ValueError, "Invalid MAXTEXT_USE_MULTIMODAL"):
          maxtext_vllm_adapter.register()

  def test_init_gates_multimodal_handler_and_validates_vllm_config(self):
    # pylint: disable=import-outside-toplevel,protected-access
    from vllm.config import MultiModalConfig
    from vllm.config.model import ModelConfig

    class _ModelConfigStub:
      """Minimal ModelConfig stub delegating supports_multimodal_inputs to vLLM."""

      def __init__(self, mm_cfg):
        self.hf_config = SimpleNamespace()
        self.multimodal_config = mm_cfg
        self.is_multimodal_model = mm_cfg is not None
        self.runner_type = "generate"
        self.model = "qwen3-vl-2b"

      def get_multimodal_config(self):
        """Returns the attached MultiModalConfig."""
        return self.multimodal_config

      @property
      def supports_multimodal_inputs(self) -> bool:
        return ModelConfig._supports_multimodal_inputs(self)

    fake_handler = SimpleNamespace(num_deepstack_layers=lambda _: 3)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("data",))

    def _build(
        *,
        use_multimodal: bool,
        is_multimodal_model: bool,
        limit_per_prompt=None,
        enable_mm_embeds: bool = False,
        language_model_only: bool = False,
    ):
      mm_cfg = (
          MultiModalConfig(
              limit_per_prompt=limit_per_prompt or {},
              enable_mm_embeds=enable_mm_embeds,
              language_model_only=language_model_only,
          )
          if is_multimodal_model
          else None
      )
      vllm_config = SimpleNamespace(
          model_config=_ModelConfigStub(mm_cfg),
          additional_config={},
          load_config=SimpleNamespace(load_format="auto"),
      )
      maxtext_cfg = SimpleNamespace(
          model_name="qwen3-vl-2b",
          decoder_block="qwen3_vl",
          use_multimodal=use_multimodal,
          load_parameters_path="ckpt",
      )
      with (
          mock.patch.object(adapter, "_maxtext_config_for", return_value=maxtext_cfg),
          mock.patch.object(adapter, "validate_hybrid_detection"),
          mock.patch.object(adapter, "get_multimodal_handler", return_value=fake_handler),
          mock.patch(
              "vllm.multimodal.MULTIMODAL_REGISTRY.get_processing_info",
              return_value=SimpleNamespace(supported_mm_limits={"image": None}),
          ),
      ):
        return adapter.MaxTextForCausalLM(vllm_config, jax.random.key(0), mesh)

    text_only = _build(use_multimodal=False, is_multimodal_model=False)
    self.assertIsNone(text_only.multimodal_handler)
    self.assertEqual(text_only.num_deepstack_layers, 0)

    zeroed = _build(use_multimodal=False, is_multimodal_model=True, limit_per_prompt={"image": 0})
    self.assertIsNone(zeroed.multimodal_handler)
    self.assertEqual(zeroed.num_deepstack_layers, 0)

    for kwargs in (
        {"limit_per_prompt": {}},
        {"limit_per_prompt": {"image": 1}},
        {"limit_per_prompt": {"video": 0}},
        {"limit_per_prompt": {"image": 0}, "enable_mm_embeds": True},
        {"language_model_only": True},
    ):
      with self.subTest(kwargs=kwargs):
        with self.assertRaisesRegex(ValueError, "incompatible"):
          _build(use_multimodal=False, is_multimodal_model=True, **kwargs)

    enabled = _build(use_multimodal=True, is_multimodal_model=True, limit_per_prompt={"image": 2})
    self.assertIs(enabled.multimodal_handler, fake_handler)
    self.assertEqual(enabled.num_deepstack_layers, 3)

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

  def test_generate_maxtext_config_heterogeneous_gemma4_configs(self):
    """generate_maxtext_config resolves KV heads from real Gemma4Config objects."""
    try:
      from transformers import Gemma4Config, Gemma4TextConfig  # pylint: disable=import-outside-toplevel
    except ImportError:
      self.skipTest("Gemma4Config unavailable in installed transformers")

    gemma4_26b = Gemma4Config(
        text_config=Gemma4TextConfig(
            num_hidden_layers=6,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_global_key_value_heads=2,
            head_dim=256,
            global_head_dim=512,
            attention_k_eq_v=True,
            enable_moe_block=True,
            num_experts=128,
            moe_intermediate_size=704,
            intermediate_size=2112,
            layer_types=["sliding_attention"] * 5 + ["full_attention"],
        )
    )
    gemma4_e2b = Gemma4Config(
        text_config=Gemma4TextConfig(
            num_hidden_layers=5,
            num_attention_heads=8,
            num_key_value_heads=1,
            num_global_key_value_heads=None,
            head_dim=256,
            global_head_dim=512,
            attention_k_eq_v=False,
            layer_types=["sliding_attention"] * 4 + ["full_attention"],
        )
    )

    def make_vllm_config(hf_config, *, tp_size: int):
      return SimpleNamespace(
          additional_config={"maxtext_config": {"log_config": False}},
          load_config=SimpleNamespace(load_format="auto"),
          sharding_config=SimpleNamespace(tp_size=tp_size, expert_size=1, attn_dp_size=1, attn_dp_expert_size=1),
          parallel_config=SimpleNamespace(enable_expert_parallel=False),
          model_config=SimpleNamespace(is_hybrid=False, hf_config=hf_config),
          cache_config=SimpleNamespace(enable_prefix_caching=False, block_size=16, mamba_block_size=None),
      )

    sentinel = object()
    with (
        mock.patch.object(adapter.pltpu, "get_tpu_info", side_effect=RuntimeError("no tpu")),
        mock.patch.object(adapter.pyconfig, "initialize", return_value=sentinel) as mock_init,
    ):
      out_26b = adapter.generate_maxtext_config(make_vllm_config(gemma4_26b, tp_size=4))
      self.assertIs(out_26b, sentinel)
      self.assertEqual(
          mock_init.call_args.kwargs,
          {
              "log_config": False,
              "global_num_kv_heads": 4,
              "padded_base_moe_mlp_dim": 1024,
          },
      )

      out_e2b = adapter.generate_maxtext_config(make_vllm_config(gemma4_e2b, tp_size=4))
      self.assertIs(out_e2b, sentinel)
      self.assertEqual(
          mock_init.call_args.kwargs,
          {
              "log_config": False,
              "base_num_kv_heads": 4,
          },
      )

  def test_generate_maxtext_config_heterogeneous_stub(self):
    """generate_maxtext_config exercises the heterogeneous per_layer_config path regardless of transformers version."""

    class _HeterogeneousGemma4TextConfig:
      """Minimal stub mirroring transformers >= 5.15 heterogeneous Gemma4TextConfig."""

      is_heterogeneous = True
      layer_types = ["sliding_attention"] * 5 + ["full_attention"]
      per_layer_config = [
          SimpleNamespace(head_dim=256, num_key_value_heads=8, moe_intermediate_size=704) for _ in range(5)
      ] + [SimpleNamespace(head_dim=512, num_key_value_heads=2, moe_intermediate_size=704)]

      @property
      def num_key_value_heads(self):
        raise RuntimeError("ambiguous per-layer attribute 'num_key_value_heads'")

      @property
      def head_dim(self):
        raise RuntimeError("ambiguous per-layer attribute 'head_dim'")

    vllm_config = SimpleNamespace(
        additional_config={"maxtext_config": {"log_config": False}},
        load_config=SimpleNamespace(load_format="auto"),
        sharding_config=SimpleNamespace(tp_size=4, expert_size=1, attn_dp_size=1, attn_dp_expert_size=1),
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
        model_config=SimpleNamespace(
            is_hybrid=False, hf_config=SimpleNamespace(text_config=_HeterogeneousGemma4TextConfig())
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False, block_size=16, mamba_block_size=None),
    )

    sentinel = object()
    with (
        mock.patch.object(adapter.pltpu, "get_tpu_info", side_effect=RuntimeError("no tpu")),
        mock.patch.object(adapter.pyconfig, "initialize", return_value=sentinel) as mock_init,
    ):
      out = adapter.generate_maxtext_config(vllm_config)
    self.assertIs(out, sentinel)
    self.assertEqual(
        mock_init.call_args.kwargs,
        {
            "log_config": False,
            "global_num_kv_heads": 4,
            "padded_base_moe_mlp_dim": 1024,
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

  def test_generate_maxtext_config_scanned_parameters_path(self):
    cases = (
        ("dummy_non_empty", "dummy", False, "gs://bucket/10", "", True),
        ("dummy_empty", "dummy", False, "", "", False),
        ("dummy_omitted", "dummy", False, _MISSING, "", False),
        ("auto_non_empty", "auto", False, "gs://bucket/10", "gs://bucket/10", False),
        ("draft_clears", "auto", True, "gs://bucket/10", "", False),
        ("none_normalizes", "auto", False, None, "", False),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      for name, load_format, is_draft, input_path, expected_path, expect_warning in cases:
        with self.subTest(name=name):
          caller_maxtext_config = {
              "log_config": False,
              "jax_cache_dir": "",
              "base_output_directory": tmpdir,
          }
          if input_path is not _MISSING:
            caller_maxtext_config["load_scanned_parameters_path"] = input_path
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
            cfg = adapter.generate_maxtext_config(vllm_config, is_draft_model=is_draft)
          self.assertEqual(cfg.load_scanned_parameters_path, expected_path)
          self.assertEqual(caller_maxtext_config, snapshot)
          warned = any(
              "load_scanned_parameters_path is set when using dummy load format" in str(call)
              for call in mock_log.call_args_list
          )
          self.assertEqual(warned, expect_warning)

  def test_load_scanned_parameters_path_mutual_exclusion(self):
    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    with tempfile.TemporaryDirectory() as tmpdir:
      for other_key, extra in (
          ("load_parameters_path", {}),
          ("load_full_state_path", {"enable_checkpointing": True}),
      ):
        with self.subTest(other_key=other_key):
          with self.assertRaisesRegex(ValueError, "load_scanned_parameters_path"):
            adapter.pyconfig.initialize(
                ["", base_yml],
                log_config=False,
                jax_cache_dir="",
                base_output_directory=tmpdir,
                load_scanned_parameters_path="gs://bucket/scanned/10",
                **{other_key: "gs://bucket/other/10", **extra},
            )


class MaxTextForCausalLMScannedCheckpointTest(unittest.TestCase):
  """Tests `MaxTextForCausalLM.load_weights` with `load_scanned_parameters_path`."""

  def _make_stub_model(self, *, use_m3_model: bool = False, enable_lora: bool = False, extra_overrides=None):
    """Builds a `MaxTextForCausalLM` configured with a scanned checkpoint path."""
    maxtext_overrides = {"load_scanned_parameters_path": "/ckpt/10"}
    if extra_overrides:
      maxtext_overrides.update(extra_overrides)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(), is_multimodal_model=False),
        additional_config={"maxtext_config": maxtext_overrides},
        load_config=SimpleNamespace(load_format="auto"),
    )
    maxtext_cfg = SimpleNamespace(
        model_name="default",
        decoder_block="default",
        use_multimodal=False,
        load_parameters_path="",
        load_scanned_parameters_path="/ckpt/10",
        use_m3_model=use_m3_model,
        lora=SimpleNamespace(enable_lora=enable_lora),
        logical_axis_rules=(),
        weight_dtype=jnp.dtype("bfloat16"),
    )
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("data",))
    with (
        mock.patch.object(adapter, "_maxtext_config_for", return_value=maxtext_cfg),
        mock.patch.object(adapter, "validate_hybrid_detection"),
        mock.patch.object(adapter, "get_multimodal_handler", return_value=None),
    ):
      return adapter.MaxTextForCausalLM(vllm_config, jax.random.key(0), mesh)

  def test_rejects_m3_and_lora(self):
    with self.assertRaisesRegex(ValueError, "use_m3_model"):
      self._make_stub_model(use_m3_model=True).load_weights(jax.random.key(0))
    with self.assertRaisesRegex(NotImplementedError, "LoRA"):
      self._make_stub_model(enable_lora=True).load_weights(jax.random.key(0))

  def test_override_model_config_default_and_explicit(self):
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.asarray(jax.devices()), ("data",)), jax.sharding.PartitionSpec()
    )

    class _TransientModel(nnx.Module):
      """Minimal module holding a Param plus all supported transient NNX variable types."""

      def __init__(self, abstract: bool):
        val = jax.ShapeDtypeStruct((), jnp.float32, sharding=sharding) if abstract else jnp.array(1.0, jnp.float32)
        self.weight = nnx.Param(val)
        self.rng_key = nnx.RngKey(
            jax.ShapeDtypeStruct((), jax.random.key(0).dtype, sharding=sharding) if abstract else jax.random.key(0)
        )
        self.cache = nnx.Cache(val)
        self.intermediate = nnx.Intermediate(val)
        self.batch_stat = nnx.BatchStat(val)

    def _fake_load(_path, target, overrides):
      del overrides
      nnx.update(target.transformer_state, {"weight": jnp.array(2.0, jnp.float32)})
      target.reinitialize_cache()

    for extra, expected_override, expected_weight_dtype in (
        ({}, True, "bfloat16"),
        ({"override_model_config": False, "weight_dtype": "float32"}, False, "float32"),
    ):
      with self.subTest(expected_override=expected_override, expected_weight_dtype=expected_weight_dtype):
        raw = {"model_name": "qwen3-0.6b", "base_num_decoder_layers": 2, **extra}
        snapshot = dict(raw)
        wrapper = self._make_stub_model(extra_overrides=raw)
        with (
            mock.patch.object(
                adapter.model_creation_utils,
                "create_nnx_abstract_model",
                return_value=(lambda: _TransientModel(abstract=False), _TransientModel(abstract=True)),
            ),
            mock.patch.object(
                adapter.scanned_checkpoint_loader, "load_scanned_checkpoint", side_effect=_fake_load
            ) as mock_load,
            mock.patch.object(adapter, "patch_raiden_worker_h2d"),
        ):
          wrapper.load_weights(jax.random.key(0))
        _, _, passed_overrides = mock_load.call_args.args
        self.assertIs(passed_overrides["override_model_config"], expected_override)
        self.assertEqual(passed_overrides["weight_dtype"], expected_weight_dtype)
        self.assertEqual(raw, snapshot)

    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg_kwargs = {
          "log_config": False,
          "jax_cache_dir": "",
          "base_output_directory": tmpdir,
          "model_name": "qwen3-0.6b",
          "base_num_decoder_layers": 2,
          "scan_layers": True,
          "attention": "dot_product",
          "weight_dtype": "bfloat16",
      }
      with self.assertRaises(ValueError):
        adapter.pyconfig.initialize(["", base_yml], override_model_config=False, **cfg_kwargs)
      cfg = adapter.pyconfig.initialize(["", base_yml], override_model_config=True, **cfg_kwargs)
      self.assertEqual(cfg.base_num_decoder_layers, 2)
      self.assertTrue(cfg.scan_layers)
      self.assertEqual(cfg.weight_dtype, jnp.dtype("bfloat16"))

  def test_rejects_persistent_non_param_state(self):
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.asarray(jax.devices()), ("data",)), jax.sharding.PartitionSpec()
    )

    class _PersistentVar(nnx.Variable):
      """Mimics persistent non-Param state such as `MoEBiasVar` or `Tid2EidVar`."""

    class _ModelWithPersistentVar(nnx.Module):
      """Minimal module containing an unsupported persistent non-Param variable."""

      def __init__(self):
        self.weight = nnx.Param(jax.ShapeDtypeStruct((), jnp.float32, sharding=sharding))
        self.router_bias = _PersistentVar(jax.ShapeDtypeStruct((4,), jnp.float32, sharding=sharding))

    wrapper = self._make_stub_model()
    with (
        mock.patch.object(
            adapter.model_creation_utils,
            "create_nnx_abstract_model",
            return_value=(_ModelWithPersistentVar, _ModelWithPersistentVar()),
        ),
        mock.patch.object(adapter.scanned_checkpoint_loader, "load_scanned_checkpoint") as mock_load,
    ):
      with self.assertRaisesRegex(NotImplementedError, r"router_bias \(_PersistentVar\)"):
        wrapper.load_weights(jax.random.key(0))
    mock_load.assert_not_called()

  def test_load_weights_loads_real_scanned_checkpoint_without_from_pretrained(self):
    devices = jax.devices()
    mesh_axes = ("data", "attn_dp", "model", "expert", "attn_dp_expert", "dcp", "pcp")
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(1, 1, 1, len(devices), 1, 1, 1), mesh_axes)
    tiny_overrides = {
        "decoder_block": "mixtral",
        "base_num_decoder_layers": 2,
        "base_emb_dim": 16,
        "base_mlp_dim": 32,
        "base_moe_mlp_dim": 32,
        "base_num_query_heads": max(4, len(devices)),
        "base_num_kv_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "num_experts": max(4, len(devices)),
        "num_experts_per_tok": 2,
        "max_target_length": 16,
        "max_prefill_predict_length": 8,
        "per_device_batch_size": 1,
        "dtype": "float32",
        "weight_dtype": "float32",
        "attention": "dot_product",
        "skip_jax_distributed_system": True,
        "enable_checkpointing": False,
        "sparse_matmul": False,
        "megablox": False,
        "log_config": False,
        "jax_cache_dir": "",
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
      scanned_cfg = adapter.pyconfig.initialize(
          ["", base_yml],
          base_output_directory=tmpdir,
          scan_layers=True,
          model_call_mode="",
          prefuse_moe_weights=False,
          **tiny_overrides,
      )
      scanned_model, _ = adapter.model_creation_utils.from_pretrained(
          scanned_cfg, devices=devices, model_mode=MODEL_MODE_AUTOREGRESSIVE
      )
      scanned_params = nnx.to_pure_dict(nnx.state(scanned_model, nnx.Param))
      step_dir = os.path.join(tmpdir, "step_10")
      checkpointing.save_params_to_path(step_dir, {"params": scanned_params}, use_ocdbt=False, use_zarr3=False)

      caller_maxtext_cfg = {
          **tiny_overrides,
          "base_output_directory": tmpdir,
          "prefuse_moe_weights": True,
          "load_scanned_parameters_path": step_dir,
      }
      snapshot = dict(caller_maxtext_cfg)
      vllm_config = SimpleNamespace(
          additional_config={"maxtext_config": caller_maxtext_cfg},
          load_config=SimpleNamespace(load_format="auto"),
          sharding_config=SimpleNamespace(tp_size=1, expert_size=len(devices), attn_dp_size=1, attn_dp_expert_size=1),
          parallel_config=SimpleNamespace(enable_expert_parallel=len(devices) > 1),
          model_config=SimpleNamespace(
              is_hybrid=False,
              is_multimodal_model=False,
              hf_config=SimpleNamespace(num_key_value_heads=2, moe_intermediate_size=32),
          ),
          cache_config=SimpleNamespace(enable_prefix_caching=False, block_size=16, mamba_block_size=None),
          speculative_config=None,
      )
      self.addCleanup(adapter._MAXTEXT_CONFIG_BY_VLLM_CONFIG.pop, id(vllm_config), None)  # pylint: disable=protected-access
      rng = jax.random.key(0)
      with jax.set_mesh(mesh):
        wrapper = nnx.eval_shape(lambda: adapter.MaxTextForCausalLM(vllm_config, rng, mesh), graph_updates=False)
      self.assertIsNone(wrapper.model)
      orig_from_pretrained = adapter.model_creation_utils.from_pretrained
      unscanned_from_pretrained_calls = []

      def _spy_from_pretrained(cfg, *args, **kwargs):
        if not cfg.scan_layers:
          unscanned_from_pretrained_calls.append(cfg)
        return orig_from_pretrained(cfg, *args, **kwargs)

      with (
          mock.patch.object(adapter.model_creation_utils, "from_pretrained", side_effect=_spy_from_pretrained),
          mock.patch.object(adapter, "patch_raiden_worker_h2d") as mock_patch,
      ):
        with jax.set_mesh(mesh):
          wrapper.load_weights(rng)
          self.assertEqual(jax.sharding.get_mesh(), mesh)
      self.assertEqual(unscanned_from_pretrained_calls, [])
      mock_patch.assert_called_once_with()
      self.assertEqual(caller_maxtext_cfg, snapshot)
      self.assertIsNotNone(wrapper.model)
      loaded_state = nnx.state(wrapper.model)
      leaves = jax.tree_util.tree_leaves(loaded_state)
      self.assertTrue(leaves)
      self.assertFalse(any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in leaves))
      self.assertFalse(any(isinstance(leaf, jax.Array) and leaf.is_deleted() for leaf in leaves))
      loaded_pure = nnx.to_pure_dict(nnx.state(wrapper.model, nnx.Param))
      np.testing.assert_array_equal(
          np.asarray(loaded_pure["token_embedder"]["embedding"]),
          np.asarray(scanned_params["token_embedder"]["embedding"]),
      )
      decoder = loaded_pure["decoder"]
      self.assertIn("layers_0", decoder)
      self.assertIn("layers_1", decoder)
      self.assertIn("wi", decoder["layers_0"]["MoeBlock_0"])
      self.assertEqual(
          decoder["layers_0"]["self_attention"]["query"]["kernel"].shape,
          (16, max(4, len(devices)), 8),
      )
      np.testing.assert_array_equal(
          np.asarray(decoder["layers_0"]["self_attention"]["query"]["kernel"]),
          np.asarray(scanned_params["decoder"]["layers"]["self_attention"]["query"]["kernel"])[:, 0],
      )
      np.testing.assert_array_equal(
          np.asarray(decoder["layers_1"]["self_attention"]["query"]["kernel"]),
          np.asarray(scanned_params["decoder"]["layers"]["self_attention"]["query"]["kernel"])[:, 1],
      )
      if len(devices) == 4:
        self.assertEqual(decoder["layers_0"]["self_attention"]["key"]["kernel"].shape[1], 4)

      @nnx.jit(donate_argnums=(0,))
      def _wrap_like_model_loader(m):
        st = nnx.state(m)
        nnx.update(m, st)
        return m

      with jax.set_mesh(mesh):
        jitted = _wrap_like_model_loader(wrapper)
      self.assertIsNotNone(jitted.model)


if __name__ == "__main__":
  unittest.main()
