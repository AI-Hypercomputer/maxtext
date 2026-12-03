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

"""Tests for the version-tolerant tpu-inference KVCacheManager patch in the MaxText vLLM adapter.

tpu-inference <= 0.33 exposes `KVCacheManager.get_kv_cache_spec`; newer revisions expose
`KVCacheManager.get_kv_cache_layer_configs` (vLLM KV cache manager refactor). The adapter
must patch whichever one is present.
"""

import dataclasses
import types
import unittest
from unittest import mock

import pytest

pytest.importorskip("tpu_inference")
pytest.importorskip("vllm")

# pylint: disable=wrong-import-position,protected-access
import torch
from vllm.v1 import kv_cache_interface

from maxtext.integration.vllm import hybrid_cache_utils
from maxtext.integration.vllm.maxtext_vllm_adapter import adapter

pytestmark = [pytest.mark.post_training]

_NUM_LAYERS = 8
_INTERVAL = 4  # every 4th layer is full attention
_PAGE = 4096
_SHAPES = ((3, 4), (2, 4))
_DTYPES = (torch.bfloat16, torch.float32)
_PREPARED = (_INTERVAL, _SHAPES, _DTYPES, 8, 256)


def _runner(decoder_block="qwen3_5", prefix_caching=True):
  cfg = types.SimpleNamespace(
      decoder_block=decoder_block,
      inhomogeneous_layer_cycle_interval=_INTERVAL,
      base_num_decoder_layers=_NUM_LAYERS,
  )
  cache_config = types.SimpleNamespace(enable_prefix_caching=prefix_caching, block_size=16)
  return types.SimpleNamespace(
      model=types.SimpleNamespace(maxtext_config=cfg), cache_config=cache_config, vllm_config=None
  )


def _is_attention_layer(i):
  return (i + 1) % _INTERVAL == 0


class _FakeManager:
  """Minimal stand-in for tpu-inference's KVCacheManager."""

  def __init__(self, runner):
    self.runner = runner
    self._hybrid_uniform_page_size_bytes = _PAGE
    self.original_calls = 0


class _OldApiManager(_FakeManager):

  def get_kv_cache_spec(self):
    self.original_calls += 1
    return {f"layer.{i}": types.SimpleNamespace(block_size=16) for i in range(_NUM_LAYERS)}

  def _create_attention_spec(self, block_size, num_kv_heads, head_size, sliding_window=None):
    return ("attn_spec", block_size, num_kv_heads, head_size, sliding_window)


class _NewApiManager(_FakeManager):

  def get_kv_cache_layer_configs(self):
    self.original_calls += 1
    return {
        f"layer.{i}": types.SimpleNamespace(
            spec=types.SimpleNamespace(block_size=16), manager_config=types.SimpleNamespace(params=None)
        )
        for i in range(_NUM_LAYERS)
    }

  def _create_attention_layer_config(self, block_size, num_kv_heads, head_size, sliding_window=None):
    return ("attn_layer_config", block_size, num_kv_heads, head_size, sliding_window)


class MambaPrefixCachingEnabledTest(unittest.TestCase):

  def test_legacy_mamba_cache_mode_field_wins(self):
    @dataclasses.dataclass
    class LegacyCacheConfig:
      mamba_cache_mode: str = "none"
      enable_prefix_caching: bool = True

    self.assertFalse(hybrid_cache_utils.mamba_prefix_caching_enabled(LegacyCacheConfig()))
    self.assertTrue(hybrid_cache_utils.mamba_prefix_caching_enabled(LegacyCacheConfig(mamba_cache_mode="align")))

  def test_new_vllm_uses_enable_prefix_caching(self):
    @dataclasses.dataclass
    class CacheConfig:
      enable_prefix_caching: bool = False

    self.assertFalse(hybrid_cache_utils.mamba_prefix_caching_enabled(CacheConfig()))
    self.assertTrue(hybrid_cache_utils.mamba_prefix_caching_enabled(CacheConfig(enable_prefix_caching=True)))
    self.assertFalse(hybrid_cache_utils.mamba_prefix_caching_enabled(None))

  def test_dataclass_supported_kwargs_drops_unknown_fields(self):
    @dataclasses.dataclass
    class Spec:
      a: int = 0

    self.assertEqual(hybrid_cache_utils.dataclass_supported_kwargs(Spec, a=1, mamba_cache_mode="align"), {"a": 1})


class PatchKvCacheManagerTest(unittest.TestCase):

  def _patch(self, manager_cls):
    with mock.patch("tpu_inference.runner.kv_cache_manager.KVCacheManager", manager_cls):
      adapter.patch_kv_cache_manager()

  def test_old_api_get_kv_cache_spec(self):
    manager_cls = type("OldApi", (_OldApiManager,), {})
    self._patch(manager_cls)
    manager = manager_cls(_runner())
    with mock.patch.object(adapter, "_prepare_hybrid_kv_cache", return_value=_PREPARED) as prepare:
      specs = manager.get_kv_cache_spec()
    prepare.assert_called_once()
    self.assertEqual(manager.original_calls, 1)
    for i in range(_NUM_LAYERS):
      spec = specs[f"layer.{i}"]
      if _is_attention_layer(i):
        self.assertEqual(spec, ("attn_spec", 16, 8, 256, None))
      else:
        self.assertIsInstance(spec, kv_cache_interface.MambaSpec)
        self.assertEqual(spec.shapes, _SHAPES)
        self.assertEqual(spec.page_size_padded, _PAGE)

  @unittest.skipUnless(hasattr(kv_cache_interface, "KVCacheLayerConfig"), "needs vLLM with KVCacheLayerConfig")
  def test_new_api_get_kv_cache_layer_configs(self):
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager  # pylint: disable=import-outside-toplevel

    for prefix_caching in (True, False):
      manager_cls = type("NewApi", (_NewApiManager,), {})
      self._patch(manager_cls)
      self.assertFalse(hasattr(manager_cls, "get_kv_cache_spec"))
      manager = manager_cls(_runner(prefix_caching=prefix_caching))
      with mock.patch.object(adapter, "_prepare_hybrid_kv_cache", return_value=_PREPARED):
        configs = manager.get_kv_cache_layer_configs()
      for i in range(_NUM_LAYERS):
        layer_cfg = configs[f"layer.{i}"]
        if _is_attention_layer(i):
          self.assertEqual(layer_cfg, ("attn_layer_config", 16, 8, 256, None))
          continue
        self.assertIsInstance(layer_cfg, kv_cache_interface.KVCacheLayerConfig)
        self.assertTrue(issubclass(layer_cfg.manager_cls, MambaManager))
        self.assertIsInstance(layer_cfg.spec, kv_cache_interface.MambaSpec)
        self.assertEqual(layer_cfg.spec.block_size, 16)
        self.assertEqual(layer_cfg.spec.shapes, _SHAPES)
        self.assertEqual(layer_cfg.spec.dtypes, _DTYPES)
        self.assertEqual(layer_cfg.spec.page_size_padded, _PAGE)
        self.assertEqual(layer_cfg.manager_config.params.enable_prefix_caching, prefix_caching)

  def test_non_hybrid_models_are_passed_through(self):
    manager_cls = type("NewApi", (_NewApiManager,), {})
    if not hasattr(kv_cache_interface, "KVCacheLayerConfig"):
      manager_cls = type("OldApi", (_OldApiManager,), {})
    self._patch(manager_cls)
    manager = manager_cls(_runner(decoder_block="llama2"))
    with mock.patch.object(adapter, "_prepare_hybrid_kv_cache") as prepare:
      if hasattr(manager, "get_kv_cache_layer_configs"):
        manager.get_kv_cache_layer_configs()
      else:
        manager.get_kv_cache_spec()
    prepare.assert_not_called()
    self.assertEqual(manager.original_calls, 1)

  def test_missing_both_apis_raises(self):
    manager_cls = type("NoApi", (_FakeManager,), {})
    with self.assertRaisesRegex(RuntimeError, "get_kv_cache_layer_configs nor"):
      self._patch(manager_cls)


if __name__ == "__main__":
  unittest.main()
