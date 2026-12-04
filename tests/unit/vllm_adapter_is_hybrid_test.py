# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests the vLLM `is_hybrid` flag and post-vLLM-#63830 mamba prefix caching helpers."""

from types import SimpleNamespace
import unittest

from maxtext.integration.vllm.hybrid_cache_utils import (
    is_hybrid_maxtext_model,
    is_mamba_prefix_caching_enabled,
)


def _missing_tpu_inference(_name: str):
  raise ImportError("No module named 'tpu_inference'")


class IsHybridMaxTextModelTest(unittest.TestCase):
  """Only attention + GatedDeltaNet decoder blocks are vLLM hybrid models."""

  def test_gdn_models_are_hybrid(self):
    # vLLM only turns on mamba prefix caching ("align" mode) and installs the
    # dual-pool hybrid KV cache coordinator when `model_config.is_hybrid` is True.
    self.assertTrue(is_hybrid_maxtext_model("qwen3.5-35b-a3b"))
    self.assertTrue(is_hybrid_maxtext_model("qwen3.5-35b-a3b-Instruct"))
    self.assertTrue(is_hybrid_maxtext_model("qwen3-next-80b-a3b"))

  def test_dense_and_moe_attention_models_are_not_hybrid(self):
    self.assertFalse(is_hybrid_maxtext_model("qwen3-8b"))
    self.assertFalse(is_hybrid_maxtext_model("qwen3-30b-a3b"))

  def test_unknown_or_missing_model_is_not_hybrid(self):
    self.assertFalse(is_hybrid_maxtext_model(None))
    self.assertFalse(is_hybrid_maxtext_model(""))
    self.assertFalse(is_hybrid_maxtext_model("no-such-model"))


class IsMambaPrefixCachingEnabledTest(unittest.TestCase):
  """Mamba prefix caching detection works with and without `mamba_cache_mode`."""

  def test_post_vllm_63830_cache_config_requires_hybrid_and_prefix_caching(self):
    # Post-vLLM-#63830 CacheConfig has no `mamba_cache_mode` field.
    pc_on = SimpleNamespace(enable_prefix_caching=True)
    pc_off = SimpleNamespace(enable_prefix_caching=False)
    hybrid = SimpleNamespace(is_hybrid=True)
    non_hybrid = SimpleNamespace(is_hybrid=False)

    self.assertTrue(is_mamba_prefix_caching_enabled(pc_on, hybrid, _missing_tpu_inference))
    self.assertTrue(is_mamba_prefix_caching_enabled(pc_on, None, _missing_tpu_inference))
    self.assertFalse(is_mamba_prefix_caching_enabled(pc_on, non_hybrid, _missing_tpu_inference))
    self.assertFalse(is_mamba_prefix_caching_enabled(pc_off, hybrid, _missing_tpu_inference))
    self.assertFalse(is_mamba_prefix_caching_enabled(None, hybrid, _missing_tpu_inference))

  def test_legacy_mamba_cache_mode_field(self):
    align = SimpleNamespace(mamba_cache_mode="align", enable_prefix_caching=False)
    none_mode = SimpleNamespace(mamba_cache_mode="none", enable_prefix_caching=True)

    self.assertTrue(is_mamba_prefix_caching_enabled(align, None, _missing_tpu_inference))
    self.assertFalse(is_mamba_prefix_caching_enabled(none_mode, SimpleNamespace(is_hybrid=True), _missing_tpu_inference))

  def test_delegates_to_tpu_inference_helper_when_available(self):
    calls: list[tuple[object, object]] = []

    def fake_helper(cache_cfg, model_cfg=None):
      calls.append((cache_cfg, model_cfg))
      return True

    cache_cfg = SimpleNamespace(enable_prefix_caching=True)
    model_cfg = SimpleNamespace(is_hybrid=True)
    fake_mod = SimpleNamespace(mamba_prefix_caching_enabled=fake_helper)

    self.assertTrue(is_mamba_prefix_caching_enabled(cache_cfg, model_cfg, lambda _name: fake_mod))
    self.assertEqual(calls, [(cache_cfg, model_cfg)])


if __name__ == "__main__":
  unittest.main()
