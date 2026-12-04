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

"""Tests for MaxText vLLM hybrid-cache layout helpers."""

import dataclasses
from types import SimpleNamespace
from typing import Any
import unittest

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from maxtext.integration.vllm.hybrid_cache_utils import (
    KV_CACHE_LAYER_CONFIGS_METHOD,
    KV_CACHE_SPEC_METHOD,
    build_qwen_gdn_cache_layout,
    call_with_supported_kwargs,
    gather_layer_kv_caches,
    make_manager_layer_config,
    normalize_vllm_input_positions,
    resolve_kv_cache_layout_api,
    resolve_layer_kv_cache_indices,
    rewrite_hybrid_kv_cache_layout,
    scatter_layer_kv_caches,
)


pytestmark = [pytest.mark.post_training]


class CallWithSupportedKwargsTest(unittest.TestCase):
  """Tolerate tpu-inference signature drift instead of raising TypeError."""

  @pytest.mark.cpu_only
  def test_drops_kwargs_the_callee_does_not_declare(self):
    # Newer tpu-inference: `_maybe_set_compact_mamba_num_blocks_override`
    # re-derives the group layout itself and only takes page sizes / counts.
    def newer_signature(attn_page_size_bytes, unpadded_mamba_page_size_bytes, num_attn_layers, num_mamba_layers):
      return (attn_page_size_bytes, unpadded_mamba_page_size_bytes, num_attn_layers, num_mamba_layers)

    result = call_with_supported_kwargs(
        newer_signature,
        attn_page_size_bytes=1,
        unpadded_mamba_page_size_bytes=2,
        num_attn_groups=3,
        num_mamba_groups=4,
        num_attn_layers=5,
        num_mamba_layers=6,
        group_size=7,
    )

    self.assertEqual(result, (1, 2, 5, 6))

  @pytest.mark.cpu_only
  def test_forwards_group_layout_when_the_callee_requires_it(self):
    # Older tpu-inference (e.g. the pinned post-training commit) additionally
    # requires the kv-cache group layout; omitting it raised a TypeError.
    def older_signature(
        attn_page_size_bytes,
        unpadded_mamba_page_size_bytes,
        num_attn_groups,
        num_mamba_groups,
        num_attn_layers,
        num_mamba_layers,
        group_size,
    ):
      return (
          attn_page_size_bytes,
          unpadded_mamba_page_size_bytes,
          num_attn_groups,
          num_mamba_groups,
          num_attn_layers,
          num_mamba_layers,
          group_size,
      )

    result = call_with_supported_kwargs(
        older_signature,
        attn_page_size_bytes=1,
        unpadded_mamba_page_size_bytes=2,
        num_attn_groups=3,
        num_mamba_groups=4,
        num_attn_layers=5,
        num_mamba_layers=6,
        group_size=7,
    )

    self.assertEqual(result, (1, 2, 3, 4, 5, 6, 7))

  @pytest.mark.cpu_only
  def test_var_keyword_callee_receives_everything(self):
    def var_kwargs(**kwargs):
      return kwargs

    result = call_with_supported_kwargs(var_kwargs, a=1, b=2)

    self.assertEqual(result, {"a": 1, "b": 2})

  @pytest.mark.cpu_only
  def test_missing_required_argument_still_raises(self):
    def needs_extra(attn_page_size_bytes, required_but_unknown):
      return (attn_page_size_bytes, required_but_unknown)

    # Filtering must not mask a genuine mismatch the adapter cannot satisfy.
    with self.assertRaises(TypeError):
      call_with_supported_kwargs(needs_extra, attn_page_size_bytes=1)


@dataclasses.dataclass(frozen=True)
class _FakeAttnSpec:
  block_size: int
  num_kv_heads: int = 4
  head_size: int = 256
  sliding_window: int | None = None


@dataclasses.dataclass(frozen=True)
class _FakeLegacyMambaSpec:
  block_size: int
  shapes: tuple[tuple[int, ...], ...]
  dtypes: tuple[Any, ...]
  page_size_padded: int
  mamba_cache_mode: str = "none"


@dataclasses.dataclass(frozen=True)
class _FakeNewMambaSpec:
  block_size: int
  shapes: tuple[tuple[int, ...], ...]
  dtypes: tuple[Any, ...]
  page_size_padded: int


@dataclasses.dataclass(frozen=True)
class _FakeLayerConfig:
  manager_config: Any
  spec: Any


class _FakeMambaManager:

  @dataclasses.dataclass(frozen=True)
  class Params:
    mamba_cache_mode: str = "none"

  @classmethod
  def layer_config(cls, spec: Any, **params: Any) -> _FakeLayerConfig:
    return _FakeLayerConfig(manager_config=cls.Params(**params), spec=spec)


class _FakeMambaManagerWithoutMode:

  @dataclasses.dataclass(frozen=True)
  class Params:
    num_speculative_blocks: int = 0

  @classmethod
  def layer_config(cls, spec: Any, **params: Any) -> _FakeLayerConfig:
    return _FakeLayerConfig(manager_config=cls.Params(**params), spec=spec)


class _FakeKVCacheManager:
  """Minimal KVCacheManager double supporting both legacy and >= 0.34 attention builders."""

  def _create_attention_spec(
      self,
      block_size: int,
      num_kv_heads: int,
      head_size: int,
      *,
      sliding_window: int | None = None,
  ) -> _FakeAttnSpec:
    return _FakeAttnSpec(block_size, num_kv_heads, head_size, sliding_window=sliding_window)

  def _create_attention_layer_config(
      self,
      block_size: int,
      num_kv_heads: int,
      head_size: int,
      *,
      sliding_window: int | None = None,
  ) -> _FakeLayerConfig:
    return _FakeLayerConfig(
        manager_config="full_attention",
        spec=_FakeAttnSpec(block_size, num_kv_heads, head_size, sliding_window=sliding_window),
    )


def _fake_import(modules: dict[str, Any]):
  def _import(name: str) -> Any:
    if name not in modules:
      raise ImportError(name)
    return modules[name]

  return _import


class KVCacheLayoutApiTest(unittest.TestCase):
  """Verify version-adaptive tpu-inference KV cache layout resolution and rewriting."""

  @pytest.mark.cpu_only
  def test_resolves_layer_configs_api_with_runner_slot_hook(self):
    class NewKVCacheManager:

      def get_kv_cache_layer_configs(self):
        return {}

    def wrap_hook(cfg, _):
      return cfg

    api = resolve_kv_cache_layout_api(
        NewKVCacheManager,
        _FakeNewMambaSpec,
        import_module_fn=_fake_import(
            {
                "vllm.v1.core.single_type_kv_cache_manager": SimpleNamespace(MambaManager=_FakeMambaManager),
                "tpu_inference.core.runner_slot_mamba": SimpleNamespace(maybe_runner_slot_mamba_layer_config=wrap_hook),
            }
        ),
    )

    self.assertEqual(api.method_name, KV_CACHE_LAYER_CONFIGS_METHOD)
    self.assertTrue(api.uses_layer_configs)
    self.assertIs(api.mamba_manager_cls, _FakeMambaManager)
    self.assertIs(api.wrap_mamba_layer_config, wrap_hook)

  @pytest.mark.cpu_only
  def test_resolves_layer_configs_api_when_runner_slot_module_is_absent(self):
    class NewKVCacheManager:

      def get_kv_cache_layer_configs(self):
        return {}

    api = resolve_kv_cache_layout_api(
        NewKVCacheManager,
        _FakeNewMambaSpec,
        import_module_fn=_fake_import(
            {
                "vllm.v1.core.single_type_kv_cache_manager": SimpleNamespace(MambaManager=_FakeMambaManager),
            }
        ),
    )

    self.assertEqual(api.method_name, KV_CACHE_LAYER_CONFIGS_METHOD)
    self.assertIsNone(api.wrap_mamba_layer_config)

  @pytest.mark.cpu_only
  def test_resolves_legacy_spec_api(self):
    class LegacyKVCacheManager:

      def get_kv_cache_spec(self):
        return {}

    api = resolve_kv_cache_layout_api(LegacyKVCacheManager, _FakeLegacyMambaSpec)

    self.assertEqual(api.method_name, KV_CACHE_SPEC_METHOD)
    self.assertFalse(api.uses_layer_configs)
    self.assertIsNone(api.mamba_manager_cls)

  @pytest.mark.cpu_only
  def test_raises_when_neither_layout_method_exists(self):
    with self.assertRaisesRegex(RuntimeError, "Failed to apply KVCacheManager patch"):
      resolve_kv_cache_layout_api(type("UnknownKVCacheManager", (), {}), _FakeNewMambaSpec)

  @pytest.mark.cpu_only
  def test_make_manager_layer_config_filters_undeclared_params(self):
    spec = _FakeNewMambaSpec(block_size=16, shapes=((1, 2),), dtypes=("bf16",), page_size_padded=512)
    layer_config = make_manager_layer_config(
        _FakeMambaManagerWithoutMode,
        spec,
        mamba_cache_mode="align",
        num_speculative_blocks=2,
    )

    self.assertIs(layer_config.spec, spec)
    self.assertEqual(layer_config.manager_config, _FakeMambaManagerWithoutMode.Params(num_speculative_blocks=2))

  @pytest.mark.cpu_only
  def test_rewrite_hybrid_layout_for_legacy_spec_api(self):
    class LegacyKVCacheManager(_FakeKVCacheManager):

      def get_kv_cache_spec(self):
        return {}

    api = resolve_kv_cache_layout_api(LegacyKVCacheManager, _FakeLegacyMambaSpec)
    layout = {f"layer.{i}": _FakeAttnSpec(block_size=16, num_kv_heads=2, head_size=128) for i in range(8)}

    rewrite_hybrid_kv_cache_layout(
        layout,
        manager=LegacyKVCacheManager(),
        api=api,
        num_layers=8,
        interval=4,
        mamba_shapes=((2, 4), (4, 8)),
        mamba_dtypes=("bf16", "fp32"),
        page_size_padded=4096,
        mamba_cache_mode="align",
        num_kv_heads=4,
        head_size=256,
        vllm_config=None,
    )

    for layer_idx in range(8):
      entry = layout[f"layer.{layer_idx}"]
      if (layer_idx + 1) % 4 != 0:
        self.assertIsInstance(entry, _FakeLegacyMambaSpec)
        self.assertEqual(entry.page_size_padded, 4096)
        self.assertEqual(entry.mamba_cache_mode, "align")
      else:
        self.assertEqual(entry, _FakeAttnSpec(block_size=16, num_kv_heads=4, head_size=256))

  @pytest.mark.cpu_only
  def test_rewrite_hybrid_layout_for_layer_configs_api(self):
    class NewKVCacheManager(_FakeKVCacheManager):

      def get_kv_cache_layer_configs(self):
        return {}

    def wrap_hook(layer_config: _FakeLayerConfig, vllm_config: Any) -> _FakeLayerConfig:
      return dataclasses.replace(layer_config, manager_config=("runner_slot", layer_config.manager_config, vllm_config))

    api = resolve_kv_cache_layout_api(
        NewKVCacheManager,
        _FakeNewMambaSpec,
        import_module_fn=_fake_import(
            {
                "vllm.v1.core.single_type_kv_cache_manager": SimpleNamespace(MambaManager=_FakeMambaManager),
                "tpu_inference.core.runner_slot_mamba": SimpleNamespace(maybe_runner_slot_mamba_layer_config=wrap_hook),
            }
        ),
    )
    layout = {
        f"layer.{i}": _FakeLayerConfig("orig", _FakeAttnSpec(block_size=16, num_kv_heads=2, head_size=128))
        for i in range(8)
    }

    rewrite_hybrid_kv_cache_layout(
        layout,
        manager=NewKVCacheManager(),
        api=api,
        num_layers=8,
        interval=4,
        mamba_shapes=((2, 4), (4, 8)),
        mamba_dtypes=("bf16", "fp32"),
        page_size_padded=4096,
        mamba_cache_mode="align",
        num_kv_heads=4,
        head_size=256,
        vllm_config="cfg",
    )

    for layer_idx in range(8):
      entry = layout[f"layer.{layer_idx}"]
      self.assertIsInstance(entry, _FakeLayerConfig)
      if (layer_idx + 1) % 4 != 0:
        self.assertIsInstance(entry.spec, _FakeNewMambaSpec)
        self.assertEqual(entry.spec.page_size_padded, 4096)
        self.assertEqual(entry.manager_config, ("runner_slot", _FakeMambaManager.Params(mamba_cache_mode="align"), "cfg"))
      else:
        self.assertEqual(entry.manager_config, "full_attention")
        self.assertEqual(entry.spec, _FakeAttnSpec(block_size=16, num_kv_heads=4, head_size=256))


class QwenGdnCacheLayoutTest(unittest.TestCase):
  """Verify the mixed-precision recurrent-cache contract."""

  @pytest.mark.cpu_only
  def test_recurrent_state_is_float32_and_page_size_uses_each_dtype(self):
    cfg = SimpleNamespace(
        gdn_num_value_heads=32,
        gdn_num_key_heads=16,
        gdn_key_head_dim=128,
        gdn_value_head_dim=128,
        gdn_conv_kernel_dim=4,
    )

    shapes, dtypes, page_size_bytes = build_qwen_gdn_cache_layout(cfg, torch)

    self.assertEqual(shapes, ((3, 8192), (32, 128, 128)))
    self.assertEqual(dtypes, (torch.bfloat16, torch.float32))
    self.assertEqual(page_size_bytes, 2_146_304)


class VllmInputPositionsTest(unittest.TestCase):
  """Verify vLLM position layouts are converted to MaxText decode layouts."""

  @pytest.mark.cpu_only
  def test_flat_positions_gain_singleton_sequence_dimension(self):
    positions = jnp.array([2, 5, 9], dtype=jnp.int32)

    actual = normalize_vllm_input_positions(positions)

    np.testing.assert_array_equal(actual, np.array([[2], [5], [9]], dtype=np.int32))

  @pytest.mark.cpu_only
  def test_mrope_positions_move_channels_to_trailing_dimension(self):
    positions = jnp.array(
        [
            [0, 1, 2, 3],
            [10, 11, 12, 13],
            [20, 21, 22, 23],
        ],
        dtype=jnp.int32,
    )

    actual = normalize_vllm_input_positions(positions)

    expected = np.array(
        [
            [[0, 10, 20]],
            [[1, 11, 21]],
            [[2, 12, 22]],
            [[3, 13, 23]],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(actual, expected)

  @pytest.mark.cpu_only
  def test_rejects_unknown_position_layout(self):
    with self.assertRaisesRegex(ValueError, r"got \(2, 4\)"):
      normalize_vllm_input_positions(jnp.zeros((2, 4), dtype=jnp.int32))


if __name__ == "__main__":
  unittest.main()


class LayerOrderedKvCachesTest(unittest.TestCase):
  """Verify the physical-slot -> decoder-layer remapping of vLLM's kv_caches list."""

  @pytest.mark.cpu_only
  def test_type_grouped_hybrid_layout_is_remapped_to_layer_order(self):
    # Qwen3.5-style 4-layer cycle: layers 0-2 are GDN, layer 3 is attention.
    # tpu-inference's hybrid tensor layout groups caches by type, so the
    # physical list is not in layer order; here the attention cache leads.
    kv_caches = ["attn3", "mamba0", "mamba1", "mamba2"]
    index_map = (("layer.0", 1), ("layer.1", 2), ("layer.2", 3), ("layer.3", 0))

    physical_indices = resolve_layer_kv_cache_indices(index_map, len(kv_caches))
    layer_view = gather_layer_kv_caches(kv_caches, physical_indices)

    self.assertEqual(physical_indices, [1, 2, 3, 0])
    self.assertEqual(layer_view, ["mamba0", "mamba1", "mamba2", "attn3"])

  @pytest.mark.cpu_only
  def test_scatter_restores_physical_order_and_passes_through_unmapped_slots(self):
    kv_caches = ["attn3", "mamba0", "mamba1", "mamba2", "aux"]
    physical_indices = [1, 2, 3, 0]
    updated_layer_view = ["mamba0'", "mamba1'", "mamba2'", "attn3'"]

    actual = scatter_layer_kv_caches(kv_caches, updated_layer_view, physical_indices)

    self.assertEqual(actual, ["attn3'", "mamba0'", "mamba1'", "mamba2'", "aux"])
    # The runner's list is not mutated in place.
    self.assertEqual(kv_caches, ["attn3", "mamba0", "mamba1", "mamba2", "aux"])

  @pytest.mark.cpu_only
  def test_shared_physical_cache_is_visible_to_every_sharing_layer(self):
    # KV-sharing: layer 2 redirects to layer 1's cache; only 2 physical caches.
    kv_caches = ["c0", "c1"]
    index_map = {"layer.0": 0, "layer.1": 1, "layer.2": 1}

    physical_indices = resolve_layer_kv_cache_indices(index_map, len(kv_caches))
    layer_view = gather_layer_kv_caches(kv_caches, physical_indices)
    scattered = scatter_layer_kv_caches(kv_caches, ["c0'", "c1'", "c1''"], physical_indices)

    self.assertEqual(layer_view, ["c0", "c1", "c1"])
    # The highest-numbered sharing layer's update wins.
    self.assertEqual(scattered, ["c0'", "c1''"])

  @pytest.mark.cpu_only
  def test_unchanged_sharing_layers_do_not_clobber_the_donor_update(self):
    # KV-sharing with the donor updated and the sharing layer only reading:
    # layer 2 redirects to layer 1's cache and leaves its gathered entry as-is.
    kv_caches = [object(), object()]
    index_map = {"layer.0": 0, "layer.1": 1, "layer.2": 1}

    physical_indices = resolve_layer_kv_cache_indices(index_map, len(kv_caches))
    layer_view = gather_layer_kv_caches(kv_caches, physical_indices)
    updated_c0, updated_c1 = object(), object()
    updated_view = [updated_c0, updated_c1, layer_view[2]]  # layer 2 untouched
    scattered = scatter_layer_kv_caches(kv_caches, updated_view, physical_indices)

    self.assertIs(scattered[0], updated_c0)
    self.assertIs(scattered[1], updated_c1)

  @pytest.mark.cpu_only
  def test_gemma4_e2b_kv_sharing_round_trip_keeps_every_donor_update(self):
    # gemma4-e2b: 35 layers, the last 20 share the caches of layers 13
    # (sliding) and 14 (global); tpu-inference allocates 15 physical caches.
    # The gemma4 decoder writes the 15 donor slots and never the shared ones.
    num_layers, num_physical = 35, 15
    donor = {lyr: (14 if (lyr + 1) % 5 == 0 else 13) for lyr in range(num_physical, num_layers)}
    index_map = {f"layer.{lyr}": (donor.get(lyr, lyr)) for lyr in range(num_layers)}
    kv_caches = [f"c{i}" for i in range(num_physical)]

    physical_indices = resolve_layer_kv_cache_indices(index_map, num_physical)
    layer_view = gather_layer_kv_caches(kv_caches, physical_indices)
    for slot in range(num_physical):
      layer_view[slot] = f"c{slot}'"
    scattered = scatter_layer_kv_caches(kv_caches, layer_view, physical_indices)

    self.assertEqual(scattered, [f"c{i}'" for i in range(num_physical)])

  @pytest.mark.cpu_only
  def test_missing_map_keeps_positional_indexing(self):
    kv_caches = ["c0", "c1"]

    self.assertIsNone(resolve_layer_kv_cache_indices(None, 2))
    self.assertIsNone(resolve_layer_kv_cache_indices((), 2))
    self.assertIs(gather_layer_kv_caches(kv_caches, None), kv_caches)
    self.assertEqual(scatter_layer_kv_caches(kv_caches, ["c0'", "c1'"], None), ["c0'", "c1'"])

  @pytest.mark.cpu_only
  def test_non_layer_entries_are_ignored(self):
    index_map = {"layer.0": 0, "layer.1": 1, "layer.1.rope_cache": 2, 42: 3}

    self.assertEqual(resolve_layer_kv_cache_indices(index_map, 3), [0, 1])

  @pytest.mark.cpu_only
  def test_rejects_gaps_and_out_of_range_indices(self):
    with self.assertRaisesRegex(ValueError, r"missing decoder layers \[1\]"):
      resolve_layer_kv_cache_indices({"layer.0": 0, "layer.2": 1}, 2)
    with self.assertRaisesRegex(ValueError, "outside the kv_caches list"):
      resolve_layer_kv_cache_indices({"layer.0": 0, "layer.1": 5}, 2)

  @pytest.mark.cpu_only
  def test_scatter_rejects_length_mismatch(self):
    with self.assertRaisesRegex(ValueError, "Expected layer_kv_caches to have length"):
      scatter_layer_kv_caches(["c0", "c1"], ["c0'"], [0, 1])
