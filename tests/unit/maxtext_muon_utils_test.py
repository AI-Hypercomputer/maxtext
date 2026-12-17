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

"""Unit tests for maxtext_muon_utils.py."""

# pylint: disable=protected-access

import collections.abc
import contextlib
import io
import types
import unittest
from unittest import mock

from absl.testing import absltest
from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common.common_types import DecoderBlockType
from maxtext.optimizers.muon import ShardedMuonDimensionNumbers as smdn
from maxtext.utils import muon_utils
from maxtext.utils import maxtext_muon_utils
import numpy as np


def _extract_axes(tree):
  """Recursively extracts (reduction_axis, output_axis) or None from dimension number trees."""
  if isinstance(tree, nnx.State):
    tree = nnx.to_pure_dict(tree)
  if isinstance(tree, (dict, collections.abc.Mapping)) or hasattr(tree, "items"):
    return {k: _extract_axes(v) for k, v in tree.items()}
  if tree is None:
    return None
  return (tree.reduction_axis, tree.output_axis)


class _AttentionSubModule(nnx.Module):
  """Placeholder NNX attention sub-module for testing parameter extraction."""

  def __init__(self):
    self.out = nnx.Param(jnp.ones((2, 4, 8)))


class _MoeLikeNNXModel(nnx.Module):
  """Placeholder NNX model for testing parameter extraction."""

  def __init__(self, rngs):
    del rngs  # Unused.
    self.w_standard = nnx.Param(jnp.ones((4, 8)))
    self.self_attention = _AttentionSubModule()
    self.scale = nnx.Param(jnp.ones((8,)))


class TestExtractSharding(unittest.TestCase):
  """Tests for _extract_sharding utility."""

  def setUp(self):
    super().setUp()
    devices = np.array(jax.devices()[:1]).reshape((1, 1))
    self.mesh = jax.sharding.Mesh(devices, ("data", "model"))
    self.named_sharding = jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec("data", "model"))
    self.partition_spec = jax.sharding.PartitionSpec("data", "model")

  def test_extracts_from_named_sharding(self):
    self.assertEqual(
        maxtext_muon_utils._extract_sharding(self.named_sharding),
        self.named_sharding,
    )

  def test_extracts_from_partition_spec(self):
    self.assertEqual(
        maxtext_muon_utils._extract_sharding(self.partition_spec),
        self.partition_spec,
    )

  def test_extracts_from_variable_with_get_value(self):
    leaf = mock.MagicMock()
    leaf.get_value.return_value = self.named_sharding
    self.assertEqual(
        maxtext_muon_utils._extract_sharding(leaf),
        self.named_sharding,
    )

  def test_extracts_from_attribute(self):
    leaf = mock.MagicMock(spec=["sharding"])
    leaf.sharding = self.named_sharding
    self.assertEqual(
        maxtext_muon_utils._extract_sharding(leaf),
        self.named_sharding,
    )

  def test_returns_none_for_raw_shape_struct(self):
    leaf = jax.ShapeDtypeStruct((4, 8), jnp.float32)
    self.assertIsNone(maxtext_muon_utils._extract_sharding(leaf))

  def test_returns_none_for_non_sharding_value(self):
    leaf = mock.MagicMock()
    leaf.get_value.return_value = jnp.zeros((4, 8))
    del leaf.sharding
    self.assertIsNone(maxtext_muon_utils._extract_sharding(leaf))


class TestGetShardedMuonWeightDimensionNumbersNNX(unittest.TestCase):
  """Tests for get_sharded_muon_weight_dimension_numbers with NNX models."""

  def setUp(self):
    super().setUp()
    self.model = _MoeLikeNNXModel(rngs=nnx.Rngs(0))
    devices = np.array(jax.devices()[:1]).reshape((1, 1))
    self.mesh = jax.sharding.Mesh(devices, ("data", "model"))

  def test_nnx_model_axes_match_base_muon(self):
    sharded_result = maxtext_muon_utils.get_sharded_muon_weight_dimension_numbers(self.model, mesh=self.mesh)
    base_result = muon_utils.get_muon_weight_dimension_numbers(self.model)
    self.assertEqual(_extract_axes(sharded_result), _extract_axes(base_result))

  def test_nnx_model_with_logical_axis_rules_axes_match_base_muon(self):
    config = mock.MagicMock()
    config.logical_axis_rules = (("embed", "fsdp"), ("mlp", "tensor"))
    sharded_result = maxtext_muon_utils.get_sharded_muon_weight_dimension_numbers(
        self.model, config=config, mesh=self.mesh
    )
    base_result = muon_utils.get_muon_weight_dimension_numbers(self.model, config=config)
    self.assertEqual(_extract_axes(sharded_result), _extract_axes(base_result))

  def test_nnx_model_populates_named_sharding(self):
    result = maxtext_muon_utils.get_sharded_muon_weight_dimension_numbers(self.model, mesh=self.mesh)
    self.assertIsNotNone(result["w_standard"].sharding)
    self.assertIsInstance(result["w_standard"].sharding, jax.sharding.NamedSharding)
    self.assertEqual(result["w_standard"].sharding.mesh, self.mesh)

  def test_nnx_model_resolves_mesh_from_config_when_mesh_is_none(self):
    fake_mesh = jax.sharding.Mesh(
        self.mesh.devices,
        ("data", "model"),
        axis_types=(
            jax.sharding.AxisType.Explicit,
            jax.sharding.AxisType.Explicit,
        ),
    )
    config = mock.MagicMock()
    config.shard_mode = "explicit"
    config.mesh_axes = ("data", "model")
    config.logical_axis_rules = ()

    with mock.patch.object(
        maxtext_muon_utils.maxtext_utils,
        "get_mesh_from_config",
        return_value=fake_mesh,
    ) as mock_get_mesh:
      sharded_result = maxtext_muon_utils.get_sharded_muon_weight_dimension_numbers(self.model, config=config, mesh=None)
      mock_get_mesh.assert_called_once_with(config)
    self.assertIsNotNone(sharded_result["w_standard"].sharding)
    self.assertEqual(sharded_result["w_standard"].sharding.mesh, fake_mesh)

  def test_raises_error_when_mesh_and_config_are_none(self):
    with self.assertRaisesRegex(ValueError, "Either mesh or config must be provided"):
      maxtext_muon_utils.get_sharded_muon_weight_dimension_numbers(self.model, config=None, mesh=None)

  def test_nnx_verbose_prints_debug_structure(self):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      maxtext_muon_utils.get_sharded_muon_weight_dimension_numbers(self.model, mesh=self.mesh, verbose=True)
    self.assertIn("Model Structure", buf.getvalue())
    self.assertIn("Muon Dimension Numbers", buf.getvalue())


class _RoutedMoeNNXModel(nnx.Module):
  """Placeholder NNX model with an MoE router and routed experts."""

  def __init__(self):
    self.MoeBlock_0 = nnx.Module()
    self.MoeBlock_0.gate = nnx.Module()
    self.MoeBlock_0.gate.kernel = nnx.Param(jnp.ones((4, 8)))
    self.MoeBlock_0.wi_0 = nnx.Param(jnp.ones((8, 4, 16)))


class TestShardedMuonIncludeRouters(unittest.TestCase):
  """get_sharded_muon_weight_dimension_numbers honors config.muon_include_routers like the base Muon."""

  def setUp(self):
    super().setUp()
    self.model = _RoutedMoeNNXModel()
    self.mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1, 1)), ("data", "model"))

  def _config(self, include_routers):
    config = mock.MagicMock()
    config.logical_axis_rules = ()
    config.muon_include_routers = include_routers
    return config

  def test_router_excluded_when_include_routers_false(self):
    config = self._config(include_routers=False)
    result = maxtext_muon_utils.get_sharded_muon_weight_dimension_numbers(self.model, config=config, mesh=self.mesh)
    self.assertIsNone(result["MoeBlock_0"]["gate"]["kernel"])
    self.assertEqual(_extract_axes(result["MoeBlock_0"]["wi_0"]), ((-2,), (-1,)))
    base_result = muon_utils.get_muon_weight_dimension_numbers(self.model, config=config)
    self.assertEqual(_extract_axes(result), _extract_axes(base_result))

  def test_router_included_when_include_routers_true(self):
    config = self._config(include_routers=True)
    result = maxtext_muon_utils.get_sharded_muon_weight_dimension_numbers(self.model, config=config, mesh=self.mesh)
    self.assertEqual(_extract_axes(result["MoeBlock_0"]["gate"]["kernel"]), ((0,), (-1,)))


class TestPrintStructureDebug(unittest.TestCase):
  """Tests for _print_structure_debug."""

  def test_prints_logically_partitioned_leaf_info(self):
    leaf = nn.LogicallyPartitioned(value=jax.ShapeDtypeStruct((4, 8), jnp.float32), names=("embed", "mlp"))
    tree = {"params": {"kernel": leaf}}

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      maxtext_muon_utils._print_structure_debug(
          tree,
          muon_weight_dimension_numbers={"params": {"kernel": smdn((0,), (-1,))}},
      )
    out = buf.getvalue()
    self.assertIn("(4, 8)", out)
    self.assertIn("embed", out)

  def test_prints_shape_dtype_struct_leaf_info(self):
    tree = {"kernel": jax.ShapeDtypeStruct((16, 32), jnp.float32)}

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      maxtext_muon_utils._print_structure_debug(tree, muon_weight_dimension_numbers={"kernel": smdn((0,), (-1,))})
    out = buf.getvalue()
    self.assertIn("(16, 32)", out)


class _PrefusedRoutedMoeNNXModel(nnx.Module):
  """NNX model with pre-fused routed MoE `wi = [wi_0 | wi_1]` and shared experts."""

  def __init__(self):
    self.DeepSeekMoeBlock_0 = nnx.Module()  # pylint: disable=invalid-name
    self.DeepSeekMoeBlock_0.MoeBlock_0 = nnx.Module()
    self.DeepSeekMoeBlock_0.MoeBlock_0.gate = nnx.Module()
    self.DeepSeekMoeBlock_0.MoeBlock_0.gate.kernel = nnx.Param(jnp.ones((4, 8)))
    self.DeepSeekMoeBlock_0.MoeBlock_0.wi = nnx.Param(jnp.ones((8, 4, 16)))
    self.DeepSeekMoeBlock_0.MoeBlock_0.wo = nnx.Param(jnp.ones((8, 8, 4)))
    self.DeepSeekMoeBlock_0.shared_experts = nnx.Module()
    self.DeepSeekMoeBlock_0.shared_experts.wi = nnx.Param(jnp.ones((4, 16)))
    self.moe_block = nnx.Module()
    self.moe_block.shared_experts = nnx.Module()
    self.moe_block.shared_experts.wi = nnx.Param(jnp.ones((4, 16)))
    self.moe_block.shared_expert = nnx.Module()
    self.moe_block.shared_expert.wi = nnx.Param(jnp.ones((4, 16)))


class TestPrefusedMoeWiShardedDimensionNumbers(unittest.TestCase):
  """get_maxtext_muon_weight_dimension_numbers sets split_output_chunks=2 only on routed pre-fused `wi`."""

  def setUp(self):
    super().setUp()
    self.model = _PrefusedRoutedMoeNNXModel()
    self.mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1, 1)), ("data", "model"))

  def test_sets_split_output_chunks_when_prefuse_moe_weights_true(self):
    config = mock.MagicMock()
    config.logical_axis_rules = ()
    config.muon_include_routers = True
    config.prefuse_moe_weights = True
    result = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(self.model, config=config, mesh=self.mesh)
    moe_block = result["DeepSeekMoeBlock_0"]["MoeBlock_0"]
    self.assertEqual(moe_block["wi"].split_output_chunks, 2)
    self.assertEqual(moe_block["wi"].reduction_axis, (-2,))
    self.assertEqual(moe_block["wi"].output_axis, (-1,))
    self.assertEqual(moe_block["wo"].split_output_chunks, 1)
    self.assertEqual(moe_block["gate"]["kernel"].split_output_chunks, 1)
    self.assertEqual(result["DeepSeekMoeBlock_0"]["shared_experts"]["wi"].split_output_chunks, 1)
    self.assertEqual(result["moe_block"]["shared_experts"]["wi"].split_output_chunks, 1)
    self.assertEqual(result["moe_block"]["shared_expert"]["wi"].split_output_chunks, 1)

  def test_leaves_split_output_chunks_at_one_when_prefuse_disabled_or_mock(self):
    for prefuse in (False, mock.MagicMock()):
      config = mock.MagicMock()
      config.logical_axis_rules = ()
      config.muon_include_routers = True
      if isinstance(prefuse, bool):
        config.prefuse_moe_weights = prefuse
      result = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(self.model, config=config, mesh=self.mesh)
      self.assertEqual(result["DeepSeekMoeBlock_0"]["MoeBlock_0"]["wi"].split_output_chunks, 1)

    no_attr_config = types.SimpleNamespace(logical_axis_rules=(), muon_include_routers=True)
    for cfg in (None, no_attr_config):
      result = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(self.model, config=cfg, mesh=self.mesh)
      self.assertEqual(result["DeepSeekMoeBlock_0"]["MoeBlock_0"]["wi"].split_output_chunks, 1)
    self.assertFalse(muon_utils.is_prefuse_moe_weights_enabled(no_attr_config))

  def test_is_prefused_moe_wi_path_exclusions_and_rank(self):
    self.assertTrue(muon_utils.is_prefused_moe_wi_path(("MoeBlock_0", "wi"), shape=(4, 8, 16)))
    self.assertTrue(muon_utils.is_prefused_moe_wi_path(("MoeBlock_0", "position_bias", "wi"), shape=(4, 8, 16)))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("MoeBlock_0", "wi"), shape=(8,)))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("MoeBlock_0", "bias", "wi"), shape=(4, 8, 16)))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("MoeBlock_0", "proj_bias", "wi"), shape=(4, 8, 16)))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("MoeBlock_0", "scale", "wi"), shape=(4, 8, 16)))
    self.assertFalse(muon_utils.is_prefused_moe_wi_path(("MoeBlock_0", "embedding", "wi"), shape=(4, 8, 16)))


class _KimiLikeNNXModel(nnx.Module):
  """Placeholder Kimi-K3 model with KDA, MLA, and AttnRes projections."""

  def __init__(self):
    self.layers_0 = nnx.Module()
    self.layers_0.self_attention = nnx.Module()
    self.layers_0.self_attention.q_proj = nnx.Module()
    self.layers_0.self_attention.q_proj.kernel = nnx.Param(jnp.ones((16, 32)))
    self.layers_0.self_attention.k_proj = nnx.Module()
    self.layers_0.self_attention.k_proj.kernel = nnx.Param(jnp.ones((16, 32)))
    self.layers_0.self_attention.v_proj = nnx.Module()
    self.layers_0.self_attention.v_proj.kernel = nnx.Param(jnp.ones((16, 32)))
    self.layers_0.self_attention.g_proj = nnx.Module()
    self.layers_0.self_attention.g_proj.kernel = nnx.Param(jnp.ones((16, 32)))
    self.layers_0.self_attention.out = nnx.Module()
    self.layers_0.self_attention.out.kernel = nnx.Param(jnp.ones((32, 16)))
    self.layers_0.self_attention_res_proj = nnx.Module()
    self.layers_0.self_attention_res_proj.kernel = nnx.Param(jnp.ones((16, 1)))

    self.layers_3 = nnx.Module()
    self.layers_3.self_attention = nnx.Module()
    self.layers_3.self_attention.wq_b = nnx.Module()
    self.layers_3.self_attention.wq_b.kernel = nnx.Param(jnp.ones((8, 4, 12)))
    self.layers_3.self_attention.wkv_b = nnx.Module()
    self.layers_3.self_attention.wkv_b.kernel = nnx.Param(jnp.ones((8, 4, 16)))
    self.layers_3.self_attention.g_proj = nnx.Module()
    self.layers_3.self_attention.g_proj.kernel = nnx.Param(jnp.ones((16, 4, 8)))
    self.layers_3.self_attention.out = nnx.Module()
    self.layers_3.self_attention.out.kernel = nnx.Param(jnp.ones((4, 8, 16)))


class TestPerHeadMuonShardedDimensionNumbers(unittest.TestCase):
  """get_maxtext_muon_weight_dimension_numbers sets per-head axes and split chunks for Kimi-K3."""

  def setUp(self):
    super().setUp()
    self.model = _KimiLikeNNXModel()
    self.mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1, 1)), ("data", "model"))

  def test_per_head_qkv_enabled(self):
    config = types.SimpleNamespace(
        decoder_block=DecoderBlockType.KIMI_LINEAR,
        logical_axis_rules=(),
        muon_include_routers=True,
        prefuse_moe_weights=False,
        muon_per_head_qkv=True,
        num_query_heads=4,
        qk_nope_head_dim=8,
        v_head_dim=8,
    )
    result = maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(self.model, config=config, mesh=self.mesh)
    kda = result["layers_0"]["self_attention"]
    for name in ("q_proj", "k_proj", "v_proj"):
      self.assertEqual(kda[name]["kernel"].reduction_axis, (0,))
      self.assertEqual(kda[name]["kernel"].output_axis, (-1,))
      self.assertEqual(kda[name]["kernel"].split_output_chunks, 4)
    self.assertEqual(kda["g_proj"]["kernel"].split_output_chunks, 1)
    self.assertEqual(kda["out"]["kernel"].split_output_chunks, 1)
    self.assertIsNone(result["layers_0"]["self_attention_res_proj"]["kernel"])

    mla = result["layers_3"]["self_attention"]
    self.assertEqual(mla["wq_b"]["kernel"].reduction_axis, (0,))
    self.assertEqual(mla["wq_b"]["kernel"].output_axis, (-1,))
    self.assertEqual(mla["wq_b"]["kernel"].split_output_chunks, 1)
    self.assertEqual(mla["wkv_b"]["kernel"].reduction_axis, (0,))
    self.assertEqual(mla["wkv_b"]["kernel"].output_axis, (-1,))
    self.assertEqual(mla["wkv_b"]["kernel"].split_output_chunks, 2)
    self.assertEqual(mla["g_proj"]["kernel"].output_axis, (-2, -1))
    self.assertEqual(mla["out"]["kernel"].reduction_axis, (0, -2))


if __name__ == "__main__":
  absltest.main()
